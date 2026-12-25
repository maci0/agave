//! Network transport for distributed tensor/pipeline parallelism.
//! Supports TCP (cross-node), POSIX shared memory (same-node, zero-copy),
//! and NCCL (NVIDIA GPU collectives over RoCE RDMA / TCP sockets).
//! RCCL (AMD ROCm) has no TransportKind variant; the CLI rejects it as unknown.

const std = @import("std");
const Allocator = std.mem.Allocator;
const c = std.c;
const posix = std.posix;

const max_peers: usize = 8;
const shm_buf_size: usize = 16 * 1024 * 1024;
const shm_region_size: usize = shm_buf_size + @sizeOf(ShmHeader);
/// Initial delay (1ms) between shm_open retries while waiting for the peer region.
const shm_peer_retry_ns: u64 = 1_000_000;
/// Maximum delay (50ms) between shm_open retries under exponential backoff.
const shm_peer_retry_max_ns: u64 = 50_000_000;
/// Total timeout (5s) while waiting for the peer to create its SHM region.
const shm_peer_timeout_ms: i64 = 5_000;
/// Fast spin iterations before yielding during SHM send/recv wait.
const shm_spin_fast: u32 = 4096;
/// Yield iterations after fast spin before falling back to short sleeps.
const shm_yield_max: u32 = 64;
/// Sleep interval (100us) once SHM spin and yield budgets are exhausted.
const shm_wait_sleep_ns: u64 = 100_000;
/// Wall-clock and virtual-time budget for an SHM send/recv wait, in milliseconds.
/// Under a clock override the wait is bounded on the virtual timeline instead,
/// identically on every host.
const shm_wait_budget_ms: i64 = 5_000;
/// Virtual time one SHM wait iteration costs under a clock override.
const shm_wait_step_ms: i64 = 1;
/// Granularity of virtual poll(2) probes, in milliseconds, under a clock override.
const poll_slice_ms: i32 = 50;
/// Maximum wall-clock wait for a TCP peer connect before failing. A blocking
/// connect(2) to an unreachable address otherwise stalls distributed startup
/// for the kernel's SYN retry window (~2 minutes).
const tcp_connect_timeout_ms: i32 = 5000;
/// Maximum wall-clock wait for an incoming peer connection. A blocking
/// accept(2) has no kernel-level bound, so the listener is polled first:
/// without this, rank 0 waits forever when the other rank never starts.
const tcp_accept_timeout_ms: i32 = 300_000;
/// Per-gap stall bound for bulk TCP peer transfers (allReduce, KV handoff,
/// point-to-point). SO_RCVTIMEO/SO_SNDTIMEO bound the gap between progress,
/// not the total transfer, so a large KV payload is never cut short while
/// bytes keep flowing; a peer that stops delivering mid-transfer fails into
/// the caller's error path instead of hanging the forward pass forever.
/// Matches the SHM wait budget (5s of no progress).
const tcp_transfer_stall_ms: i32 = 5_000;

/// Install the bulk-transfer stall bound on a freshly connected peer socket.
/// A failed setsockopt leaves the transfer untimed: warn, do not fail the
/// connection that connectPeer/acceptPeer already established.
fn setTcpTransferTimeout(fd: c_int) void {
    const ms = tcp_transfer_stall_ms;
    const tv: std.c.timeval = .{
        .sec = @intCast(@divTrunc(ms, 1000)),
        .usec = @intCast(@mod(ms, 1000) * std.time.us_per_ms),
    };
    if (c.setsockopt(fd, posix.SOL.SOCKET, posix.SO.RCVTIMEO, @ptrCast(&tv), @sizeOf(@TypeOf(tv))) != 0) {
        std.log.warn("transport: could not set TCP receive timeout on peer socket; a stalled peer transfer can block indefinitely", .{});
    }
    if (c.setsockopt(fd, posix.SOL.SOCKET, posix.SO.SNDTIMEO, @ptrCast(&tv), @sizeOf(@TypeOf(tv))) != 0) {
        std.log.warn("transport: could not set TCP send timeout on peer socket; a stalled peer transfer can block indefinitely", .{});
    }
}

const builtin = @import("builtin");
const sim_clock = @import("../sim_clock.zig");
const config = @import("../config.zig");
const peer_auth = @import("peer_auth.zig");
const shm_O_CREAT: c_int = if (builtin.target.os.tag == .macos) 0x200 else 0o100;
const shm_O_EXCL: c_int = if (builtin.target.os.tag == .macos) 0x800 else 0o200;
const shm_O_RDWR: c_int = 0o2;
const shm_PROT_RW: c_int = 0x1 | 0x2;
const shm_MAP_SHARED: c_int = 0x01;

/// Kind of tensor-parallel link between ranks.
pub const TransportKind = enum { tcp, shm, nccl };

/// SIMD-accelerated element-wise add: dst[i] += src[i] for n floats.
fn simdAddF32(dst: [*]f32, src: [*]const f32, n: usize) void {
    const V8 = @Vector(8, f32);
    var i: usize = 0;
    while (i + 8 <= n) : (i += 8) {
        dst[i..][0..8].* = @as(V8, dst[i..][0..8].*) + @as(V8, src[i..][0..8].*);
    }
    while (i < n) : (i += 1) dst[i] += src[i];
}

/// Errors a poll(2) wait can surface. Named rather than `anyerror`: an inferred
/// error set that widens to the global set propagates through every caller and
/// cannot be coerced into `model.ForwardError` at the model vtable.
const PollError = error{ AcceptFailed, ConnectFailed };

/// Owner and length of an open descriptor, read through whichever stat the
/// target exposes: Linux reaches the metadata through statx and declares no
/// `fstat`, so the two fields a peer check needs are pulled per target rather
/// than through a filled-in `Stat`.
const FdInfo = struct {
    uid: u32,
    size: u64,
};

fn fdInfo(fd: c_int) !FdInfo {
    if (comptime builtin.target.os.tag == .linux) {
        var sx: std.os.linux.Statx = undefined;
        const rc = std.os.linux.statx(fd, @ptrCast(""), std.os.linux.AT.EMPTY_PATH, std.os.linux.STATX{ .UID = true, .SIZE = true }, &sx);
        if (rc != 0) return error.StatFailed;
        return .{ .uid = sx.uid, .size = @intCast(@max(sx.size, 0)) };
    }
    var st: posix.Stat = undefined;
    if (c.fstat(fd, &st) != 0) return error.StatFailed;
    return .{ .uid = st.uid, .size = @intCast(@max(st.size, 0)) };
}

/// Poll `fd` for `events` until ready or `budget_ms` elapse on the injectable
/// clock. Returns the poll result (0 on timeout), or `poll_error` if poll(2)
/// itself fails.
///
/// On the real clock, `posix.poll` blocks for the remaining `budget_ms`
/// (capped to `i32` max) to avoid periodic wakeup overhead. Under a clock
/// override, the probe is non-blocking with a yield and `poll_slice_ms`
/// virtual advance so the timeout lands after the same number of probes on
/// every host.
fn waitReady(fd: c_int, events: @TypeOf(posix.POLL.IN), budget_ms: i64, poll_error: PollError) PollError!usize {
    const deadline = sim_clock.monoMilli() + budget_ms;
    while (true) {
        const virtual = sim_clock.isOverridden();
        const timeout_ms: i32 = if (virtual) 0 else blk: {
            const remaining = deadline - sim_clock.monoMilli();
            break :blk if (remaining <= 0) 0 else @intCast(@min(remaining, std.math.maxInt(i32)));
        };
        var pfd = [1]posix.pollfd{.{ .fd = fd, .events = events, .revents = 0 }};
        const ready = posix.poll(&pfd, timeout_ms) catch return poll_error;
        if (ready != 0) return ready;
        if (sim_clock.monoMilli() >= deadline) return 0;
        if (virtual) {
            std.Thread.yield() catch {};
            sim_clock.advanceMs(poll_slice_ms);
        }
    }
}

/// Wait until `flag` equals `want`, or return `error.Timeout` once
/// `shm_wait_budget_ms` elapses. On the real clock, uses progressive backoff
/// (short spin, yield, then 100us sleep) so fast handoffs stay syscall-free
/// while stalled peers do not burn a core. Under a clock override the bound is
/// virtual time, so the same number of iterations elapse on every host. The
/// timeout stays concrete so callers pick their own error: a `!void` inferred
/// from an `anyerror` parameter would widen every caller's error set to the
/// global one all the way up to the model vtable.
fn waitShmFlag(flag: *const std.atomic.Value(u32), want: u32) error{Timeout}!void {
    if (sim_clock.isOverridden()) {
        const deadline = sim_clock.monoMilli() + shm_wait_budget_ms;
        while (flag.load(.acquire) != want) {
            if (sim_clock.monoMilli() >= deadline) return error.Timeout;
            // Virtual time costs no wall time, so the loop would otherwise burn
            // the whole budget before the peer thread is ever scheduled. Yield
            // so the waiter stays a waiter.
            std.Thread.yield() catch {};
            sim_clock.advanceMs(shm_wait_step_ms);
        }
        return;
    }
    var spins: u32 = 0;
    while (spins < shm_spin_fast) : (spins += 1) {
        if (flag.load(.acquire) == want) return;
        std.atomic.spinLoopHint();
    }
    var yields: u32 = 0;
    while (yields < shm_yield_max) : (yields += 1) {
        if (flag.load(.acquire) == want) return;
        std.Thread.yield() catch {};
    }
    const deadline = sim_clock.monoMilli() + shm_wait_budget_ms;
    while (flag.load(.acquire) != want) {
        if (sim_clock.monoMilli() >= deadline) return error.Timeout;
        sim_clock.sleepNs(shm_wait_sleep_ns);
    }
}

// NCCL types and constants
const NcclComm = ?*anyopaque;
const NcclUniqueId = [128]u8;
const NcclResult = c_int;
const ncclSuccess: NcclResult = 0;
const ncclFloat: c_int = 7;
const ncclSum: c_int = 0;
const FnNcclGetUniqueId = *const fn (*NcclUniqueId) callconv(.c) NcclResult;
const FnNcclCommInitRank = *const fn (*NcclComm, c_int, *const NcclUniqueId, c_int) callconv(.c) NcclResult;
const FnNcclAllReduce = *const fn (*const anyopaque, *anyopaque, usize, c_int, c_int, NcclComm, ?*anyopaque) callconv(.c) NcclResult;
const FnNcclSend = *const fn (*const anyopaque, usize, c_int, c_int, NcclComm, ?*anyopaque) callconv(.c) NcclResult;
const FnNcclRecv = *const fn (*anyopaque, usize, c_int, c_int, NcclComm, ?*anyopaque) callconv(.c) NcclResult;
const FnNcclCommDestroy = *const fn (NcclComm) callconv(.c) NcclResult;
const FnNcclGroupStart = *const fn () callconv(.c) NcclResult;
const FnNcclGroupEnd = *const fn () callconv(.c) NcclResult;

/// Shared memory region header (64-byte aligned).
const ShmHeader = extern struct {
    ready: std.atomic.Value(u32) = .init(0),
    size: u32 = 0,
    _pad: [56]u8 = @splat(0),
};

/// Errors the collective and point-to-point entry points can return.
/// Named, not inferred: these calls sit in a model forward pass, and an
/// inferred set that reaches back into the model resolves to the global error
/// set, which the model vtable cannot coerce into `models.ForwardError`.
/// Every member is a member of `models.ForwardError`, so `try` composes.
pub const TransportError = error{
    /// Buffer length overflows size_t when scaled to bytes.
    BufferTooLarge,
    /// A point-to-point or collective transfer did not reach every peer.
    NotConnected,
    ShmNotConnected,
    ShmSendTimeout,
    ShmRecvTimeout,
    SendFailed,
    RecvFailed,
    NcclNotAvailable,
    NcclAllReduceFailed,
    NcclSendFailed,
    NcclRecvFailed,
    /// The CUDA driver entry points the transport needs were not loaded.
    CudaNotAvailable,
    /// cudaMalloc for the NCCL staging buffer failed.
    StagingAllocFailed,
    OutOfMemory,
    /// Peer authentication failed or no usable peer token was configured.
    PeerAuthFailed,
};

/// Network transport for distributed inference (TCP, POSIX shared memory, or NCCL).
/// TCP links require `peer_token`; `connectPeer`/`acceptPeer` refuse a link
/// without a usable token and run an HMAC challenge-response before any
/// payload byte, so an unauthenticated LAN host cannot pose as a rank.
pub const Transport = struct {
    kind: TransportKind,
    rank: u32,
    world_size: u32,
    allocator: Allocator,
    /// Shared peer secret (borrowed; caller-owned). Empty disables TCP.
    peer_token: []const u8 = "",
    tcp_fds: [max_peers]c_int = @splat(-1),
    tcp_connected: u32 = 0,
    recv_buf: ?[]f32 = null,
    // Shared memory regions: send_region for outgoing, recv_region for incoming
    shm_send: ?[*]align(64) u8 = null,
    shm_recv: ?[*]align(64) u8 = null,
    shm_send_fd: c_int = -1,
    shm_recv_fd: c_int = -1,
    shm_name_send: [32:0]u8 = @splat(0),
    shm_name_recv: [32:0]u8 = @splat(0),
    // NCCL communicator + function pointers
    nccl_comm: NcclComm = null,
    nccl_lib: ?std.DynLib = null,
    nccl_allreduce: ?FnNcclAllReduce = null,
    nccl_send: ?FnNcclSend = null,
    nccl_recv: ?FnNcclRecv = null,
    nccl_destroy: ?FnNcclCommDestroy = null,
    nccl_group_start: ?FnNcclGroupStart = null,
    nccl_group_end: ?FnNcclGroupEnd = null,
    nccl_get_unique_id: ?FnNcclGetUniqueId = null,
    nccl_comm_init_rank: ?FnNcclCommInitRank = null,
    nccl_unique_id: NcclUniqueId = undefined,
    cuda_sync: ?*const fn () callconv(.c) c_int = null,
    cuda_ctx: ?*anyopaque = null,
    cuda_ctx_set: ?*const fn (?*anyopaque) callconv(.c) c_int = null,
    cuda_mem_alloc: ?*const fn (*u64, usize) callconv(.c) c_int = null,
    cuda_mem_free: ?*const fn (u64) callconv(.c) c_int = null,
    cuda_memcpy_htod: ?*const fn (u64, *const anyopaque, usize) callconv(.c) c_int = null,
    cuda_memcpy_dtoh: ?*const fn (*anyopaque, u64, usize) callconv(.c) c_int = null,
    nccl_dev_buf: u64 = 0,
    nccl_dev_buf_size: usize = 0,
    /// Device memory for topology-aware partitioning (reserved for future use).
    local_mem: usize = 0,
    peer_mem: usize = 0,

    /// Opaque backend pointer for device pointer lookup.
    cuda_backend: ?*anyopaque = null,
    /// Function to get device pointer: fn(backend, host_ptr) -> device_ptr.
    cuda_get_dev_ptr: ?*const fn (*anyopaque, [*]const f32) u64 = null,

    /// Create a transport instance for the given backend kind, rank, and world size.
    pub fn init(allocator: Allocator, kind: TransportKind, rank: u32, world_size: u32) !Transport {
        return .{ .kind = kind, .rank = rank, .world_size = world_size, .allocator = allocator };
    }

    /// Set the shared peer secret after construction (borrowed slice).
    /// Required before any TCP `connectPeer`/`acceptPeer`; SHM ignores it.
    pub fn setPeerToken(self: *Transport, token: []const u8) void {
        self.peer_token = token;
    }

    /// Authenticated TCP handshake on a freshly connected socket.
    /// Rank 0 issues a fresh nonce and expects HMAC(nonce, "rank0"); the
    /// connector answers, then rank 0 must HMAC(nonce, "rank1") back so the
    /// connector also authenticates the listener. Either mismatch closes
    /// the link before any activation/KV byte moves.
    fn authenticateTcpLink(self: *Transport, fd: c_int, is_listener: bool) !void {
        if (!peer_auth.tokenUsable(self.peer_token)) return error.PeerAuthFailed;
        const token = std.mem.trim(u8, self.peer_token, " \t\r\n");
        if (is_listener) {
            var nonce: [peer_auth.nonce_len]u8 = undefined;
            if (!peer_auth.freshNonce(&nonce)) return error.PeerAuthFailed;
            var hello: [peer_auth.hello_magic.len + peer_auth.nonce_len]u8 = undefined;
            @memcpy(hello[0..peer_auth.hello_magic.len], peer_auth.hello_magic);
            @memcpy(hello[peer_auth.hello_magic.len..], &nonce);
            tcpSendAll(fd, &hello, hello.len) catch return error.PeerAuthFailed;
            var presented: [peer_auth.tag_len]u8 = undefined;
            tcpRecvAll(fd, &presented, presented.len) catch return error.PeerAuthFailed;
            var expected: [peer_auth.tag_len]u8 = undefined;
            peer_auth.handshakeResponse(token, &nonce, "rank0", &expected);
            if (!peer_auth.tagEql(&presented, &expected)) {
                std.log.warn("transport: peer authentication failed (bad response to challenge)", .{});
                return error.PeerAuthFailed;
            }
            var back: [peer_auth.tag_len]u8 = undefined;
            peer_auth.handshakeResponse(token, &nonce, "rank1", &back);
            tcpSendAll(fd, &back, back.len) catch return error.PeerAuthFailed;
        } else {
            var hello: [peer_auth.hello_magic.len + peer_auth.nonce_len]u8 = undefined;
            tcpRecvAll(fd, &hello, hello.len) catch return error.PeerAuthFailed;
            if (!std.mem.eql(u8, hello[0..peer_auth.hello_magic.len], peer_auth.hello_magic)) return error.PeerAuthFailed;
            var nonce: [peer_auth.nonce_len]u8 = undefined;
            @memcpy(&nonce, hello[peer_auth.hello_magic.len..]);
            var response: [peer_auth.tag_len]u8 = undefined;
            peer_auth.handshakeResponse(token, &nonce, "rank0", &response);
            tcpSendAll(fd, &response, response.len) catch return error.PeerAuthFailed;
            var presented: [peer_auth.tag_len]u8 = undefined;
            tcpRecvAll(fd, &presented, presented.len) catch return error.PeerAuthFailed;
            var expected: [peer_auth.tag_len]u8 = undefined;
            peer_auth.handshakeResponse(token, &nonce, "rank1", &expected);
            if (!peer_auth.tagEql(&presented, &expected)) {
                std.log.warn("transport: peer authentication failed (listener response mismatch)", .{});
                return error.PeerAuthFailed;
            }
        }
    }

    /// Release all resources: NCCL communicator, device staging buffer, TCP sockets,
    /// host receive buffer, and shared-memory mappings/regions.
    pub fn deinit(self: *Transport) void {
        if (self.nccl_dev_buf != 0) {
            if (self.cuda_mem_free) |free| _ = free(self.nccl_dev_buf);
        }
        if (self.nccl_comm != null) {
            if (self.nccl_destroy) |destroy| _ = destroy(self.nccl_comm);
        }
        if (self.nccl_lib) |*lib| lib.close();
        for (self.tcp_fds[0..self.tcp_connected]) |fd| {
            if (fd >= 0) _ = c.close(fd);
        }
        if (self.recv_buf) |buf| self.allocator.free(buf);
        if (self.shm_send) |ptr| _ = posix.system.munmap(@ptrCast(@alignCast(ptr)), shm_region_size);
        if (self.shm_recv) |ptr| _ = posix.system.munmap(@ptrCast(@alignCast(ptr)), shm_region_size);
        if (self.shm_send_fd >= 0) {
            _ = std.c.close(self.shm_send_fd);
            _ = std.c.shm_unlink(&self.shm_name_send);
        }
        if (self.shm_recv_fd >= 0) {
            _ = std.c.close(self.shm_recv_fd);
            _ = std.c.shm_unlink(&self.shm_name_recv);
        }
    }

    /// Open a TCP connection to a remote peer at `host`:`port` and register it.
    /// Returns `error.TooManyPeers` if the maximum peer count is reached,
    /// `error.SocketFailed`, `error.ConnectFailed`, or `error.ConnectTimeout`
    /// when the peer does not accept within `tcp_connect_timeout_ms`.
    pub fn connectPeer(self: *Transport, host: [4]u8, port: u16) !void {
        if (self.tcp_connected >= max_peers) return error.TooManyPeers;
        const fd = c.socket(std.posix.AF.INET, std.posix.SOCK.STREAM, 0);
        if (fd < 0) return error.SocketFailed;
        errdefer _ = c.close(fd);

        var addr: std.posix.sockaddr.in = .{
            .port = std.mem.nativeToBig(u16, port),
            .addr = std.mem.bytesToValue(u32, &host), // network byte order, as host[] holds it
        };

        // Non-blocking connect bounded by poll(): an unreachable address would
        // otherwise block connect(2) for the kernel's SYN retry window.
        const old_fl = c.fcntl(fd, c.F.GETFL, @as(c_int, 0));
        if (old_fl < 0) return error.ConnectFailed;
        const nonblock_bits: c_int = @bitCast(@as(u32, @bitCast(posix.O{ .NONBLOCK = true })));
        if (c.fcntl(fd, c.F.SETFL, old_fl | nonblock_bits) < 0) return error.ConnectFailed;

        if (c.connect(fd, @ptrCast(&addr), @sizeOf(@TypeOf(addr))) != 0) {
            const ready = waitReady(fd, posix.POLL.OUT, tcp_connect_timeout_ms, error.ConnectFailed) catch return error.ConnectFailed;
            if (ready == 0) return error.ConnectTimeout;
            var so_err: c_int = 0;
            var so_len: c.socklen_t = @sizeOf(c_int);
            if (c.getsockopt(fd, posix.SOL.SOCKET, posix.SO.ERROR, @ptrCast(&so_err), &so_len) != 0 or so_err != 0) {
                // Diagnostic only: the failure itself is propagated via
                // error.ConnectFailed and handled by the caller.
                std.log.warn("connectPeer({d}.{d}.{d}.{d}:{d}): connect failed (errno={d})", .{ host[0], host[1], host[2], host[3], port, so_err });
                return error.ConnectFailed;
            }
        }

        // Restore blocking mode for data transfer.
        if (c.fcntl(fd, c.F.SETFL, old_fl) < 0) return error.ConnectFailed;

        setTcpTransferTimeout(fd);
        try self.authenticateTcpLink(fd, false);
        self.tcp_fds[self.tcp_connected] = fd;
        self.tcp_connected += 1;
    }

    /// Accept an incoming TCP peer connection on `listen_fd` and register it.
    /// Returns `error.TooManyPeers` if the maximum peer count is reached,
    /// `error.AcceptTimeout` if no peer connects within `tcp_accept_timeout_ms`,
    /// or `error.AcceptFailed` if the underlying accept(2) call fails.
    pub fn acceptPeer(self: *Transport, listen_fd: c_int) !void {
        if (self.tcp_connected >= max_peers) return error.TooManyPeers;
        // A blocking accept(2) never returns when the peer never starts, which
        // strands rank 0 on a listen socket for the life of the process.
        const ready = waitReady(listen_fd, posix.POLL.IN, tcp_accept_timeout_ms, error.AcceptFailed) catch return error.AcceptFailed;
        if (ready == 0) return error.AcceptTimeout;
        var addr: std.posix.sockaddr.in = undefined;
        var addr_len: c.socklen_t = @sizeOf(@TypeOf(addr));
        const fd = c.accept(listen_fd, @ptrCast(&addr), &addr_len);
        if (fd < 0) return error.AcceptFailed;
        errdefer _ = c.close(fd);
        setTcpTransferTimeout(fd);
        try self.authenticateTcpLink(fd, true);
        self.tcp_fds[self.tcp_connected] = fd;
        self.tcp_connected += 1;
    }

    /// Set up POSIX shared memory regions for same-node IPC.
    /// Creates two shm regions: one for sending (this rank writes), one for receiving (peer writes).
    /// Rank 0 creates send=agave_0to1, opens recv=agave_1to0 (and vice versa for rank 1).
    /// Only a 2-rank pair is supported (hardcoded region names).
    pub fn setupShm(self: *Transport) !void {
        if (self.world_size != 2) return error.UnsupportedWorldSize;
        const send_name = if (self.rank == 0) "/agave_0to1" else "/agave_1to0";
        const recv_name = if (self.rank == 0) "/agave_1to0" else "/agave_0to1";
        @memset(&self.shm_name_send, 0);
        @memset(&self.shm_name_recv, 0);
        @memcpy(self.shm_name_send[0..send_name.len], send_name);
        @memcpy(self.shm_name_recv[0..recv_name.len], recv_name);

        // Remove any stale segment from a previous run, then create exclusively.
        // O_EXCL ensures we fail if an attacker pre-created the segment (CWE-367).
        _ = std.c.shm_unlink(&self.shm_name_send);
        self.shm_send_fd = std.c.shm_open(&self.shm_name_send, shm_O_CREAT | shm_O_EXCL | shm_O_RDWR, @as(c.mode_t, 0o600));
        if (self.shm_send_fd < 0) return error.ShmOpenFailed;
        errdefer {
            _ = std.c.close(self.shm_send_fd);
            _ = std.c.shm_unlink(&self.shm_name_send);
            self.shm_send_fd = -1;
        }
        if (std.c.ftruncate(self.shm_send_fd, @intCast(shm_region_size)) < 0) return error.ShmOpenFailed;
        const send_ptr = posix.system.mmap(null, shm_region_size, @bitCast(shm_PROT_RW), @bitCast(shm_MAP_SHARED), self.shm_send_fd, 0);
        if (send_ptr == posix.system.MAP_FAILED) return error.ShmMmapFailed;
        self.shm_send = @ptrCast(@alignCast(send_ptr));
        errdefer {
            _ = posix.system.munmap(@ptrCast(@alignCast(self.shm_send.?)), shm_region_size);
            self.shm_send = null;
        }
        // Zero the header
        const send_hdr: *ShmHeader = @ptrCast(@alignCast(self.shm_send.?));
        send_hdr.ready.store(0, .release);
        send_hdr.size = 0;

        // Wait for peer to create their send region (our recv), then open it
        const peer_deadline = sim_clock.monoMilli() + shm_peer_timeout_ms;
        var delay_ns: u64 = shm_peer_retry_ns;
        while (true) {
            self.shm_recv_fd = std.c.shm_open(&self.shm_name_recv, shm_O_RDWR, @as(c.mode_t, 0o600));
            if (self.shm_recv_fd >= 0) break;
            const remaining_ms = peer_deadline - sim_clock.monoMilli();
            if (remaining_ms <= 0) break;
            const sleep_ns = @min(delay_ns, @as(u64, @intCast(remaining_ms)) * std.time.ns_per_ms);
            // sim_clock: under override advances virtual time and returns immediately.
            sim_clock.sleepNs(sleep_ns);
            delay_ns = @min(delay_ns * 2, shm_peer_retry_max_ns);
        }
        if (self.shm_recv_fd < 0) return error.ShmPeerTimeout;
        errdefer {
            _ = std.c.close(self.shm_recv_fd);
            self.shm_recv_fd = -1;
        }
        // The peer names a fixed region, so a same-user process can pre-create
        // it. Verify the segment is ours and long enough before mapping it: a
        // short segment would fault (SIGBUS) on the first write past its end.
        const info = fdInfo(self.shm_recv_fd) catch return error.ShmOpenFailed;
        if (info.uid != std.c.geteuid()) {
            std.log.err("shm: {s} is not owned by this user, refusing to map it", .{recv_name});
            return error.ShmOpenFailed;
        }
        if (info.size < shm_region_size) {
            std.log.err("shm: {s} is {d} bytes, need {d}", .{ recv_name, info.size, shm_region_size });
            return error.ShmOpenFailed;
        }
        const recv_ptr = posix.system.mmap(null, shm_region_size, @bitCast(shm_PROT_RW), @bitCast(shm_MAP_SHARED), self.shm_recv_fd, 0);
        if (recv_ptr == posix.system.MAP_FAILED) return error.ShmMmapFailed;
        self.shm_recv = @ptrCast(@alignCast(recv_ptr));
        std.log.info("shm: connected ({s} → {s})", .{ send_name, recv_name });
    }

    fn shmSend(self: *Transport, data: [*]const u8, byte_len: usize) TransportError!void {
        // A runtime check, not an assert: ReleaseFast drops asserts, and the
        // copy below would then run past the mapped region.
        if (byte_len > shm_buf_size) return error.BufferTooLarge;
        const send = self.shm_send orelse return error.ShmNotConnected;
        const hdr: *ShmHeader = @ptrCast(@alignCast(send));
        // Wait until the receiver consumed the previous message (bounded so a
        // peer crash cannot hang this rank).
        waitShmFlag(&hdr.ready, 0) catch return error.ShmSendTimeout;
        const payload = send + @sizeOf(ShmHeader);
        @memcpy(payload[0..byte_len], data[0..byte_len]);
        hdr.size = @intCast(byte_len);
        hdr.ready.store(1, .release);
    }

    fn shmRecv(self: *Transport, data: [*]u8, byte_len: usize) TransportError!void {
        if (byte_len > shm_buf_size) return error.BufferTooLarge;
        const recv = self.shm_recv orelse return error.ShmNotConnected;
        const hdr: *ShmHeader = @ptrCast(@alignCast(recv));
        // Wait until the sender has data ready (bounded so a peer crash cannot
        // hang this rank).
        waitShmFlag(&hdr.ready, 1) catch return error.ShmRecvTimeout;
        const payload = recv + @sizeOf(ShmHeader);
        @memcpy(data[0..byte_len], payload[0..byte_len]);
        hdr.ready.store(0, .release);
    }

    /// Initialize NCCL communicator. Requires TCP connection for unique ID exchange.
    /// Call after connectPeer/acceptPeer establishes TCP link.
    pub fn setupNccl(self: *Transport) !void {
        var lib = @import("../dynlib.zig").open("libnccl.so.2") orelse
            @import("../dynlib.zig").open("libnccl.so") orelse
            return error.NcclNotAvailable;
        errdefer lib.close();

        const getUniqueId = lib.lookup(FnNcclGetUniqueId, "ncclGetUniqueId") orelse return error.NcclNotAvailable;
        const commInitRank = lib.lookup(FnNcclCommInitRank, "ncclCommInitRank") orelse return error.NcclNotAvailable;
        self.nccl_allreduce = lib.lookup(FnNcclAllReduce, "ncclAllReduce");
        self.nccl_send = lib.lookup(FnNcclSend, "ncclSend");
        self.nccl_recv = lib.lookup(FnNcclRecv, "ncclRecv");
        self.nccl_destroy = lib.lookup(FnNcclCommDestroy, "ncclCommDestroy");
        self.nccl_group_start = lib.lookup(FnNcclGroupStart, "ncclGroupStart");
        self.nccl_group_end = lib.lookup(FnNcclGroupEnd, "ncclGroupEnd");

        if (self.nccl_allreduce == null) return error.NcclNotAvailable;
        self.nccl_get_unique_id = getUniqueId;
        self.nccl_comm_init_rank = commInitRank;

        // Exchange unique ID over TCP (both ranks must do this synchronously)
        if (self.rank == 0) {
            if (getUniqueId(&self.nccl_unique_id) != ncclSuccess) return error.NcclInitFailed;
            const id_bytes: [*]const u8 = @ptrCast(&self.nccl_unique_id);
            var sent: usize = 0;
            while (sent < @sizeOf(NcclUniqueId)) {
                const rc = c.send(self.tcp_fds[0], id_bytes + sent, @sizeOf(NcclUniqueId) - sent, 0);
                if (rc <= 0) return error.NcclInitFailed;
                sent += @intCast(rc);
            }
        } else {
            const id_bytes: [*]u8 = @ptrCast(&self.nccl_unique_id);
            var got: usize = 0;
            while (got < @sizeOf(NcclUniqueId)) {
                const rc = c.recv(self.tcp_fds[0], id_bytes + got, @sizeOf(NcclUniqueId) - got, 0);
                if (rc <= 0) return error.NcclInitFailed;
                got += @intCast(rc);
            }
        }

        self.nccl_lib = lib;

        // Query NCCL version for display
        const FnNcclGetVersion = *const fn (*c_int) callconv(.c) NcclResult;
        var nccl_ver: c_int = 0;
        if (lib.lookup(FnNcclGetVersion, "ncclGetVersion")) |getVer| _ = getVer(&nccl_ver);
        const major = @as(u32, @intCast(nccl_ver)) / 10000;
        const minor = (@as(u32, @intCast(nccl_ver)) % 10000) / 100;
        const patch = @as(u32, @intCast(nccl_ver)) % 100;
        std.log.info("NCCL: rank {d}/{d} ready, v{d}.{d}.{d}, deferred init, ID exchanged over TCP fd={d}", .{
            self.rank, self.world_size, major, minor, patch, self.tcp_fds[0],
        });

        // Log NCCL environment variables for debugging transport selection
        const nccl_env_vars = [_][]const u8{
            "NCCL_SOCKET_IFNAME", "NCCL_IB_HCA",          "NCCL_IB_GID_INDEX",
            "NCCL_NET_GDR_LEVEL", "NCCL_IB_AR_THRESHOLD", "NCCL_IB_PCI_RELAXED_ORDERING",
            "NCCL_IB_TIMEOUT",    "NCCL_IB_RETRY_CNT",    "NCCL_DEBUG",
            "NCCL_P2P_LEVEL",     "NCCL_SHM_DISABLE",     "NCCL_ALGO",
            "NCCL_PROTO",         "NCCL_CROSS_NIC",       "NCCL_NET_GDR_READ",
            "NCCL_BUFFSIZE",      "NCCL_NTHREADS",
        };
        for (nccl_env_vars) |name| {
            if (config.getenv(name)) |val| {
                std.log.info("NCCL env: {s}={s}", .{ name, val });
            }
        }
    }

    /// Lazily initialize NCCL communicator. Called on first NCCL operation.
    /// Not thread-safe, callers must ensure single-threaded access per rank.
    pub fn ensureNcclComm(self: *Transport) void {
        if (self.nccl_comm != null) return;
        if (self.kind != .nccl) return;
        if (self.nccl_comm_init_rank) |initRank| {
            // Set CUDA context current BEFORE ncclCommInitRank
            if (self.cuda_ctx_set) |setCtx| _ = setCtx(self.cuda_ctx);
            std.log.info("NCCL: rank {d} calling ncclCommInitRank (cuda_ctx={})", .{
                self.rank, self.cuda_ctx != null,
            });
            const rc = initRank(&self.nccl_comm, @intCast(self.world_size), &self.nccl_unique_id, @intCast(self.rank));
            if (rc != ncclSuccess) {
                std.log.warn("NCCL ncclCommInitRank failed: rc={d} (cuda_ctx={}, cuda_mem_alloc={})", .{
                    rc, self.cuda_ctx != null, self.cuda_mem_alloc != null,
                });
                self.kind = .tcp;
                return;
            }
            // Restore context after NCCL init (may have changed it)
            if (self.cuda_ctx_set) |setCtx| _ = setCtx(self.cuda_ctx);
            // Query NCCL comm details
            const FnCommCount = *const fn (NcclComm, *c_int) callconv(.c) NcclResult;
            const FnCommCuDevice = *const fn (NcclComm, *c_int) callconv(.c) NcclResult;
            if (self.nccl_lib) |*lib| {
                var comm_count: c_int = 0;
                var comm_dev: c_int = -1;
                if (lib.lookup(FnCommCount, "ncclCommCount")) |f| _ = f(self.nccl_comm, &comm_count);
                if (lib.lookup(FnCommCuDevice, "ncclCommCuDevice")) |f| _ = f(self.nccl_comm, &comm_dev);
                std.log.info("NCCL: comm nranks={d} cuda_dev={d}", .{ comm_count, comm_dev });
            }
            std.log.info("NCCL: rank {d}/{d} communicator ready (group_ops={}, dev_buf={})", .{
                self.rank,                     self.world_size,
                self.nccl_group_start != null, self.nccl_dev_buf != 0,
            });
        }
    }

    /// Sum-reduce `n` floats in `buf` across all peers (in-place).
    /// Dispatches to NCCL (GPU-direct or staging), SHM, or TCP depending on transport kind.
    /// Falls back to TCP when the NCCL communicator is unavailable.
    pub fn allReduceAdd(self: *Transport, buf: [*]f32, n: usize) TransportError!void {
        if (self.kind == .nccl) {
            self.ensureNcclComm();
            if (self.nccl_comm == null) {
                // ensureNcclComm sets kind=.tcp on failure, fall through to TCP path
                if (self.tcp_connected > 0) return self.tcpAllReduce(buf, n);
                // No peer: returning here would leave buf un-reduced and report
                // success, so the split silently disagrees with the other rank.
                return error.NotConnected;
            }
            // Get CUDA device pointer, if buf is dirty on device, use it directly.
            // If stale (CPU fallback wrote to host), fall back to TCP for this call.
            const dptr: u64 = if (self.cuda_get_dev_ptr) |getPtr|
                if (self.cuda_backend) |be| getPtr(be, buf) else 0
            else
                0;
            if (dptr != 0) {
                // GPU path: allReduce directly on device memory (fastest)
                const allreduce = self.nccl_allreduce orelse return error.NcclNotAvailable;
                const rc = allreduce(@ptrFromInt(dptr), @ptrFromInt(dptr), n, ncclFloat, ncclSum, self.nccl_comm, null);
                if (rc != ncclSuccess) {
                    std.log.err("NCCL allReduce (GPU) failed: rc={d}", .{rc});
                    return error.NcclAllReduceFailed;
                }
            } else {
                // CPU fallback wrote to host, upload to device staging, NCCL allReduce, download
                if (self.cuda_sync) |sync| _ = sync();
                const byte_len = std.math.mul(usize, n, @sizeOf(f32)) catch return error.BufferTooLarge;
                try self.ensureStagingBuf(byte_len);
                if (self.cuda_memcpy_htod) |htod| _ = htod(self.nccl_dev_buf, @ptrCast(buf), byte_len);
                const allreduce = self.nccl_allreduce orelse return error.NcclNotAvailable;
                const rc = allreduce(@ptrFromInt(self.nccl_dev_buf), @ptrFromInt(self.nccl_dev_buf), n, ncclFloat, ncclSum, self.nccl_comm, null);
                if (rc != ncclSuccess) {
                    std.log.err("NCCL allReduce (staging) failed: rc={d}", .{rc});
                    return error.NcclAllReduceFailed;
                }
                if (self.cuda_sync) |sync| _ = sync();
                if (self.cuda_memcpy_dtoh) |dtoh| _ = dtoh(@ptrCast(buf), self.nccl_dev_buf, byte_len);
            }
            return;
        }
        if (self.kind == .shm) {
            const byte_len = std.math.mul(usize, n, @sizeOf(f32)) catch return error.BufferTooLarge;
            if (byte_len > shm_buf_size) return error.BufferTooLarge;
            const recv = try self.ensureRecvBuf(n);
            try self.shmSend(@ptrCast(buf), byte_len);
            try self.shmRecv(@ptrCast(recv.ptr), byte_len);
            simdAddF32(buf, recv.ptr, n);
            return;
        }
        // A TCP transport with no peer cannot reduce anything: say so instead
        // of returning an unreduced buffer as if the sum had happened.
        if (self.tcp_connected > 0) try self.tcpAllReduce(buf, n) else return error.NotConnected;
    }

    fn tcpAllReduce(self: *Transport, buf: [*]f32, n: usize) !void {
        if (self.tcp_connected == 0) return;
        const byte_len = std.math.mul(usize, n, @sizeOf(f32)) catch return error.BufferTooLarge;

        const recv = self.ensureRecvBuf(n) catch |err| {
            std.log.err("tcpAllReduce: recv buffer allocation failed ({d} floats): {t}", .{ n, err });
            return err;
        };
        const fd = self.tcp_fds[0];
        const buf_u8: [*]const u8 = @ptrCast(buf);
        const recv_u8: [*]u8 = @ptrCast(recv.ptr);

        // Rank-based ordering prevents deadlock: rank 0 sends first, rank 1
        // recvs first. For any payload size, one side is
        // always draining data while the other is producing it.
        if (self.rank == 0) {
            try tcpSendAll(fd, buf_u8, byte_len);
            try tcpRecvAll(fd, recv_u8, byte_len);
        } else {
            try tcpRecvAll(fd, recv_u8, byte_len);
            try tcpSendAll(fd, buf_u8, byte_len);
        }
        // Sum
        simdAddF32(buf, recv.ptr, n);
    }

    fn tcpSendAll(fd: c_int, data: [*]const u8, len: usize) !void {
        var sent: usize = 0;
        while (sent < len) {
            const rc = c.send(fd, data + sent, len - sent, 0);
            if (rc <= 0) {
                std.log.err("tcpAllReduce: send failed at {d}/{d} bytes", .{ sent, len });
                return error.SendFailed;
            }
            sent += @intCast(rc);
        }
    }

    fn tcpRecvAll(fd: c_int, data: [*]u8, len: usize) !void {
        var got: usize = 0;
        while (got < len) {
            const rc = c.recv(fd, data + got, len - got, 0);
            if (rc <= 0) {
                std.log.err("tcpAllReduce: recv failed at {d}/{d} bytes", .{ got, len });
                return error.RecvFailed;
            }
            got += @intCast(rc);
        }
    }

    /// Point-to-point send: send buffer to peer.
    pub fn sendBuf(self: *Transport, buf: [*]const f32, n: usize) TransportError!void {
        const byte_len = std.math.mul(usize, n, @sizeOf(f32)) catch return error.BufferTooLarge;
        if (self.kind == .nccl and self.nccl_send != null) {
            self.ensureNcclComm();
            if (self.nccl_comm == null) {
                return self.tcpSend(buf, byte_len);
            }
            const peer: c_int = if (self.rank == 0) 1 else 0;
            // Try device pointer first (avoids host→device copy)
            const dptr: u64 = if (self.cuda_get_dev_ptr) |getPtr|
                if (self.cuda_backend) |be| getPtr(be, buf) else 0
            else
                0;
            if (dptr != 0) {
                const rc = self.nccl_send.?(@ptrFromInt(dptr), n, ncclFloat, peer, self.nccl_comm, null);
                if (rc != ncclSuccess) return error.NcclSendFailed;
            } else {
                // Host staging: upload then send
                try self.ensureStagingBuf(byte_len);
                if (self.cuda_memcpy_htod) |htod| _ = htod(self.nccl_dev_buf, @ptrCast(buf), byte_len);
                const rc = self.nccl_send.?(@ptrFromInt(self.nccl_dev_buf), n, ncclFloat, peer, self.nccl_comm, null);
                if (rc != ncclSuccess) return error.NcclSendFailed;
            }
            // Single sync after all sends (not per-send)
            if (self.cuda_sync) |sync| _ = sync();
            return;
        }
        if (self.kind == .shm) {
            return self.shmSend(@ptrCast(buf), byte_len);
        }
        return self.tcpSend(buf, byte_len);
    }

    /// Batched send: send multiple buffers sequentially.
    pub fn sendBufs(self: *Transport, bufs: []const [*]const f32, lens: []const usize) TransportError!void {
        for (bufs, lens) |buf, n| try self.sendBuf(buf, n);
    }

    /// Batched recv: receive multiple buffers sequentially.
    pub fn recvBufs(self: *Transport, bufs: []const [*]f32, lens: []const usize) TransportError!void {
        for (bufs, lens) |buf, n| try self.recvBuf(buf, n);
    }

    fn ensureRecvBuf(self: *Transport, n: usize) ![]f32 {
        if (self.recv_buf == null or self.recv_buf.?.len < n) {
            // Drop the stale pointer before freeing: an allocation failure must
            // not leave a freed slice in the field for deinit to free again.
            if (self.recv_buf) |old| {
                self.recv_buf = null;
                self.allocator.free(old);
            }
            self.recv_buf = try self.allocator.alloc(f32, n);
        }
        return self.recv_buf.?;
    }

    /// Ensure the NCCL staging buffer holds at least `byte_len` bytes of device memory.
    fn ensureStagingBuf(self: *Transport, byte_len: usize) !void {
        if (self.nccl_dev_buf_size >= byte_len and self.nccl_dev_buf != 0) return;
        if (self.nccl_dev_buf != 0) {
            if (self.cuda_mem_free) |free| _ = free(self.nccl_dev_buf);
            self.nccl_dev_buf = 0;
            self.nccl_dev_buf_size = 0;
        }
        const alloc = self.cuda_mem_alloc orelse return error.CudaNotAvailable;
        const rc = alloc(&self.nccl_dev_buf, byte_len);
        if (rc != 0) {
            std.log.err("ensureStagingBuf: cuda_mem_alloc failed: rc={d}", .{rc});
            self.nccl_dev_buf = 0;
            self.nccl_dev_buf_size = 0;
            return error.StagingAllocFailed;
        }
        self.nccl_dev_buf_size = byte_len;
    }

    fn tcpSend(self: *Transport, buf: [*]const f32, byte_len: usize) !void {
        if (self.tcp_connected == 0) return error.NotConnected;
        const fd = self.tcp_fds[0];
        const data: [*]const u8 = @ptrCast(buf);
        var sent: usize = 0;
        while (sent < byte_len) {
            const rc = c.send(fd, data + sent, byte_len - sent, 0);
            if (rc <= 0) {
                std.log.err("tcpSend: failed at {d}/{d} bytes", .{ sent, byte_len });
                return error.SendFailed;
            }
            sent += @intCast(rc);
        }
    }

    /// Receive `n` floats from the peer into `buf`.
    /// Uses NCCL point-to-point recv (with device staging), SHM, or TCP
    /// depending on transport kind. Falls back to TCP when NCCL is unavailable.
    pub fn recvBuf(self: *Transport, buf: [*]f32, n: usize) TransportError!void {
        const byte_len = std.math.mul(usize, n, @sizeOf(f32)) catch return error.BufferTooLarge;
        if (self.kind == .nccl and self.nccl_recv != null) {
            self.ensureNcclComm();
            if (self.nccl_comm == null) {
                return self.tcpRecv(buf, byte_len);
            }
            const peer: c_int = if (self.rank == 0) 1 else 0;
            try self.ensureStagingBuf(byte_len);
            if (self.cuda_memcpy_dtoh == null) return error.CudaNotAvailable;
            const rc = self.nccl_recv.?(@ptrFromInt(self.nccl_dev_buf), n, ncclFloat, peer, self.nccl_comm, null);
            if (rc != ncclSuccess) return error.NcclRecvFailed;
            if (self.cuda_sync) |sync| _ = sync();
            if (self.cuda_memcpy_dtoh) |dtoh| _ = dtoh(@ptrCast(buf), self.nccl_dev_buf, byte_len);
            return;
        }
        if (self.kind == .shm) {
            return self.shmRecv(@ptrCast(buf), byte_len);
        }
        return self.tcpRecv(buf, byte_len);
    }

    fn tcpRecv(self: *Transport, buf: [*]f32, byte_len: usize) !void {
        if (self.tcp_connected == 0) return error.NotConnected;
        const fd = self.tcp_fds[0];
        const data: [*]u8 = @ptrCast(buf);
        var got: usize = 0;
        while (got < byte_len) {
            const rc = c.recv(fd, data + got, byte_len - got, 0);
            if (rc <= 0) {
                std.log.err("tcpRecv: failed at {d}/{d} bytes", .{ got, byte_len });
                return error.RecvFailed;
            }
            got += @intCast(rc);
        }
    }
};

// ── Tests ──────────────────────────────────────────────────────

test "simdAddF32 basic" {
    var dst = [_]f32{ 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0 };
    const src = [_]f32{ 10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0 };
    simdAddF32(&dst, &src, 8);
    try std.testing.expectApproxEqAbs(@as(f32, 11.0), dst[0], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 88.0), dst[7], 1e-6);
}

test "simdAddF32 non-aligned" {
    var dst = [_]f32{ 1.0, 2.0, 3.0 };
    const src = [_]f32{ 10.0, 20.0, 30.0 };
    simdAddF32(&dst, &src, 3);
    try std.testing.expectApproxEqAbs(@as(f32, 11.0), dst[0], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 33.0), dst[2], 1e-6);
}

test "simdAddF32 large" {
    var dst: [100]f32 = undefined;
    var src: [100]f32 = undefined;
    for (0..100) |i| {
        dst[i] = @floatFromInt(i);
        src[i] = 1.0;
    }
    simdAddF32(&dst, &src, 100);
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), dst[0], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 100.0), dst[99], 1e-6);
}

test "simdAddF32 zero length" {
    var dst = [_]f32{42.0};
    const src = [_]f32{99.0};
    simdAddF32(&dst, &src, 0);
    try std.testing.expectApproxEqAbs(@as(f32, 42.0), dst[0], 1e-6);
}

test "simdAddF32 partial SIMD width" {
    // 11 elements: 1 full SIMD pass (8) + 3 scalar tail
    var dst: [11]f32 = undefined;
    var src: [11]f32 = undefined;
    for (0..11) |i| {
        dst[i] = @floatFromInt(i * 2);
        src[i] = @floatFromInt(i);
    }
    simdAddF32(&dst, &src, 11);
    for (0..11) |i| {
        const expected: f32 = @floatFromInt(i * 3);
        try std.testing.expectApproxEqAbs(expected, dst[i], 1e-6);
    }
}

fn f32SameBitsT(a: f32, b: f32) bool {
    if (std.math.isNan(a) and std.math.isNan(b)) return true;
    return @as(u32, @bitCast(a)) == @as(u32, @bitCast(b));
}

test "simdAddF32 lanes keep scalar bits on random and edge inputs" {
    var prng = std.Random.DefaultPrng.init(4242);
    const rand = prng.random();
    const lens = [_]usize{ 0, 1, 7, 8, 9, 11, 16, 17, 100 };
    for (lens) |n| {
        var dst: [100]f32 = undefined;
        var src: [100]f32 = undefined;
        var want: [100]f32 = undefined;
        for (0..n) |i| {
            const pick = rand.int(u8) % 10;
            dst[i] = switch (pick) {
                0 => 0.0,
                1 => -0.0,
                2 => std.math.inf(f32),
                3 => -std.math.inf(f32),
                4 => 1.0e30,
                5 => -1.0e30,
                else => rand.float(f32) * 200.0 - 100.0,
            };
            src[i] = switch (rand.int(u8) % 10) {
                0 => 0.0,
                1 => -0.0,
                2 => std.math.nan(f32),
                else => rand.float(f32) * 200.0 - 100.0,
            };
            want[i] = dst[i] + src[i];
        }
        for (n..100) |i| {
            dst[i] = 555.0;
            src[i] = 666.0;
            want[i] = 555.0;
        }
        simdAddF32(&dst, &src, n);
        for (0..100) |i| {
            try std.testing.expect(f32SameBitsT(want[i], dst[i]));
        }
    }
}

test "NCCL env names are read through the shared config accessor" {
    try std.testing.expectEqual(@as(?[]const u8, null), config.getenv("AGAVE_TEST_NONEXISTENT_ENV_VAR_12345"));
}

test "shm wait times out on virtual time, not host speed" {
    defer sim_clock.setOverrideMs(null);
    sim_clock.setOverrideMs(1_000);

    var flag: std.atomic.Value(u32) = .init(0);
    // A flag stuck at the wrong value burns exactly the virtual budget, so a
    // replay reaches the timeout after the same simulated duration regardless
    // of how fast the host spins.
    try std.testing.expectError(error.Timeout, waitShmFlag(&flag, 1));
    try std.testing.expectEqual(1_000 + shm_wait_budget_ms, sim_clock.monoMilli());

    // A flag already at the target returns without advancing time.
    flag.store(1, .release);
    const before = sim_clock.monoMilli();
    try waitShmFlag(&flag, 1);
    try std.testing.expectEqual(before, sim_clock.monoMilli());
}

test "shm wait returns as soon as the flag is set under override" {
    defer sim_clock.setOverrideMs(null);
    sim_clock.setOverrideMs(1_000);

    var flag: std.atomic.Value(u32) = .init(0);
    var started: std.atomic.Value(bool) = .init(false);
    const Watcher = struct {
        fn run(f: *std.atomic.Value(u32), s: *std.atomic.Value(bool)) void {
            s.store(true, .release);
            f.store(1, .release);
        }
    };
    const t = try std.Thread.spawn(.{}, Watcher.run, .{ &flag, &started });
    defer t.join();
    while (!started.load(.acquire)) std.atomic.spinLoopHint();
    try waitShmFlag(&flag, 1);
    try std.testing.expect(sim_clock.monoMilli() - 1_000 <= shm_wait_budget_ms);
}

test "poll wait times out on virtual time" {
    defer sim_clock.setOverrideMs(null);
    sim_clock.setOverrideMs(1_000);

    // A listening socket with no peer connection is never readable, so the
    // wait can only end at the virtual deadline. Without the override-aware
    // probe this would block poll_slice_ms of wall time per iteration.
    const fd = c.socket(posix.AF.INET, posix.SOCK.STREAM, 0);
    try std.testing.expect(fd >= 0);
    defer _ = c.close(fd);
    var addr: posix.sockaddr.in = .{
        .port = std.mem.nativeToBig(u16, 0),
        .addr = 0,
    };
    try std.testing.expectEqual(@as(c_int, 0), c.bind(fd, @ptrCast(&addr), @sizeOf(@TypeOf(addr))));
    try std.testing.expectEqual(@as(c_int, 0), c.listen(fd, 1));

    const ready = try waitReady(fd, posix.POLL.IN, 1_000, error.AcceptFailed);
    try std.testing.expectEqual(@as(usize, 0), ready);
    try std.testing.expectEqual(1_000 + 1_000, sim_clock.monoMilli());
}

test "TransportKind enum has all expected variants" {
    // Tag names must match the public transport surface (not tautological self-equality).
    const info = @typeInfo(TransportKind).@"enum";
    const fields = info.field_names;
    try std.testing.expectEqual(@as(usize, 3), fields.len);
    try std.testing.expectEqualStrings("tcp", @tagName(TransportKind.tcp));
    try std.testing.expectEqualStrings("shm", @tagName(TransportKind.shm));
    try std.testing.expectEqualStrings("nccl", @tagName(TransportKind.nccl));
    // Every declared field name must be one of the known kinds.
    inline for (info.field_names, info.field_values) |field_name, field_value| {
        const kind: TransportKind = @fromBackingInt(@intCast(field_value));
        try std.testing.expectEqualStrings(field_name, @tagName(kind));
    }
}

test "Transport.init tcp" {
    const allocator = std.testing.allocator;
    var t = try Transport.init(allocator, .tcp, 0, 2);
    defer t.deinit();
    try std.testing.expectEqual(TransportKind.tcp, t.kind);
    try std.testing.expectEqual(@as(u32, 0), t.rank);
    try std.testing.expectEqual(@as(u32, 2), t.world_size);
    try std.testing.expectEqual(@as(u32, 0), t.tcp_connected);
}

test "Transport.init shm" {
    const allocator = std.testing.allocator;
    var t = try Transport.init(allocator, .shm, 1, 2);
    defer t.deinit();
    try std.testing.expectEqual(TransportKind.shm, t.kind);
    try std.testing.expectEqual(@as(u32, 1), t.rank);
}

test "Transport: empty batch paths are no-ops when unconnected" {
    const allocator = std.testing.allocator;
    var t = try Transport.init(allocator, .tcp, 0, 2);
    defer t.deinit();
    // Empty batch paths must be no-ops on an unconnected transport.
    const empty_send: []const [*]const f32 = &.{};
    const empty_recv: []const [*]f32 = &.{};
    const empty_lens: []const usize = &.{};
    try t.sendBufs(empty_send, empty_lens);
    try t.recvBufs(empty_recv, empty_lens);
    try std.testing.expectEqual(@as(u32, 0), t.tcp_connected);
}

test "Transport.setupShm rejects non-pair world_size" {
    const allocator = std.testing.allocator;
    var t = try Transport.init(allocator, .shm, 0, 4);
    defer t.deinit();
    try std.testing.expectError(error.UnsupportedWorldSize, t.setupShm());
}

test "Transport.init nccl" {
    const allocator = std.testing.allocator;
    var t = try Transport.init(allocator, .nccl, 0, 2);
    defer t.deinit();
    try std.testing.expectEqual(TransportKind.nccl, t.kind);
    try std.testing.expectEqual(@as(u32, 0), t.rank);
    try std.testing.expectEqual(@as(u32, 2), t.world_size);
    try std.testing.expectEqual(@as(u32, 0), t.tcp_connected);
    // NCCL comm should be null until ensureNcclComm is called
    try std.testing.expectEqual(@as(NcclComm, null), t.nccl_comm);
}

test "fuzz: all transport functions" {
    sim_clock.setOverrideMs(0);
    defer sim_clock.setOverrideMs(null);
    try std.testing.fuzz({}, struct {
        fn f(_: void, smith: *std.testing.Smith) !void {
            const allocator = std.testing.allocator;

            // ── TransportKind enum coverage ──
            const kind_idx = smith.valueWithHash(u8, 0) % 4;
            const kind: TransportKind = @fromBackingInt(@intCast(kind_idx));
            _ = @tagName(kind);

            // ── Transport.init ──
            const rank = smith.valueWithHash(u32, 1) % 4;
            const world_size = smith.valueWithHash(u32, 2) % 8 + 1;
            var t = Transport.init(allocator, kind, rank, world_size) catch return;
            defer t.deinit(); // exercises deinit on every path

            // ── connectPeer (will fail, no listener, exercises error path) ──
            const host = [4]u8{ 127, 0, 0, 1 };
            const port = smith.valueWithHash(u16, 7) | 1024;
            t.connectPeer(host, port) catch {};

            // ── acceptPeer (invalid fd, exercises error path) ──
            const bad_fd = smith.valueWithHash(c_int, 8);
            t.acceptPeer(bad_fd) catch {};

            // ── setupShm (will fail in test env, no peer) ──
            t.setupShm() catch {};

            // ── setupNccl (will fail, no libnccl) ──
            t.setupNccl() catch {};

            // ── ensureNcclComm (no-op without nccl_comm_init_rank) ──
            t.ensureNcclComm();

            // ── allReduceAdd (no peers connected, early-return paths) ──
            const n = smith.valueWithHash(u8, 9) % 32 + 1;
            var buf: [32]f32 = undefined;
            for (0..32) |i| buf[i] = @floatFromInt(i);
            t.allReduceAdd(&buf, @intCast(n)) catch {};

            // ── sendBuf (no peers, error path) ──
            const send_n = smith.valueWithHash(u8, 10) % 16 + 1;
            t.sendBuf(@ptrCast(&buf), @intCast(send_n)) catch {};

            // ── recvBuf (no peers, error path) ──
            var recv_area: [32]f32 = @splat(0.0);
            const recv_n = smith.valueWithHash(u8, 11) % 16 + 1;
            t.recvBuf(@ptrCast(&recv_area), @intCast(recv_n)) catch {};

            // ── sendBufs (batched, no peers) ──
            const ptr0: [*]const f32 = @ptrCast(&buf);
            const ptrs = [_][*]const f32{ptr0};
            const lens = [_]usize{@intCast(send_n)};
            t.sendBufs(&ptrs, &lens) catch {};

            // ── recvBufs (batched, no peers) ──
            const rptr0: [*]f32 = @ptrCast(&recv_area);
            const rptrs = [_][*]f32{rptr0};
            const rlens = [_]usize{@intCast(recv_n)};
            t.recvBufs(&rptrs, &rlens) catch {};
        }
    }.f, .{});
}

test "Transport.allReduceAdd reports success after the TCP fallback reduces" {
    // An .nccl transport with no NCCL library never gets a communicator, so
    // allReduceAdd falls back to TCP and must return the reduced sum.
    const allocator = std.testing.allocator;
    var fds: [2]c.fd_t = undefined;
    try std.testing.expectEqual(@as(c_int, 0), c.socketpair(c.AF.UNIX, c.SOCK.STREAM, 0, &fds));
    defer _ = c.close(fds[1]);
    var t = try Transport.init(allocator, .nccl, 0, 2);
    defer t.deinit();
    t.tcp_fds[0] = fds[0];
    t.tcp_connected = 1;

    // Queue the peer's contribution so rank 0's send-then-recv completes on one thread.
    const peer = [_]f32{ 10, 20, 30, 40 };
    const peer_bytes = std.mem.asBytes(&peer);
    try std.testing.expectEqual(@as(isize, peer_bytes.len), c.write(fds[1], peer_bytes, peer_bytes.len));

    var buf = [_]f32{ 1, 2, 3, 4 };
    try t.allReduceAdd(&buf, buf.len);
    try std.testing.expectEqualSlices(f32, &.{ 11, 22, 33, 44 }, &buf);

    var sent: [4]f32 = undefined;
    const sent_bytes = std.mem.asBytes(&sent);
    try std.testing.expectEqual(@as(isize, sent_bytes.len), c.read(fds[1], sent_bytes, sent_bytes.len));
    try std.testing.expectEqualSlices(f32, &.{ 1, 2, 3, 4 }, &sent);
}

test "Transport shm send and recv reject payloads larger than the region" {
    const allocator = std.testing.allocator;
    var t = try Transport.init(allocator, .shm, 0, 2);
    defer t.deinit();
    var dummy = [_]f32{0};
    const too_many = shm_buf_size / @sizeOf(f32) + 1;
    try std.testing.expectError(error.BufferTooLarge, t.sendBuf(&dummy, too_many));
    try std.testing.expectError(error.BufferTooLarge, t.recvBuf(&dummy, too_many));
}
