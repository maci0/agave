//! Zero-config peer discovery via UDP broadcast.
//!
//! Distinct from `devices/discovery.zig` (local GPU/CPU enumeration for
//! `--list-devices`). This module finds remote ranks on the LAN when `--peers`
//! is omitted.
//!
//! When --peers is not specified, rank 0 broadcasts a beacon on the LAN
//! and waits for rank 1+ to respond. Peers respond with their IP address.
//! Eliminates manual --peers configuration for same-network setups.
//!
//! Protocol (all sockets on the caller's `port` base: rank 0 owns `port`,
//! workers own `port + 1`):
//!   Rank 0: broadcast "AGAVE-DISCOVER:<port>:<world_size>:<tag>" with backoff (250ms to 2s)
//!   Rank 1+: listen for beacon, respond with "AGAVE-JOIN:<rank>:<tag>" via unicast
//!   Rank 0: collect responses until world_size peers joined
//!
//! A worker only answers a beacon whose port base and world size match its
//! own, so concurrent groups on one host (TP and PP, or two TP runs) neither
//! share a socket nor adopt each other's ranks. Every beacon and join also
//! carries an HMAC tag under the shared peer token (`peer_auth.zig`): an
//! unauthenticated LAN host can neither summon a worker nor impersonate one
//! to rank 0. Discovery without a usable token fails closed.

const std = @import("std");
const c = std.c;
const posix = std.posix;
const sim_clock = @import("../sim_clock.zig");
const peer_auth = @import("peer_auth.zig");

const beacon_interval_ms: u32 = 500;
/// Initial beacon/poll interval (250ms) before exponential backoff.
const beacon_interval_init_ms: u32 = 250;
/// Maximum beacon/poll interval (2s) under exponential backoff.
const beacon_interval_max_ms: u32 = 2000;
const discovery_timeout_ms: u32 = 30000;
const beacon_prefix = "AGAVE-DISCOVER:";
const join_prefix = "AGAVE-JOIN:";
/// Beacon/join wire length bound: prefix + fields + ':' + 32-byte tag.
const max_msg_len: usize = 80;
const usec_per_ms: u32 = 1000;
/// Discovery port the bind-conflict test holds, kept off the 8080 the other
/// tests use so the suite's sockets cannot collide.
const discovery_test_port: u16 = 45177;
const test_token = "test-peer-token-0123456789";

/// Monotonic milliseconds for the discovery deadline. Counting assumed
/// `beacon_interval_ms` after a 1s `SO_RCVTIMEO` made a 30s timeout take ~60s.
/// Routes through sim_clock so a clock override can expire the 30s window
/// without waiting on wall-clock time (and without hanging a replay).
fn monoMilli() u64 {
    return @intCast(@max(@as(i64, 0), sim_clock.monoMilli()));
}

/// Split a millisecond interval into `timeval` seconds + microseconds.
fn msToTimeval(interval_ms: u32) posix.system.timeval {
    return .{
        .sec = @intCast(interval_ms / std.time.ms_per_s),
        .usec = @intCast((interval_ms % std.time.ms_per_s) * usec_per_ms),
    };
}

/// Double the beacon interval up to `beacon_interval_max_ms`.
fn nextBeaconInterval(current_ms: u32) u32 {
    return @min(current_ms *| 2, beacon_interval_max_ms);
}

/// A peer node discovered via UDP broadcast, identified by IPv4 address and rank.
pub const DiscoveredPeer = struct {
    addr: [4]u8,
    rank: u32,
};

/// Discover peers via UDP broadcast. Returns the peer's IP address.
/// Rank 0 broadcasts; rank 1+ listens and responds.
/// Returns null on timeout or failure.
///
/// `port` is the base for the two discovery sockets: rank 0 binds `port` and
/// workers bind `port + 1`. It is the same base `main.zig` gives the peer
/// transport, so each parallel group gets its own pair of sockets.
pub fn discoverPeer(rank: u32, world_size: u32, port: u16, token: []const u8) ?[4]u8 {
    if (world_size < 2) return null;
    if (!peer_auth.tokenUsable(token)) {
        std.log.warn("discovery: no usable peer token (AGAVE_PEER_TOKEN / --peer-token, at least {d} chars); refusing unauthenticated discovery", .{peer_auth.min_token_len});
        return null;
    }
    // The worker socket is `port + 1`; a base of 65535 has no successor port.
    if (port == std.math.maxInt(u16)) return null;
    // Under a clock override there is no network model: expire the deadline
    // in virtual time and return immediately so SO_RCVTIMEO cannot block a
    // simulated run for 30s of wall-clock time.
    if (sim_clock.isOverridden()) {
        sim_clock.advanceMs(discovery_timeout_ms);
        return null;
    }

    const sock = c.socket(posix.AF.INET, posix.SOCK.DGRAM, 0);
    if (sock < 0) {
        std.log.warn("discovery: could not create the UDP discovery socket: {t}", .{c.errno(sock)});
        return null;
    }
    defer _ = c.close(sock);

    // Enable broadcast
    var one: c_int = 1;
    _ = c.setsockopt(sock, posix.SOL.SOCKET, posix.SO.BROADCAST, @ptrCast(&one), @sizeOf(c_int));
    _ = c.setsockopt(sock, posix.SOL.SOCKET, posix.SO.REUSEADDR, @ptrCast(&one), @sizeOf(c_int));

    if (rank == 0) {
        return discoverAsRank0(sock, world_size, port, token);
    } else {
        return discoverAsWorker(sock, rank, world_size, port, token);
    }
}

/// The beacon rank 0 broadcasts: prefix, group fields, ':' and the raw
/// 32-byte discovery tag. Workers parse the payload in
/// `beaconMatchesThisGroup`, so both ends of the wire format go through here.
fn formatBeacon(buf: []u8, port: u16, world_size: u32, token: []const u8) ?[]const u8 {
    var tag: [peer_auth.tag_len]u8 = undefined;
    peer_auth.discoveryTag(token, port, world_size, &tag);
    return std.mem.print(buf, "{s}{d}:{d}:{s}", .{ beacon_prefix, port, world_size, &tag }) catch null;
}

/// The join a worker unicasts to rank 0: prefix, rank, ':' and the raw
/// 32-byte join tag.
fn formatJoin(buf: []u8, port: u16, world_size: u32, rank: u32, token: []const u8) ?[]const u8 {
    var tag: [peer_auth.tag_len]u8 = undefined;
    peer_auth.joinTag(token, port, world_size, rank, &tag);
    return std.mem.print(buf, "{s}{d}:{s}", .{ join_prefix, rank, &tag }) catch null;
}

fn discoverAsRank0(sock: c_int, world_size: u32, port: u16, token: []const u8) ?[4]u8 {
    // Bind to the rank-0 discovery port to receive responses
    var bind_addr: posix.sockaddr.in = .{
        .port = std.mem.nativeToBig(u16, port),
        .addr = 0,
    };
    // A bind failure (port already taken by another rank or a stale socket)
    // is otherwise indistinguishable from "no peer out there", and far more
    // actionable, so name the port and the errno.
    const bind_rc = c.bind(sock, @ptrCast(&bind_addr), @sizeOf(@TypeOf(bind_addr)));
    if (bind_rc != 0) {
        std.log.warn("discovery: could not bind the UDP discovery socket to port {d}: {t}", .{
            port,
            c.errno(bind_rc),
        });
        return null;
    }

    // Start at beacon_interval_init_ms and double up to beacon_interval_max_ms,
    // clamping the final poll so total wait stays within discovery_timeout_ms.
    const tv_init = msToTimeval(beacon_interval_init_ms);
    if (c.setsockopt(sock, posix.SOL.SOCKET, posix.SO.RCVTIMEO, @ptrCast(&tv_init), @sizeOf(@TypeOf(tv_init))) != 0) {
        std.log.warn("discovery: could not set the {d}ms receive timeout on the rank 0 socket; each poll can block indefinitely", .{beacon_interval_init_ms});
    }

    // Broadcast address
    var bcast_addr: posix.sockaddr.in = .{
        .port = std.mem.nativeToBig(u16, port + 1),
        .addr = 0xFFFFFFFF,
    };

    // Format beacon message
    var beacon: [max_msg_len]u8 = undefined;
    const beacon_msg = formatBeacon(&beacon, port, world_size, token) orelse return null;

    std.log.info("discovery: broadcasting on UDP port {d}...", .{port});

    const start_ms = monoMilli();
    var interval_ms: u32 = beacon_interval_init_ms;
    var next_beacon_ms: u64 = start_ms;
    var last_rcvtimeo_ms: u32 = beacon_interval_init_ms;
    while (true) {
        const now = monoMilli();
        const elapsed = now - start_ms;
        if (elapsed >= discovery_timeout_ms) break;
        const remaining_ms: u64 = discovery_timeout_ms - elapsed;

        if (now >= next_beacon_ms) {
            _ = c.sendto(sock, beacon_msg.ptr, beacon_msg.len, 0, @ptrCast(&bcast_addr), @sizeOf(@TypeOf(bcast_addr)));
            next_beacon_ms = now + interval_ms;
            interval_ms = nextBeaconInterval(interval_ms);
        }

        const wait_ms: u64 = next_beacon_ms - now;
        // Never pass 0 to SO_RCVTIMEO: POSIX treats {0, 0} as infinite wait.
        const poll_ms: u32 = @max(1, @as(u32, @intCast(@min(wait_ms, remaining_ms))));
        if (poll_ms != last_rcvtimeo_ms) {
            const tv = msToTimeval(poll_ms);
            _ = c.setsockopt(sock, posix.SOL.SOCKET, posix.SO.RCVTIMEO, @ptrCast(&tv), @sizeOf(@TypeOf(tv)));
            last_rcvtimeo_ms = poll_ms;
        }

        // Listen for responses
        var resp: [max_msg_len]u8 = undefined;
        var from_addr: posix.sockaddr.in = undefined;
        var from_len: c.socklen_t = @sizeOf(@TypeOf(from_addr));
        const n = c.recvfrom(sock, &resp, max_msg_len, 0, @ptrCast(&from_addr), &from_len);
        if (n > 0) {
            const msg = resp[0..@intCast(n)];
            if (joinMatchesThisGroup(msg, port, world_size, token)) {
                const peer_ip = std.mem.toBytes(from_addr.addr);
                std.log.info("discovery: peer joined from {d}.{d}.{d}.{d}", .{ peer_ip[0], peer_ip[1], peer_ip[2], peer_ip[3] });
                return peer_ip;
            }
        }
    }

    std.log.warn("discovery: timeout after {d}ms, no peers found", .{discovery_timeout_ms});
    return null;
}

// ── Tests ───────────────────────────────────────────────────────────

test "DiscoveredPeer, struct layout" {
    const peer = DiscoveredPeer{ .addr = .{ 192, 168, 1, 42 }, .rank = 1 };
    try @import("std").testing.expectEqual(@as(u8, 192), peer.addr[0]);
    try @import("std").testing.expectEqual(@as(u8, 168), peer.addr[1]);
    try @import("std").testing.expectEqual(@as(u8, 1), peer.addr[2]);
    try @import("std").testing.expectEqual(@as(u8, 42), peer.addr[3]);
    try @import("std").testing.expectEqual(@as(u32, 1), peer.rank);
}

test "discovery, protocol constants" {
    try @import("std").testing.expectEqual(@as(u32, 500), beacon_interval_ms);
    try @import("std").testing.expectEqual(@as(u32, 30000), discovery_timeout_ms);
    try @import("std").testing.expectEqualStrings("AGAVE-DISCOVER:", beacon_prefix);
    try @import("std").testing.expectEqualStrings("AGAVE-JOIN:", join_prefix);
    try @import("std").testing.expectEqual(@as(usize, 80), max_msg_len);
}

test "discovery, port base of 65535 has no worker socket" {
    try @import("std").testing.expectEqual(@as(?[4]u8, null), discoverPeer(0, 2, std.math.maxInt(u16), test_token));
    try @import("std").testing.expectEqual(@as(?[4]u8, null), discoverPeer(1, 2, std.math.maxInt(u16), test_token));
}

test "discovery, worker only answers a beacon for its own group" {
    // A TP group and a PP group on one host must not adopt each other's ranks.
    var beacon: [max_msg_len]u8 = undefined;
    const wire = formatBeacon(&beacon, 49454, 2, test_token) orelse return error.TestFailed;
    const payload = wire[beacon_prefix.len..];
    try std.testing.expect(beaconMatchesThisGroup(payload, 49454, 2, test_token));
    try std.testing.expect(!beaconMatchesThisGroup(payload, 49455, 2, test_token));
    try std.testing.expect(!beaconMatchesThisGroup(payload, 49454, 4, test_token));
    try std.testing.expect(!beaconMatchesThisGroup(payload, 49454, 2, "other-token-0123456789"));
    try std.testing.expect(!beaconMatchesThisGroup("49454:2", 49454, 2, test_token));
    try std.testing.expect(!beaconMatchesThisGroup("49454:2:extra", 49454, 2, test_token));
    try std.testing.expect(!beaconMatchesThisGroup("49454", 49454, 2, test_token));
    try std.testing.expect(!beaconMatchesThisGroup("not-a-port:2", 49454, 2, test_token));
    try std.testing.expect(!beaconMatchesThisGroup("", 49454, 2, test_token));
    // Join tags bind rank and group; rank 0 and out-of-range ranks never join.
    var join_buf: [max_msg_len]u8 = undefined;
    const join_wire = formatJoin(&join_buf, 49454, 2, 1, test_token) orelse return error.TestFailed;
    try std.testing.expect(joinMatchesThisGroup(join_wire, 49454, 2, test_token));
    try std.testing.expect(!joinMatchesThisGroup(join_wire, 49454, 2, "other-token-0123456789"));
    try std.testing.expect(!joinMatchesThisGroup("AGAVE-JOIN:1", 49454, 2, test_token));
    try std.testing.expect(!joinMatchesThisGroup(payload, 49454, 2, test_token));
}

test "msToTimeval splits seconds and microseconds" {
    const half = msToTimeval(beacon_interval_ms);
    try std.testing.expectEqual(@as(@TypeOf(half.sec), 0), half.sec);
    try std.testing.expectEqual(@as(@TypeOf(half.usec), 500_000), half.usec);
    const thirty = msToTimeval(discovery_timeout_ms);
    try std.testing.expectEqual(@as(@TypeOf(thirty.sec), 30), thirty.sec);
    try std.testing.expectEqual(@as(@TypeOf(thirty.usec), 0), thirty.usec);
}

test "nextBeaconInterval doubles from 250ms up to 2s cap" {
    try std.testing.expectEqual(@as(u32, 500), nextBeaconInterval(beacon_interval_init_ms));
    try std.testing.expectEqual(@as(u32, 1000), nextBeaconInterval(500));
    try std.testing.expectEqual(@as(u32, 2000), nextBeaconInterval(1000));
    try std.testing.expectEqual(@as(u32, 2000), nextBeaconInterval(2000));
    try std.testing.expectEqual(@as(u32, 2000), nextBeaconInterval(std.math.maxInt(u32)));
}

test "discovery, world_size < 2 returns null" {
    // Single-node (world_size=1) should return null immediately.
    const result = discoverPeer(0, 1, 8080, test_token);
    try @import("std").testing.expectEqual(@as(?[4]u8, null), result);
}

test "discovery times out in virtual time under sim_clock override" {
    defer sim_clock.setOverrideMs(null);
    sim_clock.setOverrideMs(1_000);
    // world_size >= 2 would otherwise bind UDP and block on SO_RCVTIMEO.
    const result = discoverPeer(0, 2, 8080, test_token);
    try std.testing.expectEqual(@as(?[4]u8, null), result);
    try std.testing.expectEqual(@as(i64, 1_000 + discovery_timeout_ms), sim_clock.milliNow());
    try std.testing.expectEqual(@as(?[4]u8, null), discoverPeer(1, 2, 8080, test_token));
}

test "discovery, an occupied port fails instead of scanning for peers" {
    // Hold the rank-0 discovery port, then confirm discovery gives up right
    // away rather than blocking in recvfrom for discovery_timeout_ms. The bind
    // failure is the operator's only clue that another rank already owns the
    // port, so it is logged rather than swallowed.
    const held = c.socket(posix.AF.INET, posix.SOCK.DGRAM, 0);
    try std.testing.expect(held >= 0);
    defer _ = c.close(held);
    var held_addr: posix.sockaddr.in = .{
        .port = std.mem.nativeToBig(u16, discovery_test_port),
        .addr = 0,
    };
    try std.testing.expect(c.bind(held, @ptrCast(&held_addr), @sizeOf(@TypeOf(held_addr))) == 0);

    const start_ms = monoMilli();
    try std.testing.expectEqual(@as(?[4]u8, null), discoverPeer(0, 2, discovery_test_port, test_token));
    // Without the bind check this call spins for the whole discovery window.
    try std.testing.expect(monoMilli() - start_ms < discovery_timeout_ms);
}

test "discovery, beacon message format" {
    // Built by formatBeacon, the same call rank 0 makes: a hand-written format
    // string here would keep passing after the wire format changed. The tag
    // is raw bytes, so pin the prefix, field layout, and tag length instead
    // of the tag value (covered by the group-match test above).
    var beacon: [max_msg_len]u8 = undefined;
    const msg = formatBeacon(&beacon, 8080, 2, test_token) orelse return error.TestFailed;
    try std.testing.expect(std.mem.startsWith(u8, msg, "AGAVE-DISCOVER:8080:2:"));
    try std.testing.expectEqual(beacon_prefix.len + "8080:2:".len + peer_auth.tag_len, msg.len);
}

test "discovery, a beacon rank 0 sends is one a worker accepts" {
    // Round trip the two ends of the wire format: formatBeacon -> strip the
    // prefix the way discoverAsWorker does -> beaconMatchesThisGroup. A
    // separator or field-order change on either side makes every worker miss
    // every beacon and silently time out, and neither side is checked alone.
    var beacon: [max_msg_len]u8 = undefined;
    const sent = formatBeacon(&beacon, 49454, 2, test_token) orelse return error.TestFailed;
    try std.testing.expect(std.mem.startsWith(u8, sent, beacon_prefix));
    try std.testing.expect(beaconMatchesThisGroup(sent[beacon_prefix.len..], 49454, 2, test_token));

    // The pair is matched on both fields, so a worker in a different-sized
    // group on the same host must not adopt this rank 0.
    try std.testing.expect(!beaconMatchesThisGroup(sent[beacon_prefix.len..], 49454, 3, test_token));
    try std.testing.expect(!beaconMatchesThisGroup(sent[beacon_prefix.len..], 49455, 2, test_token));
}

test "discovery, join message format" {
    var join_msg: [max_msg_len]u8 = undefined;
    const msg = std.mem.print(&join_msg, "{s}{d}", .{ join_prefix, @as(u32, 1) }) catch "";
    try @import("std").testing.expectEqualStrings("AGAVE-JOIN:1", msg);
}

test "discovery, function signatures exist" {
    // world_size < 2 must short-circuit without opening sockets.
    try std.testing.expectEqual(@as(?[4]u8, null), discoverPeer(0, 0, 8080, test_token));
    try std.testing.expectEqual(@as(?[4]u8, null), discoverPeer(0, 1, 8080, test_token));
    try std.testing.expectEqual(@as(?[4]u8, null), discoverPeer(1, 1, 8080, test_token));
}

test "discovery, beacon the worker parses is the beacon rank 0 sends" {
    // The send side formats the payload, the worker side parses it. Reformatting
    // the string in the test would hide a drift between the two, so drive the
    // real formatter and the real parser against each other.
    var buf: [max_msg_len]u8 = undefined;

    const msg = formatBeacon(&buf, 12345, 4, test_token).?;
    try std.testing.expect(std.mem.startsWith(u8, msg, beacon_prefix));
    try std.testing.expect(!std.mem.startsWith(u8, msg, join_prefix));
    try std.testing.expect(beaconMatchesThisGroup(msg[beacon_prefix.len..], 12345, 4, test_token));
    // A worker on another port base or world size ignores the same bytes.
    try std.testing.expect(!beaconMatchesThisGroup(msg[beacon_prefix.len..], 12346, 4, test_token));
    try std.testing.expect(!beaconMatchesThisGroup(msg[beacon_prefix.len..], 12345, 2, test_token));

    // The largest values a real run can put on the wire still fit the buffer.
    const widest = formatBeacon(&buf, 65534, std.math.maxInt(u32), test_token).?;
    try std.testing.expect(widest.len <= max_msg_len);
    try std.testing.expect(beaconMatchesThisGroup(widest[beacon_prefix.len..], 65534, std.math.maxInt(u32), test_token));

    // A buffer too small for the message is a formatting failure, not a
    // truncated packet.
    var tiny: [4]u8 = undefined;
    try std.testing.expect(formatBeacon(&tiny, 1, 1, test_token) == null);
}

test "discovery, DiscoveredPeer edge addresses" {
    // Loopback
    const lo = DiscoveredPeer{ .addr = .{ 127, 0, 0, 1 }, .rank = 0 };
    try std.testing.expectEqual(@as(u8, 127), lo.addr[0]);
    try std.testing.expectEqual(@as(u32, 0), lo.rank);

    // Broadcast
    const bcast = DiscoveredPeer{ .addr = .{ 255, 255, 255, 255 }, .rank = 7 };
    try std.testing.expectEqual(@as(u8, 255), bcast.addr[3]);
    try std.testing.expectEqual(@as(u32, 7), bcast.rank);

    // Zero address
    const zero = DiscoveredPeer{ .addr = .{ 0, 0, 0, 0 }, .rank = 0 };
    try std.testing.expectEqual(@as(u8, 0), zero.addr[0]);
}

test "discovery, private function signatures exist" {
    // Join payload after prefix must parse as a rank integer.
    const join_msg = "AGAVE-JOIN:3";
    try std.testing.expect(std.mem.startsWith(u8, join_msg, join_prefix));
    const rank_str = join_msg[join_prefix.len..];
    const rank_val = try std.fmt.parseInt(u32, rank_str, 10);
    try std.testing.expectEqual(@as(u32, 3), rank_val);

    // Malformed join payload must fail parse (worker path ignores bad ranks).
    try std.testing.expectError(error.InvalidCharacter, std.fmt.parseInt(u32, "not-a-rank", 10));

    comptime {
        _ = @TypeOf(discoverAsRank0);
        _ = @TypeOf(discoverAsWorker);
    }
}

test "fuzz: all discovery functions" {
    try std.testing.fuzz({}, struct {
        fn f(_: void, smith: *std.testing.Smith) !void {
            // ── DiscoveredPeer (pub struct) ──
            const addr = [4]u8{
                smith.valueWithHash(u8, 0),
                smith.valueWithHash(u8, 1),
                smith.valueWithHash(u8, 2),
                smith.valueWithHash(u8, 3),
            };
            const rank_val = smith.valueWithHash(u32, 4);
            const peer = DiscoveredPeer{ .addr = addr, .rank = rank_val };
            try std.testing.expectEqual(addr, peer.addr);
            try std.testing.expectEqual(rank_val, peer.rank);

            // ── discoverPeer (pub fn) ──
            // Clock override expires the deadline in virtual time so fuzz
            // inputs with world_size >= 2 cannot block on SO_RCVTIMEO.
            defer sim_clock.setOverrideMs(null);
            sim_clock.setOverrideMs(1_000);
            const fuzz_rank = smith.valueWithHash(u32, 5);
            const fuzz_world = smith.valueWithHash(u32, 6);
            const fuzz_port = smith.valueWithHash(u16, 7);
            const result = discoverPeer(fuzz_rank, fuzz_world, fuzz_port, test_token);
            try std.testing.expectEqual(@as(?[4]u8, null), result);
        }
    }.f, .{});
}

/// Parse a beacon payload ("<port>:<world_size>:<raw tag>") and report
/// whether it targets this worker's own authenticated discovery group.
/// The tag is raw bytes (may contain ':'), so split on the first two
/// separators only and compare the remainder as the tag.
fn beaconMatchesThisGroup(payload: []const u8, port: u16, world_size: u32, token: []const u8) bool {
    const first_colon = std.mem.findScalar(u8, payload, ':') orelse return false;
    const rest = payload[first_colon + 1 ..];
    const second_colon = std.mem.findScalar(u8, rest, ':') orelse return false;
    const port_val = std.fmt.parseInt(u16, payload[0..first_colon], 10) catch return false;
    const ws_val = std.fmt.parseInt(u32, rest[0..second_colon], 10) catch return false;
    if (port_val != port or ws_val != world_size) return false;
    const presented = rest[second_colon + 1 ..];
    if (presented.len != peer_auth.tag_len) return false;
    var expected: [peer_auth.tag_len]u8 = undefined;
    peer_auth.discoveryTag(token, port, world_size, &expected);
    return peer_auth.tagEql(presented, &expected);
}

/// Parse a join ("AGAVE-JOIN:<rank>:<raw tag>") and report whether it
/// carries a valid tag for this group. Rank must be a nonzero peer rank.
fn joinMatchesThisGroup(msg: []const u8, port: u16, world_size: u32, token: []const u8) bool {
    if (!std.mem.startsWith(u8, msg, join_prefix)) return false;
    const payload = msg[join_prefix.len..];
    const colon = std.mem.findScalar(u8, payload, ':') orelse return false;
    const rank_val = std.fmt.parseInt(u32, payload[0..colon], 10) catch return false;
    if (rank_val == 0 or rank_val >= world_size) return false;
    const presented = payload[colon + 1 ..];
    if (presented.len != peer_auth.tag_len) return false;
    var expected: [peer_auth.tag_len]u8 = undefined;
    peer_auth.joinTag(token, port, world_size, rank_val, &expected);
    return peer_auth.tagEql(presented, &expected);
}

fn discoverAsWorker(sock: c_int, rank: u32, world_size: u32, port: u16, token: []const u8) ?[4]u8 {
    // Bind to the beacon listen port (rank 0's base + 1)
    var bind_addr: posix.sockaddr.in = .{
        .port = std.mem.nativeToBig(u16, port + 1),
        .addr = 0,
    };
    const bind_rc = c.bind(sock, @ptrCast(&bind_addr), @sizeOf(@TypeOf(bind_addr)));
    if (bind_rc != 0) {
        std.log.warn("discovery: could not bind the UDP discovery socket to port {d}: {t}", .{
            port + 1,
            c.errno(bind_rc),
        });
        return null;
    }

    const tv = msToTimeval(discovery_timeout_ms);
    if (c.setsockopt(sock, posix.SOL.SOCKET, posix.SO.RCVTIMEO, @ptrCast(&tv), @sizeOf(@TypeOf(tv))) != 0) {
        std.log.warn("discovery: could not set the {d}ms receive timeout on the worker socket; each poll can block indefinitely", .{discovery_timeout_ms});
    }

    std.log.info("discovery: listening for rank 0 beacon on UDP port {d}...", .{port + 1});

    // Keep listening past mismatched beacons: another group on the same
    // segment may broadcast on its own port, and that is not our rank 0.
    const start_ms = monoMilli();
    while (monoMilli() - start_ms < discovery_timeout_ms) {
        var beacon: [max_msg_len]u8 = undefined;
        var from_addr: posix.sockaddr.in = undefined;
        var from_len: c.socklen_t = @sizeOf(@TypeOf(from_addr));
        const n = c.recvfrom(sock, &beacon, max_msg_len, 0, @ptrCast(&from_addr), &from_len);
        if (n <= 0) continue;
        const msg = beacon[0..@intCast(n)];
        if (!std.mem.startsWith(u8, msg, beacon_prefix)) continue;
        if (!beaconMatchesThisGroup(msg[beacon_prefix.len..], port, world_size, token)) continue;

        const peer_ip = std.mem.toBytes(from_addr.addr);
        std.log.info("discovery: found rank 0 at {d}.{d}.{d}.{d}", .{ peer_ip[0], peer_ip[1], peer_ip[2], peer_ip[3] });

        // Send join response back to rank 0
        var join_msg: [max_msg_len]u8 = undefined;
        const join = formatJoin(&join_msg, port, world_size, rank, token) orelse return null;
        var reply_addr: posix.sockaddr.in = .{
            .port = std.mem.nativeToBig(u16, port),
            .addr = from_addr.addr,
        };
        _ = c.sendto(sock, join.ptr, join.len, 0, @ptrCast(&reply_addr), @sizeOf(@TypeOf(reply_addr)));

        return peer_ip;
    }

    std.log.warn("discovery: no matching beacon for port {d} world_size {d}", .{ port, world_size });
    return null;
}
