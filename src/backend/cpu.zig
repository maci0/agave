//! CPU backend with SIMD-optimized kernels.
//! Supports optional multi-threaded GEMV via ThreadPool.

const std = @import("std");
const builtin = @import("builtin");
const build_options = @import("build_options");
const posix = std.posix;
const backend_mod = @import("backend.zig");

/// Read a small file into buf via raw posix syscalls (no std.fs dependency).
fn readSmallFile(path: []const u8, buf: []u8) []const u8 {
    const fd = posix.openat(posix.AT.FDCWD, path, .{}, 0) catch return "";
    defer _ = posix.system.close(fd);
    const n = posix.read(fd, buf) catch return "";
    return buf[0..n];
}
const TensorData = backend_mod.TensorData;
const DType = backend_mod.DType;
const quant = @import("../ops/quant.zig");
const mlx_ops = @import("../ops/mlx.zig");
const gptq_ops = @import("../ops/gptq.zig");
const awq_ops = @import("../ops/awq.zig");
const hqq_ops = @import("../ops/hqq.zig");
const kv_quant = @import("../ops/kv_quant.zig");
const math_ops = @import("../ops/math.zig");
const ssm_ops = @import("../ops/ssm.zig");
const ThreadPool = @import("../thread_pool.zig").ThreadPool;
const gemv_kernel = @import("kernels/cpu/gemv.zig");
const gemv_common = @import("kernels/cpu/gemv_common.zig");
const gemv_q8_0_k = @import("kernels/cpu/gemv_q8_0.zig");
const gemv_q4_0_k = @import("kernels/cpu/gemv_q4_0.zig");
const gemv_q4_k_k = @import("kernels/cpu/gemv_q4_k.zig");
const gemv_q5_k_k = @import("kernels/cpu/gemv_q5_k.zig");
const gemv_q6_k_k = @import("kernels/cpu/gemv_q6_k.zig");
const gemv_q_small_k = @import("kernels/cpu/gemv_q_small.zig");
const gemv_iq4_k = @import("kernels/cpu/gemv_iq4.zig");
const gemv_tq1_0_k = @import("kernels/cpu/gemv_tq1_0.zig");
const gemv_tq2_0_k = @import("kernels/cpu/gemv_tq2_0.zig");
const emb_kernel = @import("kernels/cpu/embedding.zig");
const norm_kernel = @import("kernels/cpu/norm.zig");
const softmax_kernel = @import("kernels/cpu/softmax.zig");
const rope_kernel = @import("kernels/cpu/rope.zig");
const activation_kernel = @import("kernels/cpu/activation.zig");
const elementwise_kernel = @import("kernels/cpu/elementwise.zig");
const sdpa_kernel = @import("kernels/cpu/sdpa.zig");
const sdpa_tree_kernel = @import("kernels/cpu/sdpa_tree.zig");
const deltanet_kernel = @import("kernels/cpu/deltanet.zig");

// ── Buffer sizes for system detection ─────────────────────────────
const cpu_model_buf_size: usize = 128;
const cpuinfo_read_buf_size: usize = 4096;
const meminfo_read_buf_size: usize = 1024;
const memavail_read_buf_size: usize = 2048;
/// Bytes per kilobyte, used for /proc/meminfo and sysfs cache size parsing.
const kb_to_bytes: usize = 1024;
/// Bytes per megabyte, used for sysfs cache size parsing.
const mb_to_bytes: usize = 1024 * 1024;
/// Sysfs cache indices scanned for L1d/L2/L3. Kernels expose a handful of
/// indexN directories; 8 covers big.LITTLE plus extra slice caches.
const sysfs_cache_index_max: usize = 8;
const sysfs_cache_path_buf_size: usize = 80;
const sysfs_cache_type_buf_size: usize = 16;
const sysfs_cache_level_buf_size: usize = 8;

// ── CPU model detection ─────────────────────────────────────────

var cpu_model_buf: [cpu_model_buf_size]u8 = @splat(0);
/// Length of the published name in `cpu_model_buf`. Atomic: written under
/// `cpu_model_init_lock` before the release store to `cpu_model_detected`,
/// read on the acquire fast path by every backendInfo caller.
var cpu_model_len: std.atomic.Value(usize) = .init(0);
/// Set only after the buffer is fully written (release). Readers use acquire.
var cpu_model_detected: std.atomic.Value(bool) = .init(false);
/// Spinlock for one-time detection (avoids torn buffer under concurrent first calls).
var cpu_model_init_lock: std.atomic.Value(u8) = .init(0);

/// Detect CPU model name from the OS. Called once at first backendInfo() call.
fn detectCpuModel() []const u8 {
    if (cpu_model_detected.load(.acquire)) return cpu_model_buf[0..cpu_model_len.load(.acquire)];

    while (cpu_model_init_lock.cmpxchgWeak(0, 1, .acquire, .monotonic) != null)
        std.atomic.spinLoopHint();
    defer cpu_model_init_lock.store(0, .release);

    if (cpu_model_detected.load(.acquire)) return cpu_model_buf[0..cpu_model_len.load(.acquire)];

    if (comptime builtin.target.os.tag == .macos) {
        var len: usize = cpu_model_buf.len;
        const rc = std.c.sysctlbyname("machdep.cpu.brand_string", &cpu_model_buf, &len, null, 0);
        if (rc == 0 and len > 0) {
            // Strip trailing null
            cpu_model_len.store(if (cpu_model_buf[len - 1] == 0) len - 1 else len, .release);
            cpu_model_detected.store(true, .release);
            return cpu_model_buf[0..cpu_model_len.load(.acquire)];
        }
    } else if (comptime builtin.target.os.tag == .linux) {
        // x86 uses "model name\t: ...", ARM uses "Model\t: ..." or "Hardware\t: ...".
        var read_buf: [cpuinfo_read_buf_size]u8 = undefined;
        const data = readSmallFile("/proc/cpuinfo", &read_buf);
        if (data.len == 0) {
            cpu_model_detected.store(true, .release);
            return "";
        }
        // Try x86-style first, then ARM/RISC-V fallbacks.
        const needles = [_][]const u8{
            "model name\t: ", // x86, some ARM kernels
            "Model\t: ", // Raspberry Pi, some ARM
            "Hardware\t: ", // older ARM kernels
        };
        for (needles) |needle| {
            if (std.mem.find(u8, data, needle)) |pos| {
                const start = pos + needle.len;
                const end = std.mem.findScalarPos(u8, data, start, '\n') orelse data.len;
                const name_len = @min(end - start, cpu_model_buf.len);
                @memcpy(cpu_model_buf[0..name_len], data[start..][0..name_len]);
                cpu_model_len.store(name_len, .release);
                cpu_model_detected.store(true, .release);
                return cpu_model_buf[0..cpu_model_len.load(.acquire)];
            }
        }
        // ARM/RISC-V without a friendly name: return implementer+part as fallback.
        const impl_needle = "CPU implementer\t: ";
        const part_needle = "CPU part\t: ";
        if (std.mem.find(u8, data, impl_needle)) |ipos| {
            const istart = ipos + impl_needle.len;
            const iend = std.mem.findScalarPos(u8, data, istart, '\n') orelse data.len;
            const ppos = std.mem.find(u8, data, part_needle) orelse 0;
            const pstart = if (ppos > 0) ppos + part_needle.len else 0;
            const pend = if (ppos > 0) std.mem.findScalarPos(u8, data, pstart, '\n') orelse data.len else 0;
            if (ppos > 0) {
                const n = std.mem.print(&cpu_model_buf, "ARM impl={s} part={s}", .{ data[istart..iend], data[pstart..pend] }) catch {
                    cpu_model_detected.store(true, .release);
                    return "";
                };
                cpu_model_len.store(n.len, .release);
                cpu_model_detected.store(true, .release);
                return cpu_model_buf[0..cpu_model_len.load(.acquire)];
            }
        }
    }
    cpu_model_detected.store(true, .release);
    return "";
}

// ── System memory & cache detection ──────────────────────────────

/// Read a u64 value from a macOS sysctl by name. Returns 0 on failure.
/// Some keys (notably `hw.l1dcachesize`/`hw.l2cachesize`/`hw.l3cachesize` on
/// Apple Silicon) only exist as 32-bit ints, others (`hw.memsize`,
/// `vm.page_free_count`) as 64-bit. Probe 64-bit first, then fall back to
/// 32-bit so a 32-bit key does not report 0 on a claimed macOS target.
fn sysctlU64(comptime name: [*:0]const u8) usize {
    if (comptime builtin.target.os.tag != .macos) return 0;
    var val64: u64 = 0;
    var len: usize = @sizeOf(u64);
    if (std.c.sysctlbyname(name, @ptrCast(&val64), &len, null, 0) == 0 and len == @sizeOf(u64))
        return @intCast(val64);
    var val32: u32 = 0;
    len = @sizeOf(u32);
    if (std.c.sysctlbyname(name, @ptrCast(&val32), &len, null, 0) == 0 and len == @sizeOf(u32))
        return @intCast(val32);
    return 0;
}

/// Parse a Linux sysfs cache size file (e.g., "32K", "4096K", "16M").
fn parseSysfsCacheSize(path: []const u8) usize {
    if (comptime builtin.target.os.tag != .linux) return 0;
    var buf: [32]u8 = undefined;
    return parseSysfsCacheSizeText(readSmallFile(path, &buf));
}

/// Pure text half of `parseSysfsCacheSize`, separated so the K/M scaling
/// and malformed-input handling are testable without a real sysfs.
fn parseSysfsCacheSizeText(raw: []const u8) usize {
    if (raw.len == 0) return 0;
    const data = std.mem.trimEnd(u8, raw, "\n ");
    const digits = digitPrefix(data);
    const val = std.fmt.parseInt(usize, digits, 10) catch return 0;
    if (digits.len < data.len) {
        if (data[digits.len] == 'K') return std.math.mul(usize, val, kb_to_bytes) catch 0;
        if (data[digits.len] == 'M') return std.math.mul(usize, val, mb_to_bytes) catch 0;
    }
    return val;
}

/// The leading run of ASCII decimal digits in `data`, possibly empty.
fn digitPrefix(data: []const u8) []const u8 {
    return data[0 .. std.mem.findNone(u8, data, "0123456789") orelse data.len];
}

/// Read a kB-denominated `/proc/meminfo` line ("MemTotal:  16342156 kB") and
/// return it in bytes. Returns 0 when the line is absent or malformed.
fn parseMeminfoKb(data: []const u8, needle: []const u8) usize {
    const pos = std.mem.find(u8, data, needle) orelse return 0;
    const rest = std.mem.trimStart(u8, data[pos + needle.len ..], " ");
    const val = std.fmt.parseInt(usize, digitPrefix(rest), 10) catch return 0;
    return std.math.mul(usize, val, kb_to_bytes) catch 0;
}

/// Detect total system physical memory in bytes.
pub fn detectSystemMem() usize {
    if (comptime builtin.target.os.tag == .macos) {
        return sysctlU64("hw.memsize");
    } else if (comptime builtin.target.os.tag == .linux) {
        var read_buf: [meminfo_read_buf_size]u8 = undefined;
        return parseMeminfoKb(readSmallFile("/proc/meminfo", &read_buf), "MemTotal:");
    }
    return 0;
}

/// Detect available (free) system memory in bytes.
pub fn detectAvailMem() usize {
    if (comptime builtin.target.os.tag == .macos) {
        // vm.page_free_count × hw.pagesize, conservative (free pages only)
        const free_pages = sysctlU64("vm.page_free_count");
        const page_size = sysctlU64("hw.pagesize");
        if (free_pages > 0 and page_size > 0) return std.math.mul(usize, free_pages, page_size) catch 0;
        return 0;
    } else if (comptime builtin.target.os.tag == .linux) {
        var read_buf: [memavail_read_buf_size]u8 = undefined;
        return parseMeminfoKb(readSmallFile("/proc/meminfo", &read_buf), "MemAvailable:");
    }
    return 0;
}

const CacheSizes = backend_mod.CacheSizes;

/// Map a sysfs cache `type` + `level` onto L1d/L2/L3. Instruction caches are
/// skipped: index0 is L1 data on x86 and often L1 instruction on ARM.
fn cacheSlot(level: u8, typ: []const u8) enum { none, l1, l2, l3 } {
    const dataish = std.mem.eql(u8, typ, "Data") or std.mem.eql(u8, typ, "Unified");
    if (!dataish) return .none;
    return switch (level) {
        1 => .l1,
        2 => .l2,
        3 => .l3,
        else => .none,
    };
}

fn detectLinuxCacheSizes() CacheSizes {
    if (comptime builtin.target.os.tag != .linux) return .{};
    var result: CacheSizes = .{};
    var path_buf: [sysfs_cache_path_buf_size]u8 = undefined;
    var type_buf: [sysfs_cache_type_buf_size]u8 = undefined;
    var level_buf: [sysfs_cache_level_buf_size]u8 = undefined;
    var idx: usize = 0;
    while (idx < sysfs_cache_index_max) : (idx += 1) {
        const type_path = std.mem.print(&path_buf, "/sys/devices/system/cpu/cpu0/cache/index{d}/type", .{idx}) catch continue;
        const typ = std.mem.trimEnd(u8, readSmallFile(type_path, &type_buf), "\n ");
        if (typ.len == 0) continue;
        const level_path = std.mem.print(&path_buf, "/sys/devices/system/cpu/cpu0/cache/index{d}/level", .{idx}) catch continue;
        const level_raw = std.mem.trimEnd(u8, readSmallFile(level_path, &level_buf), "\n ");
        const level = std.fmt.parseInt(u8, level_raw, 10) catch continue;
        const size_path = std.mem.print(&path_buf, "/sys/devices/system/cpu/cpu0/cache/index{d}/size", .{idx}) catch continue;
        const size = parseSysfsCacheSize(size_path);
        if (size == 0) continue;
        switch (cacheSlot(level, typ)) {
            .l1 => if (result.l1 == 0) {
                result.l1 = size;
            },
            .l2 => if (result.l2 == 0) {
                result.l2 = size;
            },
            .l3 => if (result.l3 == 0) {
                result.l3 = size;
            },
            .none => {},
        }
    }
    return result;
}

/// Detect CPU cache sizes (L1 data, L2, L3) in bytes.
pub fn detectCacheSizes() CacheSizes {
    if (comptime builtin.target.os.tag == .macos) {
        return .{
            .l1 = sysctlU64("hw.l1dcachesize"),
            .l2 = sysctlU64("hw.l2cachesize"),
            .l3 = sysctlU64("hw.l3cachesize"),
        };
    } else if (comptime builtin.target.os.tag == .linux) {
        return detectLinuxCacheSizes();
    }
    return .{};
}

// ── CPU topology ─────────────────────────────────────────────────

/// Upper bound on logical CPUs scanned for topology, matching the kernel's
/// default `cpu_set_t` width. CPUs past this are ignored, never miscounted.
pub const max_logical_cpus: usize = 1024;

/// Longest `/sys/devices/system/cpu/cpuN/topology/thread_siblings_list` path.
const siblings_path_buf_size: usize = 80;

/// A sibling list is a short comma/range expression ("0,8", "0-1,4-5").
const siblings_read_buf_size: usize = 256;

const CpuBitSet = [max_logical_cpus / @bitSizeOf(u64)]u64;

fn bitTest(set: *const CpuBitSet, cpu: usize) bool {
    return (set[cpu / 64] >> @intCast(cpu % 64)) & 1 != 0;
}

fn bitSet(set: *CpuBitSet, cpu: usize) void {
    if (cpu >= max_logical_cpus) return;
    set[cpu / 64] |= @as(u64, 1) << @intCast(cpu % 64);
}

/// Mark every CPU named by a sysfs `thread_siblings_list` expression.
/// Accepts single ids and inclusive ranges, comma separated. Malformed input
/// marks whatever parsed cleanly, so a kernel that changes the format degrades
/// to counting logical CPUs rather than reporting a wrong core count.
fn markSiblingList(data: []const u8, out: *CpuBitSet) void {
    var i: usize = 0;
    while (i < data.len) {
        while (i < data.len and (data[i] < '0' or data[i] > '9')) : (i += 1) {}
        if (i >= data.len) return;
        const lo_digits = digitPrefix(data[i..]);
        const lo = std.fmt.parseInt(usize, lo_digits, 10) catch return;
        i += lo_digits.len;
        var hi = lo;
        if (i < data.len and data[i] == '-') {
            i += 1;
            const hi_digits = digitPrefix(data[i..]);
            hi = std.fmt.parseInt(usize, hi_digits, 10) catch return;
            i += hi_digits.len;
        }
        if (hi < lo) return;
        var cpu = lo;
        while (cpu <= hi and cpu < max_logical_cpus) : (cpu += 1) bitSet(out, cpu);
    }
}

/// Write one logical CPU per physical core into `out`, restricted to this
/// process's CPU affinity, and return how many were written.
///
/// Memory-bandwidth-bound kernels (quantized GEMV above all) gain nothing from
/// SMT siblings: they contend for the same core's load ports without adding
/// bandwidth, and they make the thread pool's spin barrier degrade under
/// oversubscription. One thread per physical core, pinned to it, is both faster
/// and more stable than one per logical CPU.
///
/// The first allowed CPU of each core wins, so a cpuset that excludes CPU 0 but
/// keeps its sibling still yields that core. Returns 0 where the platform
/// exposes no usable topology (anything but Linux); callers fall back to
/// `std.Thread.getCpuCount`.
pub fn physicalCoreIds(out: []u32) usize {
    if (comptime builtin.target.os.tag != .linux) return 0;
    const linux = std.os.linux;
    // The scan below indexes `allowed` by bit, so the cap must fit the mask on
    // every word size (cpu_set_t is CPU_SETSIZE bytes, i.e. 1024 bits).
    comptime std.debug.assert(max_logical_cpus <= @bitSizeOf(linux.cpu_set_t));

    var allowed: linux.cpu_set_t = @splat(0);
    if (linux.sched_getaffinity(0, @sizeOf(linux.cpu_set_t), &allowed) != 0) return 0;

    var claimed: CpuBitSet = @splat(0);
    var path_buf: [siblings_path_buf_size]u8 = undefined;
    var read_buf: [siblings_read_buf_size]u8 = undefined;
    var n: usize = 0;

    var cpu: usize = 0;
    while (cpu < max_logical_cpus and n < out.len) : (cpu += 1) {
        // cpu_set_t is [N]usize; the affinity bit layout matches CpuBitSet's.
        if ((allowed[cpu / @bitSizeOf(usize)] >> @intCast(cpu % @bitSizeOf(usize))) & 1 == 0) continue;
        if (bitTest(&claimed, cpu)) continue;

        out[n] = @intCast(cpu);
        n += 1;
        bitSet(&claimed, cpu);

        const path = std.mem.print(
            &path_buf,
            "/sys/devices/system/cpu/cpu{d}/topology/thread_siblings_list",
            .{cpu},
        ) catch continue;
        markSiblingList(readSmallFile(path, &read_buf), &claimed);
    }
    return n;
}

/// Number of physical cores usable by this process, or the logical CPU count
/// where topology is unavailable. See `physicalCoreIds` for why this is the
/// right pool size for bandwidth-bound work.
pub fn detectPhysicalCores() usize {
    if (comptime builtin.target.os.tag == .macos) {
        const n = sysctlU64("hw.physicalcpu");
        if (n > 0) return n;
    } else if (comptime builtin.target.os.tag == .linux) {
        var ids: [max_logical_cpus]u32 = undefined;
        const n = physicalCoreIds(&ids);
        if (n > 0) return n;
    }
    return std.Thread.getCpuCount() catch 1;
}

// ── OS version detection ─────────────────────────────────────────

const os_version_buf_size: usize = 128;
/// Length of the "macOS " / "Linux " prefix prepended to OS version strings.
const os_prefix_len: usize = 6;
var os_version_buf: [os_version_buf_size]u8 = @splat(0);
/// Length of the published version in `os_version_buf`. Atomic: written
/// under `os_version_init_lock` before the release store to
/// `os_version_detected`, read on the acquire fast path.
var os_version_len: std.atomic.Value(usize) = .init(0);
var os_version_detected: std.atomic.Value(bool) = .init(false);
var os_version_init_lock: std.atomic.Value(u8) = .init(0);

/// Detect OS version string. Returns "macOS 14.2.1" or "Linux 6.5.0" style strings.
pub fn detectOsVersion() []const u8 {
    if (os_version_detected.load(.acquire)) return os_version_buf[0..os_version_len.load(.acquire)];

    while (os_version_init_lock.cmpxchgWeak(0, 1, .acquire, .monotonic) != null)
        std.atomic.spinLoopHint();
    defer os_version_init_lock.store(0, .release);

    if (os_version_detected.load(.acquire)) return os_version_buf[0..os_version_len.load(.acquire)];

    if (comptime builtin.target.os.tag == .macos) {
        // macOS: Try kern.osproductversion first (e.g., "14.2.1"), fall back to kern.osrelease
        var len: usize = os_version_buf.len - os_prefix_len;
        const rc = std.c.sysctlbyname("kern.osproductversion", os_version_buf[os_prefix_len..].ptr, &len, null, 0);
        if (rc == 0 and len > 0) {
            @memcpy(os_version_buf[0..os_prefix_len], "macOS ");
            // Strip trailing null
            const total_len = os_prefix_len + (if (os_version_buf[os_prefix_len + len - 1] == 0) len - 1 else len);
            os_version_len.store(total_len, .release);
            os_version_detected.store(true, .release);
            return os_version_buf[0..os_version_len.load(.acquire)];
        }
    } else if (comptime builtin.target.os.tag == .linux) {
        const uts = std.posix.uname();
        @memcpy(os_version_buf[0..os_prefix_len], "Linux ");
        // uts.release is a null-terminated array; find the null
        const release_slice = std.mem.sliceTo(&uts.release, 0);
        const copy_len = @min(release_slice.len, os_version_buf.len - os_prefix_len);
        @memcpy(os_version_buf[os_prefix_len..][0..copy_len], release_slice[0..copy_len]);
        os_version_len.store(os_prefix_len + copy_len, .release);
        os_version_detected.store(true, .release);
        return os_version_buf[0..os_version_len.load(.acquire)];
    }
    os_version_detected.store(true, .release);
    return "";
}

// ── Autotune constants ───────────────────────────────────────────
// These can be overridden by the grid search in research/kernels/autotune.py
// to find the optimal value for each target platform.
const softmax_width: comptime_int = 8; // SIMD width for softmax: 4, 8, or 16

// ── Parallel computation constants ──────────────────────────────
/// Minimum output rows to justify thread pool dispatch overhead.
const parallel_min_rows: usize = 32;
/// Minimum total weight bytes to justify thread pool dispatch overhead.
/// Row count alone is the wrong gate: a 256x512 f32 GEMV (512 KiB) runs in
/// ~6 us sequentially but costs tens of us in futex wake + spin join, while
/// a 32x8192 f32 GEMV (1 MiB) has real work. Measured crossover on the bench
/// host (4 cores): parallel wins only above ~2-4 MiB of weights. Below the
/// gate the sequential kernel is never materially slower; above it the
/// dispatch cost amortizes.
const parallel_min_weight_bytes: usize = 2 * 1024 * 1024;
/// Minimum matrix work (`n * k` elements) to parallelize GEMV/GEMM regardless of
/// compressed byte size. At 2048x2048 (4M elems), ultra-low-bit formats (`q2_k`,
/// `q3_k`, `tq1_0`, `tq2_0`) fall below `parallel_min_weight_bytes` (0.84-1.72 MiB)
/// yet have substantial compute work.
const parallel_min_gemv_elems: usize = 512 * 1024;
/// Element-count equivalent for paths without a row-byte stride (MLX-Q,
/// MXFP4, GPTQ): work scales with n*k, at roughly 0.5-1 byte per element,
/// so 4M elements sits just above the byte gate. Kept conservative so a
/// borderline call stays sequential, which is cheap either way.
const parallel_min_elements: usize = 4 * 1024 * 1024;
/// Row granularity for work-stealing (aligned to 4-row batch size).
const parallel_grain: usize = 16;
const max_deltanet_v_heads = deltanet_kernel.max_deltanet_v_heads;
/// Minimum v-heads to parallelize DeltaNet recurrence across the thread pool.
const deltanet_parallel_min_heads: usize = 4;

const Q8GemvFn = *const fn (
    *const gemv_common.XQuant,
    [*]const u8,
    [*]f32,
    usize,
    usize,
    *const gemv_kernel.BlockMask,
) void;

const Q8GemvSpec = struct {
    dtype: DType,
    block_k: usize,
    stride4: bool = false,
    func: Q8GemvFn,
};

const q8_gemv_table = [_]Q8GemvSpec{
    .{ .dtype = .q8_0, .block_k = 32, .func = gemv_q8_0_k.gemvQ8_0_Q8 },
    .{ .dtype = .q4_0, .block_k = 32, .func = gemv_q4_0_k.gemvQ4_0_Q8 },
    .{ .dtype = .q4_1, .block_k = 32, .func = gemv_q_small_k.gemvQ4_1_Q8 },
    .{ .dtype = .q5_0, .block_k = 32, .func = gemv_q_small_k.gemvQ5_0_Q8 },
    .{ .dtype = .iq4_nl, .block_k = 32, .func = gemv_iq4_k.gemvIQ4_NL_Q8 },
    .{ .dtype = .q4_k, .block_k = 256, .func = gemv_q4_k_k.gemvQ4_K_Q8 },
    .{ .dtype = .q5_k, .block_k = 256, .func = gemv_q5_k_k.gemvQ5_K_Q8 },
    .{ .dtype = .q6_k, .block_k = 256, .func = gemv_q6_k_k.gemvQ6_K_Q8 },
    .{ .dtype = .q2_k, .block_k = 256, .stride4 = true, .func = gemv_q_small_k.gemvQ2_K_Q8 },
    .{ .dtype = .q3_k, .block_k = 256, .stride4 = true, .func = gemv_q_small_k.gemvQ3_K_Q8 },
    .{ .dtype = .iq4_xs, .block_k = 256, .func = gemv_iq4_k.gemvIQ4_XS_Q8 },
    .{ .dtype = .tq2_0, .block_k = 256, .stride4 = true, .func = gemv_tq2_0_k.gemvTQ2_0_Q8 },
    .{ .dtype = .tq1_0, .block_k = 256, .func = gemv_tq1_0_k.gemvTQ1_0_Q8 },
};

fn canUseQ8Gemv(dtype: DType, n: usize, k: usize) bool {
    if (n < gemv_common.q8_min_n or k < gemv_common.q8_min_k or
        k > gemv_common.max_q8_blocks * gemv_common.q8_input_block_elems)
    {
        return false;
    }
    inline for (q8_gemv_table) |e| {
        if (dtype == e.dtype) return (k & (e.block_k - 1)) == 0;
    }
    return false;
}

fn callGemvQ8(
    dtype: DType,
    xq: *const gemv_common.XQuant,
    w_data: [*]const u8,
    y: [*]f32,
    n: usize,
    k: usize,
    mask: *const gemv_kernel.BlockMask,
) void {
    inline for (q8_gemv_table) |e| {
        if (dtype == e.dtype) {
            e.func(xq, w_data, y, n, k, mask);
            return;
        }
    }
    unreachable;
}

fn prepareGemvQ8(x: [*]const f32, k: usize, dtype: DType, xq: *gemv_common.XQuant) ?gemv_kernel.BlockMask {
    if (!gemv_common.quantizeXToQ8(x, k, xq)) return null;
    inline for (q8_gemv_table) |e| {
        if (comptime e.stride4) {
            if (dtype == e.dtype) {
                gemv_common.permuteXQuantStride4(xq);
                break;
            }
        }
    }
    const mask_bs = gemv_kernel.maskBlockElems(dtype);
    return if (mask_bs > 0)
        gemv_kernel.blockMask(x, (k + mask_bs - 1) / mask_bs, mask_bs, k)
    else
        gemv_kernel.empty_block_mask;
}

const Q8GemmEntry = struct {
    dtype: DType,
    block_k: usize,
    block_bytes: usize,
    mod: type,
    fn_name: []const u8,
};

const q8_gemm_table = [_]Q8GemmEntry{
    .{ .dtype = .q8_0, .block_k = 32, .block_bytes = quant.q8_0_block_bytes, .mod = gemv_q8_0_k, .fn_name = "gemmQ8_0_Q8Chunk" },
    .{ .dtype = .q4_0, .block_k = 32, .block_bytes = quant.q4_0_block_bytes, .mod = gemv_q4_0_k, .fn_name = "gemmQ4_0_Q8Chunk" },
    .{ .dtype = .q4_k, .block_k = 256, .block_bytes = quant.q4_k_block_bytes, .mod = gemv_q4_k_k, .fn_name = "gemmQ4_K_Q8Chunk" },
    .{ .dtype = .q5_k, .block_k = 256, .block_bytes = quant.q5_k_block_bytes, .mod = gemv_q5_k_k, .fn_name = "gemmQ5_K_Q8Chunk" },
    .{ .dtype = .q6_k, .block_k = 256, .block_bytes = quant.q6_k_block_bytes, .mod = gemv_q6_k_k, .fn_name = "gemmQ6_K_Q8Chunk" },
};

fn canUseQ8Gemm(dtype: DType, n_out: usize, n_in: usize) bool {
    if (n_out < gemv_common.q8_min_n or n_in < gemv_common.q8_min_k) return false;
    inline for (q8_gemm_table) |e| {
        if (dtype == e.dtype) return (n_in & (e.block_k - 1)) == 0;
    }
    return false;
}

fn callGemmQ8Chunk(
    comptime T: usize,
    dtype: DType,
    xq: *const [T]gemv_common.XQuantChunk,
    w_row_start: [*]const u8,
    w_row_bytes: usize,
    k_off: usize,
    y: [*]f32,
    y_stride: usize,
    n_rows: usize,
    chunk_k: usize,
    first_chunk: bool,
) void {
    inline for (q8_gemm_table) |e| {
        if (dtype == e.dtype) {
            const w_off = w_row_start + (k_off / e.block_k) * e.block_bytes;
            @field(e.mod, e.fn_name)(T, xq, w_off, w_row_bytes, y, y_stride, n_rows, chunk_k, first_chunk);
            return;
        }
    }
    unreachable;
}

/// Scale row granularity dynamically to reduce atomic work-stealing overhead
/// while keeping >= 4 chunks per thread for load balance.
fn dynamicParallelGrain(total: usize, n_workers: usize) usize {
    const n_threads = n_workers + 1;
    const raw = total / (4 * n_threads);
    const aligned = (raw / 4) * 4;
    return @max(parallel_grain, aligned);
}

/// CPU backend with SIMD-optimized compute kernels.
/// Provides fallback implementations for all backend operations using
/// 8-wide SIMD vectors (V8) where beneficial. Supports all DType
/// quantization formats (Q2-Q8, BF16, F16, F32, FP8, MXFP4, NVFP4, TQ1).
pub const CpuBackend = struct {
    /// Optional thread pool for parallel GEMV. Null = single-threaded.
    pool: ?*ThreadPool = null,

    /// Allocate a KV cache slice, plain allocator on CPU. `n` is byte count.
    pub fn allocKvSlice(_: *CpuBackend, allocator: std.mem.Allocator, n: usize) error{OutOfMemory}![]u8 {
        return allocator.alloc(u8, n);
    }

    /// Free a KV cache slice allocated via allocKvSlice.
    pub fn freeKvSlice(_: *CpuBackend, allocator: std.mem.Allocator, slice: []u8) void {
        allocator.free(slice);
    }

    /// No device, so no DMA and nothing to page-lock. `mlock` on the CPU
    /// backend belongs to whoever owns the memory (see `expert_cache.zig`),
    /// not to the compute backend.
    pub fn hostRegister(_: *CpuBackend, _: [*]const u8, _: usize) bool {
        return false;
    }

    pub fn hostUnregister(_: *CpuBackend, _: [*]const u8, _: usize) void {}

    noinline fn tryGemvQ8(self: *CpuBackend, x: [*]const f32, w: TensorData, y: [*]f32, n: usize, k: usize) bool {
        var xq: gemv_common.XQuant = undefined;
        const mask = prepareGemvQ8(x, k, w.dtype, &xq) orelse return false;
        const rb = gemvRowBytes(w.dtype, k);
        if (self.pool) |pool| {
            if (n >= parallel_min_rows and rb > 0 and (n *| rb >= parallel_min_weight_bytes or n *| k >= parallel_min_gemv_elems)) {
                var ctx = GemvQ8Ctx{
                    .xq = &xq,
                    .w_data = w.data,
                    .y = y,
                    .k = k,
                    .row_bytes = rb,
                    .dtype = w.dtype,
                    .mask = &mask,
                };
                pool.parallelFor(n, dynamicParallelGrain(n, pool.n_workers), @ptrCast(&ctx), GemvQ8Ctx.work);
                return true;
            }
        }
        callGemvQ8(w.dtype, &xq, w.data, y, n, k, &mask);
        return true;
    }

    /// Performs general matrix-vector multiplication: y = W @ x.
    /// When a thread pool is available and n >= parallel_min_rows,
    /// rows are distributed across worker threads automatically.
    pub fn gemv(self: *CpuBackend, x: [*]const f32, w: TensorData, y: [*]f32, n: usize, k: usize) void {
        if (comptime gemv_common.has_avx2) {
            if (canUseQ8Gemv(w.dtype, n, k)) {
                if (self.tryGemvQ8(x, w, y, n, k)) return;
            }
        }
        if (self.pool) |pool| {
            if (n >= parallel_min_rows) {
                const rb = gemvRowBytes(w.dtype, k);
                if (rb > 0 and (n *| rb >= parallel_min_weight_bytes or n *| k >= parallel_min_gemv_elems)) {
                    const mask_bs = gemv_kernel.maskBlockElems(w.dtype);
                    const mask = if (mask_bs > 0)
                        gemv_kernel.blockMask(x, (k + mask_bs - 1) / mask_bs, mask_bs, k)
                    else
                        gemv_kernel.empty_block_mask;
                    var ctx = GemvCtx{
                        .x = x,
                        .w_data = w.data,
                        .y = y,
                        .k = k,
                        .row_bytes = rb,
                        .dtype = w.dtype,
                        .mask = &mask,
                    };
                    pool.parallelFor(n, dynamicParallelGrain(n, pool.n_workers), @ptrCast(&ctx), GemvCtx.work);
                    return;
                }
            }
        }
        gemvSeq(x, w, y, n, k);
    }

    /// Context for parallel pre-quantized AVX2 GEMV dispatch.
    const GemvQ8Ctx = struct {
        xq: *const gemv_common.XQuant,
        w_data: [*]const u8,
        y: [*]f32,
        k: usize,
        row_bytes: usize,
        dtype: DType,
        mask: *const gemv_kernel.BlockMask,

        fn work(ctx_ptr: *anyopaque, start: usize, end: usize) void {
            const ctx: *const GemvQ8Ctx = @ptrCast(@alignCast(ctx_ptr));
            const n_rows = end - start;
            const w_off = ctx.w_data + start * ctx.row_bytes;
            callGemvQ8(ctx.dtype, ctx.xq, w_off, ctx.y + start, n_rows, ctx.k, ctx.mask);
        }
    };

    /// Context for parallel GEMV dispatch. Each worker processes a slice of rows.
    const GemvCtx = struct {
        x: [*]const f32,
        w_data: [*]const u8,
        y: [*]f32,
        k: usize,
        row_bytes: usize,
        dtype: DType,
        mask: *const gemv_kernel.BlockMask,

        fn work(ctx_ptr: *anyopaque, start: usize, end: usize) void {
            const ctx: *const GemvCtx = @ptrCast(@alignCast(ctx_ptr));
            const n_rows = end - start;
            const w_off = ctx.w_data + start * ctx.row_bytes;
            gemv_kernel.gemvSeqMasked(ctx.x, w_off, ctx.dtype, ctx.y + start, n_rows, ctx.k, ctx.mask);
        }
    };

    /// Bytes per output row for each quantization format.
    /// Returns 0 for unsupported formats (fallback to sequential).
    const gemvRowBytes = gemv_kernel.gemvRowBytes;

    /// Sequential GEMV, delegates to gemv_kernel for dtype-specific dequantization.
    fn gemvSeq(x: [*]const f32, w: TensorData, y: [*]f32, n: usize, k: usize) void {
        gemv_kernel.gemvSeq(x, w.data, w.dtype, y, n, k);
    }

    /// Applies Root Mean Square Layer Normalization: output[i] = input[i] * weight[i] / rms(input).
    pub noinline fn rmsNorm(_: *CpuBackend, input: [*]const f32, weight: [*]const f32, output: [*]f32, n: usize, eps: f32) void {
        norm_kernel.rmsNorm(input, weight, output, n, eps);
    }

    /// Fused add + rms_norm: a[i] = a[i] + b[i], output = rms_norm(a+b, weight, eps).
    pub fn addRmsNorm(_: *CpuBackend, a: [*]f32, b: [*]const f32, weight: [*]const f32, output: [*]f32, n: usize, eps: f32) void {
        norm_kernel.addRmsNorm(a, b, weight, output, n, eps);
    }

    /// Fused rmsNorm + accumulate: b[i] += rmsNorm(a, weight, eps)[i].
    pub fn rmsNormAdd(_: *CpuBackend, a: [*]const f32, weight: [*]const f32, b: [*]f32, n: usize, eps: f32) void {
        norm_kernel.rmsNormAdd(a, weight, b, n, eps);
    }

    /// Applies SiLU (Swish) activation: x * sigmoid(x).
    pub fn silu(_: *CpuBackend, input: [*]const f32, output: [*]f32, n: usize) void {
        activation_kernel.silu(input, output, n);
    }

    /// Applies GELU activation: 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715*x³))).
    pub fn gelu(_: *CpuBackend, input: [*]const f32, output: [*]f32, n: usize) void {
        activation_kernel.gelu(input, output, n);
    }

    /// Element-wise addition: out[i] = a[i] + b[i].
    pub fn add(_: *CpuBackend, a: [*]const f32, b: [*]const f32, out: [*]f32, n: usize) void {
        elementwise_kernel.add(a, b, out, n);
    }

    /// Transposed GEMV: y[out_dim] = W^T @ x[in_dim] for Q8_0 3D weights.
    /// Block-structured loop reads the Q8_0 scale once per 32-element block
    /// and uses SIMD for the inner accumulation.
    pub fn gemvT(_: *CpuBackend, x: [*]const f32, w: [*]const u8, y: [*]f32, out_dim: usize, in_dim: usize) void {
        const V8 = @Vector(8, f32);
        const block_elems = quant.quant_block_elems; // 32
        const block_bytes = quant.q8_0_block_bytes; // 34
        const blocks_per_row = @divCeil(out_dim, block_elems);
        @memset(y[0..out_dim], 0);
        for (0..in_dim) |j| {
            const xj = x[j];
            const row_base = j * blocks_per_row * block_bytes;
            for (0..blocks_per_row) |blk_idx| {
                const blk_ptr = w + row_base + blk_idx * block_bytes;
                const scale: f32 = @floatCast(@as(f16, @bitCast(std.mem.readInt(u16, blk_ptr[0..2], .little))));
                const scaled_x = xj * scale;
                const sv: V8 = @splat(scaled_x);
                const q = blk_ptr + 2;
                const out_base = blk_idx * block_elems;
                const count = @min(block_elems, out_dim - out_base);
                var k: usize = 0;
                while (k + 8 <= count) : (k += 8) {
                    const raw: @Vector(8, u8) = q[k..][0..8].*;
                    const qv: V8 = @floatFromInt(@as(@Vector(8, i16), @intCast(@as(@Vector(8, i8), @bitCast(raw)))));
                    const cur: V8 = y[out_base + k ..][0..8].*;
                    y[out_base + k ..][0..8].* = @mulAdd(V8, qv, sv, cur);
                }
                while (k < count) : (k += 1) {
                    const val: f32 = @floatFromInt(@as(i8, @bitCast(q[k])));
                    y[out_base + k] = @mulAdd(f32, val, scaled_x, y[out_base + k]);
                }
            }
        }
    }

    /// All-reduce sum: dst[i] += src[i]. Used for tensor parallelism partial result accumulation.
    pub fn allReduceAdd(_: *CpuBackend, dst: [*]f32, src: [*]const f32, n: usize) void {
        const V8 = @Vector(8, f32);
        var i: usize = 0;
        while (i + 8 <= n) : (i += 8) {
            const d: V8 = dst[i..][0..8].*;
            const s: V8 = src[i..][0..8].*;
            dst[i..][0..8].* = d + s;
        }
        while (i < n) : (i += 1) dst[i] += src[i];
    }

    /// Scaled accumulate: dst[i] += src[i] * scale. SIMD-optimized with V8.
    pub fn addScaled(_: *CpuBackend, src: [*]const f32, dst: [*]f32, scale: f32, n: usize) void {
        const V8 = @Vector(8, f32);
        const sv: V8 = @splat(scale);
        var i: usize = 0;
        while (i + 8 <= n) : (i += 8) {
            const s: V8 = src[i..][0..8].*;
            const d: V8 = dst[i..][0..8].*;
            dst[i..][0..8].* = @mulAdd(V8, s, sv, d);
        }
        while (i < n) : (i += 1) {
            dst[i] = @mulAdd(f32, src[i], scale, dst[i]);
        }
    }

    /// Fused SiLU + multiply: out[i] = silu(a[i]) * b[i].
    pub fn siluMul(_: *CpuBackend, a: [*]const f32, b: [*]const f32, out: [*]f32, n: usize) void {
        activation_kernel.siluMul(a, b, out, n);
    }

    /// SwiGLU with clamped gate/up values to [-10, 10] (prevents exp overflow in SiLU).
    pub fn clampedSiluMul(_: *CpuBackend, gate: [*]const f32, up: [*]const f32, out: [*]f32, n: usize) void {
        activation_kernel.clampedSiluMul(gate, up, out, n);
    }

    /// Fused GELU + multiply: out[i] = gelu(a[i]) * b[i].
    /// Single-pass SIMD avoids a second cache traversal over the output buffer.
    pub fn geluMul(_: *CpuBackend, a: [*]const f32, b: [*]const f32, out: [*]f32, n: usize) void {
        activation_kernel.geluMul(a, b, out, n);
    }

    /// In-place per-head rmsNorm: applies same weight to n_heads independent heads.
    pub fn rmsNormMulti(self: *CpuBackend, data: [*]f32, weight: [*]const f32, n_heads: usize, head_dim: usize, eps: f32) void {
        for (0..n_heads) |h| {
            self.rmsNorm(data + h * head_dim, weight, data + h * head_dim, head_dim, eps);
        }
    }

    /// Element-wise multiplication: out[i] = a[i] * b[i].
    pub fn mul(_: *CpuBackend, a: [*]const f32, b: [*]const f32, out: [*]f32, n: usize) void {
        elementwise_kernel.mul(a, b, out, n);
    }

    /// Applies softmax normalization in-place.
    pub fn softmax(_: *CpuBackend, data: [*]f32, n: usize) void {
        softmax_kernel.softmaxSimd(softmax_width, data, n);
    }

    /// Applies Rotary Position Embedding (RoPE) in-place.
    pub fn rope(_: *CpuBackend, x: [*]f32, pos: usize, n_heads: usize, head_dim: usize, rope_dim: usize, theta: f32) void {
        rope_kernel.rope(x, pos, n_heads, head_dim, rope_dim, theta);
    }

    /// Interleaved 3D multimodal RoPE (Qwen3.5). Equals `rope` when T=H=W.
    pub fn ropeMrope(_: *CpuBackend, x: [*]f32, t_pos: usize, h_pos: usize, w_pos: usize, n_heads: usize, head_dim: usize, rope_dim: usize, theta: f32) void {
        rope_kernel.ropeMrope(x, t_pos, h_pos, w_pos, n_heads, head_dim, rope_dim, theta, rope_kernel.qwen35_mrope_section);
    }

    /// Looks up a token embedding row and dequantizes to f32.
    pub fn embLookup(_: *CpuBackend, table: TensorData, token_id: u32, output: [*]f32, dim: usize) void {
        emb_kernel.embLookup(table.data, table.dtype, token_id, output, dim);
    }

    /// L2 normalizes a vector in-place: x[i] /= sqrt(sum(x^2) + eps).
    pub fn l2Norm(_: *CpuBackend, x: [*]f32, n: usize, eps: f32) void {
        norm_kernel.l2Norm(x, n, eps);
    }

    /// In-place sigmoid-gated multiply: data[i] *= sigmoid(gate[i]).
    pub fn sigmoidMul(_: *CpuBackend, data: [*]f32, gate: [*]const f32, n: usize) void {
        elementwise_kernel.sigmoidMul(data, gate, n);
    }

    /// De-interleave paired blocks on CPU.
    pub fn deinterleave(_: *CpuBackend, input: [*]const f32, out_a: [*]f32, out_b: [*]f32, stride: usize, n_pairs: usize) void {
        elementwise_kernel.deinterleave(input, out_a, out_b, stride, n_pairs);
    }

    /// Split concatenated Q+gate per-head data into separate Q and gate arrays.
    /// Input layout: [Q0..Q_{hd-1}, G0..G_{hd-1}] × nh heads.
    /// Output: q_out[nh*hd], g_out[nh*hd].
    pub fn splitQGate(_: *CpuBackend, qg: [*]const f32, q_out: [*]f32, g_out: [*]f32, hd: usize, nh: usize) void {
        for (0..nh) |h| {
            const src = h * hd * 2;
            const dst = h * hd;
            @memcpy(q_out[dst..][0..hd], qg[src..][0..hd]);
            @memcpy(g_out[dst..][0..hd], qg[src + hd ..][0..hd]);
        }
    }

    /// No-op on CPU, operations are immediately visible.
    /// Whether `gemv` has a kernel for `dt`: false where `gemvSeq` panics.
    pub fn hasGemvKernel(_: *const CpuBackend, dt: DType) bool {
        return switch (dt) {
            .q5_1, .mlx_q, .gptq, .awq, .hqq, .unknown => false,
            else => true,
        };
    }

    pub fn sync(_: *CpuBackend) void {}

    /// No-op on CPU.
    pub fn beginBatch(_: *CpuBackend) void {}

    /// No-op on CPU.
    pub fn endBatch(_: *CpuBackend) void {}

    /// Returns backend information for display. Cache sizes and total memory
    /// are detected once and cached; available memory is always fresh.
    pub fn backendInfo(_: *const CpuBackend) backend_mod.BackendInfo {
        const Static = struct {
            var caches: CacheSizes = .{};
            var sys_mem: usize = 0;
            var detected: std.atomic.Value(bool) = .init(false);
            /// Spinlock for one-time detection. `caches` is three words, so two
            /// threads racing the `detected` check would publish a mix of both
            /// calls' results; `detected` excludes readers, not writers.
            var init_lock: std.atomic.Value(u8) = .init(0);
        };
        if (!Static.detected.load(.acquire)) {
            while (Static.init_lock.cmpxchgWeak(0, 1, .acquire, .monotonic) != null)
                std.atomic.spinLoopHint();
            defer Static.init_lock.store(0, .release);
            if (!Static.detected.load(.acquire)) {
                Static.caches = detectCacheSizes();
                Static.sys_mem = detectSystemMem();
                Static.detected.store(true, .release);
            }
        }
        const avail = detectAvailMem();
        return .{
            .name = "CPU",
            .device_name = detectCpuModel(),
            .total_mem = Static.sys_mem,
            .avail_mem = avail,
            .system_mem = Static.sys_mem,
            .system_avail = avail,
            .l1_cache = Static.caches.l1,
            .l2_cache = Static.caches.l2,
            .l3_cache = Static.caches.l3,
        };
    }

    /// NVFP4 SafeTensors GEMV: separate weight nibble + FP8 E4M3 scale arrays.
    pub fn gemvNvfp4St(_: *CpuBackend, x: [*]const f32, weight: [*]const u8, scale: [*]const u8, y: [*]f32, n: usize, k: usize) void {
        quant.gemvNvfp4St(x, weight, scale, y, n, k);
    }

    /// MLX affine quantized GEMV: packed integer weights + bf16 scales/biases.
    /// When a thread pool is available, parallelizes across output rows.
    /// MLX-Q GEMV. Marked noinline to ensure identical machine code regardless
    /// of calling context (Metal vs CPU backend dispatch). This prevents the
    /// compiler from generating context-dependent FP accumulation order.
    pub noinline fn gemvMlxQ(self: *CpuBackend, x: [*]const f32, weight: [*]const u8, scales: [*]const u8, biases: [*]const u8, y: [*]f32, n: usize, k: usize, bits: u32, group_size: u32) void {
        const gs: usize = group_size;
        if (self.pool) |pool| {
            if (n >= parallel_min_rows and n *| k >= parallel_min_elements) {
                var ctx = MlxGemvCtx{
                    .x = x,
                    .pw = @ptrCast(@alignCast(weight)),
                    .sc = @ptrCast(@alignCast(scales)),
                    .bi = @ptrCast(@alignCast(biases)),
                    .y = y,
                    .k = k,
                    .bits = bits,
                    .gs = gs,
                };
                pool.parallelFor(n, parallel_grain, @ptrCast(&ctx), MlxGemvCtx.work);
                return;
            }
        }
        mlx_ops.mlxGemvRows(x, @ptrCast(@alignCast(weight)), @ptrCast(@alignCast(scales)), @ptrCast(@alignCast(biases)), y, 0, n, k, bits, gs);
    }

    /// Context for parallel MLX GEMV dispatch.
    const MlxGemvCtx = struct {
        x: [*]const f32,
        pw: [*]const u32,
        sc: [*]const u16,
        bi: [*]const u16,
        y: [*]f32,
        k: usize,
        bits: u32,
        gs: usize,

        fn work(ctx_ptr: *anyopaque, start: usize, end: usize) void {
            const ctx: *const MlxGemvCtx = @ptrCast(@alignCast(ctx_ptr));
            mlx_ops.mlxGemvRows(ctx.x, ctx.pw, ctx.sc, ctx.bi, ctx.y, start, end - start, ctx.k, ctx.bits, ctx.gs);
        }
    };

    /// MXFP4 SafeTensors GEMV (U32-packed nibbles, E8M0 scales, no bias).
    /// MXFP4 GEMV. Noinline for identical code across backend dispatch contexts.
    pub noinline fn gemvMxfp4St(self: *CpuBackend, x: [*]const f32, weight: [*]const u8, scale: [*]const u8, y: [*]f32, n: usize, k: usize, gs: usize, sf: mlx_ops.Mxfp4ScaleFormat) void {
        if (self.pool) |pool| {
            if (n >= parallel_min_rows and n *| k >= parallel_min_elements) {
                var ctx = Mxfp4StCtx{
                    .x = x,
                    .pw = @ptrCast(@alignCast(weight)),
                    .scales_u8 = scale,
                    .y = y,
                    .k = k,
                    .gs = gs,
                    .sf = sf,
                };
                pool.parallelFor(n, parallel_grain, @ptrCast(&ctx), Mxfp4StCtx.work);
                return;
            }
        }
        mlx_ops.mlxMxfp4GemvRows(x, @ptrCast(@alignCast(weight)), scale, y, 0, n, k, gs, sf);
    }

    const Mxfp4StCtx = struct {
        x: [*]const f32,
        pw: [*]const u32,
        scales_u8: [*]const u8,
        y: [*]f32,
        k: usize,
        gs: usize,
        sf: mlx_ops.Mxfp4ScaleFormat,

        fn work(ctx_ptr: *anyopaque, start: usize, end: usize) void {
            const ctx: *const Mxfp4StCtx = @ptrCast(@alignCast(ctx_ptr));
            mlx_ops.mlxMxfp4GemvRows(ctx.x, ctx.pw, ctx.scales_u8, ctx.y, start, end - start, ctx.k, ctx.gs, ctx.sf);
        }
    };

    /// GPU-native MLX-Q GEMV delegate: on CPU, just calls gemvMlxQ.
    pub fn gemvMlxQGpu(self: *CpuBackend, x: [*]const f32, weight: [*]const u8, scales: [*]const u8, biases: [*]const u8, y: [*]f32, n: usize, k: usize, bits: u32, group_size: u32) void {
        self.gemvMlxQ(x, weight, scales, biases, y, n, k, bits, group_size);
    }
    /// GPU-native MXFP4 GEMV delegate: on CPU, just calls gemvMxfp4St.
    pub fn gemvMxfp4StGpu(self: *CpuBackend, x: [*]const f32, weight: [*]const u8, scale: [*]const u8, y: [*]f32, n: usize, k: usize, gs: usize, sf: mlx_ops.Mxfp4ScaleFormat) void {
        self.gemvMxfp4St(x, weight, scale, y, n, k, gs, sf);
    }

    /// GPTQ INT4 GEMV with thread pool parallelism.
    pub fn gemvGptq(self: *CpuBackend, x: [*]const f32, qweight: [*]const u32, scales: [*]const u16, qzeros: [*]const u32, y: [*]f32, n: usize, k: usize, group_size: u32) void {
        if (self.pool) |pool| {
            if (n >= parallel_min_rows and n *| k >= parallel_min_elements) {
                var ctx = GptqCtx{ .x = x, .qw = qweight, .scales = scales, .qzeros = qzeros, .y = y, .n = n, .k = k, .gs = group_size };
                pool.parallelFor(n, parallel_grain, @ptrCast(&ctx), GptqCtx.work);
                return;
            }
        }
        gptq_ops.gptqGemv(x, qweight, scales, qzeros, y, n, k, group_size);
    }

    const GptqCtx = struct {
        x: [*]const f32,
        qw: [*]const u32,
        scales: [*]const u16,
        qzeros: [*]const u32,
        y: [*]f32,
        n: usize,
        k: usize,
        gs: u32,

        fn work(ctx_ptr: *anyopaque, start: usize, end: usize) void {
            const ctx: *const GptqCtx = @ptrCast(@alignCast(ctx_ptr));
            gptq_ops.gptqGemvRows(ctx.x, ctx.qw, ctx.scales, ctx.qzeros, ctx.y, start, end - start, ctx.n, ctx.k, ctx.gs);
        }
    };

    /// AWQ INT4 GEMV with thread pool parallelism.
    pub fn gemvAwq(self: *CpuBackend, x: [*]const f32, qweight: [*]const u32, scales: [*]const u16, qzeros: [*]const u32, y: [*]f32, n: usize, k: usize, group_size: u32) void {
        if (self.pool) |pool| {
            if (n % 8 == 0 and n >= parallel_min_rows and n *| k >= parallel_min_elements) {
                const n_chunks = n / 8;
                const chunk_grain = @max(@as(usize, 2), dynamicParallelGrain(n_chunks, pool.n_workers));
                var ctx = AwqCtx{ .x = x, .qw = qweight, .scales = scales, .qzeros = qzeros, .y = y, .n = n, .k = k, .gs = group_size };
                pool.parallelFor(n_chunks, chunk_grain, @ptrCast(&ctx), AwqCtx.work);
                return;
            }
        }
        awq_ops.awqGemv(x, qweight, scales, qzeros, y, n, k, group_size);
    }

    const AwqCtx = struct {
        x: [*]const f32,
        qw: [*]const u32,
        scales: [*]const u16,
        qzeros: [*]const u32,
        y: [*]f32,
        n: usize,
        k: usize,
        gs: u32,

        fn work(ctx_ptr: *anyopaque, start: usize, end: usize) void {
            const ctx: *const AwqCtx = @ptrCast(@alignCast(ctx_ptr));
            awq_ops.awqGemvRows(ctx.x, ctx.qw, ctx.scales, ctx.qzeros, ctx.y, start * 8, (end - start) * 8, ctx.n, ctx.k, ctx.gs);
        }
    };

    /// HQQ (Half-Quadratic Quantization) GEMV: y = HQQ_dequant(w_q, scale, zero) @ x.
    pub fn gemvHqq(self: *CpuBackend, x: [*]const f32, w_q: [*]const u8, scale: [*]const u8, zero: [*]const u8, y: [*]f32, n: usize, k: usize, group_size: u32) void {
        const s16: [*]const u16 = @ptrCast(@alignCast(scale));
        const z16: [*]const u16 = @ptrCast(@alignCast(zero));
        if (self.pool) |pool| {
            if (n >= parallel_min_rows and n *| k >= parallel_min_elements) {
                var ctx = HqqCtx{ .x = x, .w_q = w_q, .scale = s16, .zero = z16, .y = y, .k = k, .gs = group_size };
                pool.parallelFor(n, dynamicParallelGrain(n, pool.n_workers), @ptrCast(&ctx), HqqCtx.work);
                return;
            }
        }
        hqq_ops.hqqGemv(x, w_q, s16, z16, y, n, k, group_size);
    }

    const HqqCtx = struct {
        x: [*]const f32,
        w_q: [*]const u8,
        scale: [*]const u16,
        zero: [*]const u16,
        y: [*]f32,
        k: usize,
        gs: u32,

        fn work(ctx_ptr: *anyopaque, start: usize, end: usize) void {
            const ctx: *const HqqCtx = @ptrCast(@alignCast(ctx_ptr));
            hqq_ops.hqqGemvRows(ctx.x, ctx.w_q, ctx.scale, ctx.zero, ctx.y, start, end - start, ctx.k, ctx.gs);
        }
    };

    noinline fn tryGemvMultiQ8(
        self: *CpuBackend,
        x: [*]const f32,
        ops: []const backend_mod.GemvOp,
        total_n: usize,
        k: usize,
        rb: usize,
        dtype: DType,
    ) bool {
        var xq: gemv_common.XQuant = undefined;
        const mask = prepareGemvQ8(x, k, dtype, &xq) orelse return false;
        var ctx = GemvMultiQ8Ctx{
            .xq = &xq,
            .k = k,
            .row_bytes = rb,
            .dtype = dtype,
            .ops = ops,
            .mask = &mask,
        };
        if (self.pool) |pool| {
            pool.parallelFor(total_n, dynamicParallelGrain(total_n, pool.n_workers), @ptrCast(&ctx), GemvMultiQ8Ctx.work);
        } else {
            GemvMultiQ8Ctx.work(@ptrCast(&ctx), 0, total_n);
        }
        return true;
    }

    /// Batched GEMV, fuses all ops into a single parallelFor to minimize
    /// thread wake/sleep overhead (~250 GEMV dispatches per token).
    pub fn gemvMulti(self: *CpuBackend, x: [*]const f32, ops: []const backend_mod.GemvOp, k: usize) void {
        if (ops.len == 0) return;

        // Check if all ops can be parallelized (same dtype, known row bytes)
        if (self.pool) |pool| {
            const dtype = ops[0].w.dtype;
            const rb = gemvRowBytes(dtype, k);
            var total_n: usize = 0;
            var all_same = rb > 0;
            for (ops) |op| {
                total_n = std.math.add(usize, total_n, op.n) catch {
                    all_same = false;
                    break;
                };
                if (op.w.dtype != dtype or op.mlx_scales != null) all_same = false;
            }

            if (all_same and total_n >= parallel_min_rows and (total_n *| rb >= parallel_min_weight_bytes or total_n *| k >= parallel_min_gemv_elems)) {
                if (comptime gemv_common.has_avx2) {
                    if (canUseQ8Gemv(dtype, total_n, k)) {
                        if (self.tryGemvMultiQ8(x, ops, total_n, k, rb, dtype)) return;
                    }
                }
                const mask_bs = gemv_kernel.maskBlockElems(dtype);
                const mask = if (mask_bs > 0)
                    gemv_kernel.blockMask(x, (k + mask_bs - 1) / mask_bs, mask_bs, k)
                else
                    gemv_kernel.empty_block_mask;
                var ctx = GemvMultiCtx{
                    .x = x,
                    .k = k,
                    .row_bytes = rb,
                    .dtype = dtype,
                    .ops = ops,
                    .mask = &mask,
                };
                pool.parallelFor(total_n, dynamicParallelGrain(total_n, pool.n_workers), @ptrCast(&ctx), GemvMultiCtx.work);
                return;
            }
        }

        // Fallback: sequential per-op dispatch
        for (ops) |op| {
            if (op.mlx_scales != null) {
                mlx_ops.mlxGemvRaw(x, @ptrCast(@alignCast(op.w.data)), @ptrCast(@alignCast(op.mlx_scales.?)), @ptrCast(@alignCast(op.mlx_biases.?)), op.y, op.n, k, op.mlx_bits, op.mlx_group_size);
            } else {
                self.gemv(x, op.w, op.y, op.n, k);
            }
        }
    }

    /// Context for batched parallel pre-quantized AVX2 GEMV.
    const GemvMultiQ8Ctx = struct {
        xq: *const gemv_common.XQuant,
        k: usize,
        row_bytes: usize,
        dtype: DType,
        ops: []const backend_mod.GemvOp,
        mask: *const gemv_kernel.BlockMask,

        fn work(ctx_ptr: *anyopaque, start: usize, end: usize) void {
            const ctx: *const GemvMultiQ8Ctx = @ptrCast(@alignCast(ctx_ptr));
            var pos: usize = 0;
            for (ctx.ops) |op| {
                const op_end = pos + op.n;
                if (start < op_end and end > pos) {
                    const local_start = if (start > pos) start - pos else 0;
                    const local_end = if (end < op_end) end - pos else op.n;
                    const n_rows = local_end - local_start;
                    const w_off = op.w.data + local_start * ctx.row_bytes;
                    callGemvQ8(ctx.dtype, ctx.xq, w_off, op.y + local_start, n_rows, ctx.k, ctx.mask);
                }
                pos = op_end;
                if (pos >= end) break;
            }
        }
    };

    /// Context for batched parallel GEMV. Maps virtual row indices to specific ops.
    const GemvMultiCtx = struct {
        x: [*]const f32,
        k: usize,
        row_bytes: usize,
        dtype: DType,
        ops: []const backend_mod.GemvOp,
        mask: *const gemv_kernel.BlockMask,

        fn work(ctx_ptr: *anyopaque, start: usize, end: usize) void {
            const ctx: *const GemvMultiCtx = @ptrCast(@alignCast(ctx_ptr));
            // Map virtual row range [start, end) to specific ops
            var pos: usize = 0;
            for (ctx.ops) |op| {
                const op_end = pos + op.n;
                if (start < op_end and end > pos) {
                    // This chunk overlaps with this op
                    const local_start = if (start > pos) start - pos else 0;
                    const local_end = if (end < op_end) end - pos else op.n;
                    const n_rows = local_end - local_start;
                    const w_off = op.w.data + local_start * ctx.row_bytes;
                    gemv_kernel.gemvSeqMasked(ctx.x, w_off, ctx.dtype, op.y + local_start, n_rows, ctx.k, ctx.mask);
                }
                pos = op_end;
                if (pos >= end) break;
            }
        }
    };

    /// Context for single-barrier chunked AVX2 Q8 tiled quantized GEMM.
    /// Quantizes up to 8 tokens per 1024-elem chunk into an L1d-resident stack buffer
    /// (12 KiB max, zero heap allocs) and falls back per token-tile to exact f32 on
    /// non-finite or extreme (`> 1e30`) inputs.
    const GemmQ8Ctx = struct {
        x: [*]const f32,
        w_data: [*]const u8,
        y: [*]f32,
        n_tok: usize,
        n_out: usize,
        n_in: usize,
        row_bytes: usize,
        dtype: DType,

        fn runTile(ctx: *const GemmQ8Ctx, comptime T: usize, start: usize, end: usize, t: usize) void {
            const n_rows = end - start;
            const w_row_start = ctx.w_data + start * ctx.row_bytes;
            const y_base = ctx.y + t * ctx.n_out + start;
            const max_chunk_k = gemv_common.max_q8_chunk_blocks * gemv_common.q8_input_block_elems;
            var xq: [T]gemv_common.XQuantChunk = undefined;
            var k_off: usize = 0;
            while (k_off < ctx.n_in) {
                const chunk_k = @min(max_chunk_k, ctx.n_in - k_off);
                var ok = true;
                inline for (0..T) |ti| {
                    if (!gemv_common.quantizeXToQ8Chunk(ctx.x + (t + ti) * ctx.n_in + k_off, chunk_k, &xq[ti])) {
                        ok = false;
                        break;
                    }
                }
                if (!ok) {
                    if (comptime T == 8) {
                        gemv_kernel.gemmTiledRows(4, ctx.x + t * ctx.n_in, w_row_start, ctx.dtype, y_base, ctx.n_out, n_rows, ctx.n_in);
                        gemv_kernel.gemmTiledRows(4, ctx.x + (t + 4) * ctx.n_in, w_row_start, ctx.dtype, y_base + 4 * ctx.n_out, ctx.n_out, n_rows, ctx.n_in);
                    } else {
                        gemv_kernel.gemmTiledRows(T, ctx.x + t * ctx.n_in, w_row_start, ctx.dtype, y_base, ctx.n_out, n_rows, ctx.n_in);
                    }
                    return;
                }
                callGemmQ8Chunk(T, ctx.dtype, &xq, w_row_start, ctx.row_bytes, k_off, y_base, ctx.n_out, n_rows, chunk_k, k_off == 0);
                k_off += chunk_k;
            }
        }

        fn runSlice(ctx: *const GemmQ8Ctx, start: usize, end: usize) void {
            var t: usize = 0;
            while (t + gemv_common.max_gemm_q8_tokens <= ctx.n_tok) : (t += gemv_common.max_gemm_q8_tokens) {
                ctx.runTile(gemv_common.max_gemm_q8_tokens, start, end, t);
            }
            while (t + 4 <= ctx.n_tok) : (t += 4) {
                ctx.runTile(4, start, end, t);
            }
            switch (ctx.n_tok - t) {
                0 => {},
                1 => ctx.runTile(1, start, end, t),
                2 => ctx.runTile(2, start, end, t),
                3 => ctx.runTile(3, start, end, t),
                else => unreachable,
            }
        }

        fn work(ctx_ptr: *anyopaque, start: usize, end: usize) void {
            const ctx: *const GemmQ8Ctx = @ptrCast(@alignCast(ctx_ptr));
            ctx.runSlice(start, end);
        }
    };

    /// Context for single-barrier tiled quantized GEMM over output row slices.
    const GemmTiledCtx = struct {
        x: [*]const f32,
        w_data: [*]const u8,
        y: [*]f32,
        n_tok: usize,
        n_out: usize,
        n_in: usize,
        row_bytes: usize,
        dtype: DType,

        fn runSlice(ctx: *const GemmTiledCtx, start: usize, end: usize) void {
            const n_rows = end - start;
            const w_off = ctx.w_data + start * ctx.row_bytes;
            var t: usize = 0;
            while (t + 4 <= ctx.n_tok) : (t += 4) {
                gemv_kernel.gemmTiledRows(4, ctx.x + t * ctx.n_in, w_off, ctx.dtype, ctx.y + t * ctx.n_out + start, ctx.n_out, n_rows, ctx.n_in);
            }
            const rem = ctx.n_tok - t;
            switch (rem) {
                0 => {},
                1 => gemv_kernel.gemmTiledRows(1, ctx.x + t * ctx.n_in, w_off, ctx.dtype, ctx.y + t * ctx.n_out + start, ctx.n_out, n_rows, ctx.n_in),
                2 => gemv_kernel.gemmTiledRows(2, ctx.x + t * ctx.n_in, w_off, ctx.dtype, ctx.y + t * ctx.n_out + start, ctx.n_out, n_rows, ctx.n_in),
                3 => gemv_kernel.gemmTiledRows(3, ctx.x + t * ctx.n_in, w_off, ctx.dtype, ctx.y + t * ctx.n_out + start, ctx.n_out, n_rows, ctx.n_in),
                else => unreachable,
            }
        }

        fn work(ctx_ptr: *anyopaque, start: usize, end: usize) void {
            const ctx: *const GemmTiledCtx = @ptrCast(@alignCast(ctx_ptr));
            ctx.runSlice(start, end);
        }
    };

    /// GEMM: Y[n_tok x n_out] = X[n_tok x n_in] @ W[n_out x n_in]^T.
    /// Uses Accelerate SGEMM for F32 on macOS, chunked AVX2 Q8 tiled micro-kernels
    /// (with exact f32 fallback) or f32 tiled micro-kernels for q4_0/q8_0/q4_k/q5_k/q6_k,
    /// and gemv otherwise.
    pub fn gemm(self: *CpuBackend, x: [*]const f32, w: TensorData, y: [*]f32, n_tok: usize, n_out: usize, n_in: usize) void {
        if (n_tok == 0 or n_out == 0 or n_in == 0) return;
        // Accelerate.framework: full SGEMM for F32 weights (AMX-accelerated, ~4x faster)
        // Only available when Metal/Accelerate is linked (enable_metal controls this).
        if (comptime builtin.target.os.tag == .macos and build_options.enable_metal) {
            if (w.dtype == .f32) {
                const accel = @import("accelerate.zig");
                accel.sgemm(n_tok, n_out, n_in, x, @ptrCast(@alignCast(w.data)), y);
                return;
            }
        }
        if (n_tok == 1) {
            self.gemv(x, w, y, n_out, n_in);
            return;
        }
        if (comptime gemv_common.has_avx2) {
            if (canUseQ8Gemm(w.dtype, n_out, n_in)) {
                const rb = gemvRowBytes(w.dtype, n_in);
                if (rb > 0) {
                    var ctx = GemmQ8Ctx{
                        .x = x,
                        .w_data = w.data,
                        .y = y,
                        .n_tok = n_tok,
                        .n_out = n_out,
                        .n_in = n_in,
                        .row_bytes = rb,
                        .dtype = w.dtype,
                    };
                    if (self.pool) |pool| {
                        if (n_out >= parallel_min_rows and (n_tok *| (n_out *| rb) >= parallel_min_weight_bytes or n_tok *| (n_out *| n_in) >= parallel_min_gemv_elems)) {
                            pool.parallelFor(n_out, dynamicParallelGrain(n_out, pool.n_workers), @ptrCast(&ctx), GemmQ8Ctx.work);
                            return;
                        }
                    }
                    ctx.runSlice(0, n_out);
                    return;
                }
            }
        }
        if (gemv_kernel.hasTiledGemm(w.dtype)) {
            const rb = gemvRowBytes(w.dtype, n_in);
            if (rb > 0) {
                var ctx = GemmTiledCtx{
                    .x = x,
                    .w_data = w.data,
                    .y = y,
                    .n_tok = n_tok,
                    .n_out = n_out,
                    .n_in = n_in,
                    .row_bytes = rb,
                    .dtype = w.dtype,
                };
                if (self.pool) |pool| {
                    if (n_out >= parallel_min_rows and (n_tok *| (n_out *| rb) >= parallel_min_weight_bytes or n_tok *| (n_out *| n_in) >= parallel_min_gemv_elems)) {
                        pool.parallelFor(n_out, dynamicParallelGrain(n_out, pool.n_workers), @ptrCast(&ctx), GemmTiledCtx.work);
                        return;
                    }
                }
                ctx.runSlice(0, n_out);
                return;
            }
        }
        for (0..n_tok) |t| {
            self.gemv(x + t * n_in, w, y + t * n_out, n_out, n_in);
        }
    }

    /// Apply RMS normalization independently to each of n_tok rows.
    pub fn rmsNormBatched(self: *CpuBackend, input: [*]const f32, weight: [*]const f32, output: [*]f32, n_tok: usize, dim: usize, eps: f32) void {
        for (0..n_tok) |t| self.rmsNorm(input + t * dim, weight, output + t * dim, dim, eps);
    }

    /// Apply RoPE to n_tok vectors at positions[0..n_tok].
    pub fn ropeBatched(_: *CpuBackend, x: [*]f32, positions: [*]const u32, n_tok: usize, n_heads: usize, head_dim: usize, rope_dim: usize, theta: f32) void {
        const stride = n_heads * head_dim;
        for (0..n_tok) |t| rope_kernel.rope(x + t * stride, positions[t], n_heads, head_dim, rope_dim, theta);
    }

    /// Prefill attention: causal self-attention for n_tok new tokens.
    /// Appends all KV data in bulk, then computes attention per token
    /// with parallel head dispatch via the thread pool.
    pub fn sdpaPrefill(self: *CpuBackend, q: [*]const f32, k: [*]const f32, v: [*]const f32, kv_keys: []u8, kv_values: []u8, output: [*]f32, nh: usize, nkv: usize, hd: usize, prev_len: usize, n_tok: usize, scale: f32, kv_type_k: KvQuantType, kv_type_v: KvQuantType) void {
        const kvd = nkv * hd;

        // Bulk KV append: store all n_tok key/value vectors into the cache
        for (0..n_tok) |t| {
            const src_off = t * kvd;
            const dst_elem = (prev_len + t) * kvd;
            const dst_byte_k = kv_quant.kvByteOffset(kv_type_k, dst_elem);
            const dst_byte_v = kv_quant.kvByteOffset(kv_type_v, dst_elem);
            kv_quant.kvStore(kv_keys.ptr + dst_byte_k, k + src_off, kvd, kv_type_k);
            kv_quant.kvStore(kv_values.ptr + dst_byte_v, v + src_off, kvd, kv_type_v);
        }

        // Single pool barrier across all (token, query_head) pairs.
        const total_tasks = n_tok * nh;
        const max_sl = prev_len + n_tok;
        const use_pool = if (self.pool) |_| (total_tasks >= sdpa_parallel_min_heads and total_tasks *| max_sl >= sdpa_parallel_min_elems) else false;
        const PrefillCtx = struct {
            q: [*]const f32,
            keys: [*]const u8,
            values: [*]const u8,
            output: [*]f32,
            nh: usize,
            nkv: usize,
            hd: usize,
            prev_len: usize,
            scale: f32,
            kv_type_k: KvQuantType,
            kv_type_v: KvQuantType,
            is_f32: bool,

            fn work(raw: *anyopaque, start: usize, end: usize) void {
                const c: *@This() = @ptrCast(@alignCast(raw));
                const n_h_hd = c.nh * c.hd;
                for (start..end) |idx| {
                    const t = idx / c.nh;
                    const h = idx % c.nh;
                    const sl = c.prev_len + t + 1;
                    const off = t * n_h_hd;
                    if (c.is_f32) {
                        const fk: [*]const f32 = @ptrCast(@alignCast(c.keys));
                        const fv: [*]const f32 = @ptrCast(@alignCast(c.values));
                        sdpa_kernel.sdpaHead(c.q + off, fk, fv, c.output + off, h, c.nh, c.nkv, c.hd, sl, c.scale);
                    } else {
                        sdpa_kernel.sdpaQuantHead(c.q + off, c.keys, c.values, c.output + off, h, c.nh, c.nkv, c.hd, sl, c.scale, c.kv_type_k, c.kv_type_v);
                    }
                }
            }
        };
        var ctx = PrefillCtx{
            .q = q,
            .keys = kv_keys.ptr,
            .values = kv_values.ptr,
            .output = output,
            .nh = nh,
            .nkv = nkv,
            .hd = hd,
            .prev_len = prev_len,
            .scale = scale,
            .kv_type_k = kv_type_k,
            .kv_type_v = kv_type_v,
            .is_f32 = kv_type_k == .f32 and kv_type_v == .f32,
        };
        if (use_pool) {
            self.pool.?.parallelForExact(total_tasks, 1, @ptrCast(&ctx), PrefillCtx.work);
        } else {
            PrefillCtx.work(@ptrCast(&ctx), 0, total_tasks);
        }
    }

    /// Minimum query heads to justify parallelizing SDPA across heads.
    const sdpa_parallel_min_heads: usize = 4;

    const KvQuantType = kv_quant.KvQuantType;
    /// Minimum score-matrix elements (nh*sl) for SDPA pool dispatch. At short
    /// context each head's work is a few microseconds, below dispatch cost;
    /// the head-count gate alone parallelized every layer every token even
    /// at seq_len=1.
    const sdpa_parallel_min_elems: usize = 8192;

    /// CPU scaled dot-product attention with KV cache append.
    /// Parallelizes across query heads when a thread pool is available.
    /// Supports quantized KV cache: quantizes k_new/v_new on append,
    /// dequantizes during QK dot products and V accumulation.
    pub fn sdpa(self: *CpuBackend, q: [*]const f32, keys: []u8, values: []u8, k_new: [*]const f32, v_new: [*]const f32, output: [*]f32, nh: usize, nkv: usize, hd: usize, seq_len: usize, scale: f32, kv_type_k: KvQuantType, kv_type_v: KvQuantType) void {
        const kvd = nkv * hd;

        // KV append: quantize k_new/v_new into cache at position seq_len
        const k_elem_off = seq_len * kvd;
        const v_elem_off = k_elem_off;
        const k_byte_off = kv_quant.kvByteOffset(kv_type_k, k_elem_off);
        const v_byte_off = kv_quant.kvByteOffset(kv_type_v, v_elem_off);
        kv_quant.kvStore(keys.ptr + k_byte_off, k_new, kvd, kv_type_k);
        kv_quant.kvStore(values.ptr + v_byte_off, v_new, kvd, kv_type_v);

        // f32 fast path: cast to [*]f32 and use existing SIMD kernel for zero regression
        if (kv_type_k == .f32 and kv_type_v == .f32) {
            const f32_keys: [*]const f32 = @ptrCast(@alignCast(keys.ptr));
            const f32_vals: [*]const f32 = @ptrCast(@alignCast(values.ptr));
            if (self.pool) |pool| {
                if (nh >= sdpa_parallel_min_heads and nh *| (seq_len + 1) >= sdpa_parallel_min_elems) {
                    var ctx = SdpaF32Ctx{
                        .q = q,
                        .keys = f32_keys,
                        .values = f32_vals,
                        .output = output,
                        .nh = nh,
                        .nkv = nkv,
                        .hd = hd,
                        .sl = seq_len + 1,
                        .scale = scale,
                    };
                    pool.parallelFor(nh, 1, @ptrCast(&ctx), SdpaF32Ctx.work);
                    return;
                }
            }
            sdpa_kernel.sdpaHeads(q, f32_keys, f32_vals, output, nh, nkv, hd, seq_len + 1, scale);
            return;
        }

        // Quantized path: use kvDot/kvMulAccum
        if (self.pool) |pool| {
            if (nh >= sdpa_parallel_min_heads and nh *| (seq_len + 1) >= sdpa_parallel_min_elems) {
                var ctx = SdpaQuantCtx{
                    .q = q,
                    .keys = keys.ptr,
                    .values = values.ptr,
                    .output = output,
                    .nh = nh,
                    .nkv = nkv,
                    .hd = hd,
                    .sl = seq_len + 1,
                    .scale = scale,
                    .kv_type_k = kv_type_k,
                    .kv_type_v = kv_type_v,
                };
                pool.parallelFor(nh, 1, @ptrCast(&ctx), SdpaQuantCtx.work);
                return;
            }
        }
        sdpa_kernel.sdpaQuantHeads(q, keys.ptr, values.ptr, output, nh, nkv, hd, seq_len + 1, scale, kv_type_k, kv_type_v);
    }

    /// Context for parallel f32 SDPA dispatch across query heads.
    const SdpaF32Ctx = struct {
        q: [*]const f32,
        keys: [*]const f32,
        values: [*]const f32,
        output: [*]f32,
        nh: usize,
        nkv: usize,
        hd: usize,
        sl: usize,
        scale: f32,

        fn work(ctx_ptr: *anyopaque, start: usize, end: usize) void {
            const ctx: *const SdpaF32Ctx = @ptrCast(@alignCast(ctx_ptr));
            for (start..end) |h| {
                sdpa_kernel.sdpaHead(ctx.q, ctx.keys, ctx.values, ctx.output, h, ctx.nh, ctx.nkv, ctx.hd, ctx.sl, ctx.scale);
            }
        }
    };

    /// Context for parallel quantized SDPA dispatch across query heads.
    const SdpaQuantCtx = struct {
        q: [*]const f32,
        keys: [*]const u8,
        values: [*]const u8,
        output: [*]f32,
        nh: usize,
        nkv: usize,
        hd: usize,
        sl: usize,
        scale: f32,
        kv_type_k: KvQuantType,
        kv_type_v: KvQuantType,

        fn work(ctx_ptr: *anyopaque, start: usize, end: usize) void {
            const ctx: *const SdpaQuantCtx = @ptrCast(@alignCast(ctx_ptr));
            for (start..end) |h| {
                sdpa_kernel.sdpaQuantHead(ctx.q, ctx.keys, ctx.values, ctx.output, h, ctx.nh, ctx.nkv, ctx.hd, ctx.sl, ctx.scale, ctx.kv_type_k, ctx.kv_type_v);
            }
        }
    };

    /// Paged SDPA: block-table-indexed attention for non-contiguous KV cache.
    /// Parallelizes across query heads when a thread pool is available.
    pub fn sdpaPaged(self: *CpuBackend, q: [*]const f32, kv_view: backend_mod.PagedKvView, k_new: [*]const f32, v_new: [*]const f32, output: [*]f32, nh: usize, nkv: usize, hd: usize, scale: f32, _: KvQuantType, _: KvQuantType) void {
        // Thread-parallel dispatch across query heads
        if (self.pool) |pool| {
            if (nh >= sdpa_parallel_min_heads and nh *| (kv_view.seq_len + 1) >= sdpa_parallel_min_elems) {
                // Append KV first (single-threaded, one position)
                const kvd = nkv * hd;
                const k_dst = kv_view.keyPtrMut(kv_view.seq_len);
                const v_dst = kv_view.valuePtrMut(kv_view.seq_len);
                @memcpy(k_dst[0..kvd], k_new[0..kvd]);
                @memcpy(v_dst[0..kvd], v_new[0..kvd]);

                var ctx = SdpaPagedCtx{
                    .q = q,
                    .kv_view = kv_view,
                    .output = output,
                    .nh = nh,
                    .nkv = nkv,
                    .hd = hd,
                    .sl = kv_view.seq_len + 1,
                    .scale = scale,
                };
                pool.parallelFor(nh, 1, @ptrCast(&ctx), SdpaPagedCtx.work);
                return;
            }
        }
        sdpa_kernel.sdpaPagedHeads(q, kv_view, k_new, v_new, output, nh, nkv, hd, scale);
    }

    const SdpaPagedCtx = struct {
        q: [*]const f32,
        kv_view: backend_mod.PagedKvView,
        output: [*]f32,
        nh: usize,
        nkv: usize,
        hd: usize,
        sl: usize,
        scale: f32,

        fn work(ctx_ptr: *anyopaque, start: usize, end: usize) void {
            const ctx: *const SdpaPagedCtx = @ptrCast(@alignCast(ctx_ptr));
            for (start..end) |h| {
                sdpa_kernel.sdpaPagedHead(ctx.q, ctx.kv_view, ctx.output, h, ctx.nh, ctx.nkv, ctx.hd, ctx.sl, ctx.scale);
            }
        }
    };

    /// SDPA with per-head max/sum statistics for online softmax (split-attention merge path).
    pub fn sdpaWithStats(self: *CpuBackend, q: [*]const f32, keys: []u8, values: []u8, k_new: [*]const f32, v_new: [*]const f32, output: [*]f32, head_max: [*]f32, head_sum: [*]f32, nh: usize, nkv: usize, hd: usize, seq_len: usize, scale: f32, kv_type_k: KvQuantType, kv_type_v: KvQuantType) void {
        const kvd = nkv * hd;

        // KV append: quantize k_new/v_new into cache at position seq_len
        const k_byte_off = kv_quant.kvByteOffset(kv_type_k, seq_len * kvd);
        const v_byte_off = kv_quant.kvByteOffset(kv_type_v, seq_len * kvd);
        kv_quant.kvStore(keys.ptr + k_byte_off, k_new, kvd, kv_type_k);
        kv_quant.kvStore(values.ptr + v_byte_off, v_new, kvd, kv_type_v);

        if (self.pool) |pool| {
            if (nh >= sdpa_parallel_min_heads and nh *| (seq_len + 1) >= sdpa_parallel_min_elems) {
                var ctx = SdpaQuantWithStatsCtx{
                    .q = q,
                    .keys = keys.ptr,
                    .values = values.ptr,
                    .output = output,
                    .head_max = head_max,
                    .head_sum = head_sum,
                    .nh = nh,
                    .nkv = nkv,
                    .hd = hd,
                    .sl = seq_len + 1,
                    .scale = scale,
                    .kv_type_k = kv_type_k,
                    .kv_type_v = kv_type_v,
                };
                pool.parallelFor(nh, 1, @ptrCast(&ctx), SdpaQuantWithStatsCtx.work);
                return;
            }
        }
        sdpa_kernel.sdpaQuantHeadsWithStats(q, keys.ptr, values.ptr, output, nh, nkv, hd, seq_len + 1, scale, kv_type_k, kv_type_v, head_max, head_sum);
    }

    /// Context for parallel quantized SDPA with stats dispatch across query heads.
    const SdpaQuantWithStatsCtx = struct {
        q: [*]const f32,
        keys: [*]const u8,
        values: [*]const u8,
        output: [*]f32,
        head_max: [*]f32,
        head_sum: [*]f32,
        nh: usize,
        nkv: usize,
        hd: usize,
        sl: usize,
        scale: f32,
        kv_type_k: KvQuantType,
        kv_type_v: KvQuantType,

        fn work(ctx_ptr: *anyopaque, start: usize, end: usize) void {
            const ctx: *const SdpaQuantWithStatsCtx = @ptrCast(@alignCast(ctx_ptr));
            for (start..end) |h| {
                sdpa_kernel.sdpaQuantHeadWithStats(ctx.q, ctx.keys, ctx.values, ctx.output, h, ctx.nh, ctx.nkv, ctx.hd, ctx.sl, ctx.scale, ctx.kv_type_k, ctx.kv_type_v, &ctx.head_max[h], &ctx.head_sum[h]);
            }
        }
    };

    /// Tree-masked SDPA for DDTree speculative decoding verification.
    /// Processes n_nodes tree queries against shared prefix KV + masked tree KV.
    pub fn sdpaTree(self: *CpuBackend, q_all: [*]const f32, prefix_keys: [*]const u8, prefix_values: [*]const u8, tree_keys: [*]const f32, tree_values: [*]const f32, output: [*]f32, ancestor_masks: [*]const [8]u64, nh: usize, nkv: usize, hd: usize, prefix_len: usize, n_nodes: u32, scale: f32, kv_type_k: KvQuantType, kv_type_v: KvQuantType) void {
        const total: usize = @as(usize, n_nodes) * nh;
        if (self.pool) |pool| {
            if (total >= sdpa_parallel_min_heads and total *| (prefix_len + n_nodes) >= sdpa_parallel_min_elems) {
                if (hd > sdpa_tree_kernel.max_head_dim) @panic("CPU tree SDPA: hd exceeds max_head_dim");
                if (n_nodes > sdpa_tree_kernel.max_tree_nodes) @panic("CPU tree SDPA: n_nodes exceeds max_tree_nodes");
                if (prefix_len + n_nodes > sdpa_tree_kernel.max_sdpa_seq_len) @panic("CPU tree SDPA: prefix_len + n_nodes exceeds max_sdpa_seq_len");
                const TreeCtx = struct {
                    q_all: [*]const f32,
                    prefix_keys: [*]const u8,
                    prefix_values: [*]const u8,
                    tree_keys: [*]const f32,
                    tree_values: [*]const f32,
                    output: [*]f32,
                    ancestor_masks: [*]const [8]u64,
                    nh: usize,
                    nkv: usize,
                    hd: usize,
                    prefix_len: usize,
                    n_nodes: u32,
                    scale: f32,
                    kv_type_k: KvQuantType,
                    kv_type_v: KvQuantType,

                    fn work(raw: *anyopaque, start: usize, end: usize) void {
                        const c: *@This() = @ptrCast(@alignCast(raw));
                        for (start..end) |idx| {
                            sdpa_tree_kernel.sdpaTreeNodeHead(
                                c.q_all,
                                c.prefix_keys,
                                c.prefix_values,
                                c.tree_keys,
                                c.tree_values,
                                c.output,
                                c.ancestor_masks,
                                idx / c.nh,
                                idx % c.nh,
                                c.nh,
                                c.nkv,
                                c.hd,
                                c.prefix_len,
                                c.n_nodes,
                                c.scale,
                                c.kv_type_k,
                                c.kv_type_v,
                            );
                        }
                    }
                };
                var ctx = TreeCtx{
                    .q_all = q_all,
                    .prefix_keys = prefix_keys,
                    .prefix_values = prefix_values,
                    .tree_keys = tree_keys,
                    .tree_values = tree_values,
                    .output = output,
                    .ancestor_masks = ancestor_masks,
                    .nh = nh,
                    .nkv = nkv,
                    .hd = hd,
                    .prefix_len = prefix_len,
                    .n_nodes = n_nodes,
                    .scale = scale,
                    .kv_type_k = kv_type_k,
                    .kv_type_v = kv_type_v,
                };
                pool.parallelForExact(total, 1, @ptrCast(&ctx), TreeCtx.work);
                return;
            }
        }
        sdpa_tree_kernel.sdpaTree(q_all, prefix_keys, prefix_values, tree_keys, tree_values, output, ancestor_masks, nh, nkv, hd, prefix_len, n_nodes, scale, kv_type_k, kv_type_v);
    }

    /// DeltaNet SSM recurrence: conv1d + L2 norm + recurrence + gated output.
    /// When a thread pool is available, parallelizes across v-heads.
    pub fn deltaNet(self: *CpuBackend, conv_in: [*]const f32, conv_out: [*]f32, z_buf: [*]const f32, alpha_buf: [*]const f32, beta_buf: [*]const f32, output: [*]f32, conv_state: [*]f32, ssm_state: []f32, ssm_a: [*]const f32, dt_bias: [*]const f32, conv_w: [*]const f32, ssm_norm_w: [*]const f32, p: backend_mod.DeltaNetParams) void {
        const num_v_heads: usize = p.num_v_heads;
        const num_k_heads: usize = p.num_k_heads;
        const head_k_dim: usize = p.head_k_dim;
        if (num_v_heads > max_deltanet_v_heads) @panic("CPU deltaNet: num_v_heads exceeds max_deltanet_v_heads");

        // 1. Gate & beta computation
        var gate_vals: [max_deltanet_v_heads]f32 = undefined;
        var beta_vals: [max_deltanet_v_heads]f32 = undefined;
        for (0..num_v_heads) |h| {
            const alpha_biased = alpha_buf[h] + dt_bias[h];
            gate_vals[h] = ssm_a[h] * math_ops.softplus(alpha_biased);
            beta_vals[h] = math_ops.sigmoid(beta_buf[h]);
        }

        // 2. Conv1d + SiLU
        ssm_ops.causalConv1dSilu(conv_out, conv_state, conv_in, conv_w, null, p.conv_ch, p.d_conv);

        // 3. L2 normalize Q and K per head
        // GGUF (llama.cpp) rearranges to Q,K,V order.
        // SafeTensors/HF keeps original K,Q,V order (split at key_dim, 2*key_dim).
        const q_off: usize = if (p.kqv_order) num_k_heads * head_k_dim else 0;
        const k_off: usize = if (p.kqv_order) 0 else num_k_heads * head_k_dim;
        for (0..num_k_heads) |h| {
            inline for ([_]usize{ q_off, k_off }) |base_off| {
                norm_kernel.l2Norm(conv_out + base_off + h * head_k_dim, head_k_dim, p.rms_eps);
            }
        }

        // 4. Recurrence + gated output, parallelized across v-heads
        const q_ptr = conv_out + q_off;
        const k_ptr = conv_out + k_off;
        const v_off: usize = 2 * num_k_heads * head_k_dim;
        const v_ptr = conv_out + v_off;

        if (self.pool) |pool| {
            if (num_v_heads >= deltanet_parallel_min_heads) {
                var ctx = DeltaNetHeadCtx{
                    .gate_vals = &gate_vals,
                    .beta_vals = &beta_vals,
                    .q_ptr = q_ptr,
                    .k_ptr = k_ptr,
                    .v_ptr = v_ptr,
                    .output = output,
                    .ssm_state = ssm_state.ptr,
                    .z_buf = z_buf,
                    .ssm_norm_w = ssm_norm_w,
                    .p = p,
                };
                pool.parallelFor(num_v_heads, 1, @ptrCast(&ctx), DeltaNetHeadCtx.work);
                return;
            }
        }
        // Fallback: sequential
        for (0..num_v_heads) |h| {
            deltanet_kernel.deltaNetHead(h, &gate_vals, &beta_vals, q_ptr, k_ptr, v_ptr, output, ssm_state.ptr, z_buf, ssm_norm_w, p);
        }
    }

    /// Context for parallel DeltaNet dispatch across v-heads.
    const DeltaNetHeadCtx = struct {
        gate_vals: *const [max_deltanet_v_heads]f32,
        beta_vals: *const [max_deltanet_v_heads]f32,
        q_ptr: [*]const f32,
        k_ptr: [*]const f32,
        v_ptr: [*]const f32,
        output: [*]f32,
        ssm_state: [*]f32,
        z_buf: [*]const f32,
        ssm_norm_w: [*]const f32,
        p: backend_mod.DeltaNetParams,

        fn work(ctx_ptr: *anyopaque, start: usize, end: usize) void {
            const ctx: *const DeltaNetHeadCtx = @ptrCast(@alignCast(ctx_ptr));
            for (start..end) |h| {
                deltanet_kernel.deltaNetHead(h, ctx.gate_vals, ctx.beta_vals, ctx.q_ptr, ctx.k_ptr, ctx.v_ptr, ctx.output, ctx.ssm_state, ctx.z_buf, ctx.ssm_norm_w, ctx.p);
            }
        }
    };
};

// ── Tests ───────────────────────────────────────────────────────────

test "CpuBackend, allocKvSlice and freeKvSlice" {
    const allocator = std.testing.allocator;
    var be = CpuBackend{};
    const slice = try be.allocKvSlice(allocator, 1024);
    try std.testing.expectEqual(@as(usize, 1024), slice.len);
    // Verify memory is writable.
    @memset(slice, 0xAA);
    try std.testing.expectEqual(@as(u8, 0xAA), slice[0]);
    try std.testing.expectEqual(@as(u8, 0xAA), slice[1023]);
    be.freeKvSlice(allocator, slice);
}

test "CpuBackend, addScaled" {
    var be = CpuBackend{};
    var dst = [_]f32{ 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0 };
    const src = [_]f32{ 10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0, 90.0, 100.0 };
    be.addScaled(&src, &dst, 0.5, 10);
    // dst[i] = dst[i] + src[i] * 0.5
    try std.testing.expectApproxEqAbs(@as(f32, 6.0), dst[0], 1e-6); // 1 + 10*0.5
    try std.testing.expectApproxEqAbs(@as(f32, 12.0), dst[1], 1e-6); // 2 + 20*0.5
    try std.testing.expectApproxEqAbs(@as(f32, 60.0), dst[9], 1e-6); // 10 + 100*0.5
}

test "CpuBackend, allReduceAdd" {
    var be = CpuBackend{};
    var dst = [_]f32{ 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0 };
    const src = [_]f32{ 10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0, 90.0, 100.0 };
    be.allReduceAdd(&dst, &src, 10);
    try std.testing.expectApproxEqAbs(@as(f32, 11.0), dst[0], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 22.0), dst[1], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 110.0), dst[9], 1e-6);
}

test "CpuBackend, splitQGate" {
    var be = CpuBackend{};
    // 2 heads, head_dim=3 → input is [Q0,Q1,Q2,G0,G1,G2, Q3,Q4,Q5,G3,G4,G5]
    const qg = [_]f32{ 1, 2, 3, 10, 20, 30, 4, 5, 6, 40, 50, 60 };
    var q_out: [6]f32 = undefined;
    var g_out: [6]f32 = undefined;
    be.splitQGate(&qg, &q_out, &g_out, 3, 2);
    // Q: [1,2,3,4,5,6]
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), q_out[0], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 2.0), q_out[1], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 3.0), q_out[2], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 4.0), q_out[3], 1e-6);
    // G: [10,20,30,40,50,60]
    try std.testing.expectApproxEqAbs(@as(f32, 10.0), g_out[0], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 40.0), g_out[3], 1e-6);
}

test "CpuBackend, sync and batch are no-ops" {
    var be = CpuBackend{};
    // These must not panic.
    be.sync();
    be.beginBatch();
    be.endBatch();
}

test "CpuBackend, backendInfo returns CPU" {
    var be = CpuBackend{};
    const info = be.backendInfo();
    try std.testing.expectEqualStrings("CPU", info.name);
    // System memory should be non-zero on any real host.
    try std.testing.expect(info.system_mem > 0 or info.total_mem > 0);
}

test "CpuBackend, default pool is null" {
    const be = CpuBackend{};
    try std.testing.expectEqual(@as(?*ThreadPool, null), be.pool);
}

test "CpuBackend gemv pooled bands match inline bits at odd sizes" {
    // Banded rows are computed row by row through the same gemvSeq, so
    // pooling must not change a bit. Odd n just above the parallel
    // threshold and odd k (scalar tail carries the last lane) exercise the
    // band starts and the short-batch tail; noise pre-fill catches a row a
    // band never wrote.
    const allocator = std.testing.allocator;
    var threaded = std.Io.Threaded.init(allocator, .{});
    defer threaded.deinit();
    var pool = ThreadPool.init(3);
    pool.spawn(threaded.io());
    defer pool.deinit();
    try std.testing.expect(pool.n_workers >= 2);

    const n: usize = 33; // odd, just above parallel_min_rows
    const k: usize = 37; // odd, not a multiple of the SIMD width
    const x = try allocator.alloc(f32, k);
    defer allocator.free(x);
    const w = try allocator.alloc(f32, n * k);
    defer allocator.free(w);
    var prng = std.Random.DefaultPrng.init(4242);
    for (x) |*v| v.* = prng.random().float(f32) * 2 - 1;
    for (w) |*v| v.* = prng.random().float(f32) * 2 - 1;

    var inline_be = CpuBackend{};
    var pooled_be = CpuBackend{ .pool = &pool };
    const w_bytes: [*]const u8 = @ptrCast(w.ptr);
    var y_inline: [n]f32 = @splat(777.0);
    var y_pooled: [n]f32 = @splat(777.0);
    inline_be.gemv(x.ptr, .{ .data = w_bytes, .dtype = .f32 }, &y_inline, n, k);
    pooled_be.gemv(x.ptr, .{ .data = w_bytes, .dtype = .f32 }, &y_pooled, n, k);
    try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(&y_inline), std.mem.sliceAsBytes(&y_pooled));
}

test "CpuBackend gemvMlxQ pooled bands match inline bits at odd sizes" {
    // Same contract as the plain GEMV above, through the MLX row-range
    // kernel: band starts must offset packed words, scales and biases by
    // whole rows, and the 2-row batching inside a band must not depend on
    // where the band starts. Odd n and a k that leaves a scalar tail in
    // the last group exercise both; noise pre-fill catches a missed row.
    const allocator = std.testing.allocator;
    var threaded = std.Io.Threaded.init(allocator, .{});
    defer threaded.deinit();
    var pool = ThreadPool.init(3);
    pool.spawn(threaded.io());
    defer pool.deinit();
    try std.testing.expect(pool.n_workers >= 2);

    const n: usize = 33;
    const k: usize = 37;
    const bits: u32 = 4;
    const gs: usize = 32;
    const gpr = @divCeil(k, gs);
    const wpr = gpr * mlx_ops.wordsPerGroup(bits, gs);
    const x = try allocator.alloc(f32, k);
    defer allocator.free(x);
    const pw = try allocator.alloc(u32, n * wpr);
    defer allocator.free(pw);
    const sc = try allocator.alloc(u16, n * gpr);
    defer allocator.free(sc);
    const bi = try allocator.alloc(u16, n * gpr);
    defer allocator.free(bi);
    var prng = std.Random.DefaultPrng.init(4243);
    for (x) |*v| v.* = prng.random().float(f32) * 2 - 1;
    for (pw) |*v| v.* = prng.random().int(u32);
    for (sc) |*v| v.* = prng.random().int(u16);
    for (bi) |*v| v.* = prng.random().int(u16);

    var inline_be = CpuBackend{};
    var pooled_be = CpuBackend{ .pool = &pool };
    var y_inline: [n]f32 = @splat(777.0);
    var y_pooled: [n]f32 = @splat(777.0);
    inline_be.gemvMlxQ(x.ptr, @ptrCast(pw.ptr), @ptrCast(sc.ptr), @ptrCast(bi.ptr), &y_inline, n, k, bits, @intCast(gs));
    pooled_be.gemvMlxQ(x.ptr, @ptrCast(pw.ptr), @ptrCast(sc.ptr), @ptrCast(bi.ptr), &y_pooled, n, k, bits, @intCast(gs));
    try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(&y_inline), std.mem.sliceAsBytes(&y_pooled));
}

test "CpuBackend gemvMxfp4St pooled bands match inline bits at odd sizes" {
    // Same contract through the MXFP4 row-range kernel, both scale
    // formats: band starts must offset packed words and per-group scale
    // bytes by whole rows. Odd n, k with a scalar tail in the last group,
    // and noise pre-fill as in the plain GEMV test.
    const allocator = std.testing.allocator;
    var threaded = std.Io.Threaded.init(allocator, .{});
    defer threaded.deinit();
    var pool = ThreadPool.init(3);
    pool.spawn(threaded.io());
    defer pool.deinit();
    try std.testing.expect(pool.n_workers >= 2);

    const n: usize = 33;
    const k: usize = 37;
    const gs: usize = mlx_ops.mxfp4_group_size;
    const gpr = @divCeil(k, gs);
    const wpr = gpr * (gs * 4 / 32);
    const x = try allocator.alloc(f32, k);
    defer allocator.free(x);
    const pw = try allocator.alloc(u32, n * wpr);
    defer allocator.free(pw);
    const scales = try allocator.alloc(u8, n * gpr);
    defer allocator.free(scales);
    var prng = std.Random.DefaultPrng.init(4244);
    for (x) |*v| v.* = prng.random().float(f32) * 2 - 1;
    for (pw) |*v| v.* = prng.random().int(u32);
    for (scales) |*v| v.* = prng.random().int(u8);

    var inline_be = CpuBackend{};
    var pooled_be = CpuBackend{ .pool = &pool };
    for ([_]mlx_ops.Mxfp4ScaleFormat{ .fp8_e4m3, .e8m0 }) |sf| {
        var y_inline: [n]f32 = @splat(777.0);
        var y_pooled: [n]f32 = @splat(777.0);
        inline_be.gemvMxfp4St(x.ptr, @ptrCast(pw.ptr), scales.ptr, &y_inline, n, k, gs, sf);
        pooled_be.gemvMxfp4St(x.ptr, @ptrCast(pw.ptr), scales.ptr, &y_pooled, n, k, gs, sf);
        try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(&y_inline), std.mem.sliceAsBytes(&y_pooled));
    }
}

test "CpuBackend gemvGptq pooled bands match inline bits at odd sizes" {
    // Same contract through the GPTQ row-range kernel. The qzeros stride
    // uses the full n, so a band offset that shrinks it reads the wrong
    // zero-points for every row past the first band; random packed zeros
    // make that visible. Odd n, noise pre-fill as in the plain GEMV test.
    const allocator = std.testing.allocator;
    var threaded = std.Io.Threaded.init(allocator, .{});
    defer threaded.deinit();
    var pool = ThreadPool.init(3);
    pool.spawn(threaded.io());
    defer pool.deinit();
    try std.testing.expect(pool.n_workers >= 2);

    const n: usize = 33;
    const k: usize = 40;
    const gs: u32 = 32;
    const gpr = k / @as(usize, gs);
    const wpr = k / 8;
    const x = try allocator.alloc(f32, k);
    defer allocator.free(x);
    const qw = try allocator.alloc(u32, n * wpr);
    defer allocator.free(qw);
    const scales = try allocator.alloc(u16, n * gpr);
    defer allocator.free(scales);
    const qzeros = try allocator.alloc(u32, gpr * ((n + 7) / 8));
    defer allocator.free(qzeros);
    var prng = std.Random.DefaultPrng.init(4245);
    for (x) |*v| v.* = prng.random().float(f32) * 2 - 1;
    for (qw) |*v| v.* = prng.random().int(u32);
    for (scales) |*v| v.* = prng.random().int(u16);
    for (qzeros) |*v| v.* = prng.random().int(u32);

    var inline_be = CpuBackend{};
    var pooled_be = CpuBackend{ .pool = &pool };
    var y_inline: [n]f32 = @splat(777.0);
    var y_pooled: [n]f32 = @splat(777.0);
    inline_be.gemvGptq(x.ptr, qw.ptr, scales.ptr, qzeros.ptr, &y_inline, n, k, gs);
    pooled_be.gemvGptq(x.ptr, qw.ptr, scales.ptr, qzeros.ptr, &y_pooled, n, k, gs);
    try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(&y_inline), std.mem.sliceAsBytes(&y_pooled));
}

test "CpuBackend gemvMulti pooled bands match inline bits at odd sizes" {
    // The batched path maps virtual rows across op boundaries inside
    // parallelFor bands. Uneven op widths put band edges inside ops and
    // on boundaries, so an off-by-one in the virtual-to-local mapping
    // lands in the wrong op's output. Odd total, noise pre-fill.
    const allocator = std.testing.allocator;
    var threaded = std.Io.Threaded.init(allocator, .{});
    defer threaded.deinit();
    var pool = ThreadPool.init(3);
    pool.spawn(threaded.io());
    defer pool.deinit();
    try std.testing.expect(pool.n_workers >= 2);

    const k: usize = 37;
    const widths = [_]usize{ 13, 7, 17 }; // total 37, above parallel_min_rows
    const x = try allocator.alloc(f32, k);
    defer allocator.free(x);
    var prng = std.Random.DefaultPrng.init(4246);
    for (x) |*v| v.* = prng.random().float(f32) * 2 - 1;
    const ws = try allocator.alloc([]f32, widths.len);
    defer allocator.free(ws);
    for (ws, widths) |*w, nw| {
        w.* = try allocator.alloc(f32, nw * k);
        defer allocator.free(w.*);
        for (w.*) |*v| v.* = prng.random().float(f32) * 2 - 1;
    }

    var ys_inline: [widths.len][17]f32 = undefined;
    var ys_pooled: [widths.len][17]f32 = undefined;
    for (0..widths.len) |i| {
        @memset(&ys_inline[i], 777.0);
        @memset(&ys_pooled[i], 777.0);
    }
    var ops_inline: [widths.len]backend_mod.GemvOp = undefined;
    var ops_pooled: [widths.len]backend_mod.GemvOp = undefined;
    for (0..widths.len) |i| {
        ops_inline[i] = .{ .w = .{ .data = @ptrCast(ws[i].ptr), .dtype = .f32 }, .y = &ys_inline[i], .n = widths[i] };
        ops_pooled[i] = .{ .w = .{ .data = @ptrCast(ws[i].ptr), .dtype = .f32 }, .y = &ys_pooled[i], .n = widths[i] };
    }

    var inline_be = CpuBackend{};
    var pooled_be = CpuBackend{ .pool = &pool };
    inline_be.gemvMulti(x.ptr, ops_inline[0..], k);
    pooled_be.gemvMulti(x.ptr, ops_pooled[0..], k);
    for (0..widths.len) |i| {
        try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(&ys_inline[i]), std.mem.sliceAsBytes(&ys_pooled[i]));
    }
}

/// The one-time detection results `backendInfo` caches. `avail_mem` is
/// re-read per call and is deliberately not part of this.
const BackendInfoSnapshot = struct {
    l1: usize,
    l2: usize,
    l3: usize,
    total_mem: usize,
    system_mem: usize,
    device_name_len: usize,
};

test "CpuBackend, backendInfo caches detection atomically under concurrency" {
    const n_threads = 8;
    var be = CpuBackend{};
    // Seed the detection on this thread first: a run where the first caller
    // happens to win the race would pass even with the write unsynchronized.
    _ = be.backendInfo();

    var snaps: [n_threads]BackendInfoSnapshot = undefined;
    const Collect = struct {
        fn run(target: *CpuBackend, out: *BackendInfoSnapshot) void {
            const info = target.backendInfo();
            out.* = .{
                .l1 = info.l1_cache,
                .l2 = info.l2_cache,
                .l3 = info.l3_cache,
                .total_mem = info.total_mem,
                .system_mem = info.system_mem,
                .device_name_len = info.device_name.len,
            };
        }
    };
    var threads: [n_threads]std.Thread = undefined;
    for (&threads, 0..) |*t, i| {
        t.* = try std.Thread.spawn(.{}, Collect.run, .{ &be, &snaps[i] });
    }
    for (threads) |t| t.join();

    const first = snaps[0];
    for (snaps[1..]) |s| {
        try std.testing.expectEqual(first.l1, s.l1);
        try std.testing.expectEqual(first.l2, s.l2);
        try std.testing.expectEqual(first.l3, s.l3);
        try std.testing.expectEqual(first.total_mem, s.total_mem);
        try std.testing.expectEqual(first.system_mem, s.system_mem);
        try std.testing.expectEqual(first.device_name_len, s.device_name_len);
    }
}

test "CpuBackend, gemvSeq with F32 identity" {
    // Simple F32 GEMV: y[2] = W[2,4] @ x[4]
    const x = [_]f32{ 1, 0, 0, 0 };
    const w = [_]f32{
        1, 2, 3, 4, // row 0
        5, 6, 7, 8, // row 1
    };
    var y: [2]f32 = undefined;
    const w_bytes: [*]const u8 = @ptrCast(&w);
    var be = CpuBackend{};
    be.gemv(&x, .{ .data = w_bytes, .dtype = .f32 }, &y, 2, 4);
    // x = [1,0,0,0] → y = first column of W
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), y[0], 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, 5.0), y[1], 1e-5);
}

test "markSiblingList, single ids and ranges" {
    var set: CpuBitSet = @splat(0);
    markSiblingList("0,8\n", &set);
    try std.testing.expect(bitTest(&set, 0));
    try std.testing.expect(bitTest(&set, 8));
    try std.testing.expect(!bitTest(&set, 1));

    var r: CpuBitSet = @splat(0);
    markSiblingList("4-7\n", &r);
    for (4..8) |c| try std.testing.expect(bitTest(&r, c));
    try std.testing.expect(!bitTest(&r, 3));
    try std.testing.expect(!bitTest(&r, 8));

    var mixed: CpuBitSet = @splat(0);
    markSiblingList("0-1,4-5,9", &mixed);
    for ([_]usize{ 0, 1, 4, 5, 9 }) |c| try std.testing.expect(bitTest(&mixed, c));
    for ([_]usize{ 2, 3, 6, 7, 8 }) |c| try std.testing.expect(!bitTest(&mixed, c));
}

test "markSiblingList, malformed input marks nothing extra" {
    var empty: CpuBitSet = @splat(0);
    markSiblingList("", &empty);
    markSiblingList("\n", &empty);
    markSiblingList("garbage", &empty);
    for (0..64) |c| try std.testing.expect(!bitTest(&empty, c));

    // Descending range is rejected outright rather than wrapping the loop.
    var rev: CpuBitSet = @splat(0);
    markSiblingList("7-4", &rev);
    for (0..16) |c| try std.testing.expect(!bitTest(&rev, c));

    // Out-of-range ids are dropped, not folded back into a valid bit.
    var big: CpuBitSet = @splat(0);
    markSiblingList("99999", &big);
    for (0..max_logical_cpus) |c| try std.testing.expect(!bitTest(&big, c));
}

test "physicalCoreIds, ids are ascending, distinct, and no more than logical CPUs" {
    var ids: [128]u32 = undefined;
    const n = physicalCoreIds(&ids);
    if (comptime builtin.target.os.tag != .linux) {
        try std.testing.expectEqual(@as(usize, 0), n);
        return;
    }
    if (n == 0) return; // no sysfs topology (container without /sys): documented fallback
    try std.testing.expect(n <= (std.Thread.getCpuCount() catch 1));
    for (1..n) |i| try std.testing.expect(ids[i] > ids[i - 1]);
}

test "detectPhysicalCores, at least one and no more than logical CPUs" {
    const cores = detectPhysicalCores();
    try std.testing.expect(cores >= 1);
    try std.testing.expect(cores <= (std.Thread.getCpuCount() catch 1));
}

test "detectSystemMem, returns non-zero" {
    const mem = detectSystemMem();
    // On any real machine, total memory should be at least 256MB.
    try std.testing.expect(mem > 256 * 1024 * 1024);
}

test "detectCacheSizes, returns reasonable values" {
    const caches = detectCacheSizes();
    // Values are either zero (unavailable) or within plausible CPU cache bounds.
    const max_l1: usize = 1 * mb_to_bytes;
    const max_l2: usize = 64 * mb_to_bytes;
    const max_l3: usize = 512 * mb_to_bytes;
    try std.testing.expect(caches.l1 <= max_l1);
    try std.testing.expect(caches.l2 <= max_l2);
    try std.testing.expect(caches.l3 <= max_l3);
    if (caches.l1 > 0 and caches.l2 > 0) {
        try std.testing.expect(caches.l2 >= caches.l1);
    }
}

test "detectOsVersion, returns non-empty string" {
    const version = detectOsVersion();
    if (comptime builtin.target.os.tag == .macos) {
        try std.testing.expect(version.len > 0);
        try std.testing.expect(std.mem.startsWith(u8, version, "macOS "));
    } else if (comptime builtin.target.os.tag == .linux) {
        try std.testing.expect(version.len > 0);
        try std.testing.expect(std.mem.startsWith(u8, version, "Linux "));
    }
}

test "detectAvailMem, returns something" {
    const avail = detectAvailMem();
    if (comptime builtin.target.os.tag == .macos or builtin.target.os.tag == .linux) {
        // Running hosts expose a positive available-memory estimate.
        try std.testing.expect(avail > 0);
        // Sanity upper bound: less than 16 PiB (guards against unit mistakes).
        try std.testing.expect(avail < (@as(usize, 16) << 50));
    }
}

test "parallel constants, values are reasonable" {
    try std.testing.expectEqual(@as(usize, 32), parallel_min_rows);
    try std.testing.expectEqual(@as(usize, 16), parallel_grain);
    try std.testing.expect(parallel_grain <= parallel_min_rows);
}

// ── Autotune tests ───────────────────────────────────────────────

test "parseSysfsCacheSizeText scales K and M and rejects junk" {
    // The old test only asserted the live sysfs file yields some positive
    // multiple of 1024: a K/M swap (32K reported as 32 bytes, or 16M as 16K)
    // still passed on any host. Pin exact byte values instead.
    try std.testing.expectEqual(@as(usize, 32 * kb_to_bytes), parseSysfsCacheSizeText("32K\n"));
    try std.testing.expectEqual(@as(usize, 4096 * kb_to_bytes), parseSysfsCacheSizeText("4096K"));
    try std.testing.expectEqual(@as(usize, 16 * mb_to_bytes), parseSysfsCacheSizeText("16M\n"));
    try std.testing.expectEqual(@as(usize, 2048), parseSysfsCacheSizeText("2048"));
    try std.testing.expectEqual(@as(usize, 0), parseSysfsCacheSizeText(""));
    try std.testing.expectEqual(@as(usize, 0), parseSysfsCacheSizeText("abc\n"));
    try std.testing.expectEqual(@as(usize, 0), parseSysfsCacheSizeText("/nonexistent-cache-size"));
    if (comptime builtin.target.os.tag != .linux) {
        try std.testing.expectEqual(@as(usize, 0), parseSysfsCacheSize("/sys/devices/system/cpu/cpu0/cache/index0/size"));
    } else {
        // On Linux the wrapper is the text parser over the file contents;
        // a machine without sysfs topology legitimately reports 0, which
        // must equal parsing the empty/missing read, never a guessed size.
        const size = parseSysfsCacheSize("/sys/devices/system/cpu/cpu0/cache/index0/size");
        try std.testing.expectEqual(@as(usize, 0), size % kb_to_bytes);
    }
}

test "parseMeminfoKb converts kB to bytes and returns 0 when absent" {
    // detectSystemMem/detectAvailMem only asserted "> 256MB" / "> 0" on the
    // live host: a missing x1024 (raw kB returned as bytes) still passed the
    // 256MB check on any machine with >256M kB... and a x1024 on an already
    // byte value passed "> 0" everywhere. Pin exact conversions.
    const meminfo = "MemTotal:       16342156 kB\nMemAvailable:    8192000 kB\n";
    try std.testing.expectEqual(@as(usize, 16342156 * kb_to_bytes), parseMeminfoKb(meminfo, "MemTotal:"));
    try std.testing.expectEqual(@as(usize, 8192000 * kb_to_bytes), parseMeminfoKb(meminfo, "MemAvailable:"));
    try std.testing.expectEqual(@as(usize, 0), parseMeminfoKb(meminfo, "MemFree:"));
    try std.testing.expectEqual(@as(usize, 0), parseMeminfoKb("", "MemTotal:"));
    try std.testing.expectEqual(@as(usize, 0), parseMeminfoKb("MemTotal: notanumber kB\n", "MemTotal:"));
    // A needle that is a prefix of a longer key must not be handed the
    // longer key's digits by accident in a swapped-needle bug: MemTotal
    // must not satisfy a MemAvailable lookup.
    try std.testing.expectEqual(@as(usize, 0), parseMeminfoKb("MemTotal: 1024 kB\n", "MemAvailable:"));
}

test "digitPrefix splits the leading decimal run" {
    try std.testing.expectEqualStrings("32", digitPrefix("32K"));
    try std.testing.expectEqualStrings("4096", digitPrefix("4096K\n"));
    try std.testing.expectEqualStrings("", digitPrefix("K32"));
    try std.testing.expectEqualStrings("", digitPrefix(""));
    try std.testing.expectEqualStrings("7", digitPrefix("7"));
}

test "cacheSlot, skips instruction and maps data/unified by level" {
    try std.testing.expectEqual(.none, cacheSlot(1, "Instruction"));
    try std.testing.expectEqual(.l1, cacheSlot(1, "Data"));
    try std.testing.expectEqual(.l1, cacheSlot(1, "Unified"));
    try std.testing.expectEqual(.l2, cacheSlot(2, "Unified"));
    try std.testing.expectEqual(.l3, cacheSlot(3, "Unified"));
    try std.testing.expectEqual(.none, cacheSlot(4, "Unified"));
    try std.testing.expectEqual(.none, cacheSlot(1, "Trace"));
}

test "detectCpuModel, returns non-empty on supported platforms" {
    // Reset detection state for a clean test.
    cpu_model_detected.store(false, .release);
    cpu_model_len.store(0, .release);
    const model = detectCpuModel();
    if (comptime builtin.target.os.tag == .macos or builtin.target.os.tag == .linux) {
        try std.testing.expect(model.len > 0);
    }
    // Calling again should return cached result (idempotent).
    const model2 = detectCpuModel();
    try std.testing.expectEqualStrings(model, model2);
}

test "sysctlU64, returns 0 on non-macos" {
    if (comptime builtin.target.os.tag != .macos) {
        const val = sysctlU64("hw.memsize");
        try std.testing.expectEqual(@as(usize, 0), val);
    } else {
        // On macOS, hw.memsize should be at least 1 GB.
        const val = sysctlU64("hw.memsize");
        try std.testing.expect(val >= 1024 * 1024 * 1024);
    }
}

test "detectCacheSizes, L1 is non-zero on real hardware" {
    const caches = detectCacheSizes();
    if (comptime builtin.target.os.tag == .macos or builtin.target.os.tag == .linux) {
        // On real hardware L1 data cache is always present (typically 32K-128K).
        try std.testing.expect(caches.l1 > 0);
        // L1 should be at most 1 MB (sanity upper bound).
        try std.testing.expect(caches.l1 <= 1 * mb_to_bytes);
        // L2 should also be present on modern CPUs.
        try std.testing.expect(caches.l2 > 0);
        // L2 > L1 on virtually all architectures.
        try std.testing.expect(caches.l2 >= caches.l1);
    }
}

test "unit conversion constants" {
    try std.testing.expectEqual(@as(usize, 1024), kb_to_bytes);
    try std.testing.expectEqual(@as(usize, 1024 * 1024), mb_to_bytes);
}

test "CpuBackend, silu activation" {
    var be = CpuBackend{};
    var input = [_]f32{ 0.0, 1.0, -1.0, 2.0, -2.0, 3.0, -3.0, 4.0 };
    var output: [8]f32 = undefined;
    be.silu(&input, &output, 8);
    // silu(0) = 0*sigmoid(0) = 0
    try std.testing.expectApproxEqAbs(@as(f32, 0.0), output[0], 1e-5);
    // silu(1) = 1*sigmoid(1) ≈ 0.7311
    try std.testing.expectApproxEqAbs(@as(f32, 0.7311), output[1], 1e-3);
    // silu(-1) = -1*sigmoid(-1) ≈ -0.2689
    try std.testing.expectApproxEqAbs(@as(f32, -0.2689), output[2], 1e-3);
}

test "CpuBackend, gelu activation" {
    var be = CpuBackend{};
    var input = [_]f32{ 0.0, 1.0, -1.0, 2.0, -2.0, 3.0, -3.0, 0.5 };
    var output: [8]f32 = undefined;
    be.gelu(&input, &output, 8);
    // gelu(0) = 0
    try std.testing.expectApproxEqAbs(@as(f32, 0.0), output[0], 1e-4);
    // gelu(1) ≈ 0.8412
    try std.testing.expectApproxEqAbs(@as(f32, 0.8412), output[1], 1e-3);
    // gelu(-1) ≈ -0.1588
    try std.testing.expectApproxEqAbs(@as(f32, -0.1588), output[2], 1e-3);
}

test "CpuBackend, add element-wise" {
    var be = CpuBackend{};
    var a = [_]f32{ 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0 };
    var b_arr = [_]f32{ 10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0 };
    var out: [8]f32 = undefined;
    be.add(&a, &b_arr, &out, 8);
    try std.testing.expectApproxEqAbs(@as(f32, 11.0), out[0], 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, 88.0), out[7], 1e-5);
}

test "CpuBackend, mul element-wise" {
    var be = CpuBackend{};
    var a = [_]f32{ 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0 };
    var b_arr = [_]f32{ 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5 };
    var out: [8]f32 = undefined;
    be.mul(&a, &b_arr, &out, 8);
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), out[0], 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, 4.5), out[7], 1e-5);
}

test "CpuBackend, rmsNorm" {
    var be = CpuBackend{};
    var input = [_]f32{ 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0 };
    var weight = [_]f32{ 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0 };
    var output: [8]f32 = undefined;
    be.rmsNorm(&input, &weight, &output, 8, 1e-6);
    const rms = @sqrt(@as(f32, 25.5) + 1e-6);
    try std.testing.expectApproxEqAbs(1.0 / rms, output[0], 1e-4);
    try std.testing.expectApproxEqAbs(8.0 / rms, output[7], 1e-4);
}

test "CpuBackend, addRmsNorm" {
    var be = CpuBackend{};
    var a = [_]f32{ 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0 };
    var b_arr = [_]f32{ 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0 };
    var weight = [_]f32{ 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0 };
    var output: [8]f32 = undefined;
    be.addRmsNorm(&a, &b_arr, &weight, &output, 8, 1e-6);
    // a = [2,3,4,5,6,7,8,9]
    try std.testing.expectApproxEqAbs(@as(f32, 2.0), a[0], 1e-5);
    const rms = @sqrt(@as(f32, 35.5) + 1e-6);
    try std.testing.expectApproxEqAbs(2.0 / rms, output[0], 1e-4);
    try std.testing.expectApproxEqAbs(9.0 / rms, output[7], 1e-4);
}

test "CpuBackend, rope at pos=0 is identity" {
    var be = CpuBackend{};
    var x = [_]f32{ 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0 };
    be.rope(&x, 0, 1, 8, 8, 10000.0);
    // At pos=0, angle=0, cos=1, sin=0 → no change
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), x[0], 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, 5.0), x[4], 1e-5);
}

test "CpuBackend, rope at pos=1 rotates" {
    var be = CpuBackend{};
    var x = [_]f32{ 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0 };
    be.rope(&x, 1, 1, 8, 8, 10000.0);
    try std.testing.expectApproxEqAbs(@cos(@as(f32, 1.0)), x[0], 1e-4);
    try std.testing.expectApproxEqAbs(@sin(@as(f32, 1.0)), x[4], 1e-4);
}

test "CpuBackend, softmax normalizes to sum=1" {
    var be = CpuBackend{};
    var data = [_]f32{ 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0 };
    be.softmax(&data, 8);
    var sum: f32 = 0.0;
    for (data) |v| sum += v;
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), sum, 1e-5);
    // Monotonically increasing
    for (1..8) |i| try std.testing.expect(data[i] >= data[i - 1]);
}

test "CpuBackend, embLookup f32" {
    var be = CpuBackend{};
    const table = [_]f32{ 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0 };
    var output: [4]f32 = undefined;
    be.embLookup(.{ .data = @ptrCast(&table), .dtype = .f32 }, 1, &output, 4);
    try std.testing.expectApproxEqAbs(@as(f32, 5.0), output[0], 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, 8.0), output[3], 1e-5);
}

test "CpuBackend, embLookup f16" {
    var be = CpuBackend{};
    const table = [_]f16{ 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0 };
    var output: [4]f32 = undefined;
    be.embLookup(.{ .data = @ptrCast(&table), .dtype = .f16 }, 0, &output, 4);
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), output[0], 1e-3);
    try std.testing.expectApproxEqAbs(@as(f32, 4.0), output[3], 1e-3);
}

test "CpuBackend, siluMul" {
    var be = CpuBackend{};
    var a = [_]f32{ 0.0, 1.0, -1.0, 2.0, -2.0, 3.0, -3.0, 4.0 };
    var b_arr = [_]f32{ 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0 };
    var out: [8]f32 = undefined;
    be.siluMul(&a, &b_arr, &out, 8);
    // siluMul(0, 2) = silu(0) * 2 = 0
    try std.testing.expectApproxEqAbs(@as(f32, 0.0), out[0], 1e-5);
    // siluMul(1, 2) ≈ 0.7311 * 2 = 1.4622
    try std.testing.expectApproxEqAbs(@as(f32, 1.4622), out[1], 1e-3);
}

test "CpuBackend, geluMul" {
    var be = CpuBackend{};
    var a = [_]f32{ 0.0, 1.0, -1.0, 2.0, -2.0, 3.0, -3.0, 0.5 };
    var b_arr = [_]f32{ 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0 };
    var out: [8]f32 = undefined;
    be.geluMul(&a, &b_arr, &out, 8);
    // geluMul(0, 1) = gelu(0) = 0
    try std.testing.expectApproxEqAbs(@as(f32, 0.0), out[0], 1e-4);
    // geluMul(1, 1) ≈ 0.8412
    try std.testing.expectApproxEqAbs(@as(f32, 0.8412), out[1], 1e-3);
}

test "CpuBackend, deinterleave" {
    var be = CpuBackend{};
    // 2 pairs, stride=2
    var input = [_]f32{ 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0 };
    var out_a: [4]f32 = undefined;
    var out_b: [4]f32 = undefined;
    be.deinterleave(&input, &out_a, &out_b, 2, 2);
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), out_a[0], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 2.0), out_a[1], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 5.0), out_a[2], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 3.0), out_b[0], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 7.0), out_b[2], 1e-6);
}

test "CpuBackend, l2Norm" {
    var be = CpuBackend{};
    var x = [_]f32{ 3.0, 4.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0 };
    be.l2Norm(&x, 8, 1e-12);
    // L2 norm = sqrt(9+16) = 5 → x = [0.6, 0.8, 0, ...]
    try std.testing.expectApproxEqAbs(@as(f32, 0.6), x[0], 1e-4);
    try std.testing.expectApproxEqAbs(@as(f32, 0.8), x[1], 1e-4);
    try std.testing.expectApproxEqAbs(@as(f32, 0.0), x[2], 1e-4);
}

test "CpuBackend, sigmoidMul" {
    var be = CpuBackend{};
    var data = [_]f32{ 2.0, 4.0, 6.0, 8.0, 10.0, 12.0, 14.0, 16.0 };
    var gate = [_]f32{ 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0 };
    be.sigmoidMul(&data, &gate, 8);
    // sigmoid(0) = 0.5 → data[i] *= 0.5
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), data[0], 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, 8.0), data[7], 1e-5);
}

test "CpuBackend, rmsNormMulti" {
    var be = CpuBackend{};
    var data = [_]f32{
        1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0,
        3.0, 3.0, 3.0, 3.0, 3.0, 3.0, 3.0, 3.0,
    };
    var weight = [_]f32{ 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0 };
    be.rmsNormMulti(&data, &weight, 2, 8, 1e-6);
    // rms([1,1,...]) = 1 → normalized = 1
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), data[0], 1e-4);
    // rms([3,3,...]) = 3 → normalized = 1
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), data[8], 1e-4);
}

test "CpuBackend, rmsNormBatched" {
    var be = CpuBackend{};
    var input = [_]f32{
        2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0,
        4.0, 4.0, 4.0, 4.0, 4.0, 4.0, 4.0, 4.0,
    };
    var weight = [_]f32{ 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0 };
    var output: [16]f32 = undefined;
    be.rmsNormBatched(&input, &weight, &output, 2, 8, 1e-6);
    // Each row is constant → output = 1.0
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), output[0], 1e-4);
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), output[8], 1e-4);
}

test "CpuBackend, ropeBatched" {
    var be = CpuBackend{};
    var x = [_]f32{
        1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
        1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
    };
    var positions = [_]u32{ 0, 1 };
    be.ropeBatched(&x, &positions, 2, 1, 8, 8, 10000.0);
    // pos=0 → identity
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), x[0], 1e-5);
    // pos=1 → rotated
    try std.testing.expectApproxEqAbs(@cos(@as(f32, 1.0)), x[8], 1e-4);
}

test "CpuBackend, gemvT with Q8_0" {
    var be = CpuBackend{};
    // 1 input, 32 outputs, 1 Q8_0 block
    var w_block: [34]u8 align(2) = undefined;
    // scale = 1.0 → f16 = 0x3C00
    w_block[0] = 0x00;
    w_block[1] = 0x3C;
    @memset(w_block[2..34], 0);
    w_block[2] = 2; // first quantized weight = 2
    var x_in = [_]f32{3.0};
    var y_out: [32]f32 = undefined;
    be.gemvT(&x_in, &w_block, &y_out, 32, 1);
    // y[0] = 3.0 * 1.0 * 2 = 6.0
    try std.testing.expectApproxEqAbs(@as(f32, 6.0), y_out[0], 1e-3);
    try std.testing.expectApproxEqAbs(@as(f32, 0.0), y_out[1], 1e-3);
}

test "CpuBackend, gemm f32" {
    var be = CpuBackend{};
    // Y = X @ W^T
    // X = [[1,2],[3,4]], W = [[1,0],[0,1]] (identity) → Y = X
    var x = [_]f32{ 1.0, 2.0, 3.0, 4.0 };
    var w = [_]f32{ 1.0, 0.0, 0.0, 1.0 };
    var y: [4]f32 = undefined;
    be.gemm(&x, .{ .data = @ptrCast(&w), .dtype = .f32 }, &y, 2, 2, 2);
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), y[0], 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, 2.0), y[1], 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, 3.0), y[2], 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, 4.0), y[3], 1e-5);
}

test "CpuBackend, gemvMulti single op" {
    var be = CpuBackend{};
    var x = [_]f32{ 1.0, 1.0, 1.0, 1.0 };
    var w = [_]f32{ 1.0, 2.0, 3.0, 4.0 };
    var y: [1]f32 = undefined;
    const ops = [_]backend_mod.GemvOp{
        .{
            .w = .{ .data = @ptrCast(&w), .dtype = .f32 },
            .y = &y,
            .n = 1,
        },
    };
    be.gemvMulti(&x, &ops, 4);
    try std.testing.expectApproxEqAbs(@as(f32, 10.0), y[0], 1e-5);
}

test "CpuBackend, gemvMulti empty ops" {
    var be = CpuBackend{};
    var x = [_]f32{1.0};
    var y = [_]f32{42.0};
    y[0] = 42.0; // `y` is the slice ops write through; the empty list must not.
    const ops = [_]backend_mod.GemvOp{};
    be.gemvMulti(&x, &ops, 1);
    // Zero ops must leave the output buffer untouched, not zeroed or scaled.
    try std.testing.expectEqual(@as(f32, 42.0), y[0]);
}

test "CpuBackend, sdpa f32 single token" {
    var be = CpuBackend{};
    const nh: usize = 1;
    const nkv: usize = 1;
    const hd: usize = 4;
    const kvd = nkv * hd;
    const max_seq: usize = 4;
    var keys: [max_seq * kvd * @sizeOf(f32)]u8 = undefined;
    var values: [max_seq * kvd * @sizeOf(f32)]u8 = undefined;
    var q = [_]f32{ 1.0, 0.0, 0.0, 0.0 };
    var k_new = [_]f32{ 1.0, 0.0, 0.0, 0.0 };
    var v_new = [_]f32{ 0.5, 0.5, 0.5, 0.5 };
    var output: [4]f32 = undefined;
    be.sdpa(&q, &keys, &values, &k_new, &v_new, &output, nh, nkv, hd, 0, 1.0, .f32, .f32);
    // Single token → output = v_new
    try std.testing.expectApproxEqAbs(@as(f32, 0.5), output[0], 1e-3);
    try std.testing.expectApproxEqAbs(@as(f32, 0.5), output[3], 1e-3);
}

test "CpuBackend, sdpaPrefill f32 single token" {
    var be = CpuBackend{};
    const nh: usize = 1;
    const nkv: usize = 1;
    const hd: usize = 4;
    const kvd = nkv * hd;
    const max_seq: usize = 4;
    var keys: [max_seq * kvd * @sizeOf(f32)]u8 = undefined;
    var values: [max_seq * kvd * @sizeOf(f32)]u8 = undefined;
    // Q, K, V for 1 token prefill
    var q = [_]f32{ 1.0, 0.0, 0.0, 0.0 };
    var k = [_]f32{ 1.0, 0.0, 0.0, 0.0 };
    var v = [_]f32{ 0.5, 0.5, 0.5, 0.5 };
    var output: [4]f32 = undefined;
    be.sdpaPrefill(&q, &k, &v, &keys, &values, &output, nh, nkv, hd, 0, 1, 1.0, .f32, .f32);
    // Single token prefill: output = v (softmax of single score = 1.0)
    try std.testing.expectApproxEqAbs(@as(f32, 0.5), output[0], 1e-3);
    try std.testing.expectApproxEqAbs(@as(f32, 0.5), output[3], 1e-3);
}

test "CpuBackend, sdpaWithStats f32 single token" {
    var be = CpuBackend{};
    const nh: usize = 1;
    const nkv: usize = 1;
    const hd: usize = 4;
    const kvd = nkv * hd;
    const max_seq: usize = 4;
    var keys: [max_seq * kvd * @sizeOf(f32)]u8 = undefined;
    var values: [max_seq * kvd * @sizeOf(f32)]u8 = undefined;
    var q = [_]f32{ 1.0, 0.0, 0.0, 0.0 };
    var k_new = [_]f32{ 1.0, 0.0, 0.0, 0.0 };
    var v_new = [_]f32{ 0.5, 0.5, 0.5, 0.5 };
    var output: [4]f32 = undefined;
    var head_max: [1]f32 = undefined;
    var head_sum: [1]f32 = undefined;
    be.sdpaWithStats(&q, &keys, &values, &k_new, &v_new, &output, &head_max, &head_sum, nh, nkv, hd, 0, 1.0, .f32, .f32);
    // Single token: softmax weight is exactly 1, so every output lane is
    // v_new, and the online-softmax stats are pinned exactly (max logit
    // 1.0, sum exp(1-1)=1) rather than merely finite/>0, which any
    // non-NaN garbage would pass.
    for (output) |v| try std.testing.expectApproxEqAbs(@as(f32, 0.5), v, 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), head_max[0], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), head_sum[0], 1e-6);
}

test "CpuBackend, sdpa nvfp4_ds_mla 512-d decode" {
    // Uncompressed DS4 decode (nkv=1, hd=512) and GPU backends' cpuSdpaOnly path.
    var be = CpuBackend{};
    const nh: usize = 1;
    const nkv: usize = 1;
    const hd: usize = kv_quant.ds_mla_latent_dim;
    const kvd = nkv * hd;
    const rec = kv_quant.kvSliceBytes(.nvfp4_ds_mla, kvd);
    const max_seq: usize = 2;
    var keys: [1024]u8 align(4) = undefined;
    var values: [1024]u8 align(4) = undefined;
    try std.testing.expect(rec * max_seq <= keys.len);

    var q: [hd]f32 = undefined;
    var k0: [hd]f32 = undefined;
    var v0: [hd]f32 = undefined;
    var k1: [hd]f32 = undefined;
    var v1: [hd]f32 = undefined;
    for (0..hd) |i| {
        q[i] = 0.02;
        k0[i] = @as(f32, @floatFromInt(i % 11)) * 0.2 - 1.0;
        v0[i] = @as(f32, @floatFromInt(i % 7)) * 0.1 + 0.25;
        k1[i] = @as(f32, @floatFromInt(i % 13)) * 0.15 + 0.5;
        v1[i] = @as(f32, @floatFromInt(i % 9)) * 0.08 - 0.4;
    }
    var output: [hd]f32 = undefined;
    be.sdpa(&q, keys[0..], values[0..], &k0, &v0, &output, nh, nkv, hd, 0, 1.0, .nvfp4_ds_mla, .nvfp4_ds_mla);
    // Nope dims are NVFP4-quantized: 0.6 is the E2M1 half-gap bound at this
    // block scale (see kv_quant "nvfp4 roundtrip"), not a loose tolerance.
    // A tighter bound would flake on a correct kernel; the rope dims below
    // are stored verbatim as f16 and keep the tight 1e-4 pin.
    for (0..kv_quant.ds_mla_nope_dim) |i| {
        try std.testing.expectApproxEqAbs(v0[i], output[i], 0.6);
    }
    for (0..kv_quant.ds_mla_rope_dim) |i| {
        const idx = kv_quant.ds_mla_nope_dim + i;
        const expected: f32 = @floatCast(@as(f16, @floatCast(v0[idx])));
        try std.testing.expectApproxEqAbs(expected, output[idx], 1e-4);
    }

    var output1: [hd]f32 = undefined;
    be.sdpa(&q, keys[0..], values[0..], &k1, &v1, &output1, nh, nkv, hd, 1, 1.0, .nvfp4_ds_mla, .nvfp4_ds_mla);
    // Second token: both cached tokens attend. Rope dims are stored as f16
    // and pass through verbatim on the first token, but a two-token mix
    // must stay finite and blend the two v1 rope values (not copy either).
    for (output1) |v| try std.testing.expect(std.math.isFinite(v));
    for (0..kv_quant.ds_mla_rope_dim) |i| {
        const idx = kv_quant.ds_mla_nope_dim + i;
        const e0: f32 = @floatCast(@as(f16, @floatCast(v0[idx])));
        const e1: f32 = @floatCast(@as(f16, @floatCast(v1[idx])));
        try std.testing.expect(output1[idx] >= @min(e0, e1) - 1e-4);
        try std.testing.expect(output1[idx] <= @max(e0, e1) + 1e-4);
    }
}

test "CpuBackend, sdpaTree nvfp4_ds_mla" {
    var be = CpuBackend{};
    const hd: usize = kv_quant.ds_mla_latent_dim;
    const rec = kv_quant.kvSliceBytes(.nvfp4_ds_mla, hd);
    var prefix_k: [1024]u8 align(4) = undefined;
    var prefix_v: [1024]u8 align(4) = undefined;
    try std.testing.expect(rec <= prefix_k.len);
    var k0: [hd]f32 = @splat(0.1);
    kv_quant.kvStore(&prefix_k, &k0, hd, .nvfp4_ds_mla);
    kv_quant.kvStore(&prefix_v, &k0, hd, .nvfp4_ds_mla);
    var q: [hd]f32 = @splat(0.02);
    var tree_k: [hd]f32 = @splat(0.05);
    var tree_v: [hd]f32 = @splat(0.3);
    var output: [hd]f32 = undefined;
    var masks = [_][8]u64{@splat(0)};
    be.sdpaTree(&q, &prefix_k, &prefix_v, &tree_k, &tree_v, &output, &masks, 1, 1, hd, 1, 1, 1.0, .nvfp4_ds_mla, .nvfp4_ds_mla);
    for (output) |v| try std.testing.expect(std.math.isFinite(v));
    // Rope dims stored as f16 in both prefix and tree values: with a single
    // prefix token and a single tree node visible (mask bit 0), the output
    // rope part is a convex blend of 0.1 (f16-exact) and 0.3, so it must lie
    // strictly between the two inputs, not merely be finite.
    for (0..kv_quant.ds_mla_rope_dim) |i| {
        const idx = kv_quant.ds_mla_nope_dim + i;
        try std.testing.expect(output[idx] >= 0.1 - 1e-4);
        try std.testing.expect(output[idx] <= 0.3 + 1e-4);
    }
}

test "fuzz: all cpu functions" {
    try std.testing.fuzz({}, struct {
        fn f(_: void, smith: *std.testing.Smith) !void {
            _ = smith;
            var be = CpuBackend{};
            const allocator = std.testing.allocator;

            // allocKvSlice / freeKvSlice
            const slice = try be.allocKvSlice(allocator, 64);
            be.freeKvSlice(allocator, slice);

            // sync / beginBatch / endBatch (no-ops)
            be.sync();
            be.beginBatch();
            be.endBatch();

            // backendInfo
            _ = be.backendInfo();

            // silu / gelu
            var act_buf = [_]f32{ 0.5, -0.5, 1.0, -1.0, 2.0, -2.0, 0.0, 0.1 };
            var act_out: [8]f32 = undefined;
            be.silu(&act_buf, &act_out, 8);
            be.gelu(&act_buf, &act_out, 8);

            // add / mul
            var a_buf = [_]f32{ 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0 };
            var b_buf = [_]f32{ 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8 };
            var c_buf: [8]f32 = undefined;
            be.add(&a_buf, &b_buf, &c_buf, 8);
            be.mul(&a_buf, &b_buf, &c_buf, 8);

            // rmsNorm / addRmsNorm
            var w_buf = [_]f32{ 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0 };
            be.rmsNorm(&a_buf, &w_buf, &c_buf, 8, 1e-6);
            var a2 = [_]f32{ 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0 };
            be.addRmsNorm(&a2, &b_buf, &w_buf, &c_buf, 8, 1e-6);

            // softmax
            var sm = [_]f32{ 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0 };
            be.softmax(&sm, 8);

            // rope
            var rope_buf = [_]f32{ 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0 };
            be.rope(&rope_buf, 0, 1, 8, 8, 10000.0);

            // embLookup (f32 table)
            const table = [_]f32{ 1.0, 2.0, 3.0, 4.0 };
            var emb_out: [2]f32 = undefined;
            be.embLookup(.{ .data = @ptrCast(&table), .dtype = .f32 }, 0, &emb_out, 2);

            // l2Norm
            var l2 = [_]f32{ 3.0, 4.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0 };
            be.l2Norm(&l2, 8, 1e-12);

            // sigmoidMul
            var sig_data = [_]f32{ 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0 };
            var sig_gate = [_]f32{ 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0 };
            be.sigmoidMul(&sig_data, &sig_gate, 8);

            // siluMul / geluMul
            var sm_a = [_]f32{ 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0 };
            var sm_b = [_]f32{ 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0 };
            var sm_out: [8]f32 = undefined;
            be.siluMul(&sm_a, &sm_b, &sm_out, 8);
            be.geluMul(&sm_a, &sm_b, &sm_out, 8);

            // addScaled / allReduceAdd
            var dst = [_]f32{ 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0 };
            var src_buf = [_]f32{ 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0 };
            be.addScaled(&src_buf, &dst, 0.5, 8);
            be.allReduceAdd(&dst, &src_buf, 8);

            // rmsNormMulti
            be.rmsNormMulti(&dst, &w_buf, 1, 8, 1e-6);

            // deinterleave
            var di_in = [_]f32{ 1.0, 2.0, 3.0, 4.0 };
            var di_a: [2]f32 = undefined;
            var di_b: [2]f32 = undefined;
            be.deinterleave(&di_in, &di_a, &di_b, 2, 1);

            // splitQGate
            var qg = [_]f32{ 1.0, 2.0, 3.0, 4.0 };
            var q_out: [2]f32 = undefined;
            var g_out: [2]f32 = undefined;
            be.splitQGate(&qg, &q_out, &g_out, 2, 1);

            // gemv (f32)
            const gw = [_]f32{ 1.0, 0.0, 0.0, 1.0 };
            const gx = [_]f32{ 1.0, 2.0 };
            var gy: [2]f32 = undefined;
            be.gemv(&gx, .{ .data = @ptrCast(&gw), .dtype = .f32 }, &gy, 2, 2);

            // gemvMulti (empty)
            const ops = [_]backend_mod.GemvOp{};
            be.gemvMulti(&gx, &ops, 2);

            // gemm
            be.gemm(&gx, .{ .data = @ptrCast(&gw), .dtype = .f32 }, &gy, 1, 2, 2);

            // gemvT
            var w_q8: [34]u8 align(2) = undefined;
            w_q8[0] = 0x00;
            w_q8[1] = 0x3C; // scale = 1.0 in f16
            @memset(w_q8[2..34], 0);
            var gt_x = [_]f32{1.0};
            var gt_y: [32]f32 = undefined;
            be.gemvT(&gt_x, &w_q8, &gt_y, 32, 1);

            // rmsNormBatched / ropeBatched
            var rnb_in = [_]f32{ 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0 };
            var rnb_out: [8]f32 = undefined;
            be.rmsNormBatched(&rnb_in, &w_buf, &rnb_out, 1, 8, 1e-6);
            var rb_x = [_]f32{ 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0 };
            var rb_pos = [_]u32{0};
            be.ropeBatched(&rb_x, &rb_pos, 1, 1, 8, 8, 10000.0);

            // sdpa (f32 single token)
            const nh: usize = 1;
            const nkv: usize = 1;
            const hd: usize = 4;
            const kvd = nkv * hd;
            var keys: [4 * kvd * @sizeOf(f32)]u8 = undefined;
            var values: [4 * kvd * @sizeOf(f32)]u8 = undefined;
            var sq = [_]f32{ 1.0, 0.0, 0.0, 0.0 };
            var sk = [_]f32{ 1.0, 0.0, 0.0, 0.0 };
            var sv = [_]f32{ 0.5, 0.5, 0.5, 0.5 };
            var s_out: [4]f32 = undefined;
            be.sdpa(&sq, &keys, &values, &sk, &sv, &s_out, nh, nkv, hd, 0, 1.0, .f32, .f32);

            // sdpaWithStats
            var hm: [1]f32 = undefined;
            var hs: [1]f32 = undefined;
            be.sdpaWithStats(&sq, &keys, &values, &sk, &sv, &s_out, &hm, &hs, nh, nkv, hd, 0, 1.0, .f32, .f32);

            // sdpaPrefill
            be.sdpaPrefill(&sq, &sk, &sv, &keys, &values, &s_out, nh, nkv, hd, 0, 1, 1.0, .f32, .f32);

            // sdpaTree (zero nodes, no-op)
            be.sdpaTree(&sq, @as([*]const u8, @ptrCast(&keys)), @as([*]const u8, @ptrCast(&values)), &sq, &sq, &s_out, @as([*]const [8]u64, &.{@splat(0)}), 1, 1, 4, 0, 0, 1.0, .f32, .f32);

            // sdpaPaged (CPU fallback)
            // Not easily callable without PagedKvView setup, verified via comptime ref
            comptime {
                _ = &CpuBackend.sdpaPaged;
                _ = &CpuBackend.deltaNet;
                _ = &CpuBackend.gemvNvfp4St;
                _ = &CpuBackend.gemvMlxQ;
                _ = &CpuBackend.gemvMxfp4St;
                _ = &CpuBackend.gemvGptq;
                _ = &CpuBackend.gemvAwq;
            }
        }
    }.f, .{});
}

test "softmax autotune, compare SIMD widths" {
    // Generates all 3 variants at comptime, benchmarks each at test time.
    // `zig build test` already builds at ReleaseSafe; --release=fast would
    // no-op std.debug.assert and is not what this gate runs.
    const n = 1024;
    var data_orig: [n]f32 = undefined;
    for (0..n) |i| data_orig[i] = @as(f32, @floatFromInt(i % 37)) * 0.1 - 1.8;

    const widths = [_]comptime_int{ 4, 8, 16 };
    var ref: [n]f32 = undefined;
    var have_ref = false;
    inline for (widths) |w| {
        var data = data_orig;
        softmax_kernel.softmaxSimd(w, &data, n);
        // Verify: sum should be ~1.0
        var sum: f32 = 0;
        for (0..n) |i| sum += data[i];
        try std.testing.expectApproxEqAbs(@as(f32, 1.0), sum, 0.001);
        // Verify: all SIMD widths produce consistent output
        if (!have_ref) {
            ref = data;
            have_ref = true;
        } else {
            for (0..n) |i| {
                try std.testing.expectApproxEqAbs(ref[i], data[i], 1e-5);
            }
        }
    }
}

test "CpuBackend, gemvMulti over three ops matches three separate gemv calls" {
    // Q/K/V projections are dispatched as one multi-output GEMV so the shared
    // activation is read once. That is only a win if the result is identical
    // to running them separately, which is what this pins.
    var be = CpuBackend{};
    const k: usize = 6;
    var x: [k]f32 = undefined;
    for (&x, 0..) |*v, i| v.* = @as(f32, @floatFromInt(i)) * 0.5 - 1.0;

    // Three different output widths, the way Q (gated, 2x) and K/V differ.
    var w0: [4 * k]f32 = undefined;
    var w1: [2 * k]f32 = undefined;
    var w2: [2 * k]f32 = undefined;
    for (&w0, 0..) |*v, i| v.* = @as(f32, @floatFromInt(i % 7)) - 3.0;
    for (&w1, 0..) |*v, i| v.* = @as(f32, @floatFromInt(i % 5)) - 2.0;
    for (&w2, 0..) |*v, i| v.* = @as(f32, @floatFromInt(i % 3)) - 1.0;

    var batched0: [4]f32 = @splat(0);
    var batched1: [2]f32 = @splat(0);
    var batched2: [2]f32 = @splat(0);
    const ops = [_]backend_mod.GemvOp{
        .{ .w = .{ .data = @ptrCast(&w0), .dtype = .f32 }, .y = &batched0, .n = 4 },
        .{ .w = .{ .data = @ptrCast(&w1), .dtype = .f32 }, .y = &batched1, .n = 2 },
        .{ .w = .{ .data = @ptrCast(&w2), .dtype = .f32 }, .y = &batched2, .n = 2 },
    };
    be.gemvMulti(&x, &ops, k);

    var single0: [4]f32 = @splat(0);
    var single1: [2]f32 = @splat(0);
    var single2: [2]f32 = @splat(0);
    be.gemv(&x, .{ .data = @ptrCast(&w0), .dtype = .f32 }, &single0, 4, k);
    be.gemv(&x, .{ .data = @ptrCast(&w1), .dtype = .f32 }, &single1, 2, k);
    be.gemv(&x, .{ .data = @ptrCast(&w2), .dtype = .f32 }, &single2, 2, k);

    try std.testing.expectEqualSlices(f32, &single0, &batched0);
    try std.testing.expectEqualSlices(f32, &single1, &batched1);
    try std.testing.expectEqualSlices(f32, &single2, &batched2);
}

test "CpuBackend, deltaNet honors kqv_order" {
    // Two tokens through the full pipeline (gate, conv1d, L2 norm, recurrence).
    // The same channels fed in K,Q,V order with kqv_order=true must give the
    // Q,K,V result. Two tokens, because with a zero state the first output is
    // symmetric in Q and K and cannot tell the orders apart.
    const DeltaNetParams = backend_mod.DeltaNetParams;
    const num_heads: u32 = 1;
    const head_k: u32 = 8;
    const head_v: u32 = 8;
    const d_conv: u32 = 4;
    const n_qk = num_heads * head_k;
    const conv_ch = 2 * n_qk + num_heads * head_v;

    const Run = struct {
        fn run(kqv_order: bool, swap_qk: bool) [2][head_v]f32 {
            const p = DeltaNetParams{
                .conv_ch = conv_ch,
                .d_conv = d_conv,
                .d_inner = num_heads * head_v,
                .num_k_heads = num_heads,
                .head_k_dim = head_k,
                .num_v_heads = num_heads,
                .head_v_dim = head_v,
                .q_scale = 1.0,
                .rms_eps = 1e-6,
                .kqv_order = kqv_order,
            };
            var be = CpuBackend{};
            var conv_out: [conv_ch]f32 = undefined;
            var z_buf: [num_heads * head_v]f32 = @splat(1.0);
            var alpha_buf: [num_heads]f32 = @splat(0.0);
            var beta_buf: [num_heads]f32 = @splat(0.0);
            var conv_state: [conv_ch * (d_conv - 1)]f32 = @splat(0.0);
            var ssm_state: [num_heads * head_v * head_k]f32 = @splat(0.0);
            var ssm_a: [num_heads]f32 = @splat(-1.0);
            var dt_bias: [num_heads]f32 = @splat(0.0);
            var conv_w: [conv_ch * d_conv]f32 = @splat(0.25);
            var ssm_norm_w: [head_v]f32 = @splat(1.0);
            var outs: [2][head_v]f32 = undefined;
            for (0..2) |t| {
                var conv_in: [conv_ch]f32 = undefined;
                for (0..n_qk) |i| {
                    const fi: f32 = @floatFromInt(i + t * 3);
                    const q = @sin(fi + 1.0);
                    const k = @cos(2.0 * fi + 0.5);
                    conv_in[i] = if (swap_qk) k else q;
                    conv_in[n_qk + i] = if (swap_qk) q else k;
                }
                for (0..head_v) |i| conv_in[2 * n_qk + i] = @floatFromInt(@as(i32, @intCast(i + t)) - 3);
                be.deltaNet(&conv_in, &conv_out, &z_buf, &alpha_buf, &beta_buf, &outs[t], &conv_state, &ssm_state, &ssm_a, &dt_bias, &conv_w, &ssm_norm_w, p);
            }
            return outs;
        }
    };

    const qkv = Run.run(false, false);
    const kqv = Run.run(true, true);
    const misread = Run.run(true, false);
    for (0..2) |t| {
        for (0..head_v) |i| {
            try std.testing.expect(std.math.isFinite(qkv[t][i]));
            try std.testing.expectApproxEqAbs(qkv[t][i], kqv[t][i], 1e-5);
        }
    }
    // Reading Q,K,V data as K,Q,V must change the second token's output, or
    // the comparison above proves nothing.
    var max_diff: f32 = 0;
    for (0..head_v) |i| max_diff = @max(max_diff, @abs(qkv[1][i] - misread[1][i]));
    try std.testing.expect(max_diff > 1e-3);
}

test "CpuBackend sdpa pooled bands match inline bits at odd sizes" {
    // Heads are computed one per band through the same per-head kernel, so
    // pooling must not change a bit. nh above the parallel threshold with
    // odd hd (scalar tail in the dot and weighted sums) exercises the band
    // starts; noise pre-fill catches a head a band never wrote. The inline
    // run goes through the null-pool kernel, the pooled run through
    // parallelFor.
    const allocator = std.testing.allocator;
    var threaded = std.Io.Threaded.init(allocator, .{});
    defer threaded.deinit();
    var pool = ThreadPool.init(3);
    pool.spawn(threaded.io());
    defer pool.deinit();
    try std.testing.expect(pool.n_workers >= 2);

    const nh: usize = 6; // above sdpa_parallel_min_heads
    const nkv: usize = 2;
    const hd: usize = 13; // odd, not a multiple of the SIMD width
    const kvd = nkv * hd;
    const max_seq: usize = 9; // seq_len 8 plus the appended token
    var prng = std.Random.DefaultPrng.init(4247);
    const rand = prng.random();
    const q = try allocator.alloc(f32, nh * hd);
    defer allocator.free(q);
    for (q) |*v| v.* = rand.float(f32) * 2 - 1;
    const k_new = try allocator.alloc(f32, kvd);
    defer allocator.free(k_new);
    const v_new = try allocator.alloc(f32, kvd);
    defer allocator.free(v_new);
    for (k_new) |*v| v.* = rand.float(f32) * 2 - 1;
    for (v_new) |*v| v.* = rand.float(f32) * 2 - 1;
    const scale: f32 = 0.25;

    // f32 decode path (SdpaF32Ctx bands vs sdpaHeads inline).
    {
        var inline_be = CpuBackend{};
        var pooled_be = CpuBackend{ .pool = &pool };
        var keys_i: [max_seq * kvd * @sizeOf(f32)]u8 = @splat(0);
        var vals_i: [max_seq * kvd * @sizeOf(f32)]u8 = @splat(0);
        var keys_p: [max_seq * kvd * @sizeOf(f32)]u8 = @splat(0);
        var vals_p: [max_seq * kvd * @sizeOf(f32)]u8 = @splat(0);
        var out_i: [nh * hd]f32 = @splat(777.0);
        var out_p: [nh * hd]f32 = @splat(777.0);
        inline_be.sdpa(q.ptr, keys_i[0..], vals_i[0..], k_new.ptr, v_new.ptr, &out_i, nh, nkv, hd, 8, scale, .f32, .f32);
        pooled_be.sdpa(q.ptr, keys_p[0..], vals_p[0..], k_new.ptr, v_new.ptr, &out_p, nh, nkv, hd, 8, scale, .f32, .f32);
        try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(&out_i), std.mem.sliceAsBytes(&out_p));
        try std.testing.expectEqualSlices(u8, keys_i[0..], keys_p[0..]);
        try std.testing.expectEqualSlices(u8, vals_i[0..], vals_p[0..]);
    }

    // Quantized decode path (SdpaQuantCtx bands vs sdpaQuantHeads inline).
    {
        var inline_be = CpuBackend{};
        var pooled_be = CpuBackend{ .pool = &pool };
        var keys_i: [max_seq * kvd * 2]u8 = @splat(0);
        var vals_i: [max_seq * kvd * 2]u8 = @splat(0);
        var keys_p: [max_seq * kvd * 2]u8 = @splat(0);
        var vals_p: [max_seq * kvd * 2]u8 = @splat(0);
        var out_i: [nh * hd]f32 = @splat(777.0);
        var out_p: [nh * hd]f32 = @splat(777.0);
        inline_be.sdpa(q.ptr, keys_i[0..], vals_i[0..], k_new.ptr, v_new.ptr, &out_i, nh, nkv, hd, 8, scale, .f16, .f16);
        pooled_be.sdpa(q.ptr, keys_p[0..], vals_p[0..], k_new.ptr, v_new.ptr, &out_p, nh, nkv, hd, 8, scale, .f16, .f16);
        try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(&out_i), std.mem.sliceAsBytes(&out_p));
        try std.testing.expectEqualSlices(u8, keys_i[0..], keys_p[0..]);
        try std.testing.expectEqualSlices(u8, vals_i[0..], vals_p[0..]);
    }

    // Prefill path, f32 and quantized (per-token SdpaF32Ctx/SdpaQuantCtx
    // bands vs the inline kernel). n_tok=2, prev_len=8.
    {
        const n_tok: usize = 2;
        const qp = try allocator.alloc(f32, n_tok * nh * hd);
        defer allocator.free(qp);
        for (qp) |*v| v.* = rand.float(f32) * 2 - 1;
        const kp = try allocator.alloc(f32, n_tok * kvd);
        defer allocator.free(kp);
        for (kp) |*v| v.* = rand.float(f32) * 2 - 1;
        const vp = try allocator.alloc(f32, n_tok * kvd);
        defer allocator.free(vp);
        for (vp) |*v| v.* = rand.float(f32) * 2 - 1;
        for ([_]kv_quant.KvQuantType{ .f32, .f16 }) |kt| {
            const cap = max_seq * kvd * @sizeOf(f32) * 2;
            const keys_i = try allocator.alloc(u8, cap);
            defer allocator.free(keys_i);
            const vals_i = try allocator.alloc(u8, cap);
            defer allocator.free(vals_i);
            const keys_p = try allocator.alloc(u8, cap);
            defer allocator.free(keys_p);
            const vals_p = try allocator.alloc(u8, cap);
            defer allocator.free(vals_p);
            @memset(keys_i, 0);
            @memset(vals_i, 0);
            @memset(keys_p, 0);
            @memset(vals_p, 0);
            var inline_be = CpuBackend{};
            var pooled_be = CpuBackend{ .pool = &pool };
            const out_i = try allocator.alloc(f32, n_tok * nh * hd);
            defer allocator.free(out_i);
            const out_p = try allocator.alloc(f32, n_tok * nh * hd);
            defer allocator.free(out_p);
            for (out_i) |*v| v.* = 777.0;
            for (out_p) |*v| v.* = 777.0;
            inline_be.sdpaPrefill(qp.ptr, kp.ptr, vp.ptr, keys_i, vals_i, out_i.ptr, nh, nkv, hd, 8, n_tok, scale, kt, kt);
            pooled_be.sdpaPrefill(qp.ptr, kp.ptr, vp.ptr, keys_p, vals_p, out_p.ptr, nh, nkv, hd, 8, n_tok, scale, kt, kt);
            try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(out_i), std.mem.sliceAsBytes(out_p));
            try std.testing.expectEqualSlices(u8, keys_i, keys_p);
            try std.testing.expectEqualSlices(u8, vals_i, vals_p);
        }
    }

    // With-stats path (SdpaQuantWithStatsCtx bands vs inline kernel),
    // including the per-head max/sum outputs.
    {
        var inline_be = CpuBackend{};
        var pooled_be = CpuBackend{ .pool = &pool };
        var keys_i: [max_seq * kvd * 2]u8 = @splat(0);
        var vals_i: [max_seq * kvd * 2]u8 = @splat(0);
        var keys_p: [max_seq * kvd * 2]u8 = @splat(0);
        var vals_p: [max_seq * kvd * 2]u8 = @splat(0);
        var out_i: [nh * hd]f32 = @splat(777.0);
        var out_p: [nh * hd]f32 = @splat(777.0);
        var max_i: [nh]f32 = @splat(777.0);
        var sum_i: [nh]f32 = @splat(777.0);
        var max_p: [nh]f32 = @splat(777.0);
        var sum_p: [nh]f32 = @splat(777.0);
        inline_be.sdpaWithStats(q.ptr, keys_i[0..], vals_i[0..], k_new.ptr, v_new.ptr, &out_i, &max_i, &sum_i, nh, nkv, hd, 8, scale, .f16, .f16);
        pooled_be.sdpaWithStats(q.ptr, keys_p[0..], vals_p[0..], k_new.ptr, v_new.ptr, &out_p, &max_p, &sum_p, nh, nkv, hd, 8, scale, .f16, .f16);
        try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(&out_i), std.mem.sliceAsBytes(&out_p));
        try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(&max_i), std.mem.sliceAsBytes(&max_p));
        try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(&sum_i), std.mem.sliceAsBytes(&sum_p));
    }
}

test "CpuBackend sdpaPaged pooled bands match inline bits at odd sizes" {
    // Paged decode (SdpaPagedCtx bands vs sdpaPagedHeads inline). A
    // reversed block table forces physical blocks out of logical order, so
    // a band that walked the wrong block reads different keys; noise
    // pre-fill catches a head a band never wrote.
    const allocator = std.testing.allocator;
    var threaded = std.Io.Threaded.init(allocator, .{});
    defer threaded.deinit();
    var pool = ThreadPool.init(3);
    pool.spawn(threaded.io());
    defer pool.deinit();
    try std.testing.expect(pool.n_workers >= 2);

    const nh: usize = 6;
    const nkv: usize = 2;
    const hd: usize = 13;
    const kvd = nkv * hd;
    const block_size: u16 = 4;
    const seq_len: usize = 8;
    const n_blocks: usize = 3; // covers positions 0..11
    var prng = std.Random.DefaultPrng.init(4248);
    const rand = prng.random();
    const q = try allocator.alloc(f32, nh * hd);
    defer allocator.free(q);
    for (q) |*v| v.* = rand.float(f32) * 2 - 1;
    const k_new = try allocator.alloc(f32, kvd);
    defer allocator.free(k_new);
    const v_new = try allocator.alloc(f32, kvd);
    defer allocator.free(v_new);
    for (k_new) |*v| v.* = rand.float(f32) * 2 - 1;
    for (v_new) |*v| v.* = rand.float(f32) * 2 - 1;
    const table = [_]u32{ 2, 1, 0 };
    const scale: f32 = 0.25;

    var keys_i: [n_blocks][block_size * kvd]f32 = undefined;
    var vals_i: [n_blocks][block_size * kvd]f32 = undefined;
    var keys_p: [n_blocks][block_size * kvd]f32 = undefined;
    var vals_p: [n_blocks][block_size * kvd]f32 = undefined;
    for (0..n_blocks) |b| {
        for (&keys_i[b]) |*v| v.* = rand.float(f32) * 2 - 1;
        for (&vals_i[b]) |*v| v.* = rand.float(f32) * 2 - 1;
    }
    @memcpy(&keys_p, &keys_i);
    @memcpy(&vals_p, &vals_i);
    const blocks_i = [_]@import("../kvcache/view.zig").CacheBlock{
        .{ .keys = &keys_i[0], .values = &vals_i[0] },
        .{ .keys = &keys_i[1], .values = &vals_i[1] },
        .{ .keys = &keys_i[2], .values = &vals_i[2] },
    };
    const blocks_p = [_]@import("../kvcache/view.zig").CacheBlock{
        .{ .keys = &keys_p[0], .values = &vals_p[0] },
        .{ .keys = &keys_p[1], .values = &vals_p[1] },
        .{ .keys = &keys_p[2], .values = &vals_p[2] },
    };
    const view_i = backend_mod.PagedKvView.initView(&table, &blocks_i, block_size, kvd, seq_len);
    const view_p = backend_mod.PagedKvView.initView(&table, &blocks_p, block_size, kvd, seq_len);
    var inline_be = CpuBackend{};
    var pooled_be = CpuBackend{ .pool = &pool };
    var out_i: [nh * hd]f32 = @splat(777.0);
    var out_p: [nh * hd]f32 = @splat(777.0);
    inline_be.sdpaPaged(q.ptr, view_i, k_new.ptr, v_new.ptr, &out_i, nh, nkv, hd, scale, .f32, .f32);
    pooled_be.sdpaPaged(q.ptr, view_p, k_new.ptr, v_new.ptr, &out_p, nh, nkv, hd, scale, .f32, .f32);
    try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(&out_i), std.mem.sliceAsBytes(&out_p));
    try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(&keys_i), std.mem.sliceAsBytes(&keys_p));
    try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(&vals_i), std.mem.sliceAsBytes(&vals_p));
}

test "CpuBackend deltaNet pooled bands match inline bits at odd sizes" {
    // V-heads are computed one per band through the same per-head kernel,
    // so pooling must not change a bit. num_v_heads above the parallel
    // threshold with odd head dims (scalar tail in the recurrence sums)
    // exercises the band starts; noise pre-fill catches a head a band
    // never wrote. Two tokens run through the full pipeline so the SSM
    // state carried between tokens is also compared.
    const allocator = std.testing.allocator;
    var threaded = std.Io.Threaded.init(allocator, .{});
    defer threaded.deinit();
    var pool = ThreadPool.init(3);
    pool.spawn(threaded.io());
    defer pool.deinit();
    try std.testing.expect(pool.n_workers >= 2);

    const DeltaNetParams = backend_mod.DeltaNetParams;
    const num_k_heads: usize = 1;
    const num_v_heads: usize = 5; // above deltanet_parallel_min_heads
    const head_k: usize = 13; // odd
    const head_v: usize = 11; // odd
    const d_conv: usize = 4;
    const n_qk = num_k_heads * head_k;
    const conv_ch = 2 * n_qk + num_v_heads * head_v;
    const p = DeltaNetParams{
        .conv_ch = @intCast(conv_ch),
        .d_conv = @intCast(d_conv),
        .d_inner = @intCast(num_v_heads * head_v),
        .num_k_heads = @intCast(num_k_heads),
        .head_k_dim = @intCast(head_k),
        .num_v_heads = @intCast(num_v_heads),
        .head_v_dim = @intCast(head_v),
        .q_scale = 1.0,
        .rms_eps = 1e-6,
        .kqv_order = false,
    };

    const Run = struct {
        fn run(pooled: ?*ThreadPool) [2][num_v_heads * head_v]f32 {
            var be = CpuBackend{ .pool = pooled };
            var prng = std.Random.DefaultPrng.init(4250);
            const rand = prng.random();
            var conv_out: [conv_ch]f32 = undefined;
            var z_buf: [num_v_heads * head_v]f32 = undefined;
            for (&z_buf) |*v| v.* = rand.float(f32) * 2 - 1;
            var alpha_buf: [num_v_heads]f32 = undefined;
            var beta_buf: [num_v_heads]f32 = undefined;
            for (&alpha_buf) |*v| v.* = rand.float(f32) * 2 - 1;
            for (&beta_buf) |*v| v.* = rand.float(f32) * 2 - 1;
            var conv_state: [conv_ch * (d_conv - 1)]f32 = @splat(0.0);
            var ssm_state: [num_v_heads * head_v * head_k]f32 = @splat(0.0);
            var ssm_a: [num_v_heads]f32 = undefined;
            for (&ssm_a) |*v| v.* = -(rand.float(f32) + 0.5);
            var dt_bias: [num_v_heads]f32 = undefined;
            for (&dt_bias) |*v| v.* = rand.float(f32) * 2 - 1;
            var conv_w: [conv_ch * d_conv]f32 = undefined;
            for (&conv_w) |*v| v.* = rand.float(f32) * 2 - 1;
            var ssm_norm_w: [head_v]f32 = undefined;
            for (&ssm_norm_w) |*v| v.* = rand.float(f32) + 0.5;
            var inputs: [2][conv_ch]f32 = undefined;
            for (0..2) |t| {
                for (&inputs[t]) |*v| v.* = rand.float(f32) * 2 - 1;
            }
            var outs: [2][num_v_heads * head_v]f32 = undefined;
            for (0..2) |t| {
                var conv_in: [conv_ch]f32 = inputs[t];
                @memset(&outs[t], 777.0);
                be.deltaNet(&conv_in, &conv_out, &z_buf, &alpha_buf, &beta_buf, &outs[t], &conv_state, &ssm_state, &ssm_a, &dt_bias, &conv_w, &ssm_norm_w, p);
            }
            return outs;
        }
    };

    // Both runs draw identical inputs from the same seed.
    const inline_outs = Run.run(null);
    const pooled_outs = Run.run(&pool);
    try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(&inline_outs), std.mem.sliceAsBytes(&pooled_outs));
}
