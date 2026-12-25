//! Software prefetch hints for the quantized CPU GEMV kernels.
//!
//! Hints keep both L3-resident weight rows and reused activations warm in
//! cache (locality 3 / `prefetcht0`) instead of evicting L3 lines with NT
//! hints. Sub-cache-line formats use `weightBlockLine` to issue at most about
//! one hint per 64-byte cache line.
//!
//! Hints only: an out-of-range or already-resident address costs nothing and
//! faults nothing, so callers do not bound-check the lookahead against the
//! end of a row.

const std = @import("std");

/// Cache line size in bytes used to pace sub-cache-line weight prefetches.
pub const cache_line_bytes: usize = 64;

/// Blocks of lookahead for the weight stream.
///
/// Quantized blocks run 18 to 210 bytes, so this stays within a few KB ahead:
/// far enough to hide cache/DRAM latency, near enough that a row's tail
/// overshoot does not pull in another thread's row band.
pub const weight_blocks_ahead: usize = 8;

/// Hint that a weight block will be read soon and kept cache-resident (L1/L2/L3).
pub inline fn weight(ptr: [*]const u8, byte_offset: usize) void {
    @prefetch(ptr + byte_offset, .{ .rw = .read, .locality = 3, .cache = .data });
}

/// Hint that an activation range will be read again by later rows.
pub inline fn activation(ptr: [*]const f32, elem_offset: usize) void {
    @prefetch(ptr + elem_offset, .{ .rw = .read, .locality = 3, .cache = .data });
}

/// Weight-stream hint for block `b + weight_blocks_ahead` of a row whose blocks
/// are `block_bytes` apart, starting at `row`.
pub inline fn weightBlock(row: [*]const u8, b: usize, block_bytes: usize) void {
    weight(row, (b + weight_blocks_ahead) * block_bytes);
}

/// Cache-line-cadence weight-stream hint: skips redundant prefetches when
/// `block_bytes < cache_line_bytes`.
pub inline fn weightBlockLine(row: [*]const u8, b: usize, block_bytes: usize) void {
    const stride: usize = if (block_bytes >= cache_line_bytes) 1 else if (block_bytes >= cache_line_bytes / 2) 2 else 4;
    if ((b & (stride - 1)) == 0) {
        weight(row, (b + weight_blocks_ahead) * block_bytes);
    }
}

test "prefetch helpers accept in-range and past-the-end offsets" {
    // The point of the test is that a hint past the end of the allocation is
    // inert rather than a fault: the kernels deliberately overshoot a row tail.
    var w: [64]u8 = @splat(0);
    var a: [16]f32 = @splat(0.0);
    weight(&w, 0);
    weight(&w, w.len * 4);
    weightBlock(&w, 0, 18);
    activation(&a, 0);
    activation(&a, a.len * 4);
    try std.testing.expect(weight_blocks_ahead > 0);
}
