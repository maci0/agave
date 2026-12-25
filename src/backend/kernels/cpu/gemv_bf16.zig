//! CPU GEMV kernel for BF16 weights.
//! 4-row batching with V8 SIMD.

const quant = @import("../../../ops/quant.zig");
const sparsity = @import("activation_sparsity.zig");
const common = @import("gemv_common.zig");
const sparse_chunk = common.elem_sparse_chunk;

inline fn bf16PtrToF32(p: [*]const u16) f32 {
    return quant.bf16ToF32(p[0]);
}

/// BF16 GEMV: y = W @ x. 4-row batched with bf16->f32 conversion and caller-computed BlockMask.
pub fn gemvBF16Masked(x: [*]const f32, w: [*]const u8, y: [*]f32, n: usize, k: usize, mask: *const sparsity.BlockMask) void {
    const w16: [*]const u16 = @ptrCast(@alignCast(w));
    common.gemvElem32Masked(u16, 4, common.bf16ToV8, bf16PtrToF32, x, w16, y, n, k, mask);
}

/// BF16 GEMV: y = W @ x. Computes the sparsity mask once and delegates to `gemvBF16Masked`.
pub fn gemvBF16(x: [*]const f32, w: [*]const u8, y: [*]f32, n: usize, k: usize) void {
    const nb = (k + sparse_chunk - 1) / sparse_chunk;
    const mask = sparsity.blockMask(x, nb, sparse_chunk, k);
    gemvBF16Masked(x, w, y, n, k, &mask);
}

const std = @import("std");

/// Convert f32 to bf16 (truncate lower 16 bits).
fn f32ToBf16(val: f32) u16 {
    return @truncate(@as(u32, @bitCast(val)) >> 16);
}

test "gemvBF16 identity" {
    // W = I (4×4 identity in bf16), y = x.
    var w16 align(2) = [_]u16{
        f32ToBf16(1.0), f32ToBf16(0.0), f32ToBf16(0.0), f32ToBf16(0.0),
        f32ToBf16(0.0), f32ToBf16(1.0), f32ToBf16(0.0), f32ToBf16(0.0),
        f32ToBf16(0.0), f32ToBf16(0.0), f32ToBf16(1.0), f32ToBf16(0.0),
        f32ToBf16(0.0), f32ToBf16(0.0), f32ToBf16(0.0), f32ToBf16(1.0),
    };
    const w_bytes: [*]const u8 = @ptrCast(&w16);
    var x = [_]f32{ 1.0, 2.0, 3.0, 4.0 };
    var y: [4]f32 = undefined;
    gemvBF16(&x, w_bytes, &y, 4, 4);
    for (0..4) |i| try std.testing.expectApproxEqAbs(x[i], y[i], 0.01);
}

test "gemvBF16 scaling" {
    // W = 2*I → y = 2*x.
    var w16 align(2) = [_]u16{
        f32ToBf16(2.0), f32ToBf16(0.0), f32ToBf16(0.0), f32ToBf16(0.0),
        f32ToBf16(0.0), f32ToBf16(2.0), f32ToBf16(0.0), f32ToBf16(0.0),
        f32ToBf16(0.0), f32ToBf16(0.0), f32ToBf16(2.0), f32ToBf16(0.0),
        f32ToBf16(0.0), f32ToBf16(0.0), f32ToBf16(0.0), f32ToBf16(2.0),
    };
    const w_bytes: [*]const u8 = @ptrCast(&w16);
    var x = [_]f32{ 1.0, 2.0, 3.0, 4.0 };
    var y: [4]f32 = undefined;
    gemvBF16(&x, w_bytes, &y, 4, 4);
    const expected = [_]f32{ 2.0, 4.0, 6.0, 8.0 };
    for (0..4) |i| try std.testing.expectApproxEqAbs(expected[i], y[i], 0.02);
}

test "gemvBF16 SIMD path with k=16" {
    // k=16 exercises the V8 SIMD inner loop (2 iterations) + 4-row batch (n=4).
    // W[row][col] = row+1 for col=0, 0 elsewhere → y[row] = (row+1) * x[0].
    var w16: [4 * 16]u16 align(2) = undefined;
    for (0..4) |row| {
        for (0..16) |col| {
            w16[row * 16 + col] = if (col == 0) f32ToBf16(@floatFromInt(row + 1)) else f32ToBf16(0.0);
        }
    }
    const w_bytes: [*]const u8 = @ptrCast(&w16);
    var x: [16]f32 = undefined;
    for (0..16) |i| x[i] = if (i == 0) 3.0 else 0.0;
    var y: [4]f32 = undefined;
    gemvBF16(&x, w_bytes, &y, 4, 16);
    for (0..4) |i| {
        const expected: f32 = @as(f32, @floatFromInt(i + 1)) * 3.0;
        try std.testing.expectApproxEqAbs(expected, y[i], 0.05);
    }
}

test "gemvBF16 non-aligned k exercises scalar tail" {
    // k=5, n=3: exercises scalar tail (k not multiple of 8) and single-row tail (n not multiple of 4).
    var w16 align(2) = [_]u16{
        f32ToBf16(1.0), f32ToBf16(2.0), f32ToBf16(3.0), f32ToBf16(4.0), f32ToBf16(5.0),
        f32ToBf16(0.5), f32ToBf16(0.5), f32ToBf16(0.5), f32ToBf16(0.5), f32ToBf16(0.5),
        f32ToBf16(0.0), f32ToBf16(0.0), f32ToBf16(0.0), f32ToBf16(0.0), f32ToBf16(10.0),
    };
    const w_bytes: [*]const u8 = @ptrCast(&w16);
    var x = [_]f32{ 1.0, 1.0, 1.0, 1.0, 1.0 };
    var y: [3]f32 = undefined;
    gemvBF16(&x, w_bytes, &y, 3, 5);
    try std.testing.expectApproxEqAbs(@as(f32, 15.0), y[0], 0.1);
    try std.testing.expectApproxEqAbs(@as(f32, 2.5), y[1], 0.1);
    try std.testing.expectApproxEqAbs(@as(f32, 10.0), y[2], 0.1);
}

test "fuzz: gemvBF16" {
    try std.testing.fuzz({}, struct {
        fn f(_: void, smith: *std.testing.Smith) !void {
            const n = 5;
            const k = 16;
            var x: [k]f32 = undefined;
            var w_bytes: [n * k * 2]u8 align(2) = undefined;
            var y: [n]f32 = undefined;
            var x_raw: [k * 4]u8 = undefined;
            smith.bytesWithHash(&x_raw, 0);
            smith.bytesWithHash(&w_bytes, 1);
            x = @bitCast(x_raw);
            for (&x) |*v| if (!std.math.isFinite(v.*)) {
                v.* = 0.0;
            };
            // BF16: mask out exponent-all-ones (0x7F80 = inf/nan) to keep finite.
            const w16: [*]u16 = @ptrCast(@alignCast(&w_bytes));
            for (0..n * k) |i| {
                if (w16[i] & 0x7F80 == 0x7F80) w16[i] = 0;
            }
            gemvBF16(&x, &w_bytes, &y, n, k);
            for (y) |v| try std.testing.expect(std.math.isFinite(v));
        }
    }.f, .{});
}
