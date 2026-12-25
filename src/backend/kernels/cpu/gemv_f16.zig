//! CPU GEMV kernel for F16 weights.
//! 4-row batching with V8 SIMD.

const std = @import("std");
const sparsity = @import("activation_sparsity.zig");
const common = @import("gemv_common.zig");
const sparse_chunk = common.elem_sparse_chunk;

/// F16 GEMV: y = W @ x. 4-row batched with inline f16->f32 conversion and caller-computed BlockMask.
pub fn gemvF16Masked(x: [*]const f32, w: [*]const f16, y: [*]f32, n: usize, k: usize, mask: *const sparsity.BlockMask) void {
    common.gemvElem32Masked(f16, 4, common.f16ToV8, common.f16ToF32, x, w, y, n, k, mask);
}

/// F16 GEMV: y = W @ x. Computes the sparsity mask once and delegates to `gemvF16Masked`.
pub fn gemvF16(x: [*]const f32, w: [*]const f16, y: [*]f32, n: usize, k: usize) void {
    const nb = (k + sparse_chunk - 1) / sparse_chunk;
    const mask = sparsity.blockMask(x, nb, sparse_chunk, k);
    gemvF16Masked(x, w, y, n, k, &mask);
}

test "gemvF16 identity" {
    var w: [16]f16 = .{
        1, 0, 0, 0,
        0, 1, 0, 0,
        0, 0, 1, 0,
        0, 0, 0, 1,
    };
    var x = [_]f32{ 1.0, 2.0, 3.0, 4.0 };
    var y: [4]f32 = undefined;
    gemvF16(&x, &w, &y, 4, 4);
    for (0..4) |i| try std.testing.expectApproxEqAbs(x[i], y[i], 1e-3);
}

test "gemvF16 dense matrix" {
    var w: [16]f16 = .{
        1.0,  0.5,  2.0,  0.25,
        3.0,  1.0,  0.5,  0.75,
        0.5,  2.0,  1.0,  1.5,
        0.25, 0.75, 1.25, 2.0,
    };
    var x = [_]f32{ 2.0, 3.0, 1.0, 4.0 };
    var y: [4]f32 = undefined;
    gemvF16(&x, &w, &y, 4, 4);
    // y[0] = 2×1 + 3×0.5 + 1×2 + 4×0.25 = 6.5
    // y[1] = 2×3 + 3×1 + 1×0.5 + 4×0.75 = 12.5
    // y[2] = 2×0.5 + 3×2 + 1×1 + 4×1.5 = 14.0
    // y[3] = 2×0.25 + 3×0.75 + 1×1.25 + 4×2.0 = 12.0
    try std.testing.expectApproxEqAbs(@as(f32, 6.5), y[0], 0.01);
    try std.testing.expectApproxEqAbs(@as(f32, 12.5), y[1], 0.01);
    try std.testing.expectApproxEqAbs(@as(f32, 14.0), y[2], 0.01);
    try std.testing.expectApproxEqAbs(@as(f32, 12.0), y[3], 0.01);
}

test "gemvF16 SIMD path with k=16" {
    // k=16 exercises the V8 SIMD inner loop (2 iterations) + 4-row batch (n=4).
    // W is diagonal-ish: W[row][row*4] = 2.0, rest 0 → y[row] = 2.0 * x[row*4].
    var w: [4 * 16]f16 = @splat(0.0);
    w[0 * 16 + 0] = 2.0;
    w[1 * 16 + 4] = 2.0;
    w[2 * 16 + 8] = 2.0;
    w[3 * 16 + 12] = 2.0;
    var x: [16]f32 = @splat(0.0);
    x[0] = 1.0;
    x[4] = 3.0;
    x[8] = 5.0;
    x[12] = 7.0;
    var y: [4]f32 = undefined;
    gemvF16(&x, &w, &y, 4, 16);
    try std.testing.expectApproxEqAbs(@as(f32, 2.0), y[0], 0.01);
    try std.testing.expectApproxEqAbs(@as(f32, 6.0), y[1], 0.01);
    try std.testing.expectApproxEqAbs(@as(f32, 10.0), y[2], 0.01);
    try std.testing.expectApproxEqAbs(@as(f32, 14.0), y[3], 0.01);
}

test "gemvF16 non-aligned k exercises scalar tail" {
    var w: [15]f16 = .{
        1.0, 2.0, 3.0, 4.0, 5.0,
        0.5, 0.5, 0.5, 0.5, 0.5,
        0.0, 0.0, 0.0, 0.0, 10.0,
    };
    var x = [_]f32{ 1.0, 1.0, 1.0, 1.0, 1.0 };
    var y: [3]f32 = undefined;
    gemvF16(&x, &w, &y, 3, 5);
    try std.testing.expectApproxEqAbs(@as(f32, 15.0), y[0], 0.01);
    try std.testing.expectApproxEqAbs(@as(f32, 2.5), y[1], 0.01);
    try std.testing.expectApproxEqAbs(@as(f32, 10.0), y[2], 0.01);
}

test "fuzz: gemvF16" {
    try std.testing.fuzz({}, struct {
        fn f(_: void, smith: *std.testing.Smith) !void {
            const n = 5;
            const k = 16;
            var x: [k]f32 = undefined;
            var w: [n * k]f16 = undefined;
            var y: [n]f32 = undefined;
            var x_bytes: [k * 4]u8 = undefined;
            var w_bytes: [n * k * 2]u8 = undefined;
            smith.bytesWithHash(&x_bytes, 0);
            smith.bytesWithHash(&w_bytes, 1);
            x = @bitCast(x_bytes);
            w = @bitCast(w_bytes);
            for (&x) |*v| if (!std.math.isFinite(v.*)) {
                v.* = 0.0;
            };
            for (&w) |*v| if (!std.math.isFinite(@as(f32, @floatCast(v.*)))) {
                v.* = 0.0;
            };
            gemvF16(&x, &w, &y, n, k);
            for (y) |v| try std.testing.expect(std.math.isFinite(v));
        }
    }.f, .{});
}
