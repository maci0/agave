//! CPU GEMV kernel for F32 weights.
//! 4-row batching with V8 SIMD.

const common = @import("gemv_common.zig");
const V8 = common.V8;

/// F32 GEMV: y = W @ x. 4-row batched with V8 SIMD.
pub fn gemvF32(x: [*]const f32, w: [*]const f32, y: [*]f32, n: usize, k: usize) void {
    const Ctx = struct { x: [*]const f32, w: [*]const f32, y: [*]f32, k: usize };
    common.gemvRowLoop(4, n, Ctx{ .x = x, .w = w, .y = y, .k = k }, struct {
        inline fn run(comptime R: usize, row: usize, c: Ctx) void {
            var acc: [R]V8 = @splat(common.v8zero);
            var tail: [R]f32 = @splat(0.0);
            var roff: [R]usize = undefined;
            inline for (0..R) |r| roff[r] = (row + r) * c.k;
            var i: usize = 0;
            while (i + 8 <= c.k) : (i += 8) {
                const xv: V8 = c.x[i..][0..8].*;
                inline for (0..R) |r| acc[r] = @mulAdd(V8, xv, @as(V8, c.w[roff[r] + i ..][0..8].*), acc[r]);
            }
            while (i < c.k) : (i += 1) {
                const xv = c.x[i];
                inline for (0..R) |r| tail[r] = @mulAdd(f32, xv, c.w[roff[r] + i], tail[r]);
            }
            inline for (0..R) |r| c.y[row + r] = @reduce(.Add, acc[r]) + tail[r];
        }
    }.run);
}

const std = @import("std");

test "gemvF32 identity" {
    // W = I (identity), so y = x.
    var w: [16]f32 = .{
        1, 0, 0, 0,
        0, 1, 0, 0,
        0, 0, 1, 0,
        0, 0, 0, 1,
    };
    var x = [_]f32{ 1.0, 2.0, 3.0, 4.0 };
    var y: [4]f32 = undefined;
    gemvF32(&x, &w, &y, 4, 4);
    for (0..4) |i| try std.testing.expectApproxEqAbs(x[i], y[i], 1e-6);
}

test "gemvF32 scaling" {
    // W = 2*I → y = 2*x.
    var w: [16]f32 = .{
        2, 0, 0, 0,
        0, 2, 0, 0,
        0, 0, 2, 0,
        0, 0, 0, 2,
    };
    var x = [_]f32{ 1.0, 2.0, 3.0, 4.0 };
    var y: [4]f32 = undefined;
    gemvF32(&x, &w, &y, 4, 4);
    const expected = [_]f32{ 2.0, 4.0, 6.0, 8.0 };
    for (0..4) |i| try std.testing.expectApproxEqAbs(expected[i], y[i], 1e-6);
}

test "gemvF32 dense matrix" {
    // Dense W and non-uniform x to catch stride and accumulation bugs.
    // W[4×4] row-major, x[4] → y[4].
    var w: [16]f32 = .{
        1.0, 0.5, 2.0, 0.3,
        3.0, 1.0, 0.5, 0.7,
        0.5, 2.0, 1.0, 1.5,
        0.2, 0.8, 1.3, 2.1,
    };
    var x = [_]f32{ 2.0, 3.0, 1.0, 4.0 };
    var y: [4]f32 = undefined;
    gemvF32(&x, &w, &y, 4, 4);
    // y[0] = 2×1 + 3×0.5 + 1×2 + 4×0.3 = 6.7
    // y[1] = 2×3 + 3×1 + 1×0.5 + 4×0.7 = 12.3
    // y[2] = 2×0.5 + 3×2 + 1×1 + 4×1.5 = 14.0
    // y[3] = 2×0.2 + 3×0.8 + 1×1.3 + 4×2.1 = 12.5
    try std.testing.expectApproxEqAbs(@as(f32, 6.7), y[0], 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, 12.3), y[1], 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, 14.0), y[2], 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, 12.5), y[3], 1e-5);
}

test "gemvF32 non-aligned k exercises scalar cleanup" {
    // k=5 (not a multiple of 8) exercises the scalar tail loop.
    // n=3 (not a multiple of 4) exercises the single-row tail.
    // W is 3×5, x=[1,1,1,1,1] → each output row = sum of that row's weights.
    var w: [15]f32 = .{
        1.0, 2.0, 3.0, 4.0, 5.0,
        0.5, 0.5, 0.5, 0.5, 0.5,
        0.0, 0.0, 0.0, 0.0, 10.0,
    };
    var x = [_]f32{ 1.0, 1.0, 1.0, 1.0, 1.0 };
    var y: [3]f32 = undefined;
    gemvF32(&x, &w, &y, 3, 5);
    try std.testing.expectApproxEqAbs(@as(f32, 15.0), y[0], 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, 2.5), y[1], 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, 10.0), y[2], 1e-5);
}

test "fuzz: gemvF32" {
    try std.testing.fuzz({}, struct {
        fn f(_: void, smith: *std.testing.Smith) !void {
            // Fixed dimensions that exercise both 4-row batch and scalar tail.
            const n = 5;
            const k = 16;
            var x: [k]f32 = undefined;
            var w: [n * k]f32 = undefined;
            var y: [n]f32 = undefined;
            var x_bytes: [k * 4]u8 = undefined;
            var w_bytes: [n * k * 4]u8 = undefined;
            smith.bytesWithHash(&x_bytes, 0);
            smith.bytesWithHash(&w_bytes, 1);
            x = @bitCast(x_bytes);
            w = @bitCast(w_bytes);
            // Clamp to finite values to avoid NaN propagation masking real bugs.
            for (&x) |*v| if (!std.math.isFinite(v.*)) {
                v.* = 0.0;
            };
            for (&w) |*v| if (!std.math.isFinite(v.*)) {
                v.* = 0.0;
            };
            gemvF32(&x, &w, &y, n, k);
            // Invariant: output must be finite when inputs are finite.
            for (y) |v| try std.testing.expect(std.math.isFinite(v));
        }
    }.f, .{});
}
