//! CPU RMS normalization and L2 normalization kernels.

const V8 = @Vector(8, f32);
const v8zero: V8 = @splat(0.0);

/// Applies Root Mean Square Layer Normalization: output[i] = input[i] * weight[i] / rms(input).
pub fn rmsNorm(input: [*]const f32, weight: [*]const f32, output: [*]f32, n: usize, eps: f32) void {
    // 4x unrolled accumulation to hide FMA latency (~4 cycles) across independent chains.
    var acc0: V8 = v8zero;
    var acc1: V8 = v8zero;
    var acc2: V8 = v8zero;
    var acc3: V8 = v8zero;
    var i: usize = 0;
    while (i + 32 <= n) : (i += 32) {
        const v0: V8 = input[i..][0..8].*;
        const v1: V8 = input[i + 8 ..][0..8].*;
        const v2: V8 = input[i + 16 ..][0..8].*;
        const v3: V8 = input[i + 24 ..][0..8].*;
        acc0 = @mulAdd(V8, v0, v0, acc0);
        acc1 = @mulAdd(V8, v1, v1, acc1);
        acc2 = @mulAdd(V8, v2, v2, acc2);
        acc3 = @mulAdd(V8, v3, v3, acc3);
    }
    // Remaining 8-wide chunks
    while (i + 8 <= n) : (i += 8) {
        const v: V8 = input[i..][0..8].*;
        acc0 = @mulAdd(V8, v, v, acc0);
    }
    var ss = @reduce(.Add, acc0 + acc1 + acc2 + acc3);
    while (i < n) : (i += 1) ss = @mulAdd(f32, input[i], input[i], ss);
    const inv: f32 = 1.0 / @sqrt(ss / @as(f32, @floatFromInt(n)) + eps);
    const inv_v: V8 = @splat(inv);
    i = 0;
    while (i + 32 <= n) : (i += 32) {
        const v0: V8 = input[i..][0..8].*;
        const w0: V8 = weight[i..][0..8].*;
        const v1: V8 = input[i + 8 ..][0..8].*;
        const w1: V8 = weight[i + 8 ..][0..8].*;
        const v2: V8 = input[i + 16 ..][0..8].*;
        const w2: V8 = weight[i + 16 ..][0..8].*;
        const v3: V8 = input[i + 24 ..][0..8].*;
        const w3: V8 = weight[i + 24 ..][0..8].*;
        output[i..][0..8].* = v0 * inv_v * w0;
        output[i + 8 ..][0..8].* = v1 * inv_v * w1;
        output[i + 16 ..][0..8].* = v2 * inv_v * w2;
        output[i + 24 ..][0..8].* = v3 * inv_v * w3;
    }
    while (i + 8 <= n) : (i += 8) {
        const vi: V8 = input[i..][0..8].*;
        const vw: V8 = weight[i..][0..8].*;
        output[i..][0..8].* = vi * inv_v * vw;
    }
    while (i < n) : (i += 1) output[i] = input[i] * inv * weight[i];
}

/// Fused add + rms_norm: a[i] = a[i] + b[i], output = rms_norm(a+b, weight, eps).
/// Two passes instead of three (no separate add pass), avoids intermediate write.
pub fn addRmsNorm(a: [*]f32, b: [*]const f32, weight: [*]const f32, output: [*]f32, n: usize, eps: f32) void {
    // Pass 1: compute a = a + b, accumulate sum of squares (4x unrolled).
    // Load all 4 lanes before storing to avoid store-before-load aliasing stalls.
    var acc0: V8 = v8zero;
    var acc1: V8 = v8zero;
    var acc2: V8 = v8zero;
    var acc3: V8 = v8zero;
    var i: usize = 0;
    while (i + 32 <= n) : (i += 32) {
        const va0: V8 = a[i..][0..8].*;
        const vb0: V8 = b[i..][0..8].*;
        const va1: V8 = a[i + 8 ..][0..8].*;
        const vb1: V8 = b[i + 8 ..][0..8].*;
        const va2: V8 = a[i + 16 ..][0..8].*;
        const vb2: V8 = b[i + 16 ..][0..8].*;
        const va3: V8 = a[i + 24 ..][0..8].*;
        const vb3: V8 = b[i + 24 ..][0..8].*;
        const vs0 = va0 + vb0;
        const vs1 = va1 + vb1;
        const vs2 = va2 + vb2;
        const vs3 = va3 + vb3;
        a[i..][0..8].* = vs0;
        a[i + 8 ..][0..8].* = vs1;
        a[i + 16 ..][0..8].* = vs2;
        a[i + 24 ..][0..8].* = vs3;
        acc0 = @mulAdd(V8, vs0, vs0, acc0);
        acc1 = @mulAdd(V8, vs1, vs1, acc1);
        acc2 = @mulAdd(V8, vs2, vs2, acc2);
        acc3 = @mulAdd(V8, vs3, vs3, acc3);
    }
    // Remaining 8-wide chunks
    while (i + 8 <= n) : (i += 8) {
        const va: V8 = a[i..][0..8].*;
        const vb: V8 = b[i..][0..8].*;
        const vs = va + vb;
        a[i..][0..8].* = vs;
        acc0 = @mulAdd(V8, vs, vs, acc0);
    }
    var ss = @reduce(.Add, acc0 + acc1 + acc2 + acc3);
    while (i < n) : (i += 1) {
        const v = a[i] + b[i];
        a[i] = v;
        ss = @mulAdd(f32, v, v, ss);
    }
    // Pass 2: normalize (4x unrolled)
    const inv: f32 = 1.0 / @sqrt(ss / @as(f32, @floatFromInt(n)) + eps);
    const inv_v: V8 = @splat(inv);
    i = 0;
    while (i + 32 <= n) : (i += 32) {
        const v0: V8 = a[i..][0..8].*;
        const w0: V8 = weight[i..][0..8].*;
        const v1: V8 = a[i + 8 ..][0..8].*;
        const w1: V8 = weight[i + 8 ..][0..8].*;
        const v2: V8 = a[i + 16 ..][0..8].*;
        const w2: V8 = weight[i + 16 ..][0..8].*;
        const v3: V8 = a[i + 24 ..][0..8].*;
        const w3: V8 = weight[i + 24 ..][0..8].*;
        output[i..][0..8].* = v0 * inv_v * w0;
        output[i + 8 ..][0..8].* = v1 * inv_v * w1;
        output[i + 16 ..][0..8].* = v2 * inv_v * w2;
        output[i + 24 ..][0..8].* = v3 * inv_v * w3;
    }
    while (i + 8 <= n) : (i += 8) {
        const vi: V8 = a[i..][0..8].*;
        const vw: V8 = weight[i..][0..8].*;
        output[i..][0..8].* = vi * inv_v * vw;
    }
    while (i < n) : (i += 1) output[i] = a[i] * inv * weight[i];
}

/// Fused rmsNorm + accumulate: b[i] += rmsNorm(a, weight, eps)[i].
/// Single pass saves one dispatch vs rmsNorm(a, w, tmp) + add(b, tmp, b).
pub fn rmsNormAdd(a: [*]const f32, weight: [*]const f32, b: [*]f32, n: usize, eps: f32) void {
    // Pass 1: sum of squares of a (4x unrolled).
    var acc0: V8 = v8zero;
    var acc1: V8 = v8zero;
    var acc2: V8 = v8zero;
    var acc3: V8 = v8zero;
    var i: usize = 0;
    while (i + 32 <= n) : (i += 32) {
        const v0: V8 = a[i..][0..8].*;
        const v1: V8 = a[i + 8 ..][0..8].*;
        const v2: V8 = a[i + 16 ..][0..8].*;
        const v3: V8 = a[i + 24 ..][0..8].*;
        acc0 = @mulAdd(V8, v0, v0, acc0);
        acc1 = @mulAdd(V8, v1, v1, acc1);
        acc2 = @mulAdd(V8, v2, v2, acc2);
        acc3 = @mulAdd(V8, v3, v3, acc3);
    }
    while (i + 8 <= n) : (i += 8) {
        const v: V8 = a[i..][0..8].*;
        acc0 = @mulAdd(V8, v, v, acc0);
    }
    var ss = @reduce(.Add, acc0 + acc1 + acc2 + acc3);
    while (i < n) : (i += 1) ss = @mulAdd(f32, a[i], a[i], ss);
    const inv: f32 = 1.0 / @sqrt(ss / @as(f32, @floatFromInt(n)) + eps);
    const inv_v: V8 = @splat(inv);

    // Pass 2: accumulate normalized a into b.
    i = 0;
    while (i + 8 <= n) : (i += 8) {
        const va: V8 = a[i..][0..8].*;
        const vw: V8 = weight[i..][0..8].*;
        b[i..][0..8].* = @as(V8, b[i..][0..8].*) + va * vw * inv_v;
    }
    while (i < n) : (i += 1) b[i] += a[i] * inv * weight[i];
}

/// L2 normalizes a vector in-place: x[i] /= sqrt(sum(x^2) + eps).
pub fn l2Norm(x: [*]f32, n: usize, eps: f32) void {
    // 4x unrolled accumulation to hide FMA latency.
    var acc0: V8 = v8zero;
    var acc1: V8 = v8zero;
    var acc2: V8 = v8zero;
    var acc3: V8 = v8zero;
    var i: usize = 0;
    while (i + 32 <= n) : (i += 32) {
        const v0: V8 = x[i..][0..8].*;
        const v1: V8 = x[i + 8 ..][0..8].*;
        const v2: V8 = x[i + 16 ..][0..8].*;
        const v3: V8 = x[i + 24 ..][0..8].*;
        acc0 = @mulAdd(V8, v0, v0, acc0);
        acc1 = @mulAdd(V8, v1, v1, acc1);
        acc2 = @mulAdd(V8, v2, v2, acc2);
        acc3 = @mulAdd(V8, v3, v3, acc3);
    }
    // Remaining 8-wide chunks
    while (i + 8 <= n) : (i += 8) {
        const v: V8 = x[i..][0..8].*;
        acc0 = @mulAdd(V8, v, v, acc0);
    }
    var ss = @reduce(.Add, acc0 + acc1 + acc2 + acc3);
    while (i < n) : (i += 1) ss = @mulAdd(f32, x[i], x[i], ss);
    const inv: f32 = 1.0 / @sqrt(ss + eps);
    const inv_v: V8 = @splat(inv);
    i = 0;
    while (i + 8 <= n) : (i += 8) {
        x[i..][0..8].* = @as(V8, x[i..][0..8].*) * inv_v;
    }
    while (i < n) : (i += 1) x[i] *= inv;
}

const std = @import("std");

test "rmsNorm unit weight" {
    var input = [_]f32{ 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0 };
    var weight = [_]f32{ 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0 };
    var output: [8]f32 = undefined;
    rmsNorm(&input, &weight, &output, 8, 1e-6);
    // RMS = sqrt((1+4+9+16+25+36+49+64)/8) = sqrt(204/8) ≈ 5.0498
    // output[i] = input[i] / RMS * weight[i]
    const rms = @sqrt(@as(f32, 204.0 / 8.0));
    for (0..8) |i| {
        const expected = @as(f32, @floatFromInt(i + 1)) / rms;
        try std.testing.expectApproxEqAbs(expected, output[i], 1e-4);
    }
}

test "rmsNorm with non-unit weight" {
    var input = [_]f32{ 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0 };
    var weight = [_]f32{ 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0 };
    var output: [8]f32 = undefined;
    rmsNorm(&input, &weight, &output, 8, 1e-6);
    // With weight=2, output should be 2x the unit-weight result
    const rms = @sqrt(@as(f32, 204.0 / 8.0));
    for (0..8) |i| {
        const expected = @as(f32, @floatFromInt(i + 1)) / rms * 2.0;
        try std.testing.expectApproxEqAbs(expected, output[i], 1e-4);
    }
}

test "addRmsNorm fused" {
    var a = [_]f32{ 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0 };
    var b = [_]f32{ 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0 };
    var weight = [_]f32{ 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0 };
    var output: [8]f32 = undefined;
    addRmsNorm(&a, &b, &weight, &output, 8, 1e-6);
    // After add: a = [2,3,4,5,6,7,8,9], RMS = sqrt((4+9+16+25+36+49+64+81)/8) = sqrt(284/8)
    const rms = @sqrt(@as(f32, 284.0 / 8.0));
    for (0..8) |i| {
        const sum_val = @as(f32, @floatFromInt(i + 2));
        try std.testing.expectApproxEqAbs(sum_val / rms, output[i], 1e-4);
    }
    // Verify a was modified in-place (a = a + b)
    for (0..8) |i| {
        try std.testing.expectApproxEqAbs(@as(f32, @floatFromInt(i + 2)), a[i], 1e-6);
    }
}

test "rmsNormAdd accumulate" {
    const a = [_]f32{ 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0 };
    const weight = [_]f32{ 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0 };
    var b = [_]f32{ 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0 };
    rmsNormAdd(&a, &weight, &b, 8, 1e-6);
    // RMS of a = sqrt((1+4+9+16+25+36+49+64)/8) = sqrt(25.5)
    const rms = @sqrt(@as(f32, 204.0 / 8.0));
    for (0..8) |i| {
        const normed = @as(f32, @floatFromInt(i + 1)) / rms;
        try std.testing.expectApproxEqAbs(10.0 + normed, b[i], 1e-4);
    }
}

test "rmsNorm near-zero input uses epsilon" {
    // With very small inputs, epsilon prevents division by zero / NaN
    var input = [_]f32{ 1e-20, 1e-20, 1e-20, 1e-20, 1e-20, 1e-20, 1e-20, 1e-20 };
    var weight = [_]f32{ 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0 };
    var output: [8]f32 = undefined;
    rmsNorm(&input, &weight, &output, 8, 1e-6);
    // With eps=1e-6, RMS ≈ sqrt(eps) ≈ 1e-3, output ≈ 1e-20 / 1e-3 = 1e-17
    for (0..8) |i| {
        try std.testing.expect(!std.math.isNan(output[i]));
        try std.testing.expect(!std.math.isInf(output[i]));
        // Absolute tolerance: eps=1e-6 dominates, so output ≈ 1e-20 / sqrt(1e-6) ≈ 1e-17.
        try std.testing.expectApproxEqAbs(@as(f32, 1e-17), output[i], 1e-18);
    }
}

test "addRmsNorm matches separate add + rmsNorm" {
    // Verify the fused kernel produces the same result as separate add + rmsNorm
    var a1 = [_]f32{ 1.0, -2.0, 3.0, -4.0, 5.0, -6.0, 7.0, -8.0 };
    var a2 = [_]f32{ 1.0, -2.0, 3.0, -4.0, 5.0, -6.0, 7.0, -8.0 };
    var b = [_]f32{ 0.5, 1.5, -0.5, 2.0, -1.0, 0.0, 1.0, -0.5 };
    var weight = [_]f32{ 1.0, 2.0, 0.5, 1.5, 1.0, 2.0, 0.5, 1.5 };
    const eps: f32 = 1e-6;

    // Reference: separate add then rmsNorm
    const elementwise_kernel = @import("elementwise.zig");
    elementwise_kernel.add(&a1, &b, &a1, 8); // a1 = a1 + b
    var ref_output: [8]f32 = undefined;
    rmsNorm(&a1, &weight, &ref_output, 8, eps);

    // Fused: addRmsNorm does both in one call
    var fused_output: [8]f32 = undefined;
    addRmsNorm(&a2, &b, &weight, &fused_output, 8, eps);

    // Results should match
    for (0..8) |i| try std.testing.expectApproxEqAbs(ref_output[i], fused_output[i], 1e-5);
    // a2 should also be modified (a2 = a2 + b)
    for (0..8) |i| try std.testing.expectApproxEqAbs(a1[i], a2[i], 1e-6);
}

test "addRmsNorm non-aligned size" {
    var a = [_]f32{ 1.0, 2.0, 3.0, 4.0, 5.0 };
    var b = [_]f32{ 1.0, 1.0, 1.0, 1.0, 1.0 };
    var weight = [_]f32{ 1.0, 1.0, 1.0, 1.0, 1.0 };
    var output: [5]f32 = undefined;
    addRmsNorm(&a, &b, &weight, &output, 5, 1e-6);
    // After add: a = [2,3,4,5,6], sum_sq = 4+9+16+25+36 = 90
    // RMS = sqrt(90/5) = sqrt(18)
    const rms = @sqrt(@as(f32, 90.0 / 5.0));
    for (0..5) |i| {
        const expected = @as(f32, @floatFromInt(i + 2)) / rms;
        try std.testing.expectApproxEqAbs(expected, output[i], 1e-4);
    }
}

test "l2Norm produces unit vector" {
    var x = [_]f32{ 3.0, 4.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0 };
    l2Norm(&x, 8, 1e-12);
    // L2 norm of [3,4,0...] = 5, so x[0] = 3/5, x[1] = 4/5
    try std.testing.expectApproxEqAbs(@as(f32, 0.6), x[0], 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, 0.8), x[1], 1e-5);
    for (2..8) |i| try std.testing.expectApproxEqAbs(@as(f32, 0.0), x[i], 1e-5);
    // Verify unit norm
    var ss: f32 = 0;
    for (&x) |v| ss += v * v;
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), ss, 1e-5);
}

test "l2Norm non-aligned size exercises scalar tail" {
    // n=5 (not a multiple of SIMD width) exercises the scalar cleanup path
    var x = [_]f32{ 3.0, 4.0, 0.0, 0.0, 0.0 };
    l2Norm(&x, 5, 1e-12);
    // L2 norm of [3,4,0,0,0] = 5
    try std.testing.expectApproxEqAbs(@as(f32, 0.6), x[0], 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, 0.8), x[1], 1e-5);
    for (2..5) |i| try std.testing.expectApproxEqAbs(@as(f32, 0.0), x[i], 1e-5);
    // Verify unit norm
    var ss: f32 = 0;
    for (x[0..5]) |v| ss += v * v;
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), ss, 1e-5);
}

test "fuzz: all norm functions" {
    try std.testing.fuzz({}, struct {
        fn f(_: void, smith: *std.testing.Smith) !void {
            var input: [32]f32 = undefined;
            var weight: [32]f32 = undefined;
            var output: [32]f32 = undefined;
            for (0..32) |i| {
                input[i] = @as(f32, @floatFromInt(smith.valueWithHash(i8, @truncate(i)))) * 0.1;
                weight[i] = @as(f32, @floatFromInt(smith.valueWithHash(i8, @truncate(i +% 100)))) * 0.01 + 1.0;
            }

            // rmsNorm
            rmsNorm(&input, &weight, &output, 32, 1e-6);

            // addRmsNorm
            var a_buf: [32]f32 = input;
            var b_buf: [32]f32 = undefined;
            for (0..32) |i| {
                b_buf[i] = @as(f32, @floatFromInt(smith.valueWithHash(i8, @truncate(i +% 200)))) * 0.1;
            }
            addRmsNorm(&a_buf, &b_buf, &weight, &output, 32, 1e-6);

            // l2Norm
            var l2_buf: [32]f32 = input;
            l2Norm(&l2_buf, 32, 1e-12);
        }
    }.f, .{});
}

test "norm lanes keep scalar bits at every unroll and tail size" {
    // Each norm kernel accumulates sum-of-squares in four 8-wide partial
    // sums (one per 8 lane group, stepping 32), folds the leftover 8-wide
    // chunks into acc0, reduces acc0+acc1+acc2+acc3 once, then folds the
    // scalar tail. Pin the four functions to a scalar reference built with
    // that association, comparing every lane as integer bits (NaN payload
    // excluded: any NaN equals any NaN; -0 kept distinct). Sizes straddle
    // the 32-wide unroll, the 8-wide remainder and the scalar tail.
    const allocator = std.testing.allocator;
    const dims = [_]usize{ 1, 3, 7, 8, 9, 16, 31, 32, 33, 40, 63, 64, 65, 96, 100 };
    const eps: f32 = 1e-6;
    for (dims) |n| {
        var prng = std.Random.DefaultPrng.init(7717);
        const rand = prng.random();
        const input = try allocator.alloc(f32, n);
        defer allocator.free(input);
        const weight = try allocator.alloc(f32, n);
        defer allocator.free(weight);
        const b = try allocator.alloc(f32, n);
        defer allocator.free(b);
        for (0..n) |i| {
            input[i] = switch (rand.int(u8) % 8) {
                0 => 0.0,
                1 => -0.0,
                else => rand.float(f32) * 6.0 - 3.0,
            };
            weight[i] = rand.float(f32) * 2.0 + 0.25;
            b[i] = rand.float(f32) * 4.0 - 2.0;
        }
        // Scalar sum-of-squares with the kernels' 4-accumulator association
        // over @mulAdd terms, @reduce(.Add) over the lane sums of
        // acc0+acc1+acc2+acc3, then the tail folded in order.
        const sumSq = struct {
            fn f(x: []const f32, nn: usize) f32 {
                var acc: [4]V8 = @splat(v8zero);
                var i: usize = 0;
                while (i + 32 <= nn) : (i += 32) {
                    for (0..4) |k| {
                        const v: V8 = x[i + k * 8 ..][0..8].*;
                        acc[k] = @mulAdd(V8, v, v, acc[k]);
                    }
                }
                while (i + 8 <= nn) : (i += 8) {
                    const v: V8 = x[i..][0..8].*;
                    acc[0] = @mulAdd(V8, v, v, acc[0]);
                }
                var ss = @reduce(.Add, acc[0] + acc[1] + acc[2] + acc[3]);
                while (i < nn) : (i += 1) ss = @mulAdd(f32, x[i], x[i], ss);
                return ss;
            }
        }.f;
        const sameBits = struct {
            fn f(want: f32, got: f32) bool {
                return (std.math.isNan(want) and std.math.isNan(got)) or
                    @as(u32, @bitCast(want)) == @as(u32, @bitCast(got));
            }
        }.f;

        // rmsNorm
        {
            const out = try allocator.alloc(f32, n);
            defer allocator.free(out);
            for (out) |*v| v.* = 777.0;
            rmsNorm(input.ptr, weight.ptr, out.ptr, n, eps);
            const inv: f32 = 1.0 / @sqrt(sumSq(input, n) / @as(f32, @floatFromInt(n)) + eps);
            for (0..n) |i| try std.testing.expect(sameBits(input[i] * inv * weight[i], out[i]));
        }
        // addRmsNorm: a becomes a+b in place, then normalized.
        {
            const a_got = try allocator.alloc(f32, n);
            defer allocator.free(a_got);
            const a_want = try allocator.alloc(f32, n);
            defer allocator.free(a_want);
            const out = try allocator.alloc(f32, n);
            defer allocator.free(out);
            @memcpy(a_got, input);
            for (out) |*v| v.* = 777.0;
            addRmsNorm(a_got.ptr, b.ptr, weight.ptr, out.ptr, n, eps);
            for (0..n) |i| a_want[i] = input[i] + b[i];
            const inv: f32 = 1.0 / @sqrt(sumSq(a_want, n) / @as(f32, @floatFromInt(n)) + eps);
            for (0..n) |i| {
                try std.testing.expect(sameBits(a_want[i], a_got[i]));
                try std.testing.expect(sameBits(a_want[i] * inv * weight[i], out[i]));
            }
        }
        // rmsNormAdd: b += rmsNorm(a, weight)
        {
            const b_got = try allocator.alloc(f32, n);
            defer allocator.free(b_got);
            @memcpy(b_got, b);
            rmsNormAdd(input.ptr, weight.ptr, b_got.ptr, n, eps);
            const inv: f32 = 1.0 / @sqrt(sumSq(input, n) / @as(f32, @floatFromInt(n)) + eps);
            var bi: usize = 0;
            while (bi + 8 <= n) : (bi += 8) {
                const av: V8 = input[bi..][0..8].*;
                const wv: V8 = weight[bi..][0..8].*;
                const bv: V8 = b[bi..][0..8].*;
                const got_v: V8 = b_got[bi..][0..8].*;
                const want_v: V8 = bv + av * wv * @as(V8, @splat(inv));
                var want_arr: [8]f32 = want_v;
                var got_arr: [8]f32 = got_v;
                try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(&want_arr), std.mem.sliceAsBytes(&got_arr));
            }
            while (bi < n) : (bi += 1) {
                var want_b = b[bi];
                want_b += input[bi] * inv * weight[bi];
                try std.testing.expect(sameBits(want_b, b_got[bi]));
            }
        }
        // l2Norm: x /= sqrt(ss + eps), in place.
        {
            const x_got = try allocator.alloc(f32, n);
            defer allocator.free(x_got);
            @memcpy(x_got, input);
            l2Norm(x_got.ptr, n, eps);
            const inv: f32 = 1.0 / @sqrt(sumSq(input, n) + eps);
            const want = try allocator.alloc(f32, n);
            defer allocator.free(want);
            @memcpy(want, input);
            const inv_v: V8 = @splat(inv);
            var i: usize = 0;
            while (i + 8 <= n) : (i += 8) {
                const xv: V8 = want[i..][0..8].*;
                want[i..][0..8].* = xv * inv_v;
            }
            while (i < n) : (i += 1) want[i] *= inv;
            for (want, x_got) |w, g| try std.testing.expect(sameBits(w, g));
        }
    }
}

test "rmsNorm large input exercises 4x unroll" {
    // n=64: exercises the 4x unrolled path (64 / 32 = 2 full iterations)
    var input: [64]f32 = undefined;
    var weight: [64]f32 = undefined;
    var output: [64]f32 = undefined;
    for (0..64) |i| {
        input[i] = @as(f32, @floatFromInt(i + 1)) * 0.1;
        weight[i] = 1.0;
    }
    rmsNorm(&input, &weight, &output, 64, 1e-6);
    // Verify against scalar reference
    var ss: f32 = 0;
    for (0..64) |i| ss += input[i] * input[i];
    const inv = 1.0 / @sqrt(ss / 64.0 + 1e-6);
    for (0..64) |i| {
        try std.testing.expectApproxEqAbs(input[i] * inv, output[i], 1e-4);
    }
}
