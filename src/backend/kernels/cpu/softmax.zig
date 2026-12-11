//! CPU softmax kernel with comptime-parameterized SIMD width.

const math = @import("std").math;

/// Comptime-parameterized softmax over SIMD width.
/// The build can override the width to autotune.
pub fn softmaxSimd(comptime W: comptime_int, data: [*]f32, n: usize) void {
    const VW = @Vector(W, f32);
    // SIMD max reduction
    var max_v: VW = @splat(-math.inf(f32));
    var i: usize = 0;
    while (i + W <= n) : (i += W) {
        max_v = @max(max_v, @as(VW, data[i..][0..W].*));
    }
    var mx = @reduce(.Max, max_v);
    while (i < n) : (i += 1) mx = @max(mx, data[i]);

    // exp(x - max) and SIMD sum
    const mx_v: VW = @splat(mx);
    var sum_v: VW = @splat(@as(f32, 0.0));
    i = 0;
    while (i + W <= n) : (i += W) {
        const v = @exp(@as(VW, data[i..][0..W].*) - mx_v);
        data[i..][0..W].* = v;
        sum_v += v;
    }
    var s = @reduce(.Add, sum_v);
    while (i < n) : (i += 1) {
        data[i] = @exp(data[i] - mx);
        s += data[i];
    }

    // Guard: all-negative-infinity inputs (e.g. after grammar masking) produce
    // NaN sums because -inf - (-inf) = NaN → exp(NaN) = NaN. Zero the output
    // so no position receives attention weight.
    if (!math.isFinite(s) or s == 0.0) {
        @memset(data[0..n], 0.0);
        return;
    }

    // SIMD divide
    const inv_s = 1.0 / s;
    const inv_v: VW = @splat(inv_s);
    i = 0;
    while (i + W <= n) : (i += W) {
        data[i..][0..W].* = @as(VW, data[i..][0..W].*) * inv_v;
    }
    while (i < n) : (i += 1) data[i] *= inv_s;
}

const std = @import("std");

test "softmaxSimd lanes keep scalar bits at W=4 and W=8" {
    // softmaxSimd reduces max/sum over W-wide lanes then the tail, expands
    // exp per lane, and scales by 1/sum per lane. Pin W=4 and W=8 to scalar
    // references mirroring that association, every lane as integer bits.
    // Sizes straddle both widths and the short batch; all -inf (guard
    // zeroes) and partial -inf included.
    const allocator = std.testing.allocator;
    const sameBits = struct {
        fn f(want: f32, got: f32) bool {
            return (std.math.isNan(want) and std.math.isNan(got)) or
                @as(u32, @bitCast(want)) == @as(u32, @bitCast(got));
        }
    }.f;
    const Ref = struct {
        fn run(comptime W: comptime_int, base: []const f32, want: []f32) void {
            const VW = @Vector(W, f32);
            @memcpy(want, base);
            var max_v: VW = @splat(-std.math.inf(f32));
            var i: usize = 0;
            while (i + W <= want.len) : (i += W) {
                max_v = @max(max_v, @as(VW, want[i..][0..W].*));
            }
            var mx = @reduce(.Max, max_v);
            while (i < want.len) : (i += 1) mx = @max(mx, want[i]);
            const mx_v: VW = @splat(mx);
            var sum_v: VW = @splat(@as(f32, 0.0));
            i = 0;
            while (i + W <= want.len) : (i += W) {
                const v = @exp(@as(VW, want[i..][0..W].*) - mx_v);
                want[i..][0..W].* = v;
                sum_v += v;
            }
            var sm = @reduce(.Add, sum_v);
            while (i < want.len) : (i += 1) {
                want[i] = @exp(want[i] - mx);
                sm += want[i];
            }
            if (!std.math.isFinite(sm) or sm == 0.0) {
                @memset(want, 0.0);
                return;
            }
            const inv_v: VW = @splat(1.0 / sm);
            i = 0;
            while (i + W <= want.len) : (i += W) {
                want[i..][0..W].* = @as(VW, want[i..][0..W].*) * inv_v;
            }
            while (i < want.len) : (i += 1) want[i] *= 1.0 / sm;
        }
    };
    const dims = [_]usize{ 1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 33 };
    for (dims) |n| {
        var prng = std.Random.DefaultPrng.init(9917);
        const rand = prng.random();
        const base = try allocator.alloc(f32, n);
        defer allocator.free(base);
        for (base) |*x| x.* = rand.float(f32) * 20.0 - 10.0;
        inline for ([_]comptime_int{ 4, 8 }) |W| {
            const got = try allocator.alloc(f32, n);
            defer allocator.free(got);
            @memcpy(got, base);
            softmaxSimd(W, got.ptr, n);
            const want = try allocator.alloc(f32, n);
            defer allocator.free(want);
            Ref.run(W, base, want);
            for (want, got) |w, g| try std.testing.expect(sameBits(w, g));
        }
    }
    // Edge rows: all -inf, partial -inf, -0/+0 mix.
    const neg_inf = -std.math.inf(f32);
    const edges = [_][]const f32{
        &.{ neg_inf, neg_inf, neg_inf, neg_inf, neg_inf, neg_inf, neg_inf, neg_inf, neg_inf },
        &.{ neg_inf, 0.0, neg_inf, 0.0, neg_inf, 0.0, neg_inf, 0.0, neg_inf },
        &.{ -0.0, 0.0, -0.0, 0.0, -0.0 },
    };
    for (edges) |base| {
        inline for ([_]comptime_int{ 4, 8 }) |W| {
            const got = try allocator.alloc(f32, base.len);
            defer allocator.free(got);
            @memcpy(got, base);
            softmaxSimd(W, got.ptr, base.len);
            const want = try allocator.alloc(f32, base.len);
            defer allocator.free(want);
            Ref.run(W, base, want);
            for (want, got) |w, g| try std.testing.expect(sameBits(w, g));
        }
    }
}

test "softmax uniform" {
    // Uniform input → uniform output (1/n each).
    var data = [_]f32{ 1.0, 1.0, 1.0, 1.0 };
    softmaxSimd(4, &data, 4);
    for (&data) |v| try std.testing.expectApproxEqAbs(@as(f32, 0.25), v, 1e-6);
}

test "softmax sums to 1 with correct values" {
    var data = [_]f32{ 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0 };
    softmaxSimd(8, &data, 8);
    var sum: f32 = 0;
    for (&data) |v| sum += v;
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), sum, 1e-5);
    // Verify monotonicity: higher input → higher probability
    for (1..8) |i| try std.testing.expect(data[i] > data[i - 1]);
    // Verify against known softmax([1..8]) values
    // Reference: scipy.special.softmax([1,2,3,4,5,6,7,8])
    // Tolerance 1e-3 accounts for f32 vs f64 precision in exp()
    const expected = [8]f32{ 0.000577, 0.001569, 0.004266, 0.011594, 0.031521, 0.085677, 0.232885, 0.632911 };
    for (0..8) |i| {
        try std.testing.expectApproxEqAbs(expected[i], data[i], 1e-3);
    }
}

test "softmax max element gets highest probability" {
    var data = [_]f32{ 0.0, 10.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0 };
    softmaxSimd(8, &data, 8);
    // Element 1 should dominate, others near zero
    try std.testing.expect(data[1] > 0.99);
    // Verify non-max elements are near zero and equal to each other
    for ([_]usize{ 0, 2, 3, 4, 5, 6, 7 }) |i| {
        try std.testing.expect(data[i] < 0.01);
    }
}

test "softmax non-power-of-2 size exercises scalar tail" {
    // n=5 with W=4 exercises the scalar cleanup path (5 % 4 = 1 element handled by scalar tail)
    var data = [_]f32{ 1.0, 2.0, 3.0, 4.0, 5.0 };
    softmaxSimd(4, &data, 5);
    // Sum must equal 1.0
    var sum: f32 = 0;
    for (0..5) |i| sum += data[i];
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), sum, 1e-5);
    // Monotonicity
    for (1..5) |i| try std.testing.expect(data[i] > data[i - 1]);
    // Verify largest element: softmax([1..5])[4] ≈ 0.6364
    try std.testing.expectApproxEqAbs(@as(f32, 0.6364), data[4], 1e-3);
}

test "softmax negative values" {
    var data = [_]f32{ -3.0, -2.0, -1.0, 0.0 };
    softmaxSimd(4, &data, 4);
    var sum: f32 = 0;
    for (0..4) |i| sum += data[i];
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), sum, 1e-5);
    // Should still be monotonically increasing
    for (1..4) |i| try std.testing.expect(data[i] > data[i - 1]);
}

test "softmax numerical stability with large differences" {
    // Large spread: exp(1000) would overflow without max-subtraction.
    // A correct implementation subtracts the max before exponentiating.
    var data = [_]f32{ 0.0, 0.0, 0.0, 1000.0 };
    softmaxSimd(4, &data, 4);
    // Must not produce NaN or Inf
    for (0..4) |i| {
        try std.testing.expect(!std.math.isNan(data[i]));
        try std.testing.expect(!std.math.isInf(data[i]));
    }
    // Dominant element should be ~1.0, rest ~0.0
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), data[3], 1e-6);
    for (0..3) |i| try std.testing.expectApproxEqAbs(@as(f32, 0.0), data[i], 1e-6);
    // Sum must still be 1.0
    var sum: f32 = 0;
    for (0..4) |i| sum += data[i];
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), sum, 1e-5);
}

test "softmax single element" {
    var data = [_]f32{42.0};
    softmaxSimd(4, &data, 1);
    // softmax of a single element is always 1.0
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), data[0], 1e-6);
}

test "softmax all-negative underflow stability" {
    // All large negative values: exp(-500) underflows to 0 without max-subtraction.
    // With correct max-subtraction, softmax should still sum to 1.0.
    var data = [_]f32{ -500.0, -501.0, -502.0, -503.0 };
    softmaxSimd(4, &data, 4);
    // Must not produce NaN or Inf
    for (0..4) |i| {
        try std.testing.expect(!std.math.isNan(data[i]));
        try std.testing.expect(!std.math.isInf(data[i]));
    }
    // Sum must still be 1.0
    var sum: f32 = 0;
    for (0..4) |i| sum += data[i];
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), sum, 1e-5);
    // Monotonicity: -500 > -501 > -502 > -503 after max subtraction
    for (1..4) |i| try std.testing.expect(data[i] < data[i - 1]);
}

test "softmax all zeros produces uniform distribution" {
    var data = [_]f32{ 0.0, 0.0, 0.0, 0.0 };
    softmaxSimd(4, &data, 4);
    for (&data) |v| try std.testing.expectApproxEqAbs(@as(f32, 0.25), v, 1e-6);
}

test "softmax two elements verifies exact ratio" {
    // softmax([a, b]) = [1/(1+exp(b-a)), exp(b-a)/(1+exp(b-a))]
    // For [0, ln(2)]: ratio p1/p0 = exp(ln(2)) = 2, so p0 = 1/3, p1 = 2/3.
    var data = [_]f32{ 0.0, @log(@as(f32, 2.0)) };
    softmaxSimd(4, &data, 2);
    try std.testing.expectApproxEqAbs(@as(f32, 1.0 / 3.0), data[0], 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, 2.0 / 3.0), data[1], 1e-5);
}

test "softmax all-negative-infinity produces zeros" {
    // After grammar masking every logit may be -inf. Must not produce NaN.
    const neg_inf = -math.inf(f32);
    var data = [_]f32{ neg_inf, neg_inf, neg_inf, neg_inf };
    softmaxSimd(4, &data, 4);
    for (0..4) |i| {
        try std.testing.expect(!std.math.isNan(data[i]));
        try std.testing.expectApproxEqAbs(@as(f32, 0.0), data[i], 1e-6);
    }
}

test "softmax partial-negative-infinity keeps valid distribution" {
    // Mix of -inf and finite: only finite entries share the probability mass.
    const neg_inf = -math.inf(f32);
    var data = [_]f32{ neg_inf, 0.0, neg_inf, 0.0 };
    softmaxSimd(4, &data, 4);
    var sum: f32 = 0;
    for (0..4) |i| {
        try std.testing.expect(!std.math.isNan(data[i]));
        sum += data[i];
    }
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), sum, 1e-5);
    // -inf entries should be 0, finite entries should share equally
    try std.testing.expectApproxEqAbs(@as(f32, 0.0), data[0], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 0.5), data[1], 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, 0.0), data[2], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 0.5), data[3], 1e-5);
}

test "fuzz: all softmax functions" {
    try std.testing.fuzz({}, struct {
        fn f(_: void, smith: *std.testing.Smith) !void {
            // softmaxSimd, the only pub function
            const len = smith.valueWithHash(u4, 0) | 1; // 1..15, never 0
            var buf: [16]f32 = undefined;
            for (0..len) |i| {
                const bits = smith.valueWithHash(u32, @truncate(i));
                buf[i] = @bitCast(bits);
                // Clamp to finite range to avoid NaN/Inf inputs poisoning the test
                if (!std.math.isFinite(buf[i])) buf[i] = 0.0;
            }
            softmaxSimd(4, &buf, len);
            // Invariant: all outputs finite
            var sum: f32 = 0;
            for (0..len) |i| {
                if (!std.math.isFinite(buf[i])) return error.TestUnexpectedResult;
                sum += buf[i];
            }
            // Invariant: outputs sum to ~1.0
            try std.testing.expectApproxEqAbs(@as(f32, 1.0), sum, 1e-4);
        }
    }.f, .{});
}
