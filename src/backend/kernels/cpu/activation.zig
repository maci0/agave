//! CPU activation function kernels: SiLU, SiLU+mul, GELU.

const V8 = @Vector(8, f32);
const math_ops = @import("../../../ops/math.zig");

const sqrt_2_over_pi = math_ops.sqrt_2_over_pi;
const gelu_coeff = math_ops.gelu_coeff;
const gelu_clamp_hi = math_ops.gelu_clamp_hi;
const gelu_clamp_lo = math_ops.gelu_clamp_lo;

/// Applies SiLU (Swish) activation: x * sigmoid(x).
/// Dual-vector processing hides exp() latency (~4-7 cycles) by overlapping two independent chains.
pub fn silu(input: [*]const f32, output: [*]f32, n: usize) void {
    const one: V8 = @splat(1.0);
    const neg: V8 = @splat(-1.0);
    var i: usize = 0;
    while (i + 16 <= n) : (i += 16) {
        const x0: V8 = input[i..][0..8].*;
        const x1: V8 = input[i + 8 ..][0..8].*;
        output[i..][0..8].* = x0 / (one + @exp(neg * x0));
        output[i + 8 ..][0..8].* = x1 / (one + @exp(neg * x1));
    }
    while (i + 8 <= n) : (i += 8) {
        const x: V8 = input[i..][0..8].*;
        output[i..][0..8].* = x / (one + @exp(neg * x));
    }
    while (i < n) : (i += 1) {
        const x = input[i];
        output[i] = x / (1.0 + @exp(-x));
    }
}

/// Fused clamped SiLU + multiply: out[i] = silu(clamp(gate[i], -10, 10)) * clamp(up[i], -10, 10).
/// Same bound as the GELU argument clamp; dual-vector SIMD.
pub fn clampedSiluMul(gate: [*]const f32, up: [*]const f32, out: [*]f32, n: usize) void {
    const one: V8 = @splat(1.0);
    const neg: V8 = @splat(-1.0);
    const hi: V8 = @splat(gelu_clamp_hi);
    const lo: V8 = @splat(gelu_clamp_lo);
    var i: usize = 0;
    while (i + 16 <= n) : (i += 16) {
        const ga: V8 = @min(hi, @max(lo, @as(V8, gate[i..][0..8].*)));
        const ua: V8 = @min(hi, @max(lo, @as(V8, up[i..][0..8].*)));
        const gb: V8 = @min(hi, @max(lo, @as(V8, gate[i + 8 ..][0..8].*)));
        const ub: V8 = @min(hi, @max(lo, @as(V8, up[i + 8 ..][0..8].*)));
        out[i..][0..8].* = (ga / (one + @exp(neg * ga))) * ua;
        out[i + 8 ..][0..8].* = (gb / (one + @exp(neg * gb))) * ub;
    }
    while (i + 8 <= n) : (i += 8) {
        const gv: V8 = @min(hi, @max(lo, @as(V8, gate[i..][0..8].*)));
        const uv: V8 = @min(hi, @max(lo, @as(V8, up[i..][0..8].*)));
        out[i..][0..8].* = (gv / (one + @exp(neg * gv))) * uv;
    }
    while (i < n) : (i += 1) {
        const g = @min(gelu_clamp_hi, @max(gelu_clamp_lo, gate[i]));
        const u = @min(gelu_clamp_hi, @max(gelu_clamp_lo, up[i]));
        out[i] = (g / (1.0 + @exp(-g))) * u;
    }
}

/// Fused SiLU + multiply: out[i] = silu(a[i]) * b[i].
/// Dual-vector processing hides exp() latency by overlapping two independent chains.
pub fn siluMul(a: [*]const f32, b: [*]const f32, out: [*]f32, n: usize) void {
    var i: usize = 0;
    const one: V8 = @splat(1.0);
    const neg: V8 = @splat(-1.0);
    while (i + 16 <= n) : (i += 16) {
        const x0: V8 = a[i..][0..8].*;
        const y0: V8 = b[i..][0..8].*;
        const x1: V8 = a[i + 8 ..][0..8].*;
        const y1: V8 = b[i + 8 ..][0..8].*;
        out[i..][0..8].* = (x0 / (one + @exp(neg * x0))) * y0;
        out[i + 8 ..][0..8].* = (x1 / (one + @exp(neg * x1))) * y1;
    }
    while (i + 8 <= n) : (i += 8) {
        const x: V8 = a[i..][0..8].*;
        const y: V8 = b[i..][0..8].*;
        out[i..][0..8].* = (x / (one + @exp(neg * x))) * y;
    }
    while (i < n) : (i += 1) {
        const x = a[i];
        out[i] = (x / (1.0 + @exp(-x))) * b[i];
    }
}

/// Applies GELU activation: 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715*x^3))).
/// If input != output, copies input to output first (underlying impl is in-place).
pub fn gelu(input: [*]const f32, output: [*]f32, n: usize) void {
    // applyGelu is in-place, copy first if input and output differ
    if (input != output) @memcpy(output[0..n], input[0..n]);
    math_ops.applyGelu(output[0..n]);
}

const exp_log2e: f32 = 1.4426950408889634;
const exp_ln2_hi: f32 = 0.693145751953125;
const exp_ln2_lo: f32 = 1.428606765330187e-6;
const exp_clamp_lo: f32 = -87.336544;
const exp_clamp_hi: f32 = 88.722839;
const exp_c6: f32 = 1.0 / 720.0;
const exp_c5: f32 = 1.0 / 120.0;
const exp_c4: f32 = 1.0 / 24.0;
const exp_c3: f32 = 1.0 / 6.0;
const exp_c2: f32 = 0.5;
const V8i32 = @Vector(8, i32);
const V8u32 = @Vector(8, u32);

/// Fast SIMD exp(x) via Cody-Waite range reduction, deg-6 Horner, and ldexp bitcast.
/// Clamps underflow to 0, overflow to +inf, and passes NaN through.
inline fn fastExpV8(x_in: V8) V8 {
    const lo_v: V8 = @splat(-87.0);
    const hi_v: V8 = @splat(88.0);
    const x = @min(hi_v, @max(lo_v, x_in));
    const k = @round(x * @as(V8, @splat(exp_log2e)));
    const r = @mulAdd(V8, -k, @as(V8, @splat(exp_ln2_lo)), @mulAdd(V8, -k, @as(V8, @splat(exp_ln2_hi)), x));
    var p: V8 = @mulAdd(V8, @as(V8, @splat(exp_c6)), r, @as(V8, @splat(exp_c5)));
    p = @mulAdd(V8, p, r, @as(V8, @splat(exp_c4)));
    p = @mulAdd(V8, p, r, @as(V8, @splat(exp_c3)));
    p = @mulAdd(V8, p, r, @as(V8, @splat(exp_c2)));
    p = @mulAdd(V8, p, r, @as(V8, @splat(1.0)));
    p = @mulAdd(V8, p, r, @as(V8, @splat(1.0)));
    const ki: V8i32 = @intFromFloat(k);
    const exp_bits: V8u32 = @as(V8u32, @intCast(ki + @as(V8i32, @splat(127)))) << @splat(23);
    const res = p * @as(V8, @bitCast(exp_bits));
    const under = @select(f32, x_in < @as(V8, @splat(exp_clamp_lo)), @as(V8, @splat(0.0)), res);
    const over = @select(f32, x_in > @as(V8, @splat(exp_clamp_hi)), @as(V8, @splat(std.math.inf(f32))), under);
    return @select(f32, x_in != x_in, x_in, over);
}

/// Scalar counterpart to `fastExpV8` for non-aligned tails.
inline fn fastExp(x_in: f32) f32 {
    if (x_in != x_in) return x_in;
    if (x_in < exp_clamp_lo) return 0.0;
    if (x_in > exp_clamp_hi) return std.math.inf(f32);
    const x = @min(@as(f32, 88.0), @max(@as(f32, -87.0), x_in));
    const k = @round(x * exp_log2e);
    const r = @mulAdd(f32, -k, exp_ln2_lo, @mulAdd(f32, -k, exp_ln2_hi, x));
    var p = @mulAdd(f32, exp_c6, r, exp_c5);
    p = @mulAdd(f32, p, r, exp_c4);
    p = @mulAdd(f32, p, r, exp_c3);
    p = @mulAdd(f32, p, r, exp_c2);
    p = @mulAdd(f32, p, r, 1.0);
    p = @mulAdd(f32, p, r, 1.0);
    const ki: i32 = @intFromFloat(k);
    const exp_bits: u32 = @as(u32, @intCast(ki + 127)) << 23;
    return p * @as(f32, @bitCast(exp_bits));
}

/// Fused GELU + multiply: out[i] = gelu(a[i]) * b[i].
/// Single-pass SIMD avoids a second cache traversal compared to gelu() + mul().
/// Uses fastExpV8 and the simplified `x - x / (e2t + 1)` tanh form matching math.zig.
pub fn geluMul(a: [*]const f32, b: [*]const f32, out: [*]f32, n: usize) void {
    const one: V8 = @splat(1.0);
    const two: V8 = @splat(2.0);
    const coeff_v: V8 = @splat(gelu_coeff);
    const sqrt_v: V8 = @splat(sqrt_2_over_pi);
    const clamp_hi: V8 = @splat(gelu_clamp_hi);
    const clamp_lo: V8 = @splat(gelu_clamp_lo);

    var i: usize = 0;
    while (i + 16 <= n) : (i += 16) {
        const x0: V8 = a[i..][0..8].*;
        const y0: V8 = b[i..][0..8].*;
        const x1: V8 = a[i + 8 ..][0..8].*;
        const y1: V8 = b[i + 8 ..][0..8].*;
        const inner0 = @mulAdd(V8, coeff_v, x0 * x0 * x0, x0);
        const inner1 = @mulAdd(V8, coeff_v, x1 * x1 * x1, x1);
        const t0 = @min(clamp_hi, @max(clamp_lo, sqrt_v * inner0));
        const t1 = @min(clamp_hi, @max(clamp_lo, sqrt_v * inner1));
        const e2t0 = fastExpV8(two * t0);
        const e2t1 = fastExpV8(two * t1);
        out[i..][0..8].* = (x0 - x0 / (e2t0 + one)) * y0;
        out[i + 8 ..][0..8].* = (x1 - x1 / (e2t1 + one)) * y1;
    }
    while (i + 8 <= n) : (i += 8) {
        const x: V8 = a[i..][0..8].*;
        const y: V8 = b[i..][0..8].*;
        const inner = @mulAdd(V8, coeff_v, x * x * x, x);
        const t = @min(clamp_hi, @max(clamp_lo, sqrt_v * inner));
        const e2t = fastExpV8(two * t);
        out[i..][0..8].* = (x - x / (e2t + one)) * y;
    }
    // Scalar tail
    while (i < n) : (i += 1) {
        const x = a[i];
        const inner = @mulAdd(f32, gelu_coeff, x * x * x, x);
        const t = @min(gelu_clamp_hi, @max(gelu_clamp_lo, sqrt_2_over_pi * inner));
        const e2t = fastExp(2.0 * t);
        out[i] = (x - x / (e2t + 1.0)) * b[i];
    }
}

const std = @import("std");

test "silu zero is zero" {
    var input = [_]f32{0.0};
    var output: [1]f32 = undefined;
    silu(&input, &output, 1);
    try std.testing.expectApproxEqAbs(@as(f32, 0.0), output[0], 1e-6);
}

test "silu positive" {
    var input = [_]f32{ 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0 };
    var output: [8]f32 = undefined;
    silu(&input, &output, 8);
    // silu(x) = x * sigmoid(x) = x / (1 + exp(-x))
    try std.testing.expectApproxEqAbs(@as(f32, 0.7311), output[0], 0.001);
    // Verify all outputs are positive and increasing (silu is monotonic for x > 0)
    for (1..8) |i| try std.testing.expect(output[i] > output[i - 1]);
    // silu(2) ≈ 1.762
    try std.testing.expectApproxEqAbs(@as(f32, 1.762), output[1], 0.001);
}

test "silu negative" {
    var input = [_]f32{ -1.0, -2.0, -3.0, -4.0, -5.0, -6.0, -7.0, -8.0 };
    var output: [8]f32 = undefined;
    silu(&input, &output, 8);
    // silu(-1) ≈ -0.269
    try std.testing.expectApproxEqAbs(@as(f32, -0.269), output[0], 0.001);
    // All negative outputs
    for (0..8) |i| try std.testing.expect(output[i] < 0);
}

test "siluMul" {
    var a = [_]f32{ 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0 };
    var b = [_]f32{ 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0 };
    var out: [8]f32 = undefined;
    siluMul(&a, &b, &out, 8);
    // siluMul(x, 2) = silu(x) * 2
    try std.testing.expectApproxEqAbs(@as(f32, 1.4621), out[0], 0.001);
    try std.testing.expectApproxEqAbs(@as(f32, 3.524), out[1], 0.001);
    // Verify relationship: siluMul(x, b) = silu(x) * b
    var silu_only: [8]f32 = undefined;
    silu(&a, &silu_only, 8);
    for (0..8) |i| try std.testing.expectApproxEqAbs(silu_only[i] * 2.0, out[i], 1e-5);
}

test "gelu" {
    var input = [_]f32{ 0.0, 1.0, -1.0, 2.0, -2.0, 0.5, -0.5, 3.0 };
    var output: [8]f32 = undefined;
    gelu(&input, &output, 8);
    // GELU(0) = 0
    try std.testing.expectApproxEqAbs(@as(f32, 0.0), output[0], 0.001);
    // GELU(1) ≈ 0.841
    try std.testing.expectApproxEqAbs(@as(f32, 0.841), output[1], 0.001);
    // GELU(-1) ≈ -0.159
    try std.testing.expectApproxEqAbs(@as(f32, -0.159), output[2], 0.001);
    // GELU(2) ≈ 1.955
    try std.testing.expectApproxEqAbs(@as(f32, 1.955), output[3], 0.001);
}

test "silu non-aligned size exercises scalar tail" {
    // n=3 (not a multiple of 8) exercises the scalar cleanup loop
    var input = [_]f32{ 0.0, 1.0, -1.0 };
    var output: [3]f32 = undefined;
    silu(&input, &output, 3);
    try std.testing.expectApproxEqAbs(@as(f32, 0.0), output[0], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 0.7311), output[1], 0.001);
    try std.testing.expectApproxEqAbs(@as(f32, -0.2689), output[2], 0.001);
}

test "clampedSiluMul matches scalar reference" {
    // 17 elements: exercises 16-wide, 8-wide, and scalar tail paths.
    var gate: [17]f32 = undefined;
    var up: [17]f32 = undefined;
    var got: [17]f32 = undefined;
    var ref: [17]f32 = undefined;
    for (0..17) |i| {
        gate[i] = @as(f32, @floatFromInt(@as(i32, @intCast(i)) - 8)); // -8..8
        up[i] = @as(f32, @floatFromInt(@as(i32, @intCast(i)) - 4)) * 0.5; // -2..4
    }
    clampedSiluMul(&gate, &up, &got, 17);
    for (0..17) |i| {
        const g = @min(@as(f32, 10.0), @max(@as(f32, -10.0), gate[i]));
        const u = @min(@as(f32, 10.0), @max(@as(f32, -10.0), up[i]));
        ref[i] = (g / (1.0 + @exp(-g))) * u;
        try std.testing.expectApproxEqAbs(ref[i], got[i], 1e-5);
    }
}

test "clampedSiluMul clamps inputs" {
    // Values outside [-10, 10] must be clamped before sigmoid.
    var gate = [_]f32{ 100.0, -100.0, 0.0, 5.0, -5.0, 50.0, -50.0, 0.5 };
    var up = [_]f32{ 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0 };
    var got: [8]f32 = undefined;
    clampedSiluMul(&gate, &up, &got, 8);
    // gate clamped to 10 → silu(10) = 10 / (1 + exp(-10)), not sigmoid(10)
    const silu_10 = @as(f32, 10.0) / (1.0 + @exp(@as(f32, -10.0)));
    try std.testing.expectApproxEqAbs(silu_10, got[0], 1e-5);
    // gate clamped to -10 → silu(-10) ≈ -4.54e-5
    try std.testing.expect(got[1] < 0.0 and got[1] > -1e-3);
    // gate=0 → silu(0)=0
    try std.testing.expectApproxEqAbs(@as(f32, 0.0), got[2], 1e-6);
}

test "siluMul non-aligned size" {
    var a = [_]f32{ 1.0, 2.0, -1.0, 0.5, 3.0 };
    var b = [_]f32{ 2.0, 0.5, 1.0, 3.0, -1.0 };
    var out: [5]f32 = undefined;
    siluMul(&a, &b, &out, 5);
    // Verify against reference: siluMul(x,y) = silu(x) * y
    var silu_ref: [5]f32 = undefined;
    silu(&a, &silu_ref, 5);
    for (0..5) |i| try std.testing.expectApproxEqAbs(silu_ref[i] * b[i], out[i], 1e-5);
}

test "geluMul fused kernel matches gelu then mul" {
    // Verify the fused geluMul() kernel produces the same result as separate gelu() + mul().
    var a = [_]f32{ 1.0, 2.0, -1.0, 0.5, -2.0, 3.0, 0.0, -0.5 };
    var b = [_]f32{ 2.0, 0.5, 1.0, 3.0, -1.0, 2.0, 5.0, 0.1 };
    var fused_out: [8]f32 = undefined;
    geluMul(&a, &b, &fused_out, 8);
    // Compute reference via separate gelu() + mul()
    var ref_out: [8]f32 = undefined;
    gelu(&a, &ref_out, 8);
    const elementwise_kernel = @import("elementwise.zig");
    elementwise_kernel.mul(&ref_out, &b, &ref_out, 8);
    for (0..8) |i| try std.testing.expectApproxEqAbs(ref_out[i], fused_out[i], 1e-5);
}

test "gelu known values" {
    var a = [_]f32{ 0.0, 1.0, -1.0, 2.0, -2.0, 0.5, -0.5, 3.0 };
    gelu(&a, &a, 8);
    // Reference: torch.nn.functional.gelu(tensor)
    const expected = [_]f32{ 0.0, 0.8412, -0.1588, 1.9545, -0.0455, 0.3457, -0.1543, 2.9960 };
    for (0..8) |i| try std.testing.expectApproxEqAbs(expected[i], a[i], 0.001);
}

test "geluMul non-aligned size exercises scalar tail" {
    // n=5: exercises scalar tail path in fused geluMul (no 8-wide SIMD)
    var a = [_]f32{ 1.0, 2.0, -1.0, 0.5, 3.0 };
    var b = [_]f32{ 2.0, 0.5, 1.0, 3.0, -1.0 };
    var fused_out: [5]f32 = undefined;
    geluMul(&a, &b, &fused_out, 5);
    // Cross-reference against separate gelu() + mul()
    var ref_out: [5]f32 = undefined;
    gelu(&a, &ref_out, 5);
    const elementwise_kernel = @import("elementwise.zig");
    elementwise_kernel.mul(&ref_out, &b, &ref_out, 5);
    for (0..5) |i| try std.testing.expectApproxEqAbs(ref_out[i], fused_out[i], 1e-5);
}

/// Bit-equality with NaN canonicalized and signed zero distinguished.
fn expectBitsEq(want: f32, got: f32) !void {
    if (std.math.isNan(want) and std.math.isNan(got)) return;
    try std.testing.expectEqual(@as(u32, @bitCast(want)), @as(u32, @bitCast(got)));
}

test "silu/siluMul lanes bit-exact vs scalar reference" {
    // n=19: 16-wide dual-vector block, 8-wide block, scalar tail.
    // Edges: signed zeros, infinities, NaN, clamp-free extremes.
    const inf = std.math.inf(f32);
    const xs = [_]f32{
        0.0,               -0.0,  1.0,    -1.0,         10.0,
        -10.0,             100.0, -100.0, inf,          -inf,
        std.math.nan(f32), 1e-30, -1e-30, 3.4028235e38, -3.4028235e38,
        0.5,               -0.5,  88.0,   -88.0,
    };
    const n = xs.len;
    var ys: [19]f32 = undefined;
    for (0..n) |i| ys[i] = @as(f32, @floatFromInt(@as(i32, @intCast(i)) - 9)) * 0.5;

    var got_silu: [19]f32 = undefined;
    silu(&xs, &got_silu, n);
    var got_mul: [19]f32 = undefined;
    siluMul(&xs, &ys, &got_mul, n);

    for (0..n) |i| {
        const x = xs[i];
        const ref = x / (1.0 + @exp(-x));
        try expectBitsEq(ref, got_silu[i]);
        try expectBitsEq(ref * ys[i], got_mul[i]);
    }
}

test "clampedSiluMul lanes bit-exact vs scalar reference on edges" {
    // Same edge inputs as silu, but clamped first; NaN survives clamp
    // via @max/@min propagation and must match scalar @min/@max bits.
    const inf = std.math.inf(f32);
    const gate = [_]f32{
        0.0,    -0.0,  1.0,  -1.0,              100.0,
        -100.0, inf,   -inf, std.math.nan(f32), 10.0,
        -10.0,  0.5,   -0.5, 3.4028235e38,      -3.4028235e38,
        88.0,   -88.0, 2.0,  -2.0,
    };
    const n = gate.len;
    var up: [19]f32 = undefined;
    for (0..n) |i| up[i] = @as(f32, @floatFromInt(@as(i32, @intCast(i)) - 9)) * 0.25;

    var got: [19]f32 = undefined;
    clampedSiluMul(&gate, &up, &got, n);
    for (0..n) |i| {
        const g = @min(gelu_clamp_hi, @max(gelu_clamp_lo, gate[i]));
        const u = @min(gelu_clamp_hi, @max(gelu_clamp_lo, up[i]));
        try expectBitsEq((g / (1.0 + @exp(-g))) * u, got[i]);
    }
}

test "fuzz: all activation functions" {
    const Smith = std.testing.Smith;
    try std.testing.fuzz({}, struct {
        fn f(_: void, smith: *Smith) !void {
            const n: usize = smith.indexWithHash(33, 0);

            var buf_a: [32]f32 = undefined;
            var buf_b: [32]f32 = undefined;
            for (0..n) |i| {
                buf_a[i] = @as(f32, @floatFromInt(smith.valueWithHash(i8, @truncate(i))));
                buf_b[i] = @as(f32, @floatFromInt(smith.valueWithHash(i8, @truncate(i +% 100))));
            }

            var out: [32]f32 = undefined;

            // silu
            silu(&buf_a, &out, n);
            for (0..n) |i| try std.testing.expect(std.math.isFinite(out[i]));

            // siluMul
            siluMul(&buf_a, &buf_b, &out, n);
            for (0..n) |i| try std.testing.expect(std.math.isFinite(out[i]));

            // gelu
            var gelu_in: [32]f32 = undefined;
            @memcpy(gelu_in[0..n], buf_a[0..n]);
            gelu(&gelu_in, &out, n);
            for (0..n) |i| try std.testing.expect(std.math.isFinite(out[i]));

            // geluMul
            geluMul(&buf_a, &buf_b, &out, n);
            for (0..n) |i| try std.testing.expect(std.math.isFinite(out[i]));
        }
    }.f, .{});
}
