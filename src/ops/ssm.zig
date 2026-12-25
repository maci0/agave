//! SSM (State Space Model) utility kernels.
//! Provides shared causal conv1d with SiLU activation and ring-buffer state, used by
//! Qwen3.5 (DeltaNet) across CPU and GPU backends.

const std = @import("std");
const math_ops = @import("math.zig");

const silu = math_ops.silu;

/// Causal 1D convolution with SiLU activation and ring-buffer state.
/// Dispatches to a comptime-unrolled inner loop for common d_conv values (2-8),
/// which fully unrolls the history accumulation and ring-buffer shift.
///
/// The ring buffer holds the (d_conv-1) most recent input vectors. On each call,
/// history is shifted forward, the current input is appended, and the output is
/// computed from [history, current_input] via convolution weights + SiLU.
///
/// Parameters:
///   - conv_out: Output buffer [conv_ch]. Receives SiLU(conv(state, input)).
///   - conv_state: Ring buffer [(d_conv-1) * conv_ch], row-major. Updated in-place.
///   - conv_in: Current input vector [conv_ch].
///   - conv_w: Convolution weights [conv_ch * d_conv], row-major
///             (each channel contiguous: conv_w[ch * d_conv + k]).
///   - conv_b: Optional bias vector [conv_ch]. Pass null for no bias.
///   - conv_ch: Number of channels.
///   - d_conv: Convolution kernel width (typically 4).
pub fn causalConv1dSilu(
    conv_out: [*]f32,
    conv_state: [*]f32,
    conv_in: [*]const f32,
    conv_w: [*]const f32,
    conv_b: ?[*]const f32,
    conv_ch: usize,
    d_conv: usize,
) void {
    switch (d_conv) {
        inline 2, 3, 4, 5, 6, 7, 8 => |comptime_d| conv1dImpl(comptime_d, conv_out, conv_state, conv_in, conv_w, conv_b, conv_ch, d_conv),
        else => conv1dImpl(null, conv_out, conv_state, conv_in, conv_w, conv_b, conv_ch, d_conv),
    }
}

/// Unified conv1d implementation. When `D` is non-null (comptime-known d_conv),
/// history loop and ring-buffer shift are fully unrolled. Otherwise uses runtime `d_conv`.
fn conv1dImpl(
    comptime D: ?comptime_int,
    conv_out: [*]f32,
    conv_state: [*]f32,
    conv_in: [*]const f32,
    conv_w: [*]const f32,
    conv_b: ?[*]const f32,
    conv_ch: usize,
    d_conv: usize,
) void {
    const d = D orelse d_conv;
    std.debug.assert(d >= 2);
    std.debug.assert(conv_ch > 0);
    const hist = d - 1;
    // Every index below is under conv_ch * d (weights) or hist * conv_ch
    // (state), so one check here covers the plain arithmetic in the loops.
    _ = std.math.mul(usize, conv_ch, d) catch @panic("conv1d size overflow");
    const V8 = @Vector(8, f32);
    const one_v: V8 = @splat(1.0);
    var ch: usize = 0;
    while (ch + 8 <= conv_ch) : (ch += 8) {
        var sum: V8 = if (conv_b) |b| b[ch..][0..8].* else @splat(0.0);
        if (D) |dd| {
            inline for (0..dd - 1) |k| {
                const s_v: V8 = conv_state[k * conv_ch + ch ..][0..8].*;
                var w_v: V8 = undefined;
                inline for (0..8) |lane| w_v[lane] = conv_w[(ch + lane) * d + k];
                sum = @mulAdd(V8, s_v, w_v, sum);
            }
        } else {
            for (0..hist) |k| {
                const s_v: V8 = conv_state[k * conv_ch + ch ..][0..8].*;
                var w_v: V8 = undefined;
                inline for (0..8) |lane| w_v[lane] = conv_w[(ch + lane) * d + k];
                sum = @mulAdd(V8, s_v, w_v, sum);
            }
        }
        const in_v: V8 = conv_in[ch..][0..8].*;
        var w_last: V8 = undefined;
        inline for (0..8) |lane| w_last[lane] = conv_w[(ch + lane) * d + hist];
        sum = @mulAdd(V8, in_v, w_last, sum);
        conv_out[ch..][0..8].* = sum * (one_v / (one_v + @exp(-sum)));
    }
    while (ch < conv_ch) : (ch += 1) {
        var sum: f32 = if (conv_b) |b| b[ch] else 0.0;
        const w_row = ch * d;
        if (D) |dd| {
            inline for (0..dd - 1) |k| sum += conv_state[k * conv_ch + ch] * conv_w[w_row + k];
        } else {
            for (0..hist) |k| sum += conv_state[k * conv_ch + ch] * conv_w[w_row + k];
        }
        sum += conv_in[ch] * conv_w[w_row + hist];
        conv_out[ch] = silu(sum);
    }
    if (D) |dd| {
        inline for (0..dd - 2) |p| {
            @memcpy(conv_state[p * conv_ch ..][0..conv_ch], conv_state[(p + 1) * conv_ch ..][0..conv_ch]);
        }
    } else {
        for (0..hist - 1) |p| {
            @memcpy(conv_state[p * conv_ch ..][0..conv_ch], conv_state[(p + 1) * conv_ch ..][0..conv_ch]);
        }
    }
    @memcpy(conv_state[(hist - 1) * conv_ch ..][0..conv_ch], conv_in[0..conv_ch]);
}

// ── Tests ─────────────────────────────────────────────────────────

test "causalConv1dSilu basic" {
    // d_conv=2, conv_ch=2: simplest case
    var conv_out = [_]f32{ 0, 0 };
    var conv_state = [_]f32{ 1.0, 2.0 }; // 1 history position × 2 channels
    const conv_in = [_]f32{ 3.0, 4.0 };
    // Weights: ch0=[w0,w1], ch1=[w2,w3]
    const conv_w = [_]f32{ 0.5, 0.5, 0.5, 0.5 };

    causalConv1dSilu(&conv_out, &conv_state, &conv_in, &conv_w, null, 2, 2);

    // ch0: 1.0*0.5 + 3.0*0.5 = 2.0, SiLU(2.0) ≈ 1.7616
    try std.testing.expectApproxEqAbs(@as(f32, 1.7616), conv_out[0], 1e-4);

    // ch1: 2.0*0.5 + 4.0*0.5 = 3.0, SiLU(3.0) ≈ 2.8577
    try std.testing.expectApproxEqAbs(@as(f32, 2.8577), conv_out[1], 1e-4);

    // State should now contain the current input (direct copy, must be exact)
    try std.testing.expectApproxEqAbs(@as(f32, 3.0), conv_state[0], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 4.0), conv_state[1], 1e-6);
}

test "causalConv1dSilu ring buffer evolution" {
    // d_conv=3, conv_ch=1: verify state shifts correctly across 3 calls
    var conv_out = [_]f32{0};
    var conv_state = [_]f32{ 0.0, 0.0 }; // (d_conv-1)=2 history positions × 1 channel
    const conv_w = [_]f32{ 1.0, 1.0, 1.0 }; // all weights 1.0 for easy verification

    // Step 1: input=1.0, state=[0,0] → conv = 0*1 + 0*1 + 1*1 = 1.0
    causalConv1dSilu(&conv_out, &conv_state, &[_]f32{1.0}, &conv_w, null, 1, 3);
    const expected1 = silu(1.0);
    try std.testing.expectApproxEqAbs(expected1, conv_out[0], 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, 0.0), conv_state[0], 1e-6); // after shift: previous state[1] now at [0]
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), conv_state[1], 1e-6); // current input written to tail

    // Step 2: input=2.0, state=[0,1] → conv = 0*1 + 1*1 + 2*1 = 3.0
    causalConv1dSilu(&conv_out, &conv_state, &[_]f32{2.0}, &conv_w, null, 1, 3);
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), conv_state[0], 1e-6); // shifted from [1]
    try std.testing.expectApproxEqAbs(@as(f32, 2.0), conv_state[1], 1e-6); // current input
    const expected2 = silu(3.0);
    try std.testing.expectApproxEqAbs(expected2, conv_out[0], 1e-5);

    // Step 3: input=3.0, state=[1,2] → conv = 1*1 + 2*1 + 3*1 = 6.0
    causalConv1dSilu(&conv_out, &conv_state, &[_]f32{3.0}, &conv_w, null, 1, 3);
    try std.testing.expectApproxEqAbs(@as(f32, 2.0), conv_state[0], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 3.0), conv_state[1], 1e-6);
    const expected3 = silu(6.0);
    try std.testing.expectApproxEqAbs(expected3, conv_out[0], 1e-5);
}

test "causalConv1dSilu varying weights" {
    // Previous ring buffer test uses uniform weights [1,1,1], which doesn't
    // verify that each weight position multiplies the correct history element.
    var conv_out = [_]f32{0};
    var conv_state = [_]f32{ 0.0, 0.0 }; // d_conv=3, so 2 history slots
    const conv_w = [_]f32{ 0.5, 1.0, 2.0 }; // distinct weights per position

    // Step 1: input=1.0, state=[0,0] → conv = 0*0.5 + 0*1.0 + 1*2.0 = 2.0
    causalConv1dSilu(&conv_out, &conv_state, &[_]f32{1.0}, &conv_w, null, 1, 3);
    try std.testing.expectApproxEqAbs(silu(2.0), conv_out[0], 1e-5);

    // Step 2: input=3.0, state=[0,1] → conv = 0*0.5 + 1*1.0 + 3*2.0 = 7.0
    causalConv1dSilu(&conv_out, &conv_state, &[_]f32{3.0}, &conv_w, null, 1, 3);
    try std.testing.expectApproxEqAbs(silu(7.0), conv_out[0], 1e-5);

    // Step 3: input=2.0, state=[1,3] → conv = 1*0.5 + 3*1.0 + 2*2.0 = 7.5
    causalConv1dSilu(&conv_out, &conv_state, &[_]f32{2.0}, &conv_w, null, 1, 3);
    try std.testing.expectApproxEqAbs(silu(7.5), conv_out[0], 1e-5);
}

test "causalConv1dSilu with bias" {
    var conv_out = [_]f32{ 0, 0 };
    var conv_state = [_]f32{ 0, 0 };
    const conv_in = [_]f32{ 1.0, 1.0 };
    const conv_w = [_]f32{ 1.0, 1.0, 1.0, 1.0 };
    const conv_b = [_]f32{ 0.5, -0.5 };

    causalConv1dSilu(&conv_out, &conv_state, &conv_in, &conv_w, &conv_b, 2, 2);

    // ch0: bias(0.5) + 0*1 + 1*1 = 1.5, SiLU(1.5) ≈ 1.2264
    try std.testing.expectApproxEqAbs(@as(f32, 1.2264), conv_out[0], 1e-3);

    // ch1: bias(-0.5) + 0*1 + 1*1 = 0.5, SiLU(0.5) ≈ 0.3112
    try std.testing.expectApproxEqAbs(@as(f32, 0.3112), conv_out[1], 1e-4);
}

test "fuzz: all ssm functions" {
    try std.testing.fuzz({}, struct {
        fn f(_: void, smith: *std.testing.Smith) !void {
            // ── causalConv1dSilu ──
            // Use fixed conv_ch=4, d_conv=4 (3 history slots)
            const conv_ch = 4;
            const d_conv = 4;
            const hist = d_conv - 1;

            var conv_out: [conv_ch]f32 = undefined;
            var conv_state: [hist * conv_ch]f32 = undefined;
            var conv_in: [conv_ch]f32 = undefined;
            var conv_w: [conv_ch * d_conv]f32 = undefined;
            var conv_b: [conv_ch]f32 = undefined;

            for (0..conv_state.len) |i| conv_state[i] = @bitCast(smith.valueWithHash(u32, @intCast(i)));
            for (0..conv_in.len) |i| conv_in[i] = @bitCast(smith.valueWithHash(u32, @as(u32, @intCast(i)) +% 100));
            for (0..conv_w.len) |i| conv_w[i] = @bitCast(smith.valueWithHash(u32, @as(u32, @intCast(i)) +% 200));
            for (0..conv_b.len) |i| conv_b[i] = @bitCast(smith.valueWithHash(u32, @as(u32, @intCast(i)) +% 300));

            // Clamp to finite range to avoid NaN propagation masking bugs
            for (&conv_state) |*v| v.* = clampFinite(v.*);
            for (&conv_in) |*v| v.* = clampFinite(v.*);
            for (&conv_w) |*v| v.* = clampFinite(v.*);
            for (&conv_b) |*v| v.* = clampFinite(v.*);

            // Call with bias
            causalConv1dSilu(&conv_out, &conv_state, &conv_in, &conv_w, &conv_b, conv_ch, d_conv);
            for (conv_out) |v| if (!std.math.isFinite(v)) return error.TestUnexpectedResult;

            // Call without bias (null path)
            causalConv1dSilu(&conv_out, &conv_state, &conv_in, &conv_w, null, conv_ch, d_conv);
            for (conv_out) |v| if (!std.math.isFinite(v)) return error.TestUnexpectedResult;
        }

        /// Clamp to [-1e6, 1e6], replacing non-finite with 0.
        fn clampFinite(v: f32) f32 {
            if (!std.math.isFinite(v)) return 0.0;
            return @max(-1e6, @min(1e6, v));
        }
    }.f, .{});
}
