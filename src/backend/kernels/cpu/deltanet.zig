//! CPU DeltaNet SSM recurrence kernel.

const std = @import("std");

const V8 = @Vector(8, f32);

/// Parameters for DeltaNet SSM recurrence (Qwen3.5 hybrid model).
/// Passed to `Backend.deltaNet()` to keep the function signature manageable.
/// Canonical definition in this kernel; `backend.zig` re-exports it so every
/// backend keeps one spelling without importing the dispatcher downward.
pub const DeltaNetParams = struct {
    conv_ch: u32,
    d_conv: u32,
    d_inner: u32,
    num_k_heads: u32,
    head_k_dim: u32,
    num_v_heads: u32,
    head_v_dim: u32,
    q_scale: f32,
    rms_eps: f32,
    /// True when conv_out split order is K,Q,V (HuggingFace/SafeTensors).
    /// False (default) when split order is Q,K,V (GGUF/llama.cpp convention).
    kqv_order: bool = false,
    /// True when the RMSNormGated output uses sigmoid(z) instead of SiLU(z).
    /// Qwen3.8-Flash-Next (qwen4exp) GDN; Qwen3.5 keeps the default SiLU path.
    out_gate_sigmoid: bool = false,
    /// True when V head `h` reads K/Q head `h % num_k_heads` (ggml broadcast order).
    /// llama.cpp's converter reorders qwen4exp V heads into this tiled order; false
    /// keeps HuggingFace repeat_interleave (`h * num_k_heads / num_v_heads`).
    k_head_tiled: bool = false,
};

/// Maximum number of SSM v-heads supported by DeltaNet stack buffers.
pub const max_deltanet_v_heads: usize = 128;

/// Map a V-head index onto its K/Q head. Grouped (repeat_interleave): Qwen3.8-27B
/// 48 V / 16 K heads → h=0,1,2 → k=0. Tiled: h → h % num_k_heads.
pub fn kHeadFor(h: usize, num_k_heads: usize, num_v_heads: usize, tiled: bool) usize {
    if (num_k_heads == 0 or num_v_heads == 0) return 0;
    return if (tiled) h % num_k_heads else h * num_k_heads / num_v_heads;
}

/// Process a single DeltaNet v-head: recurrence + gated output.
/// Public to enable parallel dispatch across heads from the backend.
pub fn deltaNetHead(h: usize, gate_vals: *const [max_deltanet_v_heads]f32, beta_vals_arr: *const [max_deltanet_v_heads]f32, q_ptr: [*]const f32, k_ptr: [*]const f32, v_ptr: [*]const f32, output: [*]f32, ssm_state: [*]f32, z_buf: [*]const f32, ssm_norm_w: [*]const f32, p: DeltaNetParams) void {
    const head_v_dim: usize = p.head_v_dim;
    const head_k_dim: usize = p.head_k_dim;
    const num_k_heads: usize = p.num_k_heads;
    const num_v_heads: usize = p.num_v_heads;
    const decay = @exp(gate_vals[h]);
    const beta_h = beta_vals_arr[h];
    const kh = kHeadFor(h, num_k_heads, num_v_heads, p.k_head_tiled);
    const s_off = h * head_v_dim * head_k_dim;
    const k_base = kh * head_k_dim;
    const decay_v: V8 = @splat(decay);

    // Precompute dot(K, Q)
    var kq_acc: V8 = @splat(0.0);
    var ki: usize = 0;
    while (ki + 8 <= head_k_dim) : (ki += 8) {
        kq_acc += @as(V8, k_ptr[k_base + ki ..][0..8].*) *
            @as(V8, q_ptr[k_base + ki ..][0..8].*);
    }
    var kq = @reduce(.Add, kq_acc);
    while (ki < head_k_dim) : (ki += 1) kq += k_ptr[k_base + ki] * q_ptr[k_base + ki];

    // Buffer the decayed row on stack for common head_k_dim so each ssm_state
    // row is read once and written once (avoids 2x DRAM writes + store-to-load stall).
    const max_stack_k_dim: usize = 256;
    var s_dec_buf: [max_stack_k_dim]f32 = undefined;
    const use_stack = head_k_dim <= max_stack_k_dim;

    for (0..head_v_dim) |vi| {
        const row_off = s_off + vi * head_k_dim;
        var acc_k: V8 = @splat(0.0);
        var acc_q: V8 = @splat(0.0);
        if (use_stack) {
            ki = 0;
            while (ki + 8 <= head_k_dim) : (ki += 8) {
                const s_old: V8 = ssm_state[row_off + ki ..][0..8].*;
                const s_dec = s_old * decay_v;
                s_dec_buf[ki..][0..8].* = s_dec;
                const k_v: V8 = k_ptr[k_base + ki ..][0..8].*;
                acc_k += s_dec * k_v;
                acc_q += s_dec * @as(V8, q_ptr[k_base + ki ..][0..8].*);
            }
            var sk = @reduce(.Add, acc_k);
            var sq_dec = @reduce(.Add, acc_q);
            while (ki < head_k_dim) : (ki += 1) {
                const s_dec = ssm_state[row_off + ki] * decay;
                s_dec_buf[ki] = s_dec;
                sk += s_dec * k_ptr[k_base + ki];
                sq_dec += s_dec * q_ptr[k_base + ki];
            }
            const delta = beta_h * (v_ptr[h * head_v_dim + vi] - sk);
            output[h * head_v_dim + vi] = (sq_dec + delta * kq) * p.q_scale;
            const delta_v: V8 = @splat(delta);
            ki = 0;
            while (ki + 8 <= head_k_dim) : (ki += 8) {
                const s_dec: V8 = s_dec_buf[ki..][0..8].*;
                const k_v: V8 = k_ptr[k_base + ki ..][0..8].*;
                ssm_state[row_off + ki ..][0..8].* = @mulAdd(V8, k_v, delta_v, s_dec);
            }
            while (ki < head_k_dim) : (ki += 1) {
                ssm_state[row_off + ki] = s_dec_buf[ki] + k_ptr[k_base + ki] * delta;
            }
        } else {
            ki = 0;
            while (ki + 8 <= head_k_dim) : (ki += 8) {
                const s_old: V8 = ssm_state[row_off + ki ..][0..8].*;
                const s_dec = s_old * decay_v;
                ssm_state[row_off + ki ..][0..8].* = s_dec;
                const k_v: V8 = k_ptr[k_base + ki ..][0..8].*;
                acc_k += s_dec * k_v;
                acc_q += s_dec * @as(V8, q_ptr[k_base + ki ..][0..8].*);
            }
            var sk = @reduce(.Add, acc_k);
            var sq_dec = @reduce(.Add, acc_q);
            while (ki < head_k_dim) : (ki += 1) {
                ssm_state[row_off + ki] *= decay;
                sk += ssm_state[row_off + ki] * k_ptr[k_base + ki];
                sq_dec += ssm_state[row_off + ki] * q_ptr[k_base + ki];
            }
            const delta = beta_h * (v_ptr[h * head_v_dim + vi] - sk);
            output[h * head_v_dim + vi] = (sq_dec + delta * kq) * p.q_scale;
            const delta_v: V8 = @splat(delta);
            ki = 0;
            while (ki + 8 <= head_k_dim) : (ki += 8) {
                const s_dec: V8 = ssm_state[row_off + ki ..][0..8].*;
                const k_v: V8 = k_ptr[k_base + ki ..][0..8].*;
                ssm_state[row_off + ki ..][0..8].* = @mulAdd(V8, k_v, delta_v, s_dec);
            }
            while (ki < head_k_dim) : (ki += 1) {
                ssm_state[row_off + ki] += k_ptr[k_base + ki] * delta;
            }
        }
    }

    // Gated output: RMSNorm + SiLU
    const off = h * head_v_dim;
    var acc_sq: V8 = @splat(0.0);
    var vi: usize = 0;
    while (vi + 8 <= head_v_dim) : (vi += 8) {
        const v: V8 = output[off + vi ..][0..8].*;
        acc_sq += v * v;
    }
    var ss = @reduce(.Add, acc_sq);
    while (vi < head_v_dim) : (vi += 1) ss += output[off + vi] * output[off + vi];
    const inv_rms = 1.0 / @sqrt(ss / @as(f32, @floatFromInt(head_v_dim)) + p.rms_eps);
    const inv_v_r: V8 = @splat(inv_rms);
    const one_v: V8 = @splat(1.0);
    const neg_v: V8 = @splat(-1.0);
    vi = 0;
    while (vi + 8 <= head_v_dim) : (vi += 8) {
        const o: V8 = output[off + vi ..][0..8].*;
        const w: V8 = ssm_norm_w[vi..][0..8].*;
        const normed = o * inv_v_r * w;
        const z: V8 = z_buf[off + vi ..][0..8].*;
        const gz: V8 = if (p.out_gate_sigmoid)
            one_v / (one_v + @exp(neg_v * z))
        else
            z / (one_v + @exp(neg_v * z));
        output[off + vi ..][0..8].* = normed * gz;
    }
    while (vi < head_v_dim) : (vi += 1) {
        const normed = output[off + vi] * inv_rms * ssm_norm_w[vi];
        const z = z_buf[off + vi];
        const gz = if (p.out_gate_sigmoid)
            1.0 / (1.0 + @exp(-z))
        else
            z / (1.0 + @exp(-z));
        output[off + vi] = normed * gz;
    }
}

// Tests.

const testing = std.testing;

test "kHeadFor grouped is repeat_interleave, tiled is modulo" {
    // 4 V heads, 2 K heads: grouped 0,0,1,1; tiled 0,1,0,1.
    for ([_]usize{ 0, 0, 1, 1 }, [_]usize{ 0, 1, 0, 1 }, 0..) |g, t, h| {
        try testing.expectEqual(g, kHeadFor(h, 2, 4, false));
        try testing.expectEqual(t, kHeadFor(h, 2, 4, true));
    }
    // Qwen3.8-27B: 48 V / 16 K → groups of 3.
    try testing.expectEqual(@as(usize, 0), kHeadFor(2, 16, 48, false));
    try testing.expectEqual(@as(usize, 1), kHeadFor(3, 16, 48, false));
    try testing.expectEqual(@as(usize, 15), kHeadFor(47, 16, 48, false));
    // Qwen4-35B-A3B GGUF: 32 V / 16 K, tiled.
    try testing.expectEqual(@as(usize, 1), kHeadFor(17, 16, 32, true));
    try testing.expectEqual(@as(usize, 0), kHeadFor(0, 0, 48, true));
}

/// Build a minimal DeltaNetParams for testing with the given dimensions.
fn testParams(num_heads: u32, head_k: u32, head_v: u32) DeltaNetParams {
    return .{
        .conv_ch = 2 * num_heads * head_k + num_heads * head_v,
        .d_conv = 4,
        .d_inner = num_heads * head_v,
        .num_k_heads = num_heads,
        .head_k_dim = head_k,
        .num_v_heads = num_heads,
        .head_v_dim = head_v,
        .q_scale = 1.0,
        .rms_eps = 1e-6,
    };
}

test "deltaNetHead zero state, zero input produces zero output" {
    // With zero Q, K, V, and zero SSM state, output before gating should be zero.
    // The gating applies RMSNorm (0/eps → ~0) * SiLU(z). With z=1 the SiLU is nonzero
    // but normed is ~0, so final output should be ~0.
    const num_heads: u32 = 1;
    const head_k: u32 = 8;
    const head_v: u32 = 8;
    const p = testParams(num_heads, head_k, head_v);

    var q: [head_k]f32 = @splat(0.0);
    var k: [head_k]f32 = @splat(0.0);
    var v: [head_v]f32 = @splat(0.0);
    var output: [head_v]f32 = @splat(999.0);
    var ssm_state: [(head_v * head_k)]f32 = @splat(0.0);
    var z_buf: [head_v]f32 = @splat(1.0); // nonzero gate to avoid 0*0 ambiguity
    var norm_w: [head_v]f32 = @splat(1.0);
    var gate_vals: [max_deltanet_v_heads]f32 = undefined;
    var beta_vals: [max_deltanet_v_heads]f32 = undefined;
    gate_vals[0] = 0.0; // decay = exp(0) = 1
    beta_vals[0] = 0.5;

    deltaNetHead(0, &gate_vals, &beta_vals, &q, &k, &v, &output, &ssm_state, &z_buf, &norm_w, p);

    for (0..head_v) |i| {
        try testing.expectApproxEqAbs(@as(f32, 0.0), output[i], 0.01);
    }
}

test "deltaNetHead identity-like recurrence stores value in state" {
    // Set up: Q=K=unit vector along dim 0 (normalized), V=[1,0,...], beta=1, decay=1.
    // With zero initial state: sk=0, delta = beta*(v-0) = v, output = (0 + delta*kq) * q_scale.
    // kq = dot(K,Q) = 1.0, so output[0] = 1.0 * 1.0 = 1.0 before gating.
    // After gating with z=large (SiLU≈z) and norm_w=1: output ≈ normed * z.
    const num_heads: u32 = 1;
    const head_k: u32 = 8;
    const head_v: u32 = 8;
    const p = testParams(num_heads, head_k, head_v);

    // Q and K are unit vectors along dim 0
    var q: [head_k]f32 = @splat(0.0);
    var k: [head_k]f32 = @splat(0.0);
    q[0] = 1.0;
    k[0] = 1.0;

    var v: [head_v]f32 = @splat(0.0);
    v[0] = 1.0;

    var output: [head_v]f32 = @splat(0.0);
    var ssm_state: [(head_v * head_k)]f32 = @splat(0.0);
    // Use z=10 so SiLU(z)≈z and gating doesn't squash much.
    var z_buf: [head_v]f32 = @splat(10.0);
    var norm_w: [head_v]f32 = @splat(1.0);
    var gate_vals: [max_deltanet_v_heads]f32 = undefined;
    var beta_vals: [max_deltanet_v_heads]f32 = undefined;
    gate_vals[0] = 0.0; // decay = exp(0) = 1
    beta_vals[0] = 1.0; // full beta

    deltaNetHead(0, &gate_vals, &beta_vals, &q, &k, &v, &output, &ssm_state, &z_buf, &norm_w, p);

    // After recurrence: output[0] before gating = (0 + 1.0*1.0) * 1.0 = 1.0.
    // RMSNorm: rms = sqrt(1.0/8 + eps) ≈ 0.3536 → inv ≈ 2.828. normed[0] = 1.0*2.828*1.0 = 2.828.
    // SiLU(10) ≈ 10.0 (saturated). Final ≈ 2.828 * 10.0 = 28.28.
    // Other dims: normed = 0, so output stays 0.
    try testing.expect(output[0] > 1.0); // gated output is positive and amplified
    for (1..head_v) |i| {
        try testing.expectApproxEqAbs(@as(f32, 0.0), output[i], 0.01);
    }

    // Verify state was updated: ssm_state[0*head_k + 0] should be delta*k[0] = 1.0*1.0 = 1.0
    try testing.expectApproxEqAbs(@as(f32, 1.0), ssm_state[0], 0.01);
}

test "deltaNetHead decay shrinks state" {
    // Pre-load state, run with zero V to observe decay effect.
    // gate_vals[0] = -1 → decay = exp(-1) ≈ 0.368.
    const num_heads: u32 = 1;
    const head_k: u32 = 8;
    const head_v: u32 = 8;
    const p = testParams(num_heads, head_k, head_v);

    var q: [head_k]f32 = @splat(0.0);
    var k: [head_k]f32 = @splat(0.0);
    q[0] = 1.0;
    k[0] = 1.0;

    var v: [head_v]f32 = @splat(0.0);
    var output: [head_v]f32 = @splat(0.0);

    // Pre-load state: row 0 of state has 5.0 at position 0
    var ssm_state: [(head_v * head_k)]f32 = @splat(0.0);
    ssm_state[0] = 5.0;

    var z_buf: [head_v]f32 = @splat(10.0);
    var norm_w: [head_v]f32 = @splat(1.0);
    var gate_vals: [max_deltanet_v_heads]f32 = undefined;
    var beta_vals: [max_deltanet_v_heads]f32 = undefined;
    gate_vals[0] = -1.0; // decay = exp(-1) ≈ 0.368
    beta_vals[0] = 1.0;

    deltaNetHead(0, &gate_vals, &beta_vals, &q, &k, &v, &output, &ssm_state, &z_buf, &norm_w, p);

    // After decay and delta update:
    // s_dec = 5.0 * 0.368 = 1.839
    // sk = s_dec * k[0] = 1.839 (state dot k for vi=0)
    // delta = beta * (v[0] - sk) = 1.0 * (0 - 1.839) = -1.839
    // new state[0] = s_dec + k[0]*delta = 1.839 + 1.0*(-1.839) = 0.0
    // But the decay should have reduced the original 5.0 → decayed value
    const decay = @exp(@as(f32, -1.0));
    // State should be less than original
    try testing.expect(@abs(ssm_state[0]) < 5.0 * decay + 0.01);
}

test "fuzz: deltaNetHead" {
    try std.testing.fuzz({}, struct {
        fn f(_: void, smith: *std.testing.Smith) !void {
            // Fixed dimensions (must be multiples of 8 for V8 SIMD).
            const head_k: u32 = 8;
            const head_v: u32 = 8;
            const p = testParams(1, head_k, head_v);

            var gate_vals: [max_deltanet_v_heads]f32 = undefined;
            var beta_vals: [max_deltanet_v_heads]f32 = undefined;
            const g_raw = smith.valueWithHash(i8, 99);
            gate_vals[0] = @as(f32, @floatFromInt(g_raw)) / 128.0;
            const b_raw = smith.valueWithHash(i8, 100);
            beta_vals[0] = @as(f32, @floatFromInt(b_raw)) / 128.0;

            // Random buffers clamped to [-1,1] to avoid NaN/Inf from exp().
            var q: [head_k]f32 = undefined;
            var k: [head_k]f32 = undefined;
            var v: [head_v]f32 = undefined;
            var out: [head_v]f32 = undefined;
            var state: [head_v * head_k]f32 = undefined;
            var z: [head_v]f32 = undefined;
            var nw: [head_v]f32 = undefined;

            inline for (.{ &q, &k, &v, &out, &state, &z, &nw }, 0..) |buf, seed| {
                for (buf, 0..) |*slot, j| {
                    const hash: u32 = @intCast(200 +% seed *% 17 +% j);
                    const raw = smith.valueWithHash(i8, hash);
                    slot.* = @as(f32, @floatFromInt(raw)) / 128.0;
                }
            }

            deltaNetHead(0, &gate_vals, &beta_vals, &q, &k, &v, &out, &state, &z, &nw, p);
            for (out) |o| try testing.expect(!std.math.isNan(o));
        }
    }.f, .{});
}
