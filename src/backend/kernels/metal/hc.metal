
// ── Hyper-connection stream ops (qwen4exp) ──────────────────────────────
// A residual of n_hc streams of n_embd floats, back to back. The host passes
// whole-buffer pointers plus element offsets, never pointers into a buffer:
// Metal reads an interior pointer through its own wrapper, which sees GPU
// writes through the parent only after a sync (getBufRef in metal.zig).

// Token rows are hc*e floats apart; grid y is the token in every kernel below.

// out[s*e + i] = x[s*e + i] * rsqrt(mean_i x[s*e + i]^2 + eps) * w[s*e + i].
// One threadgroup per (stream, token).
kernel void hc_grouped_rms(
    device const float* x [[buffer(0)]],
    device const float* w [[buffer(1)]],
    device float* out     [[buffer(2)]],
    constant uint& e      [[buffer(3)]],
    constant float& eps   [[buffer(4)]],
    uint2 tg     [[threadgroup_position_in_grid]],
    uint2 ngrid  [[threadgroups_per_grid]],
    uint tid     [[thread_index_in_threadgroup]],
    uint2 tgs    [[threads_per_threadgroup]])
{
    const uint tg_size = tgs.x;
    threadgroup float shared[32];
    const uint woff = tg.x * e;
    const uint off = tg.y * ngrid.x * e + woff;
    float ss = 0.0f;
    for (uint i = tid; i < e; i += tg_size) ss += x[off + i] * x[off + i];
    ss = threadgroup_reduce_sum(ss, shared, tid, tg_size);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) shared[0] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv = rsqrt(shared[0] / float(e) + eps);
    for (uint i = tid; i < e; i += tg_size) out[off + i] = x[off + i] * inv * w[woff + i];
}

// x[t*stride + i] = silu(x[t*stride + i] * scale) for i < n, in place.
kernel void hc_scaled_silu(
    device float* x        [[buffer(0)]],
    constant uint& n       [[buffer(1)]],
    constant float& scale  [[buffer(2)]],
    constant uint& stride  [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]])
{
    if (gid.x >= n) return;
    const uint i = gid.y * stride + gid.x;
    const float v = x[i] * scale;
    x[i] = v / (1.0f + exp(-v));
}

// out[i] = (1/hc) * sum_s gate[s*e + i] * sigmoid(up[s*e + i]).
kernel void hc_collapse(
    device const float* gate [[buffer(0)]],
    device const float* up   [[buffer(1)]],
    device float* out        [[buffer(2)]],
    constant uint& e         [[buffer(3)]],
    constant uint& hc        [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]])
{
    const uint i = gid.x;
    if (i >= e) return;
    float acc = 0.0f;
    for (uint s = 0; s < hc; s++) {
        const uint j = (gid.y * hc + s) * e + i;
        acc += gate[j] / (1.0f + exp(-up[j]));
    }
    out[gid.y * e + i] = acc / float(hc);
}

// res[s*e + i] += block[i] * 2 * sigmoid(inject[s] / hc); a token's block
// row is e floats, its inject row istride.
kernel void hc_combine(
    device float* res          [[buffer(0)]],
    device const float* block  [[buffer(1)]],
    device const float* inject [[buffer(2)]],
    constant uint& e           [[buffer(3)]],
    constant uint& hc          [[buffer(4)]],
    constant uint& istride     [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]])
{
    const uint j = gid.x;
    if (j >= e * hc) return;
    const uint s = j / e;
    const float w = 2.0f / (1.0f + exp(-inject[gid.y * istride + s] / float(hc)));
    res[gid.y * e * hc + j] += block[gid.y * e + j - s * e] * w;
}
