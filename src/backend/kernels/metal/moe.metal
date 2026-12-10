
// ── MoE routing and reduction (decode, one token) ──────────────────────
// Expert ids and weights stay in GPU buffers, so the host queues the whole
// MoE block without reading the router result back.

constant uint moe_max_experts = 1024;
constant uint moe_max_active = 16;

// Softmax top-k: ids[j] = j-th largest logit (lowest index wins a tie),
// w[j] = exp(l_j - l_0) / sum_j exp(l_j - l_0), the softmax renormalized over
// the k selected. One threadgroup; n_exp <= moe_max_experts, k <= moe_max_active.
// Each expert's rank is the count of experts ahead of it, so all k slots fill
// in one pass instead of k argmax rounds.
kernel void moe_route(
    device const float* logits [[buffer(0)]],
    device uint* ids           [[buffer(1)]],
    device float* w            [[buffer(2)]],
    constant uint& n_exp       [[buffer(3)]],
    constant uint& k           [[buffer(4)]],
    uint t       [[threadgroup_position_in_grid]],
    uint tid     [[thread_index_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]])
{
    threadgroup float vals[moe_max_experts];
    threadgroup float sel[moe_max_active];
    // One threadgroup per token: logits rows n_exp apart, ids/w rows k apart.
    logits += t * n_exp;
    ids += t * k;
    w += t * k;
    for (uint i = tid; i < n_exp; i += tg_size) vals[i] = logits[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < n_exp; i += tg_size) {
        const float v = vals[i];
        uint rank = 0;
        for (uint j = 0; j < n_exp && rank < k; j++) {
            const float o = vals[j];
            rank += (o > v || (o == v && j < i)) ? 1u : 0u;
        }
        if (rank < k) {
            ids[rank] = i;
            sel[rank] = v;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < k) {
        float s = 0.0f;
        for (uint j = 0; j < k; j++) s += exp(sel[j] - sel[0]);
        w[tid] = exp(sel[tid] - sel[0]) / s;
    }
}

// out[i] = sum_s w[s] * y[s*e + i] over k expert outputs; grid y is the token.
kernel void moe_weighted_sum(
    device const float* y [[buffer(0)]],
    device const float* w [[buffer(1)]],
    device float* out     [[buffer(2)]],
    constant uint& e      [[buffer(3)]],
    constant uint& k      [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]])
{
    const uint i = gid.x;
    if (i >= e) return;
    float acc = 0.0f;
    for (uint s = 0; s < k; s++) acc += w[gid.y * k + s] * y[(gid.y * k + s) * e + i];
    out[gid.y * e + i] = acc;
}

// dst[i] += src[i] * sigmoid(gw . x) over k inputs. Every threadgroup
// reduces the dot itself, so the gate needs no dispatch of its own. Grid y
// is the token: src/dst rows n apart, x rows k apart.
kernel void add_sigmoid_dot(
    device const float* src [[buffer(0)]],
    device float* dst       [[buffer(1)]],
    device const float* gw  [[buffer(2)]],
    device const float* x   [[buffer(3)]],
    constant uint& n        [[buffer(4)]],
    constant uint& k        [[buffer(5)]],
    uint2 gid    [[thread_position_in_grid]],
    uint tid     [[thread_index_in_threadgroup]],
    uint2 tgs    [[threads_per_threadgroup]],
    uint sg      [[simdgroup_index_in_threadgroup]],
    uint lane    [[thread_index_in_simdgroup]])
{
    threadgroup float part[32];
    const uint i = gid.x;
    const uint tg_size = tgs.x;
    src += gid.y * n;
    dst += gid.y * n;
    x += gid.y * k;
    float d = 0.0f;
    for (uint j = tid; j < k; j += tg_size) d += gw[j] * x[j];
    d = simd_sum(d);
    if (lane == 0) part[sg] = d;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float g = 0.0f;
    for (uint s = 0; s < (tg_size + 31) / 32; s++) g += part[s];
    if (i < n) dst[i] += src[i] / (1.0f + exp(-g));
}
