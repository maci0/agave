// DeltaNet SSM kernels (conv1d, L2 norm, recurrence). Used by hybrid attention/SSM models (e.g. Qwen3.5).
// Eliminates GPU-CPU sync by running conv1d, L2 norm, and recurrence on GPU.

// Softplus stability threshold: for x > this value, softplus(x) ≈ x.
constant float softplus_threshold = 20.0f;

// ── Gate & Beta computation ─────────────────────────────────
// gate[h] = ssm_a[h] * softplus(alpha[h] + dt_bias[h])
// beta[h] = sigmoid(beta_in[h])
// Launch: 1 threadgroup, num_v_heads threads.

kernel void deltanet_gate_beta(
    device const float* alpha   [[buffer(0)]],
    device const float* beta_in [[buffer(1)]],
    device const float* ssm_a   [[buffer(2)]],
    device const float* dt_bias [[buffer(3)]],
    device float* gate_out      [[buffer(4)]],
    device float* beta_out      [[buffer(5)]],
    constant uint& n_heads      [[buffer(6)]],
    uint tid [[thread_position_in_grid]])
{
    if (tid >= n_heads) return;
    float x = alpha[tid] + dt_bias[tid];
    float sp = (x > softplus_threshold) ? x : log(1.0f + exp(x));
    gate_out[tid] = ssm_a[tid] * sp;
    beta_out[tid] = 1.0f / (1.0f + exp(-beta_in[tid]));
}

// ── Conv1d + SiLU ──────────────────────────────────────────
// Each thread handles one channel. Updates ring buffer in-place.
// conv_state layout: [(d_conv-1) rows] × [conv_ch cols], row-major.
// Launch: ceil(conv_ch/256) threadgroups, 256 threads each.

kernel void deltanet_conv1d(
    device const float* conv_in  [[buffer(0)]],
    device float* conv_state     [[buffer(1)]],
    device const float* conv_w   [[buffer(2)]],
    device float* conv_out       [[buffer(3)]],
    constant uint& conv_ch       [[buffer(4)]],
    constant uint& d_conv        [[buffer(5)]],
    uint tid [[thread_position_in_grid]])
{
    if (tid >= conv_ch) return;
    uint ch = tid;
    uint hist = d_conv - 1;

    float sum = 0.0f;
    for (uint k = 0; k < hist; k++) {
        sum += conv_state[k * conv_ch + ch] * conv_w[ch * d_conv + k];
    }
    sum += conv_in[ch] * conv_w[ch * d_conv + hist];
    conv_out[ch] = sum / (1.0f + exp(-sum));

    // Shift ring buffer left, append current input
    for (uint p = 0; p + 1 < hist; p++) {
        conv_state[p * conv_ch + ch] = conv_state[(p + 1) * conv_ch + ch];
    }
    conv_state[(hist - 1) * conv_ch + ch] = conv_in[ch];
}

// ── Batched L2 Norm ─────────────────────────────────────────
// Normalizes 2*num_k_heads vectors (Q heads then K heads) in-place.
// Launch: 2*num_k_heads threadgroups, 128 threads each.

kernel void deltanet_l2_norm(
    device float* data         [[buffer(0)]],
    constant uint& head_dim    [[buffer(1)]],
    constant uint& num_k_heads [[buffer(2)]],
    constant float& eps        [[buffer(3)]],
    constant uint& q_off       [[buffer(4)]],
    constant uint& k_off       [[buffer(5)]],
    uint tgid    [[threadgroup_position_in_grid]],
    uint tid     [[thread_index_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]])
{
    uint base_off = (tgid < num_k_heads)
        ? q_off + tgid * head_dim
        : k_off + (tgid - num_k_heads) * head_dim;

    threadgroup float shared[8];
    float sum = 0.0f;
    for (uint i = tid; i < head_dim; i += tg_size) {
        float v = data[base_off + i];
        sum += v * v;
    }
    sum = threadgroup_reduce_sum(sum, shared, tid, tg_size);
    // Broadcast sum to all threads
    if (tid == 0) shared[0] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    sum = shared[0];
    float inv = rsqrt(sum + eps);
    for (uint i = tid; i < head_dim; i += tg_size) {
        data[base_off + i] *= inv;
    }
}

// ── DeltaNet Recurrence + Gated Output ─────────────────────
// One threadgroup per v-head. Threads cooperate on vi dimension.
// Computes: decay → recurrence → algebraic output → RMSNorm + SiLU gate.
// Launch: num_v_heads threadgroups, head_v_dim threads each.
//
// Optimizations:
//   - K/Q vectors cached in threadgroup memory (read once from device, reused per vi row)
//   - float4 vectorized inner loops over head_k_dim (4x throughput)
//   - Fused decay + dot products in a single pass

kernel void deltanet_recurrence(
    device const float* q           [[buffer(0)]],
    device const float* k           [[buffer(1)]],
    device const float* v           [[buffer(2)]],
    device float* state             [[buffer(3)]],
    device const float* gate        [[buffer(4)]],
    device const float* beta_vals   [[buffer(5)]],
    device const float* z           [[buffer(6)]],
    device const float* norm_w      [[buffer(7)]],
    device float* output            [[buffer(8)]],
    constant uint& head_v_dim       [[buffer(9)]],
    constant uint& head_k_dim       [[buffer(10)]],
    constant uint& num_k_heads      [[buffer(11)]],
    constant uint& num_v_heads      [[buffer(12)]],
    constant float& q_scale         [[buffer(13)]],
    constant float& rms_eps         [[buffer(14)]],
    constant uint& k_head_tiled     [[buffer(15)]],
    constant uint& out_gate_sigmoid [[buffer(16)]],
    uint tgid    [[threadgroup_position_in_grid]],
    uint tid     [[thread_index_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]])
{
    uint h = tgid;
    if (h >= num_v_heads) return;

    uint hvd = head_v_dim;
    uint hkd = head_k_dim;
    float decay = exp(gate[h]);
    float beta_h = beta_vals[h];
    // Grouped: HF repeat_interleave (h * n_k / n_v). Tiled: ggml broadcast (h % n_k).
    uint kh = (num_k_heads == 0 || num_v_heads == 0) ? 0 : (k_head_tiled != 0 ? h % num_k_heads : h * num_k_heads / num_v_heads);
    uint s_off = h * hvd * hkd;
    uint k_base = kh * hkd;

    // Cache K and Q vectors in threadgroup memory, read once from device,
    // reused for every vi row (up to 128 reuses). Max head_k_dim = 256.
    threadgroup float k_local[256];
    threadgroup float q_local[256];
    for (uint i = tid; i < hkd; i += tg_size) {
        k_local[i] = k[k_base + i];
        q_local[i] = q[k_base + i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Precompute dot(K, Q) via cooperative threadgroup reduction
    threadgroup float shared[8];
    float kq_local_sum = 0.0f;
    for (uint ki = tid; ki < hkd; ki += tg_size) {
        kq_local_sum += k_local[ki] * q_local[ki];
    }
    float kq = threadgroup_reduce_sum(kq_local_sum, shared, tid, tg_size);
    // Broadcast kq to all threads (reduce_sum only guarantees tid < 32)
    if (tid == 0) shared[0] = kq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    kq = shared[0];

    float4 decay_v4 = float4(decay);

    // Each thread processes assigned vi rows (typically 1 row per thread)
    for (uint vi = tid; vi < hvd; vi += tg_size) {
        uint row_off = s_off + vi * hkd;

        // Pass 1: decay + dot(S_dec, K) + dot(S_dec, Q), float4 vectorized
        float sk = 0.0f;
        float sq_dec = 0.0f;
        uint hkd4 = hkd & ~3u;
        for (uint ki = 0; ki < hkd4; ki += 4) {
            float4 s_old = *(device float4*)(state + row_off + ki);
            float4 s_dec = s_old * decay_v4;
            *(device float4*)(state + row_off + ki) = s_dec;
            float4 kv = *(threadgroup const float4*)(k_local + ki);
            float4 qv = *(threadgroup const float4*)(q_local + ki);
            sk += dot(s_dec, kv);
            sq_dec += dot(s_dec, qv);
        }
        for (uint ki = hkd4; ki < hkd; ki++) {
            float s_old = state[row_off + ki];
            float s_dec = s_old * decay;
            state[row_off + ki] = s_dec;
            sk += s_dec * k_local[ki];
            sq_dec += s_dec * q_local[ki];
        }

        float delta = beta_h * (v[h * hvd + vi] - sk);
        output[h * hvd + vi] = (sq_dec + delta * kq) * q_scale;

        // Pass 2: state update, float4 vectorized
        float4 delta_v4 = float4(delta);
        for (uint ki = 0; ki < hkd4; ki += 4) {
            float4 s = *(device float4*)(state + row_off + ki);
            float4 kv = *(threadgroup const float4*)(k_local + ki);
            *(device float4*)(state + row_off + ki) = s + kv * delta_v4;
        }
        for (uint ki = hkd4; ki < hkd; ki++) {
            state[row_off + ki] += k_local[ki] * delta;
        }
    }

    threadgroup_barrier(mem_flags::mem_device);

    // Gated output: rms_norm(output) * silu(z), or * sigmoid(z) when out_gate_sigmoid.
    uint off = h * hvd;

    float ss = 0.0f;
    for (uint vi = tid; vi < hvd; vi += tg_size) {
        float val = output[off + vi];
        ss += val * val;
    }
    ss = threadgroup_reduce_sum(ss, shared, tid, tg_size);
    // Broadcast ss to all threads
    if (tid == 0) shared[0] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    ss = shared[0];
    float inv_rms = rsqrt(ss / float(hvd) + rms_eps);

    for (uint vi = tid; vi < hvd; vi += tg_size) {
        float normed = output[off + vi] * inv_rms * norm_w[vi];
        float z_val = z[off + vi];
        float sig = 1.0f / (1.0f + exp(-z_val));
        output[off + vi] = normed * (out_gate_sigmoid != 0 ? sig : z_val * sig);
    }
}

// ── Multi-token DeltaNet (speculative verify, prefill) ─────
// n consecutive tokens of one layer in two dispatches instead of four per
// token. Token t's row of `qkvz` (row_stride floats apart) is
// [conv input (conv_ch) | z (num_v_heads * head_v_dim)]; `ba` rows
// (ba_stride apart) are [beta (num_v_heads) | alpha (num_v_heads)].
// When n_ckpt > 0, the states after tokens 0..n_ckpt-1 are also written to
// ckpt_conv / ckpt_ssm, ckpt_stride floats per token (same layouts as
// conv_state / state).

// conv1d + SiLU over n tokens, in place: each thread owns one channel and
// walks the tokens in order. Launch: ceil(conv_ch/256) threadgroups of 256.
kernel void deltanet_conv1d_batch(
    device float* qkvz           [[buffer(0)]],
    device float* conv_state     [[buffer(1)]],
    device const float* conv_w   [[buffer(2)]],
    device float* ckpt_conv      [[buffer(3)]],
    constant uint& conv_ch       [[buffer(4)]],
    constant uint& d_conv        [[buffer(5)]],
    constant uint& row_stride    [[buffer(6)]],
    constant uint& n_tok         [[buffer(7)]],
    constant uint& n_ckpt        [[buffer(8)]],
    constant uint& ckpt_stride   [[buffer(9)]],
    uint tid [[thread_position_in_grid]])
{
    if (tid >= conv_ch) return;
    uint ch = tid;
    uint hist = d_conv - 1;
    for (uint t = 0; t < n_tok; t++) {
        device float* row = qkvz + t * row_stride;
        float in = row[ch];
        float sum = 0.0f;
        for (uint k = 0; k < hist; k++) {
            sum += conv_state[k * conv_ch + ch] * conv_w[ch * d_conv + k];
        }
        sum += in * conv_w[ch * d_conv + hist];
        row[ch] = sum / (1.0f + exp(-sum));
        for (uint p = 0; p + 1 < hist; p++) {
            conv_state[p * conv_ch + ch] = conv_state[(p + 1) * conv_ch + ch];
        }
        conv_state[(hist - 1) * conv_ch + ch] = in;
        if (t < n_ckpt) {
            for (uint p = 0; p < hist; p++) {
                ckpt_conv[t * ckpt_stride + p * conv_ch + ch] = conv_state[p * conv_ch + ch];
            }
        }
    }
}

// L2-normalize a head_k_dim vector held in threadgroup memory, in place,
// with the reduction order of deltanet_l2_norm.
inline void dn_l2_norm_local(threadgroup float* x, uint hkd, float eps, threadgroup float* shared, uint tid, uint tg_size) {
    float sum = 0.0f;
    for (uint i = tid; i < hkd; i += tg_size) sum += x[i] * x[i];
    sum = threadgroup_reduce_sum(sum, shared, tid, tg_size);
    if (tid == 0) shared[0] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = rsqrt(shared[0] + eps);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < hkd; i += tg_size) x[i] *= inv;
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

// Gate/beta, Q/K L2 norm, recurrence and gated output over n tokens, after
// deltanet_conv1d_batch. One threadgroup per v-head, head_v_dim threads; the
// per-token math matches deltanet_gate_beta + deltanet_l2_norm +
// deltanet_recurrence.
kernel void deltanet_recurrence_batch(
    device const float* qkvz        [[buffer(0)]],
    device const float* ba          [[buffer(1)]],
    device float* state             [[buffer(2)]],
    device const float* ssm_a       [[buffer(3)]],
    device const float* dt_bias     [[buffer(4)]],
    device const float* norm_w      [[buffer(5)]],
    device float* output            [[buffer(6)]],
    device float* ckpt_ssm          [[buffer(7)]],
    constant uint& head_v_dim       [[buffer(8)]],
    constant uint& head_k_dim       [[buffer(9)]],
    constant uint& num_k_heads      [[buffer(10)]],
    constant uint& num_v_heads      [[buffer(11)]],
    constant float& q_scale         [[buffer(12)]],
    constant float& rms_eps         [[buffer(13)]],
    constant uint& k_head_tiled     [[buffer(14)]],
    constant uint& out_gate_sigmoid [[buffer(15)]],
    constant uint& conv_ch          [[buffer(16)]],
    constant uint& row_stride       [[buffer(17)]],
    constant uint& ba_stride        [[buffer(18)]],
    constant uint& out_stride       [[buffer(19)]],
    constant uint& n_tok            [[buffer(20)]],
    constant uint& n_ckpt           [[buffer(21)]],
    constant uint& ckpt_stride      [[buffer(22)]],
    constant uint& kqv_order        [[buffer(23)]],
    uint tgid    [[threadgroup_position_in_grid]],
    uint tid     [[thread_index_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]])
{
    uint h = tgid;
    if (h >= num_v_heads) return;
    uint hvd = head_v_dim;
    uint hkd = head_k_dim;
    uint kh = (num_k_heads == 0 || num_v_heads == 0) ? 0 : (k_head_tiled != 0 ? h % num_k_heads : h * num_k_heads / num_v_heads);
    uint s_off = h * hvd * hkd;
    uint qk_dim = num_k_heads * hkd;
    uint q_off = (kqv_order != 0 ? qk_dim : 0) + kh * hkd;
    uint k_off = (kqv_order != 0 ? 0 : qk_dim) + kh * hkd;
    uint v_off = 2 * qk_dim + h * hvd;
    uint hkd4 = hkd & ~3u;

    threadgroup float k_local[256];
    threadgroup float q_local[256];
    threadgroup float shared[8];

    for (uint t = 0; t < n_tok; t++) {
        device const float* row = qkvz + t * row_stride;
        device float* out = output + t * out_stride + h * hvd;
        float x = ba[t * ba_stride + num_v_heads + h] + dt_bias[h];
        float sp = (x > softplus_threshold) ? x : log(1.0f + exp(x));
        float decay = exp(ssm_a[h] * sp);
        float beta_h = 1.0f / (1.0f + exp(-ba[t * ba_stride + h]));

        for (uint i = tid; i < hkd; i += tg_size) {
            k_local[i] = row[k_off + i];
            q_local[i] = row[q_off + i];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        dn_l2_norm_local(q_local, hkd, rms_eps, shared, tid, tg_size);
        dn_l2_norm_local(k_local, hkd, rms_eps, shared, tid, tg_size);

        float kq_local_sum = 0.0f;
        for (uint ki = tid; ki < hkd; ki += tg_size) kq_local_sum += k_local[ki] * q_local[ki];
        float kq = threadgroup_reduce_sum(kq_local_sum, shared, tid, tg_size);
        if (tid == 0) shared[0] = kq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        kq = shared[0];
        float4 decay_v4 = float4(decay);

        for (uint vi = tid; vi < hvd; vi += tg_size) {
            uint row_off = s_off + vi * hkd;
            float sk = 0.0f;
            float sq_dec = 0.0f;
            for (uint ki = 0; ki < hkd4; ki += 4) {
                float4 s_dec = *(device float4*)(state + row_off + ki) * decay_v4;
                *(device float4*)(state + row_off + ki) = s_dec;
                float4 kv = *(threadgroup const float4*)(k_local + ki);
                float4 qv = *(threadgroup const float4*)(q_local + ki);
                sk += dot(s_dec, kv);
                sq_dec += dot(s_dec, qv);
            }
            for (uint ki = hkd4; ki < hkd; ki++) {
                float s_dec = state[row_off + ki] * decay;
                state[row_off + ki] = s_dec;
                sk += s_dec * k_local[ki];
                sq_dec += s_dec * q_local[ki];
            }
            float delta = beta_h * (row[v_off + vi] - sk);
            out[vi] = (sq_dec + delta * kq) * q_scale;
            float4 delta_v4 = float4(delta);
            for (uint ki = 0; ki < hkd4; ki += 4) {
                float4 s = *(device float4*)(state + row_off + ki);
                float4 kv = *(threadgroup const float4*)(k_local + ki);
                *(device float4*)(state + row_off + ki) = s + kv * delta_v4;
            }
            for (uint ki = hkd4; ki < hkd; ki++) state[row_off + ki] += k_local[ki] * delta;
            if (t < n_ckpt) {
                device float* c = ckpt_ssm + t * ckpt_stride + row_off;
                for (uint ki = 0; ki < hkd; ki++) c[ki] = state[row_off + ki];
            }
        }
        threadgroup_barrier(mem_flags::mem_device);

        device const float* z = row + conv_ch + h * hvd;
        float ss = 0.0f;
        for (uint vi = tid; vi < hvd; vi += tg_size) ss += out[vi] * out[vi];
        ss = threadgroup_reduce_sum(ss, shared, tid, tg_size);
        if (tid == 0) shared[0] = ss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float inv_rms = rsqrt(shared[0] / float(hvd) + rms_eps);
        for (uint vi = tid; vi < hvd; vi += tg_size) {
            float normed = out[vi] * inv_rms * norm_w[vi];
            float z_val = z[vi];
            float sig = 1.0f / (1.0f + exp(-z_val));
            out[vi] = normed * (out_gate_sigmoid != 0 ? sig : z_val * sig);
        }
        // k_local, q_local and shared are rewritten by the next token.
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}
