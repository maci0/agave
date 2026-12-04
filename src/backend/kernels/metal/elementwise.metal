// Element-wise operations: SiLU, add, mul, GELU, sigmoid_mul, deinterleave, silu_mul, kv_append, copy.

// GPU memory copy: dst[i] = src[i]
kernel void copy_f32(
    device const float* src [[buffer(0)]],
    device float* dst       [[buffer(1)]],
    uint tid [[thread_position_in_grid]],
    uint grid_size [[threads_per_grid]])
{
    // grid_size == total element count (dispatched via endEncode1D)
    if (tid < grid_size) dst[tid] = src[tid];
}

// SiLU activation: y = x * sigmoid(x)
kernel void silu_f32(
    device const float* input [[buffer(0)]],
    device float* output      [[buffer(1)]],
    constant uint& n          [[buffer(2)]],
    uint tid [[thread_position_in_grid]])
{
    if (tid >= n) return;
    float x = input[tid];
    output[tid] = x / (1.0f + exp(-x));
}

// Vector add: out = a + b
kernel void add_f32(
    device const float* a [[buffer(0)]],
    device const float* b [[buffer(1)]],
    device float* out     [[buffer(2)]],
    constant uint& n      [[buffer(3)]],
    uint tid [[thread_position_in_grid]])
{
    if (tid >= n) return;
    out[tid] = a[tid] + b[tid];
}

// Vector multiply: out = a * b
kernel void mul_f32(
    device const float* a [[buffer(0)]],
    device const float* b [[buffer(1)]],
    device float* out     [[buffer(2)]],
    constant uint& n      [[buffer(3)]],
    uint tid [[thread_position_in_grid]])
{
    if (tid >= n) return;
    out[tid] = a[tid] * b[tid];
}

// Sigmoid-gated multiply: out[i] = a[i] * sigmoid(b[i])
// Used by Qwen3.5 attention gate to avoid a CPU sync.
// When a == out, this is in-place: data[i] *= sigmoid(gate[i]).
kernel void sigmoid_mul_f32(
    device const float* a    [[buffer(0)]],
    device const float* b    [[buffer(1)]],
    device float* out        [[buffer(2)]],
    constant uint& n         [[buffer(3)]],
    uint tid [[thread_position_in_grid]])
{
    if (tid >= n) return;
    out[tid] = a[tid] / (1.0f + exp(-b[tid]));
}

// De-interleave paired blocks: input has [A0(stride), B0(stride), A1(stride), B1(stride), ...]
// Extracts A into out_a (compacted) and B into out_b (compacted).
// Total threads = n_pairs * stride. Each thread copies one element.
kernel void deinterleave_f32(
    device const float* input [[buffer(0)]],
    device float* out_a       [[buffer(1)]],
    device float* out_b       [[buffer(2)]],
    constant uint& stride     [[buffer(3)]],
    constant uint& n_pairs    [[buffer(4)]],
    uint tid [[thread_position_in_grid]])
{
    uint total = n_pairs * stride;
    if (tid >= total) return;
    uint pair = tid / stride;
    uint lane = tid % stride;
    out_a[pair * stride + lane] = input[pair * 2 * stride + lane];
    out_b[pair * stride + lane] = input[pair * 2 * stride + stride + lane];
}

// Fused SiLU + multiply: out[i] = silu(a[i]) * b[i]
// Used in SwiGLU FFN to avoid separate silu + mul dispatches.
kernel void silu_mul_f32(
    device const float* a [[buffer(0)]],
    device const float* b [[buffer(1)]],
    device float* out     [[buffer(2)]],
    constant uint& n      [[buffer(3)]],
    uint tid [[thread_position_in_grid]])
{
    if (tid >= n) return;
    float x = a[tid];
    out[tid] = (x / (1.0f + exp(-x))) * b[tid];
}

// Clamped SiLU + multiply: gate and up clamped to [-10,10], out = silu(gate)*up.
// Matches the CPU reference kernel (activation.zig clampedSiluMul).
// Used by DeepSeek V4 Flash (swiglu_clamp=10.0) to prevent activation explosion from Q2_K.
kernel void clamped_silu_mul_f32(
    device const float* gate [[buffer(0)]],
    device const float* up   [[buffer(1)]],
    device float* out        [[buffer(2)]],
    constant uint& n         [[buffer(3)]],
    uint tid [[thread_position_in_grid]])
{
    if (tid >= n) return;
    float g = clamp(gate[tid], -10.0f, 10.0f);
    float u = clamp(up[tid], -10.0f, 10.0f);
    out[tid] = (g / (1.0f + exp(-g))) * u;
}

// Fused GELU + multiply: out = gelu(a) * b, used by GeGLU FFN in Gemma3.
kernel void gelu_mul_f32(
    device const float* a [[buffer(0)]],
    device const float* b [[buffer(1)]],
    device float* out     [[buffer(2)]],
    constant uint& n      [[buffer(3)]],
    uint tid [[thread_position_in_grid]])
{
    if (tid >= n) return;
    float x = a[tid];
    const float sqrt_2_over_pi = 0.7978845608028654f;
    const float coeff = 0.044715f;
    float inner = sqrt_2_over_pi * fma(coeff * x * x, x, x);
    out[tid] = 0.5f * x * (1.0f + tanh(inner)) * b[tid];
}

// GELU activation: y = 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
kernel void gelu_f32(
    device const float* input [[buffer(0)]],
    device float* output      [[buffer(1)]],
    constant uint& n          [[buffer(2)]],
    uint tid [[thread_position_in_grid]])
{
    if (tid >= n) return;
    float x = input[tid];
    const float sqrt_2_over_pi = 0.7978845608028654f;
    const float coeff = 0.044715f;
    float inner = sqrt_2_over_pi * fma(coeff * x * x, x, x);
    // Use native tanh intrinsic, faster than manual exp(2x) formulation.
    output[tid] = 0.5f * x * (1.0f + tanh(inner));
}

// Scaled accumulate: dst[i] += src[i] * scale
// Used for MoE expert output accumulation to avoid per-expert GPU sync.
kernel void add_scaled_f32(
    device const float* src  [[buffer(0)]],
    device float* dst        [[buffer(1)]],
    constant float& scale    [[buffer(2)]],
    constant uint& n         [[buffer(3)]],
    uint tid [[thread_position_in_grid]])
{
    if (tid >= n) return;
    dst[tid] += src[tid] * scale;
}

// ── KV cache append (compute-based) ─────────────────────────
// Copies k_new and v_new into KV cache at the given offset.
// Runs on the compute encoder, avoids blit encoder switching overhead.

kernel void kv_append(
    device const float* k_new  [[buffer(0)]],
    device const float* v_new  [[buffer(1)]],
    device float* keys         [[buffer(2)]],
    device float* values       [[buffer(3)]],
    constant uint& kvd         [[buffer(4)]],
    constant uint& kv_off      [[buffer(5)]],  // seq_len * kvd
    uint tid [[thread_position_in_grid]])
{
    if (tid >= kvd) return;
    keys[kv_off + tid] = k_new[tid];
    values[kv_off + tid] = v_new[tid];
}

// ── Q/Gate Split ──────────────────────────────────────────────
// Split concatenated [Q0..Q_{hd-1}, G0..G_{hd-1}] per head into
// separate Q[nh*hd] and G[nh*hd] arrays. One thread per element.

kernel void split_qgate(
    device const float* qg  [[buffer(0)]],
    device float* q_out     [[buffer(1)]],
    device float* g_out     [[buffer(2)]],
    constant uint& hd       [[buffer(3)]],
    constant uint& nh       [[buffer(4)]],
    uint tid [[thread_position_in_grid]])
{
    uint total = nh * hd;
    if (tid >= total) return;
    uint h = tid / hd;
    uint d = tid % hd;
    uint src = h * hd * 2;
    q_out[tid] = qg[src + d];
    g_out[tid] = qg[src + hd + d];
}
