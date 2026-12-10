// DeepSeek V4 Flash turbo SDPA hd=512 kernel.

#include <metal_stdlib>
using namespace metal;

// hd=512 fits one 8-row K/V block in 32KB threadgroup memory.
constant uint ds4_sdpa_block_size = 8;
constant uint ds4_sdpa_max_hd = 512;
constant float ds4_sparse_v_threshold = 1e-6f;  // Skip V positions with negligible softmax weight

// Forward-declare turbo dequant (defined in sdpa.metal via common include)
// We inline the dequant logic here to avoid cross-file linkage issues.

// Lloyd-Max centroids for TurboQuant
constant float ds4_turbo2_centroids[4] = {-1.5104176f, -0.4527800f, 0.4527800f, 1.5104176f};
constant float ds4_turbo3_centroids[8] = {-2.1519927f, -1.3439093f, -0.7560053f, -0.2451210f,
                                           0.2451210f,  0.7560053f,  1.3439093f,  2.1519927f};
constant float ds4_turbo4_centroids[16] = {
    -2.5777843f, -1.8854330f, -1.4447610f, -1.0921330f,
    -0.7832860f, -0.5005730f, -0.2334144f,  0.0000000f,
     0.2334144f,  0.5005730f,  0.7832860f,  1.0921330f,
     1.4447610f,  1.8854330f,  2.5777843f,  0.0000000f
};

// WHT-32 in-place transform
inline void ds4_wht32(thread float* x) {
    // Radix-2 butterfly: 5 stages for N=32
    // Note: 'half' is a reserved type in MSL, use 'h_size' instead.
    for (int h_size = 1; h_size < 32; h_size <<= 1) {
        for (int i = 0; i < 32; i += h_size * 2) {
            for (int j = i; j < i + h_size; j++) {
                float a = x[j];
                float b = x[j + h_size];
                x[j]          = a + b;
                x[j + h_size] = a - b;
            }
        }
    }
}

inline void ds4_turbo_dequant_block(device const uchar* src, thread float* dst, uint bits) {
    // First 4 bytes: norm as float
    float norm = *((device const float*)src);
    device const uchar* packed = src + 4;

    if (bits == 2) {
        for (int i = 0; i < 32; i++) {
            uint byte_idx = i / 4;
            uint bit_off = (i % 4) * 2;
            uint val = (uint(packed[byte_idx]) >> bit_off) & 0x3;
            dst[i] = ds4_turbo2_centroids[val];
        }
    } else if (bits == 3) {
        for (int i = 0; i < 32; i++) {
            uint bit_pos = i * 3;
            uint byte_idx = bit_pos / 8;
            uint bit_off = bit_pos % 8;
            uint val = (uint(packed[byte_idx]) >> bit_off);
            if (bit_off > 5) {
                val |= uint(packed[byte_idx + 1]) << (8 - bit_off);
            }
            dst[i] = ds4_turbo3_centroids[val & 0x7];
        }
    } else { // bits == 4
        for (int i = 0; i < 32; i++) {
            uint byte_idx = i / 2;
            uint nibble = (i % 2 == 0) ? (uint(packed[byte_idx]) & 0xF)
                                        : (uint(packed[byte_idx]) >> 4);
            dst[i] = ds4_turbo4_centroids[nibble];
        }
    }

    // Inverse WHT + rescale
    ds4_wht32(dst);
    float s = norm / 32.0;
    for (int i = 0; i < 32; i++) dst[i] *= s;
}

kernel void sdpa_fa2_turbo_hd512(
    device const float* Q,           // [nh * hd]
    device const uchar* K_cache,     // turbo-packed or f32 KV cache
    device const uchar* V_cache,     // turbo-packed or f32 KV cache
    device float* output,            // [nh * hd]
    constant uint& nh,
    constant uint& nkv,
    constant uint& hd,
    constant uint& sl,
    constant float& scale,
    constant uint& bits_k,           // 0=f32, 2/3/4=turbo, 8=q8_0
    constant uint& bits_v,
    constant uint& block_bytes_k,
    constant uint& block_bytes_v,
    uint h     [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]],
    uint tg_sz [[threads_per_threadgroup]])
{
    if (h >= nh) return;

    uint hpg = nh / nkv;
    uint kvh = h / hpg;
    uint kvd = nkv * hd;
    uint num_blocks = (sl + ds4_sdpa_block_size - 1) / ds4_sdpa_block_size;

    threadgroup float q_local[ds4_sdpa_max_hd];
    threadgroup float kv_block[ds4_sdpa_block_size * ds4_sdpa_max_hd];
    threadgroup float scores[ds4_sdpa_block_size];
    threadgroup float shared[8];

    for (uint d = tid; d < hd; d += tg_sz) {
        q_local[d] = Q[h * hd + d];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float m_i = -INFINITY;
    float l_i = 0.0f;
    threadgroup float out_acc[ds4_sdpa_max_hd];
    for (uint d = tid; d < hd; d += tg_sz) {
        out_acc[d] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint block = 0; block < num_blocks; block++) {
        uint block_start = block * ds4_sdpa_block_size;
        uint block_len = min(ds4_sdpa_block_size, sl - block_start);

        // Load K block with dequant
        for (uint t = tid; t < block_len; t += tg_sz) {
            uint t_global = block_start + t;
            if (bits_k == 0) {
                device const float* K_f32 = (device const float*)K_cache;
                uint k_base = t_global * kvd + kvh * hd;
                for (uint d = 0; d < hd; d++) {
                    kv_block[t * hd + d] = K_f32[k_base + d];
                }
            } else if (bits_k == 8) {
                uint elem_base = t_global * kvd + kvh * hd;
                uint n_q8_blocks = hd / 32;
                for (uint blk = 0; blk < n_q8_blocks; blk++) {
                    uint elem_idx = elem_base + blk * 32;
                    uint q8_block_idx = elem_idx / 32;
                    uint byte_off = q8_block_idx * 34;
                    device const uchar* bp = K_cache + byte_off;
                    float s = float(*((device const half*)bp));
                    for (uint d = 0; d < 32; d++) {
                        kv_block[t * hd + blk * 32 + d] = s * float(((device const char*)(bp + 2))[d]);
                    }
                }
            } else {
                uint elem_base = t_global * kvd + kvh * hd;
                uint n_turbo_blocks = hd / 32;
                for (uint blk = 0; blk < n_turbo_blocks; blk++) {
                    uint elem_idx = elem_base + blk * 32;
                    uint turbo_block_idx = elem_idx / 32;
                    uint byte_off = turbo_block_idx * block_bytes_k;
                    float dequant_buf[32];
                    ds4_turbo_dequant_block(K_cache + byte_off, dequant_buf, bits_k);
                    for (uint d = 0; d < 32; d++) {
                        kv_block[t * hd + blk * 32 + d] = dequant_buf[d];
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // QK scores
        for (uint t = tid; t < block_len; t += tg_sz) {
            float dot_val = 0.0f;
            for (uint d = 0; d < hd; d++) {
                dot_val += q_local[d] * kv_block[t * hd + d];
            }
            scores[t] = dot_val * scale;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Online softmax max reduction
        uint simd_lane  = tid % 32;
        uint simd_group = tid / 32;
        uint num_sg = (tg_sz + 31) / 32;

        float block_max = -INFINITY;
        for (uint t = tid; t < block_len; t += tg_sz) {
            block_max = max(block_max, scores[t]);
        }
        block_max = simd_max(block_max);
        if (simd_lane == 0) shared[simd_group] = block_max;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid < num_sg) block_max = shared[tid]; else block_max = -INFINITY;
        if (tid < 32) {
            block_max = simd_max(block_max);
            if (tid == 0) shared[0] = block_max;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float m_new = shared[0];

        float m_prev = m_i;
        m_i = max(m_i, m_new);
        float rescale_factor = exp(m_prev - m_i);
        l_i *= rescale_factor;
        for (uint d = tid; d < hd; d += tg_sz) {
            out_acc[d] *= rescale_factor;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float local_sum = 0.0f;
        for (uint t = tid; t < block_len; t += tg_sz) {
            float v = exp(scores[t] - m_i);
            scores[t] = v;
            local_sum += v;
        }
        local_sum = simd_sum(local_sum);
        if (simd_lane == 0) shared[simd_group] = local_sum;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid < num_sg) local_sum = shared[tid]; else local_sum = 0.0f;
        if (tid < 32) {
            local_sum = simd_sum(local_sum);
            if (tid == 0) shared[0] = local_sum;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        l_i += shared[0];

        // Load V block with dequant
        for (uint t = tid; t < block_len; t += tg_sz) {
            if (scores[t] < ds4_sparse_v_threshold) continue;
            uint t_global = block_start + t;
            if (bits_v == 0) {
                device const float* V_f32 = (device const float*)V_cache;
                uint v_base = t_global * kvd + kvh * hd;
                for (uint d = 0; d < hd; d++) {
                    kv_block[t * hd + d] = V_f32[v_base + d];
                }
            } else if (bits_v == 8) {
                uint elem_base = t_global * kvd + kvh * hd;
                uint n_q8_blocks = hd / 32;
                for (uint blk = 0; blk < n_q8_blocks; blk++) {
                    uint elem_idx = elem_base + blk * 32;
                    uint q8_block_idx = elem_idx / 32;
                    uint byte_off = q8_block_idx * 34;
                    device const uchar* bp = V_cache + byte_off;
                    float s = float(*((device const half*)bp));
                    for (uint d = 0; d < 32; d++) {
                        kv_block[t * hd + blk * 32 + d] = s * float(((device const char*)(bp + 2))[d]);
                    }
                }
            } else {
                uint elem_base = t_global * kvd + kvh * hd;
                uint n_turbo_blocks = hd / 32;
                for (uint blk = 0; blk < n_turbo_blocks; blk++) {
                    uint elem_idx = elem_base + blk * 32;
                    uint turbo_block_idx = elem_idx / 32;
                    uint byte_off = turbo_block_idx * block_bytes_v;
                    float dequant_buf[32];
                    ds4_turbo_dequant_block(V_cache + byte_off, dequant_buf, bits_v);
                    for (uint d = 0; d < 32; d++) {
                        kv_block[t * hd + blk * 32 + d] = dequant_buf[d];
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Accumulate V
        for (uint d = tid; d < hd; d += tg_sz) {
            float acc = 0.0f;
            for (uint t = 0; t < block_len; t++) {
                if (scores[t] < ds4_sparse_v_threshold) continue;
                acc += scores[t] * kv_block[t * hd + d];
            }
            out_acc[d] += acc;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Final normalize
    const float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
    for (uint d = tid; d < hd; d += tg_sz) {
        output[h * hd + d] = out_acc[d] * inv_l;
    }
}

