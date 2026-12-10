// Batched prefill and verify: Y[n_tok × n_out] = X[n_tok × n_in] @ W[n_out × n_in]^T
//
// gemm_q4_0: one threadgroup per output row, 256 threads, looping over the
// tokens. gemm_nt_*: the multi-token GEMV below.

// ── Q4_0 GEMM ────────────────────────────────────────────────

kernel void gemm_q4_0(
    device const float* X       [[buffer(0)]],
    device const uchar* W       [[buffer(1)]],
    device float* Y             [[buffer(2)]],
    constant uint& n_out        [[buffer(3)]],
    constant uint& n_in         [[buffer(4)]],
    constant uint& n_tok        [[buffer(5)]],
    uint tgid     [[threadgroup_position_in_grid]],
    uint tid      [[thread_index_in_threadgroup]],
    uint tg_size  [[threads_per_threadgroup]])
{
    if (tgid >= n_out) return;
    // Round up: nb is also the row stride, so truncating it for an n_in off a
    // 32 multiple walked every later row into the previous row's blocks.
    uint nb = (n_in + 31) / 32;

    for (uint t = 0; t < n_tok; t++) {
        float sum = 0.0f;
        for (uint b = tid; b < nb; b += tg_size) {
            device const uchar* blk_ptr = W + (tgid * nb + b) * 18;
            half d = *(device const half*)blk_ptr;
            float scale = float(d);
            device const uchar* qs = blk_ptr + 2;
            device const float* x_block = X + t * n_in + b * 32;
            // Past the end of this token's row sits the next
            // token's, so the tail block has to stop at the real width. Q4_0
            // interleaves lanes j and j+16 in one byte, so each half is
            // bounded separately.
            uint lanes = min(32u, n_in - b * 32);

            float block_sum = 0.0f;
            for (uint j = 0; j < 16; j++) {
                uchar byte = qs[j];
                if (j < lanes) {
                    block_sum += x_block[j] * float(int(byte & 0xF) - 8);
                }
                if (j + 16 < lanes) {
                    block_sum += x_block[j + 16] * float(int(byte >> 4) - 8);
                }
            }
            sum += block_sum * scale;
        }

        threadgroup float shared[8];
        sum = threadgroup_reduce_sum(sum, shared, tid, tg_size);
        if (tid == 0) Y[t * n_out + tgid] = sum;
        if (t + 1 < n_tok) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// ── Multi-token GEMV (n_tok <= NT) ───────────────────────────
// Y[t * n + row] = W[row] . X[t * xs ..][0..k] for t < nt. kq_nr simdgroups per
// threadgroup; a lane group (nt_lanes over the row's units) owns GEMM_NR
// consecutive rows. Each x float4 is loaded once per token and applied to
// all GEMM_NR rows, each dequantized weight once and applied to all nt
// tokens, so nt tokens cost about one weight read instead of nt.
// NT x GEMM_NR accumulators per lane. Every kernel is instantiated for
// NT = 4 (gemm_nt4_*) and, except Q5_K/Q6_K, 8 (gemm_nt8_*): token slots past nt still compute
// (a guard on them spills the accumulators), so short batches take NT = 4.
constant uint GEMM_NR = 2;

inline uint nt_lanes(uint units) {
    uint w = 32;
    while (w > 1 && w / 2 >= units) w /= 2;
    return w;
}

// Reduce each (row, token) sum across the w lanes of a group and store it.
template <uint NT>
inline void nt_store(thread float (&sum)[GEMM_NR][NT], device float* Y,
                     uint n, uint row0, uint nt, uint w, uint li) {
    for (uint r = 0; r < GEMM_NR; r++) {
        for (uint t = 0; t < NT; t++) {
            float s = sum[r][t];
            for (uint off = w / 2; off > 0; off >>= 1) s += simd_shuffle_xor(s, off);
            if (li == 0 && t < nt && row0 + r < n) Y[t * n + row0 + r] = s;
        }
    }
}

// Load x[t * xs + base ..][0..4] for every token; dead tokens re-read the last live row.
template <uint NT>
inline void nt_load_x(device const float* X, uint xs, uint base, uint nt, thread float4 (&xv)[NT]) {
    for (uint t = 0; t < NT; t++) xv[t] = *(device const float4*)(X + min(t, nt - 1) * xs + base);
}

template <uint NT>
inline void nt_fma(thread float (&acc)[NT], thread const float4 (&xv)[NT], float4 wv) {
    for (uint t = 0; t < NT; t++) acc[t] += dot(xv[t], wv);
}

// Scalar tail: weight `wv` at element `j` (j < k checked by the caller).
template <uint NT>
inline void nt_fma1(thread float (&acc)[NT], device const float* X, uint xs, uint j, uint nt, float wv) {
    for (uint t = 0; t < NT; t++) acc[t] += X[min(t, nt - 1) * xs + j] * wv;
}

#define NT_PROLOGUE(UNITS)                                                 \
    const uint w = nt_lanes(UNITS);                                        \
    const uint row0 = ((tgid * kq_nr + sg) * (32 / w) + lane / w) * GEMM_NR; \
    const uint li = lane % w;                                              \
    if (row0 >= n) return;                                                 \
    float sum[GEMM_NR][NT];                                           \
    for (uint r = 0; r < GEMM_NR; r++)                                     \
        for (uint t = 0; t < NT; t++) sum[r][t] = 0.0f;

template <uint NT>
kernel void gemm_nt_q4_k(
    device const float* X [[buffer(0)]],
    device const uchar* W [[buffer(1)]],
    device float* Y       [[buffer(2)]],
    constant uint& n      [[buffer(3)]],
    constant uint& k      [[buffer(4)]],
    constant uint& nt     [[buffer(5)]],
    constant uint& xs          [[buffer(6)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint nb = (k + 255) / 256;
    NT_PROLOGUE(nb * 4)
    for (uint u = li; u < nb * 4; u += w) {
        const uint b = u >> 2;
        const uint g = u & 3;
        const uint base = b * 256 + g * 64;
        float a_lo[GEMM_NR], a_hi[GEMM_NR], b_lo[GEMM_NR], b_hi[GEMM_NR];
        device const uchar* q[GEMM_NR];
        for (uint r = 0; r < GEMM_NR; r++) {
            device const uchar* bp = W + (min(row0 + r, n - 1) * nb + b) * 144;
            const float d    = float(as_type<half>(ushort(bp[0] | (uint(bp[1]) << 8))));
            const float dmin = float(as_type<half>(ushort(bp[2] | (uint(bp[3]) << 8))));
            uint sc_lo, m_lo, sc_hi, m_hi;
            getScaleMinK4(2 * g, bp + 4, sc_lo, m_lo);
            getScaleMinK4(2 * g + 1, bp + 4, sc_hi, m_hi);
            a_lo[r] = d * float(sc_lo); a_hi[r] = d * float(sc_hi);
            b_lo[r] = dmin * float(m_lo); b_hi[r] = dmin * float(m_hi);
            q[r] = bp + 16 + 32 * g;
        }
        if (base + 64 <= k) {
            for (uint i = 0; i < 32; i += 4) {
                float4 xv[NT];
                nt_load_x(X, xs, base + i, nt, xv);
                for (uint r = 0; r < GEMM_NR; r++) {
                    const uchar4 qb = uchar4(*(device const packed_uchar4*)(q[r] + i));
                    nt_fma(sum[r], xv, a_lo[r] * float4(qb & uchar4(0xF)) - b_lo[r]);
                }
                nt_load_x(X, xs, base + 32 + i, nt, xv);
                for (uint r = 0; r < GEMM_NR; r++) {
                    const uchar4 qb = uchar4(*(device const packed_uchar4*)(q[r] + i));
                    nt_fma(sum[r], xv, a_hi[r] * float4(qb >> uchar4(4)) - b_hi[r]);
                }
            }
        } else {
            for (uint i = 0; i < 32; i++) {
                for (uint r = 0; r < GEMM_NR; r++) {
                    if (base + i < k) nt_fma1(sum[r], X, xs, base + i, nt, a_lo[r] * float(q[r][i] & 0xF) - b_lo[r]);
                    if (base + 32 + i < k) nt_fma1(sum[r], X, xs, base + 32 + i, nt, a_hi[r] * float(q[r][i] >> 4) - b_hi[r]);
                }
            }
        }
    }
    nt_store(sum, Y, n, row0, nt, w, li);
}

template <uint NT>
kernel void gemm_nt_q5_k(
    device const float* X [[buffer(0)]],
    device const uchar* W [[buffer(1)]],
    device float* Y       [[buffer(2)]],
    constant uint& n      [[buffer(3)]],
    constant uint& k      [[buffer(4)]],
    constant uint& nt     [[buffer(5)]],
    constant uint& xs          [[buffer(6)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint nb = (k + 255) / 256;
    NT_PROLOGUE(nb * 4)
    for (uint u = li; u < nb * 4; u += w) {
        const uint b = u >> 2;
        const uint g = u & 3;
        const uint base = b * 256 + g * 64;
        float a_lo[GEMM_NR], a_hi[GEMM_NR], b_lo[GEMM_NR], b_hi[GEMM_NR];
        device const uchar* q[GEMM_NR];
        device const uchar* qh[GEMM_NR];
        for (uint r = 0; r < GEMM_NR; r++) {
            device const uchar* bp = W + (min(row0 + r, n - 1) * nb + b) * 176;
            const float d    = float(as_type<half>(ushort(bp[0] | (uint(bp[1]) << 8))));
            const float dmin = float(as_type<half>(ushort(bp[2] | (uint(bp[3]) << 8))));
            uint sc_lo, m_lo, sc_hi, m_hi;
            getScaleMinK4(2 * g, bp + 4, sc_lo, m_lo);
            getScaleMinK4(2 * g + 1, bp + 4, sc_hi, m_hi);
            a_lo[r] = d * float(sc_lo); a_hi[r] = d * float(sc_hi);
            b_lo[r] = dmin * float(m_lo); b_hi[r] = dmin * float(m_hi);
            qh[r] = bp + 16;
            q[r] = bp + 48 + 32 * g;
        }
        if (base + 64 <= k) {
            const uchar4 lo_bit = uchar4(1u << (2 * g));
            const uchar4 hi_bit = uchar4(2u << (2 * g));
            for (uint i = 0; i < 32; i += 4) {
                float4 xv[NT];
                nt_load_x(X, xs, base + i, nt, xv);
                for (uint r = 0; r < GEMM_NR; r++) {
                    const uchar4 qb = uchar4(*(device const packed_uchar4*)(q[r] + i));
                    const uchar4 hb = uchar4(*(device const packed_uchar4*)(qh[r] + i));
                    const float4 vl = float4(qb & uchar4(0xF)) + select(float4(0.0f), float4(16.0f), (hb & lo_bit) != uchar4(0));
                    nt_fma(sum[r], xv, a_lo[r] * vl - b_lo[r]);
                }
                nt_load_x(X, xs, base + 32 + i, nt, xv);
                for (uint r = 0; r < GEMM_NR; r++) {
                    const uchar4 qb = uchar4(*(device const packed_uchar4*)(q[r] + i));
                    const uchar4 hb = uchar4(*(device const packed_uchar4*)(qh[r] + i));
                    const float4 vh = float4(qb >> uchar4(4)) + select(float4(0.0f), float4(16.0f), (hb & hi_bit) != uchar4(0));
                    nt_fma(sum[r], xv, a_hi[r] * vh - b_hi[r]);
                }
            }
        } else {
            for (uint i = 0; i < 32; i++) {
                for (uint r = 0; r < GEMM_NR; r++) {
                    const uint vl = (q[r][i] & 0xF) | (((qh[r][i] >> (2 * g)) & 1u) << 4);
                    const uint vh = (q[r][i] >> 4) | (((qh[r][i] >> (2 * g + 1)) & 1u) << 4);
                    if (base + i < k) nt_fma1(sum[r], X, xs, base + i, nt, a_lo[r] * float(vl) - b_lo[r]);
                    if (base + 32 + i < k) nt_fma1(sum[r], X, xs, base + 32 + i, nt, a_hi[r] * float(vh) - b_hi[r]);
                }
            }
        }
    }
    nt_store(sum, Y, n, row0, nt, w, li);
}

template <uint NT>
kernel void gemm_nt_q6_k(
    device const float* X [[buffer(0)]],
    device const uchar* W [[buffer(1)]],
    device float* Y       [[buffer(2)]],
    constant uint& n      [[buffer(3)]],
    constant uint& k      [[buffer(4)]],
    constant uint& nt     [[buffer(5)]],
    constant uint& xs          [[buffer(6)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint nb = (k + 255) / 256;
    NT_PROLOGUE(nb * 4)
    // Unit (b, h, c) as in gemv_q6_k.
    for (uint u = li; u < nb * 4; u += w) {
        const uint b = u >> 2;
        const uint h = (u >> 1) & 1;
        const uint c = u & 1;
        const uint base = b * 256 + 128 * h;
        float s1[GEMM_NR], s2[GEMM_NR], s3[GEMM_NR], s4[GEMM_NR];
        device const uchar* ql[GEMM_NR];
        device const uchar* qh[GEMM_NR];
        for (uint r = 0; r < GEMM_NR; r++) {
            device const uchar* bp = W + (min(row0 + r, n - 1) * nb + b) * 210;
            const float d = float(as_type<half>(ushort(bp[208] | (uint(bp[209]) << 8))));
            device const char* sc = (device const char*)(bp + 192 + 8 * h);
            s1[r] = d * float(sc[c]); s2[r] = d * float(sc[c + 2]);
            s3[r] = d * float(sc[c + 4]); s4[r] = d * float(sc[c + 6]);
            ql[r] = bp + 64 * h;
            qh[r] = bp + 128 + 32 * h;
        }
        if (base + 128 <= k) {
            // One 32-element row of x at a time: four live float4 per token
            // instead of sixteen keeps the kernel off the register limit.
            for (uint l = 16 * c; l < 16 * c + 16; l += 4) {
                float4 xv[NT];
                nt_load_x(X, xs, base + l, nt, xv);
                for (uint r = 0; r < GEMM_NR; r++) {
                    const uchar4 q0 = uchar4(*(device const packed_uchar4*)(ql[r] + l));
                    const uchar4 hb = uchar4(*(device const packed_uchar4*)(qh[r] + l));
                    nt_fma(sum[r], xv, s1[r] * (float4((q0 & uchar4(0xF)) | ((hb & uchar4(3)) << uchar4(4))) - 32.0f));
                }
                nt_load_x(X, xs, base + l + 32, nt, xv);
                for (uint r = 0; r < GEMM_NR; r++) {
                    const uchar4 q1 = uchar4(*(device const packed_uchar4*)(ql[r] + l + 32));
                    const uchar4 hb = uchar4(*(device const packed_uchar4*)(qh[r] + l));
                    nt_fma(sum[r], xv, s2[r] * (float4((q1 & uchar4(0xF)) | (((hb >> uchar4(2)) & uchar4(3)) << uchar4(4))) - 32.0f));
                }
                nt_load_x(X, xs, base + l + 64, nt, xv);
                for (uint r = 0; r < GEMM_NR; r++) {
                    const uchar4 q0 = uchar4(*(device const packed_uchar4*)(ql[r] + l));
                    const uchar4 hb = uchar4(*(device const packed_uchar4*)(qh[r] + l));
                    nt_fma(sum[r], xv, s3[r] * (float4((q0 >> uchar4(4)) | (((hb >> uchar4(4)) & uchar4(3)) << uchar4(4))) - 32.0f));
                }
                nt_load_x(X, xs, base + l + 96, nt, xv);
                for (uint r = 0; r < GEMM_NR; r++) {
                    const uchar4 q1 = uchar4(*(device const packed_uchar4*)(ql[r] + l + 32));
                    const uchar4 hb = uchar4(*(device const packed_uchar4*)(qh[r] + l));
                    nt_fma(sum[r], xv, s4[r] * (float4((q1 >> uchar4(4)) | (((hb >> uchar4(6)) & uchar4(3)) << uchar4(4))) - 32.0f));
                }
            }
        } else {
            for (uint l = 16 * c; l < 16 * c + 16; l++) {
                for (uint r = 0; r < GEMM_NR; r++) {
                    const uchar a = ql[r][l], a2 = ql[r][l + 32], hb = qh[r][l];
                    if (base + l < k) nt_fma1(sum[r], X, xs, base + l, nt, s1[r] * float(int((a & 0xF) | ((hb & 3u) << 4)) - 32));
                    if (base + l + 32 < k) nt_fma1(sum[r], X, xs, base + l + 32, nt, s2[r] * float(int((a2 & 0xF) | (((hb >> 2) & 3u) << 4)) - 32));
                    if (base + l + 64 < k) nt_fma1(sum[r], X, xs, base + l + 64, nt, s3[r] * float(int((a >> 4) | (((hb >> 4) & 3u) << 4)) - 32));
                    if (base + l + 96 < k) nt_fma1(sum[r], X, xs, base + l + 96, nt, s4[r] * float(int((a2 >> 4) | (((hb >> 6) & 3u) << 4)) - 32));
                }
            }
        }
    }
    nt_store(sum, Y, n, row0, nt, w, li);
}

template <uint NT>
kernel void gemm_nt_q8_0(
    device const float* X      [[buffer(0)]],
    device const block_q8_0* W [[buffer(1)]],
    device float* Y            [[buffer(2)]],
    constant uint& n           [[buffer(3)]],
    constant uint& k           [[buffer(4)]],
    constant uint& nt          [[buffer(5)]],
    constant uint& xs          [[buffer(6)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint nb = (k + 31) / 32;
    NT_PROLOGUE(nb)
    for (uint b = li; b < nb; b += w) {
        const uint base = b * 32;
        float d[GEMM_NR];
        device const char* qs[GEMM_NR];
        for (uint r = 0; r < GEMM_NR; r++) {
            device const block_q8_0& blk = W[min(row0 + r, n - 1) * nb + b];
            d[r] = float(blk.d);
            qs[r] = blk.qs;
        }
        if (base + 32 <= k) {
            for (uint j = 0; j < 32; j += 4) {
                float4 xv[NT];
                nt_load_x(X, xs, base + j, nt, xv);
                for (uint r = 0; r < GEMM_NR; r++) {
                    nt_fma(sum[r], xv, d[r] * float4(char4(*(device const packed_char4*)(qs[r] + j))));
                }
            }
        } else {
            for (uint j = 0; base + j < k; j++) {
                for (uint r = 0; r < GEMM_NR; r++) nt_fma1(sum[r], X, xs, base + j, nt, d[r] * float(qs[r][j]));
            }
        }
    }
    nt_store(sum, Y, n, row0, nt, w, li);
}

// F32 and BF16: 32-element units. Scalar weight reads: k need not be a
// multiple of 4 and BF16 SafeTensors rows may be unaligned.
inline float nt_dense_w(device const uchar* W, uint idx, bool bf16) {
    return bf16 ? read_bf16(W, idx) : ((device const float*)W)[idx];
}

template <uint NT>
inline void gemm_nt_dense(device const float* X, device const uchar* W, device float* Y,
                          uint n, uint k, uint nt, uint xs, uint tgid, uint sg, uint lane, bool bf16) {
    const uint units = (k + 31) / 32;
    NT_PROLOGUE(units)
    uint rows[GEMM_NR];
    for (uint r = 0; r < GEMM_NR; r++) rows[r] = min(row0 + r, n - 1) * k;
    for (uint u = li; u < units; u += w) {
        const uint base = u * 32;
        if (base + 32 <= k) {
            for (uint j = base; j < base + 32; j += 4) {
                float4 xv[NT];
                nt_load_x(X, xs, j, nt, xv);
                for (uint r = 0; r < GEMM_NR; r++) {
                    const float4 wv = float4(nt_dense_w(W, rows[r] + j, bf16), nt_dense_w(W, rows[r] + j + 1, bf16),
                                             nt_dense_w(W, rows[r] + j + 2, bf16), nt_dense_w(W, rows[r] + j + 3, bf16));
                    nt_fma(sum[r], xv, wv);
                }
            }
        } else {
            for (uint j = base; j < k; j++) {
                for (uint r = 0; r < GEMM_NR; r++) nt_fma1(sum[r], X, xs, j, nt, nt_dense_w(W, rows[r] + j, bf16));
            }
        }
    }
    nt_store(sum, Y, n, row0, nt, w, li);
}

template <uint NT>
kernel void gemm_nt_f32(
    device const float* X [[buffer(0)]],
    device const uchar* W [[buffer(1)]],
    device float* Y       [[buffer(2)]],
    constant uint& n      [[buffer(3)]],
    constant uint& k      [[buffer(4)]],
    constant uint& nt     [[buffer(5)]],
    constant uint& xs          [[buffer(6)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    gemm_nt_dense<NT>(X, W, Y, n, k, nt, xs, tgid, sg, lane, false);
}

template <uint NT>
kernel void gemm_nt_bf16(
    device const float* X [[buffer(0)]],
    device const uchar* W [[buffer(1)]],
    device float* Y       [[buffer(2)]],
    constant uint& n      [[buffer(3)]],
    constant uint& k      [[buffer(4)]],
    constant uint& nt     [[buffer(5)]],
    constant uint& xs          [[buffer(6)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    gemm_nt_dense<NT>(X, W, Y, n, k, nt, xs, tgid, sg, lane, true);
}

// Pipelines gemm_nt4_<dtype> and gemm_nt8_<dtype> (metal.zig gemmStrided).
template [[host_name("gemm_nt4_q4_k")]] kernel void gemm_nt_q4_k<4>(device const float* X [[buffer(0)]], device const uchar* W [[buffer(1)]], device float* Y [[buffer(2)]], constant uint& n [[buffer(3)]], constant uint& k [[buffer(4)]], constant uint& nt [[buffer(5)]], constant uint& xs [[buffer(6)]], uint tgid [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]);
template [[host_name("gemm_nt8_q4_k")]] kernel void gemm_nt_q4_k<8>(device const float* X [[buffer(0)]], device const uchar* W [[buffer(1)]], device float* Y [[buffer(2)]], constant uint& n [[buffer(3)]], constant uint& k [[buffer(4)]], constant uint& nt [[buffer(5)]], constant uint& xs [[buffer(6)]], uint tgid [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]);
template [[host_name("gemm_nt4_q5_k")]] kernel void gemm_nt_q5_k<4>(device const float* X [[buffer(0)]], device const uchar* W [[buffer(1)]], device float* Y [[buffer(2)]], constant uint& n [[buffer(3)]], constant uint& k [[buffer(4)]], constant uint& nt [[buffer(5)]], constant uint& xs [[buffer(6)]], uint tgid [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]);
template [[host_name("gemm_nt4_q6_k")]] kernel void gemm_nt_q6_k<4>(device const float* X [[buffer(0)]], device const uchar* W [[buffer(1)]], device float* Y [[buffer(2)]], constant uint& n [[buffer(3)]], constant uint& k [[buffer(4)]], constant uint& nt [[buffer(5)]], constant uint& xs [[buffer(6)]], uint tgid [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]);
template [[host_name("gemm_nt4_q8_0")]] kernel void gemm_nt_q8_0<4>(device const float* X [[buffer(0)]], device const block_q8_0* W [[buffer(1)]], device float* Y [[buffer(2)]], constant uint& n [[buffer(3)]], constant uint& k [[buffer(4)]], constant uint& nt [[buffer(5)]], constant uint& xs [[buffer(6)]], uint tgid [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]);
template [[host_name("gemm_nt8_q8_0")]] kernel void gemm_nt_q8_0<8>(device const float* X [[buffer(0)]], device const block_q8_0* W [[buffer(1)]], device float* Y [[buffer(2)]], constant uint& n [[buffer(3)]], constant uint& k [[buffer(4)]], constant uint& nt [[buffer(5)]], constant uint& xs [[buffer(6)]], uint tgid [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]);
template [[host_name("gemm_nt4_f32")]] kernel void gemm_nt_f32<4>(device const float* X [[buffer(0)]], device const uchar* W [[buffer(1)]], device float* Y [[buffer(2)]], constant uint& n [[buffer(3)]], constant uint& k [[buffer(4)]], constant uint& nt [[buffer(5)]], constant uint& xs [[buffer(6)]], uint tgid [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]);
template [[host_name("gemm_nt8_f32")]] kernel void gemm_nt_f32<8>(device const float* X [[buffer(0)]], device const uchar* W [[buffer(1)]], device float* Y [[buffer(2)]], constant uint& n [[buffer(3)]], constant uint& k [[buffer(4)]], constant uint& nt [[buffer(5)]], constant uint& xs [[buffer(6)]], uint tgid [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]);
template [[host_name("gemm_nt4_bf16")]] kernel void gemm_nt_bf16<4>(device const float* X [[buffer(0)]], device const uchar* W [[buffer(1)]], device float* Y [[buffer(2)]], constant uint& n [[buffer(3)]], constant uint& k [[buffer(4)]], constant uint& nt [[buffer(5)]], constant uint& xs [[buffer(6)]], uint tgid [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]);
template [[host_name("gemm_nt8_bf16")]] kernel void gemm_nt_bf16<8>(device const float* X [[buffer(0)]], device const uchar* W [[buffer(1)]], device float* Y [[buffer(2)]], constant uint& n [[buffer(3)]], constant uint& k [[buffer(4)]], constant uint& nt [[buffer(5)]], constant uint& xs [[buffer(6)]], uint tgid [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]);
