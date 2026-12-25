//! CPU GEMV kernel for Q6_K quantization.
//! 256 values per super-block, 210 bytes.
//! 2-row batching with V8 SIMD for full chunks.

const std = @import("std");
const quant = @import("../../../ops/quant.zig");
const sparsity = @import("activation_sparsity.zig");
const prefetch = @import("prefetch.zig");
const V8 = @Vector(8, f32);
const v8zero: V8 = @splat(0.0);

// Q6_K block layout offsets (total block = 210 bytes).
// [0..128): ql, low 4 bits per element (128 bytes for 256 elements)
// [128..192): qh, high 2 bits per element (64 bytes)
// [192..208): sc, scales (16 signed bytes)
// [208..210): d, super-block scale (f16)
const q6_k_ql_chunk_bytes: usize = 64;
const q6_k_qh_offset: usize = 128;
const q6_k_qh_chunk_bytes: usize = 32;
const q6_k_sc_offset: usize = 192;
const q6_k_sc_chunk_bytes: usize = 8;
const q6_k_d_offset: usize = 208;

/// Elements per half super-block chunk (256 / 2).
const chunk_elems = quant.quant_super_block_elems / 2;
/// Q6_K dequant bias: 6-bit unsigned [0..63] centered to signed [-32..31].
const q6_k_dequant_bias: i8 = -32;
/// Mask for extracting 2-bit high-order field from qh byte.
const qh_2bit_mask: u8 = 3;

const V8u = @Vector(8, u8);
const V8i16 = @Vector(8, i16);
const nib_mask: V8u = @splat(0x0F);
const qh_mask: V8u = @splat(qh_2bit_mask);
const shift2: @Vector(8, u3) = @splat(2);
const shift4: @Vector(8, u3) = @splat(4);
const shift6: @Vector(8, u3) = @splat(6);
const q6_bias_v: V8i16 = @splat(q6_k_dequant_bias);

/// Unpack 8 low-nibble + 2-bit high values into centered signed [-32..31] V8 floats.
inline fn unpackQ6(ql_v: V8u, qh_v: V8u, comptime is_hi_nib: bool, comptime qh_shift: @Vector(8, u3)) V8 {
    const nib: V8u = if (is_hi_nib) (ql_v >> shift4) else (ql_v & nib_mask);
    const hi: V8u = ((qh_v >> qh_shift) & qh_mask) << shift4;
    return @floatFromInt(@as(V8i16, @intCast(nib | hi)) + q6_bias_v);
}

/// Q6_K GEMV: y = W @ x. 2-row batched with V8 SIMD using a caller-computed BlockMask.
pub fn gemvQ6_KMasked(x: [*]const f32, w: [*]const u8, y: [*]f32, n: usize, k: usize, mask: *const sparsity.BlockMask) void {
    const bpb = quant.q6_k_block_bytes;
    const bs = quant.quant_super_block_elems;
    const nb = (k + bs - 1) / bs;
    const row_bytes = nb * bpb;

    // Process 2 rows at a time for x-vector cache reuse.
    var row: usize = 0;
    while (row + 2 <= n) : (row += 2) {
        var sum0: V8 = v8zero;
        var sum1: V8 = v8zero;
        const rp0 = w + row * row_bytes;
        const rp1 = w + (row + 1) * row_bytes;

        for (0..nb) |b| {
            // See gemv_q4_0: non-temporal on the weight stream, temporal on the
            // activations, issued ahead of the sparse skip.
            prefetch.weightBlock(rp0, b, bpb);
            prefetch.weightBlock(rp1, b, bpb);
            prefetch.activation(x, (b + 1) * bs);
            if (mask.isSparse(b)) continue;

            const bp0 = rp0 + b * bpb;
            const bp1 = rp1 + b * bpb;
            const d_0: f32 = @floatCast(@as(f16, @bitCast(std.mem.readInt(u16, bp0[q6_k_d_offset..][0..2], .little))));
            const d_1: f32 = @floatCast(@as(f16, @bitCast(std.mem.readInt(u16, bp1[q6_k_d_offset..][0..2], .little))));
            const bk = b * bs;

            inline for (0..2) |chunk| {
                const ql0 = bp0 + chunk * q6_k_ql_chunk_bytes;
                const ql1 = bp1 + chunk * q6_k_ql_chunk_bytes;
                const qh0 = bp0 + q6_k_qh_offset + chunk * q6_k_qh_chunk_bytes;
                const qh1 = bp1 + q6_k_qh_offset + chunk * q6_k_qh_chunk_bytes;
                const sc0: [*]const i8 = @ptrCast(bp0 + q6_k_sc_offset + chunk * q6_k_sc_chunk_bytes);
                const sc1: [*]const i8 = @ptrCast(bp1 + q6_k_sc_offset + chunk * q6_k_sc_chunk_bytes);
                const base = bk + chunk * chunk_elems;

                if (base + chunk_elems - 1 < k) {
                    // Hoist scale splats to the 16-element `is = l_start / 16` boundary.
                    inline for (0..2) |is| {
                        const ds0_q1: V8 = @splat(d_0 * @as(f32, @floatFromInt(sc0[is + 0])));
                        const ds0_q2: V8 = @splat(d_0 * @as(f32, @floatFromInt(sc0[is + 2])));
                        const ds0_q3: V8 = @splat(d_0 * @as(f32, @floatFromInt(sc0[is + 4])));
                        const ds0_q4: V8 = @splat(d_0 * @as(f32, @floatFromInt(sc0[is + 6])));
                        const ds1_q1: V8 = @splat(d_1 * @as(f32, @floatFromInt(sc1[is + 0])));
                        const ds1_q2: V8 = @splat(d_1 * @as(f32, @floatFromInt(sc1[is + 2])));
                        const ds1_q3: V8 = @splat(d_1 * @as(f32, @floatFromInt(sc1[is + 4])));
                        const ds1_q4: V8 = @splat(d_1 * @as(f32, @floatFromInt(sc1[is + 6])));

                        inline for (0..2) |sub| {
                            const l_start = is * 16 + sub * 8;
                            const xv0: V8 = x[base + l_start ..][0..8].*;
                            const xv1: V8 = x[base + l_start + 32 ..][0..8].*;
                            const xv2: V8 = x[base + l_start + 64 ..][0..8].*;
                            const xv3: V8 = x[base + l_start + 96 ..][0..8].*;

                            const ql0_a: V8u = ql0[l_start..][0..8].*;
                            const ql0_b: V8u = ql0[l_start + 32 ..][0..8].*;
                            const qh0_v: V8u = qh0[l_start..][0..8].*;
                            sum0 = @mulAdd(V8, xv0 * ds0_q1, unpackQ6(ql0_a, qh0_v, false, @splat(0)), sum0);
                            sum0 = @mulAdd(V8, xv1 * ds0_q2, unpackQ6(ql0_b, qh0_v, false, shift2), sum0);
                            sum0 = @mulAdd(V8, xv2 * ds0_q3, unpackQ6(ql0_a, qh0_v, true, shift4), sum0);
                            sum0 = @mulAdd(V8, xv3 * ds0_q4, unpackQ6(ql0_b, qh0_v, true, shift6), sum0);

                            const ql1_a: V8u = ql1[l_start..][0..8].*;
                            const ql1_b: V8u = ql1[l_start + 32 ..][0..8].*;
                            const qh1_v: V8u = qh1[l_start..][0..8].*;
                            sum1 = @mulAdd(V8, xv0 * ds1_q1, unpackQ6(ql1_a, qh1_v, false, @splat(0)), sum1);
                            sum1 = @mulAdd(V8, xv1 * ds1_q2, unpackQ6(ql1_b, qh1_v, false, shift2), sum1);
                            sum1 = @mulAdd(V8, xv2 * ds1_q3, unpackQ6(ql1_a, qh1_v, true, shift4), sum1);
                            sum1 = @mulAdd(V8, xv3 * ds1_q4, unpackQ6(ql1_b, qh1_v, true, shift6), sum1);
                        }
                    }
                } else {
                    // Partial chunk, scalar fallback
                    var s0: f32 = 0.0;
                    var s1: f32 = 0.0;
                    for (0..32) |l| {
                        const is: usize = l / 16;
                        const gi0 = base + l;
                        const gi1 = base + l + 32;
                        const gi2 = base + l + 64;
                        const gi3 = base + l + 96;
                        const q10: i8 = @as(i8, @intCast((ql0[l] & 0x0F) | ((@as(u8, @truncate(qh0[l] >> 0)) & qh_2bit_mask) << 4))) + q6_k_dequant_bias;
                        const q20: i8 = @as(i8, @intCast((ql0[l + 32] & 0x0F) | ((@as(u8, @truncate(qh0[l] >> 2)) & qh_2bit_mask) << 4))) + q6_k_dequant_bias;
                        const q30: i8 = @as(i8, @intCast((ql0[l] >> 4) | ((@as(u8, @truncate(qh0[l] >> 4)) & qh_2bit_mask) << 4))) + q6_k_dequant_bias;
                        const q40: i8 = @as(i8, @intCast((ql0[l + 32] >> 4) | ((@as(u8, @truncate(qh0[l] >> 6)) & qh_2bit_mask) << 4))) + q6_k_dequant_bias;
                        const q11: i8 = @as(i8, @intCast((ql1[l] & 0x0F) | ((@as(u8, @truncate(qh1[l] >> 0)) & qh_2bit_mask) << 4))) + q6_k_dequant_bias;
                        const q21: i8 = @as(i8, @intCast((ql1[l + 32] & 0x0F) | ((@as(u8, @truncate(qh1[l] >> 2)) & qh_2bit_mask) << 4))) + q6_k_dequant_bias;
                        const q31: i8 = @as(i8, @intCast((ql1[l] >> 4) | ((@as(u8, @truncate(qh1[l] >> 4)) & qh_2bit_mask) << 4))) + q6_k_dequant_bias;
                        const q41: i8 = @as(i8, @intCast((ql1[l + 32] >> 4) | ((@as(u8, @truncate(qh1[l] >> 6)) & qh_2bit_mask) << 4))) + q6_k_dequant_bias;
                        if (gi0 < k) {
                            s0 = @mulAdd(f32, x[gi0] * d_0 * @as(f32, @floatFromInt(sc0[is + 0])), @floatFromInt(q10), s0);
                            s1 = @mulAdd(f32, x[gi0] * d_1 * @as(f32, @floatFromInt(sc1[is + 0])), @floatFromInt(q11), s1);
                        }
                        if (gi1 < k) {
                            s0 = @mulAdd(f32, x[gi1] * d_0 * @as(f32, @floatFromInt(sc0[is + 2])), @floatFromInt(q20), s0);
                            s1 = @mulAdd(f32, x[gi1] * d_1 * @as(f32, @floatFromInt(sc1[is + 2])), @floatFromInt(q21), s1);
                        }
                        if (gi2 < k) {
                            s0 = @mulAdd(f32, x[gi2] * d_0 * @as(f32, @floatFromInt(sc0[is + 4])), @floatFromInt(q30), s0);
                            s1 = @mulAdd(f32, x[gi2] * d_1 * @as(f32, @floatFromInt(sc1[is + 4])), @floatFromInt(q31), s1);
                        }
                        if (gi3 < k) {
                            s0 = @mulAdd(f32, x[gi3] * d_0 * @as(f32, @floatFromInt(sc0[is + 6])), @floatFromInt(q40), s0);
                            s1 = @mulAdd(f32, x[gi3] * d_1 * @as(f32, @floatFromInt(sc1[is + 6])), @floatFromInt(q41), s1);
                        }
                    }
                    sum0[0] += s0;
                    sum1[0] += s1;
                }
            }
        }
        y[row] = @reduce(.Add, sum0);
        y[row + 1] = @reduce(.Add, sum1);
    }

    // Remainder: single row with SIMD
    while (row < n) : (row += 1) {
        var sum: V8 = v8zero;
        const rp = w + row * row_bytes;
        for (0..nb) |b| {
            prefetch.weightBlock(rp, b, bpb);
            prefetch.activation(x, (b + 1) * bs);
            if (mask.isSparse(b)) continue;

            const bp = rp + b * bpb;
            const d: f32 = @floatCast(@as(f16, @bitCast(std.mem.readInt(u16, bp[q6_k_d_offset..][0..2], .little))));
            const bk = b * bs;

            inline for (0..2) |chunk| {
                const ql = bp + chunk * q6_k_ql_chunk_bytes;
                const qh = bp + q6_k_qh_offset + chunk * q6_k_qh_chunk_bytes;
                const sc: [*]const i8 = @ptrCast(bp + q6_k_sc_offset + chunk * q6_k_sc_chunk_bytes);
                const base = bk + chunk * chunk_elems;

                if (base + chunk_elems - 1 < k) {
                    inline for (0..2) |is| {
                        const ds_q1: V8 = @splat(d * @as(f32, @floatFromInt(sc[is + 0])));
                        const ds_q2: V8 = @splat(d * @as(f32, @floatFromInt(sc[is + 2])));
                        const ds_q3: V8 = @splat(d * @as(f32, @floatFromInt(sc[is + 4])));
                        const ds_q4: V8 = @splat(d * @as(f32, @floatFromInt(sc[is + 6])));

                        inline for (0..2) |sub| {
                            const l_start = is * 16 + sub * 8;
                            const xv0: V8 = x[base + l_start ..][0..8].*;
                            const xv1: V8 = x[base + l_start + 32 ..][0..8].*;
                            const xv2: V8 = x[base + l_start + 64 ..][0..8].*;
                            const xv3: V8 = x[base + l_start + 96 ..][0..8].*;
                            const ql_a: V8u = ql[l_start..][0..8].*;
                            const ql_b: V8u = ql[l_start + 32 ..][0..8].*;
                            const qh_v: V8u = qh[l_start..][0..8].*;
                            sum = @mulAdd(V8, xv0 * ds_q1, unpackQ6(ql_a, qh_v, false, @splat(0)), sum);
                            sum = @mulAdd(V8, xv1 * ds_q2, unpackQ6(ql_b, qh_v, false, shift2), sum);
                            sum = @mulAdd(V8, xv2 * ds_q3, unpackQ6(ql_a, qh_v, true, shift4), sum);
                            sum = @mulAdd(V8, xv3 * ds_q4, unpackQ6(ql_b, qh_v, true, shift6), sum);
                        }
                    }
                } else {
                    var s: f32 = 0.0;
                    for (0..32) |l| {
                        const is: usize = l / 16;
                        const q1: i8 = @as(i8, @intCast((ql[l] & 0x0F) | ((@as(u8, @truncate(qh[l] >> 0)) & qh_2bit_mask) << 4))) + q6_k_dequant_bias;
                        const q2: i8 = @as(i8, @intCast((ql[l + 32] & 0x0F) | ((@as(u8, @truncate(qh[l] >> 2)) & qh_2bit_mask) << 4))) + q6_k_dequant_bias;
                        const q3: i8 = @as(i8, @intCast((ql[l] >> 4) | ((@as(u8, @truncate(qh[l] >> 4)) & qh_2bit_mask) << 4))) + q6_k_dequant_bias;
                        const q4: i8 = @as(i8, @intCast((ql[l + 32] >> 4) | ((@as(u8, @truncate(qh[l] >> 6)) & qh_2bit_mask) << 4))) + q6_k_dequant_bias;
                        const gi0 = base + l;
                        const gi1 = base + l + 32;
                        const gi2 = base + l + 64;
                        const gi3 = base + l + 96;
                        if (gi0 < k) s = @mulAdd(f32, x[gi0] * d * @as(f32, @floatFromInt(sc[is + 0])), @floatFromInt(q1), s);
                        if (gi1 < k) s = @mulAdd(f32, x[gi1] * d * @as(f32, @floatFromInt(sc[is + 2])), @floatFromInt(q2), s);
                        if (gi2 < k) s = @mulAdd(f32, x[gi2] * d * @as(f32, @floatFromInt(sc[is + 4])), @floatFromInt(q3), s);
                        if (gi3 < k) s = @mulAdd(f32, x[gi3] * d * @as(f32, @floatFromInt(sc[is + 6])), @floatFromInt(q4), s);
                    }
                    sum[0] += s;
                }
            }
        }
        y[row] = @reduce(.Add, sum);
    }
}

/// Q6_K GEMV: y = W @ x. Computes the sparsity mask once and delegates to `gemvQ6_KMasked`.
pub fn gemvQ6_K(x: [*]const f32, w: [*]const u8, y: [*]f32, n: usize, k: usize) void {
    const bs = quant.quant_super_block_elems;
    const nb = (k + bs - 1) / bs;
    const mask = sparsity.blockMask(x, nb, bs, k);
    gemvQ6_KMasked(x, w, y, n, k, &mask);
}

/// Tiled Q6_K GEMM for `T` tokens over `n_rows` output rows: dequantizes each
/// super-block once and accumulates against `T` activation vectors in registers.
pub fn gemmQ6_KRows(
    comptime T: usize,
    x: [*]const f32,
    w: [*]const u8,
    y: [*]f32,
    y_stride: usize,
    n_rows: usize,
    n_in: usize,
) void {
    const bpb = quant.q6_k_block_bytes;
    const bs = quant.quant_super_block_elems;
    const nb = (n_in + bs - 1) / bs;
    const row_bytes = nb * bpb;

    for (0..n_rows) |row| {
        var sum: [T]V8 = @splat(v8zero);
        const rp = w + row * row_bytes;
        for (0..nb) |b| {
            prefetch.weightBlock(rp, b, bpb);
            const bp = rp + b * bpb;
            const d: f32 = @floatCast(@as(f16, @bitCast(std.mem.readInt(u16, bp[q6_k_d_offset..][0..2], .little))));
            const bk = b * bs;
            inline for (0..2) |chunk| {
                const ql = bp + chunk * q6_k_ql_chunk_bytes;
                const qh = bp + q6_k_qh_offset + chunk * q6_k_qh_chunk_bytes;
                const sc: [*]const i8 = @ptrCast(bp + q6_k_sc_offset + chunk * q6_k_sc_chunk_bytes);
                const base = bk + chunk * chunk_elems;
                if (base + chunk_elems - 1 < n_in) {
                    inline for (0..2) |is| {
                        const ds_q1: V8 = @splat(d * @as(f32, @floatFromInt(sc[is + 0])));
                        const ds_q2: V8 = @splat(d * @as(f32, @floatFromInt(sc[is + 2])));
                        const ds_q3: V8 = @splat(d * @as(f32, @floatFromInt(sc[is + 4])));
                        const ds_q4: V8 = @splat(d * @as(f32, @floatFromInt(sc[is + 6])));
                        inline for (0..2) |sub| {
                            const l_start = is * 16 + sub * 8;
                            const ql_a: V8u = ql[l_start..][0..8].*;
                            const ql_b: V8u = ql[l_start + 32 ..][0..8].*;
                            const qh_v: V8u = qh[l_start..][0..8].*;
                            const q1v = unpackQ6(ql_a, qh_v, false, @splat(0));
                            const q2v = unpackQ6(ql_b, qh_v, false, shift2);
                            const q3v = unpackQ6(ql_a, qh_v, true, shift4);
                            const q4v = unpackQ6(ql_b, qh_v, true, shift6);
                            inline for (0..T) |t| {
                                const xb = t * n_in + base + l_start;
                                sum[t] = @mulAdd(V8, @as(V8, x[xb..][0..8].*) * ds_q1, q1v, sum[t]);
                                sum[t] = @mulAdd(V8, @as(V8, x[xb + 32 ..][0..8].*) * ds_q2, q2v, sum[t]);
                                sum[t] = @mulAdd(V8, @as(V8, x[xb + 64 ..][0..8].*) * ds_q3, q3v, sum[t]);
                                sum[t] = @mulAdd(V8, @as(V8, x[xb + 96 ..][0..8].*) * ds_q4, q4v, sum[t]);
                            }
                        }
                    }
                } else {
                    var s: [T]f32 = @splat(0.0);
                    for (0..32) |l| {
                        const is: usize = l / 16;
                        const q1: f32 = @floatFromInt(@as(i8, @intCast((ql[l] & 0x0F) | ((@as(u8, @truncate(qh[l] >> 0)) & qh_2bit_mask) << 4))) + q6_k_dequant_bias);
                        const q2: f32 = @floatFromInt(@as(i8, @intCast((ql[l + 32] & 0x0F) | ((@as(u8, @truncate(qh[l] >> 2)) & qh_2bit_mask) << 4))) + q6_k_dequant_bias);
                        const q3: f32 = @floatFromInt(@as(i8, @intCast((ql[l] >> 4) | ((@as(u8, @truncate(qh[l] >> 4)) & qh_2bit_mask) << 4))) + q6_k_dequant_bias);
                        const q4: f32 = @floatFromInt(@as(i8, @intCast((ql[l + 32] >> 4) | ((@as(u8, @truncate(qh[l] >> 6)) & qh_2bit_mask) << 4))) + q6_k_dequant_bias);
                        const ds1 = d * @as(f32, @floatFromInt(sc[is + 0]));
                        const ds2 = d * @as(f32, @floatFromInt(sc[is + 2]));
                        const ds3 = d * @as(f32, @floatFromInt(sc[is + 4]));
                        const ds4 = d * @as(f32, @floatFromInt(sc[is + 6]));
                        const gi0 = base + l;
                        const gi1 = base + l + 32;
                        const gi2 = base + l + 64;
                        const gi3 = base + l + 96;
                        if (gi0 < n_in) inline for (0..T) |t| {
                            s[t] = @mulAdd(f32, x[t * n_in + gi0] * ds1, q1, s[t]);
                        };
                        if (gi1 < n_in) inline for (0..T) |t| {
                            s[t] = @mulAdd(f32, x[t * n_in + gi1] * ds2, q2, s[t]);
                        };
                        if (gi2 < n_in) inline for (0..T) |t| {
                            s[t] = @mulAdd(f32, x[t * n_in + gi2] * ds3, q3, s[t]);
                        };
                        if (gi3 < n_in) inline for (0..T) |t| {
                            s[t] = @mulAdd(f32, x[t * n_in + gi3] * ds4, q4, s[t]);
                        };
                    }
                    inline for (0..T) |t| sum[t][0] += s[t];
                }
            }
        }
        inline for (0..T) |t| y[t * y_stride + row] = @reduce(.Add, sum[t]);
    }
}

test "gemvQ6_K all zeros" {
    // 2 rows, k=256. 6-bit signed values biased -32.
    // ql=0x00, qh=0xAA → q = (0 | (2<<4)) - 32 = 32 - 32 = 0 for all positions.
    // sc=1 (i8), d=1.0. y = 0.
    const bpb = quant.q6_k_block_bytes; // 210
    var w: [2 * bpb]u8 = undefined;
    for (0..2) |r| {
        const base = r * bpb;
        for (0..128) |i| w[base + i] = 0x00; // ql
        for (128..192) |i| w[base + i] = 0xAA; // qh: bits 10_10_10_10
        for (192..208) |i| w[base + i] = 1; // sc = i8(1)
        w[base + 208] = 0x00;
        w[base + 209] = 0x3C; // d = f16(1.0)
    }
    const bs = quant.quant_super_block_elems;
    var x: [bs]f32 = undefined;
    for (&x) |*v| v.* = 1.0;
    var y: [2]f32 = undefined;
    gemvQ6_K(&x, &w, &y, 2, bs);
    for (0..2) |i| try std.testing.expectApproxEqAbs(@as(f32, 0.0), y[i], 0.01);
}

test "gemvQ6_K uniform positive" {
    // 2 rows, k=256. ql=0x11, qh=0xAA → q = (1 | (2<<4)) - 32 = 1.
    // sc=1, d=1.0. y = 256 * 1.0 = 256.0.
    const bpb = quant.q6_k_block_bytes;
    const bs = quant.quant_super_block_elems;
    var w: [2 * bpb]u8 = undefined;
    for (0..2) |r| {
        const base = r * bpb;
        for (0..128) |i| w[base + i] = 0x11; // ql: lo=1, hi=1
        for (128..192) |i| w[base + i] = 0xAA; // qh
        for (192..208) |i| w[base + i] = 1; // sc = i8(1)
        w[base + 208] = 0x00;
        w[base + 209] = 0x3C;
    }
    var x: [bs]f32 = undefined;
    for (&x) |*v| v.* = 1.0;
    var y: [2]f32 = undefined;
    gemvQ6_K(&x, &w, &y, 2, bs);
    for (0..2) |i| try std.testing.expectApproxEqAbs(@as(f32, 256.0), y[i], 0.01);
}

test "gemvQ6_K single row" {
    // n=1 exercises single-row fallback. d=0.5, sc=1, q=1.
    // y = 0.5 * 1 * 256 = 128.0
    const bpb = quant.q6_k_block_bytes;
    const bs = quant.quant_super_block_elems;
    var w: [bpb]u8 = undefined;
    for (0..128) |i| w[i] = 0x11;
    for (128..192) |i| w[i] = 0xAA;
    for (192..208) |i| w[i] = 1;
    w[208] = 0x00;
    w[209] = 0x38; // d = f16(0.5)
    var x: [bs]f32 = undefined;
    for (&x) |*v| v.* = 1.0;
    var y: [1]f32 = undefined;
    gemvQ6_K(&x, &w, &y, 1, bs);
    try std.testing.expectApproxEqAbs(@as(f32, 128.0), y[0], 1.0);
}

test "fuzz: gemvQ6_K" {
    try std.testing.fuzz({}, struct {
        fn f(_: void, smith: *std.testing.Smith) !void {
            const bpb = quant.q6_k_block_bytes; // 210
            const bs = quant.quant_super_block_elems; // 256
            const n = 2;
            const k = bs;
            var x: [k]f32 = undefined;
            var w: [n * bpb]u8 = undefined;
            var y: [n]f32 = undefined;
            var x_raw: [k * 4]u8 = undefined;
            smith.bytesWithHash(&x_raw, 0);
            smith.bytesWithHash(&w, 1);
            x = @bitCast(x_raw);
            for (&x) |*v| if (!std.math.isFinite(v.*)) {
                v.* = 0.0;
            };
            // Clamp d (f16) at offset 208 for each row.
            for (0..n) |r| {
                const base = r * bpb + q6_k_d_offset;
                const raw = std.mem.readInt(u16, w[base..][0..2], .little);
                if (raw & 0x7C00 == 0x7C00) {
                    w[base] = 0;
                    w[base + 1] = 0;
                }
            }
            gemvQ6_K(&x, &w, &y, n, k);
            for (y) |v| try std.testing.expect(std.math.isFinite(v));
        }
    }.f, .{});
}
