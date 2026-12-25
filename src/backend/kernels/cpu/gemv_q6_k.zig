//! CPU GEMV kernel for Q6_K quantization.
//! 256 values per super-block, 210 bytes.
//! 2-row batching with V8 SIMD for full chunks.

const std = @import("std");
const quant = @import("../../../ops/quant.zig");
const sparsity = @import("activation_sparsity.zig");
const prefetch = @import("prefetch.zig");
const common = @import("gemv_common.zig");
const V8 = common.V8;
const v8zero = common.v8zero;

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

const V8u = common.V8u;
const V8i16 = common.V8i16;
const nib_mask = common.nib_mask;
const qh_mask = common.q2_mask;
const shift2 = common.shift2;
const shift4 = common.shift4;
const shift6 = common.shift6;
const q6_bias_v: V8i16 = @splat(q6_k_dequant_bias);

/// Unpack 8 low-nibble + 2-bit high values into centered signed [-32..31] V8 floats.
inline fn unpackQ6(ql_v: V8u, qh_v: V8u, comptime is_hi_nib: bool, comptime qh_shift: @Vector(8, u3)) V8 {
    const nib: V8u = if (is_hi_nib) (ql_v >> shift4) else (ql_v & nib_mask);
    const hi: V8u = ((qh_v >> qh_shift) & qh_mask) << shift4;
    return @floatFromInt(@as(V8i16, @intCast(nib | hi)) + q6_bias_v);
}

inline fn dotQ6_KTile(
    comptime R: usize,
    comptime T: usize,
    x: [*]const f32,
    w: [*]const u8,
    y: [*]f32,
    y_stride: usize,
    row_start: usize,
    k: usize,
    mask: ?*const sparsity.BlockMask,
) void {
    const bpb = quant.q6_k_block_bytes;
    const bs = quant.quant_super_block_elems;
    const nb = (k + bs - 1) / bs;
    const row_bytes = nb * bpb;

    var sum: [R][T]V8 = @splat(@splat(v8zero));
    var rp: [R][*]const u8 = undefined;
    inline for (0..R) |r| rp[r] = w + (row_start + r) * row_bytes;

    for (0..nb) |b| {
        inline for (0..R) |r| prefetch.weightBlock(rp[r], b, bpb);
        if (comptime T == 1) {
            prefetch.activation(x, (b + 1) * bs);
            if (mask) |m| if (m.isSparse(b)) continue;
        }

        var bp: [R][*]const u8 = undefined;
        var d: [R]f32 = undefined;
        inline for (0..R) |r| {
            bp[r] = rp[r] + b * bpb;
            d[r] = common.readF16LE(bp[r], q6_k_d_offset);
        }
        const bk = b * bs;

        inline for (0..2) |chunk| {
            var ql: [R][*]const u8 = undefined;
            var qh: [R][*]const u8 = undefined;
            var sc: [R][*]const i8 = undefined;
            inline for (0..R) |r| {
                ql[r] = bp[r] + chunk * q6_k_ql_chunk_bytes;
                qh[r] = bp[r] + q6_k_qh_offset + chunk * q6_k_qh_chunk_bytes;
                sc[r] = @ptrCast(bp[r] + q6_k_sc_offset + chunk * q6_k_sc_chunk_bytes);
            }
            const base = bk + chunk * chunk_elems;

            if (base + chunk_elems - 1 < k) {
                // Factor ds_q1..4 out of `sub` using 4 independent accumulators per row/token.
                inline for (0..2) |is| {
                    var a1: [R][T]V8 = @splat(@splat(v8zero));
                    var a2: [R][T]V8 = @splat(@splat(v8zero));
                    var a3: [R][T]V8 = @splat(@splat(v8zero));
                    var a4: [R][T]V8 = @splat(@splat(v8zero));

                    if (comptime T == 1) {
                        inline for (0..2) |sub| {
                            const l_start = is * 16 + sub * 8;
                            const xv0: V8 = x[base + l_start ..][0..8].*;
                            const xv1: V8 = x[base + l_start + 32 ..][0..8].*;
                            const xv2: V8 = x[base + l_start + 64 ..][0..8].*;
                            const xv3: V8 = x[base + l_start + 96 ..][0..8].*;
                            inline for (0..R) |r| {
                                const ql_a: V8u = ql[r][l_start..][0..8].*;
                                const ql_b: V8u = ql[r][l_start + 32 ..][0..8].*;
                                const qh_v: V8u = qh[r][l_start..][0..8].*;
                                a1[r][0] = @mulAdd(V8, xv0, unpackQ6(ql_a, qh_v, false, @splat(0)), a1[r][0]);
                                a2[r][0] = @mulAdd(V8, xv1, unpackQ6(ql_b, qh_v, false, shift2), a2[r][0]);
                                a3[r][0] = @mulAdd(V8, xv2, unpackQ6(ql_a, qh_v, true, shift4), a3[r][0]);
                                a4[r][0] = @mulAdd(V8, xv3, unpackQ6(ql_b, qh_v, true, shift6), a4[r][0]);
                            }
                        }
                    } else {
                        inline for (0..2) |sub| {
                            const l_start = is * 16 + sub * 8;
                            inline for (0..R) |r| {
                                const ql_a: V8u = ql[r][l_start..][0..8].*;
                                const ql_b: V8u = ql[r][l_start + 32 ..][0..8].*;
                                const qh_v: V8u = qh[r][l_start..][0..8].*;
                                const q1v = unpackQ6(ql_a, qh_v, false, @splat(0));
                                const q2v = unpackQ6(ql_b, qh_v, false, shift2);
                                const q3v = unpackQ6(ql_a, qh_v, true, shift4);
                                const q4v = unpackQ6(ql_b, qh_v, true, shift6);
                                inline for (0..T) |t| {
                                    const xb = t * k + base + l_start;
                                    a1[r][t] = @mulAdd(V8, @as(V8, x[xb..][0..8].*), q1v, a1[r][t]);
                                    a2[r][t] = @mulAdd(V8, @as(V8, x[xb + 32 ..][0..8].*), q2v, a2[r][t]);
                                    a3[r][t] = @mulAdd(V8, @as(V8, x[xb + 64 ..][0..8].*), q3v, a3[r][t]);
                                    a4[r][t] = @mulAdd(V8, @as(V8, x[xb + 96 ..][0..8].*), q4v, a4[r][t]);
                                }
                            }
                        }
                    }

                    inline for (0..R) |r| {
                        const ds1: V8 = @splat(d[r] * @as(f32, @floatFromInt(sc[r][is + 0])));
                        const ds2: V8 = @splat(d[r] * @as(f32, @floatFromInt(sc[r][is + 2])));
                        const ds3: V8 = @splat(d[r] * @as(f32, @floatFromInt(sc[r][is + 4])));
                        const ds4: V8 = @splat(d[r] * @as(f32, @floatFromInt(sc[r][is + 6])));
                        inline for (0..T) |t| {
                            sum[r][t] = @mulAdd(V8, a1[r][t], ds1, @mulAdd(V8, a2[r][t], ds2, @mulAdd(V8, a3[r][t], ds3, @mulAdd(V8, a4[r][t], ds4, sum[r][t]))));
                        }
                    }
                }
            } else {
                var s: [R][T]f32 = @splat(@splat(0.0));
                for (0..32) |l| {
                    const is: usize = l / 16;
                    const gi0 = base + l;
                    const gi1 = base + l + 32;
                    const gi2 = base + l + 64;
                    const gi3 = base + l + 96;
                    inline for (0..R) |r| {
                        const q1: f32 = @floatFromInt(@as(i8, @intCast((ql[r][l] & 0x0F) | ((@as(u8, @truncate(qh[r][l] >> 0)) & qh_2bit_mask) << 4))) + q6_k_dequant_bias);
                        const q2: f32 = @floatFromInt(@as(i8, @intCast((ql[r][l + 32] & 0x0F) | ((@as(u8, @truncate(qh[r][l] >> 2)) & qh_2bit_mask) << 4))) + q6_k_dequant_bias);
                        const q3: f32 = @floatFromInt(@as(i8, @intCast((ql[r][l] >> 4) | ((@as(u8, @truncate(qh[r][l] >> 4)) & qh_2bit_mask) << 4))) + q6_k_dequant_bias);
                        const q4: f32 = @floatFromInt(@as(i8, @intCast((ql[r][l + 32] >> 4) | ((@as(u8, @truncate(qh[r][l] >> 6)) & qh_2bit_mask) << 4))) + q6_k_dequant_bias);
                        const ds1 = d[r] * @as(f32, @floatFromInt(sc[r][is + 0]));
                        const ds2 = d[r] * @as(f32, @floatFromInt(sc[r][is + 2]));
                        const ds3 = d[r] * @as(f32, @floatFromInt(sc[r][is + 4]));
                        const ds4 = d[r] * @as(f32, @floatFromInt(sc[r][is + 6]));
                        if (gi0 < k) inline for (0..T) |t| {
                            s[r][t] = @mulAdd(f32, x[t * k + gi0] * ds1, q1, s[r][t]);
                        };
                        if (gi1 < k) inline for (0..T) |t| {
                            s[r][t] = @mulAdd(f32, x[t * k + gi1] * ds2, q2, s[r][t]);
                        };
                        if (gi2 < k) inline for (0..T) |t| {
                            s[r][t] = @mulAdd(f32, x[t * k + gi2] * ds3, q3, s[r][t]);
                        };
                        if (gi3 < k) inline for (0..T) |t| {
                            s[r][t] = @mulAdd(f32, x[t * k + gi3] * ds4, q4, s[r][t]);
                        };
                    }
                }
                inline for (0..R) |r| {
                    inline for (0..T) |t| sum[r][t][0] += s[r][t];
                }
            }
        }
    }
    inline for (0..R) |r| {
        inline for (0..T) |t| y[t * y_stride + row_start + r] = @reduce(.Add, sum[r][t]);
    }
}

/// Q6_K GEMV: y = W @ x. 2-row batched with V8 SIMD using a caller-computed BlockMask.
pub fn gemvQ6_KMasked(x: [*]const f32, w: [*]const u8, y: [*]f32, n: usize, k: usize, mask: *const sparsity.BlockMask) void {
    const Ctx = struct { x: [*]const f32, w: [*]const u8, y: [*]f32, k: usize, mask: *const sparsity.BlockMask };
    common.gemvRowLoop(2, n, Ctx{ .x = x, .w = w, .y = y, .k = k, .mask = mask }, struct {
        inline fn run(comptime R: usize, row: usize, c: Ctx) void {
            dotQ6_KTile(R, 1, c.x, c.w, c.y, 0, row, c.k, c.mask);
        }
    }.run);
}

/// Q6_K GEMV using pre-quantized `XQuant` and AVX2 unsigned 6-bit `vpmaddubsw` + `vpmaddwd`.
/// Unbiased unsigned `[0..63]` avoids `vpabsb`/`vpsignb` with zero saturation (`63 * 127 * 2 = 16002`).
/// Caller guarantees `k` is a multiple of 256 matching `xq.n_blocks * 32`.
pub fn gemvQ6_K_Q8(xq: *const common.XQuant, w: [*]const u8, y: [*]f32, n: usize, k: usize, mask: *const sparsity.BlockMask) void {
    const q2_mask_32: common.V32u = @splat(qh_2bit_mask);
    const sh2_32: @Vector(32, u3) = @splat(2);
    const sh4_32: @Vector(32, u3) = @splat(4);
    const sh6_32: @Vector(32, u3) = @splat(6);
    common.gemvQ8RowLoop(2, quant.q6_k_block_bytes, quant.quant_super_block_elems, xq, w, y, n, k, mask, struct {
        inline fn dot(comptime R: usize, bp: [R][*]const u8, b: usize, c_xq: *const common.XQuant) [R]f32 {
            var d: [R]f32 = undefined;
            var d_acc: [R]f32 = @splat(0.0);
            inline for (0..R) |r| d[r] = common.readF16LE(bp[r], q6_k_d_offset);
            const q8_base = b * 8;
            inline for (0..2) |chunk| {
                const cb = q8_base + chunk * 4;
                const x0: common.V32i8 = c_xq.q[cb + 0];
                const x1: common.V32i8 = c_xq.q[cb + 1];
                const x2: common.V32i8 = c_xq.q[cb + 2];
                const x3: common.V32i8 = c_xq.q[cb + 3];
                inline for (0..R) |r| {
                    const ql = bp[r] + chunk * q6_k_ql_chunk_bytes;
                    const qh = bp[r] + q6_k_qh_offset + chunk * q6_k_qh_chunk_bytes;
                    const sc: [*]const i8 = @ptrCast(bp[r] + q6_k_sc_offset + chunk * q6_k_sc_chunk_bytes);
                    const ql0: common.V32u = ql[0..32].*;
                    const ql1: common.V32u = ql[32..64].*;
                    const qh32: common.V32u = qh[0..32].*;
                    const w0: common.V32u = (ql0 & common.nib_mask_32) | ((qh32 & q2_mask_32) << sh4_32);
                    const w1: common.V32u = (ql1 & common.nib_mask_32) | (((qh32 >> sh2_32) & q2_mask_32) << sh4_32);
                    const w2: common.V32u = (ql0 >> sh4_32) | (((qh32 >> sh4_32) & q2_mask_32) << sh4_32);
                    const w3: common.V32u = (ql1 >> sh4_32) | ((qh32 >> sh6_32) << sh4_32);
                    const h0 = common.reduceHalf16(common.dotU8I8_32Vec(w0, x0));
                    const h1 = common.reduceHalf16(common.dotU8I8_32Vec(w1, x1));
                    const h2 = common.reduceHalf16(common.dotU8I8_32Vec(w2, x2));
                    const h3 = common.reduceHalf16(common.dotU8I8_32Vec(w3, x3));
                    const c0 = @as(i32, sc[0]) * (h0[0] - 32 * c_xq.sum_lo[cb + 0]) + @as(i32, sc[1]) * (h0[1] - 32 * c_xq.sum_hi[cb + 0]);
                    const c1 = @as(i32, sc[2]) * (h1[0] - 32 * c_xq.sum_lo[cb + 1]) + @as(i32, sc[3]) * (h1[1] - 32 * c_xq.sum_hi[cb + 1]);
                    const c2 = @as(i32, sc[4]) * (h2[0] - 32 * c_xq.sum_lo[cb + 2]) + @as(i32, sc[5]) * (h2[1] - 32 * c_xq.sum_hi[cb + 2]);
                    const c3 = @as(i32, sc[6]) * (h3[0] - 32 * c_xq.sum_lo[cb + 3]) + @as(i32, sc[7]) * (h3[1] - 32 * c_xq.sum_hi[cb + 3]);
                    d_acc[r] = @mulAdd(f32, @floatFromInt(c0), c_xq.d[cb + 0], d_acc[r]);
                    d_acc[r] = @mulAdd(f32, @floatFromInt(c1), c_xq.d[cb + 1], d_acc[r]);
                    d_acc[r] = @mulAdd(f32, @floatFromInt(c2), c_xq.d[cb + 2], d_acc[r]);
                    d_acc[r] = @mulAdd(f32, @floatFromInt(c3), c_xq.d[cb + 3], d_acc[r]);
                }
            }
            var out: [R]f32 = undefined;
            inline for (0..R) |r| out[r] = d_acc[r] * d[r];
            return out;
        }
    }.dot);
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
    for (0..n_rows) |row| {
        dotQ6_KTile(1, T, x, w, y, y_stride, row, n_in, null);
    }
}

/// Chunked AVX2 Q8 tiled Q6_K GEMM: unpacks each super-block once and reuses it across `T` tokens.
pub fn gemmQ6_K_Q8Chunk(
    comptime T: usize,
    xq: *const [T]common.XQuantChunk,
    w: [*]const u8,
    w_row_bytes: usize,
    y: [*]f32,
    y_stride: usize,
    n_rows: usize,
    chunk_k: usize,
    first_chunk: bool,
) void {
    const q2_mask_32: common.V32u = @splat(qh_2bit_mask);
    const sh2_32: @Vector(32, u3) = @splat(2);
    const sh4_32: @Vector(32, u3) = @splat(4);
    const sh6_32: @Vector(32, u3) = @splat(6);
    common.gemmQ8RowLoop(T, quant.q6_k_block_bytes, quant.quant_super_block_elems, xq, w, w_row_bytes, y, y_stride, n_rows, chunk_k, first_chunk, struct {
        inline fn dot(comptime TT: usize, bp: [*]const u8, b: usize, c_xq: *const [TT]common.XQuantChunk, acc: *[TT]f32) void {
            const d = common.readF16LE(bp, q6_k_d_offset);
            const q8_base = b * 8;
            inline for (0..2) |chunk| {
                const cb = q8_base + chunk * 4;
                const ql = bp + chunk * q6_k_ql_chunk_bytes;
                const qh = bp + q6_k_qh_offset + chunk * q6_k_qh_chunk_bytes;
                const sc: [*]const i8 = @ptrCast(bp + q6_k_sc_offset + chunk * q6_k_sc_chunk_bytes);
                const ql0: common.V32u = ql[0..32].*;
                const ql1: common.V32u = ql[32..64].*;
                const qh32: common.V32u = qh[0..32].*;
                const ws = [4]common.V32u{
                    (ql0 & common.nib_mask_32) | ((qh32 & q2_mask_32) << sh4_32),
                    (ql1 & common.nib_mask_32) | (((qh32 >> sh2_32) & q2_mask_32) << sh4_32),
                    (ql0 >> sh4_32) | (((qh32 >> sh4_32) & q2_mask_32) << sh4_32),
                    (ql1 >> sh4_32) | ((qh32 >> sh6_32) << sh4_32),
                };
                inline for (0..TT) |t| {
                    inline for (0..4) |j| {
                        const xd = c_xq[t].d[cb + j];
                        if (xd != 0.0) {
                            const h = common.reduceHalf16(common.dotU8I8_32Vec(ws[j], c_xq[t].q[cb + j]));
                            const c_j = @as(i32, sc[j * 2]) * (h[0] - 32 * c_xq[t].sum_lo[cb + j]) +
                                @as(i32, sc[j * 2 + 1]) * (h[1] - 32 * c_xq[t].sum_hi[cb + j]);
                            acc[t] = @mulAdd(f32, @floatFromInt(c_j), xd * d, acc[t]);
                        }
                    }
                }
            }
        }
    }.dot);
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

test "gemmQ6_K_Q8Chunk matches gemmQ6_KRows within 1% across chunks" {
    const bpb = quant.q6_k_block_bytes;
    const bs = quant.quant_super_block_elems;
    const T = 4;
    const n_rows = 4;
    const n_in = 1280; // 1024 full chunk + 256 tail chunk
    const nb = n_in / bs;
    const rb = nb * bpb;
    var prng = std.Random.DefaultPrng.init(0x666B0001);
    const rng = prng.random();

    var w: [n_rows * rb]u8 = undefined;
    for (0..n_rows * nb) |bi| {
        const bp = w[bi * bpb ..][0..bpb];
        for (bp[0..q6_k_d_offset]) |*b| b.* = rng.int(u8);
        const d: f16 = @floatCast(0.05 + rng.float(f32) * 0.4);
        std.mem.writeInt(u16, bp[q6_k_d_offset..][0..2], @bitCast(d), .little);
    }
    var x: [T * n_in]f32 = undefined;
    for (&x) |*v| v.* = (rng.float(f32) * 2.0 - 1.0) * 2.0;

    var y_ref: [T * n_rows]f32 = undefined;
    var y_q8: [T * n_rows]f32 = @splat(0.0);
    gemmQ6_KRows(T, &x, &w, &y_ref, n_rows, n_rows, n_in);

    var k_off: usize = 0;
    while (k_off < n_in) {
        const chunk_k = @min(common.max_q8_chunk_blocks * common.q8_input_block_elems, n_in - k_off);
        var xq: [T]common.XQuantChunk = undefined;
        for (0..T) |t| try std.testing.expect(common.quantizeXToQ8Chunk(x[t * n_in + k_off ..].ptr, chunk_k, &xq[t]));
        const b_off = k_off / bs;
        gemmQ6_K_Q8Chunk(T, &xq, w[b_off * bpb ..].ptr, rb, &y_q8, n_rows, n_rows, chunk_k, k_off == 0);
        k_off += chunk_k;
    }

    var err_sq: f64 = 0.0;
    var ref_sq: f64 = 0.0;
    for (0..T * n_rows) |i| {
        const diff: f64 = @as(f64, y_q8[i]) - @as(f64, y_ref[i]);
        err_sq += diff * diff;
        ref_sq += @as(f64, y_ref[i]) * @as(f64, y_ref[i]);
    }
    try std.testing.expect(ref_sq > 0.0);
    try std.testing.expect(@sqrt(err_sq / ref_sq) < 0.01);
}
