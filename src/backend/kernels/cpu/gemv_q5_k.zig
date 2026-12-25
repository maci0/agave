//! CPU GEMV kernel for Q5_K quantization.
//! 256 values per super-block, 176 bytes.
//! 2-row batching with V8 SIMD for full sub-blocks.

const std = @import("std");
const quant = @import("../../../ops/quant.zig");
const sparsity = @import("activation_sparsity.zig");
const prefetch = @import("prefetch.zig");
const common = @import("gemv_common.zig");
const V8 = common.V8;
const v8zero = common.v8zero;
const V8u = common.V8u;
const V8u16 = common.V8u16;
const nib_mask = common.nib_mask;
const shift4 = common.shift4;
const v8u_16: V8u = @splat(16);

/// Elements per Q5_K group (super-block / 4 groups).
const group_elems = quant.quant_super_block_elems / 4;
/// Quantized bytes per group (nibble-packed: 2 elements per byte).
const group_qs_bytes = group_elems / 2;
/// Q5_K high-bit contribution: the 5th bit adds 2^4 = 16 to the value.
const q5_k_high_bit_int: u8 = 16;

inline fn dotQ5_KTile(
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
    const bpb = quant.q5_k_block_bytes;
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

        var d: [R]f32 = undefined;
        var dmin: [R]f32 = undefined;
        var scales: [R][]const u8 = undefined;
        var qh: [R][*]const u8 = undefined;
        var qh_v: [R][4]V8u = undefined;
        var qs: [R][*]const u8 = undefined;
        inline for (0..R) |r| {
            const bp = rp[r] + b * bpb;
            d[r] = common.readF16LE(bp, 0);
            dmin[r] = common.readF16LE(bp, 2);
            scales[r] = bp[4..16];
            qh[r] = bp + 16;
            // Hoist qh[0..32] once per row per super-block instead of reloading 4x across groups.
            inline for (0..4) |c| qh_v[r][c] = qh[r][c * 8 ..][0..8].*;
            qs[r] = bp + 48;
        }
        const bk = b * bs;

        inline for (0..4) |group| {
            const j = group * group_elems;
            const is = group * 2;
            const umask1: u8 = @as(u8, 1) << (group * 2);
            const umask2: u8 = @as(u8, 2) << (group * 2);
            const mask_lo_v: V8u = @splat(umask1);
            const mask_hi_v: V8u = @splat(umask2);
            const ql_off = group * group_qs_bytes;

            var sc1: [R]u8 = undefined;
            var m1: [R]u8 = undefined;
            var sc2: [R]u8 = undefined;
            var m2: [R]u8 = undefined;
            inline for (0..R) |r| {
                quant.getScaleMinK4(is + 0, scales[r], &sc1[r], &m1[r]);
                quant.getScaleMinK4(is + 1, scales[r], &sc2[r], &m2[r]);
            }

            const gi_base = bk + j;
            if (gi_base + group_elems - 1 < k) {
                var q_lo: [R][T]V8 = @splat(@splat(v8zero));
                var q_hi: [R][T]V8 = @splat(@splat(v8zero));
                var x_lo_acc: [T]V8 = @splat(v8zero);
                var x_hi_acc: [T]V8 = @splat(v8zero);

                if (comptime T == 1) {
                    inline for (0..4) |chunk| {
                        const off = chunk * 8;
                        const x_lo: V8 = x[gi_base + off ..][0..8].*;
                        const x_hi: V8 = x[gi_base + 32 + off ..][0..8].*;
                        x_lo_acc[0] += x_lo;
                        x_hi_acc[0] += x_hi;
                        inline for (0..R) |r| {
                            const raw: V8u = qs[r][ql_off + off ..][0..8].*;
                            const qh_c = qh_v[r][chunk];
                            const hb_lo: V8u = @select(u8, (qh_c & mask_lo_v) != common.v8u_zero, v8u_16, common.v8u_zero);
                            const hb_hi: V8u = @select(u8, (qh_c & mask_hi_v) != common.v8u_zero, v8u_16, common.v8u_zero);
                            const qv_lo: V8 = @floatFromInt(@as(V8u16, @intCast((raw & nib_mask) | hb_lo)));
                            const qv_hi: V8 = @floatFromInt(@as(V8u16, @intCast((raw >> shift4) | hb_hi)));
                            q_lo[r][0] = @mulAdd(V8, x_lo, qv_lo, q_lo[r][0]);
                            q_hi[r][0] = @mulAdd(V8, x_hi, qv_hi, q_hi[r][0]);
                        }
                    }
                } else {
                    inline for (0..4) |chunk| {
                        const off = chunk * 8;
                        inline for (0..R) |r| {
                            const raw: V8u = qs[r][ql_off + off ..][0..8].*;
                            const qh_c = qh_v[r][chunk];
                            const hb_lo: V8u = @select(u8, (qh_c & mask_lo_v) != common.v8u_zero, v8u_16, common.v8u_zero);
                            const hb_hi: V8u = @select(u8, (qh_c & mask_hi_v) != common.v8u_zero, v8u_16, common.v8u_zero);
                            const qv_lo: V8 = @floatFromInt(@as(V8u16, @intCast((raw & nib_mask) | hb_lo)));
                            const qv_hi: V8 = @floatFromInt(@as(V8u16, @intCast((raw >> shift4) | hb_hi)));
                            inline for (0..T) |t| {
                                const xb = t * k + gi_base + off;
                                const xl: V8 = x[xb..][0..8].*;
                                const xh: V8 = x[xb + 32 ..][0..8].*;
                                if (r == 0) {
                                    x_lo_acc[t] += xl;
                                    x_hi_acc[t] += xh;
                                }
                                q_lo[r][t] = @mulAdd(V8, xl, qv_lo, q_lo[r][t]);
                                q_hi[r][t] = @mulAdd(V8, xh, qv_hi, q_hi[r][t]);
                            }
                        }
                    }
                }

                inline for (0..R) |r| {
                    const d_sc1: V8 = @splat(d[r] * @as(f32, @floatFromInt(sc1[r])));
                    const dm_m1: V8 = @splat(-(dmin[r] * @as(f32, @floatFromInt(m1[r]))));
                    const d_sc2: V8 = @splat(d[r] * @as(f32, @floatFromInt(sc2[r])));
                    const dm_m2: V8 = @splat(-(dmin[r] * @as(f32, @floatFromInt(m2[r]))));
                    inline for (0..T) |t| {
                        sum[r][t] = @mulAdd(V8, q_lo[r][t], d_sc1, sum[r][t]);
                        sum[r][t] = @mulAdd(V8, x_lo_acc[t], dm_m1, sum[r][t]);
                        sum[r][t] = @mulAdd(V8, q_hi[r][t], d_sc2, sum[r][t]);
                        sum[r][t] = @mulAdd(V8, x_hi_acc[t], dm_m2, sum[r][t]);
                    }
                }
            } else {
                var s: [R][T]f32 = @splat(@splat(0.0));
                var d1: [R]f32 = undefined;
                var dm1: [R]f32 = undefined;
                var d2: [R]f32 = undefined;
                var dm2: [R]f32 = undefined;
                inline for (0..R) |r| {
                    d1[r] = d[r] * @as(f32, @floatFromInt(sc1[r]));
                    dm1[r] = dmin[r] * @as(f32, @floatFromInt(m1[r]));
                    d2[r] = d[r] * @as(f32, @floatFromInt(sc2[r]));
                    dm2[r] = dmin[r] * @as(f32, @floatFromInt(m2[r]));
                }
                for (0..32) |l| {
                    const gi = gi_base + l;
                    if (gi >= k) break;
                    inline for (0..R) |r| {
                        const qv: f32 = @floatFromInt((qs[r][ql_off + l] & 0x0F) + (if ((qh[r][l] & umask1) != 0) q5_k_high_bit_int else 0));
                        const wv = qv * d1[r] - dm1[r];
                        inline for (0..T) |t| s[r][t] = @mulAdd(f32, x[t * k + gi], wv, s[r][t]);
                    }
                }
                for (0..32) |l| {
                    const gi = gi_base + 32 + l;
                    if (gi >= k) break;
                    inline for (0..R) |r| {
                        const qv: f32 = @floatFromInt((qs[r][ql_off + l] >> 4) + (if ((qh[r][l] & umask2) != 0) q5_k_high_bit_int else 0));
                        const wv = qv * d2[r] - dm2[r];
                        inline for (0..T) |t| s[r][t] = @mulAdd(f32, x[t * k + gi], wv, s[r][t]);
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

/// Q5_K GEMV: y = W @ x. 2-row batched with V8 SIMD using a caller-computed BlockMask.
/// Hoists `qh[0..32]` once per super-block, merges the 5th bit in integer space before
/// widening, factors `d*sc*dot(x,q) - dm*m*sum(x)`, and defers @reduce to once per row.
pub fn gemvQ5_KMasked(x: [*]const f32, w: [*]const u8, y: [*]f32, n: usize, k: usize, mask: *const sparsity.BlockMask) void {
    const Ctx = struct { x: [*]const f32, w: [*]const u8, y: [*]f32, k: usize, mask: *const sparsity.BlockMask };
    common.gemvRowLoop(2, n, Ctx{ .x = x, .w = w, .y = y, .k = k, .mask = mask }, struct {
        inline fn run(comptime R: usize, row: usize, c: Ctx) void {
            dotQ5_KTile(R, 1, c.x, c.w, c.y, 0, row, c.k, c.mask);
        }
    }.run);
}

/// Q5_K GEMV using pre-quantized `XQuant` and AVX2 unsigned `vpmaddubsw` + `vpmaddwd`.
/// Caller guarantees `k` is a multiple of 256 matching `xq.n_blocks * 32`.
pub fn gemvQ5_K_Q8(xq: *const common.XQuant, w: [*]const u8, y: [*]f32, n: usize, k: usize, mask: *const sparsity.BlockMask) void {
    const v32u_16: common.V32u = @splat(q5_k_high_bit_int);
    common.gemvQ8RowLoop(2, quant.q5_k_block_bytes, quant.quant_super_block_elems, xq, w, y, n, k, mask, struct {
        inline fn dot(comptime R: usize, bp: [R][*]const u8, b: usize, c_xq: *const common.XQuant) [R]f32 {
            var d: [R]f32 = undefined;
            var dmin: [R]f32 = undefined;
            var scales: [R][]const u8 = undefined;
            var qh32: [R]common.V32u = undefined;
            var qs: [R][*]const u8 = undefined;
            var d_acc: [R]f32 = @splat(0.0);
            var m_acc: [R]f32 = @splat(0.0);
            inline for (0..R) |r| {
                d[r] = common.readF16LE(bp[r], 0);
                dmin[r] = common.readF16LE(bp[r], 2);
                scales[r] = bp[r][4..16];
                qh32[r] = bp[r][16..48].*;
                qs[r] = bp[r] + 48;
            }
            const q8_base = b * 8;
            inline for (0..4) |g| {
                const q8_lo = q8_base + g * 2;
                const q8_hi = q8_lo + 1;
                const x_lo: common.V32i8 = c_xq.q[q8_lo];
                const x_hi: common.V32i8 = c_xq.q[q8_hi];
                const xd_lo = c_xq.d[q8_lo];
                const xd_hi = c_xq.d[q8_hi];
                const xs_lo = c_xq.sum_i32[q8_lo];
                const xs_hi = c_xq.sum_i32[q8_hi];
                const mask_lo: common.V32u = @splat(@as(u8, 1) << (g * 2));
                const mask_hi: common.V32u = @splat(@as(u8, 2) << (g * 2));
                inline for (0..R) |r| {
                    var sc_lo: u8 = undefined;
                    var m_lo: u8 = undefined;
                    var sc_hi: u8 = undefined;
                    var m_hi: u8 = undefined;
                    quant.getScaleMinK4(g * 2 + 0, scales[r], &sc_lo, &m_lo);
                    quant.getScaleMinK4(g * 2 + 1, scales[r], &sc_hi, &m_hi);
                    const raw32: common.V32u = qs[r][g * 32 ..][0..32].*;
                    const hb_lo: common.V32u = @select(u8, (qh32[r] & mask_lo) != common.v32u_zero, v32u_16, common.v32u_zero);
                    const hb_hi: common.V32u = @select(u8, (qh32[r] & mask_hi) != common.v32u_zero, v32u_16, common.v32u_zero);
                    const dot_lo = common.dotU8I8_32((raw32 & common.nib_mask_32) | hb_lo, x_lo);
                    const dot_hi = common.dotU8I8_32((raw32 >> common.shift4_32) | hb_hi, x_hi);
                    d_acc[r] = @mulAdd(f32, @floatFromInt(dot_lo * @as(i32, sc_lo)), xd_lo, d_acc[r]);
                    d_acc[r] = @mulAdd(f32, @floatFromInt(dot_hi * @as(i32, sc_hi)), xd_hi, d_acc[r]);
                    m_acc[r] = @mulAdd(f32, @floatFromInt(xs_lo * @as(i32, m_lo)), xd_lo, m_acc[r]);
                    m_acc[r] = @mulAdd(f32, @floatFromInt(xs_hi * @as(i32, m_hi)), xd_hi, m_acc[r]);
                }
            }
            var out: [R]f32 = undefined;
            inline for (0..R) |r| {
                out[r] = @mulAdd(f32, d_acc[r], d[r], -m_acc[r] * dmin[r]);
            }
            return out;
        }
    }.dot);
}

/// Q5_K GEMV: y = W @ x. Computes the sparsity mask once and delegates to `gemvQ5_KMasked`.
pub fn gemvQ5_K(x: [*]const f32, w: [*]const u8, y: [*]f32, n: usize, k: usize) void {
    const bs = quant.quant_super_block_elems;
    const nb = (k + bs - 1) / bs;
    const mask = sparsity.blockMask(x, nb, bs, k);
    gemvQ5_KMasked(x, w, y, n, k, &mask);
}

/// Tiled Q5_K GEMM for `T` tokens over `n_rows` output rows: dequantizes each
/// super-block once and accumulates against `T` activation vectors in registers.
pub fn gemmQ5_KRows(
    comptime T: usize,
    x: [*]const f32,
    w: [*]const u8,
    y: [*]f32,
    y_stride: usize,
    n_rows: usize,
    n_in: usize,
) void {
    for (0..n_rows) |row| {
        dotQ5_KTile(1, T, x, w, y, y_stride, row, n_in, null);
    }
}

/// Chunked AVX2 Q8 tiled Q5_K GEMM: unpacks each super-block once and reuses it across `T` tokens.
pub fn gemmQ5_K_Q8Chunk(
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
    const v32u_16: common.V32u = @splat(q5_k_high_bit_int);
    common.gemmQ8RowLoop(T, quant.q5_k_block_bytes, quant.quant_super_block_elems, xq, w, w_row_bytes, y, y_stride, n_rows, chunk_k, first_chunk, struct {
        inline fn dot(comptime TT: usize, bp: [*]const u8, b: usize, c_xq: *const [TT]common.XQuantChunk, acc: *[TT]f32) void {
            const d = common.readF16LE(bp, 0);
            const dmin = common.readF16LE(bp, 2);
            const scales = bp[4..16];
            const qh32: common.V32u = bp[16..48].*;
            const qs = bp + 48;
            const q8_base = b * 8;
            inline for (0..4) |g| {
                var sc_lo: u8 = undefined;
                var m_lo: u8 = undefined;
                var sc_hi: u8 = undefined;
                var m_hi: u8 = undefined;
                quant.getScaleMinK4(g * 2 + 0, scales, &sc_lo, &m_lo);
                quant.getScaleMinK4(g * 2 + 1, scales, &sc_hi, &m_hi);
                const mask_lo: common.V32u = @splat(@as(u8, 1) << (g * 2));
                const mask_hi: common.V32u = @splat(@as(u8, 2) << (g * 2));
                const raw32: common.V32u = qs[g * 32 ..][0..32].*;
                const hb_lo: common.V32u = @select(u8, (qh32 & mask_lo) != common.v32u_zero, v32u_16, common.v32u_zero);
                const hb_hi: common.V32u = @select(u8, (qh32 & mask_hi) != common.v32u_zero, v32u_16, common.v32u_zero);
                const w_lo = (raw32 & common.nib_mask_32) | hb_lo;
                const w_hi = (raw32 >> common.shift4_32) | hb_hi;
                const d_sc_lo = d * @as(f32, @floatFromInt(sc_lo));
                const dm_m_lo = -dmin * @as(f32, @floatFromInt(m_lo));
                const d_sc_hi = d * @as(f32, @floatFromInt(sc_hi));
                const dm_m_hi = -dmin * @as(f32, @floatFromInt(m_hi));
                const q8_lo = q8_base + g * 2;
                const q8_hi = q8_lo + 1;
                inline for (0..TT) |t| {
                    const xd_lo = c_xq[t].d[q8_lo];
                    if (xd_lo != 0.0) {
                        const dot_lo = common.dotU8I8_32(w_lo, c_xq[t].q[q8_lo]);
                        acc[t] = @mulAdd(f32, @mulAdd(f32, @floatFromInt(dot_lo), d_sc_lo, @as(f32, @floatFromInt(c_xq[t].sum_i32[q8_lo])) * dm_m_lo), xd_lo, acc[t]);
                    }
                    const xd_hi = c_xq[t].d[q8_hi];
                    if (xd_hi != 0.0) {
                        const dot_hi = common.dotU8I8_32(w_hi, c_xq[t].q[q8_hi]);
                        acc[t] = @mulAdd(f32, @mulAdd(f32, @floatFromInt(dot_hi), d_sc_hi, @as(f32, @floatFromInt(c_xq[t].sum_i32[q8_hi])) * dm_m_hi), xd_hi, acc[t]);
                    }
                }
            }
        }
    }.dot);
}

test "gemvQ5_K uniform weights" {
    // 2 rows, k=256. d=1.0, dmin=0.0, sc=1, m=0.
    // qs nibbles=1, qh=0 → 5-bit value = 1. x = all 1.0.
    // y = 1.0 * 1 * 256 = 256.0
    const bpb = quant.q5_k_block_bytes; // 176
    var w: [2 * bpb]u8 = undefined;
    for (0..2) |r| {
        const base = r * bpb;
        w[base + 0] = 0x00;
        w[base + 1] = 0x3C; // d = f16(1.0)
        w[base + 2] = 0x00;
        w[base + 3] = 0x00; // dmin = 0
        for (4..16) |i| w[base + i] = 0;
        w[base + 4] = 1;
        w[base + 5] = 1;
        w[base + 6] = 1;
        w[base + 7] = 1;
        w[base + 12] = 1;
        w[base + 13] = 1;
        w[base + 14] = 1;
        w[base + 15] = 1;
        for (16..48) |i| w[base + i] = 0x00; // qh = 0
        for (48..176) |i| w[base + i] = 0x11; // qs: lo=1, hi=1
    }
    const bs = quant.quant_super_block_elems;
    var x: [bs]f32 = undefined;
    for (&x) |*v| v.* = 1.0;
    var y: [2]f32 = undefined;
    gemvQ5_K(&x, &w, &y, 2, bs);
    for (0..2) |i| try std.testing.expectApproxEqAbs(@as(f32, 256.0), y[i], 0.01);
}

test "gemvQ5_K with high bits" {
    // 2 rows, k=256. d=1.0, dmin=0.0, sc=1, m=0.
    // qs nibbles=1, qh=0xFF → 5-bit value = 1 + 16 = 17.
    // y = 1.0 * 1 * 256 * 17 = 4352.0
    const bpb = quant.q5_k_block_bytes;
    const bs = quant.quant_super_block_elems;
    var w: [2 * bpb]u8 = undefined;
    for (0..2) |r| {
        const base = r * bpb;
        w[base + 0] = 0x00;
        w[base + 1] = 0x3C;
        w[base + 2] = 0x00;
        w[base + 3] = 0x00;
        for (4..16) |i| w[base + i] = 0;
        w[base + 4] = 1;
        w[base + 5] = 1;
        w[base + 6] = 1;
        w[base + 7] = 1;
        w[base + 12] = 1;
        w[base + 13] = 1;
        w[base + 14] = 1;
        w[base + 15] = 1;
        for (16..48) |i| w[base + i] = 0xFF; // qh = all set → +16
        for (48..176) |i| w[base + i] = 0x11;
    }
    var x: [bs]f32 = undefined;
    for (&x) |*v| v.* = 1.0;
    var y: [2]f32 = undefined;
    gemvQ5_K(&x, &w, &y, 2, bs);
    for (0..2) |i| try std.testing.expectApproxEqAbs(@as(f32, 4352.0), y[i], 0.1);
}

test "gemvQ5_K single row" {
    // n=1 exercises single-row fallback.
    // d=2.0, dmin=0, sc=1, m=0, qs nibbles=1, qh=0.
    // y = 2.0 * 1 * 256 = 512.0
    const bpb = quant.q5_k_block_bytes;
    const bs = quant.quant_super_block_elems;
    var w: [bpb]u8 = undefined;
    w[0] = 0x00;
    w[1] = 0x40; // d = f16(2.0)
    w[2] = 0x00;
    w[3] = 0x00;
    for (4..16) |i| w[i] = 0;
    w[4] = 1;
    w[5] = 1;
    w[6] = 1;
    w[7] = 1;
    w[12] = 1;
    w[13] = 1;
    w[14] = 1;
    w[15] = 1;
    for (16..48) |i| w[i] = 0x00;
    for (48..176) |i| w[i] = 0x11;
    var x: [bs]f32 = undefined;
    for (&x) |*v| v.* = 1.0;
    var y: [1]f32 = undefined;
    gemvQ5_K(&x, &w, &y, 1, bs);
    try std.testing.expectApproxEqAbs(@as(f32, 512.0), y[0], 0.5);
}

test "fuzz: gemvQ5_K" {
    try std.testing.fuzz({}, struct {
        fn f(_: void, smith: *std.testing.Smith) !void {
            const bpb = quant.q5_k_block_bytes; // 176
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
            for (0..n) |r| {
                const base = r * bpb;
                inline for (0..2) |off| {
                    const o = base + off * 2;
                    const raw = std.mem.readInt(u16, w[o..][0..2], .little);
                    if (raw & 0x7C00 == 0x7C00) {
                        w[o] = 0;
                        w[o + 1] = 0;
                    }
                }
            }
            gemvQ5_K(&x, &w, &y, n, k);
            for (y) |v| try std.testing.expect(std.math.isFinite(v));
        }
    }.f, .{});
}

test "gemmQ5_K_Q8Chunk matches gemmQ5_KRows within 1% across chunks" {
    const bpb = quant.q5_k_block_bytes;
    const bs = quant.quant_super_block_elems;
    const T = 4;
    const n_rows = 4;
    const n_in = 1280; // 1024 full chunk + 256 tail chunk
    const nb = n_in / bs;
    const rb = nb * bpb;
    var prng = std.Random.DefaultPrng.init(0x555B0001);
    const rng = prng.random();

    var w: [n_rows * rb]u8 = undefined;
    for (0..n_rows * nb) |bi| {
        const bp = w[bi * bpb ..][0..bpb];
        const d: f16 = @floatCast(0.05 + rng.float(f32) * 0.4);
        const dm: f16 = @floatCast(0.02 + rng.float(f32) * 0.2);
        std.mem.writeInt(u16, bp[0..2], @bitCast(d), .little);
        std.mem.writeInt(u16, bp[2..4], @bitCast(dm), .little);
        for (bp[4..]) |*b| b.* = rng.int(u8);
    }
    var x: [T * n_in]f32 = undefined;
    for (&x) |*v| v.* = (rng.float(f32) * 2.0 - 1.0) * 2.0;

    var y_ref: [T * n_rows]f32 = undefined;
    var y_q8: [T * n_rows]f32 = @splat(0.0);
    gemmQ5_KRows(T, &x, &w, &y_ref, n_rows, n_rows, n_in);

    var k_off: usize = 0;
    while (k_off < n_in) {
        const chunk_k = @min(common.max_q8_chunk_blocks * common.q8_input_block_elems, n_in - k_off);
        var xq: [T]common.XQuantChunk = undefined;
        for (0..T) |t| try std.testing.expect(common.quantizeXToQ8Chunk(x[t * n_in + k_off ..].ptr, chunk_k, &xq[t]));
        const b_off = k_off / bs;
        gemmQ5_K_Q8Chunk(T, &xq, w[b_off * bpb ..].ptr, rb, &y_q8, n_rows, n_rows, chunk_k, k_off == 0);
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
