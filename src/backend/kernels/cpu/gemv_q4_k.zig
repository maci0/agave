//! CPU GEMV kernel for Q4_K quantization.
//! 256 values per super-block, 144 bytes: d(f16) + dmin(f16) + scales[12] + qs[128].
//! Each super-block has 4 groups of 64 elements, each group stored in 32 bytes:
//!   - Elements 0-31: LOW nibbles of bytes 0-31 (scale index 2g)
//!   - Elements 32-63: HIGH nibbles of bytes 0-31 (scale index 2g+1)
//! 2-row batching with V8 SIMD, using factored scale/min accumulation.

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
/// Elements per Q4_K group (super-block / 4 groups).
const group_elems = quant.quant_super_block_elems / 4;
/// Quantized bytes per group (nibble-packed: 2 elements per byte).
const group_qs_bytes = group_elems / 2;

inline fn dotQ4_KTile(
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
    const bpb = quant.q4_k_block_bytes;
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
        var qs: [R][*]const u8 = undefined;
        inline for (0..R) |r| {
            const bp = rp[r] + b * bpb;
            d[r] = common.readF16LE(bp, 0);
            dmin[r] = common.readF16LE(bp, 2);
            scales[r] = bp[4..16];
            qs[r] = bp + 16;
        }
        const bk = b * bs;

        inline for (0..4) |g| {
            const ql_off = g * group_qs_bytes;
            const gi_lo = bk + g * group_elems;
            const gi_hi = gi_lo + 32;

            var sc_lo: [R]u8 = undefined;
            var m_lo: [R]u8 = undefined;
            var sc_hi: [R]u8 = undefined;
            var m_hi: [R]u8 = undefined;
            inline for (0..R) |r| {
                quant.getScaleMinK4(g * 2 + 0, scales[r], &sc_lo[r], &m_lo[r]);
                quant.getScaleMinK4(g * 2 + 1, scales[r], &sc_hi[r], &m_hi[r]);
            }

            if (gi_lo + group_elems - 1 < k) {
                var q_lo: [R][T]V8 = @splat(@splat(v8zero));
                var q_hi: [R][T]V8 = @splat(@splat(v8zero));
                var x_lo_acc: [T]V8 = @splat(v8zero);
                var x_hi_acc: [T]V8 = @splat(v8zero);
                if (comptime T == 1) {
                    inline for (0..4) |chunk| {
                        const off = chunk * 8;
                        const x_lo: V8 = x[gi_lo + off ..][0..8].*;
                        const x_hi: V8 = x[gi_hi + off ..][0..8].*;
                        x_lo_acc[0] += x_lo;
                        x_hi_acc[0] += x_hi;
                        inline for (0..R) |r| {
                            const raw: V8u = qs[r][ql_off + off ..][0..8].*;
                            q_lo[r][0] = @mulAdd(V8, x_lo, @floatFromInt(@as(V8u16, @intCast(raw & nib_mask))), q_lo[r][0]);
                            q_hi[r][0] = @mulAdd(V8, x_hi, @floatFromInt(@as(V8u16, @intCast(raw >> shift4))), q_hi[r][0]);
                        }
                    }
                } else {
                    inline for (0..4) |chunk| {
                        const off = chunk * 8;
                        inline for (0..R) |r| {
                            const raw: V8u = qs[r][ql_off + off ..][0..8].*;
                            const qv_lo: V8 = @floatFromInt(@as(V8u16, @intCast(raw & nib_mask)));
                            const qv_hi: V8 = @floatFromInt(@as(V8u16, @intCast(raw >> shift4)));
                            inline for (0..T) |t| {
                                const xb = t * k + gi_lo + off;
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
                    const d_sc_lo: V8 = @splat(d[r] * @as(f32, @floatFromInt(sc_lo[r])));
                    const dm_m_lo: V8 = @splat(-(dmin[r] * @as(f32, @floatFromInt(m_lo[r]))));
                    const d_sc_hi: V8 = @splat(d[r] * @as(f32, @floatFromInt(sc_hi[r])));
                    const dm_m_hi: V8 = @splat(-(dmin[r] * @as(f32, @floatFromInt(m_hi[r]))));
                    inline for (0..T) |t| {
                        sum[r][t] = @mulAdd(V8, q_lo[r][t], d_sc_lo, sum[r][t]);
                        sum[r][t] = @mulAdd(V8, x_lo_acc[t], dm_m_lo, sum[r][t]);
                        sum[r][t] = @mulAdd(V8, q_hi[r][t], d_sc_hi, sum[r][t]);
                        sum[r][t] = @mulAdd(V8, x_hi_acc[t], dm_m_hi, sum[r][t]);
                    }
                }
            } else {
                var s: [R][T]f32 = @splat(@splat(0.0));
                var d1: [R]f32 = undefined;
                var dm1: [R]f32 = undefined;
                var d2: [R]f32 = undefined;
                var dm2: [R]f32 = undefined;
                inline for (0..R) |r| {
                    d1[r] = d[r] * @as(f32, @floatFromInt(sc_lo[r]));
                    dm1[r] = dmin[r] * @as(f32, @floatFromInt(m_lo[r]));
                    d2[r] = d[r] * @as(f32, @floatFromInt(sc_hi[r]));
                    dm2[r] = dmin[r] * @as(f32, @floatFromInt(m_hi[r]));
                }
                for (0..32) |l| {
                    const gi = gi_lo + l;
                    if (gi >= k) break;
                    inline for (0..R) |r| {
                        const wv = @as(f32, @floatFromInt(qs[r][ql_off + l] & 0x0F)) * d1[r] - dm1[r];
                        inline for (0..T) |t| s[r][t] = @mulAdd(f32, x[t * k + gi], wv, s[r][t]);
                    }
                }
                for (0..32) |l| {
                    const gi = gi_hi + l;
                    if (gi >= k) break;
                    inline for (0..R) |r| {
                        const wv = @as(f32, @floatFromInt(qs[r][ql_off + l] >> 4)) * d2[r] - dm2[r];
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

/// Q4_K GEMV: y = W @ x. 2-row batched with V8 fused multiply-accumulate using a
/// caller-computed BlockMask. Uses factored scale/min and defers @reduce to once per row.
pub fn gemvQ4_KMasked(x: [*]const f32, w: [*]const u8, y: [*]f32, n: usize, k: usize, mask: *const sparsity.BlockMask) void {
    const Ctx = struct { x: [*]const f32, w: [*]const u8, y: [*]f32, k: usize, mask: *const sparsity.BlockMask };
    common.gemvRowLoop(2, n, Ctx{ .x = x, .w = w, .y = y, .k = k, .mask = mask }, struct {
        inline fn run(comptime R: usize, row: usize, c: Ctx) void {
            dotQ4_KTile(R, 1, c.x, c.w, c.y, 0, row, c.k, c.mask);
        }
    }.run);
}

/// Q4_K GEMV using pre-quantized `XQuant` and AVX2 unsigned `vpmaddubsw` + `vpmaddwd`.
/// Caller guarantees `k` is a multiple of 256 matching `xq.n_blocks * 32`.
pub fn gemvQ4_K_Q8(xq: *const common.XQuant, w: [*]const u8, y: [*]f32, n: usize, k: usize, mask: *const sparsity.BlockMask) void {
    common.gemvQ8RowLoop(2, quant.q4_k_block_bytes, quant.quant_super_block_elems, xq, w, y, n, k, mask, struct {
        inline fn dot(comptime R: usize, bp: [R][*]const u8, b: usize, c_xq: *const common.XQuant) [R]f32 {
            var d: [R]f32 = undefined;
            var dmin: [R]f32 = undefined;
            var scales: [R][]const u8 = undefined;
            var qs: [R][*]const u8 = undefined;
            var d_acc: [R]f32 = @splat(0.0);
            var m_acc: [R]f32 = @splat(0.0);
            inline for (0..R) |r| {
                d[r] = common.readF16LE(bp[r], 0);
                dmin[r] = common.readF16LE(bp[r], 2);
                scales[r] = bp[r][4..16];
                qs[r] = bp[r] + 16;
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
                inline for (0..R) |r| {
                    var sc_lo: u8 = undefined;
                    var m_lo: u8 = undefined;
                    var sc_hi: u8 = undefined;
                    var m_hi: u8 = undefined;
                    quant.getScaleMinK4(g * 2 + 0, scales[r], &sc_lo, &m_lo);
                    quant.getScaleMinK4(g * 2 + 1, scales[r], &sc_hi, &m_hi);
                    const raw32: common.V32u = qs[r][g * 32 ..][0..32].*;
                    const dot_lo = common.dotU8I8_32(raw32 & common.nib_mask_32, x_lo);
                    const dot_hi = common.dotU8I8_32(raw32 >> common.shift4_32, x_hi);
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

/// Q4_K GEMV: y = W @ x. Computes the sparsity mask once and delegates to `gemvQ4_KMasked`.
pub fn gemvQ4_K(x: [*]const f32, w: [*]const u8, y: [*]f32, n: usize, k: usize) void {
    const bs = quant.quant_super_block_elems;
    const nb = (k + bs - 1) / bs;
    const mask = sparsity.blockMask(x, nb, bs, k);
    gemvQ4_KMasked(x, w, y, n, k, &mask);
}

/// Tiled Q4_K GEMM for `T` tokens over `n_rows` output rows: dequantizes each
/// super-block once and accumulates against `T` activation vectors in registers.
pub fn gemmQ4_KRows(
    comptime T: usize,
    x: [*]const f32,
    w: [*]const u8,
    y: [*]f32,
    y_stride: usize,
    n_rows: usize,
    n_in: usize,
) void {
    for (0..n_rows) |row| {
        dotQ4_KTile(1, T, x, w, y, y_stride, row, n_in, null);
    }
}

/// Chunked AVX2 Q8 tiled Q4_K GEMM: unpacks each super-block once and reuses it across `T` tokens.
pub fn gemmQ4_K_Q8Chunk(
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
    common.gemmQ8RowLoop(T, quant.q4_k_block_bytes, quant.quant_super_block_elems, xq, w, w_row_bytes, y, y_stride, n_rows, chunk_k, first_chunk, struct {
        inline fn dot(comptime TT: usize, bp: [*]const u8, b: usize, c_xq: *const [TT]common.XQuantChunk, acc: *[TT]f32) void {
            const d = common.readF16LE(bp, 0);
            const dmin = common.readF16LE(bp, 2);
            const scales = bp[4..16];
            const qs = bp + 16;
            const q8_base = b * 8;
            inline for (0..4) |g| {
                var sc_lo: u8 = undefined;
                var m_lo: u8 = undefined;
                var sc_hi: u8 = undefined;
                var m_hi: u8 = undefined;
                quant.getScaleMinK4(g * 2 + 0, scales, &sc_lo, &m_lo);
                quant.getScaleMinK4(g * 2 + 1, scales, &sc_hi, &m_hi);
                const raw32: common.V32u = qs[g * 32 ..][0..32].*;
                const w_lo = raw32 & common.nib_mask_32;
                const w_hi = raw32 >> common.shift4_32;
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

test "gemvQ4_K uniform weights" {
    // 2 rows, k=256 (one super-block per row). d=1.0, dmin=0.0.
    // scales: sc=1 for all 8 group indices, m=0.
    // All qs nibbles = 1 → weight = 1 per element, x = all 1.0.
    // y = d * sc * sum(q) = 1.0 * 1 * 256 = 256.0
    const bpb = quant.q4_k_block_bytes; // 144
    var w: [2 * bpb]u8 = undefined;
    for (0..2) |r| {
        const base = r * bpb;
        w[base + 0] = 0x00;
        w[base + 1] = 0x3C; // d = f16(1.0)
        w[base + 2] = 0x00;
        w[base + 3] = 0x00; // dmin = f16(0.0)
        // scales[12]: sc=1 for j<4, m=0 for j<4, sc low nibble=1 for j>=4
        for (4..16) |i| w[base + i] = 0;
        w[base + 4] = 1;
        w[base + 5] = 1;
        w[base + 6] = 1;
        w[base + 7] = 1;
        w[base + 12] = 1;
        w[base + 13] = 1;
        w[base + 14] = 1;
        w[base + 15] = 1;
        // qs[128]: lo=1, hi=1 → 0x11
        for (16..144) |i| w[base + i] = 0x11;
    }
    const bs = quant.quant_super_block_elems;
    var x: [bs]f32 = undefined;
    for (&x) |*v| v.* = 1.0;
    var y: [2]f32 = undefined;
    gemvQ4_K(&x, &w, &y, 2, bs);
    for (0..2) |i| try std.testing.expectApproxEqAbs(@as(f32, 256.0), y[i], 0.01);
}

test "gemvQ4_K all zeros" {
    // 2 rows, k=256. All nibbles = 0, dmin = 0. y = 0.
    const bpb = quant.q4_k_block_bytes;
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
        for (16..144) |i| w[base + i] = 0x00;
    }
    var x: [bs]f32 = undefined;
    for (&x) |*v| v.* = 1.0;
    var y: [2]f32 = undefined;
    gemvQ4_K(&x, &w, &y, 2, bs);
    for (0..2) |i| try std.testing.expectApproxEqAbs(@as(f32, 0.0), y[i], 0.01);
}

test "gemvQ4_K dmin subtraction" {
    // 1 row, k=256. d=1.0, dmin=f16(0.5). sc=1, m=1 for all groups.
    // All qs nibbles=1 → raw sum = 256. dmin subtraction = 0.5 * 1 * 256 = 128.
    // y = d * sc * sum(q) - dmin * m * 256 = 1.0*1*256 - 0.5*1*256 = 128.0
    const bpb = quant.q4_k_block_bytes;
    const bs = quant.quant_super_block_elems;
    var w: [bpb]u8 = undefined;
    w[0] = 0x00;
    w[1] = 0x3C; // d = f16(1.0)
    w[2] = 0x00;
    w[3] = 0x38; // dmin = f16(0.5)
    // scales[12]: getScaleMinK4 encoding.
    // For j<4: sc = q[j] & 0x3F, m = q[j+4] & 0x3F → sc=1, m=1.
    // For j>=4: sc = (q[j+4]&0xF) | ((q[j-4]>>6)<<4), m = (q[j+4]>>4) | ((q[j]>>6)<<4).
    for (4..16) |i| w[i] = 0;
    // Groups 0-3 (j<4): q[0..3]=1 for sc=1, q[4..7]=1 for m=1
    w[4] = 1;
    w[5] = 1;
    w[6] = 1;
    w[7] = 1;
    w[8] = 1;
    w[9] = 1;
    w[10] = 1;
    w[11] = 1;
    // Groups 4-7 (j>=4): sc = (q[j+4]&0xF)|((q[j-4]>>6)<<4), m = (q[j+4]>>4)|((q[j]>>6)<<4)
    // For sc=1: q[j+4]&0xF = 1 → low nibble = 1
    // For m=1: q[j+4]>>4 = 1 → high nibble = 1, so q[j+4] = 0x11
    w[12] = 0x11;
    w[13] = 0x11;
    w[14] = 0x11;
    w[15] = 0x11;
    // qs[128]: lo=1, hi=1 → 0x11
    for (16..144) |i| w[i] = 0x11;
    var x: [bs]f32 = undefined;
    for (&x) |*v| v.* = 1.0;
    var y: [1]f32 = undefined;
    gemvQ4_K(&x, &w, &y, 1, bs);
    try std.testing.expectApproxEqAbs(@as(f32, 128.0), y[0], 0.1);
}

test "gemvQ4_K single row" {
    // n=1 exercises the single-row fallback.
    // d=0.5, dmin=0, sc=1, m=0, all nibbles=2 → q=2.
    // y = 0.5 * 1 * 256 * 2 = 256.0
    const bpb = quant.q4_k_block_bytes;
    const bs = quant.quant_super_block_elems;
    var w: [bpb]u8 = undefined;
    w[0] = 0x00;
    w[1] = 0x38; // d = f16(0.5)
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
    for (16..144) |i| w[i] = 0x22; // lo=2, hi=2
    var x: [bs]f32 = undefined;
    for (&x) |*v| v.* = 1.0;
    var y: [1]f32 = undefined;
    gemvQ4_K(&x, &w, &y, 1, bs);
    try std.testing.expectApproxEqAbs(@as(f32, 256.0), y[0], 0.1);
}

test "fuzz: gemvQ4_K" {
    try std.testing.fuzz({}, struct {
        fn f(_: void, smith: *std.testing.Smith) !void {
            const bpb = quant.q4_k_block_bytes; // 144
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
            // Clamp d and dmin (f16) to finite for each row.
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
            gemvQ4_K(&x, &w, &y, n, k);
            for (y) |v| try std.testing.expect(std.math.isFinite(v));
        }
    }.f, .{});
}

test "gemmQ4_K_Q8Chunk matches gemmQ4_KRows within 1% across chunks" {
    const bpb = quant.q4_k_block_bytes;
    const bs = quant.quant_super_block_elems;
    const T = 4;
    const n_rows = 4;
    const n_in = 1280; // 1024 full chunk + 256 tail chunk
    const nb = n_in / bs;
    const rb = nb * bpb;
    var prng = std.Random.DefaultPrng.init(0x444B0001);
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
    gemmQ4_KRows(T, &x, &w, &y_ref, n_rows, n_rows, n_in);

    var k_off: usize = 0;
    while (k_off < n_in) {
        const chunk_k = @min(common.max_q8_chunk_blocks * common.q8_input_block_elems, n_in - k_off);
        var xq: [T]common.XQuantChunk = undefined;
        for (0..T) |t| try std.testing.expect(common.quantizeXToQ8Chunk(x[t * n_in + k_off ..].ptr, chunk_k, &xq[t]));
        const b_off = k_off / bs;
        gemmQ4_K_Q8Chunk(T, &xq, w[b_off * bpb ..].ptr, rb, &y_q8, n_rows, n_rows, chunk_k, k_off == 0);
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
