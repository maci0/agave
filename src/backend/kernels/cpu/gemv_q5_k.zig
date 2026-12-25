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
    const bs = quant.quant_super_block_elems;
    const nb = k / bs;
    std.debug.assert(nb * 8 == xq.n_blocks);
    const v32u_16: common.V32u = @splat(q5_k_high_bit_int);
    const Ctx = struct { xq: *const common.XQuant, w: [*]const u8, y: [*]f32, nb: usize, mask: *const sparsity.BlockMask };
    common.gemvRowLoop(2, n, Ctx{ .xq = xq, .w = w, .y = y, .nb = nb, .mask = mask }, struct {
        inline fn run(comptime R: usize, row: usize, c: Ctx) void {
            const bpb = quant.q5_k_block_bytes;
            const row_bytes = c.nb * bpb;
            var acc: [R]f32 = @splat(0.0);
            var rp: [R][*]const u8 = undefined;
            inline for (0..R) |r| rp[r] = c.w + (row + r) * row_bytes;
            for (0..c.nb) |b| {
                inline for (0..R) |r| prefetch.weightBlock(rp[r], b, bpb);
                if (c.mask.isSparse(b)) continue;
                var d: [R]f32 = undefined;
                var dmin: [R]f32 = undefined;
                var scales: [R][]const u8 = undefined;
                var qh32: [R]common.V32u = undefined;
                var qs: [R][*]const u8 = undefined;
                var d_acc: [R]f32 = @splat(0.0);
                var m_acc: [R]f32 = @splat(0.0);
                inline for (0..R) |r| {
                    const bp = rp[r] + b * bpb;
                    d[r] = common.readF16LE(bp, 0);
                    dmin[r] = common.readF16LE(bp, 2);
                    scales[r] = bp[4..16];
                    qh32[r] = bp[16..48].*;
                    qs[r] = bp + 48;
                }
                const q8_base = b * 8;
                inline for (0..4) |g| {
                    const q8_lo = q8_base + g * 2;
                    const q8_hi = q8_lo + 1;
                    const x_lo: common.V32i8 = c.xq.q[q8_lo];
                    const x_hi: common.V32i8 = c.xq.q[q8_hi];
                    const xd_lo = c.xq.d[q8_lo];
                    const xd_hi = c.xq.d[q8_hi];
                    const xs_lo = c.xq.sum_i32[q8_lo];
                    const xs_hi = c.xq.sum_i32[q8_hi];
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
                inline for (0..R) |r| {
                    acc[r] = @mulAdd(f32, d_acc[r], d[r], @mulAdd(f32, -m_acc[r], dmin[r], acc[r]));
                }
            }
            inline for (0..R) |r| c.y[row + r] = acc[r];
        }
    }.run);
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
