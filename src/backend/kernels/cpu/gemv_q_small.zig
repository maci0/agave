//! CPU GEMV kernels for less common quantization formats.
//! Q4_1, Q5_0, Q2_K, Q3_K: 4-row batched V8 SIMD with factored scales and hoisted BlockMask.

const std = @import("std");
const quant = @import("../../../ops/quant.zig");
const sparsity = @import("activation_sparsity.zig");
const prefetch = @import("prefetch.zig");

const common = @import("gemv_common.zig");

const V8 = common.V8;
const v8zero = common.v8zero;
const V8u = common.V8u;
const V8i8 = common.V8i8;
const V8u16 = common.V8u16;
const V8i16 = common.V8i16;
const nib_mask = common.nib_mask;
const shift2 = common.shift2;
const shift4 = common.shift4;
const shift6 = common.shift6;
const q2_mask_v = common.q2_mask;

/// Q5_0 dequant bias: 5-bit unsigned [0..31] centered to signed [-16..15].
const q5_0_dequant_bias: i8 = -16;
const q5_0_bias_i8: V8i8 = @splat(q5_0_dequant_bias);
const qh_bit_masks: V8u = .{ 1, 2, 4, 8, 16, 32, 64, 128 };
/// Q3_K dequant bias: 3-bit unsigned [0..7] centered to signed [-4..3].
const q3_k_dequant_bias: i8 = -4;
const q3_k_neg4_i8: V8i8 = @splat(q3_k_dequant_bias);
/// Q3_K scale bias: raw 6-bit scale [0..63] centered to signed [-32..31].
const q3_k_scale_bias: i32 = -32;
/// Q2_K 2-bit quantization mask.
const q2_k_bit_mask: u8 = 0x03;
/// Q3_K 2-bit quantization mask for low bits.
const q3_k_lo_mask: u8 = 0x03;

/// Unpack 8 Q5_0 values from low/high nibbles and 1 `qh` byte directly in `i8` space.
/// When the 5th bit is set, `(nib | 16) - 16 == nib`; otherwise `nib - 16`.
inline fn q5_0Chunk(nib: V8u, qh_byte: u8) V8 {
    const has_hi = (@as(V8u, @splat(qh_byte)) & qh_bit_masks) != common.v8u_zero;
    return @floatFromInt(@as(V8i8, @intCast(nib)) + @select(i8, has_hi, common.v8i8_zero, q5_0_bias_i8));
}

inline fn q3ScaleI32(s0: u32, s1: u32, s2: u32, comptime g: usize) i32 {
    const lo_word = if ((g & 4) == 0) s0 else s1;
    const lo_shift: u5 = @intCast((g & 3) * 8 + (if (g >= 8) @as(usize, 4) else 0));
    const hi_shift: u5 = @intCast((g & 3) * 8 + (g / 4) * 2);
    const sc: u32 = ((lo_word >> lo_shift) & 0x0F) | (((s2 >> hi_shift) & 0x03) << 4);
    return @as(i32, @intCast(sc)) + q3_k_scale_bias;
}

/// Decode one Q3_K signed 6-bit sub-block scale directly from the 3 packed `u32` words
/// (matching ggml's `aux[]` shuffle with zero stack array).
inline fn q3Scale(s0: u32, s1: u32, s2: u32, comptime g: usize) f32 {
    return @floatFromInt(q3ScaleI32(s0, s1, s2, g));
}

inline fn q3ScaleRt(s0: u32, s1: u32, s2: u32, g: usize) f32 {
    const lo_word = if ((g & 4) == 0) s0 else s1;
    const lo_shift: u5 = @intCast((g & 3) * 8 + (if (g >= 8) @as(usize, 4) else 0));
    const hi_shift: u5 = @intCast((g & 3) * 8 + (g / 4) * 2);
    const sc: u32 = ((lo_word >> lo_shift) & 0x0F) | (((s2 >> hi_shift) & 0x03) << 4);
    return @floatFromInt(@as(i32, @intCast(sc)) + q3_k_scale_bias);
}

/// Q4_1: 32 values per block, 20 bytes (f16 scale + f16 min + 16 nibble-packed bytes).
/// Uses a caller-computed BlockMask, 4-row batching, V8 SIMD, and factored d/m.
pub fn gemvQ4_1Masked(x: [*]const f32, w: [*]const u8, y: [*]f32, n: usize, k: usize, mask: *const sparsity.BlockMask) void {
    const Ctx = struct { x: [*]const f32, w: [*]const u8, y: [*]f32, k: usize, mask: *const sparsity.BlockMask };
    common.gemvRowLoop(4, n, Ctx{ .x = x, .w = w, .y = y, .k = k, .mask = mask }, struct {
        inline fn run(comptime R: usize, row: usize, c: Ctx) void {
            const bpb = quant.q4_1_block_bytes;
            const qk = quant.quant_block_elems;
            const nb = (c.k + qk - 1) / qk;
            const row_bytes = nb * bpb;
            var acc: [R]V8 = @splat(v8zero);
            var rp: [R][*]const u8 = undefined;
            inline for (0..R) |r| rp[r] = c.w + (row + r) * row_bytes;
            for (0..nb) |b| {
                inline for (0..R) |r| prefetch.weightBlockLine(rp[r], b, bpb);
                prefetch.activation(c.x, (b + 1) * qk);
                if (c.mask.isSparse(b)) continue;
                var bp: [R][*]const u8 = undefined;
                var d: [R]f32 = undefined;
                var m: [R]f32 = undefined;
                inline for (0..R) |r| {
                    bp[r] = rp[r] + b * bpb;
                    d[r] = common.readF16LE(bp[r], 0);
                    m[r] = common.readF16LE(bp[r], 2);
                }
                const bk = b * qk;
                if (bk + qk - 1 < c.k) {
                    const x0: V8 = c.x[bk..][0..8].*;
                    const x1: V8 = c.x[bk + 8 ..][0..8].*;
                    const x2: V8 = c.x[bk + 16 ..][0..8].*;
                    const x3: V8 = c.x[bk + 24 ..][0..8].*;
                    const x_sum_v = (x0 + x1) + (x2 + x3);
                    inline for (0..R) |r| {
                        const raw0: V8u = bp[r][4..12].*;
                        const raw1: V8u = bp[r][12..20].*;
                        const lo0: V8 = @floatFromInt(@as(V8u16, @intCast(raw0 & nib_mask)));
                        const lo1: V8 = @floatFromInt(@as(V8u16, @intCast(raw1 & nib_mask)));
                        const hi0: V8 = @floatFromInt(@as(V8u16, @intCast(raw0 >> shift4)));
                        const hi1: V8 = @floatFromInt(@as(V8u16, @intCast(raw1 >> shift4)));
                        const q_dot = @mulAdd(V8, x0, lo0, @mulAdd(V8, x1, lo1, @mulAdd(V8, x2, hi0, x3 * hi1)));
                        acc[r] = @mulAdd(V8, q_dot, @as(V8, @splat(d[r])), @mulAdd(V8, x_sum_v, @as(V8, @splat(m[r])), acc[r]));
                    }
                } else {
                    var s: [R]f32 = @splat(0.0);
                    for (0..qk / 2) |j| {
                        const gi0 = bk + j;
                        const gi1 = bk + j + qk / 2;
                        if (gi0 < c.k) {
                            const xv = c.x[gi0];
                            inline for (0..R) |r| s[r] = @mulAdd(f32, xv, @as(f32, @floatFromInt(bp[r][4 + j] & 0x0F)) * d[r] + m[r], s[r]);
                        }
                        if (gi1 < c.k) {
                            const xv = c.x[gi1];
                            inline for (0..R) |r| s[r] = @mulAdd(f32, xv, @as(f32, @floatFromInt(bp[r][4 + j] >> 4)) * d[r] + m[r], s[r]);
                        }
                    }
                    inline for (0..R) |r| acc[r][0] += s[r];
                }
            }
            inline for (0..R) |r| c.y[row + r] = @reduce(.Add, acc[r]);
        }
    }.run);
}

/// Q4_1 GEMV using pre-quantized `XQuant` and AVX2 unsigned `vpmaddubsw` + `vpmaddwd`.
/// Caller guarantees `k == xq.n_blocks * 32`.
pub fn gemvQ4_1_Q8(xq: *const common.XQuant, w: [*]const u8, y: [*]f32, n: usize, k: usize, mask: *const sparsity.BlockMask) void {
    const nb = k / quant.quant_block_elems;
    std.debug.assert(nb == xq.n_blocks);
    const Ctx = struct { xq: *const common.XQuant, w: [*]const u8, y: [*]f32, nb: usize, mask: *const sparsity.BlockMask };
    common.gemvRowLoop(4, n, Ctx{ .xq = xq, .w = w, .y = y, .nb = nb, .mask = mask }, struct {
        inline fn run(comptime R: usize, row: usize, c: Ctx) void {
            const bpb = quant.q4_1_block_bytes;
            const row_bytes = c.nb * bpb;
            var acc: [R]f32 = @splat(0.0);
            var rp: [R][*]const u8 = undefined;
            inline for (0..R) |r| rp[r] = c.w + (row + r) * row_bytes;
            for (0..c.nb) |b| {
                inline for (0..R) |r| prefetch.weightBlockLine(rp[r], b, bpb);
                if (c.mask.isSparse(b)) continue;
                const xd = c.xq.d[b];
                if (xd == 0.0) continue;
                const xv: common.V32i8 = c.xq.q[b];
                const xs: f32 = @floatFromInt(c.xq.sum_i32[b]);
                inline for (0..R) |r| {
                    const bp = rp[r] + b * bpb;
                    const d = common.readF16LE(bp, 0);
                    const m = common.readF16LE(bp, 2);
                    const raw16: common.V16u = bp[4..20].*;
                    const w_u8 = common.join16To32(raw16 & common.nib_mask_16, raw16 >> common.shift4_16);
                    const dot = common.dotU8I8_32(w_u8, xv);
                    acc[r] = @mulAdd(f32, @mulAdd(f32, @floatFromInt(dot), d, xs * m), xd, acc[r]);
                }
            }
            inline for (0..R) |r| c.y[row + r] = acc[r];
        }
    }.run);
}

/// Q4_1 GEMV: y = W @ x. Computes the sparsity mask once and delegates to `gemvQ4_1Masked`.
pub fn gemvQ4_1(x: [*]const f32, w: [*]const u8, y: [*]f32, n: usize, k: usize) void {
    const qk = quant.quant_block_elems;
    const nb = (k + qk - 1) / qk;
    const mask = sparsity.blockMask(x, nb, qk, k);
    gemvQ4_1Masked(x, w, y, n, k, &mask);
}

/// Q5_0: 32 values per block, 22 bytes (f16 scale + 4 bytes qh + 16 nibble-packed bytes).
/// Uses byte-level `qh` bit-tests with `@select` directly into `i8` (no `V8u32` roundtrip).
pub fn gemvQ5_0Masked(x: [*]const f32, w: [*]const u8, y: [*]f32, n: usize, k: usize, mask: *const sparsity.BlockMask) void {
    const Ctx = struct { x: [*]const f32, w: [*]const u8, y: [*]f32, k: usize, mask: *const sparsity.BlockMask };
    common.gemvRowLoop(4, n, Ctx{ .x = x, .w = w, .y = y, .k = k, .mask = mask }, struct {
        inline fn run(comptime R: usize, row: usize, c: Ctx) void {
            const bpb = quant.q5_0_block_bytes;
            const qk = quant.quant_block_elems;
            const nb = (c.k + qk - 1) / qk;
            const row_bytes = nb * bpb;
            var acc: [R]V8 = @splat(v8zero);
            var rp: [R][*]const u8 = undefined;
            inline for (0..R) |r| rp[r] = c.w + (row + r) * row_bytes;
            for (0..nb) |b| {
                inline for (0..R) |r| prefetch.weightBlockLine(rp[r], b, bpb);
                prefetch.activation(c.x, (b + 1) * qk);
                if (c.mask.isSparse(b)) continue;
                var bp: [R][*]const u8 = undefined;
                var d: [R]f32 = undefined;
                inline for (0..R) |r| {
                    bp[r] = rp[r] + b * bpb;
                    d[r] = common.readF16LE(bp[r], 0);
                }
                const bk = b * qk;
                if (bk + qk - 1 < c.k) {
                    const x0: V8 = c.x[bk..][0..8].*;
                    const x1: V8 = c.x[bk + 8 ..][0..8].*;
                    const x2: V8 = c.x[bk + 16 ..][0..8].*;
                    const x3: V8 = c.x[bk + 24 ..][0..8].*;
                    inline for (0..R) |r| {
                        const raw0: V8u = bp[r][6..14].*;
                        const raw1: V8u = bp[r][14..22].*;
                        const lo0 = q5_0Chunk(raw0 & nib_mask, bp[r][2]);
                        const lo1 = q5_0Chunk(raw1 & nib_mask, bp[r][3]);
                        const hi0 = q5_0Chunk(raw0 >> shift4, bp[r][4]);
                        const hi1 = q5_0Chunk(raw1 >> shift4, bp[r][5]);
                        const block_v = @mulAdd(V8, x0, lo0, @mulAdd(V8, x1, lo1, @mulAdd(V8, x2, hi0, x3 * hi1)));
                        acc[r] = @mulAdd(V8, block_v, @as(V8, @splat(d[r])), acc[r]);
                    }
                } else {
                    var qh: [R]u32 = undefined;
                    var bs: [R]f32 = @splat(0.0);
                    inline for (0..R) |r| qh[r] = std.mem.readInt(u32, bp[r][2..6], .little);
                    for (0..16) |j| {
                        const gi0 = bk + j;
                        const gi1 = bk + j + 16;
                        if (gi0 < c.k) {
                            const xv = c.x[gi0];
                            inline for (0..R) |r| {
                                const qv: i8 = @as(i8, @intCast((bp[r][6 + j] & 0x0F) | (@as(u8, @truncate((qh[r] >> @intCast(j)) & 1)) << 4))) + q5_0_dequant_bias;
                                bs[r] = @mulAdd(f32, xv, @floatFromInt(qv), bs[r]);
                            }
                        }
                        if (gi1 < c.k) {
                            const xv = c.x[gi1];
                            inline for (0..R) |r| {
                                const qv: i8 = @as(i8, @intCast((bp[r][6 + j] >> 4) | (@as(u8, @truncate((qh[r] >> @intCast(j + 16)) & 1)) << 4))) + q5_0_dequant_bias;
                                bs[r] = @mulAdd(f32, xv, @floatFromInt(qv), bs[r]);
                            }
                        }
                    }
                    inline for (0..R) |r| acc[r][0] = @mulAdd(f32, bs[r], d[r], acc[r][0]);
                }
            }
            inline for (0..R) |r| c.y[row + r] = @reduce(.Add, acc[r]);
        }
    }.run);
}

/// Q5_0 GEMV using pre-quantized `XQuant` and AVX2 unsigned 5-bit `vpmaddubsw` + `vpmaddwd`.
/// Caller guarantees `k == xq.n_blocks * 32`.
pub fn gemvQ5_0_Q8(xq: *const common.XQuant, w: [*]const u8, y: [*]f32, n: usize, k: usize, mask: *const sparsity.BlockMask) void {
    const nb = k / quant.quant_block_elems;
    std.debug.assert(nb == xq.n_blocks);
    const bit_m: common.V32u = .{
        1, 2, 4, 8, 16, 32, 64, 128,
        1, 2, 4, 8, 16, 32, 64, 128,
        1, 2, 4, 8, 16, 32, 64, 128,
        1, 2, 4, 8, 16, 32, 64, 128,
    };
    const v32u_16: common.V32u = @splat(16);
    const Ctx = struct { xq: *const common.XQuant, w: [*]const u8, y: [*]f32, nb: usize, mask: *const sparsity.BlockMask };
    common.gemvRowLoop(4, n, Ctx{ .xq = xq, .w = w, .y = y, .nb = nb, .mask = mask }, struct {
        inline fn run(comptime R: usize, row: usize, c: Ctx) void {
            const bpb = quant.q5_0_block_bytes;
            const row_bytes = c.nb * bpb;
            var acc: [R]f32 = @splat(0.0);
            var rp: [R][*]const u8 = undefined;
            inline for (0..R) |r| rp[r] = c.w + (row + r) * row_bytes;
            for (0..c.nb) |b| {
                inline for (0..R) |r| prefetch.weightBlockLine(rp[r], b, bpb);
                if (c.mask.isSparse(b)) continue;
                const xd = c.xq.d[b];
                if (xd == 0.0) continue;
                const xv: common.V32i8 = c.xq.q[b];
                const bias_sum = 16 * c.xq.sum_i32[b];
                inline for (0..R) |r| {
                    const bp = rp[r] + b * bpb;
                    const d = common.readF16LE(bp, 0);
                    const qh_rep: common.V32u = .{
                        bp[2], bp[2], bp[2], bp[2], bp[2], bp[2], bp[2], bp[2],
                        bp[3], bp[3], bp[3], bp[3], bp[3], bp[3], bp[3], bp[3],
                        bp[4], bp[4], bp[4], bp[4], bp[4], bp[4], bp[4], bp[4],
                        bp[5], bp[5], bp[5], bp[5], bp[5], bp[5], bp[5], bp[5],
                    };
                    const hi_bit: common.V32u = @select(u8, (qh_rep & bit_m) != common.v32u_zero, v32u_16, common.v32u_zero);
                    const raw16: common.V16u = bp[6..22].*;
                    const w_u8 = common.join16To32(raw16 & common.nib_mask_16, raw16 >> common.shift4_16) | hi_bit;
                    const dot = common.dotU8I8_32(w_u8, xv);
                    acc[r] = @mulAdd(f32, @floatFromInt(dot - bias_sum), d * xd, acc[r]);
                }
            }
            inline for (0..R) |r| c.y[row + r] = acc[r];
        }
    }.run);
}

/// Q5_0 GEMV: y = W @ x. Computes the sparsity mask once and delegates to `gemvQ5_0Masked`.
pub fn gemvQ5_0(x: [*]const f32, w: [*]const u8, y: [*]f32, n: usize, k: usize) void {
    const qk = quant.quant_block_elems;
    const nb = (k + qk - 1) / qk;
    const mask = sparsity.blockMask(x, nb, qk, k);
    gemvQ5_0Masked(x, w, y, n, k, &mask);
}

/// Q2_K: 256 values per super-block, 84 bytes (scales[16] + qs[64] + d(f16) + dmin(f16)).
/// Uses 8-byte `qs` loads with 4-way shift unpack, shared `x` deinterleave, and hoisted `d`/`dmin`.
pub fn gemvQ2_KMasked(x: [*]const f32, w: [*]const u8, y: [*]f32, n: usize, k: usize, mask: *const sparsity.BlockMask) void {
    const Ctx = struct { x: [*]const f32, w: [*]const u8, y: [*]f32, k: usize, mask: *const sparsity.BlockMask };
    common.gemvRowLoop(4, n, Ctx{ .x = x, .w = w, .y = y, .k = k, .mask = mask }, struct {
        inline fn run(comptime R: usize, row: usize, c: Ctx) void {
            const bpb = quant.q2_k_block_bytes;
            const bs = quant.quant_super_block_elems;
            const nb = (c.k + bs - 1) / bs;
            const row_bytes = nb * bpb;
            var acc: [R]V8 = @splat(v8zero);
            var rp: [R][*]const u8 = undefined;
            inline for (0..R) |r| rp[r] = c.w + (row + r) * row_bytes;
            for (0..nb) |b| {
                inline for (0..R) |r| prefetch.weightBlock(rp[r], b, bpb);
                prefetch.activation(c.x, (b + 1) * bs);
                if (c.mask.isSparse(b)) continue;
                var bp: [R][*]const u8 = undefined;
                var d: [R]f32 = undefined;
                var dm: [R]f32 = undefined;
                inline for (0..R) |r| {
                    bp[r] = rp[r] + b * bpb;
                    d[r] = common.readF16LE(bp[r], 80);
                    dm[r] = common.readF16LE(bp[r], 82);
                }
                const bk = b * bs;
                if (bk + bs - 1 < c.k) {
                    // Hoist d/dmin outside the 16 sub-block loop (8 pairs of 32 elements).
                    var d_acc: [R]V8 = @splat(v8zero);
                    var m_acc: [R]V8 = @splat(v8zero);
                    inline for (0..8) |pair| {
                        const xv = common.loadX32Stride4(c.x + bk + pair * 32);
                        const x_sum = (xv[0] + xv[1]) + (xv[2] + xv[3]);
                        const q_off = 16 + pair * 8;
                        inline for (0..R) |r| {
                            const raw: V8u = bp[r][q_off..][0..8].*;
                            const q0: V8 = @floatFromInt(raw & q2_mask_v);
                            const q1: V8 = @floatFromInt((raw >> shift2) & q2_mask_v);
                            const q2: V8 = @floatFromInt((raw >> shift4) & q2_mask_v);
                            const q3: V8 = @floatFromInt(raw >> shift6);
                            const q_dot = @mulAdd(V8, xv[0], q0, @mulAdd(V8, xv[1], q1, @mulAdd(V8, xv[2], q2, xv[3] * q3)));
                            const sb_b0 = bp[r][pair * 2];
                            const sb_b1 = bp[r][pair * 2 + 1];
                            const sc0: f32 = @floatFromInt(sb_b0 & 0x0F);
                            const sc1: f32 = @floatFromInt(sb_b1 & 0x0F);
                            const m0: f32 = @floatFromInt(sb_b0 >> 4);
                            const m1: f32 = @floatFromInt(sb_b1 >> 4);
                            const sc_v: V8 = .{ sc0, sc0, sc0, sc0, sc1, sc1, sc1, sc1 };
                            const m_v: V8 = .{ m0, m0, m0, m0, m1, m1, m1, m1 };
                            d_acc[r] = @mulAdd(V8, q_dot, sc_v, d_acc[r]);
                            m_acc[r] = @mulAdd(V8, x_sum, m_v, m_acc[r]);
                        }
                    }
                    inline for (0..R) |r| {
                        acc[r] = @mulAdd(V8, d_acc[r], @as(V8, @splat(d[r])), @mulAdd(V8, m_acc[r], @as(V8, @splat(-dm[r])), acc[r]));
                    }
                } else {
                    var s: [R]f32 = @splat(0.0);
                    for (0..16) |sb| {
                        var d_sc: [R]f32 = undefined;
                        var dm_m: [R]f32 = undefined;
                        inline for (0..R) |r| {
                            d_sc[r] = d[r] * @as(f32, @floatFromInt(bp[r][sb] & 0x0F));
                            dm_m[r] = dm[r] * @as(f32, @floatFromInt(bp[r][sb] >> 4));
                        }
                        for (0..16) |l| {
                            const gi = bk + sb * 16 + l;
                            if (gi >= c.k) break;
                            const qi = sb * 16 + l;
                            const byte_idx = 16 + qi / 4;
                            const shift: u3 = @intCast((qi % 4) * 2);
                            const xv = c.x[gi];
                            inline for (0..R) |r| {
                                s[r] = @mulAdd(f32, xv, d_sc[r] * @as(f32, @floatFromInt((bp[r][byte_idx] >> shift) & q2_k_bit_mask)) - dm_m[r], s[r]);
                            }
                        }
                    }
                    inline for (0..R) |r| acc[r][0] += s[r];
                }
            }
            inline for (0..R) |r| c.y[row + r] = @reduce(.Add, acc[r]);
        }
    }.run);
}

/// Q2_K GEMV using pre-quantized stride-4 `XQuant` (`permuteXQuantStride4`) and AVX2 int-dot.
/// Caller guarantees `k` is a multiple of 256 matching `xq_s4.n_blocks * 32`.
pub fn gemvQ2_K_Q8(xq_s4: *const common.XQuant, w: [*]const u8, y: [*]f32, n: usize, k: usize, mask: *const sparsity.BlockMask) void {
    const bs = quant.quant_super_block_elems;
    const nb = k / bs;
    std.debug.assert(nb * 8 == xq_s4.n_blocks);
    const Ctx = struct { xq: *const common.XQuant, w: [*]const u8, y: [*]f32, nb: usize, mask: *const sparsity.BlockMask };
    common.gemvRowLoop(4, n, Ctx{ .xq = xq_s4, .w = w, .y = y, .nb = nb, .mask = mask }, struct {
        inline fn run(comptime R: usize, row: usize, c: Ctx) void {
            const bpb = quant.q2_k_block_bytes;
            const row_bytes = c.nb * bpb;
            var acc: [R]f32 = @splat(0.0);
            var rp: [R][*]const u8 = undefined;
            inline for (0..R) |r| rp[r] = c.w + (row + r) * row_bytes;
            for (0..c.nb) |b| {
                inline for (0..R) |r| prefetch.weightBlock(rp[r], b, bpb);
                if (c.mask.isSparse(b)) continue;
                var bp: [R][*]const u8 = undefined;
                var d: [R]f32 = undefined;
                var dm: [R]f32 = undefined;
                var d_acc: [R]f32 = @splat(0.0);
                var m_acc: [R]f32 = @splat(0.0);
                inline for (0..R) |r| {
                    bp[r] = rp[r] + b * bpb;
                    d[r] = common.readF16LE(bp[r], 80);
                    dm[r] = common.readF16LE(bp[r], 82);
                }
                const q8_base = b * 8;
                inline for (0..8) |pair| {
                    const q8_b = q8_base + pair;
                    const xd = c.xq.d[q8_b];
                    if (xd != 0.0) {
                        const xv: common.V32i8 = c.xq.q[q8_b];
                        const s_lo = c.xq.sum_lo[q8_b];
                        const s_hi = c.xq.sum_hi[q8_b];
                        const q_off = 16 + pair * 8;
                        inline for (0..R) |r| {
                            const w_u8 = common.unpackQ2Stride4(bp[r] + q_off);
                            const h = common.reduceStride4Half16(common.dotU8I8_32Vec(w_u8, xv));
                            const sb0 = bp[r][pair * 2];
                            const sb1 = bp[r][pair * 2 + 1];
                            const d_sum = h[0] * @as(i32, sb0 & 0x0F) + h[1] * @as(i32, sb1 & 0x0F);
                            const m_sum = s_lo * @as(i32, sb0 >> 4) + s_hi * @as(i32, sb1 >> 4);
                            d_acc[r] = @mulAdd(f32, @floatFromInt(d_sum), xd, d_acc[r]);
                            m_acc[r] = @mulAdd(f32, @floatFromInt(m_sum), xd, m_acc[r]);
                        }
                    }
                }
                inline for (0..R) |r| {
                    acc[r] = @mulAdd(f32, d_acc[r], d[r], @mulAdd(f32, -m_acc[r], dm[r], acc[r]));
                }
            }
            inline for (0..R) |r| c.y[row + r] = acc[r];
        }
    }.run);
}

/// Q2_K GEMV: y = W @ x. Computes the sparsity mask once and delegates to `gemvQ2_KMasked`.
pub fn gemvQ2_K(x: [*]const f32, w: [*]const u8, y: [*]f32, n: usize, k: usize) void {
    const bs = quant.quant_super_block_elems;
    const nb = (k + bs - 1) / bs;
    const mask = sparsity.blockMask(x, nb, bs, k);
    gemvQ2_KMasked(x, w, y, n, k, &mask);
}

/// Q3_K: 256 values per super-block, 110 bytes (hmask[32] + qs[64] + scales[12] + d(f16)).
/// Hoists and pre-shuffles `hmask[0..32]` once per block, decodes scales from 3 `u32` regs
/// (zero stack array), widens `qs` loads to 8 bytes, and applies `-4`/`0` via byte-mask select.
pub fn gemvQ3_KMasked(x: [*]const f32, w: [*]const u8, y: [*]f32, n: usize, k: usize, mask: *const sparsity.BlockMask) void {
    const Ctx = struct { x: [*]const f32, w: [*]const u8, y: [*]f32, k: usize, mask: *const sparsity.BlockMask };
    common.gemvRowLoop(4, n, Ctx{ .x = x, .w = w, .y = y, .k = k, .mask = mask }, struct {
        inline fn run(comptime R: usize, row: usize, c: Ctx) void {
            const bpb = quant.q3_k_block_bytes;
            const bs = quant.quant_super_block_elems;
            const nb = (c.k + bs - 1) / bs;
            const row_bytes = nb * bpb;
            var acc: [R]V8 = @splat(v8zero);
            var rp: [R][*]const u8 = undefined;
            inline for (0..R) |r| rp[r] = c.w + (row + r) * row_bytes;
            for (0..nb) |b| {
                inline for (0..R) |r| prefetch.weightBlock(rp[r], b, bpb);
                prefetch.activation(c.x, (b + 1) * bs);
                if (c.mask.isSparse(b)) continue;
                var bp: [R][*]const u8 = undefined;
                var d: [R]f32 = undefined;
                var sc_w0: [R]u32 = undefined;
                var sc_w1: [R]u32 = undefined;
                var sc_w2: [R]u32 = undefined;
                inline for (0..R) |r| {
                    bp[r] = rp[r] + b * bpb;
                    d[r] = common.readF16LE(bp[r], 108);
                    sc_w0[r] = std.mem.readInt(u32, bp[r][96..100], .little);
                    sc_w1[r] = std.mem.readInt(u32, bp[r][100..104], .little);
                    sc_w2[r] = std.mem.readInt(u32, bp[r][104..108], .little);
                }
                const bk = b * bs;
                if (bk + bs - 1 < c.k) {
                    // Hoist hmask[0..32] once per row per super-block, pre-shuffled to match 8B qs loads.
                    var hm: [R][4]V8u = undefined;
                    inline for (0..R) |r| {
                        const hm_raw: @Vector(32, u8) = bp[r][0..32].*;
                        hm[r][0] = @shuffle(u8, hm_raw, undefined, [8]i32{ 0, 4, 8, 12, 16, 20, 24, 28 });
                        hm[r][1] = @shuffle(u8, hm_raw, undefined, [8]i32{ 1, 5, 9, 13, 17, 21, 25, 29 });
                        hm[r][2] = @shuffle(u8, hm_raw, undefined, [8]i32{ 2, 6, 10, 14, 18, 22, 26, 30 });
                        hm[r][3] = @shuffle(u8, hm_raw, undefined, [8]i32{ 3, 7, 11, 15, 19, 23, 27, 31 });
                    }
                    var d_acc: [R]V8 = @splat(v8zero);
                    inline for (0..8) |pair| {
                        const xv = common.loadX32Stride4(c.x + bk + pair * 32);
                        const bit_m: V8u = @splat(@as(u8, 1) << pair);
                        const qs_off: usize = 32 + pair * 8;
                        inline for (0..R) |r| {
                            const raw: V8u = bp[r][qs_off..][0..8].*;
                            const q0_lo = raw & q2_mask_v;
                            const q1_lo = (raw >> shift2) & q2_mask_v;
                            const q2_lo = (raw >> shift4) & q2_mask_v;
                            const q3_lo = raw >> shift6;
                            const q0: V8 = @floatFromInt(@as(V8i8, @intCast(q0_lo)) + @select(i8, (hm[r][0] & bit_m) == common.v8u_zero, q3_k_neg4_i8, common.v8i8_zero));
                            const q1: V8 = @floatFromInt(@as(V8i8, @intCast(q1_lo)) + @select(i8, (hm[r][1] & bit_m) == common.v8u_zero, q3_k_neg4_i8, common.v8i8_zero));
                            const q2: V8 = @floatFromInt(@as(V8i8, @intCast(q2_lo)) + @select(i8, (hm[r][2] & bit_m) == common.v8u_zero, q3_k_neg4_i8, common.v8i8_zero));
                            const q3: V8 = @floatFromInt(@as(V8i8, @intCast(q3_lo)) + @select(i8, (hm[r][3] & bit_m) == common.v8u_zero, q3_k_neg4_i8, common.v8i8_zero));
                            const q_dot = @mulAdd(V8, xv[0], q0, @mulAdd(V8, xv[1], q1, @mulAdd(V8, xv[2], q2, xv[3] * q3)));
                            const sc0 = q3Scale(sc_w0[r], sc_w1[r], sc_w2[r], pair * 2);
                            const sc1 = q3Scale(sc_w0[r], sc_w1[r], sc_w2[r], pair * 2 + 1);
                            const sc_v: V8 = .{ sc0, sc0, sc0, sc0, sc1, sc1, sc1, sc1 };
                            d_acc[r] = @mulAdd(V8, q_dot, sc_v, d_acc[r]);
                        }
                    }
                    inline for (0..R) |r| acc[r] = @mulAdd(V8, d_acc[r], @as(V8, @splat(d[r])), acc[r]);
                } else {
                    var s: [R]f32 = @splat(0.0);
                    for (0..16) |sb| {
                        const sub_bk = bk + sb * 16;
                        if (sub_bk >= c.k) break;
                        const hm_bit: u3 = @intCast(sb / 2);
                        const hm_base: usize = (sb % 2) * 16;
                        const qs_off: usize = 32 + sb * 4;
                        var bsum: [R]f32 = @splat(0.0);
                        for (0..16) |l| {
                            if (sub_bk + l >= c.k) break;
                            const shift: u3 = @intCast((l % 4) * 2);
                            const q_off = qs_off + l / 4;
                            const h_off = hm_base + l;
                            const xv = c.x[sub_bk + l];
                            inline for (0..R) |r| {
                                const q3: i8 = @as(i8, @intCast(((bp[r][q_off] >> shift) & q3_k_lo_mask) | (((bp[r][h_off] >> hm_bit) & 1) << 2))) + q3_k_dequant_bias;
                                bsum[r] = @mulAdd(f32, xv, @floatFromInt(q3), bsum[r]);
                            }
                        }
                        inline for (0..R) |r| {
                            s[r] = @mulAdd(f32, bsum[r], d[r] * q3ScaleRt(sc_w0[r], sc_w1[r], sc_w2[r], sb), s[r]);
                        }
                    }
                    inline for (0..R) |r| acc[r][0] += s[r];
                }
            }
            inline for (0..R) |r| c.y[row + r] = @reduce(.Add, acc[r]);
        }
    }.run);
}

/// Q3_K GEMV using pre-quantized stride-4 `XQuant` (`permuteXQuantStride4`) and AVX2 unsigned int-dot.
/// Uses unsigned 3-bit `[0..7]` with `-4 * sum_lo/sum_hi` bias subtraction (skips `vpabsb`/`vpsignb`).
/// Caller guarantees `k` is a multiple of 256 matching `xq_s4.n_blocks * 32`.
pub fn gemvQ3_K_Q8(xq_s4: *const common.XQuant, w: [*]const u8, y: [*]f32, n: usize, k: usize, mask: *const sparsity.BlockMask) void {
    const bs = quant.quant_super_block_elems;
    const nb = k / bs;
    std.debug.assert(nb * 8 == xq_s4.n_blocks);
    const v32u_4: common.V32u = @splat(4);
    const Ctx = struct { xq: *const common.XQuant, w: [*]const u8, y: [*]f32, nb: usize, mask: *const sparsity.BlockMask };
    common.gemvRowLoop(4, n, Ctx{ .xq = xq_s4, .w = w, .y = y, .nb = nb, .mask = mask }, struct {
        inline fn run(comptime R: usize, row: usize, c: Ctx) void {
            const bpb = quant.q3_k_block_bytes;
            const row_bytes = c.nb * bpb;
            var acc: [R]f32 = @splat(0.0);
            var rp: [R][*]const u8 = undefined;
            inline for (0..R) |r| rp[r] = c.w + (row + r) * row_bytes;
            for (0..c.nb) |b| {
                inline for (0..R) |r| prefetch.weightBlock(rp[r], b, bpb);
                if (c.mask.isSparse(b)) continue;
                var bp: [R][*]const u8 = undefined;
                var d: [R]f32 = undefined;
                var sc_w0: [R]u32 = undefined;
                var sc_w1: [R]u32 = undefined;
                var sc_w2: [R]u32 = undefined;
                var hm_s4: [R]common.V32u = undefined;
                var d_acc: [R]f32 = @splat(0.0);
                inline for (0..R) |r| {
                    bp[r] = rp[r] + b * bpb;
                    d[r] = common.readF16LE(bp[r], 108);
                    sc_w0[r] = std.mem.readInt(u32, bp[r][96..100], .little);
                    sc_w1[r] = std.mem.readInt(u32, bp[r][100..104], .little);
                    sc_w2[r] = std.mem.readInt(u32, bp[r][104..108], .little);
                    const hm_raw: common.V32u = bp[r][0..32].*;
                    hm_s4[r] = @shuffle(u8, hm_raw, undefined, common.stride4_shuffle32);
                }
                const q8_base = b * 8;
                inline for (0..8) |pair| {
                    const q8_b = q8_base + pair;
                    const xd = c.xq.d[q8_b];
                    if (xd != 0.0) {
                        const xv: common.V32i8 = c.xq.q[q8_b];
                        const b4_lo = 4 * c.xq.sum_lo[q8_b];
                        const b4_hi = 4 * c.xq.sum_hi[q8_b];
                        const bit_m: common.V32u = @splat(@as(u8, 1) << pair);
                        const qs_off: usize = 32 + pair * 8;
                        inline for (0..R) |r| {
                            const lo2 = common.unpackQ2Stride4(bp[r] + qs_off);
                            const hi_bit: common.V32u = @select(u8, (hm_s4[r] & bit_m) != common.v32u_zero, v32u_4, common.v32u_zero);
                            const h = common.reduceStride4Half16(common.dotU8I8_32Vec(lo2 | hi_bit, xv));
                            const sc0 = q3ScaleI32(sc_w0[r], sc_w1[r], sc_w2[r], pair * 2);
                            const sc1 = q3ScaleI32(sc_w0[r], sc_w1[r], sc_w2[r], pair * 2 + 1);
                            const sum_i = sc0 * (h[0] - b4_lo) + sc1 * (h[1] - b4_hi);
                            d_acc[r] = @mulAdd(f32, @floatFromInt(sum_i), xd, d_acc[r]);
                        }
                    }
                }
                inline for (0..R) |r| acc[r] = @mulAdd(f32, d_acc[r], d[r], acc[r]);
            }
            inline for (0..R) |r| c.y[row + r] = acc[r];
        }
    }.run);
}

/// Q3_K GEMV: y = W @ x. Computes the sparsity mask once and delegates to `gemvQ3_KMasked`.
pub fn gemvQ3_K(x: [*]const f32, w: [*]const u8, y: [*]f32, n: usize, k: usize) void {
    const bs = quant.quant_super_block_elems;
    const nb = (k + bs - 1) / bs;
    const mask = sparsity.blockMask(x, nb, bs, k);
    gemvQ3_KMasked(x, w, y, n, k, &mask);
}

// ── Tests ─────────────────────────────────────────────────────────

test "gemvQ4_1 all zeros" {
    // Q4_1: weight = nibble * d + m. With nibble=0, d=1.0, m=0.0 → weight=0.
    const bpb = quant.q4_1_block_bytes; // 20
    var w: [2 * bpb]u8 = undefined;
    for (0..2) |r| {
        const base = r * bpb;
        // d = f16(1.0) = 0x3C00
        w[base] = 0x00;
        w[base + 1] = 0x3C;
        // m = f16(0.0) = 0x0000
        w[base + 2] = 0x00;
        w[base + 3] = 0x00;
        // All nibbles = 0
        for (0..16) |i| w[base + 4 + i] = 0x00;
    }
    var x: [32]f32 = undefined;
    for (&x) |*v| v.* = 1.0;
    var y: [2]f32 = undefined;
    gemvQ4_1(&x, &w, &y, 2, 32);
    for (0..2) |i| try std.testing.expectApproxEqAbs(@as(f32, 0.0), y[i], 0.01);
}

test "gemvQ4_1 uniform with min offset" {
    // nibble=1, d=1.0, m=0.5 → weight = 1*1.0 + 0.5 = 1.5.
    // x=all 1.0 → y = 32 * 1.5 = 48.0
    const bpb = quant.q4_1_block_bytes;
    var w: [bpb]u8 = undefined;
    // d = f16(1.0)
    w[0] = 0x00;
    w[1] = 0x3C;
    // m = f16(0.5) = 0x3800
    w[2] = 0x00;
    w[3] = 0x38;
    // All nibbles = 1 → byte = 0x11
    for (0..16) |i| w[4 + i] = 0x11;
    var x: [32]f32 = undefined;
    for (&x) |*v| v.* = 1.0;
    var y: [1]f32 = undefined;
    gemvQ4_1(&x, &w, &y, 1, 32);
    try std.testing.expectApproxEqAbs(@as(f32, 48.0), y[0], 0.5);
}

test "gemvQ5_0 all zeros" {
    // Q5_0: value = (lo4 | (hi_bit << 4)) - 16. Value = 16 → 16-16=0.
    // lo4=0, hi_bit=1 → nibble=0, qh bit set → value = (0|16)-16 = 0.
    const bpb = quant.q5_0_block_bytes; // 22
    var w: [2 * bpb]u8 = undefined;
    for (0..2) |r| {
        const base = r * bpb;
        // d = f16(1.0)
        w[base] = 0x00;
        w[base + 1] = 0x3C;
        // qh: all bits set for hi_bit=1 → 0xFFFFFFFF
        w[base + 2] = 0xFF;
        w[base + 3] = 0xFF;
        w[base + 4] = 0xFF;
        w[base + 5] = 0xFF;
        // All nibbles = 0 → bytes = 0x00
        for (0..16) |i| w[base + 6 + i] = 0x00;
    }
    var x: [32]f32 = undefined;
    for (&x) |*v| v.* = 1.0;
    var y: [2]f32 = undefined;
    gemvQ5_0(&x, &w, &y, 2, 32);
    for (0..2) |i| try std.testing.expectApproxEqAbs(@as(f32, 0.0), y[i], 0.01);
}

test "gemvQ5_0 uniform positive" {
    // lo4=1, hi_bit=1 → value = (1|16)-16 = 1. d=1.0, x=all 1.0 → y=32.
    const bpb = quant.q5_0_block_bytes;
    var w: [bpb]u8 = undefined;
    // d = f16(1.0)
    w[0] = 0x00;
    w[1] = 0x3C;
    // qh: all hi bits set
    w[2] = 0xFF;
    w[3] = 0xFF;
    w[4] = 0xFF;
    w[5] = 0xFF;
    // lo nibble=1, hi nibble=1 → byte = 0x11
    for (0..16) |i| w[6 + i] = 0x11;
    var x: [32]f32 = undefined;
    for (&x) |*v| v.* = 1.0;
    var y: [1]f32 = undefined;
    gemvQ5_0(&x, &w, &y, 1, 32);
    try std.testing.expectApproxEqAbs(@as(f32, 32.0), y[0], 0.5);
}

test "gemvQ2_K all zeros" {
    // Q2_K: weight = d * sc * q - dmin * m.
    // With q=0, dmin=0 → weight = 0.
    const bpb = quant.q2_k_block_bytes; // 84
    const bs = quant.quant_super_block_elems; // 256
    var w: [bpb]u8 = undefined;
    @memset(&w, 0);
    // d = f16(1.0) at offset 80
    w[80] = 0x00;
    w[81] = 0x3C;
    // dmin = f16(0.0) at offset 82, already 0
    // scales = 0 (sc=0, m=0), qs = 0 (q=0)
    var x: [bs]f32 = undefined;
    for (&x) |*v| v.* = 1.0;
    var y: [1]f32 = undefined;
    gemvQ2_K(&x, &w, &y, 1, bs);
    try std.testing.expectApproxEqAbs(@as(f32, 0.0), y[0], 0.01);
}

test "gemvQ2_K uniform positive" {
    // q=1 (all 2-bit values = 1), sc=1 (lo nibble), m=0 (hi nibble), d=1.0, dmin=0.
    // weight = 1.0 * 1 * 1 - 0 = 1.0. y = 256 * 1.0 = 256.0
    const bpb = quant.q2_k_block_bytes;
    const bs = quant.quant_super_block_elems;
    var w: [bpb]u8 = undefined;
    @memset(&w, 0);
    // scales[0..16]: lo nibble=1 (sc), hi nibble=0 (m) → byte=0x01
    for (0..16) |i| w[i] = 0x01;
    // qs[16..80]: q=1 for all. 4 values per byte, each 2-bit = 01 → 0b01010101 = 0x55
    for (16..80) |i| w[i] = 0x55;
    // d = f16(1.0) at offset 80
    w[80] = 0x00;
    w[81] = 0x3C;
    // dmin = f16(0.0) at offset 82, already 0
    var x: [bs]f32 = undefined;
    for (&x) |*v| v.* = 1.0;
    var y: [1]f32 = undefined;
    gemvQ2_K(&x, &w, &y, 1, bs);
    try std.testing.expectApproxEqAbs(@as(f32, 256.0), y[0], 1.0);
}

test "gemvQ3_K zero scale produces zero output" {
    // d=0.0 → all weights zero.
    const bpb = quant.q3_k_block_bytes; // 110
    const bs = quant.quant_super_block_elems;
    var w: [bpb]u8 = undefined;
    @memset(&w, 0);
    // d = f16(0.0) at offset 108, already 0
    // Fill hmask, qs, and scales with non-zero to verify d=0 zeroes everything
    for (0..32) |i| w[i] = 0xFF; // hmask
    for (32..96) |i| w[i] = 0xFF; // qs
    for (96..108) |i| w[i] = 0xFF; // raw_scales
    var x: [bs]f32 = undefined;
    for (&x) |*v| v.* = 1.0;
    var y: [1]f32 = undefined;
    gemvQ3_K(&x, &w, &y, 1, bs);
    try std.testing.expectApproxEqAbs(@as(f32, 0.0), y[0], 0.01);
}

test "gemvQ3_K uniform positive" {
    // q_lo=1 (qs byte: 0b01010101=0x55), q_hi=1 (hmask all set).
    // q3 = (1 | (1<<2)) - 4 = 5 - 4 = 1.
    // raw_scales: lo nibble=9, hi nibble=9 → scales[j] = 9-8 = 1.
    // d=1.0 → weight = 1.0 * 1 * 1 = 1.0. y = 256 * 1.0 = 256.0
    const bpb = quant.q3_k_block_bytes;
    const bs = quant.quant_super_block_elems;
    var w: [bpb]u8 = undefined;
    @memset(&w, 0);
    // hmask[0..32]: all bits set → q_hi=1
    for (0..32) |i| w[i] = 0xFF;
    // qs[32..96]: q_lo=1 → each byte = 0b01_01_01_01 = 0x55
    for (32..96) |i| w[i] = 0x55;
    // raw_scales[96..108]: lo nibble=9, hi nibble=9 → 0x99
    // scales[j<8] = (raw[j] & 0xF) - 8 = 9-8 = 1
    // scales[j>=8] = (raw[j-8] >> 4) - 8 = 9-8 = 1
    for (96..108) |i| w[i] = 0x99;
    // d = f16(1.0) at offset 108
    w[108] = 0x00;
    w[109] = 0x3C;
    var x: [bs]f32 = undefined;
    for (&x) |*v| v.* = 1.0;
    var y: [1]f32 = undefined;
    gemvQ3_K(&x, &w, &y, 1, bs);
    try std.testing.expectApproxEqAbs(@as(f32, 256.0), y[0], 2.0);
}

test "gemvQ3_K scale mapping matches ggml's aux shuffle" {
    // ggml's dequantize_row_q3_K builds the 6-bit scales as
    //     scales[j] = (raw[j<8 ? j : j-8] nibble) | (((raw[8 + (j % 4)] >> ((j / 4) * 2)) & 3) << 4) - 32
    // Note the pair: the BYTE index uses j % 4 and the SHIFT uses j / 4. Swapping
    // them still yields plausible-looking numbers, so this pins the mapping with a
    // pattern where the two disagree.
    //
    // raw[9] = 3 with every other scale byte zero puts the only nonzero high-bit
    // pair on group 1 under ggml (byte 9 means j % 4 == 1, shift 0 means j < 4),
    // and on group 4 under the swapped reading (byte 9 means j / 4 == 1).
    const bpb = quant.q3_k_block_bytes;
    const bs = quant.quant_super_block_elems;
    var w: [bpb]u8 = @splat(0);
    for (0..32) |i| w[i] = 0xFF; // hmask all set -> q_hi = 1
    for (32..96) |i| w[i] = 0x55; // qs: q_lo = 1 for every element
    w[96 + 9] = 3; // the discriminating scale byte
    w[108] = 0x00; // d = f16(1.0)
    w[109] = 0x3C;

    // q3 = (q_lo | q_hi << 2) - 4 = (1 | 4) - 4 = 1 for every element, so each
    // group contributes scale[g] * (number of its elements set in x).
    // Probe group 1 alone: elements 16..31.
    var x: [bs]f32 = @splat(0.0);
    for (16..32) |i| x[i] = 1.0;
    var y: [1]f32 = undefined;
    gemvQ3_K(&x, &w, &y, 1, bs);
    // ggml: scale[1] = (0 | 3 << 4) - 32 = 16, so y = 16 * 16 elements = 256.
    try std.testing.expectApproxEqAbs(@as(f32, 256.0), y[0], 1.0);

    // Probe group 4 alone: elements 64..79. Under ggml its scale is 0 - 32 = -32.
    var x4: [bs]f32 = @splat(0.0);
    for (64..80) |i| x4[i] = 1.0;
    gemvQ3_K(&x4, &w, &y, 1, bs);
    try std.testing.expectApproxEqAbs(@as(f32, -512.0), y[0], 1.0);
}

test "fuzz: gemvQ4_1 gemvQ5_0 gemvQ2_K gemvQ3_K" {
    try std.testing.fuzz({}, struct {
        fn f(_: void, smith: *std.testing.Smith) !void {
            // Helper to clamp f16 scale bytes at offset to finite.
            const clampF16 = struct {
                fn c(w: []u8, off: usize) void {
                    const raw = std.mem.readInt(u16, w[off..][0..2], .little);
                    if (raw & 0x7C00 == 0x7C00) {
                        w[off] = 0;
                        w[off + 1] = 0;
                    }
                }
            }.c;

            // -- Q4_1: 2 rows, k=32 --
            {
                const bpb = quant.q4_1_block_bytes; // 20
                const qk = quant.quant_block_elems; // 32
                const n = 2;
                var x: [qk]f32 = undefined;
                var w: [n * bpb]u8 = undefined;
                var y: [n]f32 = undefined;
                var x_raw: [qk * 4]u8 = undefined;
                smith.bytesWithHash(&x_raw, 0);
                smith.bytesWithHash(&w, 1);
                x = @bitCast(x_raw);
                for (&x) |*v| if (!std.math.isFinite(v.*)) {
                    v.* = 0.0;
                };
                for (0..n) |r| {
                    clampF16(&w, r * bpb);
                    clampF16(&w, r * bpb + 2);
                }
                gemvQ4_1(&x, &w, &y, n, qk);
                for (y) |v| std.debug.assert(std.math.isFinite(v));
            }

            // -- Q5_0: 2 rows, k=32 --
            {
                const bpb = quant.q5_0_block_bytes; // 22
                const qk = quant.quant_block_elems;
                const n = 2;
                var x: [qk]f32 = undefined;
                var w: [n * bpb]u8 = undefined;
                var y: [n]f32 = undefined;
                var x_raw: [qk * 4]u8 = undefined;
                smith.bytesWithHash(&x_raw, 2);
                smith.bytesWithHash(&w, 3);
                x = @bitCast(x_raw);
                for (&x) |*v| if (!std.math.isFinite(v.*)) {
                    v.* = 0.0;
                };
                for (0..n) |r| clampF16(&w, r * bpb);
                gemvQ5_0(&x, &w, &y, n, qk);
                for (y) |v| std.debug.assert(std.math.isFinite(v));
            }

            // -- Q2_K: 2 rows, k=256 --
            {
                const bpb = quant.q2_k_block_bytes; // 84
                const bs = quant.quant_super_block_elems; // 256
                const n = 2;
                var x: [bs]f32 = undefined;
                var w: [n * bpb]u8 = undefined;
                var y: [n]f32 = undefined;
                var x_raw: [bs * 4]u8 = undefined;
                smith.bytesWithHash(&x_raw, 4);
                smith.bytesWithHash(&w, 5);
                x = @bitCast(x_raw);
                for (&x) |*v| if (!std.math.isFinite(v.*)) {
                    v.* = 0.0;
                };
                for (0..n) |r| {
                    clampF16(&w, r * bpb + 80);
                    clampF16(&w, r * bpb + 82);
                }
                gemvQ2_K(&x, &w, &y, n, bs);
                for (y) |v| std.debug.assert(std.math.isFinite(v));
            }

            // -- Q3_K: 2 rows, k=256 --
            {
                const bpb = quant.q3_k_block_bytes; // 110
                const bs = quant.quant_super_block_elems;
                const n = 2;
                var x: [bs]f32 = undefined;
                var w: [n * bpb]u8 = undefined;
                var y: [n]f32 = undefined;
                var x_raw: [bs * 4]u8 = undefined;
                smith.bytesWithHash(&x_raw, 6);
                smith.bytesWithHash(&w, 7);
                x = @bitCast(x_raw);
                for (&x) |*v| if (!std.math.isFinite(v.*)) {
                    v.* = 0.0;
                };
                for (0..n) |r| clampF16(&w, r * bpb + 108);
                gemvQ3_K(&x, &w, &y, n, bs);
                for (y) |v| std.debug.assert(std.math.isFinite(v));
            }
        }
    }.f, .{});
}
