//! CPU GEMV kernels for less common quantization formats.
//! Q4_1, Q5_0, Q2_K, Q3_K: 4-row batched V8 SIMD with factored scales and hoisted BlockMask.

const std = @import("std");
const quant = @import("../../../ops/quant.zig");
const sparsity = @import("activation_sparsity.zig");
const prefetch = @import("prefetch.zig");

const V8 = @Vector(8, f32);
const v8zero: V8 = @splat(0.0);
const V8u = @Vector(8, u8);
const V8u16 = @Vector(8, u16);
const V8i16 = @Vector(8, i16);
const V8u32 = @Vector(8, u32);
const nib_mask: V8u = @splat(0x0F);
const shift4: @Vector(8, u3) = @splat(4);
const shift2_u8: @Vector(8, u3) = @splat(2);
const one_u8: V8u = @splat(1);
const q2_shuffle: @Vector(8, i32) = .{ 0, 0, 0, 0, 1, 1, 1, 1 };
const q2_shifts: @Vector(8, u3) = .{ 0, 2, 4, 6, 0, 2, 4, 6 };
const qh_shifts: @Vector(8, u5) = .{ 0, 1, 2, 3, 4, 5, 6, 7 };
const u32_one_v: V8u32 = @splat(1);
const u32_sh4_v: @Vector(8, u5) = @splat(4);

/// Q5_0 dequant bias: 5-bit unsigned [0..31] centered to signed [-16..15].
const q5_0_dequant_bias: i8 = -16;
const q5_0_bias_v: V8i16 = @splat(q5_0_dequant_bias);
/// Q3_K dequant bias: 3-bit unsigned [0..7] centered to signed [-4..3].
const q3_k_dequant_bias: i8 = -4;
const q3_k_bias_v: V8i16 = @splat(q3_k_dequant_bias);
/// Q3_K scale bias: raw 6-bit scale [0..63] centered to signed [-32..31].
const q3_k_scale_bias: i8 = -32;
/// Q2_K 2-bit quantization mask.
const q2_k_bit_mask: u8 = 0x03;
const q2_mask_v: V8u = @splat(q2_k_bit_mask);
/// Q3_K 2-bit quantization mask for low bits.
const q3_k_lo_mask: u8 = 0x03;

inline fn extractQhBits(qh_val: u32, comptime bit_off: u5) V8i16 {
    const v: V8u32 = @splat(qh_val >> bit_off);
    const bits: V8u32 = (v >> qh_shifts) & u32_one_v;
    return @intCast(bits << u32_sh4_v);
}

inline fn unpackQ2_8u(qs: [*]const u8) V8u {
    const b: @Vector(2, u8) = qs[0..2].*;
    const rep: V8u = @shuffle(u8, b, b, q2_shuffle);
    return (rep >> q2_shifts) & q2_mask_v;
}

inline fn unpackQ3Scales(raw_scales: *const [12]u8, out: *[16]i8) void {
    inline for (0..8) |j| {
        const lo4: u8 = raw_scales[j] & 0x0F;
        // ggml packs the high 2 bits with the BYTE index from j % 4 and
        // the SHIFT from j / 4 (see its aux[] shuffle in dequantize_row_q3_K).
        const hi_shift: u3 = @intCast((j / 4) * 2);
        const hi2: u8 = (raw_scales[8 + j % 4] >> hi_shift) & 0x03;
        out[j] = @as(i8, @intCast(lo4 | (hi2 << 4))) + q3_k_scale_bias;
    }
    inline for (0..8) |j| {
        const lo4: u8 = raw_scales[j] >> 4;
        const g = 8 + j;
        const hi_shift: u3 = @intCast((g / 4) * 2);
        const hi2: u8 = (raw_scales[8 + g % 4] >> hi_shift) & 0x03;
        out[g] = @as(i8, @intCast(lo4 | (hi2 << 4))) + q3_k_scale_bias;
    }
}

/// Q4_1: 32 values per block, 20 bytes (f16 scale + f16 min + 16 nibble-packed bytes).
/// Uses a caller-computed BlockMask, 4-row batching, V8 SIMD, and factored d/m.
pub fn gemvQ4_1Masked(x: [*]const f32, w: [*]const u8, y: [*]f32, n: usize, k: usize, mask: *const sparsity.BlockMask) void {
    const bpb = quant.q4_1_block_bytes;
    const qk = quant.quant_block_elems;
    const nb = (k + qk - 1) / qk;
    const row_bytes = nb * bpb;

    var row: usize = 0;
    while (row + 4 <= n) : (row += 4) {
        var acc0: V8 = v8zero;
        var acc1: V8 = v8zero;
        var acc2: V8 = v8zero;
        var acc3: V8 = v8zero;
        const rp0 = w + row * row_bytes;
        const rp1 = w + (row + 1) * row_bytes;
        const rp2 = w + (row + 2) * row_bytes;
        const rp3 = w + (row + 3) * row_bytes;
        for (0..nb) |b| {
            prefetch.weightBlock(rp0, b, bpb);
            prefetch.weightBlock(rp1, b, bpb);
            prefetch.weightBlock(rp2, b, bpb);
            prefetch.weightBlock(rp3, b, bpb);
            prefetch.activation(x, (b + 1) * qk);
            if (mask.isSparse(b)) continue;

            const bp0 = rp0 + b * bpb;
            const bp1 = rp1 + b * bpb;
            const bp2 = rp2 + b * bpb;
            const bp3 = rp3 + b * bpb;
            const d0: f32 = @floatCast(@as(f16, @bitCast(std.mem.readInt(u16, bp0[0..2], .little))));
            const d1: f32 = @floatCast(@as(f16, @bitCast(std.mem.readInt(u16, bp1[0..2], .little))));
            const d2: f32 = @floatCast(@as(f16, @bitCast(std.mem.readInt(u16, bp2[0..2], .little))));
            const d3: f32 = @floatCast(@as(f16, @bitCast(std.mem.readInt(u16, bp3[0..2], .little))));
            const m0: f32 = @floatCast(@as(f16, @bitCast(std.mem.readInt(u16, bp0[2..4], .little))));
            const m1: f32 = @floatCast(@as(f16, @bitCast(std.mem.readInt(u16, bp1[2..4], .little))));
            const m2: f32 = @floatCast(@as(f16, @bitCast(std.mem.readInt(u16, bp2[2..4], .little))));
            const m3: f32 = @floatCast(@as(f16, @bitCast(std.mem.readInt(u16, bp3[2..4], .little))));
            const bk = b * qk;
            if (bk + qk - 1 < k) {
                const x0: V8 = x[bk..][0..8].*;
                const x1: V8 = x[bk + 8 ..][0..8].*;
                const x2: V8 = x[bk + 16 ..][0..8].*;
                const x3: V8 = x[bk + 24 ..][0..8].*;
                const x_sum_v = (x0 + x1) + (x2 + x3);
                inline for (.{ .{ bp0, &acc0, d0, m0 }, .{ bp1, &acc1, d1, m1 }, .{ bp2, &acc2, d2, m2 }, .{ bp3, &acc3, d3, m3 } }) |item| {
                    const bp = item[0];
                    const acc = item[1];
                    const raw0: V8u = bp[4..12].*;
                    const raw1: V8u = bp[12..20].*;
                    const lo0: V8 = @floatFromInt(@as(V8u16, @intCast(raw0 & nib_mask)));
                    const lo1: V8 = @floatFromInt(@as(V8u16, @intCast(raw1 & nib_mask)));
                    const hi0: V8 = @floatFromInt(@as(V8u16, @intCast(raw0 >> shift4)));
                    const hi1: V8 = @floatFromInt(@as(V8u16, @intCast(raw1 >> shift4)));
                    const q_dot = @mulAdd(V8, x0, lo0, @mulAdd(V8, x1, lo1, @mulAdd(V8, x2, hi0, x3 * hi1)));
                    acc.* = @mulAdd(V8, q_dot, @as(V8, @splat(item[2])), @mulAdd(V8, x_sum_v, @as(V8, @splat(item[3])), acc.*));
                }
            } else {
                var s0: f32 = 0.0;
                var s1: f32 = 0.0;
                var s2: f32 = 0.0;
                var s3: f32 = 0.0;
                for (0..qk / 2) |j| {
                    const gi0 = bk + j;
                    const gi1 = bk + j + qk / 2;
                    if (gi0 < k) {
                        const xv = x[gi0];
                        s0 = @mulAdd(f32, xv, @as(f32, @floatFromInt(bp0[4 + j] & 0x0F)) * d0 + m0, s0);
                        s1 = @mulAdd(f32, xv, @as(f32, @floatFromInt(bp1[4 + j] & 0x0F)) * d1 + m1, s1);
                        s2 = @mulAdd(f32, xv, @as(f32, @floatFromInt(bp2[4 + j] & 0x0F)) * d2 + m2, s2);
                        s3 = @mulAdd(f32, xv, @as(f32, @floatFromInt(bp3[4 + j] & 0x0F)) * d3 + m3, s3);
                    }
                    if (gi1 < k) {
                        const xv = x[gi1];
                        s0 = @mulAdd(f32, xv, @as(f32, @floatFromInt(bp0[4 + j] >> 4)) * d0 + m0, s0);
                        s1 = @mulAdd(f32, xv, @as(f32, @floatFromInt(bp1[4 + j] >> 4)) * d1 + m1, s1);
                        s2 = @mulAdd(f32, xv, @as(f32, @floatFromInt(bp2[4 + j] >> 4)) * d2 + m2, s2);
                        s3 = @mulAdd(f32, xv, @as(f32, @floatFromInt(bp3[4 + j] >> 4)) * d3 + m3, s3);
                    }
                }
                acc0[0] += s0;
                acc1[0] += s1;
                acc2[0] += s2;
                acc3[0] += s3;
            }
        }
        y[row] = @reduce(.Add, acc0);
        y[row + 1] = @reduce(.Add, acc1);
        y[row + 2] = @reduce(.Add, acc2);
        y[row + 3] = @reduce(.Add, acc3);
    }

    while (row < n) : (row += 1) {
        var acc: V8 = v8zero;
        const rp = w + row * row_bytes;
        for (0..nb) |b| {
            prefetch.weightBlock(rp, b, bpb);
            prefetch.activation(x, (b + 1) * qk);
            if (mask.isSparse(b)) continue;

            const bp = rp + b * bpb;
            const d: f32 = @floatCast(@as(f16, @bitCast(std.mem.readInt(u16, bp[0..2], .little))));
            const m: f32 = @floatCast(@as(f16, @bitCast(std.mem.readInt(u16, bp[2..4], .little))));
            const bk = b * qk;
            if (bk + qk - 1 < k) {
                const x0: V8 = x[bk..][0..8].*;
                const x1: V8 = x[bk + 8 ..][0..8].*;
                const x2: V8 = x[bk + 16 ..][0..8].*;
                const x3: V8 = x[bk + 24 ..][0..8].*;
                const x_sum_v = (x0 + x1) + (x2 + x3);
                const raw0: V8u = bp[4..12].*;
                const raw1: V8u = bp[12..20].*;
                const lo0: V8 = @floatFromInt(@as(V8u16, @intCast(raw0 & nib_mask)));
                const lo1: V8 = @floatFromInt(@as(V8u16, @intCast(raw1 & nib_mask)));
                const hi0: V8 = @floatFromInt(@as(V8u16, @intCast(raw0 >> shift4)));
                const hi1: V8 = @floatFromInt(@as(V8u16, @intCast(raw1 >> shift4)));
                const q_dot = @mulAdd(V8, x0, lo0, @mulAdd(V8, x1, lo1, @mulAdd(V8, x2, hi0, x3 * hi1)));
                acc = @mulAdd(V8, q_dot, @as(V8, @splat(d)), @mulAdd(V8, x_sum_v, @as(V8, @splat(m)), acc));
            } else {
                var s: f32 = 0.0;
                for (0..qk / 2) |j| {
                    const byte = bp[4 + j];
                    const gi0 = bk + j;
                    const gi1 = bk + j + qk / 2;
                    if (gi0 < k) s = @mulAdd(f32, x[gi0], @as(f32, @floatFromInt(byte & 0x0F)) * d + m, s);
                    if (gi1 < k) s = @mulAdd(f32, x[gi1], @as(f32, @floatFromInt(byte >> 4)) * d + m, s);
                }
                acc[0] += s;
            }
        }
        y[row] = @reduce(.Add, acc);
    }
}

/// Q4_1 GEMV: y = W @ x. Computes the sparsity mask once and delegates to `gemvQ4_1Masked`.
pub fn gemvQ4_1(x: [*]const f32, w: [*]const u8, y: [*]f32, n: usize, k: usize) void {
    const qk = quant.quant_block_elems;
    const nb = (k + qk - 1) / qk;
    const mask = sparsity.blockMask(x, nb, qk, k);
    gemvQ4_1Masked(x, w, y, n, k, &mask);
}

/// Q5_0: 32 values per block, 22 bytes (f16 scale + 4 bytes qh + 16 nibble-packed bytes).
/// Uses a caller-computed BlockMask, 4-row batching, V8 SIMD, and deferred @reduce.
pub fn gemvQ5_0Masked(x: [*]const f32, w: [*]const u8, y: [*]f32, n: usize, k: usize, mask: *const sparsity.BlockMask) void {
    const bpb = quant.q5_0_block_bytes;
    const qk = quant.quant_block_elems;
    const nb = (k + qk - 1) / qk;
    const row_bytes = nb * bpb;

    var row: usize = 0;
    while (row + 4 <= n) : (row += 4) {
        var acc0: V8 = v8zero;
        var acc1: V8 = v8zero;
        var acc2: V8 = v8zero;
        var acc3: V8 = v8zero;
        const rp0 = w + row * row_bytes;
        const rp1 = w + (row + 1) * row_bytes;
        const rp2 = w + (row + 2) * row_bytes;
        const rp3 = w + (row + 3) * row_bytes;
        for (0..nb) |b| {
            prefetch.weightBlock(rp0, b, bpb);
            prefetch.weightBlock(rp1, b, bpb);
            prefetch.weightBlock(rp2, b, bpb);
            prefetch.weightBlock(rp3, b, bpb);
            prefetch.activation(x, (b + 1) * qk);
            if (mask.isSparse(b)) continue;

            const bp0 = rp0 + b * bpb;
            const bp1 = rp1 + b * bpb;
            const bp2 = rp2 + b * bpb;
            const bp3 = rp3 + b * bpb;
            const d0: f32 = @floatCast(@as(f16, @bitCast(std.mem.readInt(u16, bp0[0..2], .little))));
            const d1: f32 = @floatCast(@as(f16, @bitCast(std.mem.readInt(u16, bp1[0..2], .little))));
            const d2: f32 = @floatCast(@as(f16, @bitCast(std.mem.readInt(u16, bp2[0..2], .little))));
            const d3: f32 = @floatCast(@as(f16, @bitCast(std.mem.readInt(u16, bp3[0..2], .little))));
            const bk = b * qk;
            if (bk + qk - 1 < k) {
                const x0: V8 = x[bk..][0..8].*;
                const x1: V8 = x[bk + 8 ..][0..8].*;
                const x2: V8 = x[bk + 16 ..][0..8].*;
                const x3: V8 = x[bk + 24 ..][0..8].*;
                inline for (.{ .{ bp0, &acc0, d0 }, .{ bp1, &acc1, d1 }, .{ bp2, &acc2, d2 }, .{ bp3, &acc3, d3 } }) |item| {
                    const bp = item[0];
                    const acc = item[1];
                    const qh = std.mem.readInt(u32, bp[2..6], .little);
                    const raw0: V8u = bp[6..14].*;
                    const raw1: V8u = bp[14..22].*;
                    const lo0: V8 = @floatFromInt((@as(V8i16, @intCast(raw0 & nib_mask)) | extractQhBits(qh, 0)) + q5_0_bias_v);
                    const lo1: V8 = @floatFromInt((@as(V8i16, @intCast(raw1 & nib_mask)) | extractQhBits(qh, 8)) + q5_0_bias_v);
                    const hi0: V8 = @floatFromInt((@as(V8i16, @intCast(raw0 >> shift4)) | extractQhBits(qh, 16)) + q5_0_bias_v);
                    const hi1: V8 = @floatFromInt((@as(V8i16, @intCast(raw1 >> shift4)) | extractQhBits(qh, 24)) + q5_0_bias_v);
                    const block_v = @mulAdd(V8, x0, lo0, @mulAdd(V8, x1, lo1, @mulAdd(V8, x2, hi0, x3 * hi1)));
                    acc.* = @mulAdd(V8, block_v, @as(V8, @splat(item[2])), acc.*);
                }
            } else {
                const qh0 = std.mem.readInt(u32, bp0[2..6], .little);
                const qh1 = std.mem.readInt(u32, bp1[2..6], .little);
                const qh2 = std.mem.readInt(u32, bp2[2..6], .little);
                const qh3 = std.mem.readInt(u32, bp3[2..6], .little);
                var bs0: f32 = 0.0;
                var bs1: f32 = 0.0;
                var bs2: f32 = 0.0;
                var bs3: f32 = 0.0;
                for (0..16) |j| {
                    const gi0 = bk + j;
                    const gi1 = bk + j + 16;
                    if (gi0 < k) {
                        const xv = x[gi0];
                        bs0 = @mulAdd(f32, xv, @floatFromInt(@as(i8, @intCast((bp0[6 + j] & 0x0F) | (@as(u8, @truncate((qh0 >> @intCast(j)) & 1)) << 4))) + q5_0_dequant_bias), bs0);
                        bs1 = @mulAdd(f32, xv, @floatFromInt(@as(i8, @intCast((bp1[6 + j] & 0x0F) | (@as(u8, @truncate((qh1 >> @intCast(j)) & 1)) << 4))) + q5_0_dequant_bias), bs1);
                        bs2 = @mulAdd(f32, xv, @floatFromInt(@as(i8, @intCast((bp2[6 + j] & 0x0F) | (@as(u8, @truncate((qh2 >> @intCast(j)) & 1)) << 4))) + q5_0_dequant_bias), bs2);
                        bs3 = @mulAdd(f32, xv, @floatFromInt(@as(i8, @intCast((bp3[6 + j] & 0x0F) | (@as(u8, @truncate((qh3 >> @intCast(j)) & 1)) << 4))) + q5_0_dequant_bias), bs3);
                    }
                    if (gi1 < k) {
                        const xv = x[gi1];
                        bs0 = @mulAdd(f32, xv, @floatFromInt(@as(i8, @intCast((bp0[6 + j] >> 4) | (@as(u8, @truncate((qh0 >> @intCast(j + 16)) & 1)) << 4))) + q5_0_dequant_bias), bs0);
                        bs1 = @mulAdd(f32, xv, @floatFromInt(@as(i8, @intCast((bp1[6 + j] >> 4) | (@as(u8, @truncate((qh1 >> @intCast(j + 16)) & 1)) << 4))) + q5_0_dequant_bias), bs1);
                        bs2 = @mulAdd(f32, xv, @floatFromInt(@as(i8, @intCast((bp2[6 + j] >> 4) | (@as(u8, @truncate((qh2 >> @intCast(j + 16)) & 1)) << 4))) + q5_0_dequant_bias), bs2);
                        bs3 = @mulAdd(f32, xv, @floatFromInt(@as(i8, @intCast((bp3[6 + j] >> 4) | (@as(u8, @truncate((qh3 >> @intCast(j + 16)) & 1)) << 4))) + q5_0_dequant_bias), bs3);
                    }
                }
                acc0[0] = @mulAdd(f32, bs0, d0, acc0[0]);
                acc1[0] = @mulAdd(f32, bs1, d1, acc1[0]);
                acc2[0] = @mulAdd(f32, bs2, d2, acc2[0]);
                acc3[0] = @mulAdd(f32, bs3, d3, acc3[0]);
            }
        }
        y[row] = @reduce(.Add, acc0);
        y[row + 1] = @reduce(.Add, acc1);
        y[row + 2] = @reduce(.Add, acc2);
        y[row + 3] = @reduce(.Add, acc3);
    }

    while (row < n) : (row += 1) {
        var acc: V8 = v8zero;
        const rp = w + row * row_bytes;
        for (0..nb) |b| {
            prefetch.weightBlock(rp, b, bpb);
            prefetch.activation(x, (b + 1) * qk);
            if (mask.isSparse(b)) continue;

            const bp = rp + b * bpb;
            const d: f32 = @floatCast(@as(f16, @bitCast(std.mem.readInt(u16, bp[0..2], .little))));
            const qh = std.mem.readInt(u32, bp[2..6], .little);
            const bk = b * qk;
            if (bk + qk - 1 < k) {
                const x0: V8 = x[bk..][0..8].*;
                const x1: V8 = x[bk + 8 ..][0..8].*;
                const x2: V8 = x[bk + 16 ..][0..8].*;
                const x3: V8 = x[bk + 24 ..][0..8].*;
                const raw0: V8u = bp[6..14].*;
                const raw1: V8u = bp[14..22].*;
                const lo0: V8 = @floatFromInt((@as(V8i16, @intCast(raw0 & nib_mask)) | extractQhBits(qh, 0)) + q5_0_bias_v);
                const lo1: V8 = @floatFromInt((@as(V8i16, @intCast(raw1 & nib_mask)) | extractQhBits(qh, 8)) + q5_0_bias_v);
                const hi0: V8 = @floatFromInt((@as(V8i16, @intCast(raw0 >> shift4)) | extractQhBits(qh, 16)) + q5_0_bias_v);
                const hi1: V8 = @floatFromInt((@as(V8i16, @intCast(raw1 >> shift4)) | extractQhBits(qh, 24)) + q5_0_bias_v);
                const block_v = @mulAdd(V8, x0, lo0, @mulAdd(V8, x1, lo1, @mulAdd(V8, x2, hi0, x3 * hi1)));
                acc = @mulAdd(V8, block_v, @as(V8, @splat(d)), acc);
            } else {
                var block_sum: f32 = 0.0;
                for (0..16) |j| {
                    const byte = bp[6 + j];
                    const hb0: u8 = @truncate((qh >> @intCast(j)) & 1);
                    const hb1: u8 = @truncate((qh >> @intCast(j + 16)) & 1);
                    const v0: i8 = @as(i8, @intCast((byte & 0x0F) | (hb0 << 4))) + q5_0_dequant_bias;
                    const v1: i8 = @as(i8, @intCast((byte >> 4) | (hb1 << 4))) + q5_0_dequant_bias;
                    const gi0 = bk + j;
                    const gi1 = bk + j + 16;
                    if (gi0 < k) block_sum = @mulAdd(f32, x[gi0], @floatFromInt(v0), block_sum);
                    if (gi1 < k) block_sum = @mulAdd(f32, x[gi1], @floatFromInt(v1), block_sum);
                }
                acc[0] = @mulAdd(f32, block_sum, d, acc[0]);
            }
        }
        y[row] = @reduce(.Add, acc);
    }
}

/// Q5_0 GEMV: y = W @ x. Computes the sparsity mask once and delegates to `gemvQ5_0Masked`.
pub fn gemvQ5_0(x: [*]const f32, w: [*]const u8, y: [*]f32, n: usize, k: usize) void {
    const qk = quant.quant_block_elems;
    const nb = (k + qk - 1) / qk;
    const mask = sparsity.blockMask(x, nb, qk, k);
    gemvQ5_0Masked(x, w, y, n, k, &mask);
}

/// Q2_K: 256 values per super-block, 84 bytes (scales[16] + qs[64] + d(f16) + dmin(f16)).
/// Uses a caller-computed BlockMask, 4-row batching, V8 SIMD, and factored d/dmin.
pub fn gemvQ2_KMasked(x: [*]const f32, w: [*]const u8, y: [*]f32, n: usize, k: usize, mask: *const sparsity.BlockMask) void {
    const bpb = quant.q2_k_block_bytes;
    const bs = quant.quant_super_block_elems;
    const nb = (k + bs - 1) / bs;
    const row_bytes = nb * bpb;

    var row: usize = 0;
    while (row + 4 <= n) : (row += 4) {
        var acc0: V8 = v8zero;
        var acc1: V8 = v8zero;
        var acc2: V8 = v8zero;
        var acc3: V8 = v8zero;
        const rp0 = w + row * row_bytes;
        const rp1 = w + (row + 1) * row_bytes;
        const rp2 = w + (row + 2) * row_bytes;
        const rp3 = w + (row + 3) * row_bytes;
        for (0..nb) |b| {
            prefetch.weightBlock(rp0, b, bpb);
            prefetch.weightBlock(rp1, b, bpb);
            prefetch.weightBlock(rp2, b, bpb);
            prefetch.weightBlock(rp3, b, bpb);
            prefetch.activation(x, (b + 1) * bs);
            if (mask.isSparse(b)) continue;

            const bp0 = rp0 + b * bpb;
            const bp1 = rp1 + b * bpb;
            const bp2 = rp2 + b * bpb;
            const bp3 = rp3 + b * bpb;
            const d0: f32 = @floatCast(@as(f16, @bitCast(std.mem.readInt(u16, bp0[80..82], .little))));
            const d1: f32 = @floatCast(@as(f16, @bitCast(std.mem.readInt(u16, bp1[80..82], .little))));
            const d2: f32 = @floatCast(@as(f16, @bitCast(std.mem.readInt(u16, bp2[80..82], .little))));
            const d3: f32 = @floatCast(@as(f16, @bitCast(std.mem.readInt(u16, bp3[80..82], .little))));
            const dm0: f32 = @floatCast(@as(f16, @bitCast(std.mem.readInt(u16, bp0[82..84], .little))));
            const dm1: f32 = @floatCast(@as(f16, @bitCast(std.mem.readInt(u16, bp1[82..84], .little))));
            const dm2: f32 = @floatCast(@as(f16, @bitCast(std.mem.readInt(u16, bp2[82..84], .little))));
            const dm3: f32 = @floatCast(@as(f16, @bitCast(std.mem.readInt(u16, bp3[82..84], .little))));
            const bk = b * bs;
            if (bk + bs - 1 < k) {
                for (0..16) |sb| {
                    const x0: V8 = x[bk + sb * 16 ..][0..8].*;
                    const x1: V8 = x[bk + sb * 16 + 8 ..][0..8].*;
                    const x_sum = x0 + x1;
                    const q_off = 16 + sb * 4;
                    inline for (.{ .{ bp0, &acc0, d0, dm0 }, .{ bp1, &acc1, d1, dm1 }, .{ bp2, &acc2, d2, dm2 }, .{ bp3, &acc3, d3, dm3 } }) |item| {
                        const bp = item[0];
                        const acc = item[1];
                        const sc_byte = bp[sb];
                        const d_sc = item[2] * @as(f32, @floatFromInt(sc_byte & 0x0F));
                        const dm_m = -(item[3] * @as(f32, @floatFromInt(sc_byte >> 4)));
                        const qv0: V8 = @floatFromInt(@as(V8u16, @intCast(unpackQ2_8u(bp + q_off))));
                        const qv1: V8 = @floatFromInt(@as(V8u16, @intCast(unpackQ2_8u(bp + q_off + 2))));
                        const q_dot = @mulAdd(V8, x0, qv0, x1 * qv1);
                        acc.* = @mulAdd(V8, q_dot, @as(V8, @splat(d_sc)), @mulAdd(V8, x_sum, @as(V8, @splat(dm_m)), acc.*));
                    }
                }
            } else {
                var s0: f32 = 0.0;
                var s1: f32 = 0.0;
                var s2: f32 = 0.0;
                var s3: f32 = 0.0;
                for (0..16) |sb| {
                    const d_sc0 = d0 * @as(f32, @floatFromInt(bp0[sb] & 0x0F));
                    const dm_m0 = dm0 * @as(f32, @floatFromInt(bp0[sb] >> 4));
                    const d_sc1 = d1 * @as(f32, @floatFromInt(bp1[sb] & 0x0F));
                    const dm_m1 = dm1 * @as(f32, @floatFromInt(bp1[sb] >> 4));
                    const d_sc2 = d2 * @as(f32, @floatFromInt(bp2[sb] & 0x0F));
                    const dm_m2 = dm2 * @as(f32, @floatFromInt(bp2[sb] >> 4));
                    const d_sc3 = d3 * @as(f32, @floatFromInt(bp3[sb] & 0x0F));
                    const dm_m3 = dm3 * @as(f32, @floatFromInt(bp3[sb] >> 4));
                    for (0..16) |l| {
                        const gi = bk + sb * 16 + l;
                        if (gi >= k) break;
                        const qi = sb * 16 + l;
                        const byte_idx = 16 + qi / 4;
                        const shift: u3 = @intCast((qi % 4) * 2);
                        const xv = x[gi];
                        s0 = @mulAdd(f32, xv, d_sc0 * @as(f32, @floatFromInt((bp0[byte_idx] >> shift) & q2_k_bit_mask)) - dm_m0, s0);
                        s1 = @mulAdd(f32, xv, d_sc1 * @as(f32, @floatFromInt((bp1[byte_idx] >> shift) & q2_k_bit_mask)) - dm_m1, s1);
                        s2 = @mulAdd(f32, xv, d_sc2 * @as(f32, @floatFromInt((bp2[byte_idx] >> shift) & q2_k_bit_mask)) - dm_m2, s2);
                        s3 = @mulAdd(f32, xv, d_sc3 * @as(f32, @floatFromInt((bp3[byte_idx] >> shift) & q2_k_bit_mask)) - dm_m3, s3);
                    }
                }
                acc0[0] += s0;
                acc1[0] += s1;
                acc2[0] += s2;
                acc3[0] += s3;
            }
        }
        y[row] = @reduce(.Add, acc0);
        y[row + 1] = @reduce(.Add, acc1);
        y[row + 2] = @reduce(.Add, acc2);
        y[row + 3] = @reduce(.Add, acc3);
    }

    while (row < n) : (row += 1) {
        var acc: V8 = v8zero;
        const rp = w + row * row_bytes;
        for (0..nb) |b| {
            prefetch.weightBlock(rp, b, bpb);
            prefetch.activation(x, (b + 1) * bs);
            if (mask.isSparse(b)) continue;

            const bp = rp + b * bpb;
            const d: f32 = @floatCast(@as(f16, @bitCast(std.mem.readInt(u16, bp[80..82], .little))));
            const dm: f32 = @floatCast(@as(f16, @bitCast(std.mem.readInt(u16, bp[82..84], .little))));
            const bk = b * bs;
            if (bk + bs - 1 < k) {
                for (0..16) |sb| {
                    const x0: V8 = x[bk + sb * 16 ..][0..8].*;
                    const x1: V8 = x[bk + sb * 16 + 8 ..][0..8].*;
                    const x_sum = x0 + x1;
                    const q_off = 16 + sb * 4;
                    const sc_byte = bp[sb];
                    const d_sc = d * @as(f32, @floatFromInt(sc_byte & 0x0F));
                    const dm_m = -(dm * @as(f32, @floatFromInt(sc_byte >> 4)));
                    const qv0: V8 = @floatFromInt(@as(V8u16, @intCast(unpackQ2_8u(bp + q_off))));
                    const qv1: V8 = @floatFromInt(@as(V8u16, @intCast(unpackQ2_8u(bp + q_off + 2))));
                    const q_dot = @mulAdd(V8, x0, qv0, x1 * qv1);
                    acc = @mulAdd(V8, q_dot, @as(V8, @splat(d_sc)), @mulAdd(V8, x_sum, @as(V8, @splat(dm_m)), acc));
                }
            } else {
                var s: f32 = 0.0;
                for (0..16) |sb| {
                    const d_sc = d * @as(f32, @floatFromInt(bp[sb] & 0x0F));
                    const dm_m = dm * @as(f32, @floatFromInt(bp[sb] >> 4));
                    for (0..16) |l| {
                        const gi = bk + sb * 16 + l;
                        if (gi >= k) break;
                        const qi = sb * 16 + l;
                        const byte_idx = 16 + qi / 4;
                        const shift: u3 = @intCast((qi % 4) * 2);
                        s = @mulAdd(f32, x[gi], d_sc * @as(f32, @floatFromInt((bp[byte_idx] >> shift) & q2_k_bit_mask)) - dm_m, s);
                    }
                }
                acc[0] += s;
            }
        }
        y[row] = @reduce(.Add, acc);
    }
}

/// Q2_K GEMV: y = W @ x. Computes the sparsity mask once and delegates to `gemvQ2_KMasked`.
pub fn gemvQ2_K(x: [*]const f32, w: [*]const u8, y: [*]f32, n: usize, k: usize) void {
    const bs = quant.quant_super_block_elems;
    const nb = (k + bs - 1) / bs;
    const mask = sparsity.blockMask(x, nb, bs, k);
    gemvQ2_KMasked(x, w, y, n, k, &mask);
}

/// Q3_K: 256 values per super-block, 110 bytes (hmask[32] + qs[64] + scales[12] + d(f16)).
/// Uses a caller-computed BlockMask, 4-row batching, V8 SIMD, and factored sub-block scales.
pub fn gemvQ3_KMasked(x: [*]const f32, w: [*]const u8, y: [*]f32, n: usize, k: usize, mask: *const sparsity.BlockMask) void {
    const bpb = quant.q3_k_block_bytes;
    const bs = quant.quant_super_block_elems;
    const nb = (k + bs - 1) / bs;
    const row_bytes = nb * bpb;

    var row: usize = 0;
    while (row + 4 <= n) : (row += 4) {
        var acc0: V8 = v8zero;
        var acc1: V8 = v8zero;
        var acc2: V8 = v8zero;
        var acc3: V8 = v8zero;
        const rp0 = w + row * row_bytes;
        const rp1 = w + (row + 1) * row_bytes;
        const rp2 = w + (row + 2) * row_bytes;
        const rp3 = w + (row + 3) * row_bytes;
        for (0..nb) |b| {
            prefetch.weightBlock(rp0, b, bpb);
            prefetch.weightBlock(rp1, b, bpb);
            prefetch.weightBlock(rp2, b, bpb);
            prefetch.weightBlock(rp3, b, bpb);
            prefetch.activation(x, (b + 1) * bs);
            if (mask.isSparse(b)) continue;

            const bp0 = rp0 + b * bpb;
            const bp1 = rp1 + b * bpb;
            const bp2 = rp2 + b * bpb;
            const bp3 = rp3 + b * bpb;
            const d0: f32 = @floatCast(@as(f16, @bitCast(std.mem.readInt(u16, bp0[108..110], .little))));
            const d1: f32 = @floatCast(@as(f16, @bitCast(std.mem.readInt(u16, bp1[108..110], .little))));
            const d2: f32 = @floatCast(@as(f16, @bitCast(std.mem.readInt(u16, bp2[108..110], .little))));
            const d3: f32 = @floatCast(@as(f16, @bitCast(std.mem.readInt(u16, bp3[108..110], .little))));
            var sc0: [16]i8 = undefined;
            var sc1: [16]i8 = undefined;
            var sc2: [16]i8 = undefined;
            var sc3: [16]i8 = undefined;
            unpackQ3Scales(bp0[96..108], &sc0);
            unpackQ3Scales(bp1[96..108], &sc1);
            unpackQ3Scales(bp2[96..108], &sc2);
            unpackQ3Scales(bp3[96..108], &sc3);
            const bk = b * bs;

            if (bk + bs - 1 < k) {
                for (0..16) |sb| {
                    const x0: V8 = x[bk + sb * 16 ..][0..8].*;
                    const x1: V8 = x[bk + sb * 16 + 8 ..][0..8].*;
                    const hm_bit_v: @Vector(8, u3) = @splat(@intCast(sb / 2));
                    const hm_base: usize = (sb % 2) * 16;
                    const qs_off: usize = 32 + sb * 4;
                    inline for (.{ .{ bp0, &sc0, &acc0, d0 }, .{ bp1, &sc1, &acc1, d1 }, .{ bp2, &sc2, &acc2, d2 }, .{ bp3, &sc3, &acc3, d3 } }) |item| {
                        const bp = item[0];
                        const sc_arr = item[1];
                        const acc = item[2];
                        const hm0: V8u = bp[hm_base..][0..8].*;
                        const hm1: V8u = bp[hm_base + 8 ..][0..8].*;
                        const h0 = ((hm0 >> hm_bit_v) & one_u8) << shift2_u8;
                        const h1 = ((hm1 >> hm_bit_v) & one_u8) << shift2_u8;
                        const lo0 = unpackQ2_8u(bp + qs_off);
                        const lo1 = unpackQ2_8u(bp + qs_off + 2);
                        const qv0: V8 = @floatFromInt(@as(V8i16, @intCast(lo0 | h0)) + q3_k_bias_v);
                        const qv1: V8 = @floatFromInt(@as(V8i16, @intCast(lo1 | h1)) + q3_k_bias_v);
                        const q_dot = @mulAdd(V8, x0, qv0, x1 * qv1);
                        const sc: f32 = item[3] * @as(f32, @floatFromInt(sc_arr[sb]));
                        acc.* = @mulAdd(V8, q_dot, @as(V8, @splat(sc)), acc.*);
                    }
                }
            } else {
                var s0: f32 = 0.0;
                var s1: f32 = 0.0;
                var s2: f32 = 0.0;
                var s3: f32 = 0.0;
                for (0..16) |sb| {
                    const sub_bk = bk + sb * 16;
                    if (sub_bk >= k) break;
                    const hm_bit: u3 = @intCast(sb / 2);
                    const hm_base: usize = (sb % 2) * 16;
                    const qs_off: usize = 32 + sb * 4;
                    var b0: f32 = 0.0;
                    var b1: f32 = 0.0;
                    var b2: f32 = 0.0;
                    var b3: f32 = 0.0;
                    for (0..16) |l| {
                        if (sub_bk + l >= k) break;
                        const shift: u3 = @intCast((l % 4) * 2);
                        const q_off = qs_off + l / 4;
                        const h_off = hm_base + l;
                        const xv = x[sub_bk + l];
                        b0 = @mulAdd(f32, xv, @floatFromInt(@as(i8, @intCast(((bp0[q_off] >> shift) & q3_k_lo_mask) | (((bp0[h_off] >> hm_bit) & 1) << 2))) + q3_k_dequant_bias), b0);
                        b1 = @mulAdd(f32, xv, @floatFromInt(@as(i8, @intCast(((bp1[q_off] >> shift) & q3_k_lo_mask) | (((bp1[h_off] >> hm_bit) & 1) << 2))) + q3_k_dequant_bias), b1);
                        b2 = @mulAdd(f32, xv, @floatFromInt(@as(i8, @intCast(((bp2[q_off] >> shift) & q3_k_lo_mask) | (((bp2[h_off] >> hm_bit) & 1) << 2))) + q3_k_dequant_bias), b2);
                        b3 = @mulAdd(f32, xv, @floatFromInt(@as(i8, @intCast(((bp3[q_off] >> shift) & q3_k_lo_mask) | (((bp3[h_off] >> hm_bit) & 1) << 2))) + q3_k_dequant_bias), b3);
                    }
                    s0 = @mulAdd(f32, b0, d0 * @as(f32, @floatFromInt(sc0[sb])), s0);
                    s1 = @mulAdd(f32, b1, d1 * @as(f32, @floatFromInt(sc1[sb])), s1);
                    s2 = @mulAdd(f32, b2, d2 * @as(f32, @floatFromInt(sc2[sb])), s2);
                    s3 = @mulAdd(f32, b3, d3 * @as(f32, @floatFromInt(sc3[sb])), s3);
                }
                acc0[0] += s0;
                acc1[0] += s1;
                acc2[0] += s2;
                acc3[0] += s3;
            }
        }
        y[row] = @reduce(.Add, acc0);
        y[row + 1] = @reduce(.Add, acc1);
        y[row + 2] = @reduce(.Add, acc2);
        y[row + 3] = @reduce(.Add, acc3);
    }

    while (row < n) : (row += 1) {
        var acc: V8 = v8zero;
        const rp = w + row * row_bytes;
        for (0..nb) |b| {
            prefetch.weightBlock(rp, b, bpb);
            prefetch.activation(x, (b + 1) * bs);
            if (mask.isSparse(b)) continue;

            const bp = rp + b * bpb;
            const d: f32 = @floatCast(@as(f16, @bitCast(std.mem.readInt(u16, bp[108..110], .little))));
            var scales: [16]i8 = undefined;
            unpackQ3Scales(bp[96..108], &scales);
            const bk = b * bs;

            if (bk + bs - 1 < k) {
                for (0..16) |sb| {
                    const x0: V8 = x[bk + sb * 16 ..][0..8].*;
                    const x1: V8 = x[bk + sb * 16 + 8 ..][0..8].*;
                    const hm_bit_v: @Vector(8, u3) = @splat(@intCast(sb / 2));
                    const hm_base: usize = (sb % 2) * 16;
                    const qs_off: usize = 32 + sb * 4;
                    const hm0: V8u = bp[hm_base..][0..8].*;
                    const hm1: V8u = bp[hm_base + 8 ..][0..8].*;
                    const h0 = ((hm0 >> hm_bit_v) & one_u8) << shift2_u8;
                    const h1 = ((hm1 >> hm_bit_v) & one_u8) << shift2_u8;
                    const lo0 = unpackQ2_8u(bp + qs_off);
                    const lo1 = unpackQ2_8u(bp + qs_off + 2);
                    const qv0: V8 = @floatFromInt(@as(V8i16, @intCast(lo0 | h0)) + q3_k_bias_v);
                    const qv1: V8 = @floatFromInt(@as(V8i16, @intCast(lo1 | h1)) + q3_k_bias_v);
                    const q_dot = @mulAdd(V8, x0, qv0, x1 * qv1);
                    const sc: f32 = d * @as(f32, @floatFromInt(scales[sb]));
                    acc = @mulAdd(V8, q_dot, @as(V8, @splat(sc)), acc);
                }
            } else {
                var s: f32 = 0.0;
                for (0..16) |sb| {
                    const sub_bk = bk + sb * 16;
                    if (sub_bk >= k) break;
                    const hm_bit: u3 = @intCast(sb / 2);
                    const hm_base: usize = (sb % 2) * 16;
                    const qs_off: usize = 32 + sb * 4;
                    var block_sum: f32 = 0.0;
                    for (0..16) |l| {
                        if (sub_bk + l >= k) break;
                        const shift: u3 = @intCast((l % 4) * 2);
                        const q_lo: u8 = (bp[qs_off + l / 4] >> shift) & q3_k_lo_mask;
                        const q_hi: u8 = (bp[hm_base + l] >> hm_bit) & 1;
                        const q3: i8 = @as(i8, @intCast(q_lo | (q_hi << 2))) + q3_k_dequant_bias;
                        block_sum = @mulAdd(f32, x[sub_bk + l], @floatFromInt(q3), block_sum);
                    }
                    s = @mulAdd(f32, block_sum, d * @as(f32, @floatFromInt(scales[sb])), s);
                }
                acc[0] += s;
            }
        }
        y[row] = @reduce(.Add, acc);
    }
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
