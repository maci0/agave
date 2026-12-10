//! Quantization operations and format conversions.
//! Shared dequantization building blocks used by CPU and GPU backends.
//! Dequantization is performed in-kernel via these helpers, CPU backends
//! dequantize during GEMV; GPU backends use native shader/PTX equivalents.

const std = @import("std");
const DType = @import("../format/dtype.zig").DType;

/// IEEE 754 f32 exponent bias.
pub const f32_exp_bias: u32 = 127;
/// IEEE 754 f32 mantissa bit count.
pub const f32_mant_bits: u5 = 23;
/// FP8 E4M3 exponent bias.
pub const fp8_e4m3_exp_bias: u32 = 7;
/// FP8 E4M3 mantissa bit count.
pub const fp8_e4m3_mant_bits: u5 = 3;
/// FP8 E5M2 exponent bias.
const fp8_e5m2_exp_bias: u32 = 15;
/// FP8 E5M2 mantissa bit count.
const fp8_e5m2_mant_bits: u5 = 2;
/// FP8 E4M3 denormal scale: 2^(-6) / 8 = 2^(-9).
const fp8_e4m3_denorm_scale: f32 = 1.0 / 512.0;
/// FP8 E5M2 denormal scale: 2^(-14) / 4 = 2^(-16).
const fp8_e5m2_denorm_scale: f32 = 1.0 / 65536.0;
/// 6-bit mask for scale extraction in Q4_K/Q5_K getScaleMinK4.
const scale_6bit_mask: u8 = 63;
/// Elements per Q8_0 / Q4_0 quantization block.
pub const quant_block_elems: usize = 32;
/// Bytes per Q8_0 block: f16 scale (2) + 32 i8 quants = 34.
pub const q8_0_block_bytes: usize = 34;
/// Bytes per Q4_0 block: f16 scale (2) + 16 nibble bytes = 18.
pub const q4_0_block_bytes: usize = 18;
/// IQ4_NL: 18 bytes per 32-element block (same layout as Q4_0).
pub const iq4_nl_block_bytes: usize = 18;
/// IQ4_XS: 136 bytes per 256-element super-block.
/// Layout: f16 d (2) + u16 scales_h (2) + u8 scales_l[4] (4) + u8 qs[128] (128).
pub const iq4_xs_block_bytes: usize = 136;
/// Elements per IQ4_XS super-block (8×32 sub-blocks).
const iq4_xs_block_elems: usize = 256;
/// IQ4_XS sub-scale unit: (s - 32) is mapped through this factor (1/16).
const iq4_xs_scale_unit: f32 = 0.0625;

// ── Block layout constants ─────────────────────────────────────────
// Canonical home for the on-disk byte layout of every quantized format.
// Leaf module: the CPU GEMV kernels import these directly instead of
// `backend/backend.zig`, which would pull every GPU backend into each
// kernel file and close a 19-module import cycle. `backend.zig`
// re-exports them unchanged, so `backend_mod.q4_k_block_bytes` and
// `quant.q4_k_block_bytes` name the same value.

/// Elements per large quantization super-block (Q2_K … Q6_K, IQ*, TQ*).
pub const quant_super_block_elems: usize = 256;
/// Elements per NVFP4 block (8 nibble pairs + 1 scale byte).
pub const nvfp4_block_elems: usize = 16;
/// Q4_1: f16 scale + f16 min + 16B quants = 20 bytes per 32-element block.
pub const q4_1_block_bytes: usize = 20;
/// Q5_0: f16 scale + 4B high bits + 16B quants = 22 bytes per 32-element block.
pub const q5_0_block_bytes: usize = 22;
/// Q5_1: f16 scale + f16 min + 4B high bits + 16B quants = 24 bytes per 32-element block.
pub const q5_1_block_bytes: usize = 24;
/// Q2_K: 84 bytes per 256-element super-block.
pub const q2_k_block_bytes: usize = 84;
/// Q3_K: 110 bytes per 256-element super-block.
pub const q3_k_block_bytes: usize = 110;
/// Q4_K: 144 bytes per 256-element super-block.
pub const q4_k_block_bytes: usize = 144;
/// Q5_K: 176 bytes per 256-element super-block.
pub const q5_k_block_bytes: usize = 176;
/// Q6_K: 210 bytes per 256-element super-block.
pub const q6_k_block_bytes: usize = 210;
/// MXFP4: 16B quants (32 FP4 nibbles) + 1B shared E8M0 scale = 17 bytes per
/// 32-element block.
pub const mxfp4_block_bytes: usize = 17;
/// NVFP4: 8B quants + 1B scale = 9 bytes per 16-element block.
pub const nvfp4_block_bytes: usize = 9;
/// TQ1_0: 54 bytes per 256-element super-block.
/// Layout: f16 scale (2) + qs[48] (48) + qh[4] (4) = 54.
pub const tq1_0_block_bytes: usize = 54;
/// TQ2_0: 66 bytes per 256-element super-block (f16 scale + 64 bytes data).
pub const tq2_0_block_bytes: usize = 66;
/// IQ3_XXS: 98 bytes per 256-element super-block.
pub const iq3_xxs_block_bytes: usize = 98;
/// IQ3_S: 110 bytes per 256-element super-block.
pub const iq3_s_block_bytes: usize = 110;
/// IQ2_XXS: 66 bytes per 256-element super-block.
pub const iq2_xxs_block_bytes: usize = 66;
/// IQ2_XS: 74 bytes per 256-element super-block.
pub const iq2_xs_block_bytes: usize = 74;
/// IQ2_S: 82 bytes per 256-element super-block.
pub const iq2_s_block_bytes: usize = 82;
/// IQ1_S: 50 bytes per 256-element super-block.
pub const iq1_s_block_bytes: usize = 50;
/// IQ1_M: 56 bytes per 256-element super-block.
pub const iq1_m_block_bytes: usize = 56;

/// Byte size per element for non-quantized types, and per block for quantized
/// formats. Used by weightBytes, gemvRowBytes, and model dtypeBytes.
/// f32: 4 bytes per element.
pub const f32_elem_bytes: usize = 4;
/// f16 / bf16: 2 bytes per element.
pub const f16_elem_bytes: usize = 2;

/// Row stride in bytes for a given dtype and column count.
/// Used by parallel GEMV and TP sharding to compute per-row offsets.
pub fn gemvRowBytes(dtype: DType, k: usize) usize {
    const nb = (k +| (quant_block_elems - 1)) / quant_block_elems;
    const nsb = (k +| (quant_super_block_elems - 1)) / quant_super_block_elems;
    const nvb = (k +| (nvfp4_block_elems - 1)) / nvfp4_block_elems;
    return switch (dtype) {
        .q4_0 => nb *| q4_0_block_bytes,
        .q4_1 => nb *| q4_1_block_bytes,
        .q5_0 => nb *| q5_0_block_bytes,
        .q5_1 => nb *| q5_1_block_bytes,
        .q8_0 => nb *| q8_0_block_bytes,
        .q2_k => nsb *| q2_k_block_bytes,
        .q3_k => nsb *| q3_k_block_bytes,
        .q4_k => nsb *| q4_k_block_bytes,
        .q5_k => nsb *| q5_k_block_bytes,
        .q6_k => nsb *| q6_k_block_bytes,
        .iq4_nl => nb *| iq4_nl_block_bytes,
        .iq4_xs => nsb *| iq4_xs_block_bytes,
        .iq3_xxs => nsb *| iq3_xxs_block_bytes,
        .iq3_s => nsb *| iq3_s_block_bytes,
        .iq2_xxs => nsb *| iq2_xxs_block_bytes,
        .iq2_xs => nsb *| iq2_xs_block_bytes,
        .iq2_s => nsb *| iq2_s_block_bytes,
        .iq1_s => nsb *| iq1_s_block_bytes,
        .iq1_m => nsb *| iq1_m_block_bytes,
        .mxfp4 => nb *| mxfp4_block_bytes,
        .nvfp4 => nvb *| nvfp4_block_bytes,
        .f16, .bf16 => k *| f16_elem_bytes,
        .f32 => k *| f32_elem_bytes,
        .fp8_e4m3, .fp8_e5m2 => k,
        .tq1_0 => nsb *| tq1_0_block_bytes,
        .tq2_0 => nsb *| tq2_0_block_bytes,
        .mlx_q, .gptq, .awq, .hqq, .unknown => 0,
    };
}

/// Convert a BF16 value (stored as u16) to f32.
/// BF16 shares f32's exponent range; conversion is a 16-bit left shift.
pub inline fn bf16ToF32(val: u16) f32 {
    return @bitCast(@as(u32, val) << 16);
}

/// Convert an IEEE f16 value (stored as u16) to f32.
pub inline fn f16ToF32(val: u16) f32 {
    return @floatCast(@as(f16, @bitCast(val)));
}

/// E2M1 FP4 lookup table (OCP Microscaling Spec).
/// Maps a 4-bit nibble to its f32 value.
pub inline fn mxfp4Lookup(nibble: u8) f32 {
    const table = [16]f32{
        0.0,  0.5,  1.0,  1.5,  2.0,  3.0,  4.0,  6.0,
        -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
    };
    return table[nibble];
}

/// E8M0 scale: pure power-of-2 with bias 127 (OCP Microscaling spec).
/// Returns 2^(e - 127) for 0 < e < 0xFF, 0.0 for e = 0, and NaN for 0xFF
/// (the spec's NaN encoding).
pub inline fn e8m0ToF32(e: u8) f32 {
    if (e == 0) return 0.0;
    if (e == 0xFF) return std.math.nan(f32);
    return @bitCast(@as(u32, @intCast(e)) << f32_mant_bits);
}

/// Extract scale and minimum from Q5_K / Q4_K packed scale byte array.
pub inline fn getScaleMinK4(j: usize, q: []const u8, sc: *u8, m: *u8) void {
    if (j < 4) {
        sc.* = q[j] & scale_6bit_mask;
        m.* = q[j + 4] & scale_6bit_mask;
    } else {
        sc.* = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        m.* = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
    }
}

/// Dequantize an NVFP4 nibble using the E2M1 lookup (same values as MXFP4),
/// scaled by an FP8 E4M3 block scale.
inline fn nvfp4Dequant(nibble: u8, block_scale_fp8: u8) f32 {
    return mxfp4Lookup(nibble) * fp8e4m3ToF32(block_scale_fp8);
}

/// IQ4_NL non-linear lookup table: maps a 4-bit nibble to an i8 dequantized value.
/// Used by IQ4_NL and IQ4_XS formats.
pub const iq4nl_table: [16]i8 = .{ -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113 };

/// Compute FP8 E4M3 → f32 conversion (used to build comptime LUT).
/// Bit layout: seeeemmm. No infinities; e=15,m=7 is NaN.
fn fp8e4m3Compute(val: u8) f32 {
    const sign: u32 = @as(u32, val >> 7) << 31;
    const exp: u32 = (val >> 3) & 0x0F;
    const mant: u32 = val & 0x07;

    if (exp == 0x0F and mant == 0x07) {
        return @bitCast(sign | 0x7FC00000); // NaN
    }

    if (exp == 0) {
        if (mant == 0) return @bitCast(sign); // +/- 0
        const fmant: f32 = @floatFromInt(mant);
        const val_abs: f32 = fmant * fp8_e4m3_denorm_scale;
        return @bitCast(sign | @as(u32, @bitCast(val_abs)));
    }

    // Normal: value = (-1)^s * 2^(e-7) * (1 + m/8)
    const exp_f32: u32 = (exp + f32_exp_bias - fp8_e4m3_exp_bias) << f32_mant_bits;
    const mant_f32: u32 = mant << (f32_mant_bits - fp8_e4m3_mant_bits);
    return @bitCast(sign | exp_f32 | mant_f32);
}

/// Precomputed FP8 E4M3 → f32 lookup table (256 entries, built at comptime).
/// Eliminates all branches and arithmetic from the hot-path conversion.
const fp8e4m3_lut = blk: {
    var table: [256]f32 = undefined;
    for (0..256) |i| table[i] = fp8e4m3Compute(@intCast(i));
    break :blk table;
};

/// Convert an FP8 E4M3 value to f32 via comptime lookup table.
/// Single array index, no branches, no arithmetic at runtime.
pub inline fn fp8e4m3ToF32(val: u8) f32 {
    return fp8e4m3_lut[val];
}

/// Compute FP8 E5M2 → f32 conversion (used to build comptime LUT).
/// Bit layout: seeeeemm. Has infinities (e=31,m=0) and NaN (e=31,m!=0).
fn fp8e5m2Compute(val: u8) f32 {
    const sign: u32 = @as(u32, val >> 7) << 31;
    const exp: u32 = (val >> 2) & 0x1F;
    const mant: u32 = val & 0x03;

    if (exp == 0x1F) {
        if (mant == 0) return @bitCast(sign | 0x7F800000); // Infinity
        return @bitCast(sign | 0x7FC00000); // NaN
    }

    if (exp == 0) {
        if (mant == 0) return @bitCast(sign); // +/- 0
        const fmant: f32 = @floatFromInt(mant);
        const val_abs: f32 = fmant * fp8_e5m2_denorm_scale;
        return @bitCast(sign | @as(u32, @bitCast(val_abs)));
    }

    // Normal: value = (-1)^s * 2^(e-15) * (1 + m/4)
    const exp_f32: u32 = (exp + f32_exp_bias - fp8_e5m2_exp_bias) << f32_mant_bits;
    const mant_f32: u32 = mant << (f32_mant_bits - fp8_e5m2_mant_bits);
    return @bitCast(sign | exp_f32 | mant_f32);
}

/// Precomputed FP8 E5M2 → f32 lookup table (256 entries, built at comptime).
const fp8e5m2_lut = blk: {
    var table: [256]f32 = undefined;
    for (0..256) |i| table[i] = fp8e5m2Compute(@intCast(i));
    break :blk table;
};

/// Convert an FP8 E5M2 value to f32 via comptime lookup table.
/// Single array index, no branches, no arithmetic at runtime.
pub inline fn fp8e5m2ToF32(val: u8) f32 {
    return fp8e5m2_lut[val];
}

/// Dequantize tensor data to f32.
/// Handles f32 (pass-through), bf16, f16, q8_0, q4_0, q4_1, q5_0, iq4_nl, and iq4_xs.
/// IQ2/IQ3/IQ1 codebook formats and other unsupported dtypes zero the output
/// (with a warning for the `else` path) rather than panic; this is the LoRA
/// merge / direct-read path where crashing on rare quants is worse than skip.
/// Used for "direct read" tensors (norms, biases, conv weights) that are
/// passed to CPU code expecting [*]const f32 but may be stored quantized.
///
/// Parameters:
///   - output: F32 destination buffer [n].
///   - data: Raw tensor data pointer.
///   - dtype: Data format of the tensor.
///   - n: Number of elements to dequantize.
pub fn dequantToF32(output: []f32, data: [*]const u8, dtype: DType, n: usize) void {
    switch (dtype) {
        .f32 => {
            const src: [*]const f32 = @ptrCast(@alignCast(data));
            @memcpy(output[0..n], src[0..n]);
        },
        .bf16 => {
            const src: [*]const u16 = @ptrCast(@alignCast(data));
            const V8u16 = @Vector(8, u16);
            const V8u32 = @Vector(8, u32);
            const shift: V8u32 = @splat(16);
            var i: usize = 0;
            while (i + 8 <= n) : (i += 8) {
                const raw: V8u32 = @intCast(@as(V8u16, src[i..][0..8].*));
                output[i..][0..8].* = @bitCast(raw << shift);
            }
            while (i < n) : (i += 1) output[i] = bf16ToF32(src[i]);
        },
        .f16 => {
            const src: [*]const f16 = @ptrCast(@alignCast(data));
            const V8f16 = @Vector(8, f16);
            const V8f32 = @Vector(8, f32);
            var i: usize = 0;
            while (i + 8 <= n) : (i += 8) {
                output[i..][0..8].* = @as(V8f32, @floatCast(@as(V8f16, src[i..][0..8].*)));
            }
            while (i < n) : (i += 1) output[i] = @floatCast(src[i]);
        },
        .q8_0 => {
            const V8 = @Vector(8, f32);
            const n_blocks = @divCeil(n, quant_block_elems);
            for (0..n_blocks) |b| {
                const blk = data[b * q8_0_block_bytes ..];
                const scale: f32 = @floatCast(@as(*const f16, @ptrCast(@alignCast(blk))).*);
                const sv: V8 = @splat(scale);
                const base = b * quant_block_elems;
                const count = @min(quant_block_elems, n - base);
                const q = blk[2..];
                var i: usize = 0;
                while (i + 8 <= count) : (i += 8) {
                    const qv: V8 = @floatFromInt(@as(@Vector(8, i8), @bitCast(q[i..][0..8].*)));
                    output[base + i ..][0..8].* = qv * sv;
                }
                while (i < count) : (i += 1) {
                    output[base + i] = scale * @as(f32, @floatFromInt(@as(i8, @bitCast(q[i]))));
                }
            }
        },
        .q4_0 => {
            // Split packing: byte j holds element j in low nibble, element j+16 in high nibble.
            // (Matches llama.cpp dequantize_row_q4_0 and gemvQ4_0 split packing.)
            const n_blocks = @divCeil(n, quant_block_elems);
            for (0..n_blocks) |b| {
                const blk = data[b * q4_0_block_bytes ..];
                const scale: f32 = @floatCast(@as(*const f16, @ptrCast(@alignCast(blk))).*);
                const nibbles = blk[2..];
                const count = @min(quant_block_elems, n - b * quant_block_elems);
                for (0..@min(quant_block_elems / 2, count)) |j| {
                    const byte = nibbles[j];
                    output[b * quant_block_elems + j] = scale * @as(f32, @floatFromInt(@as(i8, @intCast(byte & 0xF)) - 8));
                    if (b * quant_block_elems + j + quant_block_elems / 2 < n) {
                        output[b * quant_block_elems + j + quant_block_elems / 2] = scale * @as(f32, @floatFromInt(@as(i8, @intCast(byte >> 4)) - 8));
                    }
                }
            }
        },
        .q4_1 => {
            // Q4_1: 20 bytes/32 elements. f16 scale + f16 min + 16 nibble bytes.
            // Split packing like Q4_0; value = nibble * scale + min (unsigned nibbles).
            const n_blocks = @divCeil(n, quant_block_elems);
            for (0..n_blocks) |b| {
                const blk = data[b * q4_1_block_bytes ..];
                const scale: f32 = @floatCast(@as(f16, @bitCast(std.mem.readInt(u16, blk[0..2], .little))));
                const min_v: f32 = @floatCast(@as(f16, @bitCast(std.mem.readInt(u16, blk[2..4], .little))));
                const nibbles = blk[4..];
                const count = @min(quant_block_elems, n - b * quant_block_elems);
                for (0..@min(quant_block_elems / 2, count)) |j| {
                    const byte = nibbles[j];
                    output[b * quant_block_elems + j] = @as(f32, @floatFromInt(byte & 0xF)) * scale + min_v;
                    if (b * quant_block_elems + j + quant_block_elems / 2 < n) {
                        output[b * quant_block_elems + j + quant_block_elems / 2] = @as(f32, @floatFromInt(byte >> 4)) * scale + min_v;
                    }
                }
            }
        },
        .q5_0 => {
            // Q5_0: 22 bytes/32 elements. f16 scale + u32 high bits + 16 nibble bytes.
            // value = scale * ((nibble | (high_bit << 4)) - 16), matching gemvQ5_0.
            const n_blocks = @divCeil(n, quant_block_elems);
            for (0..n_blocks) |b| {
                const blk = data[b * q5_0_block_bytes ..];
                const scale: f32 = @floatCast(@as(f16, @bitCast(std.mem.readInt(u16, blk[0..2], .little))));
                const qh = std.mem.readInt(u32, blk[2..6], .little);
                const nibbles = blk[6..];
                const count = @min(quant_block_elems, n - b * quant_block_elems);
                for (0..@min(quant_block_elems / 2, count)) |j| {
                    const byte = nibbles[j];
                    const hb_lo: u8 = @truncate((qh >> @intCast(j)) & 1);
                    const hb_hi: u8 = @truncate((qh >> @intCast(j + 16)) & 1);
                    const v_lo: i32 = @as(i32, @intCast((byte & 0xF) | (hb_lo << 4))) - 16;
                    const v_hi: i32 = @as(i32, @intCast((byte >> 4) | (hb_hi << 4))) - 16;
                    output[b * quant_block_elems + j] = scale * @as(f32, @floatFromInt(v_lo));
                    if (b * quant_block_elems + j + quant_block_elems / 2 < n) {
                        output[b * quant_block_elems + j + quant_block_elems / 2] = scale * @as(f32, @floatFromInt(v_hi));
                    }
                }
            }
        },
        .q5_1 => {
            // Q5_1: 24 bytes/32 elements. f16 scale + f16 min + u32 high bits
            // + 16 nibble bytes. value = scale * (nibble | (high_bit << 4)) + min
            // (ggml dequantize_row_q5_1).
            const n_blocks = @divCeil(n, quant_block_elems);
            for (0..n_blocks) |b| {
                const blk = data[b * q5_1_block_bytes ..];
                const scale: f32 = @floatCast(@as(f16, @bitCast(std.mem.readInt(u16, blk[0..2], .little))));
                const min_v: f32 = @floatCast(@as(f16, @bitCast(std.mem.readInt(u16, blk[2..4], .little))));
                const qh = std.mem.readInt(u32, blk[4..8], .little);
                const nibbles = blk[8..];
                const count = @min(quant_block_elems, n - b * quant_block_elems);
                for (0..@min(quant_block_elems / 2, count)) |j| {
                    const byte = nibbles[j];
                    const hb_lo: u8 = @truncate((qh >> @intCast(j)) & 1);
                    const hb_hi: u8 = @truncate((qh >> @intCast(j + 16)) & 1);
                    output[b * quant_block_elems + j] = scale * @as(f32, @floatFromInt((byte & 0xF) | (hb_lo << 4))) + min_v;
                    if (b * quant_block_elems + j + quant_block_elems / 2 < n) {
                        output[b * quant_block_elems + j + quant_block_elems / 2] = scale * @as(f32, @floatFromInt((byte >> 4) | (hb_hi << 4))) + min_v;
                    }
                }
            }
        },
        .iq4_nl => {
            // IQ4_NL: 18 bytes/32 elements. f16 scale + 16 nibble bytes via iq4nl_table.
            // Split packing: elements [0..15] use low nibbles, [16..31] use high nibbles.
            // (Matches gemvIQ4_NL split packing; different from Q4_0 interleaved packing.)
            const bpb = iq4_nl_block_bytes;
            const qk = quant_block_elems;
            const nb = @divCeil(n, qk);
            for (0..nb) |b| {
                const blk = data[b * bpb ..];
                const d: f32 = @floatCast(@as(*const f16, @ptrCast(@alignCast(blk))).*);
                const count = @min(qk, n - b * qk);
                // First half: low nibbles; second half: high nibbles.
                for (0..@min(qk / 2, count)) |j| {
                    const byte = blk[2 + j];
                    output[b * qk + j] = d * @as(f32, @floatFromInt(iq4nl_table[@as(u4, @truncate(byte & 0xF))]));
                    if (b * qk + j + qk / 2 < n) {
                        output[b * qk + j + qk / 2] = d * @as(f32, @floatFromInt(iq4nl_table[@as(u4, @truncate(byte >> 4))]));
                    }
                }
            }
        },
        .iq4_xs => {
            // IQ4_XS: 136 bytes/256 elements.
            //   d        f16   [0..1]   main scale
            //   scales_h u16   [2..3]   2 high bits per sub-block (8 sub-blocks)
            //   scales_l u8[4] [4..7]   4 low  bits per sub-block
            //   qs       u8[128][8..135] 256 nibbles via iq4nl_table
            // Sub-scale for sub-block ib: s = low4 | (high2 << 4), range 0..63
            // Effective: d * (s - 32) * iq4_xs_scale_unit * iq4nl_table[nibble]
            const bpb = iq4_xs_block_bytes;
            const qk = iq4_xs_block_elems;
            const nb = @divCeil(n, qk);
            for (0..nb) |b| {
                const blk = data[b * bpb ..];
                const d: f32 = @floatCast(@as(*const f16, @ptrCast(@alignCast(blk))).*);
                const scales_h = std.mem.readInt(u16, blk[2..4], .little);
                const scales_l = blk[4..8];
                const count = @min(qk, n - b * qk);
                for (0..count) |i| {
                    const ib32: usize = i / quant_block_elems; // sub-block index (0..7)
                    const low4: u6 = @truncate((scales_l[ib32 >> 1] >> @intCast(4 * (ib32 & 1))) & 0xF);
                    const high2: u6 = @truncate((scales_h >> @intCast(2 * ib32)) & 0x3);
                    const s: i32 = @intCast(low4 | (high2 << 4));
                    const sub_scale: f32 = d * @as(f32, @floatFromInt(s - 32)) * iq4_xs_scale_unit;
                    const byte = blk[8 + i / 2];
                    const nibble: u4 = if (i % 2 == 0) @truncate(byte & 0xF) else @truncate(byte >> 4);
                    output[b * qk + i] = sub_scale * @as(f32, @floatFromInt(iq4nl_table[nibble]));
                }
            }
        },
        // IQ2/IQ3/IQ1: complex codebook formats, approximate as zero (LoRA rarely applied to these)
        .iq2_xxs, .iq2_xs, .iq2_s, .iq3_xxs, .iq3_s, .iq1_s, .iq1_m => {
            @memset(output[0..n], 0);
        },
        else => {
            // Unsupported dtype in dequantToF32 (used for LoRA merge path).
            // Zero the output rather than panic, the LoRA merge will be skipped
            // for this tensor, which is safer than crashing.
            std.log.warn("dequantToF32: unsupported dtype {s}, zeroing output", .{@tagName(dtype)});
            @memset(output[0..n], 0);
        },
    }
}

/// GEMV for SafeTensors NVFP4: separate weight nibble array and FP8 E4M3 scale array.
///
/// Standard sequential nibble packing: byte j contains elements 2j (low nibble)
/// and 2j+1 (high nibble). Each group of 16 elements shares one FP8 E4M3 scale.
///
/// Parameters:
///   - x: Input vector [k].
///   - weight: Packed nibbles [n * k/2] bytes, row-major.
///   - scale: FP8 E4M3 block scales [n * k/16] bytes, row-major.
///   - y: Output vector [n].
///   - n: Number of output rows.
///   - k: Number of input columns (must be divisible by 16).
pub fn gemvNvfp4St(x: [*]const f32, weight: [*]const u8, scale: [*]const u8, y: [*]f32, n: usize, k: usize) void {
    const blk = nvfp4_block_elems;
    const blk_bytes = blk / 2; // two e2m1 nibbles per byte
    if (k % blk != 0) @panic("NVFP4 GEMV: k must be aligned to 16");
    const bytes_per_row = k / 2;
    const scales_per_row = k / blk;
    const V8 = @Vector(8, f32);

    for (0..n) |row| {
        var acc: V8 = @splat(0.0);
        const w_row = weight + row * bytes_per_row;
        const s_row = scale + row * scales_per_row;
        for (0..scales_per_row) |g| {
            const sv: V8 = @splat(fp8e4m3ToF32(s_row[g]));
            const base = g * blk;

            // Unpack 8 bytes → 16 f32 values via LUT, then SIMD multiply-accumulate
            var vals: [blk]f32 = undefined;
            inline for (0..blk_bytes) |j| {
                const byte = w_row[g * blk_bytes + j];
                vals[2 * j] = mxfp4Lookup(byte & 0x0F);
                vals[2 * j + 1] = mxfp4Lookup(byte >> 4);
            }

            const v0: V8 = vals[0..8].*;
            const x0: V8 = x[base..][0..8].*;
            acc = @mulAdd(V8, sv * v0, x0, acc);

            const v1: V8 = vals[8..blk].*;
            const x1: V8 = x[base + 8 ..][0..8].*;
            acc = @mulAdd(V8, sv * v1, x1, acc);
        }
        y[row] = @reduce(.Add, acc);
    }
}

// ── Tests ─────────────────────────────────────────────────────────

test "bf16ToF32" {
    // BF16 1.0 = 0x3F80
    try std.testing.expectEqual(@as(f32, 1.0), bf16ToF32(0x3F80));
    // BF16 -1.0 = 0xBF80
    try std.testing.expectEqual(@as(f32, -1.0), bf16ToF32(0xBF80));
    // BF16 0.0 = 0x0000
    try std.testing.expectEqual(@as(f32, 0.0), bf16ToF32(0x0000));
    // BF16 2.0 = 0x4000
    try std.testing.expectEqual(@as(f32, 2.0), bf16ToF32(0x4000));
    // BF16 0.5 = 0x3F00
    try std.testing.expectEqual(@as(f32, 0.5), bf16ToF32(0x3F00));
    // BF16 -0.0 = 0x8000 (negative zero)
    try std.testing.expectEqual(@as(f32, -0.0), bf16ToF32(0x8000));
    // BF16 inf = 0x7F80
    try std.testing.expect(std.math.isInf(bf16ToF32(0x7F80)));
    // BF16 NaN = 0x7FC0
    try std.testing.expect(std.math.isNan(bf16ToF32(0x7FC0)));
}

test "bf16ToF32 non-power-of-2 values" {
    // 1.5 in bf16: sign=0, exp=127 (biased), mantissa=1000000 → 0x3FC0
    try std.testing.expectEqual(@as(f32, 1.5), bf16ToF32(0x3FC0));
    // 3.0 in bf16: sign=0, exp=128 (biased), mantissa=1000000 → 0x4040
    try std.testing.expectEqual(@as(f32, 3.0), bf16ToF32(0x4040));
    // -3.5 in bf16: sign=1, exp=128, mantissa=1100000 → 0xC060
    try std.testing.expectEqual(@as(f32, -3.5), bf16ToF32(0xC060));
    // Smallest normal bf16: exp=1, mantissa=0 → 2^(-126) = ~1.175e-38
    const smallest = bf16ToF32(0x0080);
    try std.testing.expect(smallest > 0.0);
    try std.testing.expect(smallest < 1e-37);
}

test "e8m0ToF32 decodes 0xFF as NaN" {
    try std.testing.expect(std.math.isNan(e8m0ToF32(0xFF)));
    try std.testing.expectEqual(@as(f32, 1.0), e8m0ToF32(127));
    try std.testing.expectEqual(@as(f32, 0x1p127), e8m0ToF32(0xFE));
}

test "mxfp4Lookup" {
    // Positive side (0x0 - 0x7)
    try std.testing.expectEqual(@as(f32, 0.0), mxfp4Lookup(0));
    try std.testing.expectEqual(@as(f32, 0.5), mxfp4Lookup(1));
    try std.testing.expectEqual(@as(f32, 1.0), mxfp4Lookup(2));
    try std.testing.expectEqual(@as(f32, 6.0), mxfp4Lookup(7));
    // Negative side (0x8 - 0xF): sign bit set
    try std.testing.expectEqual(@as(f32, -0.0), mxfp4Lookup(8));
    try std.testing.expectEqual(@as(f32, -0.5), mxfp4Lookup(9));
    try std.testing.expectEqual(@as(f32, -1.0), mxfp4Lookup(10));
    try std.testing.expectEqual(@as(f32, -6.0), mxfp4Lookup(15));
}

test "e8m0ToF32" {
    // e=127 → 2^0 = 1.0
    try std.testing.expectEqual(@as(f32, 1.0), e8m0ToF32(127));
    // e=128 → 2^1 = 2.0
    try std.testing.expectEqual(@as(f32, 2.0), e8m0ToF32(128));
    // e=126 → 2^(-1) = 0.5
    try std.testing.expectEqual(@as(f32, 0.5), e8m0ToF32(126));
    // e=0 → 0.0 (zero per OCP MX spec)
    try std.testing.expectEqual(@as(f32, 0.0), e8m0ToF32(0));
    // e=254 → 2^127 (largest)
    try std.testing.expectEqual(@as(f32, std.math.pow(f32, 2.0, 127.0)), e8m0ToF32(254));
}

test "getScaleMinK4" {
    var scales = [_]u8{ 0x3F, 0x1F, 0x0F, 0x07, 0x3E, 0x1E, 0x0E, 0x06, 0x12, 0x34, 0x56, 0x78 };
    var sc: u8 = undefined;
    var m: u8 = undefined;
    // j < 4 path: sc = q[j] & 63, m = q[j+4] & 63
    getScaleMinK4(0, &scales, &sc, &m);
    try std.testing.expectEqual(@as(u8, 0x3F), sc);
    try std.testing.expectEqual(@as(u8, 0x3E), m);
    // j >= 4 path: uses bit shifts to extract high bits from q[j-4] and q[j]
    getScaleMinK4(4, &scales, &sc, &m);
    // sc = (q[8] & 0xF) | ((q[0] >> 6) << 4) = (0x12 & 0xF) | ((0x3F >> 6) << 4) = 0x02 | 0x00 = 0x02
    try std.testing.expectEqual(@as(u8, 0x02), sc);
    // m = (q[8] >> 4) | ((q[4] >> 6) << 4) = (0x12 >> 4) | ((0x3E >> 6) << 4) = 0x01 | 0x00 = 0x01
    try std.testing.expectEqual(@as(u8, 0x01), m);
}

test "iq4nl_table" {
    // Verify all 16 entries of the non-linear lookup table
    const expected = [16]i8{ -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113 };
    try std.testing.expectEqual(@as(usize, 16), iq4nl_table.len);
    for (0..16) |i| {
        try std.testing.expectEqual(expected[i], iq4nl_table[i]);
    }
    // Verify table is monotonically increasing
    for (1..16) |i| {
        try std.testing.expect(iq4nl_table[i] > iq4nl_table[i - 1]);
    }
}

test "nvfp4Dequant" {
    // nibble=2 (1.0 from MXFP4), scale=0x38 (FP8 E4M3 1.0) → 1.0 * 1.0 = 1.0
    try std.testing.expectEqual(@as(f32, 1.0), nvfp4Dequant(2, 0x38));
    // nibble=0 (0.0), any scale → 0.0
    try std.testing.expectEqual(@as(f32, 0.0), nvfp4Dequant(0, 0x38));
    // nibble=4 (2.0), scale=0x40 (FP8 E4M3 2.0) → 2.0 * 2.0 = 4.0
    try std.testing.expectEqual(@as(f32, 4.0), nvfp4Dequant(4, 0x40));
    // Odd nibbles: nibble=1 (0.5), scale=0x38 (1.0) → 0.5
    try std.testing.expectEqual(@as(f32, 0.5), nvfp4Dequant(1, 0x38));
    // nibble=3 (1.5), scale=0x38 (1.0) → 1.5
    try std.testing.expectEqual(@as(f32, 1.5), nvfp4Dequant(3, 0x38));
    // Negative side: nibble=8 (sign bit) → -0.0
    try std.testing.expectEqual(@as(f32, -0.0), nvfp4Dequant(8, 0x38));
    // nibble=10 (-1.0), scale=0x38 (1.0) → -1.0
    try std.testing.expectEqual(@as(f32, -1.0), nvfp4Dequant(10, 0x38));
    // nibble=12 (-2.0), scale=0x40 (2.0) → -4.0
    try std.testing.expectEqual(@as(f32, -4.0), nvfp4Dequant(12, 0x40));
}

test "fp8e4m3ToF32" {
    // Zero: 0b00000000
    try std.testing.expectEqual(@as(f32, 0.0), fp8e4m3ToF32(0x00));
    // 1.0: e=7 (0b0111), m=0 → (-1)^0 * 2^(7-7) * (1+0) = 1.0
    // Encoding: 0_0111_000 = 0x38
    try std.testing.expectEqual(@as(f32, 1.0), fp8e4m3ToF32(0x38));
    // -1.0: 0b10111000 = 0xB8
    try std.testing.expectEqual(@as(f32, -1.0), fp8e4m3ToF32(0xB8));
    // 1.5: e=7, m=4 → 2^0 * (1 + 4/8) = 1.5
    // Encoding: 0_0111_100 = 0x3C
    try std.testing.expectEqual(@as(f32, 1.5), fp8e4m3ToF32(0x3C));
    // 2.0: e=8, m=0 → 2^1 = 2.0
    // Encoding: 0_1000_000 = 0x40
    try std.testing.expectEqual(@as(f32, 2.0), fp8e4m3ToF32(0x40));
    // Max normal: e=14, m=7 → 2^7 * (1+7/8) = 128 * 1.875 = 240
    // Encoding: 0_1110_111 = 0x77
    try std.testing.expectEqual(@as(f32, 240.0), fp8e4m3ToF32(0x77));
    // NaN: e=15, m=7 → 0_1111_111 = 0x7F
    try std.testing.expect(std.math.isNan(fp8e4m3ToF32(0x7F)));
    // Smallest denorm: e=0, m=1 → 2^(-6) * 1/8 = 2^(-9)
    // Encoding: 0_0000_001 = 0x01
    const smallest = fp8e4m3ToF32(0x01);
    try std.testing.expectEqual(@as(f32, 1.0 / 512.0), smallest);
}

test "fp8e5m2ToF32" {
    // Zero: 0b00000000
    try std.testing.expectEqual(@as(f32, 0.0), fp8e5m2ToF32(0x00));
    // 1.0: e=15 (0b01111), m=0 → 2^(15-15) * 1 = 1.0
    // Encoding: 0_01111_00 = 0x3C
    try std.testing.expectEqual(@as(f32, 1.0), fp8e5m2ToF32(0x3C));
    // -1.0: 0b10111100 = 0xBC
    try std.testing.expectEqual(@as(f32, -1.0), fp8e5m2ToF32(0xBC));
    // 1.5: e=15, m=2 → 2^0 * (1 + 2/4) = 1.5
    // Encoding: 0_01111_10 = 0x3E
    try std.testing.expectEqual(@as(f32, 1.5), fp8e5m2ToF32(0x3E));
    // 2.0: e=16, m=0 → 2^1 = 2.0
    // Encoding: 0_10000_00 = 0x40
    try std.testing.expectEqual(@as(f32, 2.0), fp8e5m2ToF32(0x40));
    // +Inf: e=31, m=0 → 0_11111_00 = 0x7C
    try std.testing.expect(std.math.isInf(fp8e5m2ToF32(0x7C)));
    // -Inf: 1_11111_00 = 0xFC
    try std.testing.expect(std.math.isInf(fp8e5m2ToF32(0xFC)));
    // NaN: e=31, m!=0 → 0_11111_01 = 0x7D
    try std.testing.expect(std.math.isNan(fp8e5m2ToF32(0x7D)));
    // Smallest denorm: e=0, m=1 → 2^(-14) * 1/4 = 2^(-16)
    // Encoding: 0_00000_01 = 0x01
    const smallest = fp8e5m2ToF32(0x01);
    try std.testing.expectEqual(@as(f32, 1.0 / 65536.0), smallest);
}

test "gemvNvfp4St basic" {
    // 1x16 GEMV: one output row, 16 input elements (one group).
    // x = [1.0, 0, 0, ..., 0]
    const x = [16]f32{ 1.0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0 };
    // nibble 0x2 = mxfp4(2) = 1.0. byte[0] low nibble = elem[0] = 1.0.
    const weight = [8]u8{ 0x02, 0, 0, 0, 0, 0, 0, 0 };
    // scale = 0x38 = FP8 E4M3 for 1.0
    const scale = [1]u8{0x38};
    var y = [1]f32{99.0}; // trap value to verify function overwrites output
    gemvNvfp4St(&x, &weight, &scale, &y, 1, 16);
    // x[0]=1.0 * mxfp4(2)=1.0 * fp8(0x38)=1.0 = 1.0
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), y[0], 1e-6);
}

test "gemvNvfp4St multi-row" {
    // 2x16 GEMV: two output rows with asymmetric weights to verify row stride.
    const x = [16]f32{ 1.0, 1.0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0 };
    // Row 0: byte[0] = 0x42 → low=2 (1.0), high=4 (2.0)
    // Row 1: byte[0] = 0x64 → low=4 (2.0), high=6 (4.0)
    const weight = [16]u8{ 0x42, 0, 0, 0, 0, 0, 0, 0, 0x64, 0, 0, 0, 0, 0, 0, 0 };
    const scale = [2]u8{ 0x38, 0x38 }; // both rows scale = 1.0
    var y = [2]f32{ 0, 0 };
    gemvNvfp4St(&x, &weight, &scale, &y, 2, 16);
    // Row 0: 1.0*1.0 + 1.0*2.0 = 3.0
    try std.testing.expectApproxEqAbs(@as(f32, 3.0), y[0], 1e-6);
    // Row 1: 1.0*2.0 + 1.0*4.0 = 6.0 (different from row 0)
    try std.testing.expectApproxEqAbs(@as(f32, 6.0), y[1], 1e-6);
}

test "dequantToF32 f32 pass-through" {
    const input = [_]f32{ 1.0, -2.5, 0.0, 3.14 };
    const data: [*]const u8 = @ptrCast(&input);
    var output: [4]f32 = undefined;
    dequantToF32(&output, data, .f32, 4);
    for (0..4) |i| try std.testing.expectEqual(input[i], output[i]);
}

test "dequantToF32 bf16" {
    // BF16 values: 1.0 (0x3F80), -1.0 (0xBF80), 0.0 (0x0000), 2.0 (0x4000)
    const input = [_]u16{ 0x3F80, 0xBF80, 0x0000, 0x4000 };
    const data: [*]const u8 = @ptrCast(&input);
    var output: [4]f32 = undefined;
    dequantToF32(&output, data, .bf16, 4);
    try std.testing.expectEqual(@as(f32, 1.0), output[0]);
    try std.testing.expectEqual(@as(f32, -1.0), output[1]);
    try std.testing.expectEqual(@as(f32, 0.0), output[2]);
    try std.testing.expectEqual(@as(f32, 2.0), output[3]);
}

test "dequantToF32 q8_0" {
    // One Q8_0 block: f16 scale + 32 i8 quants. scale=2.0, quants=[1..32].
    // dequant[i] = 2.0 * (i+1)
    // f16(2.0) is exact, so dequant error is bounded by f16→f32 conversion precision.
    var block: [q8_0_block_bytes]u8 align(2) = undefined;
    std.mem.writeInt(u16, block[0..2], 0x4000, .little); // f16(2.0)
    for (0..32) |i| block[2 + i] = @intCast(i + 1);
    var output: [32]f32 = undefined;
    dequantToF32(&output, &block, .q8_0, 32);
    for (0..32) |i| {
        const expected: f32 = 2.0 * @as(f32, @floatFromInt(i + 1));
        try std.testing.expectApproxEqAbs(expected, output[i], 0.01);
    }
}

test "dequantToF32 q8_0 negative values" {
    // Q8_0 with negative i8 quants: scale=1.5, quants include -128, -1, 0, 127.
    // dequant[i] = scale * quant[i]
    var block: [q8_0_block_bytes]u8 align(2) = undefined;
    std.mem.writeInt(u16, block[0..2], 0x3E00, .little); // f16(1.5)
    // Fill with specific negative/boundary values
    block[2] = @bitCast(@as(i8, -128)); // i8 min
    block[3] = @bitCast(@as(i8, -1));
    block[4] = @bitCast(@as(i8, 0));
    block[5] = @bitCast(@as(i8, 127)); // i8 max
    for (6..34) |i| block[i] = @bitCast(@as(i8, 1));
    var output: [32]f32 = undefined;
    dequantToF32(&output, &block, .q8_0, 32);
    try std.testing.expectApproxEqAbs(@as(f32, -192.0), output[0], 0.1); // 1.5 * -128
    try std.testing.expectApproxEqAbs(@as(f32, -1.5), output[1], 0.01); // 1.5 * -1
    try std.testing.expectApproxEqAbs(@as(f32, 0.0), output[2], 0.01); // 1.5 * 0
    try std.testing.expectApproxEqAbs(@as(f32, 190.5), output[3], 0.1); // 1.5 * 127
}

test "dequantToF32 q4_0" {
    // One Q4_0 block: f16 scale + 16 nibble bytes. scale=1.0.
    // Split packing (matches llama.cpp dequantize_row_q4_0 and gemvQ4_0):
    //   byte j (j=0..15): lo nibble → element j, hi nibble → element j+16.
    // Nibble byte 0xF3: lo=3, hi=0xF(15)
    //   → elements [0..15]  dequant to (3-8)*1.0 = -5.0  (low nibbles)
    //   → elements [16..31] dequant to (15-8)*1.0 = 7.0  (high nibbles)
    var block: [q4_0_block_bytes]u8 align(2) = undefined;
    std.mem.writeInt(u16, block[0..2], 0x3C00, .little); // f16(1.0)
    for (2..q4_0_block_bytes) |i| block[i] = 0xF3;
    var output: [quant_block_elems]f32 = undefined;
    dequantToF32(&output, &block, .q4_0, quant_block_elems);
    for (0..quant_block_elems) |i| {
        const expected: f32 = if (i < quant_block_elems / 2) -5.0 else 7.0;
        try std.testing.expectApproxEqAbs(expected, output[i], 0.01);
    }
}

test "dequantToF32 f16" {
    // 9 elements exercises the 8-wide vector path plus the scalar tail.
    const input = [_]f16{ 1.0, -1.0, 0.0, 2.0, -2.5, 0.5, -0.25, 1024.0, 3.5 };
    const data: [*]const u8 = @ptrCast(&input);
    var output: [input.len]f32 = undefined;
    dequantToF32(&output, data, .f16, input.len);
    for (0..input.len) |i| {
        try std.testing.expectEqual(@as(f32, @floatCast(input[i])), output[i]);
    }
}

test "dequantToF32 q8_0 partial trailing block" {
    // n is not a multiple of 32: block 0 is full, block 1 contributes 5 elements.
    const n = quant_block_elems + 5;
    var blocks: [2 * q8_0_block_bytes]u8 align(2) = undefined;
    std.mem.writeInt(u16, blocks[0..2], 0x4000, .little); // f16(2.0)
    for (0..quant_block_elems) |i| blocks[2 + i] = @intCast(i + 1);
    std.mem.writeInt(u16, blocks[q8_0_block_bytes..][0..2], 0x3C00, .little); // f16(1.0)
    for (0..5) |i| blocks[q8_0_block_bytes + 2 + i] = @intCast(10 + i);

    var output: [n]f32 = undefined;
    dequantToF32(&output, &blocks, .q8_0, n);
    for (0..quant_block_elems) |i| {
        try std.testing.expectApproxEqAbs(2.0 * @as(f32, @floatFromInt(i + 1)), output[i], 0.01);
    }
    for (0..5) |i| {
        try std.testing.expectApproxEqAbs(@as(f32, @floatFromInt(10 + i)), output[quant_block_elems + i], 0.01);
    }
}

test "dequantToF32 q4_0 partial trailing block" {
    // n = 20 of a 32-element block: low nibbles fill [0..16), high nibbles [16..20).
    const n: usize = 20;
    var block: [q4_0_block_bytes]u8 align(2) = undefined;
    std.mem.writeInt(u16, block[0..2], 0x3C00, .little); // f16(1.0)
    for (2..q4_0_block_bytes) |i| block[i] = 0xF3;

    var output: [n]f32 = undefined;
    dequantToF32(&output, &block, .q4_0, n);
    for (0..n) |i| {
        const expected: f32 = if (i < quant_block_elems / 2) -5.0 else 7.0;
        try std.testing.expectApproxEqAbs(expected, output[i], 0.01);
    }
}

test "dequantToF32 q4_1" {
    // 20 bytes/32 elements: f16 scale + f16 min + 16 nibble bytes, split packing.
    var block: [q4_1_block_bytes]u8 align(2) = undefined;
    std.mem.writeInt(u16, block[0..2], 0x3C00, .little); // f16 scale = 1.0
    std.mem.writeInt(u16, block[2..4], 0xC000, .little); // f16 min = -2.0
    for (4..q4_1_block_bytes) |i| block[i] = 0xF3;
    var output: [quant_block_elems]f32 = undefined;
    dequantToF32(&output, &block, .q4_1, quant_block_elems);
    for (0..quant_block_elems) |i| {
        const expected: f32 = if (i < quant_block_elems / 2) 1.0 else 13.0;
        try std.testing.expectApproxEqAbs(expected, output[i], 0.01);
    }
}

test "dequantToF32 q5_1" {
    // 24 bytes/32 elements: f16 scale + f16 min + u32 qh + 16 nibble bytes.
    // Bytes 0xF3, qh bits 0..15 set, 16..31 clear: lo (3|16)-2 = 17, hi 15-2 = 13.
    var block: [q5_1_block_bytes]u8 align(2) = undefined;
    std.mem.writeInt(u16, block[0..2], 0x3C00, .little); // f16 scale = 1.0
    std.mem.writeInt(u16, block[2..4], 0xC000, .little); // f16 min = -2.0
    std.mem.writeInt(u32, block[4..8], 0x0000FFFF, .little);
    for (8..q5_1_block_bytes) |i| block[i] = 0xF3;
    var output: [quant_block_elems]f32 = undefined;
    dequantToF32(&output, &block, .q5_1, quant_block_elems);
    for (0..quant_block_elems) |i| {
        const expected: f32 = if (i < quant_block_elems / 2) 17.0 else 13.0;
        try std.testing.expectApproxEqAbs(expected, output[i], 0.01);
    }
}

test "dequantToF32 q5_0" {
    // 22 bytes/32 elements: f16 scale + u32 qh + 16 nibble bytes.
    // Bytes 0xF3, qh bits 0..15 set, bits 16..31 clear: lo (3|16)-16 = 3, hi 15-16 = -1.
    var block: [q5_0_block_bytes]u8 align(2) = undefined;
    std.mem.writeInt(u16, block[0..2], 0x3C00, .little); // f16 scale = 1.0
    std.mem.writeInt(u32, block[2..6], 0x0000FFFF, .little);
    for (6..q5_0_block_bytes) |i| block[i] = 0xF3;
    var output: [quant_block_elems]f32 = undefined;
    dequantToF32(&output, &block, .q5_0, quant_block_elems);
    for (0..quant_block_elems) |i| {
        const expected: f32 = if (i < quant_block_elems / 2) 3.0 else -1.0;
        try std.testing.expectApproxEqAbs(expected, output[i], 0.01);
    }
}

test "dequantToF32 iq4_nl" {
    // 18 bytes/32 elements: f16 scale + 16 nibble bytes, split packing.
    // iq4nl_table[0xF] = 113, iq4nl_table[0x0] = -127. Byte 0x0F: lo → element j, hi → element j+16.
    var block: [iq4_nl_block_bytes]u8 align(2) = undefined;
    std.mem.writeInt(u16, block[0..2], 0x3C00, .little); // f16(1.0)
    for (2..iq4_nl_block_bytes) |i| block[i] = 0x0F;

    var output: [quant_block_elems]f32 = undefined;
    dequantToF32(&output, &block, .iq4_nl, quant_block_elems);
    for (0..quant_block_elems) |i| {
        const expected: f32 = if (i < quant_block_elems / 2) 113.0 else -127.0;
        try std.testing.expectApproxEqAbs(expected, output[i], 0.01);
    }
}

test "dequantToF32 iq4_xs per-sub-block scales" {
    // 136 bytes/256 elements. d = 1.0, high 2 bits of every sub-block scale are 0,
    // the 4-bit low field holds the sub-block index, so sub-scale = (ib - 32) * 0.0625.
    // qs bytes 0x5A: even elements take the low nibble (0xA -> 25), odd the high (0x5 -> -35).
    var block: [iq4_xs_block_bytes]u8 align(2) = undefined;
    std.mem.writeInt(u16, block[0..2], 0x3C00, .little); // f16(1.0)
    @memset(block[2..8], 0); // scales_h = 0, scales_l = 0
    // scales_l packs two 4-bit sub-block scales per byte: [ib0 lo][ib1 hi][ib2 lo][ib3 hi]...
    for (0..4) |byte_idx| {
        block[4 + byte_idx] = (@as(u8, @intCast(2 * byte_idx + 1)) << 4) | @as(u8, @intCast(2 * byte_idx));
    }
    @memset(block[8..iq4_xs_block_bytes], 0x5A);

    var output: [iq4_xs_block_elems]f32 = undefined;
    dequantToF32(&output, &block, .iq4_xs, iq4_xs_block_elems);
    for (0..iq4_xs_block_elems) |i| {
        const sub_block: i32 = @intCast(i / quant_block_elems);
        const code: i32 = if (i % 2 == 0) 25 else -35;
        const expected: f32 = @as(f32, @floatFromInt(sub_block - 32)) * iq4_xs_scale_unit * @as(f32, @floatFromInt(code));
        try std.testing.expectApproxEqAbs(expected, output[i], 0.001);
    }
}

test "dequantToF32 unsupported dtype zeroes output" {
    // Unhandled dtypes take the else branch: the LoRA merge skips the tensor
    // rather than crashing, so the buffer must be fully zeroed.
    var block: [64]u8 align(4) = @splat(0xAB);
    const data: [*]const u8 = &block;
    for ([_]DType{ .mlx_q, .q4_k, .unknown }) |dtype| {
        var output: [64]f32 = @splat(1.0);
        dequantToF32(&output, data, dtype, output.len);
        for (0..output.len) |i| try std.testing.expectEqual(@as(f32, 0.0), output[i]);
    }
}

test "fuzz: all quant functions" {
    try std.testing.fuzz({}, struct {
        fn f(_: void, smith: *std.testing.Smith) !void {
            var buf: [4]u8 = undefined;
            smith.bytesWithHash(&buf, 0);

            // bf16ToF32: any u16 input is valid.
            const bf16_val: u16 = @bitCast(buf[0..2].*);
            const bf16_result = bf16ToF32(bf16_val);
            // Result must be a valid f32 (including inf/nan, bf16 encodes those).
            _ = bf16_result;

            // mxfp4Lookup: nibble 0..15, always returns finite.
            const nibble: u4 = @truncate(buf[0]);
            const mxfp4_result = mxfp4Lookup(nibble);
            try std.testing.expect(std.math.isFinite(mxfp4_result));

            // e8m0ToF32: a power of two or 0, except 0xFF, which is NaN.
            const e8m0_result = e8m0ToF32(buf[0]);
            if (buf[0] == 0xFF) {
                try std.testing.expect(std.math.isNan(e8m0_result));
            } else {
                try std.testing.expect(std.math.isFinite(e8m0_result));
                try std.testing.expect(e8m0_result >= 0.0);
            }

            // fp8e4m3ToF32: any u8 input is valid.
            const fp8e4m3_result = fp8e4m3ToF32(buf[1]);
            _ = fp8e4m3_result; // Can be NaN for 0x7F/0xFF

            // fp8e5m2ToF32: any u8 input is valid.
            const fp8e5m2_result = fp8e5m2ToF32(buf[2]);
            _ = fp8e5m2_result; // Can be NaN/Inf

            // getScaleMinK4: index 0..7, needs 12-byte scale array.
            var scales: [12]u8 = undefined;
            smith.bytesWithHash(&scales, 1);
            var sc: u8 = undefined;
            var m: u8 = undefined;
            const j = buf[3] % 8;
            getScaleMinK4(j, &scales, &sc, &m);
            // Scale and min must be representable (no overflow for u8).
            try std.testing.expect(sc <= 63 or j >= 4);

            // iq4nl_table: verify monotonic (compile-time table).
            for (1..16) |i| try std.testing.expect(iq4nl_table[i] > iq4nl_table[i - 1]);

            // dequantToF32 with f32 pass-through: random f32 bytes.
            var f32_input: [4]f32 = undefined;
            var f32_bytes: [16]u8 = undefined;
            smith.bytesWithHash(&f32_bytes, 2);
            f32_input = @bitCast(f32_bytes);
            var f32_output: [4]f32 = undefined;
            dequantToF32(&f32_output, @ptrCast(&f32_input), .f32, 4);
            for (0..4) |i| {
                try std.testing.expect(@as(u32, @bitCast(f32_output[i])) == @as(u32, @bitCast(f32_input[i])));
            }
        }
    }.f, .{});
}
