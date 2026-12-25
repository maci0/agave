//! KV cache quantization, store/load operations for compressed KV cache.
//! Separate from src/ops/quant.zig which handles weight dequantization.
//! KV cache formats are optimized for inference access patterns (loads during SDPA).
//!
//! Supported formats:
//!   - f32:       Full precision (4 bytes/element, baseline)
//!   - f16:       Half precision (2 bytes/element, lossless for inference)
//!   - q8_0:      Block-quantized INT8 with f16 scale per 32 elements (1.0625 B/elem)
//!   - int8:      Block-quantized INT8 with f32 scale per 32 elements (1.125 B/elem)
//!   - fp8_e4m3:  FP8 E4M3 format (1 byte/element, hardware-native on Hopper+)
//!   - nvfp4:     NVFP4 E2M1 with FP8 scale per 16 elements (0.5625 B/elem)
//!   - nvfp4_ds_mla: DeepSeek MLA KV, NVFP4 on NoPE (448), f16 on RoPE (64)
//!   - turbo2-4:  TurboQuant, WHT + Lloyd-Max codebook (2.5/3.5/4.5 bits/elem)
//!   - planar2-4: PlanarQuant, Givens 2D rotation + Lloyd-Max (same sizes as turbo)
//!   - iso2-4:    IsoQuant, Quaternion 4D rotation + Lloyd-Max (same sizes as turbo)
//!   - rotor2-4:  RotorQuant, Clifford Cl(3,0) rotor rotation + Lloyd-Max (same sizes as turbo)

const std = @import("std");
const builtin = @import("builtin");
const quant = @import("quant.zig");

/// 8-wide SIMD vector type for f32, used across all SIMD helpers in this module.
const V8 = @Vector(8, f32);
const V8u32 = @Vector(8, u32);
const V8i32 = @Vector(8, i32);
const V16u8 = @Vector(16, u8);
const V8u8 = @Vector(8, u8);

const has_x86_avx2 = if (builtin.cpu.arch == .x86_64)
    std.Target.x86.featureSetHas(builtin.cpu.features, .avx2)
else
    false;

/// Floor for near-zero absmax; below this, treat as unit scale to avoid /0.
const absmax_epsilon: f32 = 1e-7;

/// SIMD absolute-max over `src[0..n]`.
inline fn absMaxF32(src: [*]const f32, n: usize) f32 {
    var amax_v: V8 = @splat(@as(f32, 0.0));
    var ai: usize = 0;
    while (ai + 8 <= n) : (ai += 8) {
        const v: V8 = src[ai..][0..8].*;
        amax_v = @max(amax_v, @abs(v));
    }
    var amax = @reduce(.Max, amax_v);
    while (ai < n) : (ai += 1) amax = @max(amax, @abs(src[ai]));
    return amax;
}

/// Block size for Q8_0 and INT8 quantization (shared with quant.zig).
const block_size: usize = quant.quant_block_elems;
/// Q8_0 block: f16 scale (2 bytes) + 32 i8 values = 34 bytes (shared with quant.zig).
const q8_0_block_bytes: usize = quant.q8_0_block_bytes;
/// INT8 block: f32 scale (4 bytes) + 32 i8 values = 36 bytes.
const int8_block_bytes: usize = 36;
/// NVFP4 block size: 16 elements.
const nvfp4_block: usize = 16;
/// NVFP4 block: fp8 scale (1 byte) + 8 packed nibble bytes = 9 bytes.
const nvfp4_block_bytes: usize = 9;
/// DeepSeek MLA compressed latent width this format is packed for (`kv_lora_rank`).
pub const ds_mla_latent_dim: usize = 512;
/// RoPE tail kept in f16 (matches DS4 `rope_dim`).
pub const ds_mla_rope_dim: usize = 64;
/// Non-RoPE latent quantized with NVFP4 (`kv_lora_rank - rope_dim`).
pub const ds_mla_nope_dim: usize = ds_mla_latent_dim - ds_mla_rope_dim;
/// Bytes per f16 element (RoPE tail of `nvfp4_ds_mla`).
const f16_elem_bytes: usize = @sizeOf(f16);
/// Q8_0 scale header size: f16 = 2 bytes.
const q8_0_scale_bytes: usize = 2;
/// INT8 scale header size: f32 = 4 bytes.
const int8_scale_bytes: usize = 4;
/// Maximum representable INT8 value (scale normalization factor for Q8_0/INT8).
const int8_max: f32 = 127.0;
/// Minimum representable INT8 value (lower clamp bound for quantized values).
const int8_min: f32 = -128.0;
/// Maximum representable E2M1 value (scale normalization factor for NVFP4).
const e2m1_max: f32 = 6.0;
/// Maximum representable FP8 E4M3 value (clamp bound for f32→FP8 conversion).
const fp8_e4m3_max: f32 = 448.0;
/// FP8 E4M3 max finite encoding (0x7E = 448.0; 0x7F is NaN, no infinities).
const fp8_e4m3_max_finite: u8 = 0x7E;
/// FP8 E4M3 max biased exponent (4 exponent bits, bias=7; 2^4 - 1 = 15).
const fp8_e4m3_max_biased_exp: u8 = 15;
/// Sign bit position in an FP8 byte.
const fp8_sign_shift: u3 = 7;
/// IEEE 754 f32 exponent field mask, after shifting out the mantissa.
const f32_exp_field_mask: u32 = 0xFF;

// ── TurboQuant constants ─────────────────────────────────────────

/// TurboQuant / PlanarQuant / IsoQuant / RotorQuant block size: 32 elements.
const turbo_block_size: usize = 32;
/// 2-bit block: f16 norm (2 bytes) + 64 packed bits = 10 bytes.
pub const turbo2_block_bytes: usize = 10;
/// 3-bit block: f16 norm (2 bytes) + 96 packed bits = 14 bytes.
pub const turbo3_block_bytes: usize = 14;
/// 4-bit block: f16 norm (2 bytes) + 128 packed bits = 18 bytes.
pub const turbo4_block_bytes: usize = 18;
/// WHT normalization factor: 1 / sqrt(32).
const wht_inv_sqrt: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(turbo_block_size)));

/// Lloyd-Max optimal centroids for N(0,1) quantized to 2 bits (4 levels).
const lloyd_max_2bit = [4]f32{ -1.510, -0.453, 0.453, 1.510 };
/// Lloyd-Max optimal centroids for N(0,1) quantized to 3 bits (8 levels).
const lloyd_max_3bit = [8]f32{ -2.152, -1.344, -0.756, -0.245, 0.245, 0.756, 1.344, 2.152 };
/// Lloyd-Max optimal centroids for N(0,1) quantized to 4 bits (16 levels).
const lloyd_max_4bit = [16]f32{ -2.733, -2.069, -1.618, -1.256, -0.942, -0.657, -0.388, -0.128, 0.128, 0.388, 0.657, 0.942, 1.256, 1.618, 2.069, 2.733 };

/// Return the Lloyd-Max centroid table for a given bit width.
inline fn lloydMaxCodebook(comptime bits: u3) []const f32 {
    return switch (bits) {
        2 => &lloyd_max_2bit,
        3 => &lloyd_max_3bit,
        4 => &lloyd_max_4bit,
        else => @compileError("TurboQuant only supports 2, 3, or 4 bits"),
    };
}

/// Return block byte size for a given TurboQuant bit width.
inline fn turboBlockBytes(comptime bits: u3) usize {
    return switch (bits) {
        2 => turbo2_block_bytes,
        3 => turbo3_block_bytes,
        4 => turbo4_block_bytes,
        else => @compileError("TurboQuant only supports 2, 3, or 4 bits"),
    };
}

/// Lloyd-Max 2-bit table duplicated across both 4-lane halves so `vpermps`
/// (which masks indices to bits `2:0`) indexes `idx & 3` without an explicit mask.
const lloyd_max_2bit_v8: V8 = .{
    lloyd_max_2bit[0], lloyd_max_2bit[1], lloyd_max_2bit[2], lloyd_max_2bit[3],
    lloyd_max_2bit[0], lloyd_max_2bit[1], lloyd_max_2bit[2], lloyd_max_2bit[3],
};
/// Lloyd-Max 3-bit table fits in one 8-lane `ymm` register for `vpermps`.
const lloyd_max_3bit_v8: V8 = lloyd_max_3bit;
/// Negative half (indices `0..7`) of the antisymmetric Lloyd-Max 4-bit table.
/// Indices `8..15` equal `-lloyd_max_4bit[15 - idx]` bit-for-bit.
const lloyd_max_4bit_neg_v8: V8 = lloyd_max_4bit[0..8].*;

comptime {
    for (0..8) |i| {
        const lo_bits: u32 = @bitCast(lloyd_max_4bit[i]);
        const hi_bits: u32 = @bitCast(lloyd_max_4bit[15 - i]);
        std.debug.assert((lo_bits ^ 0x8000_0000) == hi_bits);
    }
}

/// Permute 8 f32 lanes from `tbl` by the low 3 bits (`idx[i] & 7`) of each lane.
/// Uses AVX2 `vpermps` (AT&T operand order: tbl, idx, out) on x86_64 with AVX2.
inline fn permute8F32(tbl: V8, idx: V8u32) V8 {
    if (comptime has_x86_avx2) {
        return asm ("vpermps %[tbl], %[idx], %[out]"
            : [out] "=x" (-> V8),
            : [tbl] "x" (tbl),
              [idx] "x" (idx),
        );
    } else {
        const tbl_arr: [8]f32 = tbl;
        const idx_arr: [8]u32 = idx;
        var out: [8]f32 = undefined;
        inline for (0..8) |i| out[i] = tbl_arr[idx_arr[i] & 7];
        return out;
    }
}

/// Exact 16-entry Lloyd-Max 4-bit lookup using one `vpermps` and antisymmetric sign flip.
/// `idx` lanes must be in `0..15`.
inline fn lookupCodebook4Avx2(idx: V8u32) V8 {
    // Bit 3 selects sign: 0 -> negative (0..7), 1 -> positive (8..15).
    // `vpermps` ignores bits 31:3, so `idx ^ m` maps 8..15 -> 7..0 with no `& 7`.
    const s: V8u32 = idx << @as(@Vector(8, u5), @splat(28));
    const m: V8u32 = @bitCast(@as(V8i32, @bitCast(s)) >> @as(@Vector(8, u5), @splat(31)));
    const mag: V8u32 = @bitCast(permute8F32(lloyd_max_4bit_neg_v8, idx ^ m));
    const sign_flip: V8u32 = s & @as(V8u32, @splat(@as(u32, 0x8000_0000)));
    return @bitCast(mag ^ sign_flip);
}

/// AVX2 exact f32 codebook unpack for 32 packed 2/3/4-bit Lloyd-Max indices.
inline fn unpackCodebookBlockAvx2(comptime bits: u3, src: *const [turboBlockBytes(bits) - 2]u8) [4]V8 {
    if (bits == 4) {
        const raw: V16u8 = src.*;
        const lo: V16u8 = raw & @as(V16u8, @splat(0x0F));
        const hi: V16u8 = raw >> @as(@Vector(16, u3), @splat(4));
        const idx01: V16u8 = @shuffle(u8, lo, hi, [16]i32{
            0, -1, 1, -2, 2, -3, 3, -4, 4, -5, 5, -6, 6, -7, 7, -8,
        });
        const idx23: V16u8 = @shuffle(u8, lo, hi, [16]i32{
            8, -9, 9, -10, 10, -11, 11, -12, 12, -13, 13, -14, 14, -15, 15, -16,
        });
        const q0_b: V8u8 = @shuffle(u8, idx01, undefined, [8]i32{ 0, 1, 2, 3, 4, 5, 6, 7 });
        const q1_b: V8u8 = @shuffle(u8, idx01, undefined, [8]i32{ 8, 9, 10, 11, 12, 13, 14, 15 });
        const q2_b: V8u8 = @shuffle(u8, idx23, undefined, [8]i32{ 0, 1, 2, 3, 4, 5, 6, 7 });
        const q3_b: V8u8 = @shuffle(u8, idx23, undefined, [8]i32{ 8, 9, 10, 11, 12, 13, 14, 15 });
        return .{
            lookupCodebook4Avx2(@intCast(q0_b)),
            lookupCodebook4Avx2(@intCast(q1_b)),
            lookupCodebook4Avx2(@intCast(q2_b)),
            lookupCodebook4Avx2(@intCast(q3_b)),
        };
    } else if (bits == 3) {
        // 8 x 3-bit indices = 3 bytes; read last group at src[8..12] shifted by +8 to stay in-bounds.
        const shifts3_lo: @Vector(8, u5) = .{ 0, 3, 6, 9, 12, 15, 18, 21 };
        const shifts3_hi: @Vector(8, u5) = .{ 8, 11, 14, 17, 20, 23, 26, 29 };
        const w0: V8u32 = @splat(std.mem.readInt(u32, src[0..4], .little));
        const w1: V8u32 = @splat(std.mem.readInt(u32, src[3..7], .little));
        const w2: V8u32 = @splat(std.mem.readInt(u32, src[6..10], .little));
        const w3: V8u32 = @splat(std.mem.readInt(u32, src[8..12], .little));
        return .{
            permute8F32(lloyd_max_3bit_v8, w0 >> shifts3_lo),
            permute8F32(lloyd_max_3bit_v8, w1 >> shifts3_lo),
            permute8F32(lloyd_max_3bit_v8, w2 >> shifts3_lo),
            permute8F32(lloyd_max_3bit_v8, w3 >> shifts3_hi),
        };
    } else if (bits == 2) {
        const shifts2: @Vector(8, u5) = .{ 0, 2, 4, 6, 8, 10, 12, 14 };
        var out: [4]V8 = undefined;
        inline for (0..4) |qi| {
            const w: V8u32 = @splat(@as(u32, std.mem.readInt(u16, src[qi * 2 ..][0..2], .little)));
            out[qi] = permute8F32(lloyd_max_2bit_v8, w >> shifts2);
        }
        return out;
    } else {
        @compileError("TurboQuant only supports 2, 3, or 4 bits");
    }
}

/// Portable exact f32 codebook unpack without an intermediate `indices[32]` buffer.
inline fn unpackCodebookBlockScalar(comptime bits: u3, src: *const [turboBlockBytes(bits) - 2]u8) [4]V8 {
    @setEvalBranchQuota(10000);
    var out: [4]V8 = undefined;
    if (bits == 4) {
        inline for (0..4) |qi| {
            var v: V8 = undefined;
            inline for (0..4) |p| {
                const byte = src[qi * 4 + p];
                v[p * 2] = lloyd_max_4bit[byte & 0x0F];
                v[p * 2 + 1] = lloyd_max_4bit[byte >> 4];
            }
            out[qi] = v;
        }
    } else if (bits == 3) {
        const words = [4]u32{
            std.mem.readInt(u32, src[0..4], .little),
            std.mem.readInt(u32, src[3..7], .little),
            std.mem.readInt(u32, src[6..10], .little),
            std.mem.readInt(u32, src[8..12], .little) >> 8,
        };
        inline for (0..4) |qi| {
            const w = words[qi];
            var v: V8 = undefined;
            inline for (0..8) |j| {
                v[j] = lloyd_max_3bit[(w >> @as(u5, @intCast(j * 3))) & 0x07];
            }
            out[qi] = v;
        }
    } else if (bits == 2) {
        inline for (0..4) |qi| {
            const w = std.mem.readInt(u16, src[qi * 2 ..][0..2], .little);
            var v: V8 = undefined;
            inline for (0..8) |j| {
                v[j] = lloyd_max_2bit[(w >> @as(u4, @intCast(j * 2))) & 0x03];
            }
            out[qi] = v;
        }
    } else {
        @compileError("TurboQuant only supports 2, 3, or 4 bits");
    }
    return out;
}

/// Unpack 32 packed Lloyd-Max indices into 4 exact f32 SIMD vectors.
/// Dispatches to AVX2 `vpermps` on x86_64 with AVX2 and portable unrolled gather otherwise.
inline fn unpackCodebookBlock(comptime bits: u3, src: *const [turboBlockBytes(bits) - 2]u8) [4]V8 {
    if (comptime has_x86_avx2) {
        return unpackCodebookBlockAvx2(bits, src);
    }
    return unpackCodebookBlockScalar(bits, src);
}

/// In-place Walsh-Hadamard Transform of 32 elements (5-stage butterfly network).
///
/// WHT is its own inverse up to a scale factor of 32:
///   WHT(WHT(x)) = 32 * x
///
/// The transform decorrelates the input signal, making it more amenable to
/// scalar quantization (coefficients tend toward Gaussian distribution).
inline fn wht32(buf: *[32]f32) void {
    // 5 stages of butterfly operations: stride 1, 2, 4, 8, 16
    comptime var stride: usize = 1;
    inline while (stride <= 16) : (stride *= 2) {
        comptime var i: usize = 0;
        inline while (i < 32) : (i += stride * 2) {
            comptime var j: usize = 0;
            inline while (j < stride) : (j += 1) {
                const a = buf[i + j];
                const b = buf[i + j + stride];
                buf[i + j] = a + b;
                buf[i + j + stride] = a - b;
            }
        }
    }
}

// ── PlanarQuant: Givens 2D rotation ─────────────────────────────

/// Per-pair Givens angle step (π/16) and offset (≈ π/8) for `planar_angles`.
const planar_angle_step: f32 = 0.19634954;
const planar_angle_offset: f32 = 0.3927;

/// Fixed Givens rotation angles for 16 pairs in a 32-element block.
/// Deterministic (not random), same angles for all blocks.
/// Chosen to decorrelate adjacent coordinate pairs.
const planar_angles: [16]f32 = blk: {
    var a: [16]f32 = undefined;
    for (0..16) |i| {
        a[i] = @as(f32, @floatFromInt(i)) * planar_angle_step + planar_angle_offset; // spread across [0.39, 3.53]
    }
    break :blk a;
};

/// Apply forward Givens rotation to pairs of elements in buf[0..32].
/// Each pair (buf[2i], buf[2i+1]) is rotated by angle[i].
inline fn givensRotateForward(buf: *[32]f32) void {
    inline for (0..16) |i| {
        const c = @cos(planar_angles[i]);
        const s = @sin(planar_angles[i]);
        const x = buf[2 * i];
        const y = buf[2 * i + 1];
        buf[2 * i] = c * x - s * y;
        buf[2 * i + 1] = s * x + c * y;
    }
}

/// Apply inverse Givens rotation (negate angle).
inline fn givensRotateInverse(buf: *[32]f32) void {
    inline for (0..16) |i| {
        const c = @cos(planar_angles[i]);
        const s = @sin(planar_angles[i]);
        const x = buf[2 * i];
        const y = buf[2 * i + 1];
        buf[2 * i] = c * x + s * y;
        buf[2 * i + 1] = -s * x + c * y;
    }
}

// ── IsoQuant: Quaternion 4D rotation ────────────────────────────

/// Per-quartet rotation angle step (≈ π/8) and offset for `iso_quaternions`.
const iso_angle_step: f32 = 0.3927;
const iso_angle_offset: f32 = 0.5;

/// Fixed quaternion parameters for 8 quartets in a 32-element block.
/// Each quaternion (w, x, y, z) is unit-normalized.
const iso_quaternions: [8][4]f32 = blk: {
    var q: [8][4]f32 = undefined;
    for (0..8) |i| {
        const angle: f32 = @as(f32, @floatFromInt(i)) * iso_angle_step + iso_angle_offset;
        const half = angle * 0.5;
        const c = @cos(half);
        const s = @sin(half);
        // Rotate in the (x,y) plane: q = cos(θ/2) + sin(θ/2) * k
        q[i] = .{ c, 0, 0, s };
    }
    break :blk q;
};

/// Apply quaternion rotation (forward when `inverse` is false, conjugate when true)
/// to quartets buf[4i..4i+4].
inline fn quatRotate(comptime inverse: bool, buf: *[32]f32) void {
    inline for (0..8) |i| {
        const w = iso_quaternions[i][0];
        const qx = if (inverse) -iso_quaternions[i][1] else iso_quaternions[i][1];
        const qy = if (inverse) -iso_quaternions[i][2] else iso_quaternions[i][2];
        const qz = if (inverse) -iso_quaternions[i][3] else iso_quaternions[i][3];
        const vx = buf[4 * i];
        const vy = buf[4 * i + 1];
        const vz = buf[4 * i + 2];
        const vw_unused = buf[4 * i + 3];

        // q * v * conj(q) in Rodrigues form: with u the vector part of q and
        // v pure, v' = v + 2w(u x v) + 2 u x (u x v). Fourth element is an
        // independent scalar, passed through.
        const t0 = qy * vz - qz * vy;
        const t1 = qz * vx - qx * vz;
        const t2 = qx * vy - qy * vx;

        buf[4 * i] = vx + 2.0 * (w * t0 + qy * t2 - qz * t1);
        buf[4 * i + 1] = vy + 2.0 * (w * t1 + qz * t0 - qx * t2);
        buf[4 * i + 2] = vz + 2.0 * (w * t2 + qx * t1 - qy * t0);
        buf[4 * i + 3] = vw_unused; // pass through
    }
}

/// Apply forward quaternion rotation to quartets buf[4i..4i+4].
/// v' = q * v * conj(q) for each quartet.
inline fn quatRotateForward(buf: *[32]f32) void {
    quatRotate(false, buf);
}

/// Apply inverse quaternion rotation (conjugate quaternion).
inline fn quatRotateInverse(buf: *[32]f32) void {
    quatRotate(true, buf);
}

// ── RotorQuant: Clifford Cl(3,0) rotor rotation ─────────────────

/// RotorQuant block size: groups of 3 dimensions (Cl(3,0) vectors).
/// For a 32-element block: 10 groups of 3 + 2 remainder (scalar pass-through).
const rotor_group_size: usize = 3;
const rotor_groups_per_block: usize = turbo_block_size / rotor_group_size;

/// Per-group rotation angle step (≈ π/10) for decorrelating adjacent groups.
const rotor_angle_step: f32 = 0.314159;
/// Per-group rotation angle offset to avoid zero-angle at group 0.
const rotor_angle_offset: f32 = 0.5;

/// Fixed e12-plane rotor for each group. Format: [s, b12].
/// R = cos(θ/2) + sin(θ/2)·e12, so s² + b12² = 1.
const rotor_params: [rotor_groups_per_block][2]f32 = blk: {
    var r: [rotor_groups_per_block][2]f32 = undefined;
    for (0..rotor_groups_per_block) |i| {
        const angle: f32 = @as(f32, @floatFromInt(i)) * rotor_angle_step + rotor_angle_offset;
        const half = angle * 0.5;
        r[i] = .{ @cos(half), @sin(half) };
    }
    break :blk r;
};

/// Apply the forward rotor sandwich v' = RvR̃ to the first two components of
/// each group. The third component of the group is the scalar pass-through.
inline fn rotorForward(buf: *[32]f32) void {
    inline for (0..rotor_groups_per_block) |g| {
        const base = g * 3;
        if (base + 2 >= 32) break;
        const s = rotor_params[g][0];
        const b12 = rotor_params[g][1];
        const x = buf[base];
        const y = buf[base + 1];

        // Rotor sandwich RvR̃ in the e12 plane, R = s + b12·e12 with
        // s² + b12² = 1. With the Cl(3,0) convention e12·e3 = e3, the full
        // sandwich also multiplies the e3 component by s² - b12², which makes
        // it singular (the store and the dot path could not undo it), so the
        // e3 component of the group passes through and the group map is the
        // e12 rotation by twice the rotor angle: diagonal s² - b12²,
        // off-diagonal ∓2·s·b12.
        const diag = s * s - b12 * b12;
        const sb2 = 2.0 * s * b12;

        buf[base] = diag * x + sb2 * y;
        buf[base + 1] = -sb2 * x + diag * y;
    }
}

/// Apply inverse Cl(3,0) rotor: R̃vR.
inline fn rotorInverse(buf: *[32]f32) void {
    inline for (0..rotor_groups_per_block) |g| {
        const base = g * 3;
        if (base + 2 >= 32) break;
        // Inverse = conjugate rotor: negate the bivector component, which
        // transposes the e12 rotation block. The e3 component is untouched,
        // as in the forward pass.
        const s = rotor_params[g][0];
        const b12 = -rotor_params[g][1];
        const x = buf[base];
        const y = buf[base + 1];

        const diag = s * s - b12 * b12;
        const sb2 = 2.0 * s * b12;

        buf[base] = diag * x + sb2 * y;
        buf[base + 1] = -sb2 * x + diag * y;
    }
}

/// A block-rotation family that maps the unit sphere to itself and back
/// (Givens for PlanarQuant, quaternion for IsoQuant, Cl(3,0) rotor for
/// RotorQuant, WHT for TurboQuant). All four share one block format, so the
/// store, dot, and mul-accumulate paths are written once and parameterized
/// comptime on the rotation pair and optional `post_scale` (`1/sqrt(32)` for
/// unnormalized WHT).
const Rotation = struct {
    forward: *const fn (*[32]f32) callconv(.@"inline") void,
    inverse: *const fn (*[32]f32) callconv(.@"inline") void,
    post_scale: ?f32 = null,
};

const turbo_rotation: Rotation = .{
    .forward = wht32,
    .inverse = wht32,
    .post_scale = wht_inv_sqrt,
};
const givens_rotation: Rotation = .{
    .forward = givensRotateForward,
    .inverse = givensRotateInverse,
};
const quat_rotation: Rotation = .{
    .forward = quatRotateForward,
    .inverse = quatRotateInverse,
};
const rotor_rotation: Rotation = .{
    .forward = rotorForward,
    .inverse = rotorInverse,
};

/// Store for every `Rotation` family (including TurboQuant WHT): compute L2
/// norm, guard NaN/near-zero, normalize and forward-rotate, quantize to
/// Lloyd-Max centroids, and write [f16 norm][packed indices].
/// When `rot.post_scale` is set (linear unnormalized transform like WHT),
/// normalization folds into the post-transform SIMD scale.
fn rotorStore(comptime bits: u3, comptime rot: Rotation, dst: [*]u8, src: [*]const f32, n: usize) void {
    const bb = comptime turboBlockBytes(bits);
    const nb = @divCeil(n, turbo_block_size);

    for (0..nb) |blk| {
        const base = blk * turbo_block_size;
        const count = @min(turbo_block_size, n - base);
        var buf: [turbo_block_size]f32 = undefined;
        @memcpy(buf[0..count], src[base..][0..count]);
        @memset(buf[count..], 0);

        var norm_acc: V8 = @splat(@as(f32, 0.0));
        inline for (0..4) |qi| {
            const bv: V8 = buf[qi * 8 ..][0..8].*;
            norm_acc = @mulAdd(V8, bv, bv, norm_acc);
        }
        const norm = @sqrt(@reduce(.Add, norm_acc));
        const bp = dst + blk * bb;

        // A NaN norm fails `norm < absmax_epsilon`; 1.0 / NaN would then
        // normalize the block to NaN and nearestCentroid would return index 0
        // for every lane, silently collapsing it onto the first centroid.
        if (!std.math.isFinite(norm) or norm < absmax_epsilon) {
            @as(*align(1) u16, @ptrCast(bp)).* = @bitCast(@as(f16, 0));
            @memset(bp[2..bb], 0);
            continue;
        }

        if (rot.post_scale) |ps| {
            // Linear unnormalized transform: fold 1/norm into post-transform scale.
            // WHT(x/norm) * (1/sqrt(32)) == WHT(x) * (1 / (norm * sqrt(32)))
            rot.forward(&buf);
            const combined_scale: V8 = @splat(ps / norm);
            comptime var vi: usize = 0;
            inline while (vi + 8 <= turbo_block_size) : (vi += 8) {
                buf[vi..][0..8].* = @as(V8, buf[vi..][0..8].*) * combined_scale;
            }
        } else {
            const inv_norm = 1.0 / norm;
            for (0..turbo_block_size) |i| buf[i] *= inv_norm;
            rot.forward(&buf);
        }

        var indices: [turbo_block_size]u8 = undefined;
        for (0..turbo_block_size) |i| indices[i] = nearestCentroid(bits, buf[i]);
        @as(*align(1) u16, @ptrCast(bp)).* = @bitCast(@as(f16, @floatCast(norm)));
        packIndices(bits, bp[2..bb], &indices);
    }
}

/// dot(q, dequant(data)) without materializing the block: forward-rotate the
/// query block and dot it against the codebook values.
fn rotorDot(comptime bits: u3, comptime rot: Rotation, q_vec: [*]const f32, kv_data: [*]const u8, n: usize) f32 {
    const bb = comptime turboBlockBytes(bits);
    const nb = @divCeil(n, turbo_block_size);
    const data_bytes = comptime bb - 2;
    var sum: f32 = 0;

    for (0..nb) |blk| {
        const base = blk * turbo_block_size;
        const bp = kv_data + blk * bb;
        const norm: f32 = @floatCast(@as(f16, @bitCast(@as(*align(1) const u16, @ptrCast(bp)).*)));
        if (norm == 0) continue;

        var q_buf: [turbo_block_size]f32 = undefined;
        const count = @min(turbo_block_size, n - base);
        @memcpy(q_buf[0..count], q_vec[base..][0..count]);
        @memset(q_buf[count..], 0);
        rot.forward(&q_buf);

        const vals = unpackCodebookBlock(bits, bp[2..][0..data_bytes]);
        var acc0: V8 = @splat(@as(f32, 0.0));
        var acc1: V8 = @splat(@as(f32, 0.0));
        acc0 = @mulAdd(V8, @as(V8, q_buf[0..8].*), vals[0], acc0);
        acc1 = @mulAdd(V8, @as(V8, q_buf[8..16].*), vals[1], acc1);
        acc0 = @mulAdd(V8, @as(V8, q_buf[16..24].*), vals[2], acc0);
        acc1 = @mulAdd(V8, @as(V8, q_buf[24..32].*), vals[3], acc1);
        const block_dot = norm * @reduce(.Add, acc0 + acc1);
        sum += if (rot.post_scale) |ps| block_dot * ps else block_dot;
    }
    return sum;
}

/// acc[0..n] += weight * dequant(data), one block at a time.
fn rotorMulAccum(comptime bits: u3, comptime rot: Rotation, acc: [*]f32, weight: f32, kv_data: [*]const u8, n: usize) void {
    const bb = comptime turboBlockBytes(bits);
    const nb = @divCeil(n, turbo_block_size);
    const data_bytes = comptime bb - 2;

    for (0..nb) |blk| {
        const base = blk * turbo_block_size;
        const bp = kv_data + blk * bb;
        const norm: f32 = @floatCast(@as(f16, @bitCast(@as(*align(1) const u16, @ptrCast(bp)).*)));
        if (norm == 0) continue;

        const vals = unpackCodebookBlock(bits, bp[2..][0..data_bytes]);
        var buf: [turbo_block_size]f32 = undefined;
        inline for (0..4) |qi| buf[qi * 8 ..][0..8].* = vals[qi];
        rot.inverse(&buf);

        const scale = if (rot.post_scale) |ps| weight * norm * ps else weight * norm;
        const scale_v: V8 = @splat(scale);
        const count = @min(turbo_block_size, n - base);
        var si: usize = 0;
        while (si + 8 <= count) : (si += 8) {
            const bv: V8 = buf[si..][0..8].*;
            const cv: V8 = acc[base + si ..][0..8].*;
            acc[base + si ..][0..8].* = @mulAdd(V8, bv, scale_v, cv);
        }
        while (si < count) : (si += 1) {
            acc[base + si] = @mulAdd(f32, buf[si], scale, acc[base + si]);
        }
    }
}

/// Block-rotation descriptor for hoisted SDPA attention over rotation-quantized KV types.
const RotationSpec = struct {
    bits: u3,
    rot: Rotation,
};

/// Return the rotation spec for `kv_type`, or `null` for non-rotation formats.
fn rotationSpec(comptime kv_type: KvQuantType) ?RotationSpec {
    return switch (kv_type) {
        .turbo2 => .{ .bits = 2, .rot = turbo_rotation },
        .turbo3 => .{ .bits = 3, .rot = turbo_rotation },
        .turbo4 => .{ .bits = 4, .rot = turbo_rotation },
        .planar2 => .{ .bits = 2, .rot = givens_rotation },
        .planar3 => .{ .bits = 3, .rot = givens_rotation },
        .planar4 => .{ .bits = 4, .rot = givens_rotation },
        .iso2 => .{ .bits = 2, .rot = quat_rotation },
        .iso3 => .{ .bits = 3, .rot = quat_rotation },
        .iso4 => .{ .bits = 4, .rot = quat_rotation },
        .rotor2 => .{ .bits = 2, .rot = rotor_rotation },
        .rotor3 => .{ .bits = 3, .rot = rotor_rotation },
        .rotor4 => .{ .bits = 4, .rot = rotor_rotation },
        else => null,
    };
}

/// Comptime predicate: true when `kv_type` uses a linear 32-element block rotation
/// whose forward/inverse transforms can be hoisted outside the SDPA KV loop.
pub fn isComptimeRotationQuant(comptime kv_type: KvQuantType) bool {
    return comptime rotationSpec(kv_type) != null;
}

/// Buffer length (in f32 elements) required to hold zero-padded 32-element rotation
/// blocks covering `n` logical elements.
pub fn rotatedLen(n: usize) usize {
    return @divCeil(n, turbo_block_size) * turbo_block_size;
}

/// Forward-rotate query `q_vec[0..n]` block-by-block into `dst[0..rotatedLen(n)]`
/// (folding `rot.post_scale` when present) so SDPA can reuse the rotated query across
/// all KV positions.
pub fn rotateQueryBlocks(comptime kv_type: KvQuantType, dst: [*]f32, q_vec: [*]const f32, n: usize) void {
    const spec = comptime rotationSpec(kv_type).?;
    const nb = @divCeil(n, turbo_block_size);

    for (0..nb) |blk| {
        const base = blk * turbo_block_size;
        const count = @min(turbo_block_size, n - base);
        const block_dst: *[turbo_block_size]f32 = dst[base..][0..turbo_block_size];
        @memcpy(block_dst[0..count], q_vec[base..][0..count]);
        @memset(block_dst[count..], 0);
        spec.rot.forward(block_dst);
        if (spec.rot.post_scale) |ps| {
            const ps_v: V8 = @splat(ps);
            comptime var si: usize = 0;
            inline while (si + 8 <= turbo_block_size) : (si += 8) {
                block_dst[si..][0..8].* = @as(V8, block_dst[si..][0..8].*) * ps_v;
            }
        }
    }
}

/// Dot product of a pre-rotated query (`rotateQueryBlocks`) against rotation-quantized KV.
pub inline fn kvDotPrerotatedComptime(comptime kv_type: KvQuantType, q_rot: [*]const f32, kv_data: [*]const u8, n: usize) f32 {
    const spec = comptime rotationSpec(kv_type).?;
    const bb = comptime turboBlockBytes(spec.bits);
    const nb = @divCeil(n, turbo_block_size);
    const data_bytes = comptime bb - 2;
    var total_acc: V8 = @splat(@as(f32, 0.0));

    for (0..nb) |blk| {
        const base = blk * turbo_block_size;
        const bp = kv_data + blk * bb;
        const norm: f32 = @floatCast(@as(f16, @bitCast(@as(*align(1) const u16, @ptrCast(bp)).*)));
        if (norm == 0) continue;

        const vals = unpackCodebookBlock(spec.bits, bp[2..][0..data_bytes]);
        var acc0: V8 = @splat(@as(f32, 0.0));
        var acc1: V8 = @splat(@as(f32, 0.0));
        acc0 = @mulAdd(V8, @as(V8, q_rot[base..][0..8].*), vals[0], acc0);
        acc1 = @mulAdd(V8, @as(V8, q_rot[base + 8 ..][0..8].*), vals[1], acc1);
        acc0 = @mulAdd(V8, @as(V8, q_rot[base + 16 ..][0..8].*), vals[2], acc0);
        acc1 = @mulAdd(V8, @as(V8, q_rot[base + 24 ..][0..8].*), vals[3], acc1);
        total_acc = @mulAdd(V8, @as(V8, @splat(norm)), acc0 + acc1, total_acc);
    }
    return @reduce(.Add, total_acc);
}

/// Accumulate `weight * norm * codebook[idx]` into rotated-domain buffer
/// `acc_rot[0..rotatedLen(n)]`. Call `finalizeRotatedAccum` once after the KV loop
/// to apply the inverse rotation and `post_scale`.
pub inline fn kvMulAccumRotatedComptime(comptime kv_type: KvQuantType, acc_rot: [*]f32, weight: f32, kv_data: [*]const u8, n: usize) void {
    const spec = comptime rotationSpec(kv_type).?;
    const bb = comptime turboBlockBytes(spec.bits);
    const nb = @divCeil(n, turbo_block_size);
    const data_bytes = comptime bb - 2;

    for (0..nb) |blk| {
        const base = blk * turbo_block_size;
        const bp = kv_data + blk * bb;
        const norm: f32 = @floatCast(@as(f16, @bitCast(@as(*align(1) const u16, @ptrCast(bp)).*)));
        if (norm == 0) continue;

        const vals = unpackCodebookBlock(spec.bits, bp[2..][0..data_bytes]);
        const scale_v: V8 = @splat(weight * norm);
        inline for (0..4) |qi| {
            const off = base + qi * 8;
            const cv: V8 = acc_rot[off..][0..8].*;
            acc_rot[off..][0..8].* = @mulAdd(V8, vals[qi], scale_v, cv);
        }
    }
}

/// Inverse-rotate `acc_rot[0..rotatedLen(n)]` in-place, apply `post_scale` if present,
/// and write the first `n` logical elements to `dst[0..n]`.
pub fn finalizeRotatedAccum(comptime kv_type: KvQuantType, dst: [*]f32, acc_rot: [*]f32, n: usize) void {
    const spec = comptime rotationSpec(kv_type).?;
    const nb = @divCeil(n, turbo_block_size);

    for (0..nb) |blk| {
        const base = blk * turbo_block_size;
        const count = @min(turbo_block_size, n - base);
        const block_acc: *[turbo_block_size]f32 = acc_rot[base..][0..turbo_block_size];
        spec.rot.inverse(block_acc);
        if (spec.rot.post_scale) |ps| {
            const ps_v: V8 = @splat(ps);
            var si: usize = 0;
            while (si + 8 <= count) : (si += 8) {
                dst[base + si ..][0..8].* = @as(V8, block_acc[si..][0..8].*) * ps_v;
            }
            while (si < count) : (si += 1) {
                dst[base + si] = block_acc[si] * ps;
            }
        } else {
            @memcpy(dst[base..][0..count], block_acc[0..count]);
        }
    }
}

/// Quantization type for KV cache storage.
pub const KvQuantType = enum {
    f32,
    f16,
    q8_0,
    int8,
    fp8_e4m3,
    nvfp4,
    /// DeepSeek MLA: NVFP4 on the NoPE prefix, f16 on the last `ds_mla_rope_dim` elems.
    nvfp4_ds_mla,
    turbo2,
    turbo3,
    turbo4,
    planar2,
    planar3,
    planar4,
    iso2,
    iso3,
    iso4,
    rotor2,
    rotor3,
    rotor4,

    /// Returns the short display name for this KV quantization type (e.g. "TQ2", "F16").
    pub fn name(self: KvQuantType) []const u8 {
        return switch (self) {
            .f32 => "F32",
            .f16 => "F16",
            .q8_0 => "Q8_0",
            .int8 => "INT8",
            .fp8_e4m3 => "FP8",
            .nvfp4 => "NVFP4",
            .nvfp4_ds_mla => "NVFP4-MLA",
            .turbo2 => "TQ2",
            .turbo3 => "TQ3",
            .turbo4 => "TQ4",
            .planar2 => "PQ2",
            .planar3 => "PQ3",
            .planar4 => "PQ4",
            .iso2 => "IQ2",
            .iso3 => "IQ3",
            .iso4 => "IQ4",
            .rotor2 => "RQ2",
            .rotor3 => "RQ3",
            .rotor4 => "RQ4",
        };
    }

    /// Bits per element (approximate, includes scale overhead).
    pub fn bitsPerElement(self: KvQuantType) f32 {
        return switch (self) {
            .f32 => 32.0,
            .f16 => 16.0,
            .q8_0 => 8.5,
            .int8 => 9.0,
            .fp8_e4m3 => 8.0,
            .nvfp4 => 4.5,
            .nvfp4_ds_mla => nvfp4DsMlaBitsPerElement(),
            .turbo2, .planar2, .iso2, .rotor2 => 2.5,
            .turbo3, .planar3, .iso3, .rotor3 => 3.5,
            .turbo4, .planar4, .iso4, .rotor4 => 4.5,
        };
    }

    /// Returns true if this is a TurboQuant variant (turbo2/3/4).
    pub fn isTurbo(self: KvQuantType) bool {
        return self == .turbo2 or self == .turbo3 or self == .turbo4;
    }

    /// Returns true if this is a PlanarQuant variant (planar2/3/4).
    pub fn isPlanar(self: KvQuantType) bool {
        return self == .planar2 or self == .planar3 or self == .planar4;
    }

    /// Returns true if this is an IsoQuant variant (iso2/3/4).
    pub fn isIso(self: KvQuantType) bool {
        return self == .iso2 or self == .iso3 or self == .iso4;
    }

    /// Returns true if this is a RotorQuant variant (rotor2/3/4).
    pub fn isRotor(self: KvQuantType) bool {
        return self == .rotor2 or self == .rotor3 or self == .rotor4;
    }

    /// True when GPU SDPA has no kernel for this layout. Decode uses CPU kvDot/kvMulAccum.
    /// `nvfp4_ds_mla` packs NoPE NVFP4 + f16 RoPE; DS4 MLA already scores compressed
    /// positions on CPU, so uncompressed SDPA uses the same path (no GPU round-trip).
    pub fn cpuSdpaOnly(self: KvQuantType) bool {
        return self == .nvfp4_ds_mla;
    }

    /// CUDA/ROCm/Vulkan/WebGPU have no SDPA kernel for these layouts.
    /// Metal implements q8_0 GPU SDPA; DS4's default KV is q8_0, so discrete
    /// GPUs must use CPU SDPA or they panic on the generate path.
    /// f16 is the CLI default KV type, but only Metal (and WebGPU decode,
    /// which already special-cases it) dequantizes f16 in-kernel; CUDA,
    /// ROCm and Vulkan panic on it. int8, fp8_e4m3, nvfp4 and the
    /// planar/iso/rotor rotation layouts likewise have no discrete-GPU
    /// SDPA kernel on any backend, so they route to CPU SDPA here instead
    /// of reaching each backend's unsupported-type panic. Turbo{2,3,4} and
    /// f32 keep their GPU kernels.
    pub fn discreteGpuUsesCpuSdpa(self: KvQuantType) bool {
        return switch (self) {
            .f32, .turbo2, .turbo3, .turbo4 => false,
            else => true, // includes nvfp4_ds_mla (cpuSdpaOnly)
        };
    }

    /// Returns true if this is any rotation-based quantization method (Turbo, Planar, Iso, or Rotor).
    pub fn isRotationQuant(self: KvQuantType) bool {
        return self.isTurbo() or self.isPlanar() or self.isIso() or self.isRotor();
    }

    /// Returns the bit-width for rotation/turbo quant types (2, 3, or 4), 8 for Q8_0, 16 for F16, 0 for others.
    pub fn turboBits(self: KvQuantType) u32 {
        return switch (self) {
            .turbo2, .planar2, .iso2, .rotor2 => 2,
            .turbo3, .planar3, .iso3, .rotor3 => 3,
            .turbo4, .planar4, .iso4, .rotor4 => 4,
            .q8_0 => 8,
            // Not a block format: element addressable, two bytes each. The
            // GPU SDPA kernels read this as a width tag, not a block size.
            .f16 => 16,
            else => 0,
        };
    }

    /// Return the byte size per 32-element block, or 0 for non-block types.
    /// Covers turbo variants and Q8_0 (34 bytes = f16 scale + 32 × i8).
    pub fn turboBlockByteSize(self: KvQuantType) u32 {
        return switch (self) {
            .turbo2, .planar2, .iso2, .rotor2 => @intCast(turbo2_block_bytes),
            .turbo3, .planar3, .iso3, .rotor3 => @intCast(turbo3_block_bytes),
            .turbo4, .planar4, .iso4, .rotor4 => @intCast(turbo4_block_bytes),
            .q8_0 => @intCast(q8_0_block_bytes),
            else => 0,
        };
    }

    /// Parse from CLI string (case-insensitive).
    pub fn fromString(s: []const u8) ?KvQuantType {
        const eql = std.ascii.eqlIgnoreCase;
        if (eql(s, "f32")) return .f32;
        if (eql(s, "f16")) return .f16;
        if (eql(s, "q8_0") or eql(s, "q8")) return .q8_0;
        if (eql(s, "int8") or eql(s, "i8")) return .int8;
        if (eql(s, "fp8") or eql(s, "fp8_e4m3")) return .fp8_e4m3;
        if (eql(s, "nvfp4") or eql(s, "fp4")) return .nvfp4;
        if (eql(s, "nvfp4_ds_mla") or eql(s, "nvfp4-mla")) return .nvfp4_ds_mla;
        if (eql(s, "turbo2") or eql(s, "tq2")) return .turbo2;
        if (eql(s, "turbo3") or eql(s, "tq3")) return .turbo3;
        if (eql(s, "turbo4") or eql(s, "tq4")) return .turbo4;
        if (eql(s, "planar2") or eql(s, "pq2")) return .planar2;
        if (eql(s, "planar3") or eql(s, "pq3")) return .planar3;
        if (eql(s, "planar4") or eql(s, "pq4")) return .planar4;
        if (eql(s, "iso2") or eql(s, "iq2")) return .iso2;
        if (eql(s, "iso3") or eql(s, "iq3")) return .iso3;
        if (eql(s, "iso4") or eql(s, "iq4")) return .iso4;
        if (eql(s, "rotor2") or eql(s, "rq2")) return .rotor2;
        if (eql(s, "rotor3") or eql(s, "rq3")) return .rotor3;
        if (eql(s, "rotor4") or eql(s, "rq4")) return .rotor4;
        return null;
    }
};

// ── Allocation sizing ────────────────────────────────────────────

/// Compute byte storage needed for `n` logical f32 elements.
pub fn kvSliceBytes(kv_type: KvQuantType, n: usize) usize {
    return switch (kv_type) {
        .f32 => n *| 4,
        .f16 => n *| 2,
        .q8_0 => blk: {
            const nb = (n +| (block_size - 1)) / block_size;
            break :blk nb *| q8_0_block_bytes;
        },
        .int8 => blk: {
            const nb = (n +| (block_size - 1)) / block_size;
            break :blk nb *| int8_block_bytes;
        },
        .fp8_e4m3 => n,
        .nvfp4 => blk: {
            const nb = (n +| (nvfp4_block - 1)) / nvfp4_block;
            break :blk nb *| nvfp4_block_bytes;
        },
        .nvfp4_ds_mla => nvfp4DsMlaSliceBytes(n),
        .turbo2, .planar2, .iso2, .rotor2 => blk: {
            const nb = (n +| (turbo_block_size - 1)) / turbo_block_size;
            break :blk nb *| turbo2_block_bytes;
        },
        .turbo3, .planar3, .iso3, .rotor3 => blk: {
            const nb = (n +| (turbo_block_size - 1)) / turbo_block_size;
            break :blk nb *| turbo3_block_bytes;
        },
        .turbo4, .planar4, .iso4, .rotor4 => blk: {
            const nb = (n +| (turbo_block_size - 1)) / turbo_block_size;
            break :blk nb *| turbo4_block_bytes;
        },
    };
}

/// Byte offset for element index `i` (start of the block containing element `i`).
/// For element-wise formats (f32, f16, fp8), this is the exact byte offset.
/// For block formats, this is the start of the containing block.
/// Not forced inline: the switch is large, so the compiler decides.
pub fn kvByteOffset(kv_type: KvQuantType, i: usize) usize {
    return switch (kv_type) {
        .f32 => i *| 4,
        .f16 => i *| 2,
        .q8_0 => i / block_size *| q8_0_block_bytes,
        .int8 => i / block_size *| int8_block_bytes,
        .fp8_e4m3 => i,
        .nvfp4 => i / nvfp4_block *| nvfp4_block_bytes,
        .nvfp4_ds_mla => nvfp4DsMlaByteOffset(i),
        .turbo2, .planar2, .iso2, .rotor2 => i / turbo_block_size *| turbo2_block_bytes,
        .turbo3, .planar3, .iso3, .rotor3 => i / turbo_block_size *| turbo3_block_bytes,
        .turbo4, .planar4, .iso4, .rotor4 => i / turbo_block_size *| turbo4_block_bytes,
    };
}

/// Whether a cache of this type can be re-based at element `i`, i.e. whether
/// `kvByteOffset(kv_type, i)` names the exact start of element `i` rather
/// than the start of the block containing it.
///
/// Windowed attention hands the backend a shifted cache base so the fused
/// kernel runs over the window instead of the whole sequence. A packed type
/// holds several elements per block and cannot be cut mid-block: the shifted
/// base would silently point at the block's first element, shifting every
/// position in the window.
pub fn kvSliceable(kv_type: KvQuantType, i: usize) bool {
    return switch (kv_type) {
        // Element-addressable: any offset is exact.
        .f32, .f16, .fp8_e4m3 => true,
        .q8_0, .int8 => i % block_size == 0,
        .nvfp4 => i % nvfp4_block == 0,
        // Two interleaved planes with their own strides; a shifted base does
        // not describe it.
        .nvfp4_ds_mla => false,
        .turbo2, .planar2, .iso2, .rotor2, .turbo3, .planar3, .iso3, .rotor3, .turbo4, .planar4, .iso4, .rotor4 => i % turbo_block_size == 0,
    };
}

fn nvfp4SliceBytes(n: usize) usize {
    const nb = (n +| (nvfp4_block - 1)) / nvfp4_block;
    return nb *| nvfp4_block_bytes;
}

fn nvfp4DsMlaRecordBytes() usize {
    return nvfp4SliceBytes(ds_mla_nope_dim) +| ds_mla_rope_dim *| f16_elem_bytes;
}

fn nvfp4DsMlaBitsPerElement() f32 {
    return @as(f32, @floatFromInt(nvfp4DsMlaRecordBytes() * 8)) / @as(f32, @floatFromInt(ds_mla_latent_dim));
}

/// Packed size of `rem` leading elements of a 512-d MLA record.
fn nvfp4DsMlaPrefixBytes(rem: usize) usize {
    if (rem <= ds_mla_nope_dim) return nvfp4SliceBytes(rem);
    const tail = (rem - ds_mla_nope_dim) *| f16_elem_bytes;
    return nvfp4SliceBytes(ds_mla_nope_dim) +| tail;
}

fn nvfp4DsMlaSliceBytes(n: usize) usize {
    const full = n / ds_mla_latent_dim;
    const rem = n % ds_mla_latent_dim;
    const rec_bytes = nvfp4DsMlaRecordBytes();
    const head = full *| rec_bytes;
    const tail = nvfp4DsMlaPrefixBytes(rem);
    return head +| tail;
}

fn nvfp4DsMlaByteOffset(i: usize) usize {
    const full = i / ds_mla_latent_dim;
    const rem = i % ds_mla_latent_dim;
    const rec = nvfp4DsMlaRecordBytes();
    const head = full *| rec;
    if (rem < ds_mla_nope_dim) {
        const off = rem / nvfp4_block *| nvfp4_block_bytes;
        return head +| off;
    }
    const nope_bytes = nvfp4SliceBytes(ds_mla_nope_dim);
    const tail = (rem - ds_mla_nope_dim) *| f16_elem_bytes;
    const without_tail = head +| nope_bytes;
    return without_tail +| tail;
}

// ── Store (quantize f32 → format) ────────────────────────────────

/// Quantize `n` f32 values from `src` and write to `dst` in the given format.
pub fn kvStore(dst: [*]u8, src: [*]const f32, n: usize, kv_type: KvQuantType) void {
    switch (kv_type) {
        .f32 => storeF32(dst, src, n),
        .f16 => storeF16(dst, src, n),
        .q8_0 => storeQ8_0(dst, src, n),
        .int8 => storeInt8(dst, src, n),
        .fp8_e4m3 => storeFp8(dst, src, n),
        .nvfp4 => storeNvfp4(dst, src, n),
        .nvfp4_ds_mla => storeNvfp4DsMla(dst, src, n),
        .turbo2 => rotorStore(2, turbo_rotation, dst, src, n),
        .turbo3 => rotorStore(3, turbo_rotation, dst, src, n),
        .turbo4 => rotorStore(4, turbo_rotation, dst, src, n),
        .planar2 => rotorStore(2, givens_rotation, dst, src, n),
        .planar3 => rotorStore(3, givens_rotation, dst, src, n),
        .planar4 => rotorStore(4, givens_rotation, dst, src, n),
        .iso2 => rotorStore(2, quat_rotation, dst, src, n),
        .iso3 => rotorStore(3, quat_rotation, dst, src, n),
        .iso4 => rotorStore(4, quat_rotation, dst, src, n),
        .rotor2 => rotorStore(2, rotor_rotation, dst, src, n),
        .rotor3 => rotorStore(3, rotor_rotation, dst, src, n),
        .rotor4 => rotorStore(4, rotor_rotation, dst, src, n),
    }
}

fn storeF32(dst: [*]u8, src: [*]const f32, n: usize) void {
    @memcpy(dst[0 .. n * 4], @as([*]const u8, @ptrCast(src))[0 .. n * 4]);
}

fn storeF16(dst: [*]u8, src: [*]const f32, n: usize) void {
    const out: [*]u16 = @ptrCast(@alignCast(dst));
    var i: usize = 0;
    while (i + 8 <= n) : (i += 8) {
        const v: V8 = src[i..][0..8].*;
        out[i..][0..8].* = @bitCast(@as(@Vector(8, f16), @floatCast(v)));
    }
    while (i < n) : (i += 1) {
        out[i] = @bitCast(@as(f16, @floatCast(src[i])));
    }
}

fn storeQ8_0(dst: [*]u8, src: [*]const f32, n: usize) void {
    const nb = @divCeil(n, block_size);
    for (0..nb) |b| {
        const base = b * block_size;
        const count = @min(block_size, n - base);
        const amax = absMaxF32(src + base, count);
        const scale: f16 = if (amax > 0) @floatCast(amax / int8_max) else 0;
        const inv_scale: f32 = if (amax > 0) int8_max / amax else 0;
        // Write scale (f16)
        const bp = dst + b * q8_0_block_bytes;
        @as(*align(1) u16, @ptrCast(bp)).* = @bitCast(scale);
        // Write quantized values (8-wide ILP; each clamp/round is independent)
        var i: usize = 0;
        while (i + 8 <= count) : (i += 8) {
            inline for (0..8) |j| {
                const v = src[base + i + j] * inv_scale;
                bp[q8_0_scale_bytes + i + j] = @bitCast(@as(i8, @intFromFloat(std.math.clamp(@round(v), int8_min, int8_max))));
            }
        }
        while (i < count) : (i += 1) {
            const v = src[base + i] * inv_scale;
            bp[q8_0_scale_bytes + i] = @bitCast(@as(i8, @intFromFloat(std.math.clamp(@round(v), int8_min, int8_max))));
        }
        // Zero-pad remainder
        @memset(bp[q8_0_scale_bytes + count ..][0 .. block_size - count], 0);
    }
}

fn storeInt8(dst: [*]u8, src: [*]const f32, n: usize) void {
    const nb = @divCeil(n, block_size);
    for (0..nb) |b| {
        const base = b * block_size;
        const count = @min(block_size, n - base);
        const amax = absMaxF32(src + base, count);
        const scale: f32 = if (amax > 0) amax / int8_max else 0;
        const inv_scale: f32 = if (amax > 0) int8_max / amax else 0;
        // Write scale (f32)
        const bp = dst + b * int8_block_bytes;
        @as(*align(1) f32, @ptrCast(bp)).* = scale;
        // Write quantized values (8-wide ILP)
        var i: usize = 0;
        while (i + 8 <= count) : (i += 8) {
            inline for (0..8) |j| {
                const v = src[base + i + j] * inv_scale;
                bp[int8_scale_bytes + i + j] = @bitCast(@as(i8, @intFromFloat(std.math.clamp(@round(v), int8_min, int8_max))));
            }
        }
        while (i < count) : (i += 1) {
            const v = src[base + i] * inv_scale;
            bp[int8_scale_bytes + i] = @bitCast(@as(i8, @intFromFloat(std.math.clamp(@round(v), int8_min, int8_max))));
        }
        @memset(bp[int8_scale_bytes + count ..][0 .. block_size - count], 0);
    }
}

fn storeFp8(dst: [*]u8, src: [*]const f32, n: usize) void {
    // Unroll 8-wide for instruction-level parallelism, each f32ToFp8E4M3 is
    // independent, so the CPU can pipeline 8 conversions simultaneously.
    var i: usize = 0;
    while (i + 8 <= n) : (i += 8) {
        inline for (0..8) |j| {
            dst[i + j] = f32ToFp8E4M3(src[i + j]);
        }
    }
    while (i < n) : (i += 1) {
        dst[i] = f32ToFp8E4M3(src[i]);
    }
}

fn storeNvfp4(dst: [*]u8, src: [*]const f32, n: usize) void {
    const nb = @divCeil(n, nvfp4_block);
    for (0..nb) |b| {
        const base = b * nvfp4_block;
        const count = @min(nvfp4_block, n - base);
        const amax = absMaxF32(src + base, count);
        // Compute FP8 E4M3 scale: scale = amax / e2m1_max
        const scale_f32: f32 = if (amax > 0) amax / e2m1_max else 0;
        const scale_fp8 = f32ToFp8E4M3(scale_f32);
        const inv_scale: f32 = if (amax > 0) e2m1_max / amax else 0;

        const bp = dst + b * nvfp4_block_bytes;
        bp[0] = scale_fp8; // FP8 scale
        // Pack pairs of E2M1 nibbles
        for (0..8) |pair| {
            const idx0 = pair * 2;
            const idx1 = idx0 + 1;
            const v0: f32 = if (idx0 < count) src[base + idx0] * inv_scale else 0;
            const v1: f32 = if (idx1 < count) src[base + idx1] * inv_scale else 0;
            const n0 = f32ToE2M1(v0);
            const n1 = f32ToE2M1(v1);
            bp[1 + pair] = n0 | (n1 << 4);
        }
    }
}

fn storeNvfp4DsMla(dst: [*]u8, src: [*]const f32, n: usize) void {
    var elem: usize = 0;
    var boff: usize = 0;
    while (elem < n) {
        const chunk = @min(ds_mla_latent_dim, n - elem);
        const nope = @min(chunk, ds_mla_nope_dim);
        const rope = chunk - nope;
        storeNvfp4(dst + boff, src + elem, nope);
        boff += nvfp4SliceBytes(nope);
        if (rope > 0) {
            storeF16(dst + boff, src + elem + nope, rope);
            boff += rope * f16_elem_bytes;
        }
        elem += chunk;
    }
}

// ── Dot product (query · quantized_kv) ───────────────────────────

/// Compute dot product between f32 query vector and quantized KV vector.
pub fn kvDot(q_vec: [*]const f32, kv_data: [*]const u8, n: usize, kv_type: KvQuantType) f32 {
    return switch (kv_type) {
        inline else => |kt| kvDotComptime(kt, q_vec, kv_data, n),
    };
}

/// Comptime-specialized dot product between f32 query vector and quantized KV vector.
/// Allows callers to hoist the `kv_type` switch outside sequence-length loops.
pub inline fn kvDotComptime(comptime kv_type: KvQuantType, q_vec: [*]const f32, kv_data: [*]const u8, n: usize) f32 {
    return switch (kv_type) {
        .f32 => dotF32(q_vec, kv_data, n),
        .f16 => dotF16(q_vec, kv_data, n),
        .q8_0 => dotQ8_0(q_vec, kv_data, n),
        .int8 => dotInt8(q_vec, kv_data, n),
        .fp8_e4m3 => dotFp8(q_vec, kv_data, n),
        .nvfp4 => dotNvfp4(q_vec, kv_data, n),
        .nvfp4_ds_mla => dotNvfp4DsMla(q_vec, kv_data, n),
        .turbo2 => rotorDot(2, turbo_rotation, q_vec, kv_data, n),
        .turbo3 => rotorDot(3, turbo_rotation, q_vec, kv_data, n),
        .turbo4 => rotorDot(4, turbo_rotation, q_vec, kv_data, n),
        .planar2 => rotorDot(2, givens_rotation, q_vec, kv_data, n),
        .planar3 => rotorDot(3, givens_rotation, q_vec, kv_data, n),
        .planar4 => rotorDot(4, givens_rotation, q_vec, kv_data, n),
        .iso2 => rotorDot(2, quat_rotation, q_vec, kv_data, n),
        .iso3 => rotorDot(3, quat_rotation, q_vec, kv_data, n),
        .iso4 => rotorDot(4, quat_rotation, q_vec, kv_data, n),
        .rotor2 => rotorDot(2, rotor_rotation, q_vec, kv_data, n),
        .rotor3 => rotorDot(3, rotor_rotation, q_vec, kv_data, n),
        .rotor4 => rotorDot(4, rotor_rotation, q_vec, kv_data, n),
    };
}

fn dotF32(q_vec: [*]const f32, kv_data: [*]const u8, n: usize) f32 {
    const kv: [*]const f32 = @ptrCast(@alignCast(kv_data));

    var acc0: V8 = @splat(0.0);
    var acc1: V8 = @splat(0.0);
    var i: usize = 0;
    while (i + 16 <= n) : (i += 16) {
        acc0 = @mulAdd(V8, @as(V8, q_vec[i..][0..8].*), @as(V8, kv[i..][0..8].*), acc0);
        acc1 = @mulAdd(V8, @as(V8, q_vec[i + 8 ..][0..8].*), @as(V8, kv[i + 8 ..][0..8].*), acc1);
    }
    while (i + 8 <= n) : (i += 8) {
        acc0 = @mulAdd(V8, @as(V8, q_vec[i..][0..8].*), @as(V8, kv[i..][0..8].*), acc0);
    }
    var sum: f32 = @reduce(.Add, acc0 + acc1);
    while (i < n) : (i += 1) sum = @mulAdd(f32, q_vec[i], kv[i], sum);
    return sum;
}

fn dotF16(q_vec: [*]const f32, kv_data: [*]const u8, n: usize) f32 {
    const kv: [*]const u16 = @ptrCast(@alignCast(kv_data));

    var acc0: V8 = @splat(0.0);
    var acc1: V8 = @splat(0.0);
    var i: usize = 0;
    while (i + 16 <= n) : (i += 16) {
        const kv0: V8 = @floatCast(@as(@Vector(8, f16), @bitCast(kv[i..][0..8].*)));
        const kv1: V8 = @floatCast(@as(@Vector(8, f16), @bitCast(kv[i + 8 ..][0..8].*)));
        acc0 = @mulAdd(V8, @as(V8, q_vec[i..][0..8].*), kv0, acc0);
        acc1 = @mulAdd(V8, @as(V8, q_vec[i + 8 ..][0..8].*), kv1, acc1);
    }
    while (i + 8 <= n) : (i += 8) {
        const kv_v: V8 = @floatCast(@as(@Vector(8, f16), @bitCast(kv[i..][0..8].*)));
        acc0 = @mulAdd(V8, @as(V8, q_vec[i..][0..8].*), kv_v, acc0);
    }
    var sum: f32 = @reduce(.Add, acc0 + acc1);
    while (i < n) : (i += 1) {
        sum = @mulAdd(f32, q_vec[i], @as(f32, @floatCast(@as(f16, @bitCast(kv[i])))), sum);
    }
    return sum;
}

fn dotQ8_0(q_vec: [*]const f32, kv_data: [*]const u8, n: usize) f32 {
    const nb = @divCeil(n, block_size);
    var total_acc: V8 = @splat(0.0);
    var tail_sum: f32 = 0;
    for (0..nb) |b| {
        const bp = kv_data + b * q8_0_block_bytes;
        const scale: f32 = @floatCast(@as(f16, @bitCast(@as(*align(1) const u16, @ptrCast(bp)).*)));
        const scale_v: V8 = @splat(scale);
        const base = b * block_size;
        const count = @min(block_size, n - base);
        var acc: V8 = @splat(0.0);
        var i: usize = 0;
        while (i + 8 <= count) : (i += 8) {
            const qv: V8 = q_vec[base + i ..][0..8].*;
            // Vector i8→f32 conversion (vpmovsxbd + vcvtdq2ps / sxtl + scvtf)
            const val_v: V8 = @floatFromInt(@as(@Vector(8, i8), @bitCast((bp + q8_0_scale_bytes + i)[0..8].*)));
            acc = @mulAdd(V8, qv, val_v, acc);
        }
        total_acc = @mulAdd(V8, scale_v, acc, total_acc);
        if (i < count) {
            var block_tail: f32 = 0;
            while (i < count) : (i += 1) {
                const val: f32 = @floatFromInt(@as(i8, @bitCast(bp[q8_0_scale_bytes + i])));
                block_tail = @mulAdd(f32, q_vec[base + i], val, block_tail);
            }
            tail_sum = @mulAdd(f32, scale, block_tail, tail_sum);
        }
    }
    return @reduce(.Add, total_acc) + tail_sum;
}

fn dotInt8(q_vec: [*]const f32, kv_data: [*]const u8, n: usize) f32 {
    const nb = @divCeil(n, block_size);
    var total_acc: V8 = @splat(0.0);
    var tail_sum: f32 = 0;
    for (0..nb) |b| {
        const bp = kv_data + b * int8_block_bytes;
        const scale: f32 = @as(*align(1) const f32, @ptrCast(bp)).*;
        const scale_v: V8 = @splat(scale);
        const base = b * block_size;
        const count = @min(block_size, n - base);
        var acc: V8 = @splat(0.0);
        var i: usize = 0;
        while (i + 8 <= count) : (i += 8) {
            const qv: V8 = q_vec[base + i ..][0..8].*;
            // Vector i8→f32 conversion (vpmovsxbd + vcvtdq2ps / sxtl + scvtf)
            const val_v: V8 = @floatFromInt(@as(@Vector(8, i8), @bitCast((bp + int8_scale_bytes + i)[0..8].*)));
            acc = @mulAdd(V8, qv, val_v, acc);
        }
        total_acc = @mulAdd(V8, scale_v, acc, total_acc);
        if (i < count) {
            var block_tail: f32 = 0;
            while (i < count) : (i += 1) {
                const val: f32 = @floatFromInt(@as(i8, @bitCast(bp[int8_scale_bytes + i])));
                block_tail = @mulAdd(f32, q_vec[base + i], val, block_tail);
            }
            tail_sum = @mulAdd(f32, scale, block_tail, tail_sum);
        }
    }
    return @reduce(.Add, total_acc) + tail_sum;
}

fn dotFp8(q_vec: [*]const f32, kv_data: [*]const u8, n: usize) f32 {
    var acc: V8 = @splat(0.0);
    var i: usize = 0;
    while (i + 8 <= n) : (i += 8) {
        const qv: V8 = q_vec[i..][0..8].*;
        var kv_v: V8 = undefined;
        inline for (0..8) |j| {
            kv_v[j] = quant.fp8e4m3ToF32(kv_data[i + j]);
        }
        acc = @mulAdd(V8, qv, kv_v, acc);
    }
    var sum: f32 = @reduce(.Add, acc);
    while (i < n) : (i += 1) {
        sum = @mulAdd(f32, q_vec[i], quant.fp8e4m3ToF32(kv_data[i]), sum);
    }
    return sum;
}

fn dotNvfp4(q_vec: [*]const f32, kv_data: [*]const u8, n: usize) f32 {
    const nb = @divCeil(n, nvfp4_block);
    var sum: f32 = 0;
    for (0..nb) |b| {
        const bp = kv_data + b * nvfp4_block_bytes;
        const scale: f32 = quant.fp8e4m3ToF32(bp[0]);
        const base = b * nvfp4_block;
        const count = @min(nvfp4_block, n - base);
        // Pre-unpack all 16 nibbles into f32 (branch-free)
        var vals: [nvfp4_block]f32 = undefined;
        inline for (0..8) |pair| {
            const byte = bp[1 + pair];
            vals[pair * 2] = quant.mxfp4Lookup(byte & 0x0F);
            vals[pair * 2 + 1] = quant.mxfp4Lookup(byte >> 4);
        }
        // SIMD dot product (2 iterations for 16 elements)
        var acc: V8 = @splat(0.0);
        var i: usize = 0;
        while (i + 8 <= count) : (i += 8) {
            const qv: V8 = q_vec[base + i ..][0..8].*;
            const vv: V8 = vals[i..][0..8].*;
            acc = @mulAdd(V8, qv, vv, acc);
        }
        var block_sum: f32 = @reduce(.Add, acc);
        while (i < count) : (i += 1) {
            block_sum = @mulAdd(f32, q_vec[base + i], vals[i], block_sum);
        }
        sum = @mulAdd(f32, scale, block_sum, sum);
    }
    return sum;
}

fn dotNvfp4DsMla(q_vec: [*]const f32, kv_data: [*]const u8, n: usize) f32 {
    var elem: usize = 0;
    var boff: usize = 0;
    var sum: f32 = 0;
    while (elem < n) {
        const chunk = @min(ds_mla_latent_dim, n - elem);
        const nope = @min(chunk, ds_mla_nope_dim);
        const rope = chunk - nope;
        sum += dotNvfp4(q_vec + elem, kv_data + boff, nope);
        boff += nvfp4SliceBytes(nope);
        if (rope > 0) {
            sum += dotF16(q_vec + elem + nope, kv_data + boff, rope);
            boff += rope * f16_elem_bytes;
        }
        elem += chunk;
    }
    return sum;
}

// ── Weighted accumulation (acc += weight * dequant(kv)) ──────────

/// Dequantize kv_data and write weight * dequant(v) directly to out (no read of out).
/// Used as a first-slot optimization to avoid memset + mulAccum for the first V position.
pub fn kvScaledCopy(out: [*]f32, weight: f32, kv_data: [*]const u8, n: usize, kv_type: KvQuantType) void {
    switch (kv_type) {
        .q8_0 => scaledCopyQ8_0(out, weight, kv_data, n),
        // Fallback for other types: zero + mulAccum
        else => {
            @memset(out[0..n], 0.0);
            kvMulAccum(out, weight, kv_data, n, kv_type);
        },
    }
}

/// Q8_0 scaled copy: out[i] = weight * scale * i8_val (no read of out).
fn scaledCopyQ8_0(out: [*]f32, weight: f32, kv_data: [*]const u8, n: usize) void {
    const nb = @divCeil(n, block_size);
    for (0..nb) |b| {
        const bp = kv_data + b * q8_0_block_bytes;
        const scale: f32 = @floatCast(@as(f16, @bitCast(@as(*align(1) const u16, @ptrCast(bp)).*)));
        const ws_v: V8 = @splat(weight * scale);
        const base = b * block_size;
        const count = @min(block_size, n - base);
        var i: usize = 0;
        while (i + 8 <= count) : (i += 8) {
            const val_v: V8 = @floatFromInt(@as(@Vector(8, i8), @bitCast((bp + q8_0_scale_bytes + i)[0..8].*)));
            out[base + i ..][0..8].* = ws_v * val_v;
        }
        const ws = weight * scale;
        while (i < count) : (i += 1) {
            out[base + i] = ws * @as(f32, @floatFromInt(@as(i8, @bitCast(bp[q8_0_scale_bytes + i]))));
        }
    }
}

/// Accumulate: acc[0..n] += weight * dequant(kv_data[0..n]).
pub fn kvMulAccum(acc: [*]f32, weight: f32, kv_data: [*]const u8, n: usize, kv_type: KvQuantType) void {
    switch (kv_type) {
        inline else => |vt| kvMulAccumComptime(vt, acc, weight, kv_data, n),
    }
}

/// Comptime-specialized weighted accumulation: acc[0..n] += weight * dequant(kv_data[0..n]).
/// Allows callers to hoist the `kv_type` switch outside sequence-length loops.
pub inline fn kvMulAccumComptime(comptime kv_type: KvQuantType, acc: [*]f32, weight: f32, kv_data: [*]const u8, n: usize) void {
    switch (kv_type) {
        .f32 => mulAccF32(acc, weight, kv_data, n),
        .f16 => mulAccF16(acc, weight, kv_data, n),
        .q8_0 => mulAccInt8Block(f16, q8_0_block_bytes, q8_0_scale_bytes, acc, weight, kv_data, n),
        .int8 => mulAccInt8Block(f32, int8_block_bytes, int8_scale_bytes, acc, weight, kv_data, n),
        .fp8_e4m3 => mulAccFp8(acc, weight, kv_data, n),
        .nvfp4 => mulAccNvfp4(acc, weight, kv_data, n),
        .nvfp4_ds_mla => mulAccNvfp4DsMla(acc, weight, kv_data, n),
        .turbo2 => rotorMulAccum(2, turbo_rotation, acc, weight, kv_data, n),
        .turbo3 => rotorMulAccum(3, turbo_rotation, acc, weight, kv_data, n),
        .turbo4 => rotorMulAccum(4, turbo_rotation, acc, weight, kv_data, n),
        .planar2 => rotorMulAccum(2, givens_rotation, acc, weight, kv_data, n),
        .planar3 => rotorMulAccum(3, givens_rotation, acc, weight, kv_data, n),
        .planar4 => rotorMulAccum(4, givens_rotation, acc, weight, kv_data, n),
        .iso2 => rotorMulAccum(2, quat_rotation, acc, weight, kv_data, n),
        .iso3 => rotorMulAccum(3, quat_rotation, acc, weight, kv_data, n),
        .iso4 => rotorMulAccum(4, quat_rotation, acc, weight, kv_data, n),
        .rotor2 => rotorMulAccum(2, rotor_rotation, acc, weight, kv_data, n),
        .rotor3 => rotorMulAccum(3, rotor_rotation, acc, weight, kv_data, n),
        .rotor4 => rotorMulAccum(4, rotor_rotation, acc, weight, kv_data, n),
    }
}

fn mulAccF32(acc: [*]f32, weight: f32, kv_data: [*]const u8, n: usize) void {
    const kv: [*]const f32 = @ptrCast(@alignCast(kv_data));

    const wv: V8 = @splat(weight);
    var i: usize = 0;
    while (i + 8 <= n) : (i += 8) {
        const cur: V8 = acc[i..][0..8].*;
        const kv_v: V8 = kv[i..][0..8].*;
        acc[i..][0..8].* = @mulAdd(V8, wv, kv_v, cur);
    }
    while (i < n) : (i += 1) acc[i] = @mulAdd(f32, weight, kv[i], acc[i]);
}

fn mulAccF16(acc: [*]f32, weight: f32, kv_data: [*]const u8, n: usize) void {
    const kv: [*]const u16 = @ptrCast(@alignCast(kv_data));

    const wv: V8 = @splat(weight);
    var i: usize = 0;
    while (i + 8 <= n) : (i += 8) {
        const cur: V8 = acc[i..][0..8].*;
        // Vector f16→f32 conversion (uses hardware SIMD: vcvtph2ps / fcvtl)
        const kv_v: V8 = @floatCast(@as(@Vector(8, f16), @bitCast(kv[i..][0..8].*)));
        acc[i..][0..8].* = @mulAdd(V8, wv, kv_v, cur);
    }
    while (i < n) : (i += 1) {
        acc[i] = @mulAdd(f32, weight, @as(f32, @floatCast(@as(f16, @bitCast(kv[i])))), acc[i]);
    }
}

fn mulAccInt8Block(comptime ScaleT: type, comptime block_bytes: usize, comptime scale_bytes: usize, acc: [*]f32, weight: f32, kv_data: [*]const u8, n: usize) void {
    const nb = @divCeil(n, block_size);
    for (0..nb) |b| {
        const bp = kv_data + b * block_bytes;
        const scale: f32 = if (ScaleT == f16)
            @floatCast(@as(f16, @bitCast(@as(*align(1) const u16, @ptrCast(bp)).*)))
        else
            @as(*align(1) const f32, @ptrCast(bp)).*;
        const ws_v: V8 = @splat(weight * scale);
        const base = b * block_size;
        const count = @min(block_size, n - base);
        var i: usize = 0;
        while (i + 8 <= count) : (i += 8) {
            const cur: V8 = acc[base + i ..][0..8].*;
            // Vector i8→f32 conversion (vpmovsxbd + vcvtdq2ps / sxtl + scvtf)
            const val_v: V8 = @floatFromInt(@as(@Vector(8, i8), @bitCast((bp + scale_bytes + i)[0..8].*)));
            acc[base + i ..][0..8].* = @mulAdd(V8, ws_v, val_v, cur);
        }
        const ws = weight * scale;
        while (i < count) : (i += 1) {
            acc[base + i] = @mulAdd(f32, ws, @as(f32, @floatFromInt(@as(i8, @bitCast(bp[scale_bytes + i])))), acc[base + i]);
        }
    }
}

fn mulAccFp8(acc: [*]f32, weight: f32, kv_data: [*]const u8, n: usize) void {
    const wv: V8 = @splat(weight);
    var i: usize = 0;
    while (i + 8 <= n) : (i += 8) {
        const cur: V8 = acc[i..][0..8].*;
        var kv_v: V8 = undefined;
        inline for (0..8) |j| {
            kv_v[j] = quant.fp8e4m3ToF32(kv_data[i + j]);
        }
        acc[i..][0..8].* = @mulAdd(V8, wv, kv_v, cur);
    }
    while (i < n) : (i += 1) {
        acc[i] = @mulAdd(f32, weight, quant.fp8e4m3ToF32(kv_data[i]), acc[i]);
    }
}

fn mulAccNvfp4(acc: [*]f32, weight: f32, kv_data: [*]const u8, n: usize) void {
    const nb = @divCeil(n, nvfp4_block);
    for (0..nb) |b| {
        const bp = kv_data + b * nvfp4_block_bytes;
        const scale: f32 = quant.fp8e4m3ToF32(bp[0]);
        const ws = weight * scale;
        const base = b * nvfp4_block;
        const count = @min(nvfp4_block, n - base);
        // Pre-unpack all 16 nibbles into f32 (branch-free)
        var vals: [nvfp4_block]f32 = undefined;
        inline for (0..8) |pair| {
            const byte = bp[1 + pair];
            vals[pair * 2] = quant.mxfp4Lookup(byte & 0x0F);
            vals[pair * 2 + 1] = quant.mxfp4Lookup(byte >> 4);
        }
        // SIMD accumulate (2 iterations for 16 elements)
        const ws_v: V8 = @splat(ws);
        var i: usize = 0;
        while (i + 8 <= count) : (i += 8) {
            const cur: V8 = acc[base + i ..][0..8].*;
            const vv: V8 = vals[i..][0..8].*;
            acc[base + i ..][0..8].* = @mulAdd(V8, ws_v, vv, cur);
        }
        while (i < count) : (i += 1) {
            acc[base + i] = @mulAdd(f32, ws, vals[i], acc[base + i]);
        }
    }
}

fn mulAccNvfp4DsMla(acc: [*]f32, weight: f32, kv_data: [*]const u8, n: usize) void {
    var elem: usize = 0;
    var boff: usize = 0;
    while (elem < n) {
        const chunk = @min(ds_mla_latent_dim, n - elem);
        const nope = @min(chunk, ds_mla_nope_dim);
        const rope = chunk - nope;
        mulAccNvfp4(acc + elem, weight, kv_data + boff, nope);
        boff += nvfp4SliceBytes(nope);
        if (rope > 0) {
            mulAccF16(acc + elem + nope, weight, kv_data + boff, rope);
            boff += rope * f16_elem_bytes;
        }
        elem += chunk;
    }
}

// ── TurboQuant centroid / bit-packing helpers ────────────────────

/// Find the nearest centroid index via binary search over precomputed boundaries.
/// Decision boundaries (midpoints between adjacent centroids) are resolved at
/// comptime, so each search iteration is a single load + compare.
inline fn nearestCentroid(comptime bits: u3, val: f32) u8 {
    const codebook = lloydMaxCodebook(bits);
    const n_centroids = @as(usize, 1) << bits;
    // Precompute boundaries at comptime, avoids runtime midpoint arithmetic.
    const bounds = comptime blk: {
        var b: [n_centroids - 1]f32 = undefined;
        for (0..n_centroids - 1) |i| {
            b[i] = (codebook[i] + codebook[i + 1]) * 0.5;
        }
        break :blk b;
    };
    var lo: usize = 0;
    var hi: usize = bounds.len;
    while (lo < hi) {
        const mid = lo + (hi - lo) / 2;
        if (val > bounds[mid]) {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    return @intCast(lo);
}

/// Pack 32 indices of `bits` width into a byte buffer (LSB-first).
inline fn packIndices(comptime bits: u3, dst: []u8, indices: *const [32]u8) void {
    @memset(dst, 0);
    if (bits == 2) {
        // 2-bit: 4 indices per byte, simple
        for (0..32) |i| {
            const byte_idx = i / 4;
            const bit_off: u3 = @intCast((i % 4) * 2);
            dst[byte_idx] |= @as(u8, indices[i] & 0x03) << bit_off;
        }
    } else if (bits == 4) {
        // 4-bit: 2 indices per byte, simple
        for (0..32) |i| {
            const byte_idx = i / 2;
            const bit_off: u3 = @intCast((i % 2) * 4);
            dst[byte_idx] |= @as(u8, indices[i] & 0x0F) << bit_off;
        }
    } else {
        // 3-bit: indices span byte boundaries, general bit-packing
        for (0..32) |i| {
            const bit_pos = i * bits;
            const byte_idx = bit_pos / 8;
            const bit_off: u3 = @intCast(bit_pos % 8);
            const bit_off_wide: u4 = bit_off;
            const mask = (@as(u8, 1) << bits) - 1;
            dst[byte_idx] |= @as(u8, indices[i] & mask) << bit_off;
            // Handle spanning into next byte (widen to u4 to avoid u3 overflow)
            if (bit_off_wide + bits > 8) {
                const overflow: u4 = bit_off_wide + bits - 8;
                dst[byte_idx + 1] |= @as(u8, indices[i] & mask) >> @as(u3, @intCast(bits - overflow));
            }
        }
    }
}

/// Unpack 32 indices of `bits` width from a byte buffer (LSB-first).
inline fn unpackIndices(comptime bits: u3, src: []const u8, indices: *[32]u8) void {
    if (bits == 2) {
        for (0..32) |i| {
            const byte_idx = i / 4;
            const bit_off: u3 = @intCast((i % 4) * 2);
            indices[i] = (src[byte_idx] >> bit_off) & 0x03;
        }
    } else if (bits == 4) {
        for (0..32) |i| {
            const byte_idx = i / 2;
            const bit_off: u3 = @intCast((i % 2) * 4);
            indices[i] = (src[byte_idx] >> bit_off) & 0x0F;
        }
    } else {
        const mask: u8 = (@as(u8, 1) << bits) - 1;
        for (0..32) |i| {
            const bit_pos = i * bits;
            const byte_idx = bit_pos / 8;
            const bit_off: u3 = @intCast(bit_pos % 8);
            const bit_off_wide: u4 = bit_off;
            var val = src[byte_idx] >> bit_off;
            if (bit_off_wide + bits > 8) {
                // Spans into next byte (widen to u4 to avoid u3 overflow)
                val |= src[byte_idx + 1] << @as(u3, @intCast(8 - bit_off_wide));
            }
            indices[i] = val & mask;
        }
    }
}

// ── FP8 E4M3 f32→u8 conversion ──────────────────────────────────

/// Log-once flag for NaN inputs to f32ToFp8E4M3. Avoids hot-path spam while
/// still surfacing KV cache corruption on the first occurrence.
var fp8_nan_warned: std.atomic.Value(bool) = .init(false);

/// Convert f32 to FP8 E4M3 (clamp to representable range, round to nearest).
/// E4M3: 1 sign + 4 exponent (bias=7) + 3 mantissa. Max value = 448.0.
/// NaN inputs are clamped to max finite (448.0) and a warning is logged once.
fn f32ToFp8E4M3(val: f32) u8 {
    const bits: u32 = @bitCast(val);
    const sign: u8 = @truncate(bits >> 31);
    const abs_val = @abs(val);

    if (abs_val == 0) return sign << fp8_sign_shift;
    if (!std.math.isFinite(abs_val)) {
        // swap, not load-then-store: concurrent stores must not all warn.
        if (std.math.isNan(val) and !fp8_nan_warned.swap(true, .monotonic)) {
            std.log.warn("f32ToFp8E4M3: NaN input clamped to max finite, possible KV cache corruption", .{});
        }
        return (sign << fp8_sign_shift) | fp8_e4m3_max_finite;
    }

    const clamped = @min(abs_val, fp8_e4m3_max);

    // Convert via float manipulation: rebias the exponent, round the
    // mantissa from f32_mant_bits down to fp8_e4m3_mant_bits.
    const mant_bits = quant.f32_mant_bits;
    const drop: u5 = mant_bits - quant.fp8_e4m3_mant_bits;
    const round_half: u32 = @as(u32, 1) << (drop - 1);
    const implicit_one: u32 = @as(u32, 1) << mant_bits;
    const mant_overflow: u8 = @as(u8, 1) << quant.fp8_e4m3_mant_bits;

    const f32_bits: u32 = @bitCast(clamped);
    const f32_exp: i32 = @as(i32, @intCast((f32_bits >> mant_bits) & f32_exp_field_mask)) - quant.f32_exp_bias;
    const f32_mant: u32 = f32_bits & (implicit_one - 1);

    const e4m3_exp = f32_exp + quant.fp8_e4m3_exp_bias;

    if (e4m3_exp <= 0) {
        // Denormal in E4M3 (exp = 0, implied 0.mantissa)
        // value = 2^(-6) * mantissa / 8
        const shift: u5 = @intCast(@min(mant_bits + 1, 1 - e4m3_exp));
        const shifted = (implicit_one | f32_mant) >> shift;
        const mant3: u8 = @truncate((shifted + round_half) >> drop);
        // mant3 == 8 carries into the exponent field: 0x08 is the smallest normal.
        return (sign << fp8_sign_shift) | mant3;
    }

    // `clamped <= 448` keeps the exponent at or below 15, and the top binade
    // (256..448) is normal: only its all-ones mantissa, 0x7F, is NaN.
    std.debug.assert(e4m3_exp <= fp8_e4m3_max_biased_exp);

    const mant3: u8 = @truncate((f32_mant + round_half) >> drop);
    if (mant3 >= mant_overflow) {
        // Mantissa overflow → increment exponent
        const new_exp: u8 = @intCast(e4m3_exp + 1);
        if (new_exp > fp8_e4m3_max_biased_exp) return (sign << fp8_sign_shift) | fp8_e4m3_max_finite;
        return (sign << fp8_sign_shift) | (new_exp << quant.fp8_e4m3_mant_bits);
    }
    const code = (@as(u8, @intCast(e4m3_exp)) << quant.fp8_e4m3_mant_bits) | mant3;
    return (sign << fp8_sign_shift) | @min(code, fp8_e4m3_max_finite);
}

// ── E2M1 f32→nibble conversion ───────────────────────────────────

/// Convert f32 to E2M1 4-bit nibble (clamps to [-6, 6] via threshold matching).
/// E2M1 representable values: 0, 0.5, 1, 1.5, 2, 3, 4, 6 (+ negatives).
fn f32ToE2M1(val: f32) u8 {
    const sign: u8 = if (val < 0) 8 else 0; // bit 3 = sign
    const abs_v = @abs(val);
    // Find nearest representable value
    const nibble: u8 = if (abs_v < 0.25) 0 // 0.0
        else if (abs_v < 0.75) 1 // 0.5
        else if (abs_v < 1.25) 2 // 1.0
        else if (abs_v < 1.75) 3 // 1.5
        else if (abs_v < 2.5) 4 // 2.0
        else if (abs_v < 3.5) 5 // 3.0
        else if (abs_v < 5.0) 6 // 4.0
        else 7; // 6.0
    return sign | nibble;
}

// ── Tests ─────────────────────────────────────────────────────────

test "kvSliceBytes" {
    // f32: 4 bytes per element
    try std.testing.expectEqual(@as(usize, 128), kvSliceBytes(.f32, 32));
    // f16: 2 bytes per element
    try std.testing.expectEqual(@as(usize, 64), kvSliceBytes(.f16, 32));
    // q8_0: 34 bytes per 32 elements
    try std.testing.expectEqual(@as(usize, 34), kvSliceBytes(.q8_0, 32));
    try std.testing.expectEqual(@as(usize, 68), kvSliceBytes(.q8_0, 64));
    // int8: 36 bytes per 32 elements
    try std.testing.expectEqual(@as(usize, 36), kvSliceBytes(.int8, 32));
    // fp8: 1 byte per element
    try std.testing.expectEqual(@as(usize, 32), kvSliceBytes(.fp8_e4m3, 32));
    // nvfp4: 9 bytes per 16 elements
    try std.testing.expectEqual(@as(usize, 18), kvSliceBytes(.nvfp4, 32));
    try std.testing.expectEqual(@as(usize, 9), kvSliceBytes(.nvfp4, 16));
    // nvfp4_ds_mla: n=32 is entirely in the NoPE region (same packing as nvfp4)
    try std.testing.expectEqual(kvSliceBytes(.nvfp4, 32), kvSliceBytes(.nvfp4_ds_mla, 32));
    try std.testing.expectEqual(nvfp4DsMlaRecordBytes(), kvSliceBytes(.nvfp4_ds_mla, ds_mla_latent_dim));
    try std.testing.expectEqual(nvfp4DsMlaRecordBytes() * 2, kvSliceBytes(.nvfp4_ds_mla, ds_mla_latent_dim * 2));
}

test "f16 roundtrip" {
    const src = [_]f32{ 1.0, -0.5, 3.14, 0.0, -7.25, 100.0, 0.001, -0.001 };
    var buf: [16]u8 = undefined;
    kvStore(&buf, &src, 8, .f16);

    // Per-element verification via unit vector dots
    for (0..8) |i| {
        const expected: f32 = @floatCast(@as(f16, @floatCast(src[i])));
        var dot_q = [1]f32{0};
        var dot_v = [1]f32{1.0};
        const dot_result = kvDot(&dot_v, buf[i * 2 ..].ptr, 1, .f16);
        try std.testing.expectApproxEqAbs(expected, dot_result, 1e-6);
        // Verify via mulAccum
        kvMulAccum(&dot_q, 1.0, buf[i * 2 ..].ptr, 1, .f16);
        try std.testing.expectApproxEqAbs(expected, dot_q[0], 1e-6);
    }

    // Multi-element dot to exercise SIMD path (n=8 hits the 8-wide loop)
    var q_vec = [_]f32{ 1.0, 2.0, -1.0, 0.5, 0.0, 1.0, -0.5, 3.0 };
    const dot8 = kvDot(&q_vec, &buf, 8, .f16);
    var expected_dot: f32 = 0;
    for (0..8) |i| {
        const f16_val: f32 = @floatCast(@as(f16, @floatCast(src[i])));
        expected_dot += q_vec[i] * f16_val;
    }
    try std.testing.expectApproxEqAbs(expected_dot, dot8, 1e-3);

    // MulAccum with weight to exercise weighted accumulation
    var acc: [8]f32 = @splat(0);
    kvMulAccum(&acc, 2.5, &buf, 8, .f16);
    for (0..8) |i| {
        const f16_val: f32 = @floatCast(@as(f16, @floatCast(src[i])));
        try std.testing.expectApproxEqAbs(2.5 * f16_val, acc[i], 1e-4);
    }
}

test "q8_0 roundtrip accuracy" {
    // Values in a range where Q8_0 should preserve well
    const src = [_]f32{ 0.5, -0.3, 1.0, -1.0, 0.0, 0.7, -0.8, 0.1 };
    var buf: [q8_0_block_bytes]u8 = undefined;
    kvStore(&buf, &src, 8, .q8_0);

    // Per-element verification via unit vector dots
    for (0..8) |i| {
        var q_unit: [8]f32 = @splat(0);
        q_unit[i] = 1.0;
        const dot = kvDot(&q_unit, &buf, 8, .q8_0);
        try std.testing.expectApproxEqAbs(src[i], dot, 0.01);
    }

    // Dot with all-ones should ≈ sum(src)
    var q_ones: [8]f32 = @splat(1.0);
    const dot_sum = kvDot(&q_ones, &buf, 8, .q8_0);
    var expected_sum: f32 = 0;
    for (src) |v| expected_sum += v;
    try std.testing.expectApproxEqAbs(expected_sum, dot_sum, 0.05);
}

test "int8 roundtrip accuracy" {
    const src = [_]f32{ 0.5, -0.3, 1.0, -1.0, 0.0, 0.7, -0.8, 0.1 };
    var buf: [int8_block_bytes]u8 = undefined;
    kvStore(&buf, &src, 8, .int8);

    // Per-element verification via unit vector dots
    for (0..8) |i| {
        var q_unit: [8]f32 = @splat(0);
        q_unit[i] = 1.0;
        const dot = kvDot(&q_unit, &buf, 8, .int8);
        try std.testing.expectApproxEqAbs(src[i], dot, 0.01);
    }

    // Dot with all-ones should ≈ sum(src)
    var q_ones: [8]f32 = @splat(1.0);
    const dot_sum = kvDot(&q_ones, &buf, 8, .int8);
    var expected: f32 = 0;
    for (src) |v| expected += v;
    try std.testing.expectApproxEqAbs(expected, dot_sum, 0.1);
}

test "fp8_e4m3 roundtrip" {
    const src = [_]f32{ 1.0, -1.0, 0.5, 2.0, 0.0, -0.5, 4.0, -4.0 };
    var buf: [8]u8 = undefined;
    kvStore(&buf, &src, 8, .fp8_e4m3);

    // FP8 E4M3 should preserve these simple values exactly or very closely
    var q_unit: [8]f32 = @splat(0);
    q_unit[0] = 1.0;
    const dot = kvDot(&q_unit, &buf, 8, .fp8_e4m3);
    try std.testing.expectApproxEqAbs(src[0], dot, 0.01);

    // Test mulAccum
    var acc: [8]f32 = @splat(0);
    kvMulAccum(&acc, 1.0, &buf, 8, .fp8_e4m3);
    for (0..8) |i| {
        try std.testing.expectApproxEqAbs(src[i], acc[i], 0.01);
    }
}

test "nvfp4 roundtrip" {
    // NVFP4 E2M1 has limited precision, test with non-representable values
    // to exercise actual quantization error, not just identity roundtrip.
    // E2M1 codebook: {0, 0.5, 1, 1.5, 2, 3, 4, 6} (positive side)
    const src = [_]f32{ 0.8, -1.3, 0.7, 2.5, 0.0, -0.2, 3.5, -4.5 };
    var buf: [nvfp4_block_bytes]u8 = undefined;
    kvStore(&buf, &src, 8, .nvfp4);

    // Verify individual element reconstruction via unit-vector dots.
    // Non-representable values should be quantized to nearest codebook entry.
    var accum: [8]f32 = undefined;
    for (0..8) |i| {
        var unit: [8]f32 = @splat(0);
        unit[i] = 1.0;
        accum[i] = kvDot(&unit, &buf, 8, .nvfp4);
    }
    // Each element should be within half the max codebook gap (scaled).
    // With scale ≈ 0.75 (amax=4.5, e2m1_max=6), worst case is 0.5.
    for (0..8) |i| {
        try std.testing.expectApproxEqAbs(src[i], accum[i], 0.6);
    }

    // Dot with all-ones should approximate sum(src)
    var q_ones: [8]f32 = @splat(1.0);
    const dot = kvDot(&q_ones, &buf, 8, .nvfp4);
    var expected: f32 = 0;
    for (accum) |v| expected += v;
    try std.testing.expectApproxEqAbs(expected, dot, 0.05);
}

test "nvfp4_ds_mla 512-d roundtrip keeps rope" {
    var src: [ds_mla_latent_dim]f32 = undefined;
    for (0..ds_mla_nope_dim) |i| {
        src[i] = @as(f32, @floatFromInt(i % 17)) * 0.3 - 2.0;
    }
    for (0..ds_mla_rope_dim) |i| {
        src[ds_mla_nope_dim + i] = @as(f32, @floatFromInt(@as(i32, @intCast(i)) - 32)) * 0.125;
    }
    var buf: [nvfp4DsMlaRecordBytes()]u8 align(4) = undefined;
    kvStore(&buf, &src, ds_mla_latent_dim, .nvfp4_ds_mla);

    var recon: [ds_mla_latent_dim]f32 = @splat(0);
    kvMulAccum(&recon, 1.0, &buf, ds_mla_latent_dim, .nvfp4_ds_mla);

    for (0..ds_mla_nope_dim) |i| {
        try std.testing.expectApproxEqAbs(src[i], recon[i], 0.6);
    }
    for (0..ds_mla_rope_dim) |i| {
        const idx = ds_mla_nope_dim + i;
        const expected: f32 = @floatCast(@as(f16, @floatCast(src[idx])));
        try std.testing.expectApproxEqAbs(expected, recon[idx], 1e-4);
    }

    var nvfp4_buf: [(@divCeil(ds_mla_latent_dim, nvfp4_block)) * nvfp4_block_bytes]u8 = undefined;
    kvStore(&nvfp4_buf, &src, ds_mla_latent_dim, .nvfp4);
    var nvfp4_recon: [ds_mla_latent_dim]f32 = @splat(0);
    kvMulAccum(&nvfp4_recon, 1.0, &nvfp4_buf, ds_mla_latent_dim, .nvfp4);
    var rope_err_mla: f32 = 0;
    var rope_err_nvfp4: f32 = 0;
    for (0..ds_mla_rope_dim) |i| {
        const idx = ds_mla_nope_dim + i;
        rope_err_mla += @abs(recon[idx] - src[idx]);
        rope_err_nvfp4 += @abs(nvfp4_recon[idx] - src[idx]);
    }
    try std.testing.expect(rope_err_mla < rope_err_nvfp4);
}

test "nvfp4_ds_mla two-token store and attend" {
    const n = ds_mla_latent_dim;
    var t0: [n]f32 = undefined;
    var t1: [n]f32 = undefined;
    for (0..n) |i| {
        t0[i] = @as(f32, @floatFromInt(i % 11)) * 0.2 - 1.0;
        t1[i] = @as(f32, @floatFromInt(i % 13)) * 0.15 + 0.5;
    }
    var cache: [nvfp4DsMlaRecordBytes() * 2]u8 align(4) = undefined;
    const kv_t = KvQuantType.nvfp4_ds_mla;
    kvStore(cache[kvByteOffset(kv_t, 0 * n)..].ptr, &t0, n, kv_t);
    kvStore(cache[kvByteOffset(kv_t, 1 * n)..].ptr, &t1, n, kv_t);

    const stride = kvByteOffset(kv_t, n);
    try std.testing.expectEqual(nvfp4DsMlaRecordBytes(), stride);

    var q: [n]f32 = undefined;
    for (0..n) |i| q[i] = 0.01;
    const d0 = kvDot(&q, cache[0..].ptr, n, kv_t);
    const d1 = kvDot(&q, cache[stride..].ptr, n, kv_t);
    try std.testing.expect(std.math.isFinite(d0));
    try std.testing.expect(std.math.isFinite(d1));

    var acc: [n]f32 = @splat(0);
    kvScaledCopy(&acc, 0.6, cache[0..].ptr, n, kv_t);
    kvMulAccum(&acc, 0.4, cache[stride..].ptr, n, kv_t);
    for (acc) |v| try std.testing.expect(std.math.isFinite(v));
}

test "kvByteOffset consistency" {
    // For element-wise formats, byteOffset should match sliceBytes
    try std.testing.expectEqual(kvSliceBytes(.f32, 10), kvByteOffset(.f32, 10));
    try std.testing.expectEqual(kvSliceBytes(.f16, 10), kvByteOffset(.f16, 10));
    try std.testing.expectEqual(kvSliceBytes(.fp8_e4m3, 10), kvByteOffset(.fp8_e4m3, 10));
    // For block formats, byteOffset gives start of containing block
    try std.testing.expectEqual(@as(usize, 0), kvByteOffset(.q8_0, 0));
    try std.testing.expectEqual(@as(usize, 0), kvByteOffset(.q8_0, 31));
    try std.testing.expectEqual(@as(usize, 34), kvByteOffset(.q8_0, 32));
}

test "kvByteOffset mid-block elements" {
    // Elements in the middle of a block should map to the block's start offset
    // q8_0: 32-element blocks, 34 bytes each
    try std.testing.expectEqual(@as(usize, 0), kvByteOffset(.q8_0, 10)); // mid first block
    try std.testing.expectEqual(@as(usize, 34), kvByteOffset(.q8_0, 50)); // mid second block
    try std.testing.expectEqual(@as(usize, 68), kvByteOffset(.q8_0, 90)); // mid third block
    // nvfp4: 16-element blocks, 9 bytes each
    try std.testing.expectEqual(@as(usize, 0), kvByteOffset(.nvfp4, 7)); // mid first block
    try std.testing.expectEqual(@as(usize, 9), kvByteOffset(.nvfp4, 20)); // mid second block
}

test "kvByteOffset block boundaries" {
    // q8_0: 32-element blocks, 34 bytes each (2-byte f16 scale + 32 i8)
    // Last element of first block
    try std.testing.expectEqual(@as(usize, 0), kvByteOffset(.q8_0, 31));
    // First element of second block
    try std.testing.expectEqual(@as(usize, 34), kvByteOffset(.q8_0, 32));
    // Last element of second block
    try std.testing.expectEqual(@as(usize, 34), kvByteOffset(.q8_0, 63));
    // First element of third block
    try std.testing.expectEqual(@as(usize, 68), kvByteOffset(.q8_0, 64));

    // nvfp4: 16-element blocks, 9 bytes each (1-byte fp8 scale + 8 packed nibbles)
    try std.testing.expectEqual(@as(usize, 0), kvByteOffset(.nvfp4, 0));
    try std.testing.expectEqual(@as(usize, 0), kvByteOffset(.nvfp4, 15));
    try std.testing.expectEqual(@as(usize, 9), kvByteOffset(.nvfp4, 16));
    try std.testing.expectEqual(@as(usize, 9), kvByteOffset(.nvfp4, 31));
    try std.testing.expectEqual(@as(usize, 18), kvByteOffset(.nvfp4, 32));

    try std.testing.expectEqual(@as(usize, 0), kvByteOffset(.nvfp4_ds_mla, 0));
    try std.testing.expectEqual(nvfp4DsMlaRecordBytes(), kvByteOffset(.nvfp4_ds_mla, ds_mla_latent_dim));
    try std.testing.expectEqual(nvfp4DsMlaRecordBytes() * 2, kvByteOffset(.nvfp4_ds_mla, ds_mla_latent_dim * 2));
    try std.testing.expectEqual(nvfp4SliceBytes(ds_mla_nope_dim), kvByteOffset(.nvfp4_ds_mla, ds_mla_nope_dim));

    // DS4 allocates with kvByteOffset(type, ctx * kd); that must equal packed size.
    for (0..8) |pos| {
        const n = pos * ds_mla_latent_dim;
        try std.testing.expectEqual(kvSliceBytes(.nvfp4_ds_mla, n), kvByteOffset(.nvfp4_ds_mla, n));
    }
}

test "fromString" {
    try std.testing.expectEqual(KvQuantType.f32, KvQuantType.fromString("f32").?);
    try std.testing.expectEqual(KvQuantType.f16, KvQuantType.fromString("F16").?);
    try std.testing.expectEqual(KvQuantType.q8_0, KvQuantType.fromString("q8_0").?);
    try std.testing.expectEqual(KvQuantType.q8_0, KvQuantType.fromString("Q8").?);
    try std.testing.expectEqual(KvQuantType.int8, KvQuantType.fromString("int8").?);
    try std.testing.expectEqual(KvQuantType.fp8_e4m3, KvQuantType.fromString("fp8").?);
    try std.testing.expectEqual(KvQuantType.nvfp4, KvQuantType.fromString("nvfp4").?);
    try std.testing.expectEqual(KvQuantType.nvfp4, KvQuantType.fromString("fp4").?);
    try std.testing.expectEqual(KvQuantType.nvfp4_ds_mla, KvQuantType.fromString("nvfp4_ds_mla").?);
    try std.testing.expectEqual(KvQuantType.nvfp4_ds_mla, KvQuantType.fromString("NVFP4_DS_MLA").?);
    try std.testing.expectEqual(KvQuantType.nvfp4_ds_mla, KvQuantType.fromString("nvfp4-mla").?);
    try std.testing.expectEqual(KvQuantType.nvfp4_ds_mla, KvQuantType.fromString(KvQuantType.nvfp4_ds_mla.name()).?);
    try std.testing.expectEqual(@as(f32, 5.9375), KvQuantType.nvfp4_ds_mla.bitsPerElement());
    try std.testing.expect(KvQuantType.nvfp4_ds_mla.cpuSdpaOnly());
    try std.testing.expect(!KvQuantType.nvfp4.cpuSdpaOnly());
    try std.testing.expect(KvQuantType.q8_0.discreteGpuUsesCpuSdpa());
    try std.testing.expect(KvQuantType.nvfp4_ds_mla.discreteGpuUsesCpuSdpa());
    try std.testing.expect(!KvQuantType.f32.discreteGpuUsesCpuSdpa());
    // f16 is the CLI default; only Metal dequantizes it in-kernel, so the
    // discrete GPUs must CPU-route it or the default panics there.
    try std.testing.expect(KvQuantType.f16.discreteGpuUsesCpuSdpa());
    // Rotation layouts other than turbo have no GPU SDPA kernel anywhere.
    try std.testing.expect(KvQuantType.planar4.discreteGpuUsesCpuSdpa());
    try std.testing.expect(KvQuantType.iso2.discreteGpuUsesCpuSdpa());
    try std.testing.expect(KvQuantType.rotor3.discreteGpuUsesCpuSdpa());
    try std.testing.expect(KvQuantType.int8.discreteGpuUsesCpuSdpa());
    try std.testing.expect(KvQuantType.fp8_e4m3.discreteGpuUsesCpuSdpa());
    try std.testing.expect(KvQuantType.nvfp4.discreteGpuUsesCpuSdpa());
    // Turbo keeps its GPU kernel on the discrete backends.
    try std.testing.expect(!KvQuantType.turbo2.discreteGpuUsesCpuSdpa());
    try std.testing.expect(!KvQuantType.turbo4.discreteGpuUsesCpuSdpa());
    try std.testing.expect(KvQuantType.fromString("invalid") == null);
}

test "f32ToFp8E4M3 basic values" {
    // 1.0 in E4M3: exp=7 (bias=7, so stored as 7), mant=000 → 0b_0_0111_000 = 0x38
    try std.testing.expectEqual(@as(u8, 0x38), f32ToFp8E4M3(1.0));
    // 0.0
    try std.testing.expectEqual(@as(u8, 0x00), f32ToFp8E4M3(0.0));
    // -1.0
    try std.testing.expectEqual(@as(u8, 0xB8), f32ToFp8E4M3(-1.0));
    // Roundtrip: 3.5 is exactly representable in E4M3 (exp=8, mant=0b110)
    const rt = quant.fp8e4m3ToF32(f32ToFp8E4M3(3.5));
    try std.testing.expectApproxEqAbs(@as(f32, 3.5), rt, 1e-4);
    // Clamping: values beyond E4M3 max (448.0) clamp to 0x7E = 448.0
    try std.testing.expectEqual(@as(u8, 0x7E), f32ToFp8E4M3(500.0));
    // Negative clamping: -500 clamps to -448.0 = 0xFE
    try std.testing.expectEqual(@as(u8, 0xFE), f32ToFp8E4M3(-500.0));
}

test "f32ToFp8E4M3 encodes the top binade and the denormal carry" {
    // Biased exponent 15 holds normals 256..448; only 0x7F is NaN.
    try std.testing.expectEqual(@as(u8, 0x79), f32ToFp8E4M3(300.0)); // 288
    try std.testing.expectEqual(@as(u8, 0x78), f32ToFp8E4M3(252.0)); // rounds up to 256
    try std.testing.expectEqual(@as(u8, 0x7E), f32ToFp8E4M3(448.0));
    // 0.97 * 2^-6 rounds to 8/8 * 2^-6, the smallest normal 0x08.
    try std.testing.expectEqual(@as(u8, 0x08), f32ToFp8E4M3(0.97 * 0x1p-6));
    // Every finite code round-trips.
    for (0..0x7F) |c| {
        const code: u8 = @intCast(c);
        try std.testing.expectEqual(code, f32ToFp8E4M3(quant.fp8e4m3ToF32(code)));
    }
}

test "f32ToFp8E4M3 denormal and boundary values" {
    // Small positive value that falls in E4M3 denormal range (exp <= 0)
    // E4M3 smallest normal: 2^(-6) = 0.015625. Values below this are denormal.
    const small = f32ToFp8E4M3(0.01);
    const rt_small = quant.fp8e4m3ToF32(small);
    // Denormal roundtrip should be close (limited precision but not zero)
    try std.testing.expect(rt_small > 0.0);
    try std.testing.expect(rt_small < 0.02);

    // Very small value near zero, should roundtrip to something near zero
    const tiny = f32ToFp8E4M3(1e-4);
    const rt_tiny = quant.fp8e4m3ToF32(tiny);
    try std.testing.expect(rt_tiny >= 0.0);
    try std.testing.expect(rt_tiny < 0.01);

    // Negative denormal
    const neg_small = f32ToFp8E4M3(-0.01);
    const rt_neg = quant.fp8e4m3ToF32(neg_small);
    try std.testing.expect(rt_neg < 0.0);
    try std.testing.expect(rt_neg > -0.02);

    // NaN input should clamp to max finite (0x7E = 448.0)
    const nan_result = f32ToFp8E4M3(std.math.nan(f32));
    try std.testing.expectEqual(@as(u8, 0x7E), nan_result);

    // Inf input should clamp to max finite (0x7E = 448.0)
    const inf_result = f32ToFp8E4M3(std.math.inf(f32));
    try std.testing.expectEqual(@as(u8, 0x7E), inf_result);
}

test "f32ToE2M1 basic values" {
    try std.testing.expectEqual(@as(u8, 0), f32ToE2M1(0.0)); // 0
    try std.testing.expectEqual(@as(u8, 2), f32ToE2M1(1.0)); // 1.0
    try std.testing.expectEqual(@as(u8, 10), f32ToE2M1(-1.0)); // -1.0 = sign|2
    try std.testing.expectEqual(@as(u8, 7), f32ToE2M1(6.0)); // 6.0
    try std.testing.expectEqual(@as(u8, 7), f32ToE2M1(10.0)); // clamps to 6.0
}

// ── TurboQuant Tests ─────────────────────────────────────────────

test "wht32 self-inverse" {
    // WHT is self-inverse up to a scale factor of 32:
    // WHT(WHT(x)) = 32 * x
    var buf: [32]f32 = undefined;
    const original: [32]f32 = blk: {
        var arr: [32]f32 = undefined;
        for (0..32) |i| {
            arr[i] = @as(f32, @floatFromInt(i)) * 0.1 - 1.5;
        }
        break :blk arr;
    };
    buf = original;

    // Forward WHT
    wht32(&buf);
    // Second forward WHT = inverse (up to factor of 32)
    wht32(&buf);
    // Divide by N to recover original (WHT is self-inverse up to factor of N)
    const turbo_block_f32: f32 = @floatFromInt(turbo_block_size);
    for (0..turbo_block_size) |i| buf[i] /= turbo_block_f32;

    for (0..32) |i| {
        try std.testing.expectApproxEqAbs(original[i], buf[i], 1e-5);
    }
}

test "turbo4 roundtrip accuracy" {
    // 32-element vector with varied values
    var src: [32]f32 = undefined;
    for (0..32) |i| {
        src[i] = @sin(@as(f32, @floatFromInt(i)) * 0.5) * 2.0;
    }

    var buf: [turbo4_block_bytes]u8 = undefined;
    kvStore(&buf, &src, 32, .turbo4);

    // Dot with all-ones = sum of dequantized values. Compare against sum of source
    // (WHT redistributes quantization error, so the sums can differ, but should be
    // in the same ballpark).
    var q_ones: [32]f32 = @splat(1.0);
    const dot_sum = kvDot(&q_ones, &buf, 32, .turbo4);
    try std.testing.expect(std.math.isFinite(dot_sum));
    var src_sum: f32 = 0;
    for (src) |v| src_sum += v;
    try std.testing.expectApproxEqAbs(src_sum, dot_sum, 4.0);

    // MulAccum MSE: verify quantization is not completely broken.
    // Turbo uses WHT + Lloyd-Max which can have significant per-element error
    // on small (32-element) signals; the turboDot-vs-naive test validates consistency.
    var acc: [32]f32 = @splat(0);
    kvMulAccum(&acc, 1.0, &buf, 32, .turbo4);
    var mse: f32 = 0;
    for (0..32) |i| {
        const err = acc[i] - src[i];
        mse += err * err;
    }
    mse /= @as(f32, @floatFromInt(turbo_block_size));
    try std.testing.expect(mse < 0.5);
}

test "turbo3 roundtrip accuracy" {
    var src: [32]f32 = undefined;
    for (0..32) |i| {
        src[i] = @sin(@as(f32, @floatFromInt(i)) * 0.5) * 2.0;
    }

    var buf: [turbo3_block_bytes]u8 = undefined;
    kvStore(&buf, &src, 32, .turbo3);

    // Dot with all-ones = sum of dequantized. Compare against source sum.
    var q_ones: [32]f32 = @splat(1.0);
    const dot_sum = kvDot(&q_ones, &buf, 32, .turbo3);
    try std.testing.expect(std.math.isFinite(dot_sum));
    var src_sum: f32 = 0;
    for (src) |v| src_sum += v;
    try std.testing.expectApproxEqAbs(src_sum, dot_sum, 12.0);

    // MulAccum MSE (3-bit has higher error than 4-bit; turboDot-vs-naive validates consistency)
    var acc: [32]f32 = @splat(0);
    kvMulAccum(&acc, 1.0, &buf, 32, .turbo3);
    var mse: f32 = 0;
    for (0..32) |i| {
        const err = acc[i] - src[i];
        mse += err * err;
    }
    mse /= @as(f32, @floatFromInt(turbo_block_size));
    try std.testing.expect(mse < 5.0);
}

test "turbo2 roundtrip accuracy" {
    var src: [32]f32 = undefined;
    for (0..32) |i| {
        src[i] = @sin(@as(f32, @floatFromInt(i)) * 0.5) * 2.0;
    }

    var buf: [turbo2_block_bytes]u8 = undefined;
    kvStore(&buf, &src, 32, .turbo2);

    // Dot with all-ones = sum of dequantized. Compare against source sum.
    var q_ones: [32]f32 = @splat(1.0);
    const dot_sum = kvDot(&q_ones, &buf, 32, .turbo2);
    try std.testing.expect(std.math.isFinite(dot_sum));
    var src_sum: f32 = 0;
    for (src) |v| src_sum += v;
    try std.testing.expectApproxEqAbs(src_sum, dot_sum, 20.0);

    // MulAccum MSE (2-bit has highest error; turboDot-vs-naive validates consistency)
    var acc: [32]f32 = @splat(0);
    kvMulAccum(&acc, 1.0, &buf, 32, .turbo2);
    var mse: f32 = 0;
    for (0..32) |i| {
        const err = acc[i] - src[i];
        mse += err * err;
    }
    mse /= @as(f32, @floatFromInt(turbo_block_size));
    try std.testing.expect(mse < 15.0);
}

test "turboDot matches naive dequant-then-dot" {
    // Store a vector, then verify that turboDot gives the same result
    // as manually dequanting via mulAccum and dotting.
    var src: [32]f32 = undefined;
    for (0..32) |i| {
        src[i] = @cos(@as(f32, @floatFromInt(i)) * 0.3) * 1.5;
    }

    var q_vec: [32]f32 = undefined;
    for (0..32) |i| {
        q_vec[i] = @sin(@as(f32, @floatFromInt(i)) * 0.7) * 0.8;
    }

    var buf: [turbo4_block_bytes]u8 = undefined;
    kvStore(&buf, &src, 32, .turbo4);

    // Optimized dot
    const dot_opt = kvDot(&q_vec, &buf, 32, .turbo4);

    // Naive: dequant then dot
    var dequant: [32]f32 = @splat(0);
    kvMulAccum(&dequant, 1.0, &buf, 32, .turbo4);
    var dot_naive: f32 = 0;
    for (0..32) |i| dot_naive += q_vec[i] * dequant[i];

    try std.testing.expectApproxEqAbs(dot_naive, dot_opt, 1e-4);
}

test "turbo kvSliceBytes" {
    // turbo2: 10 bytes per 32 elements
    try std.testing.expectEqual(@as(usize, 10), kvSliceBytes(.turbo2, 32));
    try std.testing.expectEqual(@as(usize, 20), kvSliceBytes(.turbo2, 64));
    try std.testing.expectEqual(@as(usize, 10), kvSliceBytes(.turbo2, 1)); // rounds up to 1 block
    // turbo3: 14 bytes per 32 elements
    try std.testing.expectEqual(@as(usize, 14), kvSliceBytes(.turbo3, 32));
    try std.testing.expectEqual(@as(usize, 28), kvSliceBytes(.turbo3, 64));
    // turbo4: 18 bytes per 32 elements
    try std.testing.expectEqual(@as(usize, 18), kvSliceBytes(.turbo4, 32));
    try std.testing.expectEqual(@as(usize, 36), kvSliceBytes(.turbo4, 64));
}

test "rotor and quaternion rotations round-trip" {
    // Store rotates the block, the dot/mul-accum paths rotate back. A wrong
    // sandwich (rotor diagonals) or a non-quaternion second product (iso)
    // leaves the vector scaled or sheared, so forward∘inverse must be identity.
    var buf: [32]f32 = undefined;
    for (&buf, 0..) |*v, i| v.* = @as(f32, @floatFromInt(i)) * 0.37 - 3.1;
    const original = buf;

    buf = original;
    rotorForward(&buf);
    rotorInverse(&buf);
    for (buf, original) |got, want| try std.testing.expectApproxEqAbs(want, got, 1e-5);

    buf = original;
    quatRotateForward(&buf);
    quatRotateInverse(&buf);
    for (buf, original) |got, want| try std.testing.expectApproxEqAbs(want, got, 1e-5);
}

test "rotor sandwich is isoclinic" {
    // RvR̃ for a planar e12 rotor has one shared diagonal (s² - b12²) and
    // off-diagonals ±2·s·b12. An axis that was scaled instead of rotated shows
    // up as a different diagonal, which is what the store/dot pair relies on.
    var buf: [32]f32 = @splat(0);
    buf[0] = 1;
    rotorForward(&buf);
    const g = rotor_params[0];
    const diag = g[0] * g[0] - g[1] * g[1];
    const off = 2.0 * g[0] * g[1];
    try std.testing.expectApproxEqAbs(diag, buf[0], 1e-6);
    try std.testing.expectApproxEqAbs(-off, buf[1], 1e-6);
    try std.testing.expectApproxEqAbs(0.0, buf[2], 1e-6);
}

test "turbo fromString" {
    try std.testing.expectEqual(KvQuantType.turbo2, KvQuantType.fromString("turbo2").?);
    try std.testing.expectEqual(KvQuantType.turbo2, KvQuantType.fromString("tq2").?);
    try std.testing.expectEqual(KvQuantType.turbo2, KvQuantType.fromString("TQ2").?);
    try std.testing.expectEqual(KvQuantType.turbo3, KvQuantType.fromString("turbo3").?);
    try std.testing.expectEqual(KvQuantType.turbo3, KvQuantType.fromString("TQ3").?);
    try std.testing.expectEqual(KvQuantType.turbo4, KvQuantType.fromString("turbo4").?);
    try std.testing.expectEqual(KvQuantType.turbo4, KvQuantType.fromString("TURBO4").?);
}

test "turbo zero vector" {
    // Zero input should produce zero output
    const src: [32]f32 = @splat(0);

    // Test all bit widths
    inline for ([_]KvQuantType{ .turbo2, .turbo3, .turbo4 }) |kv_type| {
        const bb = kvSliceBytes(kv_type, 32);
        var buf: [18]u8 = undefined; // 18 is max (turbo4)
        kvStore(&buf, &src, 32, kv_type);

        // Dot with any vector should be 0
        var q_vec: [32]f32 = undefined;
        for (0..32) |i| q_vec[i] = @as(f32, @floatFromInt(i)) + 1.0;
        const dot = kvDot(&q_vec, &buf, 32, kv_type);
        try std.testing.expectApproxEqAbs(@as(f32, 0.0), dot, 1e-6);

        // MulAccum should leave accumulator unchanged
        var acc: [32]f32 = @splat(1.0);
        kvMulAccum(&acc, 2.5, buf[0..bb].ptr, 32, kv_type);
        for (0..32) |i| {
            try std.testing.expectApproxEqAbs(@as(f32, 1.0), acc[i], 1e-6);
        }
    }
}

test "pack/unpack indices roundtrip" {
    // Verify bit packing is lossless for all bit widths
    var indices: [32]u8 = undefined;

    // 2-bit: values 0-3
    for (0..32) |i| indices[i] = @intCast(i % 4);
    var buf2: [8]u8 = undefined;
    packIndices(2, &buf2, &indices);
    var out2: [32]u8 = undefined;
    unpackIndices(2, &buf2, &out2);
    for (0..32) |i| try std.testing.expectEqual(indices[i], out2[i]);

    // 3-bit: values 0-7
    for (0..32) |i| indices[i] = @intCast(i % 8);
    var buf3: [12]u8 = undefined;
    packIndices(3, &buf3, &indices);
    var out3: [32]u8 = undefined;
    unpackIndices(3, &buf3, &out3);
    for (0..32) |i| try std.testing.expectEqual(indices[i], out3[i]);

    // 4-bit: values 0-15
    for (0..32) |i| indices[i] = @intCast(i % 16);
    var buf4: [16]u8 = undefined;
    packIndices(4, &buf4, &indices);
    var out4: [32]u8 = undefined;
    unpackIndices(4, &buf4, &out4);
    for (0..32) |i| try std.testing.expectEqual(indices[i], out4[i]);
}

test "pack/unpack indices all-max values" {
    // All indices set to maximum value for each bit width, catches
    // overflow in nibble packing and byte boundary crossing.
    var indices: [32]u8 = undefined;

    // 2-bit: all 3s (0b11)
    for (&indices) |*v| v.* = 3;
    var buf2: [8]u8 = undefined;
    packIndices(2, &buf2, &indices);
    var out2: [32]u8 = undefined;
    unpackIndices(2, &buf2, &out2);
    for (0..32) |i| try std.testing.expectEqual(@as(u8, 3), out2[i]);

    // 3-bit: all 7s (0b111), 3-bit packing crosses byte boundaries
    for (&indices) |*v| v.* = 7;
    var buf3: [12]u8 = undefined;
    packIndices(3, &buf3, &indices);
    var out3: [32]u8 = undefined;
    unpackIndices(3, &buf3, &out3);
    for (0..32) |i| try std.testing.expectEqual(@as(u8, 7), out3[i]);

    // 4-bit: all 15s (0b1111)
    for (&indices) |*v| v.* = 15;
    var buf4: [16]u8 = undefined;
    packIndices(4, &buf4, &indices);
    var out4: [32]u8 = undefined;
    unpackIndices(4, &buf4, &out4);
    for (0..32) |i| try std.testing.expectEqual(@as(u8, 15), out4[i]);
}

test "fuzz: all kv_quant functions" {
    try std.testing.fuzz({}, struct {
        fn f(_: void, smith: *std.testing.Smith) !void {
            // ── Pub constants (comptime verification) ──
            comptime {
                std.debug.assert(turbo2_block_bytes == 10);
                std.debug.assert(turbo3_block_bytes == 14);
                std.debug.assert(turbo4_block_bytes == 18);
            }

            // ── KvQuantType: exercise all pub methods on a random variant ──
            const type_idx = smith.valueWithHash(u8, 0) % 19;
            const all_types = [19]KvQuantType{
                .f32,    .f16,    .q8_0,   .int8,    .fp8_e4m3, .nvfp4,   .nvfp4_ds_mla,
                .turbo2, .turbo3, .turbo4, .planar2, .planar3,  .planar4, .iso2,
                .iso3,   .iso4,   .rotor2, .rotor3,  .rotor4,
            };
            const kv_type = all_types[type_idx];

            // name, must return non-empty string
            const nm = kv_type.name();
            std.debug.assert(nm.len > 0);

            // bitsPerElement, must be positive
            const bpe = kv_type.bitsPerElement();
            std.debug.assert(bpe > 0);

            // Boolean classifiers, at least one group must match for rotation quants
            const it = kv_type.isTurbo();
            const ip = kv_type.isPlanar();
            const ii = kv_type.isIso();
            const ir = kv_type.isRotor();
            const irq = kv_type.isRotationQuant();
            std.debug.assert(irq == (it or ip or ii or ir));

            // turboBits, 2/3/4 for rotation, 8 for Q8_0, 16 for F16, 0 otherwise
            const tb = kv_type.turboBits();
            if (irq) {
                std.debug.assert(tb >= 2 and tb <= 4);
            } else if (kv_type == .q8_0) {
                std.debug.assert(tb == 8);
            } else if (kv_type == .f16) {
                std.debug.assert(tb == 16);
            } else {
                std.debug.assert(tb == 0);
            }

            // turboBlockByteSize, only nonzero for turbo{2,3,4}
            _ = kv_type.turboBlockByteSize();

            // fromString, roundtrip: name -> fromString should find *something*
            // (name() returns short names like "F32", "TQ2", etc.)
            _ = KvQuantType.fromString(nm);

            // fromString with random bytes, must not crash
            var rnd_str: [4]u8 = undefined;
            for (&rnd_str) |*c| c.* = smith.valueWithHash(u8, 1);
            _ = KvQuantType.fromString(&rnd_str);

            // ── kvSliceBytes / kvByteOffset ──
            // Use a small n to keep buffers manageable (32 = one full block for all formats)
            const n: usize = 32;
            const slice_bytes = kvSliceBytes(kv_type, n);
            std.debug.assert(slice_bytes > 0);

            const offset0 = kvByteOffset(kv_type, 0);
            std.debug.assert(offset0 == 0);
            const offset_last = kvByteOffset(kv_type, n - 1);
            std.debug.assert(offset_last < slice_bytes);

            // ── kvStore / kvDot / kvMulAccum roundtrip ──
            // Generate 32 random f32 source values, clamped to finite range
            var src: [32]f32 = undefined;
            for (&src, 0..) |*v, si| {
                const raw_bits = smith.valueWithHash(u32, @as(u32, @intCast(si)) +% 100);
                var fval: f32 = @bitCast(raw_bits);
                // Clamp to reasonable range to avoid inf/nan issues in quantization
                if (!std.math.isFinite(fval)) fval = 0;
                fval = std.math.clamp(fval, -100.0, 100.0);
                v.* = fval;
            }

            // The widest format at n=32 is `.f32` at 4 bytes per element, so a
            // buffer sized for anything narrower (int8's 36, turbo4's 18) runs
            // off the end. Size from the type and assert the slice fits.
            var kv_buf: [32 * 4]u8 align(4) = @splat(0);
            std.debug.assert(slice_bytes <= kv_buf.len);
            kvStore(&kv_buf, &src, n, kv_type);

            // kvDot, result must be finite
            var q_vec: [32]f32 = undefined;
            for (&q_vec, 0..) |*v, qi| {
                const raw_bits = smith.valueWithHash(u32, @as(u32, @intCast(qi)) +% 200);
                var fval: f32 = @bitCast(raw_bits);
                if (!std.math.isFinite(fval)) fval = 0;
                fval = std.math.clamp(fval, -10.0, 10.0);
                v.* = fval;
            }
            const dot = kvDot(&q_vec, &kv_buf, n, kv_type);
            std.debug.assert(std.math.isFinite(dot));

            // kvMulAccum, result elements must be finite
            var acc: [32]f32 = @splat(0);
            const weight_bits = smith.valueWithHash(u32, 300);
            var weight: f32 = @bitCast(weight_bits);
            if (!std.math.isFinite(weight)) weight = 1.0;
            weight = std.math.clamp(weight, -10.0, 10.0);
            kvMulAccum(&acc, weight, &kv_buf, n, kv_type);
            for (acc) |a| std.debug.assert(std.math.isFinite(a));
        }
    }.f, .{});
}

test "hoisted rotation dot and mulAccum match unhoisted paths" {
    @setEvalBranchQuota(20000);
    const rot_types = [_]KvQuantType{
        .turbo2,  .turbo3,  .turbo4,
        .planar2, .planar3, .planar4,
        .iso2,    .iso3,    .iso4,
        .rotor2,  .rotor3,  .rotor4,
    };
    const lens = [_]usize{ 13, 40, 64 };
    const weights = [_]f32{ 0.45, 0.25, 0.1, 0.2 };

    inline for (rot_types) |kt| {
        comptime std.debug.assert(isComptimeRotationQuant(kt));
        inline for (lens) |n| {
            const rot_len = rotatedLen(n);
            const kv_bytes = comptime kvSliceBytes(kt, n);
            var q: [n]f32 = undefined;
            for (&q, 0..) |*x, i| x.* = @sin(@as(f32, @floatFromInt(i)) * 0.41) * 1.2;

            var q_rot: [64]f32 = undefined;
            std.debug.assert(rot_len <= q_rot.len);
            rotateQueryBlocks(kt, q_rot[0..].ptr, &q, n);

            var acc_hoisted_rot: [64]f32 = @splat(0.0);
            var acc_ref: [n]f32 = @splat(0.0);

            for (weights, 0..) |w, t| {
                var src: [n]f32 = undefined;
                if (t == 2) {
                    @memset(&src, 0.0);
                } else {
                    for (&src, 0..) |*x, i| x.* = @cos(@as(f32, @floatFromInt(i + t * 17)) * 0.31) * 1.4;
                }
                var buf: [kv_bytes]u8 = undefined;
                kvStore(&buf, &src, n, kt);

                const dot_ref = kvDotComptime(kt, &q, &buf, n);
                const dot_hoisted = kvDotPrerotatedComptime(kt, q_rot[0..].ptr, &buf, n);
                try std.testing.expectApproxEqAbs(dot_ref, dot_hoisted, 1e-4);

                kvMulAccumComptime(kt, &acc_ref, w, &buf, n);
                kvMulAccumRotatedComptime(kt, acc_hoisted_rot[0..].ptr, w, &buf, n);
            }

            var acc_hoisted: [n]f32 = undefined;
            finalizeRotatedAccum(kt, &acc_hoisted, acc_hoisted_rot[0..].ptr, n);
            for (0..n) |i| {
                try std.testing.expectApproxEqAbs(acc_ref[i], acc_hoisted[i], 1e-4);
            }
        }
    }
    comptime {
        std.debug.assert(!isComptimeRotationQuant(.f32));
        std.debug.assert(!isComptimeRotationQuant(.q8_0));
        std.debug.assert(!isComptimeRotationQuant(.nvfp4_ds_mla));
    }
}

test "unpackCodebookBlock matches scalar unpackIndices bit-for-bit across all bit widths" {
    inline for ([_]u3{ 2, 3, 4 }) |bits| {
        const data_bytes = comptime turboBlockBytes(bits) - 2;
        const levels: u8 = @as(u8, 1) << bits;
        const codebook = comptime lloydMaxCodebook(bits);
        var lcg: u32 = 0x1234_5678 ^ @as(u32, bits);

        for (0..12) |pat| {
            var indices: [turbo_block_size]u8 = undefined;
            for (&indices, 0..) |*idx, i| {
                idx.* = switch (pat) {
                    0 => 0,
                    1 => levels - 1,
                    2 => @intCast(i % levels),
                    3 => @intCast((levels - 1) - (i % levels)),
                    else => blk: {
                        lcg = lcg *% 1664525 +% 1013904223;
                        break :blk @intCast((lcg >> 24) & (levels - 1));
                    },
                };
            }

            var packed_buf: [data_bytes]u8 = undefined;
            packIndices(bits, &packed_buf, &indices);

            var ref_idx: [turbo_block_size]u8 = undefined;
            unpackIndices(bits, &packed_buf, &ref_idx);

            const got_dispatch = unpackCodebookBlock(bits, &packed_buf);
            const got_scalar = unpackCodebookBlockScalar(bits, &packed_buf);
            inline for (0..4) |qi| {
                const d_arr: [8]f32 = got_dispatch[qi];
                const s_arr: [8]f32 = got_scalar[qi];
                inline for (0..8) |j| {
                    const want_bits: u32 = @bitCast(codebook[ref_idx[qi * 8 + j]]);
                    try std.testing.expectEqual(want_bits, @as(u32, @bitCast(d_arr[j])));
                    try std.testing.expectEqual(want_bits, @as(u32, @bitCast(s_arr[j])));
                }
            }

            if (comptime has_x86_avx2) {
                const got_avx2 = unpackCodebookBlockAvx2(bits, &packed_buf);
                inline for (0..4) |qi| {
                    const a_arr: [8]f32 = got_avx2[qi];
                    inline for (0..8) |j| {
                        const want_bits: u32 = @bitCast(codebook[ref_idx[qi * 8 + j]]);
                        try std.testing.expectEqual(want_bits, @as(u32, @bitCast(a_arr[j])));
                    }
                }
            }
        }
    }
}

test "SIMD rotated KV dot and mulAccum match scalar unpackIndices across all 12 rotation types" {
    @setEvalBranchQuota(20000);
    const rot_types = [_]KvQuantType{
        .turbo2,  .turbo3,  .turbo4,
        .planar2, .planar3, .planar4,
        .iso2,    .iso3,    .iso4,
        .rotor2,  .rotor3,  .rotor4,
    };
    const lens = [_]usize{ 13, 32, 40, 64, 128 };

    inline for (rot_types) |kt| {
        const spec = comptime rotationSpec(kt).?;
        const bb = comptime turboBlockBytes(spec.bits);
        const data_bytes = comptime bb - 2;
        const codebook = comptime lloydMaxCodebook(spec.bits);

        inline for (lens) |n| {
            const rot_len = comptime rotatedLen(n);
            const nb = comptime @divCeil(n, turbo_block_size);
            const kv_bytes = comptime kvSliceBytes(kt, n);

            var q: [n]f32 = undefined;
            for (&q, 0..) |*x, i| x.* = @sin(@as(f32, @floatFromInt(i)) * 0.41) * 0.25;
            var q_rot: [rot_len]f32 = undefined;
            rotateQueryBlocks(kt, &q_rot, &q, n);

            var src: [n]f32 = undefined;
            for (&src, 0..) |*x, i| x.* = @cos(@as(f32, @floatFromInt(i)) * 0.31) * 1.1;
            var buf: [kv_bytes]u8 = undefined;
            kvStore(&buf, &src, n, kt);

            // Force zero norm on block 1 when present to verify skip parity.
            if (nb > 1) @memset(buf[bb .. bb * 2], 0);

            var ref_dot: f32 = 0.0;
            var ref_acc: [rot_len]f32 = @splat(0.125);
            var got_acc: [rot_len]f32 = @splat(0.125);
            const weight: f32 = 0.37;

            for (0..nb) |blk| {
                const base = blk * turbo_block_size;
                const bp = buf[blk * bb ..].ptr;
                const norm: f32 = @floatCast(@as(f16, @bitCast(@as(*align(1) const u16, @ptrCast(bp)).*)));
                if (norm == 0) continue;

                var idx: [turbo_block_size]u8 = undefined;
                unpackIndices(spec.bits, bp[2..][0..data_bytes], &idx);

                var blk_dot: f32 = 0.0;
                const wn = weight * norm;
                for (0..turbo_block_size) |i| {
                    const c = codebook[idx[i]];
                    blk_dot = @mulAdd(f32, q_rot[base + i], c, blk_dot);
                    ref_acc[base + i] = @mulAdd(f32, c, wn, ref_acc[base + i]);
                }
                ref_dot += norm * blk_dot;
            }

            const got_dot = kvDotPrerotatedComptime(kt, &q_rot, &buf, n);
            try std.testing.expectApproxEqAbs(ref_dot, got_dot, 1e-5);

            kvMulAccumRotatedComptime(kt, &got_acc, weight, &buf, n);
            for (0..rot_len) |i| {
                try std.testing.expectApproxEqAbs(ref_acc[i], got_acc[i], 1e-5);
            }
        }
    }
}
