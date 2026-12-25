//! CPU GEMV kernels for FP8 quantization formats.
//! FP8_E4M3 (4 exponent, 3 mantissa) and FP8_E5M2 (5 exponent, 2 mantissa).
//! 4-row batching with V8 SIMD, matching the F32/F16/BF16 kernel structure.

const quant = @import("../../../ops/quant.zig");
const sparsity = @import("activation_sparsity.zig");
const common = @import("gemv_common.zig");
const V8 = common.V8;
const V8u = common.V8u;
const V8u16 = common.V8u16;
const V8u32 = common.V8u32;
const V8f16 = common.V8f16;
const sparse_chunk = common.elem_sparse_chunk;

/// Zero-LUT bit-exact FP8 E5M2 -> V8 f32: shift 8 bits left into binary16 and widen.
inline fn fp8e5m2ToV8(w: [*]const u8) V8 {
    const b: V8u = w[0..8].*;
    const h: V8u16 = @as(V8u16, b) << @splat(8);
    return @floatCast(@as(V8f16, @bitCast(h)));
}

inline fn fp8e5m2Scalar(w: [*]const u8) f32 {
    const h: u16 = @as(u16, w[0]) << 8;
    return @floatCast(@as(f16, @bitCast(h)));
}

/// Zero-LUT bit-exact FP8 E4M3FN -> V8 f32 via binary16 bias shift * 256 and NaN select.
inline fn fp8e4m3ToV8(w: [*]const u8) V8 {
    const b: V8u = w[0..8].*;
    const b16: V8u16 = b;
    const h: V8u16 = ((b16 & @as(V8u16, @splat(0x80))) << @splat(8)) |
        ((b16 & @as(V8u16, @splat(0x7F))) << @splat(7));
    const val: V8 = @as(V8, @floatCast(@as(V8f16, @bitCast(h)))) * @as(V8, @splat(256.0));
    const is_nan = (b & @as(V8u, @splat(0x7F))) == @as(V8u, @splat(0x7F));
    const nan_bits: V8u32 = (@as(V8u32, b & @as(V8u, @splat(0x80))) << @splat(24)) | @as(V8u32, @splat(0x7FC00000));
    return @select(f32, is_nan, @as(V8, @bitCast(nan_bits)), val);
}

inline fn fp8e4m3Scalar(w: [*]const u8) f32 {
    const b = w[0];
    if ((b & 0x7F) == 0x7F) {
        return @bitCast((@as(u32, b & 0x80) << 24) | 0x7FC00000);
    }
    const h: u16 = ((@as(u16, b) & 0x80) << 8) | ((@as(u16, b) & 0x7F) << 7);
    return @as(f32, @floatCast(@as(f16, @bitCast(h)))) * 256.0;
}

/// FP8 E4M3 encoding for 1.0: sign=0, exp=0111=7, mant=000 -> 2^(7-7) * 1.0 = 1.0.
const fp8_e4m3_one: u8 = 0x38;
/// FP8 E4M3 encoding for 2.0: sign=0, exp=1000=8, mant=000 -> 2^(8-7) * 1.0 = 2.0.
const fp8_e4m3_two: u8 = 0x40;
/// FP8 E4M3 encoding for 0.5: sign=0, exp=0110=6, mant=000 -> 2^(6-7) * 1.0 = 0.5.
const fp8_e4m3_half: u8 = 0x30;
/// FP8 E5M2 encoding for 1.0: sign=0, exp=01111=15, mant=00 -> 2^(15-15) * 1.0 = 1.0.
const fp8_e5m2_one: u8 = 0x3C;
/// FP8 E5M2 encoding for 2.0: sign=0, exp=10000=16, mant=00 -> 2^(16-15) * 1.0 = 2.0.
const fp8_e5m2_two: u8 = 0x40;
/// FP8 E5M2 encoding for 0.5: sign=0, exp=01110=14, mant=00 -> 2^(14-15) * 1.0 = 0.5.
const fp8_e5m2_half: u8 = 0x38;

/// FP8_E4M3 GEMV using a caller-computed BlockMask.
pub fn gemvFP8_E4M3Masked(x: [*]const f32, w: [*]const u8, y: [*]f32, n: usize, k: usize, mask: *const sparsity.BlockMask) void {
    common.gemvElem32Masked(u8, 4, fp8e4m3ToV8, fp8e4m3Scalar, x, w, y, n, k, mask);
}

/// FP8_E5M2 GEMV using a caller-computed BlockMask.
pub fn gemvFP8_E5M2Masked(x: [*]const f32, w: [*]const u8, y: [*]f32, n: usize, k: usize, mask: *const sparsity.BlockMask) void {
    common.gemvElem32Masked(u8, 4, fp8e5m2ToV8, fp8e5m2Scalar, x, w, y, n, k, mask);
}

/// FP8_E4M3: 1 byte per element (4 exponent, 3 mantissa, bias=7).
pub fn gemvFP8_E4M3(x: [*]const f32, w: [*]const u8, y: [*]f32, n: usize, k: usize) void {
    const nb = (k + sparse_chunk - 1) / sparse_chunk;
    const mask = sparsity.blockMask(x, nb, sparse_chunk, k);
    gemvFP8_E4M3Masked(x, w, y, n, k, &mask);
}

/// FP8_E5M2: 1 byte per element (5 exponent, 2 mantissa, bias=15).
pub fn gemvFP8_E5M2(x: [*]const f32, w: [*]const u8, y: [*]f32, n: usize, k: usize) void {
    const nb = (k + sparse_chunk - 1) / sparse_chunk;
    const mask = sparsity.blockMask(x, nb, sparse_chunk, k);
    gemvFP8_E5M2Masked(x, w, y, n, k, &mask);
}

const std = @import("std");

test "gemvFP8_E4M3 identity" {
    var w: [8]u8 = undefined;
    w[0] = fp8_e4m3_two; // 2.0
    for (1..8) |i| w[i] = fp8_e4m3_half; // 0.5 (won't contribute)
    var x = [_]f32{ 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0 };
    var y: [1]f32 = undefined;
    gemvFP8_E4M3(&x, &w, &y, 1, 8);
    try std.testing.expectApproxEqAbs(@as(f32, 2.0), y[0], 1e-6);
}

test "gemvFP8_E4M3 dot product" {
    var w: [2 * 16]u8 = undefined;
    for (&w) |*b| b.* = fp8_e4m3_one;
    var x: [16]f32 = undefined;
    for (&x) |*v| v.* = 1.0;
    var y: [2]f32 = undefined;
    gemvFP8_E4M3(&x, &w, &y, 2, 16);
    try std.testing.expectApproxEqAbs(@as(f32, 16.0), y[0], 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, 16.0), y[1], 1e-5);
}

test "gemvFP8_E4M3 zero input" {
    var w: [3 * 8]u8 = undefined;
    for (&w) |*b| b.* = fp8_e4m3_two; // Non-zero weights
    var x: [8]f32 = undefined;
    for (&x) |*v| v.* = 0.0;
    var y: [3]f32 = .{ 999.0, 999.0, 999.0 };
    gemvFP8_E4M3(&x, &w, &y, 3, 8);
    for (0..3) |i| try std.testing.expectApproxEqAbs(@as(f32, 0.0), y[i], 1e-6);
}

test "gemvFP8_E4M3 non-aligned k" {
    var w: [13]u8 = undefined;
    for (&w) |*b| b.* = fp8_e4m3_half;
    var x: [13]f32 = undefined;
    for (&x) |*v| v.* = 1.0;
    var y: [1]f32 = undefined;
    gemvFP8_E4M3(&x, &w, &y, 1, 13);
    try std.testing.expectApproxEqAbs(@as(f32, 6.5), y[0], 1e-5);
}

test "gemvFP8_E5M2 identity" {
    var w: [8]u8 = undefined;
    w[0] = fp8_e5m2_two; // 2.0
    for (1..8) |i| w[i] = fp8_e5m2_half; // 0.5 (won't contribute)
    var x = [_]f32{ 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0 };
    var y: [1]f32 = undefined;
    gemvFP8_E5M2(&x, &w, &y, 1, 8);
    try std.testing.expectApproxEqAbs(@as(f32, 2.0), y[0], 1e-6);
}

test "gemvFP8_E5M2 dot product" {
    var w: [2 * 16]u8 = undefined;
    for (&w) |*b| b.* = fp8_e5m2_one;
    var x: [16]f32 = undefined;
    for (&x) |*v| v.* = 1.0;
    var y: [2]f32 = undefined;
    gemvFP8_E5M2(&x, &w, &y, 2, 16);
    try std.testing.expectApproxEqAbs(@as(f32, 16.0), y[0], 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, 16.0), y[1], 1e-5);
}

test "gemvFP8_E5M2 non-aligned k" {
    var w: [13]u8 = undefined;
    for (&w) |*b| b.* = fp8_e5m2_half;
    var x: [13]f32 = undefined;
    for (&x) |*v| v.* = 1.0;
    var y: [1]f32 = undefined;
    gemvFP8_E5M2(&x, &w, &y, 1, 13);
    try std.testing.expectApproxEqAbs(@as(f32, 6.5), y[0], 1e-5);
}

test "fuzz: all gemv_fp8 functions" {
    try std.testing.fuzz({}, struct {
        fn f(_: void, smith: *std.testing.Smith) !void {
            const k_choices = [_]usize{ 8, 9, 13, 16, 24, 32 };
            const n_raw = smith.valueWithHash(u8, 0);
            const k_idx = smith.valueWithHash(u8, 1);
            const n: usize = @as(usize, n_raw % 8) + 1;
            const k: usize = k_choices[k_idx % k_choices.len];

            var x_buf: [32]f32 = undefined;
            var w_buf: [8 * 32]u8 = undefined;
            var y_buf: [8]f32 = undefined;

            for (0..k) |i| {
                const bits = smith.valueWithHash(u32, @as(u32, @intCast(i)) +% 100);
                const raw: f32 = @bitCast(bits);
                x_buf[i] = if (std.math.isFinite(raw)) raw else 0.0;
            }
            for (0..n * k) |i| {
                w_buf[i] = smith.valueWithHash(u8, @as(u32, @intCast(i)) +% 1000);
            }

            @memset(y_buf[0..n], 0.0);
            gemvFP8_E4M3(&x_buf, &w_buf, &y_buf, n, k);
            for (0..n) |i| _ = y_buf[i];

            @memset(y_buf[0..n], 0.0);
            gemvFP8_E5M2(&x_buf, &w_buf, &y_buf, n, k);
            for (0..n) |i| _ = y_buf[i];
        }
    }.f, .{});
}

/// MXFP8 GEMV: FP8 E4M3 weights with E8M0 per-tile block scales.
/// Scale tensor shape: [n_rows/group, n_cols/group] with group_size=128.
/// y[n] = Σ fp8_to_f32(w[r][c]) * e8m0_to_f32(scale[r/128][c/128]) * x[c]
pub fn gemvMXFP8(
    x: [*]const f32,
    w: [*]const u8,
    scale: [*]const u8,
    y: [*]f32,
    n: usize,
    k: usize,
    scale_cols: usize,
) void {
    const group_size: usize = 128;
    const n_col_groups = (k + group_size - 1) / group_size;
    std.debug.assert(scale_cols == n_col_groups);

    for (0..n) |row| {
        var sum: f32 = 0.0;
        const row_group = row / group_size;
        const w_row = w + row * k;

        for (0..n_col_groups) |cg| {
            const col_start = cg * group_size;
            const col_end = @min(col_start + group_size, k);
            const s = quant.e8m0ToF32(scale[row_group * n_col_groups + cg]);
            if (s == 0.0) continue;

            var acc: V8 = common.v8zero;
            var c = col_start;
            while (c + 8 <= col_end) : (c += 8) {
                const xv: V8 = x[c..][0..8].*;
                acc = @mulAdd(V8, xv, fp8e4m3ToV8(w_row + c), acc);
            }
            var block_sum: f32 = @reduce(.Add, acc);
            while (c < col_end) : (c += 1) {
                block_sum = @mulAdd(f32, x[c], fp8e4m3Scalar(w_row + c), block_sum);
            }
            sum = @mulAdd(f32, block_sum, s, sum);
        }
        y[row] = sum;
    }
}
