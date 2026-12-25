//! CPU GEMV kernels for 4-bit floating-point formats.
//! MXFP4 (E2M1 microscaling) and NVFP4 (FP8 E4M3 block scale).
//! 2-row batched to share x-vector cache reads.

const std = @import("std");
const builtin = @import("builtin");
const quant = @import("../../../ops/quant.zig");
const sparsity = @import("activation_sparsity.zig");
const prefetch = @import("prefetch.zig");

const common = @import("gemv_common.zig");
const V8 = common.V8;
const v8zero = common.v8zero;
const V8u = common.V8u;
const V8i8 = common.V8i8;
const V16u = @Vector(16, u8);
const V16i8 = @Vector(16, i8);

const has_x86_avx = if (builtin.cpu.arch == .x86_64) std.Target.x86.featureSetHas(builtin.cpu.features, .avx) else false;
const has_x86_ssse3 = if (builtin.cpu.arch == .x86_64) std.Target.x86.featureSetHas(builtin.cpu.features, .ssse3) else false;
const has_aarch64_neon = if (builtin.cpu.arch == .aarch64) std.Target.aarch64.featureSetHas(builtin.cpu.features, .neon) else false;
const has_shuffle_lut = has_x86_avx or has_x86_ssse3 or has_aarch64_neon;

const mxfp4_f32: [16]f32 = .{
    0.0,  0.5,  1.0,  1.5,  2.0,  3.0,  4.0,  6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
};

/// Exact 2x-scaled E2M1 table in i8; multiply converted f32 lanes by 0.5 to recover `mxfp4_f32`.
const mxfp4_2x_v16: V16i8 = .{
    0, 1,  2,  3,  4,  6,  8,  12,
    0, -1, -2, -3, -4, -6, -8, -12,
};
const v8_half: V8 = @splat(0.5);

inline fn shuffleTable16(tbl: V16i8, idx: V16u) V16i8 {
    if (comptime has_x86_avx) {
        return asm ("vpshufb %[idx], %[tbl], %[out]"
            : [out] "=x" (-> V16i8),
            : [tbl] "x" (tbl),
              [idx] "x" (idx),
        );
    } else if (comptime has_x86_ssse3) {
        return asm ("pshufb %[idx], %[out]"
            : [out] "=x" (-> V16i8),
            : [tbl] "0" (tbl),
              [idx] "x" (idx),
        );
    } else if (comptime has_aarch64_neon) {
        return asm ("tbl %[out].16b, { %[tbl].16b }, %[idx].16b"
            : [out] "=w" (-> V16i8),
            : [tbl] "w" (tbl),
              [idx] "w" (idx),
        );
    } else {
        const tbl_arr: [16]i8 = tbl;
        const idx_arr: [16]u8 = idx;
        var out: [16]i8 = undefined;
        inline for (0..16) |i| out[i] = tbl_arr[idx_arr[i] & 0x0F];
        return out;
    }
}

inline fn mxfp4Lookup16(idx16: V16u) [2]V8 {
    const lut16 = shuffleTable16(mxfp4_2x_v16, idx16);
    const lo8: V8i8 = @shuffle(i8, lut16, undefined, [8]i32{ 0, 1, 2, 3, 4, 5, 6, 7 });
    const hi8: V8i8 = @shuffle(i8, lut16, undefined, [8]i32{ 8, 9, 10, 11, 12, 13, 14, 15 });
    return .{ @as(V8, @floatFromInt(lo8)) * v8_half, @as(V8, @floatFromInt(hi8)) * v8_half };
}

inline fn mxfp4Lookup8(raw: V8u, comptime is_hi: bool) V8 {
    if (comptime has_shuffle_lut) {
        const nib: V8u = if (is_hi) (raw >> common.shift4) else (raw & common.nib_mask);
        const idx16: V16u = @shuffle(u8, nib, @as(V8u, @splat(0)), [16]i32{ 0, 1, 2, 3, 4, 5, 6, 7, -1, -2, -3, -4, -5, -6, -7, -8 });
        const lut16 = shuffleTable16(mxfp4_2x_v16, idx16);
        const lo8: V8i8 = @shuffle(i8, lut16, undefined, [8]i32{ 0, 1, 2, 3, 4, 5, 6, 7 });
        return @as(V8, @floatFromInt(lo8)) * v8_half;
    }
    var out: V8 = undefined;
    inline for (0..8) |i| {
        const nib = if (is_hi) (raw[i] >> 4) else (raw[i] & 0x0F);
        out[i] = mxfp4_f32[nib];
    }
    return out;
}

inline fn dotE2M1Sub(
    comptime R: usize,
    comptime qk: usize,
    comptime skip_zero_scale: bool,
    x: [*]const f32,
    k: usize,
    bk: usize,
    bp: [R][*]const u8,
    scale: [R]f32,
    acc: *[R]V8,
) void {
    const half_qk = qk / 2;
    if (bk + qk - 1 < k) {
        if (comptime qk == 32) {
            const x0: V8 = x[bk..][0..8].*;
            const x1: V8 = x[bk + 8 ..][0..8].*;
            const x2: V8 = x[bk + 16 ..][0..8].*;
            const x3: V8 = x[bk + 24 ..][0..8].*;
            inline for (0..R) |r| {
                if (!skip_zero_scale or scale[r] != 0.0) {
                    const block_v = if (comptime has_shuffle_lut) blk: {
                        const raw16: V16u = bp[r][1..17].*;
                        const w_lo = mxfp4Lookup16(raw16 & @as(V16u, @splat(0x0F)));
                        const w_hi = mxfp4Lookup16(raw16 >> @as(@Vector(16, u3), @splat(4)));
                        break :blk @mulAdd(V8, x0, w_lo[0], @mulAdd(V8, x1, w_lo[1], @mulAdd(V8, x2, w_hi[0], x3 * w_hi[1])));
                    } else blk: {
                        const raw0: V8u = bp[r][1..9].*;
                        const raw1: V8u = bp[r][9..17].*;
                        break :blk @mulAdd(V8, x0, mxfp4Lookup8(raw0, false), @mulAdd(V8, x1, mxfp4Lookup8(raw1, false), @mulAdd(V8, x2, mxfp4Lookup8(raw0, true), x3 * mxfp4Lookup8(raw1, true))));
                    };
                    acc[r] = @mulAdd(V8, block_v, @as(V8, @splat(scale[r])), acc[r]);
                }
            }
        } else {
            const x_lo: V8 = x[bk..][0..8].*;
            const x_hi: V8 = x[bk + 8 ..][0..8].*;
            inline for (0..R) |r| {
                if (!skip_zero_scale or scale[r] != 0.0) {
                    const raw: V8u = bp[r][1..9].*;
                    const block_v = if (comptime has_shuffle_lut) blk: {
                        const lo8: V8u = raw & common.nib_mask;
                        const hi8: V8u = raw >> common.shift4;
                        const idx16: V16u = @shuffle(u8, lo8, hi8, [16]i32{ 0, 1, 2, 3, 4, 5, 6, 7, -1, -2, -3, -4, -5, -6, -7, -8 });
                        const w = mxfp4Lookup16(idx16);
                        break :blk @mulAdd(V8, x_lo, w[0], x_hi * w[1]);
                    } else @mulAdd(V8, x_lo, mxfp4Lookup8(raw, false), x_hi * mxfp4Lookup8(raw, true));
                    acc[r] = @mulAdd(V8, block_v, @as(V8, @splat(scale[r])), acc[r]);
                }
            }
        }
    } else {
        for (0..half_qk) |j| {
            const gi0 = bk + j;
            const gi1 = bk + j + half_qk;
            if (gi0 < k) {
                const xv = x[gi0];
                inline for (0..R) |r| {
                    if (!skip_zero_scale or scale[r] != 0.0) acc[r][0] = @mulAdd(f32, xv * mxfp4_f32[bp[r][1 + j] & 0x0F], scale[r], acc[r][0]);
                }
            }
            if (gi1 < k) {
                const xv = x[gi1];
                inline for (0..R) |r| {
                    if (!skip_zero_scale or scale[r] != 0.0) acc[r][0] = @mulAdd(f32, xv * mxfp4_f32[bp[r][1 + j] >> 4], scale[r], acc[r][0]);
                }
            }
        }
    }
}

inline fn gemvE2M1Masked(
    comptime bpb: usize,
    comptime qk: usize,
    comptime skip_zero_scale: bool,
    comptime scaleFn: fn (u8) f32,
    x: [*]const f32,
    w: [*]const u8,
    y: [*]f32,
    n: usize,
    k: usize,
    mask: *const sparsity.BlockMask,
) void {
    const Ctx = struct { x: [*]const f32, w: [*]const u8, y: [*]f32, k: usize, mask: *const sparsity.BlockMask };
    common.gemvRowLoop(4, n, Ctx{ .x = x, .w = w, .y = y, .k = k, .mask = mask }, struct {
        inline fn run(comptime R: usize, row: usize, c: Ctx) void {
            const nb = (c.k + qk - 1) / qk;
            const row_bytes = nb * bpb;
            var acc: [R]V8 = @splat(v8zero);
            var rp: [R][*]const u8 = undefined;
            inline for (0..R) |r| rp[r] = c.w + (row + r) * row_bytes;
            for (0..nb) |b| {
                inline for (0..R) |r| prefetch.weightBlock(rp[r], b, bpb);
                prefetch.activation(c.x, (b + 1) * qk);
                if (c.mask.isSparse(b)) continue;
                var bp: [R][*]const u8 = undefined;
                var scale: [R]f32 = undefined;
                inline for (0..R) |r| {
                    bp[r] = rp[r] + b * bpb;
                    scale[r] = scaleFn(bp[r][0]);
                }
                dotE2M1Sub(R, qk, skip_zero_scale, c.x, c.k, b * qk, bp, scale, &acc);
            }
            inline for (0..R) |r| c.y[row + r] = @reduce(.Add, acc[r]);
        }
    }.run);
}

fn e8m0Scale(b: u8) f32 {
    return quant.e8m0ToF32(b);
}

fn fp8e4m3Scale(b: u8) f32 {
    return quant.fp8e4m3ToF32(b);
}

/// MXFP4 GEMV: 32 values per block, 17 bytes (1 E8M0 scale + 16 nibble-packed bytes).
/// 4-row batched with V8 SIMD, prefetch, factored block scale, and caller-computed BlockMask.
pub fn gemvMXFP4Masked(x: [*]const f32, w: [*]const u8, y: [*]f32, n: usize, k: usize, mask: *const sparsity.BlockMask) void {
    gemvE2M1Masked(quant.mxfp4_block_bytes, quant.quant_block_elems, true, e8m0Scale, x, w, y, n, k, mask);
}

/// MXFP4 GEMV: computes the sparsity mask once and delegates to `gemvMXFP4Masked`.
pub fn gemvMXFP4(x: [*]const f32, w: [*]const u8, y: [*]f32, n: usize, k: usize) void {
    const qk: usize = quant.quant_block_elems;
    const nb = (k + qk - 1) / qk;
    const mask = sparsity.blockMask(x, nb, qk, k);
    gemvMXFP4Masked(x, w, y, n, k, &mask);
}

/// NVFP4: 16-element blocks with FP8 E4M3 block scale (9 bytes per block).
/// 4-row batched with V8 SIMD, prefetch, factored block scale, and caller-computed BlockMask.
pub fn gemvNVFP4Masked(x: [*]const f32, w: [*]const u8, y: [*]f32, n: usize, k: usize, mask: *const sparsity.BlockMask) void {
    gemvE2M1Masked(quant.nvfp4_block_bytes, quant.nvfp4_block_elems, false, fp8e4m3Scale, x, w, y, n, k, mask);
}

/// NVFP4 GEMV: computes the sparsity mask once and delegates to `gemvNVFP4Masked`.
pub fn gemvNVFP4(x: [*]const f32, w: [*]const u8, y: [*]f32, n: usize, k: usize) void {
    const qk = quant.nvfp4_block_elems;
    const nb = (k + qk - 1) / qk;
    const mask = sparsity.blockMask(x, nb, qk, k);
    gemvNVFP4Masked(x, w, y, n, k, &mask);
}

test "gemvMXFP4 uniform weights" {
    // 2x32 GEMV. E8M0 scale=127 → 2^0 = 1.0.
    // All nibbles=2 → mxfp4Lookup(2)=1.0. x = all 1.0.
    // MXFP4 block: 32 elements, 17 bytes (1 E8M0 scale + 16 nibble-packed bytes).
    // y[i] = 1.0 * 32 * 1.0 = 32.0
    const bpb = quant.mxfp4_block_bytes; // 17
    var w: [2 * bpb]u8 = undefined;
    for (0..2) |r| {
        const base = r * bpb;
        w[base] = 127; // e8m0(127) = 1.0
        for (1..17) |i| w[base + i] = 0x22; // lo=2 (1.0), hi=2 (1.0)
    }
    var x: [32]f32 = undefined;
    for (&x) |*v| v.* = 1.0;
    var y: [2]f32 = undefined;
    gemvMXFP4(&x, &w, &y, 2, 32);
    for (0..2) |i| try std.testing.expectApproxEqAbs(@as(f32, 32.0), y[i], 1e-4);
}

test "gemvMXFP4 scale factor" {
    // 1x32. E8M0 scale=128 → 2^1 = 2.0. nibbles=1 → mxfp4Lookup(1)=0.5.
    // y = 2.0 * 32 * 0.5 = 32.0
    const bpb = quant.mxfp4_block_bytes;
    var w: [bpb]u8 = undefined;
    w[0] = 128; // e8m0(128) = 2.0
    for (1..17) |i| w[i] = 0x11; // lo=1 (0.5), hi=1 (0.5)
    var x: [32]f32 = undefined;
    for (&x) |*v| v.* = 1.0;
    var y: [1]f32 = undefined;
    gemvMXFP4(&x, &w, &y, 1, 32);
    try std.testing.expectApproxEqAbs(@as(f32, 32.0), y[0], 1e-4);
}

test "gemvNVFP4 uniform weights" {
    // 1x16 NVFP4: FP8 E4M3 scale=0x38 (1.0), nibbles=2 (1.0).
    // y = 1.0 * 16 * 1.0 = 16.0
    const bpb = quant.nvfp4_block_bytes; // 9
    var w: [bpb]u8 = undefined;
    w[0] = 0x38; // FP8 E4M3 1.0
    for (1..9) |i| w[i] = 0x22; // lo=2, hi=2
    var x: [16]f32 = undefined;
    for (&x) |*v| v.* = 1.0;
    var y: [1]f32 = undefined;
    gemvNVFP4(&x, &w, &y, 1, 16);
    try std.testing.expectApproxEqAbs(@as(f32, 16.0), y[0], 1e-4);
}

test "gemvNVFP4 multiple rows" {
    // 3x16 NVFP4: verify multi-row produces independent results.
    const bpb = quant.nvfp4_block_bytes;
    var w: [3 * bpb]u8 = undefined;
    for (0..3) |r| {
        const base = r * bpb;
        // Scale: FP8 E4M3 = 0x38 (1.0) for row 0, 0x40 (2.0) for row 1, 0x38 (1.0) for row 2
        w[base] = if (r == 1) 0x40 else 0x38;
        for (1..9) |i| w[base + i] = 0x22; // all nibbles=2 → mxfp4Lookup(2)=1.0
    }
    var x: [16]f32 = undefined;
    for (&x) |*v| v.* = 1.0;
    var y: [3]f32 = undefined;
    gemvNVFP4(&x, &w, &y, 3, 16);
    try std.testing.expectApproxEqAbs(@as(f32, 16.0), y[0], 1e-4); // scale=1.0, sum(1.0*16)
    try std.testing.expectApproxEqAbs(@as(f32, 32.0), y[1], 1e-4); // scale=2.0, sum(1.0*16)*2
    try std.testing.expectApproxEqAbs(@as(f32, 16.0), y[2], 1e-4);
}

test "gemvNVFP4 varying x" {
    // Verify correct element-to-weight correspondence with non-uniform x.
    // 1x16 NVFP4: all weights=1.0, x[i] = i+1 → y = sum(1..16) = 136.
    const bpb = quant.nvfp4_block_bytes;
    var w: [bpb]u8 = undefined;
    w[0] = 0x38; // FP8 E4M3 1.0
    for (1..9) |i| w[i] = 0x22; // all nibbles=2 → 1.0
    var x: [16]f32 = undefined;
    for (0..16) |i| x[i] = @floatFromInt(i + 1);
    var y: [1]f32 = undefined;
    gemvNVFP4(&x, &w, &y, 1, 16);
    // sum(1..16) = 16*17/2 = 136
    try std.testing.expectApproxEqAbs(@as(f32, 136.0), y[0], 1.0);
}

test "gemvMXFP4 varying x" {
    // Verify correct element-to-weight correspondence with non-uniform x.
    // 1x32 MXFP4: all weights=1.0, x[i] = i+1 → y = sum(1..32) = 528.
    const bpb = quant.mxfp4_block_bytes;
    var w: [bpb]u8 = undefined;
    w[0] = 127; // e8m0(127) = 1.0
    for (1..17) |i| w[i] = 0x22; // all nibbles=2 → 1.0
    var x: [32]f32 = undefined;
    for (0..32) |i| x[i] = @floatFromInt(i + 1);
    var y: [1]f32 = undefined;
    gemvMXFP4(&x, &w, &y, 1, 32);
    // sum(1..32) = 32*33/2 = 528
    try std.testing.expectApproxEqAbs(@as(f32, 528.0), y[0], 2.0);
}

test "fuzz: gemvMXFP4 gemvNVFP4" {
    try std.testing.fuzz({}, struct {
        fn f(_: void, smith: *std.testing.Smith) !void {
            // -- MXFP4: 2 rows, k=32 --
            {
                const bpb = quant.mxfp4_block_bytes; // 17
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
                gemvMXFP4(&x, &w, &y, n, qk);
                for (y) |v| try std.testing.expect(std.math.isFinite(v));
            }

            // -- NVFP4: 3 rows, k=16 --
            {
                const bpb = quant.nvfp4_block_bytes; // 9
                const qk = quant.nvfp4_block_elems; // 16
                const n = 3;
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
                // Clamp FP8 E4M3 scale to non-NaN (0x7F = NaN in E4M3).
                for (0..n) |r| {
                    if (w[r * bpb] == 0x7F or w[r * bpb] == 0xFF) w[r * bpb] = 0;
                }
                gemvNVFP4(&x, &w, &y, n, qk);
                for (y) |v| try std.testing.expect(std.math.isFinite(v));
            }
        }
    }.f, .{});
}

test "mxfp4Lookup8 and mxfp4Lookup16 match mxfp4_f32 for all nibbles" {
    const raw_a: V8u = .{ 0x80, 0x91, 0xA2, 0xB3, 0xC4, 0xD5, 0xE6, 0xF7 };
    const raw_b: V8u = .{ 0x08, 0x19, 0x2A, 0x3B, 0x4C, 0x5D, 0x6E, 0x7F };
    const lo_a: [8]f32 = mxfp4Lookup8(raw_a, false);
    const lo_b: [8]f32 = mxfp4Lookup8(raw_b, false);
    const hi_a: [8]f32 = mxfp4Lookup8(raw_a, true);
    const hi_b: [8]f32 = mxfp4Lookup8(raw_b, true);
    for (0..8) |i| {
        try std.testing.expectEqual(mxfp4_f32[raw_a[i] & 0x0F], lo_a[i]);
        try std.testing.expectEqual(mxfp4_f32[raw_b[i] & 0x0F], lo_b[i]);
        try std.testing.expectEqual(mxfp4_f32[raw_a[i] >> 4], hi_a[i]);
        try std.testing.expectEqual(mxfp4_f32[raw_b[i] >> 4], hi_b[i]);
    }

    const idx16: V16u = .{ 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15 };
    const p = mxfp4Lookup16(idx16);
    const p0: [8]f32 = p[0];
    const p1: [8]f32 = p[1];
    for (0..8) |i| {
        try std.testing.expectEqual(mxfp4_f32[i], p0[i]);
        try std.testing.expectEqual(mxfp4_f32[i + 8], p1[i]);
    }
}
