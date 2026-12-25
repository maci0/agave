//! CPU GEMV kernels for 4-bit floating-point formats.
//! MXFP4 (E2M1 microscaling) and NVFP4 (FP8 E4M3 block scale).
//! 2-row batched to share x-vector cache reads.

const std = @import("std");
const quant = @import("../../../ops/quant.zig");
const sparsity = @import("activation_sparsity.zig");
const prefetch = @import("prefetch.zig");

const V8 = @Vector(8, f32);
const v8zero: V8 = @splat(0.0);
const V8u = @Vector(8, u8);

const mxfp4_f32: [16]f32 = .{
    0.0,  0.5,  1.0,  1.5,  2.0,  3.0,  4.0,  6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
};

inline fn mxfp4Lookup8(raw: V8u, comptime is_hi: bool) V8 {
    var out: V8 = undefined;
    inline for (0..8) |i| {
        const nib = if (is_hi) (raw[i] >> 4) else (raw[i] & 0x0F);
        out[i] = mxfp4_f32[nib];
    }
    return out;
}

/// MXFP4 GEMV: 32 values per block, 17 bytes (1 E8M0 scale + 16 nibble-packed bytes).
/// 4-row batched with V8 SIMD, prefetch, factored block scale, and caller-computed BlockMask.
pub fn gemvMXFP4Masked(x: [*]const f32, w: [*]const u8, y: [*]f32, n: usize, k: usize, mask: *const sparsity.BlockMask) void {
    const bpb = quant.mxfp4_block_bytes; // 17
    const qk: usize = quant.quant_block_elems; // 32
    const nb = (k + qk - 1) / qk;
    const row_bytes = nb * bpb;
    const half_qk = qk / 2; // 16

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
            const d0 = quant.e8m0ToF32(bp0[0]);
            const d1 = quant.e8m0ToF32(bp1[0]);
            const d2 = quant.e8m0ToF32(bp2[0]);
            const d3 = quant.e8m0ToF32(bp3[0]);
            const bk = b * qk;

            if (bk + qk - 1 < k) {
                const x0: V8 = x[bk..][0..8].*;
                const x1: V8 = x[bk + 8 ..][0..8].*;
                const x2: V8 = x[bk + 16 ..][0..8].*;
                const x3: V8 = x[bk + 24 ..][0..8].*;
                inline for (.{ .{ bp0, &acc0, d0 }, .{ bp1, &acc1, d1 }, .{ bp2, &acc2, d2 }, .{ bp3, &acc3, d3 } }) |item| {
                    if (item[2] != 0.0) {
                        const bp = item[0];
                        const acc = item[1];
                        const raw0: V8u = bp[1..9].*;
                        const raw1: V8u = bp[9..17].*;
                        const block_v = @mulAdd(V8, x0, mxfp4Lookup8(raw0, false), @mulAdd(V8, x1, mxfp4Lookup8(raw1, false), @mulAdd(V8, x2, mxfp4Lookup8(raw0, true), x3 * mxfp4Lookup8(raw1, true))));
                        acc.* = @mulAdd(V8, block_v, @as(V8, @splat(item[2])), acc.*);
                    }
                }
            } else {
                for (0..half_qk) |j| {
                    const gi0 = bk + j;
                    const gi1 = bk + j + half_qk;
                    if (gi0 < k) {
                        const xv = x[gi0];
                        if (d0 != 0.0) acc0[0] = @mulAdd(f32, xv * mxfp4_f32[bp0[1 + j] & 0x0F], d0, acc0[0]);
                        if (d1 != 0.0) acc1[0] = @mulAdd(f32, xv * mxfp4_f32[bp1[1 + j] & 0x0F], d1, acc1[0]);
                        if (d2 != 0.0) acc2[0] = @mulAdd(f32, xv * mxfp4_f32[bp2[1 + j] & 0x0F], d2, acc2[0]);
                        if (d3 != 0.0) acc3[0] = @mulAdd(f32, xv * mxfp4_f32[bp3[1 + j] & 0x0F], d3, acc3[0]);
                    }
                    if (gi1 < k) {
                        const xv = x[gi1];
                        if (d0 != 0.0) acc0[0] = @mulAdd(f32, xv * mxfp4_f32[bp0[1 + j] >> 4], d0, acc0[0]);
                        if (d1 != 0.0) acc1[0] = @mulAdd(f32, xv * mxfp4_f32[bp1[1 + j] >> 4], d1, acc1[0]);
                        if (d2 != 0.0) acc2[0] = @mulAdd(f32, xv * mxfp4_f32[bp2[1 + j] >> 4], d2, acc2[0]);
                        if (d3 != 0.0) acc3[0] = @mulAdd(f32, xv * mxfp4_f32[bp3[1 + j] >> 4], d3, acc3[0]);
                    }
                }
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
            const d = quant.e8m0ToF32(bp[0]);
            if (d == 0.0) continue;
            const bk = b * qk;

            if (bk + qk - 1 < k) {
                const x0: V8 = x[bk..][0..8].*;
                const x1: V8 = x[bk + 8 ..][0..8].*;
                const x2: V8 = x[bk + 16 ..][0..8].*;
                const x3: V8 = x[bk + 24 ..][0..8].*;
                const raw0: V8u = bp[1..9].*;
                const raw1: V8u = bp[9..17].*;
                const block_v = @mulAdd(V8, x0, mxfp4Lookup8(raw0, false), @mulAdd(V8, x1, mxfp4Lookup8(raw1, false), @mulAdd(V8, x2, mxfp4Lookup8(raw0, true), x3 * mxfp4Lookup8(raw1, true))));
                acc = @mulAdd(V8, block_v, @as(V8, @splat(d)), acc);
            } else {
                var sum_s: f32 = 0.0;
                for (0..half_qk) |j| {
                    const byte = bp[1 + j];
                    const gi0 = bk + j;
                    const gi1 = bk + j + half_qk;
                    if (gi0 < k) sum_s = @mulAdd(f32, x[gi0] * mxfp4_f32[byte & 0x0F], d, sum_s);
                    if (gi1 < k) sum_s = @mulAdd(f32, x[gi1] * mxfp4_f32[byte >> 4], d, sum_s);
                }
                acc[0] += sum_s;
            }
        }
        y[row] = @reduce(.Add, acc);
    }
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
    const bpb = quant.nvfp4_block_bytes;
    const qk = quant.nvfp4_block_elems;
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
            const scale0 = quant.fp8e4m3ToF32(bp0[0]);
            const scale1 = quant.fp8e4m3ToF32(bp1[0]);
            const scale2 = quant.fp8e4m3ToF32(bp2[0]);
            const scale3 = quant.fp8e4m3ToF32(bp3[0]);
            const bk = b * qk;
            if (bk + qk - 1 < k) {
                const x_lo: V8 = x[bk..][0..8].*;
                const x_hi: V8 = x[bk + 8 ..][0..8].*;
                inline for (.{ .{ bp0, &acc0, scale0 }, .{ bp1, &acc1, scale1 }, .{ bp2, &acc2, scale2 }, .{ bp3, &acc3, scale3 } }) |item| {
                    const bp = item[0];
                    const acc = item[1];
                    const raw: V8u = bp[1..9].*;
                    const block_v = @mulAdd(V8, x_lo, mxfp4Lookup8(raw, false), x_hi * mxfp4Lookup8(raw, true));
                    acc.* = @mulAdd(V8, block_v, @as(V8, @splat(item[2])), acc.*);
                }
            } else {
                for (0..qk / 2) |j| {
                    const gi0 = bk + j;
                    const gi1 = bk + j + qk / 2;
                    if (gi0 < k) {
                        const xv = x[gi0];
                        acc0[0] = @mulAdd(f32, xv * mxfp4_f32[bp0[1 + j] & 0x0F], scale0, acc0[0]);
                        acc1[0] = @mulAdd(f32, xv * mxfp4_f32[bp1[1 + j] & 0x0F], scale1, acc1[0]);
                        acc2[0] = @mulAdd(f32, xv * mxfp4_f32[bp2[1 + j] & 0x0F], scale2, acc2[0]);
                        acc3[0] = @mulAdd(f32, xv * mxfp4_f32[bp3[1 + j] & 0x0F], scale3, acc3[0]);
                    }
                    if (gi1 < k) {
                        const xv = x[gi1];
                        acc0[0] = @mulAdd(f32, xv * mxfp4_f32[bp0[1 + j] >> 4], scale0, acc0[0]);
                        acc1[0] = @mulAdd(f32, xv * mxfp4_f32[bp1[1 + j] >> 4], scale1, acc1[0]);
                        acc2[0] = @mulAdd(f32, xv * mxfp4_f32[bp2[1 + j] >> 4], scale2, acc2[0]);
                        acc3[0] = @mulAdd(f32, xv * mxfp4_f32[bp3[1 + j] >> 4], scale3, acc3[0]);
                    }
                }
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
            const scale = quant.fp8e4m3ToF32(bp[0]);
            const bk = b * qk;
            if (bk + qk - 1 < k) {
                const x_lo: V8 = x[bk..][0..8].*;
                const x_hi: V8 = x[bk + 8 ..][0..8].*;
                const raw: V8u = bp[1..9].*;
                const block_v = @mulAdd(V8, x_lo, mxfp4Lookup8(raw, false), x_hi * mxfp4Lookup8(raw, true));
                acc = @mulAdd(V8, block_v, @as(V8, @splat(scale)), acc);
            } else {
                for (0..qk / 2) |j| {
                    const byte = bp[1 + j];
                    const gi0 = bk + j;
                    const gi1 = bk + j + qk / 2;
                    if (gi0 < k) acc[0] = @mulAdd(f32, x[gi0] * mxfp4_f32[byte & 0x0F], scale, acc[0]);
                    if (gi1 < k) acc[0] = @mulAdd(f32, x[gi1] * mxfp4_f32[byte >> 4], scale, acc[0]);
                }
            }
        }
        y[row] = @reduce(.Add, acc);
    }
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
