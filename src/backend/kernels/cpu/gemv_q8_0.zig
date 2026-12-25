//! CPU GEMV kernel for Q8_0 quantization.
//! 32 values per block, 34 bytes (f16 scale + 32 signed bytes).
//! 4-row batching with V8 SIMD and vector byte widening.

const std = @import("std");
const quant = @import("../../../ops/quant.zig");
const sparsity = @import("activation_sparsity.zig");
const prefetch = @import("prefetch.zig");
const V8 = @Vector(8, f32);
const v8zero: V8 = @splat(0.0);

/// Widen 8 packed i8 bytes into a V8 float vector via i8→i16→f32 SIMD chain.
inline fn widenI8(raw: @Vector(8, u8)) V8 {
    return @floatFromInt(@as(@Vector(8, i16), @intCast(@as(@Vector(8, i8), @bitCast(raw)))));
}

/// Q8_0 GEMV: y = W @ x. 4-row batched with V8 fused multiply-accumulate.
/// Uses a caller-computed BlockMask and defers @reduce to once per row.
pub fn gemvQ8_0Masked(x: [*]const f32, w: [*]const u8, y: [*]f32, n: usize, k: usize, mask: *const sparsity.BlockMask) void {
    const bpb = quant.q8_0_block_bytes;
    const qk = quant.quant_block_elems;
    const nb = (k + qk - 1) / qk;
    const row_bytes = nb * bpb;

    var row: usize = 0;
    while (row + 4 <= n) : (row += 4) {
        var sum0: V8 = v8zero;
        var sum1: V8 = v8zero;
        var sum2: V8 = v8zero;
        var sum3: V8 = v8zero;
        const rp0 = w + row * row_bytes;
        const rp1 = w + (row + 1) * row_bytes;
        const rp2 = w + (row + 2) * row_bytes;
        const rp3 = w + (row + 3) * row_bytes;

        for (0..nb) |b| {
            // See gemv_q4_0: non-temporal on the weight stream, temporal on the
            // activations, issued ahead of the sparse skip.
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
            const s0: f32 = @floatCast(@as(f16, @bitCast(std.mem.readInt(u16, bp0[0..2], .little))));
            const s1: f32 = @floatCast(@as(f16, @bitCast(std.mem.readInt(u16, bp1[0..2], .little))));
            const s2: f32 = @floatCast(@as(f16, @bitCast(std.mem.readInt(u16, bp2[0..2], .little))));
            const s3: f32 = @floatCast(@as(f16, @bitCast(std.mem.readInt(u16, bp3[0..2], .little))));
            const bk = b * qk;

            if (bk + qk - 1 < k) {
                var acc0: V8 = v8zero;
                var acc1: V8 = v8zero;
                var acc2: V8 = v8zero;
                var acc3: V8 = v8zero;
                inline for (0..4) |chunk| {
                    const off = chunk * 8;
                    const xv: V8 = x[bk + off ..][0..8].*;
                    acc0 = @mulAdd(V8, xv, widenI8(bp0[2 + off ..][0..8].*), acc0);
                    acc1 = @mulAdd(V8, xv, widenI8(bp1[2 + off ..][0..8].*), acc1);
                    acc2 = @mulAdd(V8, xv, widenI8(bp2[2 + off ..][0..8].*), acc2);
                    acc3 = @mulAdd(V8, xv, widenI8(bp3[2 + off ..][0..8].*), acc3);
                }
                sum0 = @mulAdd(V8, acc0, @as(V8, @splat(s0)), sum0);
                sum1 = @mulAdd(V8, acc1, @as(V8, @splat(s1)), sum1);
                sum2 = @mulAdd(V8, acc2, @as(V8, @splat(s2)), sum2);
                sum3 = @mulAdd(V8, acc3, @as(V8, @splat(s3)), sum3);
            } else {
                var acc0: V8 = v8zero;
                var acc1: V8 = v8zero;
                var acc2: V8 = v8zero;
                var acc3: V8 = v8zero;
                var i: usize = 0;
                while (i + 8 <= qk and bk + i + 7 < k) : (i += 8) {
                    const ki = bk + i;
                    const xv: V8 = x[ki..][0..8].*;
                    acc0 = @mulAdd(V8, xv, widenI8(bp0[2 + i ..][0..8].*), acc0);
                    acc1 = @mulAdd(V8, xv, widenI8(bp1[2 + i ..][0..8].*), acc1);
                    acc2 = @mulAdd(V8, xv, widenI8(bp2[2 + i ..][0..8].*), acc2);
                    acc3 = @mulAdd(V8, xv, widenI8(bp3[2 + i ..][0..8].*), acc3);
                }
                var tail0: f32 = 0.0;
                var tail1: f32 = 0.0;
                var tail2: f32 = 0.0;
                var tail3: f32 = 0.0;
                while (i < qk) : (i += 1) {
                    const ki = bk + i;
                    if (ki < k) {
                        const xv = x[ki];
                        tail0 = @mulAdd(f32, xv, @as(f32, @floatFromInt(@as(i8, @bitCast(bp0[2 + i])))), tail0);
                        tail1 = @mulAdd(f32, xv, @as(f32, @floatFromInt(@as(i8, @bitCast(bp1[2 + i])))), tail1);
                        tail2 = @mulAdd(f32, xv, @as(f32, @floatFromInt(@as(i8, @bitCast(bp2[2 + i])))), tail2);
                        tail3 = @mulAdd(f32, xv, @as(f32, @floatFromInt(@as(i8, @bitCast(bp3[2 + i])))), tail3);
                    }
                }
                sum0 = @mulAdd(V8, acc0, @as(V8, @splat(s0)), sum0);
                sum1 = @mulAdd(V8, acc1, @as(V8, @splat(s1)), sum1);
                sum2 = @mulAdd(V8, acc2, @as(V8, @splat(s2)), sum2);
                sum3 = @mulAdd(V8, acc3, @as(V8, @splat(s3)), sum3);
                sum0[0] = @mulAdd(f32, tail0, s0, sum0[0]);
                sum1[0] = @mulAdd(f32, tail1, s1, sum1[0]);
                sum2[0] = @mulAdd(f32, tail2, s2, sum2[0]);
                sum3[0] = @mulAdd(f32, tail3, s3, sum3[0]);
            }
        }
        y[row] = @reduce(.Add, sum0);
        y[row + 1] = @reduce(.Add, sum1);
        y[row + 2] = @reduce(.Add, sum2);
        y[row + 3] = @reduce(.Add, sum3);
    }

    // Single-row fallback for remaining rows (n % 4 != 0)
    while (row < n) : (row += 1) {
        var sum: V8 = v8zero;
        const rp = w + row * row_bytes;
        for (0..nb) |b| {
            prefetch.weightBlock(rp, b, bpb);
            prefetch.activation(x, (b + 1) * qk);
            if (mask.isSparse(b)) continue;
            const bp = rp + b * bpb;
            const s: f32 = @floatCast(@as(f16, @bitCast(std.mem.readInt(u16, bp[0..2], .little))));
            const bk = b * qk;
            if (bk + qk - 1 < k) {
                var acc: V8 = v8zero;
                inline for (0..4) |chunk| {
                    const off = chunk * 8;
                    const xv: V8 = x[bk + off ..][0..8].*;
                    acc = @mulAdd(V8, xv, widenI8(bp[2 + off ..][0..8].*), acc);
                }
                sum = @mulAdd(V8, acc, @as(V8, @splat(s)), sum);
            } else {
                var acc: V8 = v8zero;
                var i: usize = 0;
                while (i + 8 <= qk and bk + i + 7 < k) : (i += 8) {
                    const ki = bk + i;
                    const xv: V8 = x[ki..][0..8].*;
                    acc = @mulAdd(V8, xv, widenI8(bp[2 + i ..][0..8].*), acc);
                }
                var tail: f32 = 0.0;
                while (i < qk) : (i += 1) {
                    const ki = bk + i;
                    if (ki < k) tail = @mulAdd(f32, x[ki], @as(f32, @floatFromInt(@as(i8, @bitCast(bp[2 + i])))), tail);
                }
                sum = @mulAdd(V8, acc, @as(V8, @splat(s)), sum);
                sum[0] = @mulAdd(f32, tail, s, sum[0]);
            }
        }
        y[row] = @reduce(.Add, sum);
    }
}

/// Q8_0 GEMV: y = W @ x. Computes the sparsity mask once and delegates to `gemvQ8_0Masked`.
pub fn gemvQ8_0(x: [*]const f32, w: [*]const u8, y: [*]f32, n: usize, k: usize) void {
    const qk = quant.quant_block_elems;
    const nb = (k + qk - 1) / qk;
    const mask = sparsity.blockMask(x, nb, qk, k);
    gemvQ8_0Masked(x, w, y, n, k, &mask);
}

/// Tiled Q8_0 GEMM for `T` tokens over `n_rows` output rows: dequantizes each
/// weight block once and accumulates against `T` activation vectors in registers.
/// `x` has shape [T][n_in]; `y` has stride `y_stride` between token rows.
pub fn gemmQ8_0Rows(
    comptime T: usize,
    x: [*]const f32,
    w: [*]const u8,
    y: [*]f32,
    y_stride: usize,
    n_rows: usize,
    n_in: usize,
) void {
    const bpb = quant.q8_0_block_bytes;
    const qk = quant.quant_block_elems;
    const nb = (n_in + qk - 1) / qk;
    const row_bytes = nb * bpb;

    for (0..n_rows) |row| {
        var sum: [T]V8 = @splat(v8zero);
        const rp = w + row * row_bytes;
        for (0..nb) |b| {
            prefetch.weightBlock(rp, b, bpb);
            const bp = rp + b * bpb;
            const s: f32 = @floatCast(@as(f16, @bitCast(std.mem.readInt(u16, bp[0..2], .little))));
            const sv: V8 = @splat(s);
            const bk = b * qk;
            if (bk + qk - 1 < n_in) {
                var acc: [T]V8 = @splat(v8zero);
                inline for (0..4) |chunk| {
                    const off = chunk * 8;
                    const wv = widenI8(bp[2 + off ..][0..8].*);
                    inline for (0..T) |t| {
                        const xv: V8 = x[t * n_in + bk + off ..][0..8].*;
                        acc[t] = @mulAdd(V8, xv, wv, acc[t]);
                    }
                }
                inline for (0..T) |t| sum[t] = @mulAdd(V8, acc[t], sv, sum[t]);
            } else {
                var acc: [T]V8 = @splat(v8zero);
                var i: usize = 0;
                while (i + 8 <= qk and bk + i + 7 < n_in) : (i += 8) {
                    const ki = bk + i;
                    const wv = widenI8(bp[2 + i ..][0..8].*);
                    inline for (0..T) |t| {
                        const xv: V8 = x[t * n_in + ki ..][0..8].*;
                        acc[t] = @mulAdd(V8, xv, wv, acc[t]);
                    }
                }
                var tail: [T]f32 = @splat(0.0);
                while (i < qk) : (i += 1) {
                    const ki = bk + i;
                    if (ki < n_in) {
                        const w_s: f32 = @floatFromInt(@as(i8, @bitCast(bp[2 + i])));
                        inline for (0..T) |t| tail[t] = @mulAdd(f32, x[t * n_in + ki], w_s, tail[t]);
                    }
                }
                inline for (0..T) |t| {
                    sum[t] = @mulAdd(V8, acc[t], sv, sum[t]);
                    sum[t][0] = @mulAdd(f32, tail[t], s, sum[t][0]);
                }
            }
        }
        inline for (0..T) |t| y[t * y_stride + row] = @reduce(.Add, sum[t]);
    }
}

test "gemvQ8_0 uniform weights" {
    // 4 rows, k=32 (one block per row). scale=1.0, all quant values = 1.
    // x = all 1.0 → each y[i] = 1.0 * 32 * 1 = 32.0
    const bpb = quant.q8_0_block_bytes; // 34
    var w: [4 * bpb]u8 = undefined;
    for (0..4) |r| {
        const base = r * bpb;
        // f16(1.0) = 0x3C00 little-endian
        w[base] = 0x00;
        w[base + 1] = 0x3C;
        for (0..32) |i| w[base + 2 + i] = 1; // i8(1) = u8(1)
    }
    var x: [32]f32 = undefined;
    for (&x) |*v| v.* = 1.0;
    var y: [4]f32 = undefined;
    gemvQ8_0(&x, &w, &y, 4, 32);
    for (0..4) |i| try std.testing.expectApproxEqAbs(@as(f32, 32.0), y[i], 0.01);
}

test "gemvQ8_0 scale factor" {
    // 1 row, k=32, scale=2.0, all quant values = 3.
    // x = all 1.0 → y[0] = 2.0 * 32 * 3 = 192.0
    const bpb = quant.q8_0_block_bytes;
    var w: [bpb]u8 = undefined;
    // f16(2.0) = 0x4000 little-endian
    w[0] = 0x00;
    w[1] = 0x40;
    for (0..32) |i| w[2 + i] = 3; // i8(3)
    var x: [32]f32 = undefined;
    for (&x) |*v| v.* = 1.0;
    var y: [1]f32 = undefined;
    gemvQ8_0(&x, &w, &y, 1, 32);
    try std.testing.expectApproxEqAbs(@as(f32, 192.0), y[0], 0.01);
}

test "gemvQ8_0 negative quant values" {
    // 1 row, k=32, scale=1.0, quant values alternate +1/-1.
    // x = all 1.0 → y[0] = 1.0 * (16*1 + 16*(-1)) = 0.0
    const bpb = quant.q8_0_block_bytes;
    var w: [bpb]u8 = undefined;
    w[0] = 0x00;
    w[1] = 0x3C; // f16(1.0)
    for (0..32) |i| {
        // Alternating +1 / -1 as i8: 1 = 0x01, -1 = 0xFF
        w[2 + i] = if (i % 2 == 0) 1 else @bitCast(@as(i8, -1));
    }
    var x: [32]f32 = undefined;
    for (&x) |*v| v.* = 1.0;
    var y: [1]f32 = undefined;
    gemvQ8_0(&x, &w, &y, 1, 32);
    try std.testing.expectApproxEqAbs(@as(f32, 0.0), y[0], 0.01);
}

test "fuzz: gemvQ8_0" {
    try std.testing.fuzz({}, struct {
        fn f(_: void, smith: *std.testing.Smith) !void {
            const bpb = quant.q8_0_block_bytes; // 34
            const qk = quant.quant_block_elems; // 32
            const n = 5;
            const k = qk;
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
                const scale_raw = std.mem.readInt(u16, w[base..][0..2], .little);
                if (scale_raw & 0x7C00 == 0x7C00) {
                    w[base] = 0;
                    w[base + 1] = 0;
                }
            }
            gemvQ8_0(&x, &w, &y, n, k);
            for (y) |v| try std.testing.expect(std.math.isFinite(v));
        }
    }.f, .{});
}
