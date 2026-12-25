//! CPU GEMV kernel for TQ2_0 (ternary 2-bit) quantization.
//! 256 values per block, 66 bytes: f16 scale (2) + qs[64] (packed 2-bit values).
//! Packing: 4 ternary values per byte, 2 bits each (bits 0-1, 2-3, 4-5, 6-7).
//! Values: 0→-1, 1→0, 2→+1 (3 undefined). Dequant: (q - 1) * scale.
//! struct block_tq2_0 { uint8_t qs[64]; ggml_half d; } // llama.cpp layout

const std = @import("std");
const sparsity = @import("activation_sparsity.zig");
const quant = @import("../../../ops/quant.zig");
const prefetch = @import("prefetch.zig");

/// Number of quantized elements (ternary values) packed into one TQ2_0 block.
pub const block_elems: usize = 256;
/// Byte size of one TQ2_0 block: 64 bytes packed qs + 2-byte f16 scale.
pub const block_bytes: usize = 66;
const scale_bytes: usize = 2;
const qs_bytes: usize = 64; // 256 x 2 bits / 8

const V8 = @Vector(8, f32);
const v8zero: V8 = @splat(0.0);
const V8u = @Vector(8, u8);
const V8i16 = @Vector(8, i16);
const q2_shuffle: @Vector(8, i32) = .{ 0, 0, 0, 0, 1, 1, 1, 1 };
const q2_shifts: @Vector(8, u3) = .{ 0, 2, 4, 6, 0, 2, 4, 6 };
const q2_mask: V8u = @splat(0x03);
const q2_bias: V8i16 = @splat(-1);

inline fn unpackTQ2_8(qs: [*]const u8) V8 {
    const b: @Vector(2, u8) = qs[0..2].*;
    const rep: V8u = @shuffle(u8, b, b, q2_shuffle);
    const q: V8u = (rep >> q2_shifts) & q2_mask;
    return @floatFromInt(@as(V8i16, @intCast(q)) + q2_bias);
}

/// TQ2_0 GEMV using a caller-computed BlockMask.
/// 4-row batched with V8 SIMD unpack, factored block scale, and deferred @reduce.
pub fn gemvTQ2_0Masked(x: [*]const f32, w: [*]const u8, y: [*]f32, n: usize, k: usize, mask: *const sparsity.BlockMask) void {
    const nb = (k + block_elems - 1) / block_elems;
    const row_bytes = nb * block_bytes;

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
            prefetch.weightBlock(rp0, b, block_bytes);
            prefetch.weightBlock(rp1, b, block_bytes);
            prefetch.weightBlock(rp2, b, block_bytes);
            prefetch.weightBlock(rp3, b, block_bytes);
            prefetch.activation(x, (b + 1) * block_elems);
            if (mask.isSparse(b)) continue;

            const bk = b * block_elems;
            const bp0 = rp0 + b * block_bytes;
            const bp1 = rp1 + b * block_bytes;
            const bp2 = rp2 + b * block_bytes;
            const bp3 = rp3 + b * block_bytes;
            const s0: f32 = @floatCast(@as(f16, @bitCast(std.mem.readInt(u16, bp0[0..2], .little))));
            const s1: f32 = @floatCast(@as(f16, @bitCast(std.mem.readInt(u16, bp1[0..2], .little))));
            const s2: f32 = @floatCast(@as(f16, @bitCast(std.mem.readInt(u16, bp2[0..2], .little))));
            const s3: f32 = @floatCast(@as(f16, @bitCast(std.mem.readInt(u16, bp3[0..2], .little))));

            if (bk + block_elems - 1 < k) {
                var qd0: V8 = v8zero;
                var qd1: V8 = v8zero;
                var qd2: V8 = v8zero;
                var qd3: V8 = v8zero;
                for (0..32) |chunk| {
                    const xv: V8 = x[bk + chunk * 8 ..][0..8].*;
                    const qo = scale_bytes + chunk * 2;
                    qd0 = @mulAdd(V8, xv, unpackTQ2_8(bp0 + qo), qd0);
                    qd1 = @mulAdd(V8, xv, unpackTQ2_8(bp1 + qo), qd1);
                    qd2 = @mulAdd(V8, xv, unpackTQ2_8(bp2 + qo), qd2);
                    qd3 = @mulAdd(V8, xv, unpackTQ2_8(bp3 + qo), qd3);
                }
                acc0 = @mulAdd(V8, qd0, @as(V8, @splat(s0)), acc0);
                acc1 = @mulAdd(V8, qd1, @as(V8, @splat(s1)), acc1);
                acc2 = @mulAdd(V8, qd2, @as(V8, @splat(s2)), acc2);
                acc3 = @mulAdd(V8, qd3, @as(V8, @splat(s3)), acc3);
            } else {
                const elements_in_block = k - bk;
                var bs0: f32 = 0.0;
                var bs1: f32 = 0.0;
                var bs2: f32 = 0.0;
                var bs3: f32 = 0.0;
                var elem: usize = 0;
                while (elem < elements_in_block) : (elem += 1) {
                    const shift: u3 = @intCast((elem % 4) * 2);
                    const qo = scale_bytes + elem / 4;
                    const xv = x[bk + elem];
                    bs0 = @mulAdd(f32, xv, @floatFromInt(@as(i8, @intCast((bp0[qo] >> shift) & 0x3)) - 1), bs0);
                    bs1 = @mulAdd(f32, xv, @floatFromInt(@as(i8, @intCast((bp1[qo] >> shift) & 0x3)) - 1), bs1);
                    bs2 = @mulAdd(f32, xv, @floatFromInt(@as(i8, @intCast((bp2[qo] >> shift) & 0x3)) - 1), bs2);
                    bs3 = @mulAdd(f32, xv, @floatFromInt(@as(i8, @intCast((bp3[qo] >> shift) & 0x3)) - 1), bs3);
                }
                acc0[0] = @mulAdd(f32, bs0, s0, acc0[0]);
                acc1[0] = @mulAdd(f32, bs1, s1, acc1[0]);
                acc2[0] = @mulAdd(f32, bs2, s2, acc2[0]);
                acc3[0] = @mulAdd(f32, bs3, s3, acc3[0]);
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
            prefetch.weightBlock(rp, b, block_bytes);
            prefetch.activation(x, (b + 1) * block_elems);
            if (mask.isSparse(b)) continue;

            const bk = b * block_elems;
            const bp = rp + b * block_bytes;
            const scale: f32 = @floatCast(@as(f16, @bitCast(std.mem.readInt(u16, bp[0..2], .little))));

            if (bk + block_elems - 1 < k) {
                var qd: V8 = v8zero;
                for (0..32) |chunk| {
                    const xv: V8 = x[bk + chunk * 8 ..][0..8].*;
                    qd = @mulAdd(V8, xv, unpackTQ2_8(bp + scale_bytes + chunk * 2), qd);
                }
                acc = @mulAdd(V8, qd, @as(V8, @splat(scale)), acc);
            } else {
                const elements_in_block = k - bk;
                var block_sum: f32 = 0.0;
                var elem: usize = 0;
                while (elem < elements_in_block) : (elem += 1) {
                    const shift: u3 = @intCast((elem % 4) * 2);
                    const qo = scale_bytes + elem / 4;
                    block_sum = @mulAdd(f32, x[bk + elem], @floatFromInt(@as(i8, @intCast((bp[qo] >> shift) & 0x3)) - 1), block_sum);
                }
                acc[0] = @mulAdd(f32, block_sum, scale, acc[0]);
            }
        }
        y[row] = @reduce(.Add, acc);
    }
}

/// TQ2_0 GEMV: computes the sparsity mask once and delegates to `gemvTQ2_0Masked`.
pub fn gemvTQ2_0(x: [*]const f32, w: [*]const u8, y: [*]f32, n: usize, k: usize) void {
    const nb = (k + block_elems - 1) / block_elems;
    const mask = sparsity.blockMask(x, nb, block_elems, k);
    gemvTQ2_0Masked(x, w, y, n, k, &mask);
}

// ── Tests ────────────────────────────────────────────────────────

test "TQ2_0 block layout" {
    try std.testing.expectEqual(@as(usize, 256), block_elems);
    try std.testing.expectEqual(@as(usize, 66), block_bytes);
}

test "TQ2_0 value encoding" {
    // 0b00=0→-1, 0b01=1→0, 0b10=2→+1
    const scale: f32 = 2.0;
    try std.testing.expectApproxEqAbs(@as(f32, -2.0), (0.0 - 1.0) * scale, 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 0.0), (1.0 - 1.0) * scale, 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 2.0), (2.0 - 1.0) * scale, 1e-6);
}

test "TQ2_0 gemv all positive (+1)" {
    // All qs bytes = 0xAA = 0b10101010 → all 4 values = 2 → +1
    var block: [block_bytes]u8 align(2) = undefined;
    @as(*f16, @ptrCast(@alignCast(&block[0]))).* = @as(f16, 1.0);
    @memset(block[2..], 0xAA);
    const x: [256]f32 = @splat(1.0);
    var y: [1]f32 = .{0.0};
    gemvTQ2_0(&x, &block, &y, 1, 256);
    try std.testing.expectApproxEqAbs(@as(f32, 256.0), y[0], 0.5);
}

test "TQ2_0 gemv all zero (0)" {
    // All qs bytes = 0x55 = 0b01010101 → all 4 values = 1 → 0
    var block: [block_bytes]u8 align(2) = undefined;
    @as(*f16, @ptrCast(@alignCast(&block[0]))).* = @as(f16, 1.0);
    @memset(block[2..], 0x55);
    const x: [256]f32 = @splat(3.14);
    var y: [1]f32 = .{99.0};
    gemvTQ2_0(&x, &block, &y, 1, 256);
    try std.testing.expectApproxEqAbs(@as(f32, 0.0), y[0], 1e-4);
}

test "TQ2_0 gemv all negative (-1)" {
    // All qs bytes = 0x00 → all values = 0 → -1, scale=0.5 → -128
    var block: [block_bytes]u8 align(2) = undefined;
    @as(*f16, @ptrCast(@alignCast(&block[0]))).* = @as(f16, 0.5);
    @memset(block[2..], 0x00);
    const x: [256]f32 = @splat(1.0);
    var y: [1]f32 = .{0.0};
    gemvTQ2_0(&x, &block, &y, 1, 256);
    try std.testing.expectApproxEqAbs(@as(f32, -128.0), y[0], 0.5);
}

test "TQ2_0 gemv multi-row" {
    // 2 rows: row0 all+1, row1 all-1
    var w: [2 * block_bytes]u8 align(2) = undefined;
    @as(*f16, @ptrCast(@alignCast(&w[0]))).* = @as(f16, 1.0);
    @memset(w[2..block_bytes], 0xAA); // row0: +1
    @as(*f16, @ptrCast(@alignCast(&w[block_bytes]))).* = @as(f16, 1.0);
    @memset(w[block_bytes + 2 ..], 0x00); // row1: -1
    const x: [256]f32 = @splat(1.0);
    var y: [2]f32 = .{ 0.0, 0.0 };
    gemvTQ2_0(&x, &w, &y, 2, 256);
    try std.testing.expectApproxEqAbs(@as(f32, 256.0), y[0], 0.5);
    try std.testing.expectApproxEqAbs(@as(f32, -256.0), y[1], 0.5);
}

test "fuzz: all gemv_tq2_0 functions" {
    try std.testing.fuzz({}, struct {
        fn f(_: void, smith: *std.testing.Smith) !void {
            var block: [block_bytes]u8 align(2) = undefined;
            smith.bytesWithHash(&block, 0);
            // Clamp scale to finite f16 (avoid inf/nan)
            const raw: u16 = smith.valueWithHash(u16, 1);
            @as(*u16, @ptrCast(@alignCast(&block[0]))).* = raw & 0x7BFF;

            var x: [256]f32 = undefined;
            for (&x, 0..) |*v, i|
                v.* = @as(f32, @floatFromInt(smith.valueWithHash(i8, @truncate(i + 10)))) / 50.0;

            var y: [1]f32 = .{0.0};
            gemvTQ2_0(&x, &block, &y, 1, 256);
            try std.testing.expect(!std.math.isNan(y[0]));
        }
    }.f, .{});
}
