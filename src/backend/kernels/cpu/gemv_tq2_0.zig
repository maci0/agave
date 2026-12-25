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

const common = @import("gemv_common.zig");
const V8 = common.V8;
const v8zero = common.v8zero;
const V8u = common.V8u;
const q2_mask = common.q2_mask;
const shift2 = common.shift2;
const shift4 = common.shift4;
const shift6 = common.shift6;

/// TQ2_0 GEMV using a caller-computed BlockMask.
/// 4-row batched with 8-byte `qs` loads, 4-way shift unpack, factored `sum(q*x) - sum(x)`
/// (computing `x_sum` once across all 4 rows), and deferred `@reduce`.
pub fn gemvTQ2_0Masked(x: [*]const f32, w: [*]const u8, y: [*]f32, n: usize, k: usize, mask: *const sparsity.BlockMask) void {
    const Ctx = struct { x: [*]const f32, w: [*]const u8, y: [*]f32, k: usize, mask: *const sparsity.BlockMask };
    common.gemvRowLoop(4, n, Ctx{ .x = x, .w = w, .y = y, .k = k, .mask = mask }, struct {
        inline fn run(comptime R: usize, row: usize, c: Ctx) void {
            const nb = (c.k + block_elems - 1) / block_elems;
            const row_bytes = nb * block_bytes;
            var acc: [R]V8 = @splat(v8zero);
            var rp: [R][*]const u8 = undefined;
            inline for (0..R) |r| rp[r] = c.w + (row + r) * row_bytes;
            for (0..nb) |b| {
                inline for (0..R) |r| prefetch.weightBlock(rp[r], b, block_bytes);
                prefetch.activation(c.x, (b + 1) * block_elems);
                if (c.mask.isSparse(b)) continue;

                const bk = b * block_elems;
                var bp: [R][*]const u8 = undefined;
                var s: [R]f32 = undefined;
                inline for (0..R) |r| {
                    bp[r] = rp[r] + b * block_bytes;
                    s[r] = common.readF16LE(bp[r], 0);
                }
                if (bk + block_elems - 1 < c.k) {
                    var qd: [R]V8 = @splat(v8zero);
                    var x_sum: V8 = v8zero;
                    // 64 bytes of qs = 8 chunks of 8 bytes (32 elements per chunk).
                    inline for (0..8) |chunk| {
                        const xv = common.loadX32Stride4(c.x + bk + chunk * 32);
                        x_sum += (xv[0] + xv[1]) + (xv[2] + xv[3]);
                        const qo = scale_bytes + chunk * 8;
                        inline for (0..R) |r| {
                            const raw: V8u = bp[r][qo..][0..8].*;
                            const q0: V8 = @floatFromInt(raw & q2_mask);
                            const q1: V8 = @floatFromInt((raw >> shift2) & q2_mask);
                            const q2: V8 = @floatFromInt((raw >> shift4) & q2_mask);
                            const q3: V8 = @floatFromInt(raw >> shift6);
                            qd[r] = @mulAdd(V8, xv[0], q0, @mulAdd(V8, xv[1], q1, @mulAdd(V8, xv[2], q2, @mulAdd(V8, xv[3], q3, qd[r]))));
                        }
                    }
                    inline for (0..R) |r| {
                        acc[r] = @mulAdd(V8, qd[r] - x_sum, @as(V8, @splat(s[r])), acc[r]);
                    }
                } else {
                    const elements_in_block = c.k - bk;
                    var bs: [R]f32 = @splat(0.0);
                    var elem: usize = 0;
                    while (elem < elements_in_block) : (elem += 1) {
                        const shift: u3 = @intCast((elem % 4) * 2);
                        const qo = scale_bytes + elem / 4;
                        const xv = c.x[bk + elem];
                        inline for (0..R) |r| {
                            bs[r] = @mulAdd(f32, xv, @floatFromInt(@as(i8, @intCast((bp[r][qo] >> shift) & 0x3)) - 1), bs[r]);
                        }
                    }
                    inline for (0..R) |r| acc[r][0] = @mulAdd(f32, bs[r], s[r], acc[r][0]);
                }
            }
            inline for (0..R) |r| c.y[row + r] = @reduce(.Add, acc[r]);
        }
    }.run);
}

/// TQ2_0 GEMV using pre-quantized stride-4 `XQuant` (`permuteXQuantStride4`) and AVX2 int-dot.
/// Caller guarantees `k` is a multiple of 256 matching `xq_s4.n_blocks * 32`.
pub fn gemvTQ2_0_Q8(xq_s4: *const common.XQuant, w: [*]const u8, y: [*]f32, n: usize, k: usize, mask: *const sparsity.BlockMask) void {
    const nb = k / block_elems;
    std.debug.assert(nb * 8 == xq_s4.n_blocks);
    const Ctx = struct { xq: *const common.XQuant, w: [*]const u8, y: [*]f32, nb: usize, mask: *const sparsity.BlockMask };
    common.gemvRowLoop(4, n, Ctx{ .xq = xq_s4, .w = w, .y = y, .nb = nb, .mask = mask }, struct {
        inline fn run(comptime R: usize, row: usize, c: Ctx) void {
            const row_bytes = c.nb * block_bytes;
            var acc: [R]f32 = @splat(0.0);
            var rp: [R][*]const u8 = undefined;
            inline for (0..R) |r| rp[r] = c.w + (row + r) * row_bytes;
            for (0..c.nb) |b| {
                inline for (0..R) |r| prefetch.weightBlock(rp[r], b, block_bytes);
                if (c.mask.isSparse(b)) continue;
                var bp: [R][*]const u8 = undefined;
                var s: [R]f32 = undefined;
                var blk_sum: [R]f32 = @splat(0.0);
                inline for (0..R) |r| {
                    bp[r] = rp[r] + b * block_bytes;
                    s[r] = common.readF16LE(bp[r], 0);
                }
                const q8_base = b * 8;
                inline for (0..8) |pair| {
                    const xd = c.xq.d[q8_base + pair];
                    if (xd != 0.0) {
                        const xv: common.V32i8 = c.xq.q[q8_base + pair];
                        const xs = c.xq.sum_i32[q8_base + pair];
                        const qo = scale_bytes + pair * 8;
                        inline for (0..R) |r| {
                            const w_u8 = common.unpackQ2Stride4(bp[r] + qo);
                            const dot = common.dotU8I8_32(w_u8, xv);
                            blk_sum[r] = @mulAdd(f32, @floatFromInt(dot - xs), xd, blk_sum[r]);
                        }
                    }
                }
                inline for (0..R) |r| acc[r] = @mulAdd(f32, blk_sum[r], s[r], acc[r]);
            }
            inline for (0..R) |r| c.y[row + r] = acc[r];
        }
    }.run);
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
