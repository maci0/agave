//! CPU GEMV kernel for TQ1_0 (ternary 1.58-bit) quantization.
//! 256 values per block, 54 bytes: f16 scale + 52 bytes packed trits.
//! Packing: 5 trits per byte (3^5=243 < 256) for first 240 elements,
//! then 4 trits per byte for last 16 elements.
//! Values are {-1, 0, +1}, stored as base-3 digits (0=−1, 1=0, 2=+1).
//! Dequantization: value = (trit - 1) * scale

const std = @import("std");
const sparsity = @import("activation_sparsity.zig");
const prefetch = @import("prefetch.zig");

const common = @import("gemv_common.zig");
const V8 = common.V8;
const V8u = common.V8u;

const block_elems: usize = 256;
const block_bytes: usize = 54;
const scale_bytes: usize = 2;
const packed_bytes_5: usize = 48;
const packed_bytes_4: usize = 4;

/// Base-3 decode LUT for packed 5-trit bytes (`0..242` -> `{0, 1, 2}` representing `{-1, 0, +1}`).
/// Invalid bytes (`243..255`) map to `1` (decodes to weight `0`).
const tq1_trit5_lut: [256][5]u8 = blk: {
    @setEvalBranchQuota(10000);
    var tbl: [256][5]u8 = undefined;
    for (0..256) |b| {
        if (b < 243) {
            var rem: u32 = @intCast(b);
            for (0..5) |d| {
                tbl[b][d] = @intCast(rem % 3);
                rem /= 3;
            }
        } else {
            tbl[b] = @splat(1);
        }
    }
    break :blk tbl;
};

/// Base-3 decode LUT for packed 4-trit bytes (`0..80` -> `{0, 1, 2}` representing `{-1, 0, +1}`).
/// Invalid bytes (`81..255`) map to `1` (decodes to weight `0`).
const tq1_trit4_lut: [256][4]u8 = blk: {
    @setEvalBranchQuota(5000);
    var tbl: [256][4]u8 = undefined;
    for (0..256) |b| {
        if (b < 81) {
            var rem: u32 = @intCast(b);
            for (0..4) |d| {
                tbl[b][d] = @intCast(rem % 3);
                rem /= 3;
            }
        } else {
            tbl[b] = @splat(1);
        }
    }
    break :blk tbl;
};

/// Decode one TQ1_0 block (48 five-trit + 4 four-trit bytes) into 256 unsigned `{0, 1, 2}` bytes.
inline fn unpackTQ1BlockU8(td: [*]const u8, out: *[block_elems]u8) void {
    for (0..packed_bytes_5) |bi| {
        out[bi * 5 ..][0..5].* = tq1_trit5_lut[td[bi]];
    }
    for (0..packed_bytes_4) |bi| {
        out[packed_bytes_5 * 5 + bi * 4 ..][0..4].* = tq1_trit4_lut[td[packed_bytes_5 + bi]];
    }
}

/// Entry point for TQ1_0 GEMV using a caller-computed BlockMask.
/// 4-row batched using L1d base-3 LUTs and factored `sum(t*x) - sum(x)` accumulation.
pub fn gemvTQ1_0Masked(x: [*]const f32, w: [*]const u8, y: [*]f32, n: usize, k: usize, mask: *const sparsity.BlockMask) void {
    const Ctx = struct { x: [*]const f32, w: [*]const u8, y: [*]f32, k: usize, mask: *const sparsity.BlockMask };
    common.gemvRowLoop(4, n, Ctx{ .x = x, .w = w, .y = y, .k = k, .mask = mask }, struct {
        inline fn run(comptime R: usize, row: usize, c: Ctx) void {
            const nb = (c.k + block_elems - 1) / block_elems;
            const row_bytes = nb * block_bytes;
            var acc: [R]V8 = @splat(common.v8zero);
            var rp: [R][*]const u8 = undefined;
            inline for (0..R) |r| rp[r] = c.w + (row + r) * row_bytes;

            for (0..nb) |b| {
                inline for (0..R) |r| prefetch.weightBlockLine(rp[r], b, block_bytes);
                prefetch.activation(c.x, (b + 1) * block_elems);
                if (c.mask.isSparse(b)) continue;

                const bk = b * block_elems;
                var scale: [R]f32 = undefined;
                var td: [R][*]const u8 = undefined;
                inline for (0..R) |r| {
                    const bp = rp[r] + b * block_bytes;
                    scale[r] = common.readF16LE(bp, 0);
                    td[r] = bp + scale_bytes;
                }

                if (bk + block_elems - 1 < c.k) {
                    var qd: [R]V8 = @splat(common.v8zero);
                    var x_sum: V8 = common.v8zero;
                    // Compute sum(x) once across R rows and unpack each block via LUT.
                    inline for (0..block_elems / 8) |chunk| {
                        x_sum += @as(V8, c.x[bk + chunk * 8 ..][0..8].*);
                    }
                    inline for (0..R) |r| {
                        var w_u8: [block_elems]u8 align(32) = undefined;
                        unpackTQ1BlockU8(td[r], &w_u8);
                        inline for (0..block_elems / 8) |chunk| {
                            const off = chunk * 8;
                            const xv: V8 = c.x[bk + off ..][0..8].*;
                            const tv: V8 = @floatFromInt(@as(V8u, w_u8[off..][0..8].*));
                            qd[r] = @mulAdd(V8, tv, xv, qd[r]);
                        }
                        acc[r] = @mulAdd(V8, qd[r] - x_sum, @as(V8, @splat(scale[r])), acc[r]);
                    }
                } else {
                    var bs: [R]f32 = @splat(0.0);
                    var elem: usize = 0;
                    for (0..packed_bytes_5) |bi| {
                        inline for (0..R) |r| {
                            const t = tq1_trit5_lut[td[r][bi]];
                            inline for (0..5) |ti| {
                                if (bk + elem + ti < c.k) {
                                    const tv: f32 = @floatFromInt(@as(i16, t[ti]) - 1);
                                    bs[r] = @mulAdd(f32, tv, c.x[bk + elem + ti], bs[r]);
                                }
                            }
                        }
                        elem += 5;
                    }
                    for (0..packed_bytes_4) |bi| {
                        inline for (0..R) |r| {
                            const t = tq1_trit4_lut[td[r][packed_bytes_5 + bi]];
                            inline for (0..4) |ti| {
                                if (bk + elem + ti < c.k) {
                                    const tv: f32 = @floatFromInt(@as(i16, t[ti]) - 1);
                                    bs[r] = @mulAdd(f32, tv, c.x[bk + elem + ti], bs[r]);
                                }
                            }
                        }
                        elem += 4;
                    }
                    inline for (0..R) |r| acc[r][0] = @mulAdd(f32, bs[r], scale[r], acc[r][0]);
                }
            }
            inline for (0..R) |r| c.y[row + r] = @reduce(.Add, acc[r]);
        }
    }.run);
}

/// TQ1_0 GEMV using pre-quantized `XQuant`, L1d base-3 LUTs, and AVX2 `vpmaddubsw` + `vpmaddwd`.
/// Caller guarantees `k` is a multiple of 256 matching `xq.n_blocks * 32`.
pub fn gemvTQ1_0_Q8(xq: *const common.XQuant, w: [*]const u8, y: [*]f32, n: usize, k: usize, mask: *const sparsity.BlockMask) void {
    const nb = k / block_elems;
    std.debug.assert(nb * 8 == xq.n_blocks);
    const Ctx = struct { xq: *const common.XQuant, w: [*]const u8, y: [*]f32, nb: usize, mask: *const sparsity.BlockMask };
    common.gemvRowLoop(4, n, Ctx{ .xq = xq, .w = w, .y = y, .nb = nb, .mask = mask }, struct {
        inline fn run(comptime R: usize, row: usize, c: Ctx) void {
            const row_bytes = c.nb * block_bytes;
            var acc: [R]f32 = @splat(0.0);
            var rp: [R][*]const u8 = undefined;
            inline for (0..R) |r| rp[r] = c.w + (row + r) * row_bytes;
            for (0..c.nb) |b| {
                inline for (0..R) |r| prefetch.weightBlockLine(rp[r], b, block_bytes);
                if (c.mask.isSparse(b)) continue;
                const q8_base = b * 8;
                inline for (0..R) |r| {
                    const bp = rp[r] + b * block_bytes;
                    const scale = common.readF16LE(bp, 0);
                    var w_u8: [block_elems]u8 align(32) = undefined;
                    unpackTQ1BlockU8(bp + scale_bytes, &w_u8);
                    var blk_sum: f32 = 0.0;
                    inline for (0..8) |sub| {
                        const xd = c.xq.d[q8_base + sub];
                        if (xd != 0.0) {
                            const wv: common.V32u = w_u8[sub * 32 ..][0..32].*;
                            const dot = common.dotU8I8_32(wv, c.xq.q[q8_base + sub]);
                            blk_sum = @mulAdd(f32, @floatFromInt(dot - c.xq.sum_i32[q8_base + sub]), xd, blk_sum);
                        }
                    }
                    acc[r] = @mulAdd(f32, blk_sum, scale, acc[r]);
                }
            }
            inline for (0..R) |r| c.y[row + r] = acc[r];
        }
    }.run);
}

/// TQ1_0 GEMV: computes the sparsity mask once and delegates to `gemvTQ1_0Masked`.
pub fn gemvTQ1_0(x: [*]const f32, w: [*]const u8, y: [*]f32, n: usize, k: usize) void {
    const nb = (k + block_elems - 1) / block_elems;
    const mask = sparsity.blockMask(x, nb, block_elems, k);
    gemvTQ1_0Masked(x, w, y, n, k, &mask);
}

// Tests.

const testing = std.testing;

/// Helper: fill a TQ1_0 block (54 bytes) with a constant trit-byte value
/// for the 5-packed region and a constant for the 4-packed region, plus an f16 scale.
fn fillBlock(buf: *[block_bytes]u8, scale: f16, trit5_val: u8, trit4_val: u8) void {
    const scale_bits = @as(u16, @bitCast(scale));
    std.mem.writeInt(u16, buf[0..2], scale_bits, .little);
    @memset(buf[scale_bytes .. scale_bytes + packed_bytes_5], trit5_val);
    @memset(buf[scale_bytes + packed_bytes_5 .. scale_bytes + packed_bytes_5 + packed_bytes_4], trit4_val);
}

test "TQ1_0 all-zero block (trit=1 → weight=0) produces zero output" {
    // Trit value 1 in every position → decoded weight = (1-1)*scale = 0.
    // 5-packed byte: 1 + 1*3 + 1*9 + 1*27 + 1*81 = 121.
    // 4-packed byte: 1 + 1*3 + 1*9 + 1*27 = 40.
    var block: [block_bytes]u8 = undefined;
    fillBlock(&block, @as(f16, 1.0), 121, 40);

    var x: [block_elems]f32 = undefined;
    @memset(&x, 1.0);

    var y: [1]f32 = .{999.0};
    gemvTQ1_0(&x, &block, &y, 1, block_elems);

    try testing.expectApproxEqAbs(@as(f32, 0.0), y[0], 0.01);
}

test "TQ1_0 all-positive block (trit=2 → weight=+1) sums to 256" {
    // Trit value 2 in every position → decoded weight = (2-1)*scale = +1*scale.
    // 5-packed byte: 2 + 2*3 + 2*9 + 2*27 + 2*81 = 242.
    // 4-packed byte: 2 + 2*3 + 2*9 + 2*27 = 80.
    var block: [block_bytes]u8 = undefined;
    fillBlock(&block, @as(f16, 1.0), 242, 80);

    var x: [block_elems]f32 = undefined;
    @memset(&x, 1.0);

    var y: [1]f32 = .{0.0};
    gemvTQ1_0(&x, &block, &y, 1, block_elems);

    // All 256 elements are +1 * 1.0 * 1.0 = 1.0, sum = 256.
    try testing.expectApproxEqAbs(@as(f32, 256.0), y[0], 0.01);
}

test "TQ1_0 scale factor applied correctly" {
    // Same as all-positive but scale=0.5 → sum should be 128.
    var block: [block_bytes]u8 = undefined;
    fillBlock(&block, @as(f16, 0.5), 242, 80);

    var x: [block_elems]f32 = undefined;
    @memset(&x, 1.0);

    var y: [1]f32 = .{0.0};
    gemvTQ1_0(&x, &block, &y, 1, block_elems);

    try testing.expectApproxEqAbs(@as(f32, 128.0), y[0], 0.5);
}

test "TQ1_0 all-negative block (trit=0 → weight=-1) sums to -256" {
    // Trit value 0 in every position → decoded weight = (0-1)*scale = -1.
    // 5-packed byte: 0. 4-packed byte: 0.
    var block: [block_bytes]u8 = undefined;
    fillBlock(&block, @as(f16, 1.0), 0, 0);

    var x: [block_elems]f32 = undefined;
    @memset(&x, 1.0);

    var y: [1]f32 = .{0.0};
    gemvTQ1_0(&x, &block, &y, 1, block_elems);

    try testing.expectApproxEqAbs(@as(f32, -256.0), y[0], 0.01);
}

test "TQ1_0 multi-row GEMV" {
    // Two rows: first all-positive, second all-zero trits.
    var blocks: [2 * block_bytes]u8 = undefined;
    fillBlock(blocks[0..block_bytes], @as(f16, 1.0), 242, 80);
    fillBlock(blocks[block_bytes..][0..block_bytes], @as(f16, 1.0), 121, 40);

    var x: [block_elems]f32 = undefined;
    @memset(&x, 1.0);

    var y: [2]f32 = .{ 0.0, 0.0 };
    gemvTQ1_0(&x, &blocks, &y, 2, block_elems);

    try testing.expectApproxEqAbs(@as(f32, 256.0), y[0], 0.01);
    try testing.expectApproxEqAbs(@as(f32, 0.0), y[1], 0.01);
}

test "fuzz: all gemv_tq1_0 functions" {
    try std.testing.fuzz({}, struct {
        fn f(_: void, smith: *std.testing.Smith) !void {
            // gemvTQ1_0: y[row] = dot(dequant(w), x) for each row
            // Use 1 row, 1 block (256 elements, 54 bytes weight data)
            const n_rows = 1;

            var x: [block_elems]f32 = undefined;
            for (&x) |*v| {
                v.* = @bitCast(smith.valueWithHash(u32, 0));
                if (!std.math.isFinite(v.*)) v.* = 0.0;
            }

            // Build a valid TQ1_0 block: 2-byte f16 scale + 48 bytes (5-packed) + 4 bytes (4-packed)
            var w_buf: [block_bytes]u8 align(2) = undefined;
            const scale_bits = smith.valueWithHash(u16, 1);
            std.mem.writeInt(u16, w_buf[0..2], scale_bits, .little);
            // 5-packed trit bytes: clamp to [0,242] so they index into trit5_table
            for (w_buf[scale_bytes .. scale_bytes + packed_bytes_5]) |*b| {
                b.* = smith.valueWithHash(u8, 2) % 243;
            }
            // 4-packed trit bytes: clamp to [0,80] so they index into trit4_table
            for (w_buf[scale_bytes + packed_bytes_5 .. scale_bytes + packed_bytes_5 + packed_bytes_4]) |*b| {
                b.* = smith.valueWithHash(u8, 3) % 81;
            }

            var y: [n_rows]f32 = .{0.0};
            gemvTQ1_0(&x, &w_buf, &y, n_rows, block_elems);

            // Scale may be NaN/Inf f16 -- only check finite when scale is finite
            const scale_f32: f32 = @floatCast(@as(f16, @bitCast(scale_bits)));
            if (std.math.isFinite(scale_f32)) {
                if (!std.math.isFinite(y[0])) return error.TestUnexpectedResult;
            }
        }
    }.f, .{});
}
