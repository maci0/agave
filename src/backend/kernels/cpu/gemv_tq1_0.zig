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
const V8u16 = common.V8u16;
const V8i16 = common.V8i16;
const V4 = common.V4;
const V4u = common.V4u;
const V4u16 = common.V4u16;
const V4i16 = common.V4i16;

const block_elems: usize = 256;
const block_bytes: usize = 54;
const scale_bytes: usize = 2;
const packed_bytes_5: usize = 48;
const packed_bytes_4: usize = 4;

/// Exact branchless `div3` magic for `0..255`: `q = (x * 171) >> 9`, `rem = x - 3*q`.
const div3_mul_u16: u16 = 171;
const div3_shift: u4 = 9;

/// Deinterleave 40 contiguous floats (8 packed 5-trit bytes) into 5 stride-5 `V8` lanes.
inline fn loadX40Stride5(x: [*]const f32) [5]V8 {
    const xb: @Vector(40, f32) = x[0..40].*;
    return .{
        @shuffle(f32, xb, undefined, [8]i32{ 0, 5, 10, 15, 20, 25, 30, 35 }),
        @shuffle(f32, xb, undefined, [8]i32{ 1, 6, 11, 16, 21, 26, 31, 36 }),
        @shuffle(f32, xb, undefined, [8]i32{ 2, 7, 12, 17, 22, 27, 32, 37 }),
        @shuffle(f32, xb, undefined, [8]i32{ 3, 8, 13, 18, 23, 28, 33, 38 }),
        @shuffle(f32, xb, undefined, [8]i32{ 4, 9, 14, 19, 24, 29, 34, 39 }),
    };
}

/// Deinterleave 16 contiguous floats (4 packed 4-trit bytes) into 4 stride-4 `V4` lanes.
inline fn loadX16Stride4(x: [*]const f32) [4]V4 {
    const xb: @Vector(16, f32) = x[0..16].*;
    return .{
        @shuffle(f32, xb, undefined, [4]i32{ 0, 4, 8, 12 }),
        @shuffle(f32, xb, undefined, [4]i32{ 1, 5, 9, 13 }),
        @shuffle(f32, xb, undefined, [4]i32{ 2, 6, 10, 14 }),
        @shuffle(f32, xb, undefined, [4]i32{ 3, 7, 11, 15 }),
    };
}

/// Branchless single-byte base-3 unpack for partial-block tails.
inline fn unpackTritByte(bv: u8, comptime N: usize) [N]f32 {
    var out: [N]f32 = undefined;
    var rem: u16 = bv;
    inline for (0..N) |i| {
        const q = (rem * div3_mul_u16) >> div3_shift;
        const r = rem - q * 3;
        out[i] = @floatFromInt(@as(i16, @intCast(r)) - 1);
        rem = q;
    }
    return out;
}

/// Entry point for TQ1_0 GEMV using a caller-computed BlockMask.
/// 4-row batched with branchless base-3 V8/V4 SIMD unpack (zero LUT, zero inner branches).
pub fn gemvTQ1_0Masked(x: [*]const f32, w: [*]const u8, y: [*]f32, n: usize, k: usize, mask: *const sparsity.BlockMask) void {
    const Ctx = struct { x: [*]const f32, w: [*]const u8, y: [*]f32, k: usize, mask: *const sparsity.BlockMask };
    common.gemvRowLoop(4, n, Ctx{ .x = x, .w = w, .y = y, .k = k, .mask = mask }, struct {
        inline fn run(comptime R: usize, row: usize, c: Ctx) void {
            const nb = (c.k + block_elems - 1) / block_elems;
            const row_bytes = nb * block_bytes;
            var acc: [R]V8 = @splat(common.v8zero);
            var rp: [R][*]const u8 = undefined;
            inline for (0..R) |r| rp[r] = c.w + (row + r) * row_bytes;

            const mul_v8: V8u16 = @splat(div3_mul_u16);
            const sh_v8: @Vector(8, u4) = @splat(div3_shift);
            const three_v8: V8u16 = @splat(3);
            const one_i16_v8: V8i16 = @splat(1);
            const lim5_v8: V8u = @splat(243);

            const mul_v4: V4u16 = @splat(div3_mul_u16);
            const sh_v4: @Vector(4, u4) = @splat(div3_shift);
            const three_v4: V4u16 = @splat(3);
            const one_i16_v4: V4i16 = @splat(1);
            const zero_i16_v4: V4i16 = @splat(0);
            const lim4_v4: V4u = @splat(81);

            for (0..nb) |b| {
                inline for (0..R) |r| prefetch.weightBlock(rp[r], b, block_bytes);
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
                    // 48 packed 5-trit bytes = 6 chunks of 8 bytes (40 elements each).
                    inline for (0..6) |chunk| {
                        const xv = loadX40Stride5(c.x + bk + chunk * 40);
                        inline for (0..R) |r| {
                            const bv: V8u = td[r][chunk * 8 ..][0..8].*;
                            const valid = bv < lim5_v8;
                            var rem: V8u16 = bv;
                            inline for (0..5) |d| {
                                const q = (rem * mul_v8) >> sh_v8;
                                const tr = @as(V8i16, @intCast(rem - q * three_v8)) - one_i16_v8;
                                const tv: V8 = @floatFromInt(@select(i16, valid, tr, common.v8i16_zero));
                                qd[r] = @mulAdd(V8, tv, xv[d], qd[r]);
                                rem = q;
                            }
                        }
                    }
                    // 4 packed 4-trit bytes = 16 elements.
                    const xv4 = loadX16Stride4(c.x + bk + packed_bytes_5 * 5);
                    inline for (0..R) |r| {
                        const bv4: V4u = td[r][packed_bytes_5..][0..4].*;
                        const valid4 = bv4 < lim4_v4;
                        var rem4: V4u16 = bv4;
                        var qd4: V4 = @splat(0.0);
                        inline for (0..4) |d| {
                            const q = (rem4 * mul_v4) >> sh_v4;
                            const tr = @as(V4i16, @intCast(rem4 - q * three_v4)) - one_i16_v4;
                            const tv: V4 = @floatFromInt(@select(i16, valid4, tr, zero_i16_v4));
                            qd4 = @mulAdd(V4, tv, xv4[d], qd4);
                            rem4 = q;
                        }
                        acc[r] = @mulAdd(V8, qd[r], @as(V8, @splat(scale[r])), acc[r]);
                        acc[r][0] = @mulAdd(f32, @reduce(.Add, qd4), scale[r], acc[r][0]);
                    }
                } else {
                    var bs: [R]f32 = @splat(0.0);
                    var elem: usize = 0;
                    for (0..packed_bytes_5) |bi| {
                        inline for (0..R) |r| {
                            const bv = td[r][bi];
                            if (bv < 243) {
                                const t = unpackTritByte(bv, 5);
                                inline for (0..5) |ti| {
                                    if (bk + elem + ti < c.k) bs[r] = @mulAdd(f32, t[ti], c.x[bk + elem + ti], bs[r]);
                                }
                            }
                        }
                        elem += 5;
                    }
                    for (0..packed_bytes_4) |bi| {
                        inline for (0..R) |r| {
                            const bv = td[r][packed_bytes_5 + bi];
                            if (bv < 81) {
                                const t = unpackTritByte(bv, 4);
                                inline for (0..4) |ti| {
                                    if (bk + elem + ti < c.k) bs[r] = @mulAdd(f32, t[ti], c.x[bk + elem + ti], bs[r]);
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
