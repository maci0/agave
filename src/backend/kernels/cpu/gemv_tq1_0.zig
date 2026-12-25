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

/// Packed 5-trit decode LUT (`[256]u64`, power-of-2 stride 8, 2 KiB L1d): bytes 0..4 hold
/// trits `{0, 1, 2}`, bytes 5..7 are zero so shift-OR packing needs no masks.
const tq1_trit5_u64: [256]u64 = blk: {
    var tbl: [256]u64 = undefined;
    for (0..256) |b| {
        const t = tq1_trit5_lut[b];
        tbl[b] = @as(u64, t[0]) |
            (@as(u64, t[1]) << 8) |
            (@as(u64, t[2]) << 16) |
            (@as(u64, t[3]) << 24) |
            (@as(u64, t[4]) << 32);
    }
    break :blk tbl;
};

/// Packed 4-trit decode LUT (`[256]u32`, 1 KiB L1d): bytes 0..3 hold trits `{0, 1, 2}`.
const tq1_trit4_u32: [256]u32 = blk: {
    var tbl: [256]u32 = undefined;
    for (0..256) |b| {
        const t = tq1_trit4_lut[b];
        tbl[b] = @as(u32, t[0]) |
            (@as(u32, t[1]) << 8) |
            (@as(u32, t[2]) << 16) |
            (@as(u32, t[3]) << 24);
    }
    break :blk tbl;
};

/// Pack 8 consecutive trits starting at `start_trit` from 5-trit bytes into one `u64`.
inline fn packTrit5Word(comptime start_trit: usize, td: [*]const u8) u64 {
    const first_bi = start_trit / 5;
    const last_bi = (start_trit + 7) / 5;
    var word: u64 = 0;
    inline for (first_bi..last_bi + 1) |bi| {
        const entry = tq1_trit5_u64[td[bi]];
        const byte_pos: isize = @as(isize, @intCast(bi * 5)) - @as(isize, @intCast(start_trit));
        if (comptime byte_pos >= 0) {
            word |= entry << @intCast(byte_pos * 8);
        } else {
            word |= entry >> @intCast((-byte_pos) * 8);
        }
    }
    return word;
}

/// Unpack 32 consecutive trits for sub-block `sub` directly into a `V32u` register
/// via `u64`/`u32` LUT shift-OR packing (zero stack stores, zero STLF stalls).
inline fn unpackTQ1Sub32(comptime sub: usize, td: [*]const u8) common.V32u {
    const base = sub * 32;
    const words: common.V4u64 = if (comptime sub < 7) .{
        packTrit5Word(base, td),
        packTrit5Word(base + 8, td),
        packTrit5Word(base + 16, td),
        packTrit5Word(base + 24, td),
    } else .{
        packTrit5Word(base, td),
        packTrit5Word(base + 8, td),
        @as(u64, tq1_trit4_u32[td[48]]) | (@as(u64, tq1_trit4_u32[td[49]]) << 32),
        @as(u64, tq1_trit4_u32[td[50]]) | (@as(u64, tq1_trit4_u32[td[51]]) << 32),
    };
    return @bitCast(words);
}

/// TQ1_0 GEMV using pre-quantized `XQuant`, packed `u64`/`u32` base-3 LUTs, and AVX2
/// `vpmaddubsw` + `vpmaddwd` with zero stack-buffer store-to-load stalls.
/// Caller guarantees `k` is a multiple of 256 matching `xq.n_blocks * 32`.
pub fn gemvTQ1_0_Q8(xq: *const common.XQuant, w: [*]const u8, y: [*]f32, n: usize, k: usize, mask: *const sparsity.BlockMask) void {
    common.gemvQ8RowLoop(4, block_bytes, block_elems, xq, w, y, n, k, mask, struct {
        inline fn dot(comptime R: usize, bp: [R][*]const u8, b: usize, c_xq: *const common.XQuant) [R]f32 {
            var blk_sum: [R]f32 = @splat(0.0);
            const q8_base = b * 8;
            inline for (0..8) |sub| {
                const xd = c_xq.d[q8_base + sub];
                if (xd != 0.0) {
                    const xv: common.V32i8 = c_xq.q[q8_base + sub];
                    const xs = c_xq.sum_i32[q8_base + sub];
                    inline for (0..R) |r| {
                        const wv = unpackTQ1Sub32(sub, bp[r] + scale_bytes);
                        const d_i = common.dotU8I8_32(wv, xv);
                        blk_sum[r] = @mulAdd(f32, @floatFromInt(d_i - xs), xd, blk_sum[r]);
                    }
                }
            }
            var out: [R]f32 = undefined;
            inline for (0..R) |r| out[r] = blk_sum[r] * common.readF16LE(bp[r], 0);
            return out;
        }
    }.dot);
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

test "unpackTQ1Sub32 matches unpackTQ1BlockU8 including invalid bytes" {
    var prng = std.Random.DefaultPrng.init(0x54513130);
    const rng = prng.random();
    var td: [52]u8 = undefined;
    for (&td) |*b| b.* = rng.int(u8);
    // Force invalid bytes in both 5-trit (>=243) and 4-trit (>=81) regions.
    td[0] = 243;
    td[1] = 255;
    td[47] = 250;
    td[48] = 81;
    td[51] = 255;

    var ref: [block_elems]u8 = undefined;
    unpackTQ1BlockU8(&td, &ref);

    inline for (0..8) |sub| {
        const got: [32]u8 = unpackTQ1Sub32(sub, &td);
        try testing.expectEqualSlices(u8, ref[sub * 32 ..][0..32], &got);
    }
}

test "gemvTQ1_0_Q8 matches gemvTQ1_0 within 1% on random inputs" {
    const n_rows = 5;
    const k = block_elems * 2;
    const nb = k / block_elems;
    var prng = std.Random.DefaultPrng.init(0x71071071);
    const rng = prng.random();

    var w: [n_rows * nb * block_bytes]u8 = undefined;
    for (0..n_rows * nb) |idx| {
        const bp = w[idx * block_bytes ..][0..block_bytes];
        const sc: f16 = @floatCast(0.25 + rng.float(f32) * 1.5);
        std.mem.writeInt(u16, bp[0..2], @bitCast(sc), .little);
        for (bp[scale_bytes .. scale_bytes + packed_bytes_5]) |*b| b.* = rng.int(u8);
        for (bp[scale_bytes + packed_bytes_5 ..]) |*b| b.* = rng.int(u8);
    }
    var x: [k]f32 = undefined;
    for (&x) |*v| v.* = (rng.float(f32) * 2.0 - 1.0) * 3.0;

    var y_ref: [n_rows]f32 = undefined;
    var y_q8: [n_rows]f32 = undefined;
    gemvTQ1_0(&x, &w, &y_ref, n_rows, k);

    var xq: common.XQuant = undefined;
    try testing.expect(common.quantizeXToQ8(&x, k, &xq));
    const mask = sparsity.blockMask(&x, nb, block_elems, k);
    gemvTQ1_0_Q8(&xq, &w, &y_q8, n_rows, k, &mask);

    var err_sq: f64 = 0.0;
    var ref_sq: f64 = 0.0;
    for (0..n_rows) |r| {
        const diff: f64 = @as(f64, y_q8[r]) - @as(f64, y_ref[r]);
        err_sq += diff * diff;
        ref_sq += @as(f64, y_ref[r]) * @as(f64, y_ref[r]);
    }
    try testing.expect(ref_sq > 0.0);
    try testing.expect(@sqrt(err_sq / ref_sq) < 0.01);
}
