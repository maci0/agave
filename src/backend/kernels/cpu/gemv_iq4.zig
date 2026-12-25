//! CPU GEMV kernels for IQ4 quantization formats.
//! IQ4_NL (non-linear lookup, 32-element blocks) and IQ4_XS (256-element super-blocks).
//! 2-row batched to share x-vector cache reads.

const std = @import("std");
const quant = @import("../../../ops/quant.zig");
const sparsity = @import("activation_sparsity.zig");
const prefetch = @import("prefetch.zig");

const common = @import("gemv_common.zig");
const V8 = common.V8;
const v8zero = common.v8zero;
const V8u = common.V8u;

/// Precomputed f32 table for IQ4_NL avoids int-to-float conversions on every element.
const iq4nl_f32: [16]f32 = blk: {
    var t: [16]f32 = undefined;
    for (0..16) |i| t[i] = @floatFromInt(quant.iq4nl_table[i]);
    break :blk t;
};

inline fn iq4Lookup8(raw: V8u, comptime is_hi: bool) V8 {
    var out: V8 = undefined;
    inline for (0..8) |i| {
        const nib = if (is_hi) (raw[i] >> 4) else (raw[i] & 0x0F);
        out[i] = iq4nl_f32[nib];
    }
    return out;
}

/// IQ4_XS scale bias: 6-bit unsigned [0..63] centered to signed [-32..31].
const iq4_xs_scale_bias: i32 = -32;
/// IQ4_XS high-scale 2-bit mask.
const iq4_xs_scale_hi_mask: u16 = 0x03;

inline fn dotIq4Sub32(
    comptime R: usize,
    x: [*]const f32,
    k: usize,
    sub_bk: usize,
    qs: [R][*]const u8,
    scale: [R]f32,
    acc: *[R]V8,
) void {
    const qk = quant.quant_block_elems;
    const half_qk = qk / 2;
    if (sub_bk + qk - 1 < k) {
        const x0: V8 = x[sub_bk..][0..8].*;
        const x1: V8 = x[sub_bk + 8 ..][0..8].*;
        const x2: V8 = x[sub_bk + 16 ..][0..8].*;
        const x3: V8 = x[sub_bk + 24 ..][0..8].*;
        inline for (0..R) |r| {
            const raw0: V8u = qs[r][0..8].*;
            const raw1: V8u = qs[r][8..16].*;
            const block_v = @mulAdd(V8, x0, iq4Lookup8(raw0, false), @mulAdd(V8, x1, iq4Lookup8(raw1, false), @mulAdd(V8, x2, iq4Lookup8(raw0, true), x3 * iq4Lookup8(raw1, true))));
            acc[r] = @mulAdd(V8, block_v, @as(V8, @splat(scale[r])), acc[r]);
        }
    } else {
        var bs: [R]f32 = @splat(0.0);
        for (0..half_qk) |j| {
            const gi0 = sub_bk + j;
            const gi1 = sub_bk + j + half_qk;
            if (gi0 < k) {
                const xv = x[gi0];
                inline for (0..R) |r| bs[r] = @mulAdd(f32, xv, iq4nl_f32[qs[r][j] & 0x0F], bs[r]);
            }
            if (gi1 < k) {
                const xv = x[gi1];
                inline for (0..R) |r| bs[r] = @mulAdd(f32, xv, iq4nl_f32[qs[r][j] >> 4], bs[r]);
            }
        }
        inline for (0..R) |r| acc[r][0] = @mulAdd(f32, bs[r], scale[r], acc[r][0]);
    }
}

/// IQ4_NL: 32 values per block, 18 bytes (f16 scale + 16 nibble-packed bytes).
/// Uses a caller-computed BlockMask, 4-row batching, V8 SIMD, and deferred @reduce.
pub fn gemvIQ4_NLMasked(x: [*]const f32, w: [*]const u8, y: [*]f32, n: usize, k: usize, mask: *const sparsity.BlockMask) void {
    const Ctx = struct { x: [*]const f32, w: [*]const u8, y: [*]f32, k: usize, mask: *const sparsity.BlockMask };
    common.gemvRowLoop(4, n, Ctx{ .x = x, .w = w, .y = y, .k = k, .mask = mask }, struct {
        inline fn run(comptime R: usize, row: usize, c: Ctx) void {
            const bpb = quant.iq4_nl_block_bytes;
            const qk = quant.quant_block_elems;
            const nb = (c.k + qk - 1) / qk;
            const row_bytes = nb * bpb;
            var acc: [R]V8 = @splat(v8zero);
            var rp: [R][*]const u8 = undefined;
            inline for (0..R) |r| rp[r] = c.w + (row + r) * row_bytes;
            for (0..nb) |b| {
                inline for (0..R) |r| prefetch.weightBlock(rp[r], b, bpb);
                prefetch.activation(c.x, (b + 1) * qk);
                if (c.mask.isSparse(b)) continue;
                var qs: [R][*]const u8 = undefined;
                var d: [R]f32 = undefined;
                inline for (0..R) |r| {
                    const bp = rp[r] + b * bpb;
                    d[r] = common.readF16LE(bp, 0);
                    qs[r] = bp + 2;
                }
                dotIq4Sub32(R, c.x, c.k, b * qk, qs, d, &acc);
            }
            inline for (0..R) |r| c.y[row + r] = @reduce(.Add, acc[r]);
        }
    }.run);
}

/// IQ4_NL GEMV: y = W @ x. Computes the sparsity mask once and delegates to `gemvIQ4_NLMasked`.
pub fn gemvIQ4_NL(x: [*]const f32, w: [*]const u8, y: [*]f32, n: usize, k: usize) void {
    const qk = quant.quant_block_elems;
    const nb = (k + qk - 1) / qk;
    const mask = sparsity.blockMask(x, nb, qk, k);
    gemvIQ4_NLMasked(x, w, y, n, k, &mask);
}

inline fn iq4xsSubScale(d: f32, scales_h: u16, scales_l: *const [4]u8, sb: usize) f32 {
    const lo4: u8 = if (sb % 2 == 0) scales_l[sb / 2] & 0x0F else scales_l[sb / 2] >> 4;
    const hi2: u8 = @truncate((scales_h >> @intCast(sb * 2)) & @as(u16, iq4_xs_scale_hi_mask));
    const scale_raw: i32 = @as(i32, lo4 | (@as(u8, hi2) << 4)) + iq4_xs_scale_bias;
    return d * @as(f32, @floatFromInt(scale_raw));
}

/// IQ4_XS: 256 values per super-block, 136 bytes.
/// Uses a caller-computed BlockMask, 4-row batching, V8 SIMD, hoisted sub-scales, and deferred @reduce.
pub fn gemvIQ4_XSMasked(x: [*]const f32, w: [*]const u8, y: [*]f32, n: usize, k: usize, mask: *const sparsity.BlockMask) void {
    const Ctx = struct { x: [*]const f32, w: [*]const u8, y: [*]f32, k: usize, mask: *const sparsity.BlockMask };
    common.gemvRowLoop(4, n, Ctx{ .x = x, .w = w, .y = y, .k = k, .mask = mask }, struct {
        inline fn run(comptime R: usize, row: usize, c: Ctx) void {
            const bpb = quant.iq4_xs_block_bytes;
            const super_block_size = quant.quant_super_block_elems;
            const nb = (c.k + super_block_size - 1) / super_block_size;
            const row_bytes = nb * bpb;
            var acc: [R]V8 = @splat(v8zero);
            var rp: [R][*]const u8 = undefined;
            inline for (0..R) |r| rp[r] = c.w + (row + r) * row_bytes;
            for (0..nb) |b| {
                inline for (0..R) |r| prefetch.weightBlock(rp[r], b, bpb);
                prefetch.activation(c.x, (b + 1) * super_block_size);
                if (c.mask.isSparse(b)) continue;
                var bp: [R][*]const u8 = undefined;
                var d: [R]f32 = undefined;
                var sh: [R]u16 = undefined;
                inline for (0..R) |r| {
                    bp[r] = rp[r] + b * bpb;
                    d[r] = common.readF16LE(bp[r], 0);
                    sh[r] = std.mem.readInt(u16, bp[r][2..4], .little);
                }
                const bk = b * super_block_size;
                for (0..8) |sb| {
                    const qs_off = 8 + sb * 16;
                    var qs: [R][*]const u8 = undefined;
                    var sc: [R]f32 = undefined;
                    inline for (0..R) |r| {
                        qs[r] = bp[r] + qs_off;
                        sc[r] = iq4xsSubScale(d[r], sh[r], bp[r][4..8], sb);
                    }
                    dotIq4Sub32(R, c.x, c.k, bk + sb * 32, qs, sc, &acc);
                }
            }
            inline for (0..R) |r| c.y[row + r] = @reduce(.Add, acc[r]);
        }
    }.run);
}

/// IQ4_XS GEMV: y = W @ x. Computes the sparsity mask once and delegates to `gemvIQ4_XSMasked`.
pub fn gemvIQ4_XS(x: [*]const f32, w: [*]const u8, y: [*]f32, n: usize, k: usize) void {
    const super_block_size = quant.quant_super_block_elems;
    const nb = (k + super_block_size - 1) / super_block_size;
    const mask = sparsity.blockMask(x, nb, super_block_size, k);
    gemvIQ4_XSMasked(x, w, y, n, k, &mask);
}

// ── Tests ─────────────────────────────────────────────────────────

test "gemvIQ4_NL zero scale produces zero output" {
    // d=0.0 → all weights zero regardless of nibble values.
    const bpb = quant.iq4_nl_block_bytes; // 18
    var w: [2 * bpb]u8 = undefined;
    for (0..2) |r| {
        const base = r * bpb;
        // f16(0.0) = 0x0000
        w[base] = 0x00;
        w[base + 1] = 0x00;
        // Fill nibbles with non-zero values to ensure scale zeroes them
        for (0..16) |i| w[base + 2 + i] = 0xFF;
    }
    var x: [32]f32 = undefined;
    for (&x) |*v| v.* = 1.0;
    var y: [2]f32 = undefined;
    gemvIQ4_NL(&x, &w, &y, 2, 32);
    for (0..2) |i| try std.testing.expectApproxEqAbs(@as(f32, 0.0), y[i], 0.01);
}

test "gemvIQ4_NL uniform nibble 8" {
    // iq4nl_table[8] = 1. All nibbles=8 → byte = 0x88.
    // d=1.0, x=all 1.0 → y = 1.0 * (32 * 1) = 32.0
    const bpb = quant.iq4_nl_block_bytes;
    var w: [2 * bpb]u8 = undefined;
    for (0..2) |r| {
        const base = r * bpb;
        // f16(1.0) = 0x3C00 little-endian
        w[base] = 0x00;
        w[base + 1] = 0x3C;
        for (0..16) |i| w[base + 2 + i] = 0x88;
    }
    var x: [32]f32 = undefined;
    for (&x) |*v| v.* = 1.0;
    var y: [2]f32 = undefined;
    gemvIQ4_NL(&x, &w, &y, 2, 32);
    for (0..2) |i| try std.testing.expectApproxEqAbs(@as(f32, 32.0), y[i], 0.5);
}

test "gemvIQ4_NL single row" {
    // n=1 exercises single-row path. d=0.5, nibble=9 → table[9]=13.
    // y = 0.5 * (32 * 13) = 208.0
    const bpb = quant.iq4_nl_block_bytes;
    var w: [bpb]u8 = undefined;
    // f16(0.5) = 0x3800
    w[0] = 0x00;
    w[1] = 0x38;
    for (0..16) |i| w[2 + i] = 0x99; // lo=9, hi=9
    var x: [32]f32 = undefined;
    for (&x) |*v| v.* = 1.0;
    var y: [1]f32 = undefined;
    gemvIQ4_NL(&x, &w, &y, 1, 32);
    try std.testing.expectApproxEqAbs(@as(f32, 208.0), y[0], 1.0);
}

test "gemvIQ4_XS zero scale produces zero output" {
    // d=0.0 → all sub-block scales are 0 → output is 0.
    const bpb = quant.iq4_xs_block_bytes; // 136
    const bs = quant.quant_super_block_elems; // 256
    var w: [bpb]u8 = undefined;
    @memset(&w, 0);
    // d = f16(0.0) at offset 0..2, already 0
    // Fill nibbles with non-zero values (qs at offset 8..136)
    for (8..136) |i| w[i] = 0xFF;
    var x: [bs]f32 = undefined;
    for (&x) |*v| v.* = 1.0;
    var y: [1]f32 = undefined;
    gemvIQ4_XS(&x, &w, &y, 1, bs);
    try std.testing.expectApproxEqAbs(@as(f32, 0.0), y[0], 0.01);
}

test "gemvIQ4_XS uniform nibble 8" {
    // iq4nl_table[8] = 1. d=1.0, all sub-scale_raw = 32+1 = 33 → scale = 33-32 = 1.
    // Each sub-block: 32 elements × 1 × 1.0 = 32. 8 sub-blocks → 256. d=1.0 → y=256.
    const bpb = quant.iq4_xs_block_bytes;
    const bs = quant.quant_super_block_elems;
    var w: [bpb]u8 = undefined;
    @memset(&w, 0);
    // d = f16(1.0) = 0x3C00
    w[0] = 0x00;
    w[1] = 0x3C;
    // scales_h (offset 2..4): hi2 bits. For scale_raw=33: lo4=1, hi2=2 → raw = 1|(2<<4) = 33.
    // scales_h: each sub-block needs 2 bits = 0b10. 8 sub-blocks → 16 bits = 0xAAAA.
    w[2] = 0xAA;
    w[3] = 0xAA;
    // scales_l (offset 4..8): packed lo4 nibbles. Even sub-blocks in lo nibble, odd in hi.
    // lo4 = 1 for all → byte = 0x11 for each pair.
    for (4..8) |i| w[i] = 0x11;
    // qs (offset 8..136): nibble=8 → byte = 0x88
    for (8..136) |i| w[i] = 0x88;
    var x: [bs]f32 = undefined;
    for (&x) |*v| v.* = 1.0;
    var y: [1]f32 = undefined;
    gemvIQ4_XS(&x, &w, &y, 1, bs);
    try std.testing.expectApproxEqAbs(@as(f32, 256.0), y[0], 2.0);
}

test "fuzz: gemvIQ4_NL gemvIQ4_XS" {
    try std.testing.fuzz({}, struct {
        fn f(_: void, smith: *std.testing.Smith) !void {
            const clampF16 = struct {
                fn c(w: []u8, off: usize) void {
                    const raw = std.mem.readInt(u16, w[off..][0..2], .little);
                    if (raw & 0x7C00 == 0x7C00) {
                        w[off] = 0;
                        w[off + 1] = 0;
                    }
                }
            }.c;

            // -- IQ4_NL: 2 rows, k=32 --
            {
                const bpb = quant.iq4_nl_block_bytes; // 18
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
                for (0..n) |r| clampF16(&w, r * bpb);
                gemvIQ4_NL(&x, &w, &y, n, qk);
                for (y) |v| try std.testing.expect(std.math.isFinite(v));
            }

            // -- IQ4_XS: 2 rows, k=256 --
            {
                const bpb = quant.iq4_xs_block_bytes; // 136
                const bs = quant.quant_super_block_elems; // 256
                const n = 2;
                var x: [bs]f32 = undefined;
                var w: [n * bpb]u8 = undefined;
                var y: [n]f32 = undefined;
                var x_raw: [bs * 4]u8 = undefined;
                smith.bytesWithHash(&x_raw, 2);
                smith.bytesWithHash(&w, 3);
                x = @bitCast(x_raw);
                for (&x) |*v| if (!std.math.isFinite(v.*)) {
                    v.* = 0.0;
                };
                for (0..n) |r| clampF16(&w, r * bpb);
                gemvIQ4_XS(&x, &w, &y, n, bs);
                for (y) |v| try std.testing.expect(std.math.isFinite(v));
            }
        }
    }.f, .{});
}
