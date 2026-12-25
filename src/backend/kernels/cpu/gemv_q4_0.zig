//! CPU GEMV kernel for Q4_0 quantization.
//! 32 values per block, 18 bytes (f16 scale + 16 nibble-packed bytes).
//! Layout: byte j (j=0..15) contains element j in its low nibble and element j+16 in its high nibble.
//! 4-row batching with V8 SIMD for x-vector cache reuse.

const std = @import("std");
const quant = @import("../../../ops/quant.zig");
const sparsity = @import("activation_sparsity.zig");
const prefetch = @import("prefetch.zig");
const common = @import("gemv_common.zig");
const V8 = common.V8;
const V8u = common.V8u;
const V8i16 = common.V8i16;
const v8zero = common.v8zero;
const nib_mask = common.nib_mask;
const shift4 = common.shift4;
/// Q4_0 dequant bias: 4-bit unsigned [0..15] centered to signed [-8..7].
const q4_0_dequant_bias: i8 = -8;
const q4_bias: V8i16 = @splat(q4_0_dequant_bias);

inline fn dotQ4_0Tile(
    comptime R: usize,
    comptime T: usize,
    x: [*]const f32,
    w: [*]const u8,
    y: [*]f32,
    y_stride: usize,
    row_start: usize,
    k: usize,
    mask: ?*const sparsity.BlockMask,
) void {
    const bpb = quant.q4_0_block_bytes;
    const qk = quant.quant_block_elems;
    const nb = (k + qk - 1) / qk;
    const row_bytes = nb * bpb;

    var acc: [R][T]V8 = @splat(@splat(v8zero));
    var rp: [R][*]const u8 = undefined;
    inline for (0..R) |r| rp[r] = w + (row_start + r) * row_bytes;

    for (0..nb) |b| {
        // Weight stream: temporal hint paced at 64B cache-line cadence.
        inline for (0..R) |r| prefetch.weightBlockLine(rp[r], b, bpb);
        if (comptime T == 1) {
            prefetch.activation(x, (b + 1) * qk);
            if (mask) |m| if (m.isSparse(b)) continue;
        }

        var bp: [R][*]const u8 = undefined;
        var d: [R]f32 = undefined;
        inline for (0..R) |r| {
            bp[r] = rp[r] + b * bpb;
            d[r] = common.readF16LE(bp[r], 0);
        }
        const bk = b * qk;

        if (bk + qk - 1 < k) {
            if (comptime T == 1) {
                const x_lo: V8 = x[bk..][0..8].*;
                const x_lo2: V8 = x[bk + 8 ..][0..8].*;
                const x_hi: V8 = x[bk + 16 ..][0..8].*;
                const x_hi2: V8 = x[bk + 24 ..][0..8].*;
                inline for (0..R) |r| {
                    const raw0: V8u = bp[r][2..10].*;
                    const raw1: V8u = bp[r][10..18].*;
                    const lo: V8 = @floatFromInt(@as(V8i16, @intCast(raw0 & nib_mask)) + q4_bias);
                    const hi: V8 = @floatFromInt(@as(V8i16, @intCast(raw0 >> shift4)) + q4_bias);
                    const lo2: V8 = @floatFromInt(@as(V8i16, @intCast(raw1 & nib_mask)) + q4_bias);
                    const hi2: V8 = @floatFromInt(@as(V8i16, @intCast(raw1 >> shift4)) + q4_bias);
                    const block_v = @mulAdd(V8, x_lo, lo, @mulAdd(V8, x_lo2, lo2, @mulAdd(V8, x_hi, hi, x_hi2 * hi2)));
                    acc[r][0] = @mulAdd(V8, @as(V8, @splat(d[r])), block_v, acc[r][0]);
                }
            } else {
                inline for (0..R) |r| {
                    const dv: V8 = @splat(d[r]);
                    const raw0: V8u = bp[r][2..10].*;
                    const raw1: V8u = bp[r][10..18].*;
                    const lo: V8 = @floatFromInt(@as(V8i16, @intCast(raw0 & nib_mask)) + q4_bias);
                    const hi: V8 = @floatFromInt(@as(V8i16, @intCast(raw0 >> shift4)) + q4_bias);
                    const lo2: V8 = @floatFromInt(@as(V8i16, @intCast(raw1 & nib_mask)) + q4_bias);
                    const hi2: V8 = @floatFromInt(@as(V8i16, @intCast(raw1 >> shift4)) + q4_bias);
                    inline for (0..T) |t| {
                        const x_base = t * k + bk;
                        const x_lo: V8 = x[x_base..][0..8].*;
                        const x_lo2: V8 = x[x_base + 8 ..][0..8].*;
                        const x_hi: V8 = x[x_base + 16 ..][0..8].*;
                        const x_hi2: V8 = x[x_base + 24 ..][0..8].*;
                        const block_v = @mulAdd(V8, x_lo, lo, @mulAdd(V8, x_lo2, lo2, @mulAdd(V8, x_hi, hi, x_hi2 * hi2)));
                        acc[r][t] = @mulAdd(V8, dv, block_v, acc[r][t]);
                    }
                }
            }
        } else {
            var bs: [R][T]f32 = @splat(@splat(0.0));
            for (0..qk / 2) |j| {
                const gi0 = bk + j;
                const gi1 = bk + j + qk / 2;
                if (gi0 < k) {
                    inline for (0..R) |r| {
                        const w0: f32 = @floatFromInt(@as(i8, @intCast(bp[r][2 + j] & 0x0F)) + q4_0_dequant_bias);
                        inline for (0..T) |t| bs[r][t] = @mulAdd(f32, x[t * k + gi0], w0, bs[r][t]);
                    }
                }
                if (gi1 < k) {
                    inline for (0..R) |r| {
                        const w1: f32 = @floatFromInt(@as(i8, @intCast(bp[r][2 + j] >> 4)) + q4_0_dequant_bias);
                        inline for (0..T) |t| bs[r][t] = @mulAdd(f32, x[t * k + gi1], w1, bs[r][t]);
                    }
                }
            }
            inline for (0..R) |r| {
                inline for (0..T) |t| acc[r][t][0] = @mulAdd(f32, bs[r][t], d[r], acc[r][t][0]);
            }
        }
    }
    inline for (0..R) |r| {
        inline for (0..T) |t| y[t * y_stride + row_start + r] = @reduce(.Add, acc[r][t]);
    }
}

/// Q4_0 GEMV: y = W @ x. 4-row batched with V8 SIMD using a caller-computed BlockMask.
pub fn gemvQ4_0Masked(x: [*]const f32, w: [*]const u8, y: [*]f32, n: usize, k: usize, mask: *const sparsity.BlockMask) void {
    const Ctx = struct { x: [*]const f32, w: [*]const u8, y: [*]f32, k: usize, mask: *const sparsity.BlockMask };
    common.gemvRowLoop(4, n, Ctx{ .x = x, .w = w, .y = y, .k = k, .mask = mask }, struct {
        inline fn run(comptime R: usize, row: usize, c: Ctx) void {
            dotQ4_0Tile(R, 1, c.x, c.w, c.y, 0, row, c.k, c.mask);
        }
    }.run);
}

inline fn unpackQ4_0U8(bp: [*]const u8) common.V32u {
    const raw16: common.V16u = bp[2..18].*;
    return common.join16To32(raw16 & common.nib_mask_16, raw16 >> common.shift4_16);
}

/// Q4_0 GEMV using pre-quantized `XQuant` and AVX2 unsigned `vpmaddubsw` + `vpmaddwd`.
/// Caller guarantees `k == xq.n_blocks * 32`.
pub fn gemvQ4_0_Q8(xq: *const common.XQuant, w: [*]const u8, y: [*]f32, n: usize, k: usize, mask: *const sparsity.BlockMask) void {
    common.gemvQ8RowLoop(4, quant.q4_0_block_bytes, quant.quant_block_elems, xq, w, y, n, k, mask, struct {
        inline fn dot(comptime R: usize, bp: [R][*]const u8, b: usize, c_xq: *const common.XQuant) [R]f32 {
            const xd = c_xq.d[b];
            const xv: common.V32i8 = c_xq.q[b];
            const bias_sum = 8 * c_xq.sum_i32[b];
            var out: [R]f32 = undefined;
            inline for (0..R) |r| {
                const d = common.readF16LE(bp[r], 0);
                const d_i = common.dotU8I8_32(unpackQ4_0U8(bp[r]), xv);
                out[r] = @as(f32, @floatFromInt(d_i - bias_sum)) * (d * xd);
            }
            return out;
        }
    }.dot);
}

/// Q4_0 GEMV: y = W @ x. Computes the sparsity mask once and delegates to `gemvQ4_0Masked`.
pub fn gemvQ4_0(x: [*]const f32, w: [*]const u8, y: [*]f32, n: usize, k: usize) void {
    const qk = quant.quant_block_elems;
    const nb = (k + qk - 1) / qk;
    const mask = sparsity.blockMask(x, nb, qk, k);
    gemvQ4_0Masked(x, w, y, n, k, &mask);
}

/// Tiled Q4_0 GEMM for `T` tokens over `n_rows` output rows: dequantizes each
/// weight block once and accumulates against `T` activation vectors in registers.
/// `x` has shape [T][n_in]; `y` has stride `y_stride` between token rows.
pub fn gemmQ4_0Rows(
    comptime T: usize,
    x: [*]const f32,
    w: [*]const u8,
    y: [*]f32,
    y_stride: usize,
    n_rows: usize,
    n_in: usize,
) void {
    for (0..n_rows) |row| {
        dotQ4_0Tile(1, T, x, w, y, y_stride, row, n_in, null);
    }
}

/// Chunked AVX2 Q8 tiled Q4_0 GEMM: unpacks each weight block once and reuses it across `T` tokens.
pub fn gemmQ4_0_Q8Chunk(
    comptime T: usize,
    xq: *const [T]common.XQuantChunk,
    w: [*]const u8,
    w_row_bytes: usize,
    y: [*]f32,
    y_stride: usize,
    n_rows: usize,
    chunk_k: usize,
    first_chunk: bool,
) void {
    common.gemmQ8RowLoop(T, quant.q4_0_block_bytes, quant.quant_block_elems, xq, w, w_row_bytes, y, y_stride, n_rows, chunk_k, first_chunk, struct {
        inline fn dot(comptime TT: usize, bp: [*]const u8, b: usize, c_xq: *const [TT]common.XQuantChunk, acc: *[TT]f32) void {
            const d = common.readF16LE(bp, 0);
            const w_u8 = unpackQ4_0U8(bp);
            inline for (0..TT) |t| {
                const xd = c_xq[t].d[b];
                if (xd != 0.0) {
                    const d_i = common.dotU8I8_32(w_u8, c_xq[t].q[b]);
                    acc[t] = @mulAdd(f32, @floatFromInt(d_i - 8 * c_xq[t].sum_i32[b]), d * xd, acc[t]);
                }
            }
        }
    }.dot);
}

test "gemvQ4_0 all zeros (nibble 8 bias cancels)" {
    // Q4_0: nibble value 8 → dequantized = 8 - 8 = 0.
    // 4 rows, k=32, scale=1.0, all nibbles=8 → all weights=0 → y = 0.
    const bpb = quant.q4_0_block_bytes; // 18
    var w: [4 * bpb]u8 = undefined;
    for (0..4) |r| {
        const base = r * bpb;
        // f16(1.0) = 0x3C00 little-endian
        w[base] = 0x00;
        w[base + 1] = 0x3C;
        // Each byte: lo nibble=8, hi nibble=8 → 0x88
        for (0..16) |i| w[base + 2 + i] = 0x88;
    }
    var x: [32]f32 = undefined;
    for (&x) |*v| v.* = 1.0;
    var y: [4]f32 = undefined;
    gemvQ4_0(&x, &w, &y, 4, 32);
    for (0..4) |i| try std.testing.expectApproxEqAbs(@as(f32, 0.0), y[i], 1e-4);
}

test "gemvQ4_0 uniform positive weights" {
    // Q4_0: nibble value 9 → dequantized = 9 - 8 = 1.
    // 4 rows, k=32, scale=1.0, all nibbles=9 → all weights=1.
    // x = all 1.0 → each y[i] = 1.0 * 32 * 1 = 32.0
    const bpb = quant.q4_0_block_bytes;
    var w: [4 * bpb]u8 = undefined;
    for (0..4) |r| {
        const base = r * bpb;
        w[base] = 0x00;
        w[base + 1] = 0x3C; // f16(1.0)
        // lo nibble=9, hi nibble=9 → 0x99
        for (0..16) |i| w[base + 2 + i] = 0x99;
    }
    var x: [32]f32 = undefined;
    for (&x) |*v| v.* = 1.0;
    var y: [4]f32 = undefined;
    gemvQ4_0(&x, &w, &y, 4, 32);
    for (0..4) |i| try std.testing.expectApproxEqAbs(@as(f32, 32.0), y[i], 1e-4);
}

test "gemvQ4_0 negative weights" {
    // Q4_0: nibble value 5 → dequantized = 5 - 8 = -3.
    // 2 rows, k=32, scale=1.0, all nibbles=5 → all weights=-3.
    // x = all 1.0 → each y[i] = 1.0 * 32 * (-3) = -96.0
    const bpb = quant.q4_0_block_bytes;
    var w: [2 * bpb]u8 = undefined;
    for (0..2) |r| {
        const base = r * bpb;
        w[base] = 0x00;
        w[base + 1] = 0x3C; // f16(1.0)
        // lo nibble=5, hi nibble=5 → 0x55
        for (0..16) |i| w[base + 2 + i] = 0x55;
    }
    var x: [32]f32 = undefined;
    for (&x) |*v| v.* = 1.0;
    var y: [2]f32 = undefined;
    gemvQ4_0(&x, &w, &y, 2, 32);
    for (0..2) |i| try std.testing.expectApproxEqAbs(@as(f32, -96.0), y[i], 1e-4);
}

test "gemvQ4_0 single row scalar tail" {
    // n=1 exercises the single-row fallback path.
    // scale=0.5, all nibbles=10 → weight=2, x=all 1.0
    // y[0] = 0.5 * 32 * 2 = 32.0
    const bpb = quant.q4_0_block_bytes;
    var w: [bpb]u8 = undefined;
    // f16(0.5) = 0x3800 little-endian
    w[0] = 0x00;
    w[1] = 0x38;
    // lo nibble=10, hi nibble=10 → 0xAA
    for (0..16) |i| w[2 + i] = 0xAA;
    var x: [32]f32 = undefined;
    for (&x) |*v| v.* = 1.0;
    var y: [1]f32 = undefined;
    gemvQ4_0(&x, &w, &y, 1, 32);
    try std.testing.expectApproxEqAbs(@as(f32, 32.0), y[0], 0.01);
}

test "fuzz: gemvQ4_0" {
    try std.testing.fuzz({}, struct {
        fn f(_: void, smith: *std.testing.Smith) !void {
            const bpb = quant.q4_0_block_bytes; // 18
            const qk = quant.quant_block_elems; // 32
            const n = 5;
            const k = qk; // one block per row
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
            // Clamp f16 scale bytes to finite: mask inf/nan (exponent all-ones = 0x7C00).
            for (0..n) |r| {
                const base = r * bpb;
                const scale_raw = std.mem.readInt(u16, w[base..][0..2], .little);
                if (scale_raw & 0x7C00 == 0x7C00) {
                    w[base] = 0;
                    w[base + 1] = 0;
                }
            }
            gemvQ4_0(&x, &w, &y, n, k);
            for (y) |v| try std.testing.expect(std.math.isFinite(v));
        }
    }.f, .{});
}

test "gemmQ4_0_Q8Chunk matches gemmQ4_0Rows within 1% across chunks" {
    const bpb = quant.q4_0_block_bytes;
    const T = 8;
    const n_rows = 5;
    const n_in = 1152; // 1024 full chunk + 128 tail chunk
    const nb = n_in / quant.quant_block_elems;
    const rb = nb * bpb;
    var prng = std.Random.DefaultPrng.init(0x40400001);
    const rng = prng.random();

    var w: [n_rows * rb]u8 = undefined;
    for (0..n_rows * nb) |bi| {
        const bp = w[bi * bpb ..][0..bpb];
        const sc: f16 = @floatCast(0.1 + rng.float(f32) * 0.8);
        std.mem.writeInt(u16, bp[0..2], @bitCast(sc), .little);
        for (bp[2..]) |*b| b.* = rng.int(u8);
    }
    var x: [T * n_in]f32 = undefined;
    for (&x) |*v| v.* = (rng.float(f32) * 2.0 - 1.0) * 2.0;

    var y_ref: [T * n_rows]f32 = undefined;
    var y_q8: [T * n_rows]f32 = @splat(0.0);
    gemmQ4_0Rows(T, &x, &w, &y_ref, n_rows, n_rows, n_in);

    var k_off: usize = 0;
    while (k_off < n_in) {
        const chunk_k = @min(common.max_q8_chunk_blocks * common.q8_input_block_elems, n_in - k_off);
        var xq: [T]common.XQuantChunk = undefined;
        for (0..T) |t| try std.testing.expect(common.quantizeXToQ8Chunk(x[t * n_in + k_off ..].ptr, chunk_k, &xq[t]));
        const b_off = k_off / quant.quant_block_elems;
        gemmQ4_0_Q8Chunk(T, &xq, w[b_off * bpb ..].ptr, rb, &y_q8, n_rows, n_rows, chunk_k, k_off == 0);
        k_off += chunk_k;
    }

    var err_sq: f64 = 0.0;
    var ref_sq: f64 = 0.0;
    for (0..T * n_rows) |i| {
        const diff: f64 = @as(f64, y_q8[i]) - @as(f64, y_ref[i]);
        err_sq += diff * diff;
        ref_sq += @as(f64, y_ref[i]) * @as(f64, y_ref[i]);
    }
    try std.testing.expect(ref_sq > 0.0);
    try std.testing.expect(@sqrt(err_sq / ref_sq) < 0.01);
}
