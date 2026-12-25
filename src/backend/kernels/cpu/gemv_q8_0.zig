//! CPU GEMV kernel for Q8_0 quantization.
//! 32 values per block, 34 bytes (f16 scale + 32 signed bytes).
//! 4-row batching with V8 SIMD and vector byte widening.

const std = @import("std");
const quant = @import("../../../ops/quant.zig");
const sparsity = @import("activation_sparsity.zig");
const prefetch = @import("prefetch.zig");
const common = @import("gemv_common.zig");
const V8 = common.V8;
const v8zero = common.v8zero;

/// Widen 8 packed i8 bytes into a V8 float vector via i8->i16->f32 SIMD chain.
inline fn widenI8(raw: @Vector(8, u8)) V8 {
    return @floatFromInt(@as(common.V8i16, @intCast(@as(common.V8i8, @bitCast(raw)))));
}

inline fn dotQ8_0Tile(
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
    const bpb = quant.q8_0_block_bytes;
    const qk = quant.quant_block_elems;
    const nb = (k + qk - 1) / qk;
    const row_bytes = nb * bpb;

    var sum: [R][T]V8 = @splat(@splat(v8zero));
    var rp: [R][*]const u8 = undefined;
    inline for (0..R) |r| rp[r] = w + (row_start + r) * row_bytes;

    for (0..nb) |b| {
        inline for (0..R) |r| prefetch.weightBlockLine(rp[r], b, bpb);
        if (comptime T == 1) {
            prefetch.activation(x, (b + 1) * qk);
            if (mask) |m| if (m.isSparse(b)) continue;
        }
        var bp: [R][*]const u8 = undefined;
        var s: [R]f32 = undefined;
        inline for (0..R) |r| {
            bp[r] = rp[r] + b * bpb;
            s[r] = common.readF16LE(bp[r], 0);
        }
        const bk = b * qk;

        if (bk + qk - 1 < k) {
            var acc: [R][T]V8 = @splat(@splat(v8zero));
            if (comptime T == 1) {
                inline for (0..4) |chunk| {
                    const off = chunk * 8;
                    const xv: V8 = x[bk + off ..][0..8].*;
                    inline for (0..R) |r| {
                        acc[r][0] = @mulAdd(V8, xv, widenI8(bp[r][2 + off ..][0..8].*), acc[r][0]);
                    }
                }
            } else {
                inline for (0..4) |chunk| {
                    const off = chunk * 8;
                    inline for (0..R) |r| {
                        const wv = widenI8(bp[r][2 + off ..][0..8].*);
                        inline for (0..T) |t| {
                            const xv: V8 = x[t * k + bk + off ..][0..8].*;
                            acc[r][t] = @mulAdd(V8, xv, wv, acc[r][t]);
                        }
                    }
                }
            }
            inline for (0..R) |r| {
                const sv: V8 = @splat(s[r]);
                inline for (0..T) |t| sum[r][t] = @mulAdd(V8, acc[r][t], sv, sum[r][t]);
            }
        } else {
            var acc: [R][T]V8 = @splat(@splat(v8zero));
            var i: usize = 0;
            while (i + 8 <= qk and bk + i + 7 < k) : (i += 8) {
                const ki = bk + i;
                inline for (0..R) |r| {
                    const wv = widenI8(bp[r][2 + i ..][0..8].*);
                    inline for (0..T) |t| {
                        const xv: V8 = x[t * k + ki ..][0..8].*;
                        acc[r][t] = @mulAdd(V8, xv, wv, acc[r][t]);
                    }
                }
            }
            var tail: [R][T]f32 = @splat(@splat(0.0));
            while (i < qk) : (i += 1) {
                const ki = bk + i;
                if (ki < k) {
                    inline for (0..R) |r| {
                        const w_s: f32 = @floatFromInt(@as(i8, @bitCast(bp[r][2 + i])));
                        inline for (0..T) |t| tail[r][t] = @mulAdd(f32, x[t * k + ki], w_s, tail[r][t]);
                    }
                }
            }
            inline for (0..R) |r| {
                const sv: V8 = @splat(s[r]);
                inline for (0..T) |t| {
                    sum[r][t] = @mulAdd(V8, acc[r][t], sv, sum[r][t]);
                    sum[r][t][0] = @mulAdd(f32, tail[r][t], s[r], sum[r][t][0]);
                }
            }
        }
    }
    inline for (0..R) |r| {
        inline for (0..T) |t| y[t * y_stride + row_start + r] = @reduce(.Add, sum[r][t]);
    }
}

/// Q8_0 GEMV: y = W @ x. 4-row batched with V8 fused multiply-accumulate.
/// Uses a caller-computed BlockMask and defers @reduce to once per row.
pub fn gemvQ8_0Masked(x: [*]const f32, w: [*]const u8, y: [*]f32, n: usize, k: usize, mask: *const sparsity.BlockMask) void {
    const Ctx = struct { x: [*]const f32, w: [*]const u8, y: [*]f32, k: usize, mask: *const sparsity.BlockMask };
    common.gemvRowLoop(4, n, Ctx{ .x = x, .w = w, .y = y, .k = k, .mask = mask }, struct {
        inline fn run(comptime R: usize, row: usize, c: Ctx) void {
            dotQ8_0Tile(R, 1, c.x, c.w, c.y, 0, row, c.k, c.mask);
        }
    }.run);
}

/// Q8_0 GEMV using pre-quantized `XQuant` and AVX2 signed integer dot products.
/// Caller guarantees `k == xq.n_blocks * 32`.
pub fn gemvQ8_0_Q8(xq: *const common.XQuant, w: [*]const u8, y: [*]f32, n: usize, k: usize, mask: *const sparsity.BlockMask) void {
    common.gemvQ8RowLoop(4, quant.q8_0_block_bytes, quant.quant_block_elems, xq, w, y, n, k, mask, struct {
        inline fn dot(comptime R: usize, bp: [R][*]const u8, b: usize, c_xq: *const common.XQuant) [R]f32 {
            const xd = c_xq.d[b];
            const xv: common.V32i8 = c_xq.q[b];
            var out: [R]f32 = undefined;
            inline for (0..R) |r| {
                const d = common.readF16LE(bp[r], 0);
                const wv: common.V32i8 = @bitCast(@as(common.V32u, bp[r][2..34].*));
                out[r] = @as(f32, @floatFromInt(common.dotI8I8_32(wv, xv))) * (d * xd);
            }
            return out;
        }
    }.dot);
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
    for (0..n_rows) |row| {
        dotQ8_0Tile(1, T, x, w, y, y_stride, row, n_in, null);
    }
}

/// Chunked AVX2 Q8 tiled Q8_0 GEMM: reuses each loaded weight block across `T` tokens.
pub fn gemmQ8_0_Q8Chunk(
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
    common.gemmQ8RowLoop(T, quant.q8_0_block_bytes, quant.quant_block_elems, xq, w, w_row_bytes, y, y_stride, n_rows, chunk_k, first_chunk, struct {
        inline fn dot(comptime TT: usize, bp: [*]const u8, b: usize, c_xq: *const [TT]common.XQuantChunk, acc: *[TT]f32) void {
            const d = common.readF16LE(bp, 0);
            const wv: common.V32i8 = @bitCast(@as(common.V32u, bp[2..34].*));
            inline for (0..TT) |t| {
                const xd = c_xq[t].d[b];
                if (xd != 0.0) {
                    acc[t] = @mulAdd(f32, @floatFromInt(common.dotI8I8_32(wv, c_xq[t].q[b])), d * xd, acc[t]);
                }
            }
        }
    }.dot);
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

test "gemmQ8_0_Q8Chunk matches gemmQ8_0Rows within 1% across chunks" {
    const bpb = quant.q8_0_block_bytes;
    const T = 4;
    const n_rows = 6;
    const n_in = 1152; // 1024 full chunk + 128 tail chunk
    const nb = n_in / quant.quant_block_elems;
    const rb = nb * bpb;
    var prng = std.Random.DefaultPrng.init(0x80800001);
    const rng = prng.random();

    var w: [n_rows * rb]u8 = undefined;
    for (0..n_rows * nb) |bi| {
        const bp = w[bi * bpb ..][0..bpb];
        const sc: f16 = @floatCast(0.05 + rng.float(f32) * 0.5);
        std.mem.writeInt(u16, bp[0..2], @bitCast(sc), .little);
        for (bp[2..]) |*b| b.* = @bitCast(@as(i8, @intCast(rng.intRangeAtMost(i32, -120, 120))));
    }
    var x: [T * n_in]f32 = undefined;
    for (&x) |*v| v.* = (rng.float(f32) * 2.0 - 1.0) * 2.0;

    var y_ref: [T * n_rows]f32 = undefined;
    var y_q8: [T * n_rows]f32 = @splat(0.0);
    gemmQ8_0Rows(T, &x, &w, &y_ref, n_rows, n_rows, n_in);

    var k_off: usize = 0;
    while (k_off < n_in) {
        const chunk_k = @min(common.max_q8_chunk_blocks * common.q8_input_block_elems, n_in - k_off);
        var xq: [T]common.XQuantChunk = undefined;
        for (0..T) |t| try std.testing.expect(common.quantizeXToQ8Chunk(x[t * n_in + k_off ..].ptr, chunk_k, &xq[t]));
        const b_off = k_off / quant.quant_block_elems;
        gemmQ8_0_Q8Chunk(T, &xq, w[b_off * bpb ..].ptr, rb, &y_q8, n_rows, n_rows, chunk_k, k_off == 0);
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
