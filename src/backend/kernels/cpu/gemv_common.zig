//! Shared SIMD types, constants, and comptime row-loop helpers for CPU GEMV kernels.
//! Leaf module: imports only `std`, `activation_sparsity.zig`, and `prefetch.zig`.

const std = @import("std");
const builtin = @import("builtin");
const sparsity = @import("activation_sparsity.zig");
const prefetch = @import("prefetch.zig");

/// Whether the compile target enables AVX2 (x86_64 256-bit integer SIMD).
pub const has_avx2 = if (builtin.cpu.arch == .x86_64)
    std.Target.x86.featureSetHas(builtin.cpu.features, .avx2)
else
    false;

pub const V8 = @Vector(8, f32);
pub const V8u = @Vector(8, u8);
pub const V8i8 = @Vector(8, i8);
pub const V8u16 = @Vector(8, u16);
pub const V8i16 = @Vector(8, i16);
pub const V8u32 = @Vector(8, u32);
pub const V8i32 = @Vector(8, i32);
pub const V8f16 = @Vector(8, f16);
pub const V8f64 = @Vector(8, f64);
pub const V16u = @Vector(16, u8);
pub const V16i8 = @Vector(16, i8);
pub const V16i16 = @Vector(16, i16);
pub const V32u = @Vector(32, u8);
pub const V32i8 = @Vector(32, i8);
pub const V4 = @Vector(4, f32);
pub const V4u = @Vector(4, u8);
pub const V4u16 = @Vector(4, u16);
pub const V4i16 = @Vector(4, i16);
pub const V4u64 = @Vector(4, u64);

pub const v8zero: V8 = @splat(0.0);
pub const v8u_zero: V8u = @splat(0);
pub const v8i8_zero: V8i8 = @splat(0);
pub const v8i16_zero: V8i16 = @splat(0);
pub const v32u_zero: V32u = @splat(0);
pub const nib_mask: V8u = @splat(0x0F);
pub const q2_mask: V8u = @splat(0x03);
pub const one_u8: V8u = @splat(1);
pub const shift2: @Vector(8, u3) = @splat(2);
pub const shift4: @Vector(8, u3) = @splat(4);
pub const shift6: @Vector(8, u3) = @splat(6);
pub const bf16_shift: @Vector(8, u5) = @splat(16);
pub const q2_shuffle: @Vector(8, i32) = .{ 0, 0, 0, 0, 1, 1, 1, 1 };
pub const q2_shifts: @Vector(8, u3) = .{ 0, 2, 4, 6, 0, 2, 4, 6 };
pub const nib_mask_32: V32u = @splat(0x0F);
pub const shift4_32: @Vector(32, u3) = @splat(4);
pub const nib_mask_16: V16u = @splat(0x0F);
pub const shift4_16: @Vector(16, u3) = @splat(4);

const join16_mask: [32]i32 = .{
    0,  1,  2,  3,  4,  5,  6,  7,  8,  9,   10,  11,  12,  13,  14,  15,
    -1, -2, -3, -4, -5, -6, -7, -8, -9, -10, -11, -12, -13, -14, -15, -16,
};

/// Deinterleave mask mapping 32 linear elements to 4 contiguous 8-element stride-4 groups.
pub const stride4_shuffle32: [32]i32 = .{
    0, 4, 8,  12, 16, 20, 24, 28,
    1, 5, 9,  13, 17, 21, 25, 29,
    2, 6, 10, 14, 18, 22, 26, 30,
    3, 7, 11, 15, 19, 23, 27, 31,
};

const q2_s4_shifts: @Vector(4, u6) = .{ 0, 2, 4, 6 };
const q2_s4_mask: V4u64 = @splat(0x0303030303030303);

/// Sparse block-skip chunk size (elements) for unblocked element-level formats.
pub const elem_sparse_chunk: usize = 32;

/// Block size for on-the-fly Q8 activation quantization.
pub const q8_input_block_elems: usize = 32;
/// Maximum number of 32-element blocks supported by stack-allocated `XQuant` (`k <= 32768`).
pub const max_q8_blocks: usize = 1024;
/// Maximum number of 32-element blocks in a chunked L1d-resident `XQuantChunk` (1024 elems).
pub const max_q8_chunk_blocks: usize = 32;
/// Maximum number of tokens tiled together in `gemmQ*_Q8` (stack buffer: `8 * 1.5 KiB = 12 KiB`).
pub const max_gemm_q8_tokens: usize = 8;
/// Minimum input width `k` required to amortize on-the-fly Q8 activation quantization.
pub const q8_min_k: usize = 256;
/// Minimum output row count `n` required to amortize on-the-fly Q8 activation quantization.
pub const q8_min_n: usize = 64;
/// Upper bound on `|x[i]|` accepted by `quantizeXToQ8`.
const q8_max_abs_limit: f32 = 1.0e30;
/// Lower bound below which a block is treated as exact zero (prevents `127.0 / max_abs` overflow).
const q8_min_abs_limit: f32 = 1.0e-35;

/// Stack-allocated quantized activation buffer parameterized by block capacity.
/// Compact SoA layout (48 KiB for `max_q8_blocks = 1024`, 1.5 KiB for `max_q8_chunk_blocks = 32`).
pub fn XQuantBuf(comptime cap: usize) type {
    return struct {
        q: [cap][32]i8 align(32),
        d: [cap]f32,
        sum_i32: [cap]i32,
        sum_lo: [cap]i32,
        sum_hi: [cap]i32,
        n_blocks: usize,
    };
}

/// Full-width stack-allocated quantized activation buffer (`k <= 32768`, zero heap allocations).
pub const XQuant = XQuantBuf(max_q8_blocks);
/// L1d-resident chunked quantized activation buffer (`k_chunk <= 1024`, 1.5 KiB on stack).
pub const XQuantChunk = XQuantBuf(max_q8_chunk_blocks);

fn quantizeXBlocks(
    x: [*]const f32,
    nb: usize,
    out_q: [][32]i8,
    out_d: []f32,
    out_sum_i32: []i32,
    out_sum_lo: []i32,
    out_sum_hi: []i32,
) bool {
    const v_neg127: V8 = @splat(-127.0);
    const v_pos127: V8 = @splat(127.0);
    for (0..nb) |b| {
        const base = b * q8_input_block_elems;
        const x0: V8 = x[base..][0..8].*;
        const x1: V8 = x[base + 8 ..][0..8].*;
        const x2: V8 = x[base + 16 ..][0..8].*;
        const x3: V8 = x[base + 24 ..][0..8].*;
        // `v - v` yields NaN for any NaN or +/-Inf lane, avoiding max-swallow edge cases.
        const fin_v = (x0 - x0) + (x1 - x1) + (x2 - x2) + (x3 - x3);
        const max_v = @max(@max(@abs(x0), @abs(x1)), @max(@abs(x2), @abs(x3)));
        const max_abs = @reduce(.Max, max_v);
        if (!std.math.isFinite(@reduce(.Add, fin_v)) or !std.math.isFinite(max_abs) or max_abs > q8_max_abs_limit) {
            return false;
        }
        if (max_abs < q8_min_abs_limit) {
            out_q[b] = @splat(0);
            out_d[b] = 0.0;
            out_sum_i32[b] = 0;
            out_sum_lo[b] = 0;
            out_sum_hi[b] = 0;
            continue;
        }
        const inv_d: V8 = @splat(127.0 / max_abs);
        out_d[b] = max_abs / 127.0;
        // Clamp to [-127, 127] so negating in `vpsignb` can never overflow i8.
        const q0: V8i32 = @intFromFloat(@max(@min(@round(x0 * inv_d), v_pos127), v_neg127));
        const q1: V8i32 = @intFromFloat(@max(@min(@round(x1 * inv_d), v_pos127), v_neg127));
        const q2: V8i32 = @intFromFloat(@max(@min(@round(x2 * inv_d), v_pos127), v_neg127));
        const q3: V8i32 = @intFromFloat(@max(@min(@round(x3 * inv_d), v_pos127), v_neg127));
        const s_lo = @reduce(.Add, q0 + q1);
        const s_hi = @reduce(.Add, q2 + q3);
        out_sum_lo[b] = s_lo;
        out_sum_hi[b] = s_hi;
        out_sum_i32[b] = s_lo + s_hi;
        out_q[b][0..8].* = @as(V8i8, @intCast(q0));
        out_q[b][8..16].* = @as(V8i8, @intCast(q1));
        out_q[b][16..24].* = @as(V8i8, @intCast(q2));
        out_q[b][24..32].* = @as(V8i8, @intCast(q3));
    }
    return true;
}

/// Quantize `x[0..k]` into 32-element symmetric `i8` blocks clamped to `[-127, 127]`.
/// Returns `false` when `k` is out of range, unaligned to 32, or any element is
/// non-finite or exceeds `1e30` in magnitude (caller falls back to exact-f32).
pub fn quantizeXToQ8(x: [*]const f32, k: usize, out: *XQuant) bool {
    if (k < q8_min_k or k > max_q8_blocks * q8_input_block_elems or (k & (q8_input_block_elems - 1)) != 0) {
        return false;
    }
    const nb = k / q8_input_block_elems;
    if (!quantizeXBlocks(x, nb, &out.q, &out.d, &out.sum_i32, &out.sum_lo, &out.sum_hi)) return false;
    out.n_blocks = nb;
    return true;
}

/// Quantize a chunk `x[0..k]` (`32 <= k <= 1024`, multiple of 32) into `XQuantChunk`.
/// Returns `false` on out-of-range/unaligned `k` or any non-finite / extreme (`> 1e30`) element.
pub fn quantizeXToQ8Chunk(x: [*]const f32, k: usize, out: *XQuantChunk) bool {
    if (k < q8_input_block_elems or k > max_q8_chunk_blocks * q8_input_block_elems or (k & (q8_input_block_elems - 1)) != 0) {
        return false;
    }
    const nb = k / q8_input_block_elems;
    if (!quantizeXBlocks(x, nb, &out.q, &out.d, &out.sum_i32, &out.sum_lo, &out.sum_hi)) return false;
    out.n_blocks = nb;
    return true;
}

/// Permute each 32-element block in `xq.q` to stride-4 order matching 2-bit packed `qs`
/// (`q2_k`, `q3_k`, `tq2_0`). `sum_lo`, `sum_hi`, and `sum_i32` keep their linear definitions.
pub fn permuteXQuantStride4(xq: *XQuant) void {
    for (0..xq.n_blocks) |b| {
        const v: V32i8 = xq.q[b];
        xq.q[b] = @shuffle(i8, v, undefined, stride4_shuffle32);
    }
}

/// Concatenate two 16-byte vectors into `[lo[0..16], hi[0..16]]`.
pub inline fn join16To32(lo: V16u, hi: V16u) V32u {
    return @shuffle(u8, lo, hi, join16_mask);
}

/// Unpack 8 packed 2-bit bytes (32 elements) into stride-4 `V32u` order:
/// `[q0(0..8), q1(0..8), q2(0..8), q3(0..8)]`, matching `permuteXQuantStride4`.
pub inline fn unpackQ2Stride4(qs: [*]const u8) V32u {
    const raw: u64 = std.mem.readInt(u64, qs[0..8], .little);
    const shifted: V4u64 = (@as(V4u64, @splat(raw)) >> q2_s4_shifts) & q2_s4_mask;
    return @bitCast(shifted);
}

/// AVX2 pairwise multiply-add of unsigned `w_u8` and signed `x_i8` into 8 `i32` lane sums.
/// Callers must guarantee adjacent products sum within `i16` (`[-32768, 32767]`).
pub inline fn dotU8I8_32Vec(w_u8: V32u, x_i8: V32i8) V8i32 {
    if (comptime has_avx2) {
        const ones: V16i16 = @splat(1);
        const prod16 = asm ("vpmaddubsw %[x], %[w], %[out]"
            : [out] "=x" (-> V16i16),
            : [w] "x" (w_u8),
              [x] "x" (x_i8),
        );
        return asm ("vpmaddwd %[ones], %[p], %[out]"
            : [out] "=x" (-> V8i32),
            : [p] "x" (prod16),
              [ones] "x" (ones),
        );
    } else {
        var out: V8i32 = @splat(0);
        inline for (0..8) |lane| {
            var s: i32 = 0;
            inline for (0..4) |j| {
                s += @as(i32, w_u8[lane * 4 + j]) * @as(i32, x_i8[lane * 4 + j]);
            }
            out[lane] = s;
        }
        return out;
    }
}

/// AVX2 signed 32-element dot product returning 8 `i32` lane sums.
/// `x_i8` must be clamped to `[-127, 127]`, allowing `w_i8` across `[-128, 127]`
/// with zero `vpsignb` overflow and zero `vpmaddubsw` saturation (`128 * 127 * 2 = 32512`).
pub inline fn dotI8I8_32Vec(w_i8: V32i8, x_i8: V32i8) V8i32 {
    if (comptime has_avx2) {
        const abs_w = asm ("vpabsb %[w], %[out]"
            : [out] "=x" (-> V32u),
            : [w] "x" (w_i8),
        );
        const sgn_x = asm ("vpsignb %[w], %[x], %[out]"
            : [out] "=x" (-> V32i8),
            : [x] "x" (x_i8),
              [w] "x" (w_i8),
        );
        return dotU8I8_32Vec(abs_w, sgn_x);
    } else {
        var out: V8i32 = @splat(0);
        inline for (0..8) |lane| {
            var s: i32 = 0;
            inline for (0..4) |j| {
                s += @as(i32, w_i8[lane * 4 + j]) * @as(i32, x_i8[lane * 4 + j]);
            }
            out[lane] = s;
        }
        return out;
    }
}

/// Scalar reduction of a 32-element unsigned x signed integer dot product.
pub inline fn dotU8I8_32(w_u8: V32u, x_i8: V32i8) i32 {
    return @reduce(.Add, dotU8I8_32Vec(w_u8, x_i8));
}

/// Scalar reduction of a 32-element signed x signed integer dot product.
pub inline fn dotI8I8_32(w_i8: V32i8, x_i8: V32i8) i32 {
    return @reduce(.Add, dotI8I8_32Vec(w_i8, x_i8));
}

/// Dual-lane AVX2 `vpshufb`: looks up 32 nibble indices against duplicated 16-byte tables.
pub inline fn shuffleTable32(tbl_dup: V32i8, idx: V32u) V32i8 {
    if (comptime has_avx2) {
        return asm ("vpshufb %[idx], %[tbl], %[out]"
            : [out] "=x" (-> V32i8),
            : [tbl] "x" (tbl_dup),
              [idx] "x" (idx),
        );
    } else {
        const tbl_arr: [32]i8 = tbl_dup;
        const idx_arr: [32]u8 = idx;
        var out: [32]i8 = undefined;
        inline for (0..32) |i| {
            const half: usize = if (i < 16) 0 else 16;
            out[i] = tbl_arr[half + (idx_arr[i] & 0x0F)];
        }
        return out;
    }
}

/// Sum a `V8i32` vector into low (elements 0..15) and high (elements 16..31) halves.
pub inline fn reduceHalf16(v: V8i32) [2]i32 {
    return .{
        (v[0] + v[1]) + (v[2] + v[3]),
        (v[4] + v[5]) + (v[6] + v[7]),
    };
}

/// Sum a stride-4 `V8i32` vector into sub-block 0 (even lanes) and sub-block 1 (odd lanes).
pub inline fn reduceStride4Half16(v: V8i32) [2]i32 {
    return .{
        (v[0] + v[2]) + (v[4] + v[6]),
        (v[1] + v[3]) + (v[5] + v[7]),
    };
}

/// Read a little-endian f16 scale at `bp[off..][0..2]` and widen to f32.
pub inline fn readF16LE(bp: [*]const u8, off: usize) f32 {
    return @floatCast(@as(f16, @bitCast(std.mem.readInt(u16, bp[off..][0..2], .little))));
}

/// Unpack 8 2-bit unsigned values from 2 packed bytes (bits 0-1, 2-3, 4-5, 6-7 per byte).
pub inline fn unpackQ2_8u(qs: [*]const u8) V8u {
    const b: @Vector(2, u8) = qs[0..2].*;
    const rep: V8u = @shuffle(u8, b, b, q2_shuffle);
    return (rep >> q2_shifts) & q2_mask;
}

/// Convert 8 BF16 values (stored as `u16`) to `V8` f32 by shifting into the upper half.
pub inline fn bf16ToV8(w: [*]const u16) V8 {
    return @bitCast(@as(V8u32, @intCast(@as(V8u16, w[0..8].*))) << bf16_shift);
}

/// Read a single f16 element from `[*]const f16` as f32.
pub inline fn f16ToF32(w: [*]const f16) f32 {
    return @floatCast(w[0]);
}

/// Load 8 f16 elements from `[*]const f16` as `V8` f32.
pub inline fn f16ToV8(w: [*]const f16) V8 {
    return @floatCast(@as(V8f16, w[0..8].*));
}

/// Zero-cost SIMD deinterleave of 32 contiguous floats into 4 stride-4 `V8` lanes.
/// Lane `d` (`0..3`) holds elements `{d, d+4, d+8, d+12, d+16, d+20, d+24, d+28}`.
pub inline fn loadX32Stride4(x: [*]const f32) [4]V8 {
    const xb: @Vector(32, f32) = x[0..32].*;
    return .{
        @shuffle(f32, xb, undefined, [8]i32{ 0, 4, 8, 12, 16, 20, 24, 28 }),
        @shuffle(f32, xb, undefined, [8]i32{ 1, 5, 9, 13, 17, 21, 25, 29 }),
        @shuffle(f32, xb, undefined, [8]i32{ 2, 6, 10, 14, 18, 22, 26, 30 }),
        @shuffle(f32, xb, undefined, [8]i32{ 3, 7, 11, 15, 19, 23, 27, 31 }),
    };
}

/// Run `body(batch, row, ctx)` in batches of `batch` rows, then `body(1, row, ctx)` for the tail.
pub inline fn gemvRowLoop(
    comptime batch: usize,
    n: usize,
    ctx: anytype,
    comptime body: anytype,
) void {
    var row: usize = 0;
    if (batch > 1) {
        while (row + batch <= n) : (row += batch) body(batch, row, ctx);
    }
    while (row < n) : (row += 1) body(1, row, ctx);
}

/// Compute a 32-element-masked GEMV for element-level formats (`f16`, `bf16`, `fp8_e5m2`).
/// Uses 16-element dual-accumulator unrolling (`V8` x 2 per row) and cache-line-cadence prefetch.
pub inline fn gemvElem32Masked(
    comptime T: type,
    comptime batch: usize,
    comptime loadV8: anytype,
    comptime loadScalar: anytype,
    x: [*]const f32,
    w: [*]const T,
    y: [*]f32,
    n: usize,
    k: usize,
    mask: *const sparsity.BlockMask,
) void {
    const nb = (k + elem_sparse_chunk - 1) / elem_sparse_chunk;
    const block_bytes = elem_sparse_chunk * @sizeOf(T);
    const Ctx = struct {
        x: [*]const f32,
        w: [*]const T,
        y: [*]f32,
        k: usize,
        nb: usize,
        mask: *const sparsity.BlockMask,
    };
    const ctx = Ctx{ .x = x, .w = w, .y = y, .k = k, .nb = nb, .mask = mask };
    gemvRowLoop(batch, n, ctx, struct {
        inline fn run(comptime R: usize, row: usize, c: Ctx) void {
            var acc0: [R]V8 = @splat(v8zero);
            var acc1: [R]V8 = @splat(v8zero);
            var tail: [R]f32 = @splat(0.0);
            var roff: [R]usize = undefined;
            var wb: [R][*]const u8 = undefined;
            inline for (0..R) |r| {
                roff[r] = (row + r) * c.k;
                wb[r] = @ptrCast(c.w + roff[r]);
            }
            for (0..c.nb) |b| {
                inline for (0..R) |r| prefetch.weightBlockLine(wb[r], b, block_bytes);
                prefetch.activation(c.x, (b + 1) * elem_sparse_chunk);
                if (c.mask.isSparse(b)) continue;
                const bk = b * elem_sparse_chunk;
                if (bk + elem_sparse_chunk <= c.k) {
                    inline for (0..2) |pair| {
                        const idx0 = bk + pair * 16;
                        const idx1 = idx0 + 8;
                        const xv0: V8 = c.x[idx0..][0..8].*;
                        const xv1: V8 = c.x[idx1..][0..8].*;
                        inline for (0..R) |r| {
                            acc0[r] = @mulAdd(V8, xv0, loadV8(c.w + roff[r] + idx0), acc0[r]);
                            acc1[r] = @mulAdd(V8, xv1, loadV8(c.w + roff[r] + idx1), acc1[r]);
                        }
                    }
                } else {
                    var i: usize = bk;
                    while (i + 8 <= c.k) : (i += 8) {
                        const xv: V8 = c.x[i..][0..8].*;
                        inline for (0..R) |r| {
                            acc0[r] = @mulAdd(V8, xv, loadV8(c.w + roff[r] + i), acc0[r]);
                        }
                    }
                    while (i < c.k) : (i += 1) {
                        const xv = c.x[i];
                        inline for (0..R) |r| {
                            tail[r] = @mulAdd(f32, xv, loadScalar(c.w + roff[r] + i), tail[r]);
                        }
                    }
                }
            }
            inline for (0..R) |r| c.y[row + r] = @reduce(.Add, acc0[r] + acc1[r]) + tail[r];
        }
    }.run);
}

/// Compute a pre-quantized Q8 GEMV using `batch`-row batching, cache-line-cadence
/// prefetch, block-sparsity skipping, and a comptime `dotBlock(R, wb, b, xq) -> [R]f32`
/// callback. Caller guarantees `k` is a multiple of `qk_elems` matching `xq.n_blocks * 32`.
pub inline fn gemvQ8RowLoop(
    comptime batch: usize,
    comptime block_bytes: usize,
    comptime qk_elems: usize,
    xq: *const XQuant,
    w: [*]const u8,
    y: [*]f32,
    n: usize,
    k: usize,
    mask: *const sparsity.BlockMask,
    comptime dotBlock: anytype,
) void {
    comptime {
        std.debug.assert(qk_elems % q8_input_block_elems == 0);
    }
    const nb = k / qk_elems;
    std.debug.assert(nb * (qk_elems / q8_input_block_elems) == xq.n_blocks);
    const Ctx = struct {
        xq: *const XQuant,
        w: [*]const u8,
        y: [*]f32,
        nb: usize,
        mask: *const sparsity.BlockMask,
    };
    gemvRowLoop(batch, n, Ctx{ .xq = xq, .w = w, .y = y, .nb = nb, .mask = mask }, struct {
        inline fn run(comptime R: usize, row: usize, c: Ctx) void {
            const row_bytes = c.nb * block_bytes;
            var acc: [R]f32 = @splat(0.0);
            var rp: [R][*]const u8 = undefined;
            inline for (0..R) |r| rp[r] = c.w + (row + r) * row_bytes;
            for (0..c.nb) |b| {
                inline for (0..R) |r| prefetch.weightBlockLine(rp[r], b, block_bytes);
                if (c.mask.isSparse(b)) continue;
                if (comptime qk_elems == q8_input_block_elems) {
                    if (c.xq.d[b] == 0.0) continue;
                }
                var bp: [R][*]const u8 = undefined;
                inline for (0..R) |r| bp[r] = rp[r] + b * block_bytes;
                const d = dotBlock(R, bp, b, c.xq);
                inline for (0..R) |r| acc[r] += d[r];
            }
            inline for (0..R) |r| c.y[row + r] = acc[r];
        }
    }.run);
}

/// Compute one chunked Q8 tiled GEMM pass for `T` tokens over `n_rows` output rows.
/// `w` points at block `0` of row `0` in this chunk; `w_row_bytes` is the full row stride.
/// When `first_chunk` is true, output cells are overwritten; otherwise accumulated with `+=`.
pub inline fn gemmQ8RowLoop(
    comptime T: usize,
    comptime block_bytes: usize,
    comptime qk_elems: usize,
    xq: *const [T]XQuantChunk,
    w: [*]const u8,
    w_row_bytes: usize,
    y: [*]f32,
    y_stride: usize,
    n_rows: usize,
    chunk_k: usize,
    first_chunk: bool,
    comptime dotBlock: anytype,
) void {
    comptime {
        std.debug.assert(qk_elems % q8_input_block_elems == 0);
    }
    const nb = chunk_k / qk_elems;
    std.debug.assert(nb * (qk_elems / q8_input_block_elems) == xq[0].n_blocks);
    for (0..n_rows) |row| {
        const rp = w + row * w_row_bytes;
        var acc: [T]f32 = @splat(0.0);
        for (0..nb) |b| {
            prefetch.weightBlockLine(rp, b, block_bytes);
            dotBlock(T, rp + b * block_bytes, b, xq, &acc);
        }
        if (first_chunk) {
            inline for (0..T) |t| y[t * y_stride + row] = acc[t];
        } else {
            inline for (0..T) |t| y[t * y_stride + row] += acc[t];
        }
    }
}

test "dotU8I8_32 and dotI8I8_32 handle full signed -128 range without saturation" {
    const w_neg128: V32i8 = @splat(-128);
    const x_neg127: V32i8 = @splat(-127);
    const x_pos127: V32i8 = @splat(127);
    // 32 * (-128) * (-127) = 520192; 32 * (-128) * 127 = -520192.
    try std.testing.expectEqual(@as(i32, 520192), dotI8I8_32(w_neg128, x_neg127));
    try std.testing.expectEqual(@as(i32, -520192), dotI8I8_32(w_neg128, x_pos127));

    const w_u63: V32u = @splat(63);
    try std.testing.expectEqual(@as(i32, 32 * 63 * 127), dotU8I8_32(w_u63, x_pos127));
    try std.testing.expectEqual(@as(i32, -32 * 63 * 127), dotU8I8_32(w_u63, x_neg127));
}

test "quantizeXToQ8 handles zeros, bounds, and non-finite inputs" {
    var xq: XQuant = undefined;
    var x: [256]f32 = @splat(1.0);
    // Block 1 all zeros, block 2 subnormal below q8_min_abs_limit.
    @memset(x[32..64], 0.0);
    @memset(x[64..96], 1.0e-40);
    try std.testing.expect(quantizeXToQ8(&x, x.len, &xq));
    try std.testing.expectEqual(@as(usize, 8), xq.n_blocks);
    try std.testing.expectEqual(@as(i32, 32 * 127), xq.sum_i32[0]);
    try std.testing.expectEqual(@as(i32, 16 * 127), xq.sum_lo[0]);
    try std.testing.expectEqual(@as(i32, 16 * 127), xq.sum_hi[0]);
    try std.testing.expectEqual(@as(f32, 0.0), xq.d[1]);
    try std.testing.expectEqual(@as(i32, 0), xq.sum_i32[1]);
    try std.testing.expectEqual(@as(f32, 0.0), xq.d[2]);
    try std.testing.expectEqual(@as(i32, 0), xq.sum_i32[2]);

    // Reject too-small, unaligned, and non-finite / out-of-range inputs.
    try std.testing.expect(!quantizeXToQ8(&x, 128, &xq));
    try std.testing.expect(!quantizeXToQ8(&x, 255, &xq));
    x[10] = std.math.nan(f32);
    try std.testing.expect(!quantizeXToQ8(&x, x.len, &xq));
    x[10] = std.math.inf(f32);
    try std.testing.expect(!quantizeXToQ8(&x, x.len, &xq));
    x[10] = 1.0e35;
    try std.testing.expect(!quantizeXToQ8(&x, x.len, &xq));
}

test "quantizeXToQ8Chunk accepts tail sizes and rejects invalid inputs" {
    var xc: XQuantChunk = undefined;
    var x: [1056]f32 = @splat(0.5);
    try std.testing.expect(quantizeXToQ8Chunk(&x, 32, &xc));
    try std.testing.expectEqual(@as(usize, 1), xc.n_blocks);
    try std.testing.expect(quantizeXToQ8Chunk(&x, 1024, &xc));
    try std.testing.expectEqual(@as(usize, 32), xc.n_blocks);
    try std.testing.expect(!quantizeXToQ8Chunk(&x, 0, &xc));
    try std.testing.expect(!quantizeXToQ8Chunk(&x, 48, &xc));
    try std.testing.expect(!quantizeXToQ8Chunk(&x, 1056, &xc));
    x[5] = std.math.nan(f32);
    try std.testing.expect(!quantizeXToQ8Chunk(&x, 64, &xc));
}

test "unpackQ2Stride4 matches permuteXQuantStride4 layout" {
    const qs: [8]u8 = .{ 0xE4, 0x1B, 0x55, 0xAA, 0x00, 0xFF, 0x27, 0xD8 };
    const u = unpackQ2Stride4(&qs);
    const arr: [32]u8 = u;
    for (0..8) |i| {
        try std.testing.expectEqual(qs[i] & 0x03, arr[i]);
        try std.testing.expectEqual((qs[i] >> 2) & 0x03, arr[8 + i]);
        try std.testing.expectEqual((qs[i] >> 4) & 0x03, arr[16 + i]);
        try std.testing.expectEqual((qs[i] >> 6) & 0x03, arr[24 + i]);
    }
}
