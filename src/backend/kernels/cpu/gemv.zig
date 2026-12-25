//! CPU GEMV dispatcher for all quantization formats.
//! Each format's kernel lives in its own file for independent iteration and testing.
//! This file provides the unified dispatch interface used by the CPU backend.
//!
//! Activation sparsity: FFN outputs (after SiLU/GELU) have ~40% near-zero values.
//! Block-level skip checks avoid processing weight blocks where input is negligible.

const std = @import("std");
const DType = @import("../../../format/dtype.zig").DType;
const quant = @import("../../../ops/quant.zig");

// ── Activation Sparsity ────────────────────────────────────────
/// Shared sparsity helper, extracted to a leaf module so per-format kernels
/// can use it without importing this dispatcher back (avoids an import cycle).
const sparsity = @import("activation_sparsity.zig");
pub const sparse_threshold = sparsity.sparse_threshold;
pub const isBlockSparse = sparsity.isBlockSparse;
pub const BlockMask = sparsity.BlockMask;
pub const blockMask = sparsity.blockMask;
pub const empty_block_mask: BlockMask = .{ .bits = @splat(0), .covered = 0 };

/// Weight/activation prefetch hints shared by the quantized kernels.
pub const prefetch = @import("prefetch.zig");

// ── Per-format kernel imports ────────────────────────────────────
const gemv_q4_0 = @import("gemv_q4_0.zig");
const gemv_q8_0 = @import("gemv_q8_0.zig");
const gemv_q4_k = @import("gemv_q4_k.zig");
const gemv_q5_k = @import("gemv_q5_k.zig");
const gemv_q6_k = @import("gemv_q6_k.zig");
const gemv_f32 = @import("gemv_f32.zig");
const gemv_f16 = @import("gemv_f16.zig");
const gemv_bf16 = @import("gemv_bf16.zig");
const gemv_fp8 = @import("gemv_fp8.zig");
const gemv_fp4 = @import("gemv_fp4.zig");
const gemv_iq4 = @import("gemv_iq4.zig");
const gemv_q_small = @import("gemv_q_small.zig");
const gemv_tq1_0 = @import("gemv_tq1_0.zig");
const gemv_tq2_0 = @import("gemv_tq2_0.zig");
const gemv_iq_small = @import("gemv_iq_small.zig");

// ── Re-exports for direct access ─────────────────────────────────
pub const gemvQ4_0 = gemv_q4_0.gemvQ4_0;
pub const gemvQ8_0 = gemv_q8_0.gemvQ8_0;
pub const gemvQ4_K = gemv_q4_k.gemvQ4_K;
pub const gemvQ5_K = gemv_q5_k.gemvQ5_K;
pub const gemvQ6_K = gemv_q6_k.gemvQ6_K;
pub const gemvF32 = gemv_f32.gemvF32;
pub const gemvF16 = gemv_f16.gemvF16;
pub const gemvBF16 = gemv_bf16.gemvBF16;
pub const gemvFP8_E4M3 = gemv_fp8.gemvFP8_E4M3;
pub const gemvFP8_E5M2 = gemv_fp8.gemvFP8_E5M2;
pub const gemvMXFP8 = gemv_fp8.gemvMXFP8;
pub const gemvMXFP4 = gemv_fp4.gemvMXFP4;
pub const gemvNVFP4 = gemv_fp4.gemvNVFP4;
pub const gemvIQ4_NL = gemv_iq4.gemvIQ4_NL;
pub const gemvIQ4_XS = gemv_iq4.gemvIQ4_XS;
pub const gemvQ4_1 = gemv_q_small.gemvQ4_1;
pub const gemvQ5_0 = gemv_q_small.gemvQ5_0;
pub const gemvQ2_K = gemv_q_small.gemvQ2_K;
pub const gemvQ3_K = gemv_q_small.gemvQ3_K;

pub const gemmQ4_0Rows = gemv_q4_0.gemmQ4_0Rows;
pub const gemmQ8_0Rows = gemv_q8_0.gemmQ8_0Rows;
pub const gemmQ4_KRows = gemv_q4_k.gemmQ4_KRows;
pub const gemmQ5_KRows = gemv_q5_k.gemmQ5_KRows;
pub const gemmQ6_KRows = gemv_q6_k.gemmQ6_KRows;

/// Computes the byte stride of one GEMV row for a given dtype and column count.
/// Re-exported from the quant leaf so callers keep one import path.
pub const gemvRowBytes = quant.gemvRowBytes;

/// Activation sparsity block size (in elements) used by `dtype`, or 0 when unused.
pub fn maskBlockElems(dtype: DType) usize {
    return switch (dtype) {
        .q4_0, .q4_1, .q5_0, .q8_0, .iq4_nl, .mxfp4, .f16, .bf16, .fp8_e4m3, .fp8_e5m2 => quant.quant_block_elems,
        .nvfp4 => quant.nvfp4_block_elems,
        .q2_k, .q3_k, .q4_k, .q5_k, .q6_k, .iq4_xs, .tq1_0, .tq2_0, .iq3_xxs, .iq3_s, .iq2_xxs, .iq2_xs, .iq2_s, .iq1_s, .iq1_m => quant.quant_super_block_elems,
        else => 0,
    };
}

/// Whether `dtype` has a tiled multi-token GEMM micro-kernel.
pub inline fn hasTiledGemm(dtype: DType) bool {
    return switch (dtype) {
        .q4_0, .q8_0, .q4_k, .q5_k, .q6_k => true,
        else => false,
    };
}

/// Dispatch tiled multi-token GEMM for `T` tokens over `n_rows` output rows.
pub fn gemmTiledRows(
    comptime T: usize,
    x: [*]const f32,
    w_data: [*]const u8,
    dtype: DType,
    y: [*]f32,
    y_stride: usize,
    n_rows: usize,
    n_in: usize,
) void {
    switch (dtype) {
        .q4_0 => gemv_q4_0.gemmQ4_0Rows(T, x, w_data, y, y_stride, n_rows, n_in),
        .q8_0 => gemv_q8_0.gemmQ8_0Rows(T, x, w_data, y, y_stride, n_rows, n_in),
        .q4_k => gemv_q4_k.gemmQ4_KRows(T, x, w_data, y, y_stride, n_rows, n_in),
        .q5_k => gemv_q5_k.gemmQ5_KRows(T, x, w_data, y, y_stride, n_rows, n_in),
        .q6_k => gemv_q6_k.gemmQ6_KRows(T, x, w_data, y, y_stride, n_rows, n_in),
        else => unreachable,
    }
}

/// Sequential GEMV using a caller-computed activation sparsity `mask`.
pub fn gemvSeqMasked(x: [*]const f32, w_data: [*]const u8, dtype: DType, y: [*]f32, n: usize, k: usize, mask: *const BlockMask) void {
    switch (dtype) {
        .q4_0 => gemv_q4_0.gemvQ4_0Masked(x, w_data, y, n, k, mask),
        .q4_1 => gemv_q_small.gemvQ4_1Masked(x, w_data, y, n, k, mask),
        .q5_0 => gemv_q_small.gemvQ5_0Masked(x, w_data, y, n, k, mask),
        .q5_k => gemv_q5_k.gemvQ5_KMasked(x, w_data, y, n, k, mask),
        .q6_k => gemv_q6_k.gemvQ6_KMasked(x, w_data, y, n, k, mask),
        .q8_0 => gemv_q8_0.gemvQ8_0Masked(x, w_data, y, n, k, mask),
        .f16 => gemv_f16.gemvF16Masked(x, @ptrCast(@alignCast(w_data)), y, n, k, mask),
        .f32 => gemvF32(x, @ptrCast(@alignCast(w_data)), y, n, k),
        .bf16 => gemv_bf16.gemvBF16Masked(x, w_data, y, n, k, mask),
        .mxfp4 => gemv_fp4.gemvMXFP4Masked(x, w_data, y, n, k, mask),
        .q2_k => gemv_q_small.gemvQ2_KMasked(x, w_data, y, n, k, mask),
        .q3_k => gemv_q_small.gemvQ3_KMasked(x, w_data, y, n, k, mask),
        .q4_k => gemv_q4_k.gemvQ4_KMasked(x, w_data, y, n, k, mask),
        .iq4_nl => gemv_iq4.gemvIQ4_NLMasked(x, w_data, y, n, k, mask),
        .iq4_xs => gemv_iq4.gemvIQ4_XSMasked(x, w_data, y, n, k, mask),
        .fp8_e4m3 => gemv_fp8.gemvFP8_E4M3Masked(x, w_data, y, n, k, mask),
        .fp8_e5m2 => gemv_fp8.gemvFP8_E5M2Masked(x, w_data, y, n, k, mask),
        .nvfp4 => gemv_fp4.gemvNVFP4Masked(x, w_data, y, n, k, mask),
        .tq1_0 => gemv_tq1_0.gemvTQ1_0Masked(x, w_data, y, n, k, mask),
        .tq2_0 => gemv_tq2_0.gemvTQ2_0Masked(x, w_data, y, n, k, mask),
        .iq3_xxs => gemv_iq_small.gemvIQ3_XXSMasked(x, w_data, y, n, k, mask),
        .iq3_s => gemv_iq_small.gemvIQ3_SMasked(x, w_data, y, n, k, mask),
        .iq2_xxs => gemv_iq_small.gemvIQ2_XXSMasked(x, w_data, y, n, k, mask),
        .iq2_xs => gemv_iq_small.gemvIQ2_XSMasked(x, w_data, y, n, k, mask),
        .iq2_s => gemv_iq_small.gemvIQ2_SMasked(x, w_data, y, n, k, mask),
        .iq1_s => gemv_iq_small.gemvIQ1_SMasked(x, w_data, y, n, k, mask),
        .iq1_m => gemv_iq_small.gemvIQ1_MMasked(x, w_data, y, n, k, mask),
        // No CPU kernel. Fail closed like the GPU backends instead of
        // returning fabricated logits.
        // Q5_1 only stores embedding/PLE tables (`embLookup`), never a GEMV weight.
        inline .q5_1, .mlx_q, .gptq, .awq, .hqq, .unknown => |t| @panic("CPU GEMV: no kernel for dtype " ++ @tagName(t)),
    }
}

/// Sequential GEMV, dispatches to the appropriate quantized kernel.
pub fn gemvSeq(x: [*]const f32, w_data: [*]const u8, dtype: DType, y: [*]f32, n: usize, k: usize) void {
    const mask_bs = maskBlockElems(dtype);
    const mask = if (mask_bs > 0) blockMask(x, (k + mask_bs - 1) / mask_bs, mask_bs, k) else empty_block_mask;
    gemvSeqMasked(x, w_data, dtype, y, n, k, &mask);
}

// ── Tests ────────────────────────────────────────────────────────

// isBlockSparse unit tests live in activation_sparsity.zig next to the helper.

test "gemvSeq f32 identity" {
    // 2 rows, k=4: W = [[1,0,0,0],[0,1,0,0]], x = [3,7,0,0]
    // y[0] = 3.0, y[1] = 7.0
    const w = [_]f32{ 1, 0, 0, 0, 0, 1, 0, 0 };
    const x = [_]f32{ 3.0, 7.0, 0.0, 0.0 };
    var y: [2]f32 = undefined;
    gemvSeq(&x, @ptrCast(&w), .f32, &y, 2, 4);
    try std.testing.expectApproxEqAbs(@as(f32, 3.0), y[0], 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, 7.0), y[1], 1e-5);
}

test "gemvSeq q8_0 roundtrip" {
    // Q8_0: f16 scale + 32 i8 quants = 34 bytes. dequant: val = quant * scale.
    var block: [34]u8 align(2) = undefined;
    @as(*f16, @ptrCast(@alignCast(&block[0]))).* = @as(f16, 0.5);
    @memset(block[2..34], 2); // quant=2, dequant = 2 * 0.5 = 1.0

    const x: [32]f32 = @splat(1.0);
    var y: [1]f32 = undefined;
    gemvSeq(&x, &block, .q8_0, &y, 1, 32);
    // 32 × (2 × 0.5) × 1.0 = 32.0
    try std.testing.expectApproxEqAbs(@as(f32, 32.0), y[0], 0.5);
}

test "fuzz: all gemv functions" {
    try std.testing.fuzz({}, struct {
        fn f(_: void, smith: *std.testing.Smith) !void {
            // k=256 satisfies all quant block alignments (32-elem and 256-elem super-blocks).
            const K = 256;
            const N = 1;

            // Random input vector, clamped to finite values.
            var x: [K]f32 = undefined;
            for (&x, 0..) |*v, i| v.* = @bitCast(smith.valueWithHash(u32, @intCast(i)));
            for (&x) |*v| {
                if (!std.math.isFinite(v.*)) v.* = 0.0;
            }

            // Weight buffer, 4096 bytes covers any single-row format at K=256.
            var w_buf: [4096]u8 align(16) = undefined;
            for (&w_buf, 0..) |*b, i| b.* = smith.valueWithHash(u8, @intCast(i + K));

            var y: [N]f32 = undefined;

            _ = sparse_threshold;
            _ = isBlockSparse(&x, 0, K);

            const rb = gemvRowBytes(.f32, K);
            std.debug.assert(rb == K * 4);

            var w_f32: [K]f32 = undefined;
            for (&w_f32, 0..) |*v, i| v.* = @bitCast(smith.valueWithHash(u32, @intCast(i + 2 * K)));
            for (&w_f32) |*v| {
                if (!std.math.isFinite(v.*)) v.* = 0.0;
            }
            gemvF32(&x, &w_f32, &y, N, K);

            var w_f16: [K]f16 align(2) = undefined;
            for (&w_f16, 0..) |*v, i| {
                v.* = @bitCast(smith.valueWithHash(u16, @intCast(i + 3 * K)));
                if (!std.math.isFinite(@as(f32, v.*))) v.* = 0.0;
            }
            gemvF16(&x, &w_f16, &y, N, K);

            gemvBF16(&x, &w_buf, &y, N, K);
            gemvQ4_0(&x, &w_buf, &y, N, K);
            gemvQ8_0(&x, &w_buf, &y, N, K);
            gemvQ4_K(&x, &w_buf, &y, N, K);
            gemvQ5_K(&x, &w_buf, &y, N, K);
            gemvQ6_K(&x, &w_buf, &y, N, K);
            gemvQ4_1(&x, &w_buf, &y, N, K);
            gemvQ5_0(&x, &w_buf, &y, N, K);
            gemvQ2_K(&x, &w_buf, &y, N, K);
            gemvQ3_K(&x, &w_buf, &y, N, K);
            gemvFP8_E4M3(&x, &w_buf, &y, N, K);
            gemvFP8_E5M2(&x, &w_buf, &y, N, K);
            gemvMXFP4(&x, &w_buf, &y, N, K);
            gemvNVFP4(&x, &w_buf, &y, N, K);
            gemvIQ4_NL(&x, &w_buf, &y, N, K);
            gemvIQ4_XS(&x, &w_buf, &y, N, K);

            gemvSeq(&x, &w_buf, .q4_0, &y, N, K);
            gemvSeq(&x, &w_buf, .q4_1, &y, N, K);
            gemvSeq(&x, &w_buf, .q5_0, &y, N, K);
            gemvSeq(&x, &w_buf, .q5_k, &y, N, K);
            gemvSeq(&x, &w_buf, .q6_k, &y, N, K);
            gemvSeq(&x, &w_buf, .q8_0, &y, N, K);
            gemvSeq(&x, @ptrCast(@alignCast(&w_f16)), .f16, &y, N, K);
            gemvSeq(&x, @ptrCast(&w_f32), .f32, &y, N, K);
            gemvSeq(&x, &w_buf, .bf16, &y, N, K);
            gemvSeq(&x, &w_buf, .mxfp4, &y, N, K);
            gemvSeq(&x, &w_buf, .q2_k, &y, N, K);
            gemvSeq(&x, &w_buf, .q3_k, &y, N, K);
            gemvSeq(&x, &w_buf, .q4_k, &y, N, K);
            gemvSeq(&x, &w_buf, .iq4_nl, &y, N, K);
            gemvSeq(&x, &w_buf, .iq4_xs, &y, N, K);
            gemvSeq(&x, &w_buf, .fp8_e4m3, &y, N, K);
            gemvSeq(&x, &w_buf, .fp8_e5m2, &y, N, K);
            gemvSeq(&x, &w_buf, .nvfp4, &y, N, K);
            gemvSeq(&x, &w_buf, .tq1_0, &y, N, K);
            gemvSeq(&x, &w_buf, .tq2_0, &y, N, K);
            // .q5_1, .mlx_q, .gptq, .awq, .hqq and .unknown panic by design.
        }
    }.f, .{});
}
