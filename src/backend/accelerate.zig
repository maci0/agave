//! Apple Accelerate.framework bindings for AMX-accelerated BLAS operations.
//!
//! Provides thin wrappers around cblas_sgemm and cblas_sdot which internally
//! dispatch to Apple's AMX matrix coprocessor on M1+ hardware. ~4× faster
//! than NEON SIMD for F32 matrix operations.
//!
//! The wrappers `unreachable` off macOS; callers guard on `accelerate.is_macos`
//! (or a comptime `is_macos` of their own) before calling, so the non-macOS
//! build never reaches the Accelerate symbols.

const std = @import("std");
const builtin = @import("builtin");

const is_macos = builtin.target.os.tag == .macos;

// cblas constants (from Accelerate/vecLib/cblas.h)
const CblasRowMajor: c_int = 101;
const CblasNoTrans: c_int = 111;
const CblasTrans: c_int = 112;

// Import Accelerate BLAS functions via C ABI (resolved at link time)
extern "c" fn cblas_sgemm(order: c_int, transa: c_int, transb: c_int, m: c_int, n: c_int, k: c_int, alpha: f32, a: [*]const f32, lda: c_int, b: [*]const f32, ldb: c_int, beta: f32, c_ptr: [*]f32, ldc: c_int) void;

/// out[m×n] = A[m×k] × Bᵀ, row-major, where B is [n, k] (each row of B is
/// one output column). Called by the f32 CPU `gemm` and DeepSeek V4 prefill.
pub fn sgemm(m: usize, n: usize, k: usize, a: [*]const f32, b: [*]const f32, out: [*]f32) void {
    if (comptime !is_macos) unreachable;
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, @intCast(m), @intCast(n), @intCast(k), 1.0, a, @intCast(k), b, @intCast(k), 0.0, out, @intCast(n));
}

/// C[m×k_out] += scale * A[m×k_inner] @ B[k_inner×k_out] (row-major, no transpose).
/// Used for LoRA delta application: merged += (alpha/rank) * lora_b @ lora_a.
pub fn sgemmAdd(m: usize, k_out: usize, k_inner: usize, scale: f32, a: [*]const f32, b: [*]const f32, c: [*]f32) void {
    if (comptime !is_macos) unreachable;
    cblas_sgemm(
        CblasRowMajor,
        CblasNoTrans,
        CblasNoTrans,
        @intCast(m),
        @intCast(k_out),
        @intCast(k_inner),
        scale,
        a,
        @intCast(k_inner),
        b,
        @intCast(k_out),
        1.0, // beta=1: add to existing C
        c,
        @intCast(k_out),
    );
}
test "accelerate, sgemmAdd via Accelerate.framework" {
    if (comptime !is_macos) return error.SkipZigTest;

    // C[1x2] = [1,1] + 2 * A[1x2] @ B[2x2], A=[1,2], B=[[3,4],[5,6]]
    const a = [_]f32{ 1, 2 };
    const b = [_]f32{ 3, 4, 5, 6 };
    var c_out = [_]f32{ 1, 1 };

    sgemmAdd(1, 2, 2, 2.0, &a, &b, &c_out);

    try std.testing.expectApproxEqAbs(@as(f32, 27.0), c_out[0], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 33.0), c_out[1], 1e-6);
}

test "accelerate, sgemm multiplies by the transposed B" {
    if (comptime !is_macos) return error.SkipZigTest;
    // out[1x2] = A[1x2] @ B^T, A=[1,2], B rows [3,4] and [5,6]: [11, 17].
    const a = [_]f32{ 1, 2 };
    const b = [_]f32{ 3, 4, 5, 6 };
    var out: [2]f32 = undefined;
    sgemm(1, 2, 2, &a, &b, &out);
    try std.testing.expectApproxEqAbs(@as(f32, 11.0), out[0], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 17.0), out[1], 1e-6);
}
