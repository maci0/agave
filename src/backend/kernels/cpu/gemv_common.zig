//! Shared SIMD types, constants, and comptime row-loop helpers for CPU GEMV kernels.
//! Leaf module: imports only `std`, `activation_sparsity.zig`, and `prefetch.zig`.

const std = @import("std");
const sparsity = @import("activation_sparsity.zig");
const prefetch = @import("prefetch.zig");

pub const V8 = @Vector(8, f32);
pub const V8u = @Vector(8, u8);
pub const V8i8 = @Vector(8, i8);
pub const V8u16 = @Vector(8, u16);
pub const V8i16 = @Vector(8, i16);
pub const V8u32 = @Vector(8, u32);
pub const V8i32 = @Vector(8, i32);
pub const V8f16 = @Vector(8, f16);
pub const V8f64 = @Vector(8, f64);
pub const V4 = @Vector(4, f32);
pub const V4u = @Vector(4, u8);
pub const V4u16 = @Vector(4, u16);
pub const V4i16 = @Vector(4, i16);

pub const v8zero: V8 = @splat(0.0);
pub const v8u_zero: V8u = @splat(0);
pub const v8i8_zero: V8i8 = @splat(0);
pub const v8i16_zero: V8i16 = @splat(0);
pub const nib_mask: V8u = @splat(0x0F);
pub const q2_mask: V8u = @splat(0x03);
pub const one_u8: V8u = @splat(1);
pub const shift2: @Vector(8, u3) = @splat(2);
pub const shift4: @Vector(8, u3) = @splat(4);
pub const shift6: @Vector(8, u3) = @splat(6);
pub const bf16_shift: @Vector(8, u5) = @splat(16);
pub const q2_shuffle: @Vector(8, i32) = .{ 0, 0, 0, 0, 1, 1, 1, 1 };
pub const q2_shifts: @Vector(8, u3) = .{ 0, 2, 4, 6, 0, 2, 4, 6 };

/// Sparse block-skip chunk size (elements) for unblocked element-level formats.
pub const elem_sparse_chunk: usize = 32;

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

/// Compute a 32-element-masked GEMV for element-level formats (`f16`, `bf16`, `fp8_e4m3`, `fp8_e5m2`).
/// `loadV8(ptr)` converts 8 elements starting at `ptr` to `V8`; `loadScalar(ptr)` converts 1 element.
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
            var acc: [R]V8 = @splat(v8zero);
            var tail: [R]f32 = @splat(0.0);
            var roff: [R]usize = undefined;
            var wb: [R][*]const u8 = undefined;
            inline for (0..R) |r| {
                roff[r] = (row + r) * c.k;
                wb[r] = @ptrCast(c.w + roff[r]);
            }
            for (0..c.nb) |b| {
                inline for (0..R) |r| prefetch.weightBlock(wb[r], b, block_bytes);
                prefetch.activation(c.x, (b + 1) * elem_sparse_chunk);
                if (c.mask.isSparse(b)) continue;
                const bk = b * elem_sparse_chunk;
                if (bk + elem_sparse_chunk <= c.k) {
                    inline for (0..4) |chunk| {
                        const i = bk + chunk * 8;
                        const xv: V8 = c.x[i..][0..8].*;
                        inline for (0..R) |r| {
                            acc[r] = @mulAdd(V8, xv, loadV8(c.w + roff[r] + i), acc[r]);
                        }
                    }
                } else {
                    var i: usize = bk;
                    while (i + 8 <= c.k) : (i += 8) {
                        const xv: V8 = c.x[i..][0..8].*;
                        inline for (0..R) |r| {
                            acc[r] = @mulAdd(V8, xv, loadV8(c.w + roff[r] + i), acc[r]);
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
            inline for (0..R) |r| c.y[row + r] = @reduce(.Add, acc[r]) + tail[r];
        }
    }.run);
}
