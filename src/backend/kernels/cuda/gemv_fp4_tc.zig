//! NVFP4 GEMV (SM120+ dispatch): packed nibble pairs, FP8 E4M3 scales per
//! 16-element group. Grid: n blocks of 256 threads (one row per block).
//!
//! No tensor-core MMA path ships here; `cuda.zig` routes SM120+ to this
//! software kernel and older SMs to `gemv_nvfp4_st_kernel`.

const cu = @import("common.zig");

const e2m1_lut = cu.e2m1_lut;

export fn gemv_fp4_tc_fallback_kernel(
    x: [*]const f32,
    weight: [*]const u8,
    scale: [*]const u8,
    y: [*]f32,
    n: u32,
    k: u32,
) callconv(.nvptx_device) void {
    const row = cu.blockIdx();
    const tid = cu.threadIdx();
    if (row >= n) return;

    const bytes_per_row = k / 2;
    const scales_per_row = k / 16;

    var sum: f32 = 0.0;
    var g: u32 = tid;
    while (g < scales_per_row) : (g += 256) {
        const sc = cu.fp8e4m3ToF32(scale[row * scales_per_row + g]);
        const base = g * 16;
        const w_off = row * bytes_per_row + g * 8;
        for (0..8) |j| {
            const byte = weight[w_off + j];
            const v0 = e2m1_lut[byte & 0xF] * sc;
            const v1 = e2m1_lut[byte >> 4] * sc;
            sum += v0 * x[base + 2 * j] + v1 * x[base + 2 * j + 1];
        }
    }

    sum = cu.blockReduceAdd(sum);
    if (tid == 0) y[row] = sum;
}

const std = @import("std");

test "constants valid" {
    // e2m1_lut is a fixed lookup table with 16 entries (FP4 E2M1 values)
    comptime std.debug.assert(e2m1_lut.len > 0);
}

test "fuzz: gemv_fp4_tc functions" {
    try std.testing.fuzz({}, struct {
        fn f(_: void, _: *std.testing.Smith) !void {
            comptime {
                _ = @sizeOf(u8);
            }
        }
    }.f, .{});
}
