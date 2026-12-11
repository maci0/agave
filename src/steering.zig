//! Directional steering: runtime activation editing via learned direction vectors.
//!
//! Loads a flat f32 file containing one normalized direction vector per layer
//! (n_layers × n_embd floats). During inference, projects the direction out of
//! (or into) the activation after attention and/or FFN outputs:
//!
//!   y = y - scale * direction[layer] * dot(direction[layer], y)
//!
//! Positive scale removes the direction. Negative scale amplifies it.
//! With no file or zero scales, this is a no-op.
//!
//! Usage (CLI: `--dir-steering-file`, `--dir-steering-ffn`, `--dir-steering-attn`):
//!   var steer = try DirectionalSteering.init(allocator, io, path, n_layers, n_embd, ffn_scale, attn_scale);
//!   defer steer.deinit(allocator);
//!   steer.apply(hidden_ptr, layer_idx, scale);  // hot path: zero-alloc
//!
//! Based on the technique from antirez/ds4's directional steering.

const std = @import("std");
const Allocator = std.mem.Allocator;

/// Maximum supported embedding dimension. Larger models are rejected at init
/// so apply() stays a bounded, allocation-free walk of the direction vector.
const max_embd_dim: usize = 16384;
/// f32 lanes in the steering dot-product accumulator.
const steer_lanes = 8;

/// Applies pre-computed direction vectors to steer FFN and attention outputs
/// at each transformer layer, enabling controllable generation without
/// fine-tuning. Vectors are loaded once at init and applied in-place on the
/// hot path with zero allocation.
pub const DirectionalSteering = struct {
    /// Per-layer direction vectors, contiguous: [n_layers][n_embd] f32.
    directions: []const f32,
    /// Number of transformer layers.
    n_layers: u32,
    /// Embedding dimension per layer.
    n_embd: u32,
    /// FFN output steering scale (0 = disabled).
    ffn_scale: f32,
    /// Attention output steering scale (0 = disabled).
    attn_scale: f32,

    /// Errors from validating direction data.
    pub const DataError = error{ EmbeddingTooLarge, SteeringFileSizeMismatch, SteeringFileNotFinite };
    /// Errors from `init`: opening and reading the file, then `DataError`.
    pub const InitError = DataError || std.Io.File.OpenError || error{ OutOfMemory, SteeringFileShortRead };

    /// Validate pre-loaded direction data and wrap it. `data` must hold
    /// exactly n_layers × n_embd finite floats. The struct borrows `data`;
    /// `deinit` frees it with the allocator passed there.
    pub fn initFromData(
        data: []const f32,
        n_layers: u32,
        n_embd: u32,
        ffn_scale: f32,
        attn_scale: f32,
    ) DataError!DirectionalSteering {
        if (n_embd > max_embd_dim) return error.EmbeddingTooLarge;
        // n_layers comes from model metadata, so the product can wrap a usize.
        const expected_floats = std.math.mul(usize, @as(usize, n_layers), @as(usize, n_embd)) catch return error.SteeringFileSizeMismatch;
        if (data.len != expected_floats) {
            std.log.err("steering: data size {d} floats != expected {d} ({d} layers × {d} embd)", .{
                data.len, expected_floats, n_layers, n_embd,
            });
            return error.SteeringFileSizeMismatch;
        }
        // A single non-finite value makes the dot product NaN, which spreads
        // through the whole hidden state and silences every later layer.
        for (data, 0..) |d, i| {
            if (!std.math.isFinite(d)) {
                std.log.err("steering: non-finite direction at index {d}", .{i});
                return error.SteeringFileNotFinite;
            }
        }

        return DirectionalSteering{
            .directions = data,
            .n_layers = n_layers,
            .n_embd = n_embd,
            .ffn_scale = ffn_scale,
            .attn_scale = attn_scale,
        };
    }

    /// Load direction vectors from a flat little-endian f32 file via Io and
    /// validate them with `initFromData`. The file must hold exactly
    /// n_layers × n_embd × 4 bytes.
    pub fn init(
        allocator: Allocator,
        io: std.Io,
        path: []const u8,
        n_layers: u32,
        n_embd: u32,
        ffn_scale: f32,
        attn_scale: f32,
    ) InitError!DirectionalSteering {
        if (n_embd > max_embd_dim) return error.EmbeddingTooLarge;
        // Both products come from model metadata (n_layers) and would wrap a
        // usize, letting `bytes` extend past the allocation. Fail closed instead.
        const expected_floats = std.math.mul(usize, @as(usize, n_layers), @as(usize, n_embd)) catch return error.SteeringFileSizeMismatch;
        const expected_bytes = std.math.mul(usize, expected_floats, @sizeOf(f32)) catch return error.SteeringFileSizeMismatch;
        const file = try std.Io.Dir.cwd().openFile(io, path, .{});
        defer file.close(io);

        const directions = try allocator.alloc(f32, expected_floats);
        errdefer allocator.free(directions);

        const bytes: []u8 = std.mem.sliceAsBytes(directions);
        const bytes_read = file.readPositionalAll(io, bytes, 0) catch |err| {
            std.log.err("steering: read failed: {}", .{err});
            return error.SteeringFileShortRead;
        };
        if (bytes_read != expected_bytes) {
            std.log.err("steering: file size {d} != expected {d} ({d} layers × {d} embd × 4)", .{
                bytes_read, expected_bytes, n_layers, n_embd,
            });
            return error.SteeringFileSizeMismatch;
        }
        // File bytes are little-endian; decode explicitly so a native-order
        // read on a big-endian host cannot scramble every float.
        if (comptime std.lang.Endian.native == .big) {
            for (directions, 0..) |*v, i| v.* = @bitCast(std.mem.readInt(u32, bytes[i * 4 ..][0..4], .little));
        }
        return initFromData(directions, n_layers, n_embd, ffn_scale, attn_scale);
    }

    /// Frees the per-layer direction vectors.
    pub fn deinit(self: *DirectionalSteering, allocator: Allocator) void {
        if (self.directions.len > 0) {
            allocator.free(self.directions);
            self.directions = &.{};
        }
    }

    /// Apply directional steering to a hidden state vector.
    /// Hot path: zero allocations, pure arithmetic.
    ///
    /// y = y - scale * direction[layer] * dot(direction[layer], y)
    ///
    /// When scale > 0: removes the direction (suppresses the concept).
    /// When scale < 0: amplifies the direction.
    pub inline fn apply(self: *const DirectionalSteering, y: [*]f32, layer: u32, scale: f32) void {
        if (scale == 0 or layer >= self.n_layers) return;

        const e: usize = self.n_embd;
        const offset: usize = @as(usize, layer) * e;
        const dir = self.directions[offset..][0..e];

        // Dot product: dir · y
        // Strict f32 addition is not reassociated, so a scalar loop stays
        // scalar; accumulate `steer_lanes` partial sums instead.
        var acc: @Vector(steer_lanes, f32) = @splat(0);
        var i: usize = 0;
        while (i + steer_lanes <= e) : (i += steer_lanes) {
            const dv: @Vector(steer_lanes, f32) = dir[i..][0..steer_lanes].*;
            const yv: @Vector(steer_lanes, f32) = y[i..][0..steer_lanes].*;
            acc = @mulAdd(@Vector(steer_lanes, f32), dv, yv, acc);
        }
        var dot = @reduce(.Add, acc);
        while (i < e) : (i += 1) dot = @mulAdd(f32, dir[i], y[i], dot);

        // Project: y = y - scale * dot * dir
        const coeff = scale * dot;
        for (0..e) |j| {
            y[j] -= coeff * dir[j];
        }
    }

    /// Apply steering after attention output (if attn_scale != 0).
    pub inline fn applyAttn(self: *const DirectionalSteering, y: [*]f32, layer: u32) void {
        self.apply(y, layer, self.attn_scale);
    }

    /// Apply steering after FFN output (if ffn_scale != 0).
    pub inline fn applyFfn(self: *const DirectionalSteering, y: [*]f32, layer: u32) void {
        self.apply(y, layer, self.ffn_scale);
    }

    /// Apply attention steering to each row of a batched (prefill) buffer
    /// (`n_tok` rows of `n_embd` floats, row-major).
    pub inline fn applyAttnBatched(self: *const DirectionalSteering, v: [*]f32, layer: u32, n_tok: usize) void {
        for (0..n_tok) |t| self.applyAttn(v + t * self.n_embd, layer);
    }

    /// Apply FFN steering to each row of a batched (prefill) buffer
    /// (`n_tok` rows of `n_embd` floats, row-major).
    pub inline fn applyFfnBatched(self: *const DirectionalSteering, v: [*]f32, layer: u32, n_tok: usize) void {
        for (0..n_tok) |t| self.applyFfn(v + t * self.n_embd, layer);
    }

    /// Returns true if any steering is active.
    pub inline fn isActive(self: *const DirectionalSteering) bool {
        return self.ffn_scale != 0 or self.attn_scale != 0;
    }
};

// ── Tests ────────────────────────────────────────────────────────

test "DirectionalSteering.apply projects out direction" {
    // Direction = [1, 0, 0, 0] (unit vector along dim 0)
    // y = [3, 4, 5, 6], scale = 1
    // dot = 3, coeff = 3
    // result = [3-3, 4-0, 5-0, 6-0] = [0, 4, 5, 6]
    const dir = [_]f32{ 1, 0, 0, 0 };
    var y = [_]f32{ 3, 4, 5, 6 };
    const steer = DirectionalSteering{
        .directions = &dir,
        .n_layers = 1,
        .n_embd = 4,
        .ffn_scale = 1.0,
        .attn_scale = 0,
    };
    steer.apply(&y, 0, 1.0);
    try std.testing.expectApproxEqAbs(@as(f32, 0), y[0], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 4), y[1], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 5), y[2], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 6), y[3], 1e-6);
}

test "DirectionalSteering.applyBatched steers each row" {
    // Two rows, direction [1,0,0,0]: row0 [3,4,5,6] -> [0,4,5,6];
    // row1 [2,1,1,1] -> [0,1,1,1]. Prefill buffer is row-major n_tok x n_embd.
    const dir = [_]f32{ 1, 0, 0, 0 };
    var buf = [_]f32{ 3, 4, 5, 6, 2, 1, 1, 1 };
    const steer = DirectionalSteering{
        .directions = &dir,
        .n_layers = 1,
        .n_embd = 4,
        .ffn_scale = 1.0,
        .attn_scale = 1.0,
    };
    steer.applyFfnBatched(&buf, 0, 2);
    try std.testing.expectApproxEqAbs(@as(f32, 0), buf[0], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 4), buf[1], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 0), buf[4], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 1), buf[5], 1e-6);
    // Attn row-helper shares the same math; zero-token call must not touch the buffer.
    steer.applyAttnBatched(&buf, 0, 0);
    try std.testing.expectApproxEqAbs(@as(f32, 0), buf[0], 1e-6);
}

test "DirectionalSteering.apply amplifies with negative scale" {
    // Direction = [1, 0, 0, 0], y = [3, 4, 5, 6], scale = -1
    // dot = 3, coeff = -3
    // result = [3-(-3), 4, 5, 6] = [6, 4, 5, 6]
    const dir = [_]f32{ 1, 0, 0, 0 };
    var y = [_]f32{ 3, 4, 5, 6 };
    const steer = DirectionalSteering{
        .directions = &dir,
        .n_layers = 1,
        .n_embd = 4,
        .ffn_scale = 0,
        .attn_scale = 0,
    };
    steer.apply(&y, 0, -1.0);
    try std.testing.expectApproxEqAbs(@as(f32, 6), y[0], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 4), y[1], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 5), y[2], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 6), y[3], 1e-6);
}

test "DirectionalSteering.apply zero scale is no-op" {
    const dir = [_]f32{ 1, 0, 0, 0 };
    var y = [_]f32{ 3, 4, 5, 6 };
    const steer = DirectionalSteering{
        .directions = &dir,
        .n_layers = 1,
        .n_embd = 4,
        .ffn_scale = 0,
        .attn_scale = 0,
    };
    steer.apply(&y, 0, 0);
    try std.testing.expectApproxEqAbs(@as(f32, 3), y[0], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 4), y[1], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 5), y[2], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 6), y[3], 1e-6);
}

test "DirectionalSteering.apply out-of-range layer is no-op" {
    const dir = [_]f32{ 1, 0, 0, 0 };
    var y = [_]f32{ 3, 4, 5, 6 };
    const steer = DirectionalSteering{
        .directions = &dir,
        .n_layers = 1,
        .n_embd = 4,
        .ffn_scale = 1.0,
        .attn_scale = 0,
    };
    steer.apply(&y, 99, 1.0); // layer 99 > n_layers=1
    try std.testing.expectApproxEqAbs(@as(f32, 3), y[0], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 4), y[1], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 5), y[2], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 6), y[3], 1e-6);
}

test "DirectionalSteering.apply lanes keep scalar bits" {
    // apply() accumulates the dot product in steer_lanes partial sums and
    // reduces once, then folds the remaining elements in order. Pin that
    // exact lane-association against a scalar reference built to match:
    // lane j owns elements j, j+8, ... via @mulAdd, lanes reduce with
    // @reduce(.Add), tail folds by @mulAdd. Sizes below, at, and above
    // the lane width cover the tail; zeros of both signs cover the
    // masked-lane edge. A lane-count or reduction change alters bits
    // here and nowhere else in this file (other tests use tolerances).
    const dims = [_]usize{ 1, 7, 8, 9, 16, 17, 40 };
    for (dims) |e| {
        var prng = std.Random.DefaultPrng.init(556);
        const rand = prng.random();
        var dir_buf: [40]f32 = undefined;
        var y_buf: [40]f32 = undefined;
        for (0..e) |i| {
            dir_buf[i] = switch (rand.int(u8) % 6) {
                0 => 0.0,
                1 => -0.0,
                else => rand.float(f32) * 4.0 - 2.0,
            };
            y_buf[i] = switch (rand.int(u8) % 6) {
                0 => 0.0,
                1 => -0.0,
                else => rand.float(f32) * 4.0 - 2.0,
            };
        }
        const scale: f32 = -1.5;
        const steer = DirectionalSteering{
            .directions = dir_buf[0..e],
            .n_layers = 1,
            .n_embd = @intCast(e),
            .ffn_scale = 1.0,
            .attn_scale = 0,
        };
        var got = y_buf;
        steer.apply(&got, 0, scale);
        // Scalar reference with the same lane association as apply().
        const VecF = @Vector(steer_lanes, f32);
        var acc: VecF = @splat(0);
        var i: usize = 0;
        while (i + steer_lanes <= e) : (i += steer_lanes) {
            const dv: VecF = dir_buf[i..][0..steer_lanes].*;
            const yv: VecF = y_buf[i..][0..steer_lanes].*;
            acc = @mulAdd(VecF, dv, yv, acc);
        }
        var dot = @reduce(.Add, acc);
        while (i < e) : (i += 1) dot = @mulAdd(f32, dir_buf[i], y_buf[i], dot);
        const coeff = scale * dot;
        var want = y_buf;
        for (0..e) |j| want[j] -= coeff * dir_buf[j];
        for (0..e) |j| {
            const same = (std.math.isNan(want[j]) and std.math.isNan(got[j])) or
                @as(u32, @bitCast(want[j])) == @as(u32, @bitCast(got[j]));
            try std.testing.expect(same);
        }
    }
}

test "DirectionalSteering.apply diagonal direction" {
    // Direction = [0.5, 0.5, 0.5, 0.5] (normalized: 1/2 each), scale = 2
    // y = [1, 1, 1, 1]
    // dot = 0.5+0.5+0.5+0.5 = 2, coeff = 4
    // result = [1-2, 1-2, 1-2, 1-2] = [-1, -1, -1, -1]
    const dir = [_]f32{ 0.5, 0.5, 0.5, 0.5 };
    var y = [_]f32{ 1, 1, 1, 1 };
    const steer = DirectionalSteering{
        .directions = &dir,
        .n_layers = 1,
        .n_embd = 4,
        .ffn_scale = 0,
        .attn_scale = 0,
    };
    steer.apply(&y, 0, 2.0);
    for (0..4) |i| {
        try std.testing.expectApproxEqAbs(@as(f32, -1), y[i], 1e-6);
    }
}

test "fuzz: initFromData + apply no crash" {
    try std.testing.fuzz({}, struct {
        fn f(_: void, smith: *std.testing.Smith) !void {
            const allocator = std.testing.allocator;
            // Keep dims small so each iteration stays allocation-light
            const n_layers: u32 = @as(u32, smith.valueWithHash(u3, 0)) + 1; // 1..8
            const n_embd: u32 = @as(u32, smith.valueWithHash(u4, 1)) + 1; // 1..16
            const n_floats = @as(usize, n_layers) * @as(usize, n_embd);

            const data = try allocator.alloc(f32, n_floats);
            for (data, 0..) |*v, i| {
                v.* = @as(f32, @bitCast(smith.valueWithHash(u32, @truncate(i))));
            }
            const ffn_scale: f32 = @bitCast(smith.valueWithHash(u32, 2));
            const attn_scale: f32 = @bitCast(smith.valueWithHash(u32, 3));
            var steer = DirectionalSteering.initFromData(data, n_layers, n_embd, ffn_scale, attn_scale) catch {
                allocator.free(data);
                return;
            };
            defer steer.deinit(allocator);

            const y = try allocator.alloc(f32, n_embd);
            defer allocator.free(y);
            for (y, 0..) |*v, i| {
                v.* = @as(f32, @bitCast(smith.valueWithHash(u32, @truncate(100 + i))));
            }

            const layer = smith.valueWithHash(u8, 4);
            const scale: f32 = @bitCast(smith.valueWithHash(u32, 5));
            steer.apply(y.ptr, layer, scale);
            steer.applyAttn(y.ptr, layer);
            steer.applyFfn(y.ptr, layer);
            _ = steer.isActive();
            // Outputs may be non-finite when inputs are NaN/Inf; must not crash
            for (y) |_| {}
        }
    }.f, .{});
}
