//! TriAttention calibration, generates per-head, per-frequency-band Q statistics
//! for the trigonometric KV eviction policy.
//!
//! Usage: agave calibrate [--tokens N] [--output path.cal] <model.gguf|model-dir/>
//!
//! Loads a model's Q weight matrices, projects N pseudo-random vectors (fixed
//! `calibration_seed`, no prompt is tokenized) through each layer's Q
//! projection, and computes per-head statistics: center norm, center phase,
//! expected norm, and concentration.
//! Saves results to a binary .cal file consumed by TriAttention scoring.

const std = @import("std");
const builtin = @import("builtin");
const Allocator = std.mem.Allocator;
/// On-disk `.cal` data is little-endian on every host. This only selects the
/// zero-copy fast path; the byte-swapping branch keeps big-endian hosts correct.
const native_little_endian = std.lang.Endian.native == .little;
const backend_mod = @import("backend/backend.zig");
const format_mod = @import("format/format.zig");
const model_mod = @import("models/model.zig");
const display_mod = @import("display.zig");
const clispec = @import("clispec.zig");
const kv_evict = @import("ops/kv_evict.zig");
const durable = @import("durable_file.zig");

const Backend = backend_mod.Backend;
const BackendState = backend_mod.BackendState;
const Format = format_mod.Format;
const GGUFFile = format_mod.GGUFFile;
const SafeTensorsDir = format_mod.SafeTensorsDir;

// ── Named constants ──────────────────────────────────────────────────────────

const print_buf_size: usize = 4096;
const default_calibration_tokens: u32 = 1000;
const fallback_output_filename: []const u8 = "calibration.cal";
const cal_magic: [4]u8 = .{ 'A', 'C', 'A', 'L' };
const cal_version: u32 = 1;
/// f32 arrays after the header: q_center_norm, q_center_phase, q_expected_norm, concentration.
const cal_array_count: u64 = 4;
const calibration_seed: u64 = 0xCAFE_BABE_DEAD_BEEF;
const Io = std.Io;

const stderr_file = Io.File.stderr();
const stdout_file = Io.File.stdout();

// ── Stderr helpers ───────────────────────────────────────────────────────────

fn eprint(comptime fmt: []const u8, args: anytype) void {
    var buf: [print_buf_size]u8 = undefined;
    const text = std.mem.print(&buf, fmt, args) catch return;
    _ = std.posix.system.write(stderr_file.handle, text.ptr, text.len);
}

// ── Argument parsing ─────────────────────────────────────────────────────────

/// Parsed command-line arguments for the `calibrate` sub-command.
const CalibrateArgs = struct {
    /// Path to the GGUF model file or SafeTensors directory.
    model_path: []const u8,
    /// Number of calibration vectors to use.
    n_tokens: u32 = default_calibration_tokens,
    /// Output file path for the .cal file (empty = auto-derive from model_path).
    output: []const u8 = "",
};

/// Print usage information to stdout.
pub fn printUsage() void {
    const usage_text =
        \\agave calibrate: Generate TriAttention calibration statistics
        \\
        \\USAGE:
        \\  agave calibrate [OPTIONS] <model.gguf|model-dir/>
        \\  agave calibrate [OPTIONS] -- <model.gguf|model-dir/>
        \\
        \\ARGUMENTS:
        \\  <model.gguf|model-dir/>  Path to GGUF model file or SafeTensors directory
        \\
        \\GENERAL:
        \\  -h, --help               Show this help message and exit
        \\  -v, --version            Print version and exit
        \\
        \\OPTIONS:
        \\      --tokens <N>         Number of calibration vectors [default: 1000]
        \\      --output <PATH>      Output .cal file path [default: <model>.cal]
        \\
        \\DESCRIPTION:
        \\  Generates per-head, per-frequency-band Q projection statistics needed by
        \\  the TriAttention KV cache eviction policy (--kv-eviction tri).
        \\
        \\  The calibration process:
        \\    1. Loads the model's Q weight matrices from each attention layer
        \\    2. Projects random input vectors through Q weights to simulate Q outputs
        \\    3. Splits Q vectors into RoPE frequency bands (complex pairs)
        \\    4. Computes per-band statistics: center norm, phase, expected norm, concentration
        \\    5. Writes results to a binary .cal file
        \\
        \\EXAMPLES:
        \\  agave calibrate model.gguf
        \\  agave calibrate model.gguf --tokens 2000 --output model.cal
        \\  agave calibrate ./safetensors-dir/ --output tri.cal
        \\
    ;
    _ = std.posix.system.write(stdout_file.handle, usage_text.ptr, usage_text.len);
}

/// Parse command-line arguments for the `calibrate` sub-command.
/// Returns null if --help or --version was requested (caller exits 0).
/// Usage errors return error.Usage so `run` reports 2 and main appends the
/// structured JSON error trailer; `std.process.exit` here would bypass it.
fn parseArgs(process_args: std.process.Args, args_iter: *std.process.Args.Iterator) error{Usage}!?CalibrateArgs {
    var result = CalibrateArgs{ .model_path = "" };
    var have_model = false;
    var past_double_dash = false;

    while (args_iter.next()) |arg| {
        if (past_double_dash) {
            if (have_model) {
                eprint("Error: unexpected argument '{s}'\n", .{arg});
                eprint("Run 'agave calibrate --help' for more information.\n", .{});
                return error.Usage;
            }
            result.model_path = arg;
            have_model = true;
            continue;
        }

        if (std.mem.eql(u8, arg, "--")) {
            past_double_dash = true;
            continue;
        }

        if (std.mem.eql(u8, arg, "--help") or std.mem.eql(u8, arg, "-h") or std.mem.eql(u8, arg, "help")) {
            printUsage();
            return null;
        } else if (std.mem.eql(u8, arg, "--version") or std.mem.eql(u8, arg, "-v")) {
            clispec.printVersionCommand(process_args);
            return null;
        } else if (std.mem.eql(u8, arg, "--tokens") or std.mem.startsWith(u8, arg, "--tokens=")) {
            const val = if (std.mem.startsWith(u8, arg, "--tokens="))
                arg["--tokens=".len..]
            else
                args_iter.next() orelse {
                    eprint("Error: --tokens requires a value\n", .{});
                    eprint("Run 'agave calibrate --help' for more information.\n", .{});
                    return error.Usage;
                };
            if (val.len == 0) {
                eprint("Error: --tokens requires a value\n", .{});
                eprint("Run 'agave calibrate --help' for more information.\n", .{});
                return error.Usage;
            }
            if (val.len > 0 and val[0] == '-') {
                eprint("Error: --tokens requires a value, got '{s}' (looks like a flag)\n", .{val});
                eprint("  Example: agave calibrate model.gguf --tokens 2000\n", .{});
                eprint("Run 'agave calibrate --help' for more information.\n", .{});
                return error.Usage;
            }
            result.n_tokens = std.fmt.parseInt(u32, val, 10) catch {
                eprint("Error: --tokens value '{s}' is not a valid integer\n", .{val});
                eprint("Run 'agave calibrate --help' for more information.\n", .{});
                return error.Usage;
            };
            if (result.n_tokens == 0) {
                eprint("Error: --tokens must be >= 1\n", .{});
                eprint("Run 'agave calibrate --help' for more information.\n", .{});
                return error.Usage;
            }
        } else if (std.mem.eql(u8, arg, "--output") or std.mem.startsWith(u8, arg, "--output=")) {
            const val = if (std.mem.startsWith(u8, arg, "--output="))
                arg["--output=".len..]
            else
                args_iter.next() orelse {
                    eprint("Error: --output requires a path\n", .{});
                    eprint("Run 'agave calibrate --help' for more information.\n", .{});
                    return error.Usage;
                };
            if (val.len == 0) {
                eprint("Error: --output requires a path\n", .{});
                eprint("Run 'agave calibrate --help' for more information.\n", .{});
                return error.Usage;
            }
            if (val.len > 0 and val[0] == '-') {
                eprint("Error: --output requires a path, got '{s}' (looks like a flag)\n", .{val});
                eprint("  Example: agave calibrate model.gguf --output model.cal\n", .{});
                eprint("Run 'agave calibrate --help' for more information.\n", .{});
                return error.Usage;
            }
            result.output = val;
        } else if (arg.len > 0 and arg[0] == '-') {
            eprint("Error: unknown option '{s}'\n", .{arg});
            eprint("  Valid options: --help, --version, --tokens, --output\n", .{});
            eprint("Run 'agave calibrate --help' for more information.\n", .{});
            return error.Usage;
        } else {
            if (have_model) {
                eprint("Error: unexpected argument '{s}'\n", .{arg});
                eprint("Run 'agave calibrate --help' for more information.\n", .{});
                return error.Usage;
            }
            result.model_path = arg;
            have_model = true;
        }
    }

    if (!have_model) {
        eprint("Error: missing model path\n", .{});
        eprint("Usage: agave calibrate <model.gguf|model-dir/>\n", .{});
        eprint("Run 'agave calibrate --help' for more information.\n", .{});
        return error.Usage;
    }

    return result;
}

// ── Accumulator for per-head, per-band statistics ────────────────────────────

/// Running statistics for a single query head's frequency bands.
/// Tracks complex running sums and magnitude sums for computing
/// center norm, center phase, expected norm, and concentration.
const BandAccumulator = struct {
    /// Complex running sum of q_f: Σ q_f (real part).
    sum_re: []f32,
    /// Complex running sum of q_f: Σ q_f (imaginary part).
    sum_im: []f32,
    /// Running sum of ||q_f||: Σ ||q_f||.
    sum_norm: []f32,
    /// Number of samples accumulated.
    count: u64,
    /// Number of frequency bands.
    n_bands: usize,

    fn init(allocator: Allocator, n_bands: usize) !BandAccumulator {
        const sum_re = try allocator.alloc(f32, n_bands);
        errdefer allocator.free(sum_re);
        const sum_im = try allocator.alloc(f32, n_bands);
        errdefer allocator.free(sum_im);
        const sum_norm = try allocator.alloc(f32, n_bands);
        errdefer allocator.free(sum_norm);

        @memset(sum_re, 0);
        @memset(sum_im, 0);
        @memset(sum_norm, 0);

        return .{
            .sum_re = sum_re,
            .sum_im = sum_im,
            .sum_norm = sum_norm,
            .count = 0,
            .n_bands = n_bands,
        };
    }

    fn deinit(self: *BandAccumulator, allocator: Allocator) void {
        allocator.free(self.sum_re);
        allocator.free(self.sum_im);
        allocator.free(self.sum_norm);
    }

    /// Accumulate one Q vector of length head_dim.
    /// Splits into frequency bands: q_f = (q[2f], q[2f+1]) as complex number.
    fn accumulate(self: *BandAccumulator, q_vec: []const f32) void {
        std.debug.assert(q_vec.len >= self.n_bands * 2);
        for (0..self.n_bands) |f| {
            const re = q_vec[2 * f];
            const im = q_vec[2 * f + 1];
            self.sum_re[f] += re;
            self.sum_im[f] += im;
            self.sum_norm[f] += @sqrt(re * re + im * im);
        }
        self.count += 1;
    }

    /// Compute final statistics from accumulated data.
    /// Writes to pre-allocated output slices (length n_bands each).
    fn finalize(
        self: *const BandAccumulator,
        q_center_norm: []f32,
        q_center_phase: []f32,
        q_expected_norm: []f32,
        concentration: []f32,
    ) void {
        std.debug.assert(q_center_norm.len == self.n_bands);
        if (self.count == 0) {
            @memset(q_center_norm, 0);
            @memset(q_center_phase, 0);
            @memset(q_expected_norm, 0);
            @memset(concentration, 0);
            return;
        }
        const inv_count: f32 = 1.0 / @as(f32, @floatFromInt(self.count));

        for (0..self.n_bands) |f| {
            const mean_re = self.sum_re[f] * inv_count;
            const mean_im = self.sum_im[f] * inv_count;
            const center_norm = @sqrt(mean_re * mean_re + mean_im * mean_im);
            const expected_norm = self.sum_norm[f] * inv_count;

            q_center_norm[f] = center_norm;
            q_center_phase[f] = std.math.atan2(mean_im, mean_re);
            q_expected_norm[f] = expected_norm;
            concentration[f] = if (expected_norm > 1e-10)
                center_norm / expected_norm
            else
                0.0;
        }
    }
};

// ── Weight-based Q projection calibration ────────────────────────────────────

/// Generate calibration data by projecting random vectors through Q weight matrices.
///
/// For each layer:
///   1. Load the Q weight tensor
///   2. Generate n_tokens random input vectors (Gaussian-like)
///   3. For each input, compute Q = W_q @ input (GEMV)
///   4. Split Q into per-head chunks, accumulate per-band statistics
///
/// This avoids modifying the forward pass or adding hooks to the model vtable.
fn runCalibration(
    allocator: Allocator,
    fmt: Format,
    be: Backend,
    n_tokens: u32,
    n_layers: u32,
    n_q_heads: u32,
    head_dim: u32,
    n_embd: u32,
    rope_theta: f32,
) !CalibrationResult {
    const n_bands: u32 = head_dim / 2;
    const qkv_dim: usize = @as(usize, n_q_heads) * head_dim;

    eprint("Calibration: {d} layers, {d} Q heads, head_dim={d}, {d} bands\n", .{
        n_layers, n_q_heads, head_dim, n_bands,
    });
    eprint("Projecting {d} random vectors per layer through Q weights...\n", .{n_tokens});

    const total_heads: usize = @as(usize, n_layers) * n_q_heads;
    var accumulators = try allocator.alloc(BandAccumulator, total_heads);
    var init_count: usize = 0;
    errdefer {
        for (accumulators[0..init_count]) |*acc| acc.deinit(allocator);
        allocator.free(accumulators);
    }
    for (0..total_heads) |i| {
        accumulators[i] = try BandAccumulator.init(allocator, n_bands);
        init_count += 1;
    }

    const input_buf = try allocator.alloc(f32, n_embd);
    defer allocator.free(input_buf);
    const q_output = try allocator.alloc(f32, qkv_dim);
    defer allocator.free(q_output);

    var prng = std.Random.Xoshiro256.init(calibration_seed);

    const uses_fused_qkv = fmt.layerTensor(0, "attn_qkv.weight") != null;

    for (0..n_layers) |li| {
        const layer: u32 = @intCast(li);

        const q_tensor = if (uses_fused_qkv)
            fmt.layerTensor(layer, "attn_qkv.weight")
        else
            fmt.layerTensor(layer, "attn_q.weight");

        if (q_tensor == null) {
            eprint("Warning: Q weight not found for layer {d}, skipping\n", .{layer});
            continue;
        }
        const qw = q_tensor.?;

        for (0..n_tokens) |_| {
            fillRandomGaussian(&prng, input_buf);

            @memset(q_output, 0);
            if (!model_mod.mlxGemv(be, fmt, input_buf.ptr, qw, q_output.ptr, qkv_dim, n_embd)) {
                be.gemv(
                    input_buf.ptr,
                    .{ .data = qw.data_ptr, .dtype = qw.dtype },
                    q_output.ptr,
                    qkv_dim,
                    n_embd,
                );
            }

            // GPU may have written q_output asynchronously
            be.sync();

            for (0..n_q_heads) |qh| {
                const acc_idx = li * n_q_heads + qh;
                const head_start = qh * head_dim;
                const head_end = head_start + head_dim;
                accumulators[acc_idx].accumulate(q_output[head_start..head_end]);
            }
        }

        if ((li + 1) % 4 == 0 or li + 1 == n_layers) {
            eprint("\r  layer {d}/{d}", .{ li + 1, n_layers });
        }
    }
    eprint("\n", .{});

    const rope_freqs = try kv_evict.ropeFrequencies(allocator, head_dim, rope_theta);
    errdefer allocator.free(rope_freqs);

    const band_count: usize = @as(usize, n_layers) * n_q_heads * n_bands;
    var q_center_norm = try allocator.alloc(f32, band_count);
    errdefer allocator.free(q_center_norm);
    var q_center_phase = try allocator.alloc(f32, band_count);
    errdefer allocator.free(q_center_phase);
    var q_expected_norm = try allocator.alloc(f32, band_count);
    errdefer allocator.free(q_expected_norm);
    var concentration_data = try allocator.alloc(f32, band_count);
    errdefer allocator.free(concentration_data);

    for (0..total_heads) |i| {
        const offset = i * n_bands;
        accumulators[i].finalize(
            q_center_norm[offset..][0..n_bands],
            q_center_phase[offset..][0..n_bands],
            q_expected_norm[offset..][0..n_bands],
            concentration_data[offset..][0..n_bands],
        );
    }

    for (accumulators) |*acc| acc.deinit(allocator);
    allocator.free(accumulators);

    return .{
        .n_layers = n_layers,
        .n_q_heads = n_q_heads,
        .head_dim = head_dim,
        .n_bands = n_bands,
        .rope_theta = rope_theta,
        .q_center_norm = q_center_norm,
        .q_center_phase = q_center_phase,
        .q_expected_norm = q_expected_norm,
        .concentration = concentration_data,
        .rope_freqs = rope_freqs,
    };
}

/// Fill a buffer with pseudo-random values approximating a standard normal distribution.
/// Uses the uniform-to-Gaussian approximation: sum of 4 uniforms, centered and scaled.
fn fillRandomGaussian(prng: *std.Random.Xoshiro256, buf: []f32) void {
    // Number of uniform samples to sum for the central limit approximation.
    const n_sum: comptime_int = 4;
    // Scale factor: sqrt(12/n_sum) for variance normalization.
    const scale: f32 = @sqrt(12.0 / @as(f32, n_sum));
    const rng = prng.random();
    for (buf) |*v| {
        var sum: f32 = 0;
        for (0..n_sum) |_| {
            sum += rng.float(f32);
        }
        // Center at 0 and scale to approximate N(0,1)
        v.* = (sum - @as(f32, n_sum) / 2.0) * scale;
    }
}

/// Result from calibration, flat arrays ready for writing.
const CalibrationResult = struct {
    n_layers: u32,
    n_q_heads: u32,
    head_dim: u32,
    n_bands: u32,
    rope_theta: f32,
    q_center_norm: []f32,
    q_center_phase: []f32,
    q_expected_norm: []f32,
    concentration: []f32,
    rope_freqs: []f32,

    fn deinit(self: *CalibrationResult, allocator: Allocator) void {
        allocator.free(self.q_center_norm);
        allocator.free(self.q_center_phase);
        allocator.free(self.q_expected_norm);
        allocator.free(self.concentration);
        allocator.free(self.rope_freqs);
    }
};

// ── File I/O ─────────────────────────────────────────────────────────────────

/// Write `values` to `file` at `off` in little-endian byte order.
fn writeF32Le(file: Io.File, io: Io, values: []const f32, off: *u64) !void {
    if (comptime native_little_endian) {
        try file.writePositionalAll(io, std.mem.sliceAsBytes(values), off.*);
        off.* += values.len * @sizeOf(f32);
        return;
    }
    var scratch: [512]u8 = undefined;
    var i: usize = 0;
    while (i < values.len) {
        const chunk = @min(scratch.len / @sizeOf(f32), values.len - i);
        for (values[i..][0..chunk], 0..chunk) |v, j| {
            std.mem.writeInt(u32, scratch[j * 4 ..][0..4], @bitCast(v), .little);
        }
        try file.writePositionalAll(io, scratch[0 .. chunk * 4], off.*);
        off.* += chunk * @sizeOf(f32);
        i += chunk;
    }
}

/// Read `values` from `file` at `off` (little-endian on disk), requiring the
/// full array. Returns false when the read is short.
fn readF32Le(file: Io.File, io: Io, values: []f32, off: u64) !bool {
    const bytes = std.mem.sliceAsBytes(values);
    const n = try file.readPositionalAll(io, bytes, off);
    if (n != bytes.len) return false;
    if (comptime native_little_endian) return true;
    for (values, 0..) |*v, i| v.* = @bitCast(std.mem.readInt(u32, bytes[i * 4 ..][0..4], .little));
    return true;
}

/// Write calibration results to a binary .cal file.
///
/// File format:
///   magic:      [4]u8 "ACAL"
///   version:    u32 = 1
///   n_layers:   u32
///   n_q_heads:  u32
///   head_dim:   u32
///   n_bands:    u32 (= head_dim / 2)
///   rope_theta: f32
///   data:       [n_layers * n_q_heads * n_bands] f32, q_center_norm
///               [n_layers * n_q_heads * n_bands] f32, q_center_phase
///               [n_layers * n_q_heads * n_bands] f32, q_expected_norm
///               [n_layers * n_q_heads * n_bands] f32, concentration
fn writeCalFile(io: Io, result: *const CalibrationResult, path: []const u8) !void {
    var tmp_buf: [std.Io.Dir.max_path_bytes]u8 = undefined;
    // Pid-qualified so a concurrent calibration of the same path cannot
    // truncate this tmp or rename its own bytes into the live file.
    const tmp_path = std.mem.print(&tmp_buf, "{s}.tmp.{d}", .{ path, std.c.getpid() }) catch return error.NameTooLong;
    // EXCL: refuse a pre-planted symlink or file at the predictable tmp
    // name (the model directory is often readable by other users) instead
    // of truncating its target, matching durable_file.replaceWithMode.
    // A stale regular tmp from a killed run of this pid is removed and
    // retried once; a symlink is never followed or unlinked here, so the
    // error propagates and the live .cal is untouched.
    var file: Io.File = undefined;
    var attempt: usize = 0;
    while (true) : (attempt += 1) {
        file = Io.Dir.cwd().createFile(io, tmp_path, .{ .read = true, .exclusive = true }) catch |err| {
            if (err != error.PathAlreadyExists or attempt > 0) return err;
            var stat_buf: [std.Io.Dir.max_path_bytes]u8 = undefined;
            if (tmp_path.len >= stat_buf.len) return err;
            @memcpy(stat_buf[0..tmp_path.len], tmp_path);
            stat_buf[tmp_path.len] = 0;
            const c_path: [*:0]const u8 = @ptrCast(stat_buf[0..tmp_path.len :0].ptr);
            // Regular files only, by the same no-follow discipline as
            // durable_file and conv_store: a symlink at the tmp name
            // is not ours to unlink or follow.
            const is_reg: bool = if (comptime builtin.target.os.tag == .linux) blk: {
                var sx: std.os.linux.Statx = undefined;
                const rc = std.os.linux.statx(std.posix.AT.FDCWD, c_path, std.os.linux.AT.SYMLINK_NOFOLLOW, std.os.linux.STATX{ .MODE = true }, &sx);
                break :blk rc == 0 and (sx.mode & 0o170000) == 0o100000;
            } else blk: {
                var st: std.posix.Stat = undefined;
                break :blk std.c.fstatat(std.posix.AT.FDCWD, c_path, &st, std.c.AT.SYMLINK_NOFOLLOW) == 0 and (st.mode & 0o170000) == 0o100000;
            };
            if (!is_reg) return err;
            Io.Dir.cwd().deleteFile(io, tmp_path) catch return err;
            continue;
        };
        break;
    }
    var fd_open = true;
    errdefer {
        if (fd_open) file.close(io);
        Io.Dir.cwd().deleteFile(io, tmp_path) catch {};
    }

    var offset: u64 = 0;
    // Helper: write bytes at current offset and advance
    const pwrite = struct {
        fn f(fi: Io.File, iio: Io, data: []const u8, off: *u64) !void {
            try fi.writePositionalAll(iio, data, off.*);
            off.* += data.len;
        }
    }.f;

    // Little-endian on disk: use explicit byte order, never native asBytes,
    // so a .cal written on one arch reads on another (and on big-endian).
    var ver_buf: [4]u8 = undefined;
    std.mem.writeInt(u32, &ver_buf, cal_version, .little);
    try pwrite(file, io, &cal_magic, &offset);
    try pwrite(file, io, &ver_buf, &offset);
    var hdr_buf: [4]u8 = undefined;
    std.mem.writeInt(u32, &hdr_buf, result.n_layers, .little);
    try pwrite(file, io, &hdr_buf, &offset);
    std.mem.writeInt(u32, &hdr_buf, result.n_q_heads, .little);
    try pwrite(file, io, &hdr_buf, &offset);
    std.mem.writeInt(u32, &hdr_buf, result.head_dim, .little);
    try pwrite(file, io, &hdr_buf, &offset);
    std.mem.writeInt(u32, &hdr_buf, result.n_bands, .little);
    try pwrite(file, io, &hdr_buf, &offset);
    std.mem.writeInt(u32, &hdr_buf, @bitCast(result.rope_theta), .little);
    try pwrite(file, io, &hdr_buf, &offset);

    try writeF32Le(file, io, result.q_center_norm, &offset);
    try writeF32Le(file, io, result.q_center_phase, &offset);
    try writeF32Le(file, io, result.q_expected_norm, &offset);
    try writeF32Le(file, io, result.concentration, &offset);

    // Crash-safe publish: fsync tmp, close, rename over the live .cal, fsync dir.
    // Raw close checked like durable_file.closeFdChecked: `Io.File.close`
    // returns void and drops its error, but a close failure on a write handle
    // can mean buffered bytes never reached disk, so the rename must not
    // publish a truncated .cal. fd_open cleared first so the errdefer does
    // not close a released descriptor again.
    try durable.syncFd(file.handle);
    fd_open = false;
    if (std.c.close(file.handle) != 0) return error.CloseFailed;
    try Io.Dir.rename(Io.Dir.cwd(), tmp_path, Io.Dir.cwd(), path, io);
    try durable.syncParent(path);
}

/// Default `.cal` path for a model path: `model.gguf` -> `model.cal`, and a
/// SafeTensors directory `model-dir/` -> `model-dir.cal`. `buf` receives the
/// path; the result borrows from it, so it must outlive the returned slice.
/// Returns null when `buf` is too small to hold the name.
///
/// `agave --kv-eviction tri` auto-detects the same name, so both sides derive
/// it here instead of repeating the stem rules.
pub fn calPathForModel(buf: []u8, model_path: []const u8) ?[]const u8 {
    const path = std.mem.trimEnd(u8, model_path, "/");
    if (path.len == 0) return null;
    const stem = if (std.mem.endsWith(u8, path, ".gguf")) path[0 .. path.len - 5] else path;
    return std.mem.print(buf, "{s}.cal", .{stem}) catch null;
}

/// Read calibration data from a .cal file and return TriCalibration structs
/// for each query head. The caller owns all returned memory.
///
/// Returns a slice of [n_layers * n_q_heads] TriCalibration entries.
pub fn readCalFile(allocator: Allocator, io: Io, path: []const u8) ![]kv_evict.TriCalibration {
    const file = try Io.Dir.cwd().openFile(io, path, .{});
    defer file.close(io);

    // Read and validate header
    var magic: [4]u8 = undefined;
    const magic_n = try file.readPositionalAll(io, &magic, 0);
    if (magic_n < 4 or !std.mem.eql(u8, &magic, &cal_magic)) return error.InvalidFormat;

    var version_buf: [4]u8 = undefined;
    const version_n = try file.readPositionalAll(io, &version_buf, 4);
    if (version_n != version_buf.len) return error.TruncatedFile;
    const version = std.mem.readInt(u32, &version_buf, .little);
    if (version != cal_version) return error.UnsupportedVersion;

    var header_buf: [20]u8 = undefined;
    const header_n = try file.readPositionalAll(io, &header_buf, 8);
    if (header_n != header_buf.len) return error.TruncatedFile;
    const n_layers = std.mem.readInt(u32, header_buf[0..4], .little);
    const n_q_heads = std.mem.readInt(u32, header_buf[4..8], .little);
    _ = std.mem.readInt(u32, header_buf[8..12], .little); // head_dim
    const n_bands = std.mem.readInt(u32, header_buf[12..16], .little);
    if (n_bands == 0) return error.InvalidFormat;
    const rope_theta: f32 = @bitCast(std.mem.readInt(u32, header_buf[16..20], .little));

    const total_heads = std.math.mul(usize, @as(usize, n_layers), n_q_heads) catch return error.InvalidFormat;
    // Zero heads would succeed with backing arrays no caller can reach
    // (entries share them through cal[0]), leaking every allocation.
    if (total_heads == 0) return error.InvalidFormat;
    const band_count = std.math.mul(usize, total_heads, n_bands) catch return error.InvalidFormat;

    // Read data arrays (header is 28 bytes: magic(4) + version(4) + fields(20))
    const data_offset: u64 = 28;
    const array_bytes = std.math.mul(usize, band_count, @sizeOf(f32)) catch return error.InvalidFormat;
    // The four arrays follow the header exactly. Check the size before
    // allocating band_count floats on the strength of untrusted header fields.
    const expected_size = std.math.add(u64, data_offset, std.math.mul(u64, array_bytes, cal_array_count) catch
        return error.InvalidFormat) catch return error.InvalidFormat;
    const file_size = (try file.stat(io)).size;
    if (file_size < expected_size) return error.TruncatedFile;
    if (file_size > expected_size) return error.InvalidFormat;

    var q_center_norm = try allocator.alloc(f32, band_count);
    errdefer allocator.free(q_center_norm);
    if (!try readF32Le(file, io, q_center_norm, data_offset)) return error.TruncatedFile;

    var q_center_phase = try allocator.alloc(f32, band_count);
    errdefer allocator.free(q_center_phase);
    if (!try readF32Le(file, io, q_center_phase, data_offset + array_bytes)) return error.TruncatedFile;

    var q_expected_norm = try allocator.alloc(f32, band_count);
    errdefer allocator.free(q_expected_norm);
    if (!try readF32Le(file, io, q_expected_norm, data_offset + array_bytes * 2)) return error.TruncatedFile;

    var concentration_data = try allocator.alloc(f32, band_count);
    errdefer allocator.free(concentration_data);
    if (!try readF32Le(file, io, concentration_data, data_offset + array_bytes * 3)) return error.TruncatedFile;

    // Compute RoPE frequencies
    const head_dim: usize = @as(usize, n_bands) * 2;
    const rope_freqs = try kv_evict.ropeFrequencies(allocator, head_dim, rope_theta);
    errdefer allocator.free(rope_freqs);

    // Build TriCalibration entries
    var calibrations = try allocator.alloc(kv_evict.TriCalibration, total_heads);
    errdefer allocator.free(calibrations);
    for (0..total_heads) |i| {
        const offset = i * n_bands;
        calibrations[i] = .{
            .q_center_norm = q_center_norm[offset..][0..n_bands],
            .q_center_phase = q_center_phase[offset..][0..n_bands],
            .q_expected_norm = q_expected_norm[offset..][0..n_bands],
            .concentration = concentration_data[offset..][0..n_bands],
            .rope_freqs = rope_freqs,
            .n_bands = n_bands,
        };
    }

    return calibrations;
}

// ── Entry point ──────────────────────────────────────────────────────────────

/// Main entry point for the `agave calibrate` sub-command.
///
/// Parses arguments, loads the model format, runs calibration, and writes results.
/// Returns exit code (0 = success, 1 = error).
pub fn run(allocator: Allocator, process_args: std.process.Args, io: Io) u8 {
    var args_iter = process_args.iterate();
    clispec.skipThrough(&args_iter, "calibrate");

    const maybe_args = parseArgs(process_args, &args_iter) catch return 2;
    var args = maybe_args orelse return 0; // --help or --version shown

    // Auto-derive output path from model path when --output not specified.
    // model.gguf → model.cal, model-dir/ → model-dir.cal
    var auto_output_buf: [1024]u8 = undefined;
    if (args.output.len == 0) {
        args.output = calPathForModel(&auto_output_buf, args.model_path) orelse fallback_output_filename;
    }

    // Detect format: directory -> SafeTensors, else -> GGUF
    const is_dir = blk: {
        const dir = Io.Dir.cwd().openDir(io, args.model_path, .{}) catch break :blk false;
        dir.close(io);
        break :blk true;
    };

    var gguf_file: ?GGUFFile = null;
    var st_dir: ?SafeTensorsDir = null;
    defer {
        if (gguf_file) |*g| g.deinit();
        if (st_dir) |*s| s.deinit();
    }

    var fmt: Format = undefined;
    if (is_dir) {
        st_dir = SafeTensorsDir.open(allocator, args.model_path) catch |e| {
            if (e == error.FileNotFound or e == error.NotDir) {
                eprint("Error: '{s}' is not a SafeTensors directory.\n", .{args.model_path});
                eprint("  Pass a directory holding shards, config.json, and tokenizer.json.\n", .{});
            } else {
                eprint("Error: failed to open safetensors dir '{s}': {}\n", .{ args.model_path, e });
            }
            return 1;
        };
        fmt = st_dir.?.format();
    } else {
        gguf_file = GGUFFile.open(allocator, args.model_path) catch |e| {
            if (e == error.FileNotFound) {
                eprint("Error: '{s}' does not exist. Check the path and try again.\n", .{args.model_path});
            } else {
                eprint("Error: failed to open '{s}': {}\n", .{ args.model_path, e });
            }
            if (e == error.InvalidMagic)
                eprint("  Not a valid GGUF file. Expected GGUF magic bytes.\n", .{});
            return 1;
        };
        fmt = gguf_file.?.format();
    }

    // Read model metadata
    const arch_str = fmt.getMetaStr("general.architecture") orelse
        fmt.getMetaStr("model_type") orelse "unknown";

    const n_layers = fmt.getArchU32(arch_str, "block_count") orelse
        fmt.getMetaU32("num_hidden_layers") orelse {
        eprint("Error: could not determine number of layers from model metadata\n", .{});
        return 1;
    };

    const n_embd = fmt.getArchU32(arch_str, "embedding_length") orelse
        fmt.getMetaU32("hidden_size") orelse {
        eprint("Error: could not determine embedding dimension from model metadata\n", .{});
        return 1;
    };

    const n_q_heads = fmt.getArchU32(arch_str, "attention.head_count") orelse
        fmt.getMetaU32("num_attention_heads") orelse {
        eprint("Error: could not determine number of Q heads from model metadata\n", .{});
        return 1;
    };

    const head_dim_meta = fmt.getArchU32(arch_str, "attention.key_length") orelse
        fmt.getMetaU32("head_dim");
    const head_dim: u32 = head_dim_meta orelse
        (if (n_embd > 0 and n_q_heads > 0) n_embd / n_q_heads else 0);

    if (head_dim == 0 or head_dim % 2 != 0) {
        eprint("Error: invalid head_dim={d} (must be > 0 and even)\n", .{head_dim});
        return 1;
    }

    const rope_theta = fmt.getArchF32(arch_str, "rope.freq_base") orelse
        fmt.getMetaF32("rope_theta") orelse 10000.0;

    const name = fmt.getMetaStr("general.name") orelse
        fmt.getMetaStr("model_type") orelse "unknown";

    eprint("Model: {s} (arch={s})\n", .{ name, arch_str });
    eprint("  n_layers={d}, n_embd={d}, n_q_heads={d}, head_dim={d}, rope_theta={d:.0}\n", .{
        n_layers, n_embd, n_q_heads, head_dim, rope_theta,
    });

    // Initialize backend (CPU only, calibration doesn't need GPU)
    var bs = BackendState{};
    bs.init(allocator, .cpu, io, 0);
    defer if (bs.pool) |*p| p.deinit();
    const be = bs.be;

    // Run calibration
    var result = runCalibration(
        allocator,
        fmt,
        be,
        args.n_tokens,
        n_layers,
        n_q_heads,
        head_dim,
        n_embd,
        rope_theta,
    ) catch |e| {
        eprint("Error: calibration failed: {}\n", .{e});
        return 1;
    };
    defer result.deinit(allocator);

    // Print summary statistics
    printSummary(&result);

    // Write output file
    writeCalFile(io, &result, args.output) catch |e| {
        eprint("Error: failed to write '{s}': {}\n", .{ args.output, e });
        return 1;
    };

    const band_count: usize = @as(usize, n_layers) * n_q_heads * result.n_bands;
    const file_size = @sizeOf([4]u8) + @sizeOf(u32) * 5 + @sizeOf(f32) + band_count * @sizeOf(f32) * 4;
    const fsize = display_mod.formatSize(file_size);
    eprint("\nCalibration saved to: {s} ({d:.1} {s})\n", .{
        args.output, fsize.val, fsize.unit,
    });
    eprint("Use with: agave {s} --kv-eviction tri\n", .{args.model_path});

    return 0;
}

/// Print a summary of calibration results to stderr.
fn printSummary(result: *const CalibrationResult) void {
    const n_bands = result.n_bands;
    const total_heads: usize = @as(usize, result.n_layers) * result.n_q_heads;

    // Compute aggregate statistics across all heads
    var avg_concentration: f32 = 0;
    var max_concentration: f32 = 0;
    var min_concentration: f32 = 1.0;

    for (0..total_heads) |h| {
        const offset = h * n_bands;
        for (0..n_bands) |f| {
            const c = result.concentration[offset + f];
            avg_concentration += c;
            max_concentration = @max(max_concentration, c);
            min_concentration = @min(min_concentration, c);
        }
    }
    const total_bands: f32 = @floatFromInt(total_heads * n_bands);
    if (total_bands > 0) avg_concentration /= total_bands;

    eprint("\nCalibration summary:\n", .{});
    eprint("  Concentration: avg={d:.4}, min={d:.4}, max={d:.4}\n", .{
        avg_concentration, min_concentration, max_concentration,
    });
    eprint("  (High concentration -> strong directional bias -> tri-scoring effective)\n", .{});
    eprint("  (Low concentration -> uniform distribution -> norm-scoring fallback)\n", .{});
}

// ── Tests ────────────────────────────────────────────────────────────────────

test "BandAccumulator accumulate and finalize" {
    const allocator = std.testing.allocator;
    var acc = try BandAccumulator.init(allocator, 2);
    defer acc.deinit(allocator);

    // Accumulate two vectors with known values
    // q = [1, 0, 0, 1] -> band 0: (1,0), band 1: (0,1)
    const v1 = [_]f32{ 1.0, 0.0, 0.0, 1.0 };
    acc.accumulate(&v1);

    // q = [0, 1, 1, 0] -> band 0: (0,1), band 1: (1,0)
    const v2 = [_]f32{ 0.0, 1.0, 1.0, 0.0 };
    acc.accumulate(&v2);

    var cn: [2]f32 = undefined;
    var cp: [2]f32 = undefined;
    var en: [2]f32 = undefined;
    var conc: [2]f32 = undefined;
    acc.finalize(&cn, &cp, &en, &conc);

    // Band 0: mean = (0.5, 0.5), ||mean|| = sqrt(0.5)
    // E[||q||] = (1.0 + 1.0) / 2 = 1.0
    try std.testing.expectApproxEqAbs(@sqrt(@as(f32, 0.5)), cn[0], 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), en[0], 1e-5);
    // concentration = sqrt(0.5) / 1.0
    try std.testing.expectApproxEqAbs(@sqrt(@as(f32, 0.5)), conc[0], 1e-5);
}

test "fillRandomGaussian produces reasonable values" {
    var prng = std.Random.Xoshiro256.init(42);
    var buf: [100]f32 = undefined;
    fillRandomGaussian(&prng, &buf);

    // Check that values are roughly centered and bounded
    var sum: f32 = 0;
    var max_abs: f32 = 0;
    for (buf) |v| {
        sum += v;
        max_abs = @max(max_abs, @abs(v));
    }
    const mean = sum / @as(f32, @floatFromInt(buf.len));
    // Mean should be near 0 (CLT: std ≈ 1/sqrt(100) = 0.1, 3σ ≈ 0.3)
    try std.testing.expect(@abs(mean) < 0.3);
    // Values should be bounded (CLT with 4 uniforms gives range ~ [-3.5, 3.5])
    try std.testing.expect(max_abs < 4.0);
    // Verify non-trivial spread (not all zeros)
    try std.testing.expect(max_abs > 0.1);
}

test "writeCalFile refuses a pre-planted symlink at the tmp name" {
    // The tmp name is predictable (`<path>.tmp.<pid>`) in a model directory
    // other users can write: following it would truncate the link target
    // and rename calibration bytes over path. EXCL creation must fail and
    // leave both the target and the live .cal untouched, matching
    // durable_file.replaceWithMode.
    const allocator = std.testing.allocator;
    _ = allocator;
    var cn = [_]f32{ 1.0, 2.0, 3.0, 4.0 };
    var cp = [_]f32{ 0.1, 0.2, 0.3, 0.4 };
    var en = [_]f32{ 5.0, 6.0, 7.0, 8.0 };
    var conc = [_]f32{ 0.5, 0.6, 0.7, 0.8 };
    var freqs = [_]f32{ 1.0, 0.01 };
    const result = CalibrationResult{
        .n_layers = 1,
        .n_q_heads = 2,
        .head_dim = 4,
        .n_bands = 2,
        .rope_theta = 10000.0,
        .q_center_norm = &cn,
        .q_center_phase = &cp,
        .q_expected_norm = &en,
        .concentration = &conc,
        .rope_freqs = &freqs,
    };
    var path_buf: [128]u8 = undefined;
    const cal_path = std.mem.print(&path_buf, "test_cal_link_{d}.cal", .{std.c.getpid()}) catch unreachable;
    defer Io.Dir.cwd().deleteFile(std.testing.io, cal_path) catch {};
    var victim_buf: [128]u8 = undefined;
    const victim_path = std.mem.print(&victim_buf, "test_cal_victim_{d}.txt", .{std.c.getpid()}) catch unreachable;
    defer Io.Dir.cwd().deleteFile(std.testing.io, victim_path) catch {};
    try Io.Dir.cwd().writeFile(std.testing.io, .{ .sub_path = victim_path, .data = "precious" });
    var tmp_buf: [std.Io.Dir.max_path_bytes]u8 = undefined;
    const tmp_path = std.mem.print(&tmp_buf, "{s}.tmp.{d}", .{ cal_path, std.c.getpid() }) catch unreachable;
    defer Io.Dir.cwd().deleteFile(std.testing.io, tmp_path) catch {};
    {
        var tgt_buf: [std.Io.Dir.max_path_bytes]u8 = undefined;
        var lnk_buf: [std.Io.Dir.max_path_bytes]u8 = undefined;
        if (victim_path.len >= tgt_buf.len or tmp_path.len >= lnk_buf.len) return error.TestFailed;
        @memcpy(tgt_buf[0..victim_path.len], victim_path);
        tgt_buf[victim_path.len] = 0;
        @memcpy(lnk_buf[0..tmp_path.len], tmp_path);
        lnk_buf[tmp_path.len] = 0;
        const tgt: [*:0]const u8 = @ptrCast(tgt_buf[0..victim_path.len :0].ptr);
        const lnk: [*:0]const u8 = @ptrCast(lnk_buf[0..tmp_path.len :0].ptr);
        if (std.c.symlink(tgt, lnk) != 0) return error.TestFailed;
    }
    try std.testing.expectError(error.PathAlreadyExists, writeCalFile(std.testing.io, &result, cal_path));
    try std.testing.expectError(error.FileNotFound, Io.Dir.cwd().readFileAlloc(std.testing.io, cal_path, std.testing.allocator, .limited(64)));
    const victim = try Io.Dir.cwd().readFileAlloc(std.testing.io, victim_path, std.testing.allocator, .limited(64));
    defer std.testing.allocator.free(victim);
    try std.testing.expectEqualStrings("precious", victim);
}

test "writeCalFile and readCalFile roundtrip" {
    const allocator = std.testing.allocator;

    // Create test calibration data
    const n_bands: usize = 2;
    const total_entries: usize = 4; // 1 layer * 2 heads * 2 bands

    var cn = try allocator.alloc(f32, total_entries);
    defer allocator.free(cn);
    var cp = try allocator.alloc(f32, total_entries);
    defer allocator.free(cp);
    var en = try allocator.alloc(f32, total_entries);
    defer allocator.free(en);
    var conc = try allocator.alloc(f32, total_entries);
    defer allocator.free(conc);
    var freqs = try allocator.alloc(f32, n_bands);
    defer allocator.free(freqs);

    cn[0] = 1.0;
    cn[1] = 2.0;
    cn[2] = 3.0;
    cn[3] = 4.0;
    cp[0] = 0.1;
    cp[1] = 0.2;
    cp[2] = 0.3;
    cp[3] = 0.4;
    en[0] = 5.0;
    en[1] = 6.0;
    en[2] = 7.0;
    en[3] = 8.0;
    conc[0] = 0.5;
    conc[1] = 0.6;
    conc[2] = 0.7;
    conc[3] = 0.8;
    freqs[0] = 1.0;
    freqs[1] = 0.01;

    const result = CalibrationResult{
        .n_layers = 1,
        .n_q_heads = 2,
        .head_dim = 4,
        .n_bands = 2,
        .rope_theta = 10000.0,
        .q_center_norm = cn,
        .q_center_phase = cp,
        .q_expected_norm = en,
        .concentration = conc,
        .rope_freqs = freqs,
    };

    // Write to a temp file with PID to avoid collisions in parallel runs
    var tmp_path_buf: [64]u8 = undefined;
    const tmp_path = std.mem.print(&tmp_path_buf, "test_cal_{d}.cal", .{std.c.getpid()}) catch unreachable;
    writeCalFile(std.testing.io, &result, tmp_path) catch |e| {
        std.debug.print("writeCalFile failed: {}\n", .{e});
        return error.TestFailed;
    };
    defer Io.Dir.cwd().deleteFile(std.testing.io, tmp_path) catch {};

    // Read back and verify
    var calibrations = try readCalFile(allocator, std.testing.io, tmp_path);
    defer {
        // Free the backing arrays (they are shared across calibrations)
        if (calibrations.len > 0) {
            // All entries share the same rope_freqs allocation
            allocator.free(calibrations[0].rope_freqs);
            // The backing data arrays are contiguous, so reconstruct and free them.
            // q_center_norm for entry 0 points to the start of the full array.
            const total = calibrations.len * calibrations[0].n_bands;
            allocator.free(calibrations[0].q_center_norm.ptr[0..total]);
            allocator.free(calibrations[0].q_center_phase.ptr[0..total]);
            allocator.free(calibrations[0].q_expected_norm.ptr[0..total]);
            allocator.free(calibrations[0].concentration.ptr[0..total]);
        }
        allocator.free(calibrations);
    }

    try std.testing.expectEqual(@as(usize, 2), calibrations.len);
    try std.testing.expectEqual(@as(usize, 2), calibrations[0].n_bands);

    // Verify data integrity
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), calibrations[0].q_center_norm[0], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 2.0), calibrations[0].q_center_norm[1], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 3.0), calibrations[1].q_center_norm[0], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 4.0), calibrations[1].q_center_norm[1], 1e-6);

    try std.testing.expectApproxEqAbs(@as(f32, 0.5), calibrations[0].concentration[0], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 0.8), calibrations[1].concentration[1], 1e-6);
}

test "fuzz: all calibrate functions" {
    const test_stdout = @import("test_stdout.zig");
    try std.testing.fuzz({}, struct {
        fn f(_: void, smith: *std.testing.Smith) !void {
            // printUsage writes to fd 1, which is the test-runner protocol pipe
            // under the server-mode runner; unsilenced it wedges the build runner.
            const silencer = try test_stdout.Silencer.init();
            defer silencer.release();

            // -- printUsage: no args, just writes usage text to stdout --
            printUsage();

            // -- readCalFile (structure-aware) --
            // A random path never reaches the parser: open fails first. Build
            // a file with valid magic/version and fuzzer-chosen dims, theta,
            // and payload length (exact, truncated, or trailing), so header
            // validation, size-before-alloc, ropeFrequencies, and the entry
            // slicing all run. Dims are kept small when payload bytes exist;
            // oversized dims ride along on truncated bodies, where the size
            // check must reject before any large allocation.
            {
                const allocator = std.testing.allocator;
                const io = std.testing.io;
                var body: [512]u8 = undefined;
                smith.bytesWithHash(&body, 0xCA11);
                @memcpy(body[0..4], &cal_magic);
                std.mem.writeInt(u32, body[4..8], cal_version, .little);
                const small = smith.valueWithHash(u8, 0xCA12) & 1 == 0;
                const n_layers: u32 = if (small) smith.valueWithHash(u8, 0xCA13) % 4 else smith.valueWithHash(u32, 0xCA13);
                const n_q_heads: u32 = if (small) smith.valueWithHash(u8, 0xCA14) % 4 else smith.valueWithHash(u32, 0xCA14);
                const n_bands: u32 = if (small) smith.valueWithHash(u8, 0xCA15) % 4 else smith.valueWithHash(u32, 0xCA15);
                std.mem.writeInt(u32, body[8..12], n_layers, .little);
                std.mem.writeInt(u32, body[12..16], n_q_heads, .little);
                std.mem.writeInt(u32, body[16..20], smith.valueWithHash(u32, 0xCA16), .little); // head_dim, ignored
                std.mem.writeInt(u32, body[20..24], n_bands, .little);
                // Mostly finite thetas so ropeFrequencies runs; sometimes raw bits.
                const theta: f32 = if (smith.valueWithHash(u8, 0xCA17) & 1 == 0)
                    @floatFromInt(@as(u32, smith.valueWithHash(u16, 0xCA18)) + 1)
                else
                    @bitCast(smith.valueWithHash(u32, 0xCA18));
                std.mem.writeInt(u32, body[24..28], @bitCast(theta), .little);
                const heads_opt = std.math.mul(usize, n_layers, n_q_heads) catch null;
                const band_count: usize = blk: {
                    const heads = heads_opt orelse break :blk std.math.maxInt(usize);
                    break :blk std.math.mul(usize, heads, n_bands) catch std.math.maxInt(usize);
                };
                // Exact file size for the claimed dims: header + 4 f32 arrays.
                const exact_opt: ?usize = blk: {
                    if (band_count == std.math.maxInt(usize)) break :blk null;
                    const payload = std.math.mul(usize, band_count, 16) catch break :blk null;
                    break :blk std.math.add(usize, 28, payload) catch null;
                };
                // mode 0: exact size. mode 1: random truncation. mode 2:
                // exact size when it fits on disk, else random truncation --
                // garbage payload bytes in either case.
                const mode = smith.valueWithHash(u8, 0xCA19) % 3;
                var file_len: usize = undefined;
                if (mode == 0) {
                    file_len = exact_opt orelse smith.indexWithHash(body.len + 1, 0xCA1A);
                    if (exact_opt == null or file_len > body.len) file_len = smith.indexWithHash(body.len + 1, 0xCA1A);
                } else if (mode == 1) {
                    file_len = smith.indexWithHash(body.len + 1, 0xCA1A);
                } else {
                    file_len = if (exact_opt) |e| @min(e, body.len) else smith.indexWithHash(body.len + 1, 0xCA1A);
                }
                var path_buf: [64]u8 = undefined;
                const path = std.mem.print(&path_buf, "test_cal_fuzz_{d}.cal", .{std.c.getpid()}) catch return;
                const file = Io.Dir.cwd().createFile(io, path, .{}) catch return;
                file.writePositionalAll(io, body[0..file_len], 0) catch {
                    file.close(io);
                    return;
                };
                file.close(io);
                defer Io.Dir.cwd().deleteFile(io, path) catch {};
                var cal = readCalFile(allocator, io, path) catch return;
                defer {
                    if (cal.len > 0) {
                        allocator.free(cal[0].rope_freqs);
                        const total = cal.len * cal[0].n_bands;
                        allocator.free(cal[0].q_center_norm.ptr[0..total]);
                        allocator.free(cal[0].q_center_phase.ptr[0..total]);
                        allocator.free(cal[0].q_expected_norm.ptr[0..total]);
                        allocator.free(cal[0].concentration.ptr[0..total]);
                    }
                    allocator.free(cal);
                }
                const heads = heads_opt orelse return error.TestUnexpectedResult;
                try std.testing.expect(heads > 0);
                try std.testing.expectEqual(heads, cal.len);
                try std.testing.expectEqual(@as(usize, n_bands), cal[0].n_bands);
                try std.testing.expectEqual(@as(usize, n_bands) * 2 / 2, cal[0].rope_freqs.len);
                // Every entry's slices stay inside the shared backing arrays,
                // in entry order.
                for (cal, 0..) |entry, i| {
                    try std.testing.expectEqual(@as(usize, n_bands), entry.q_center_norm.len);
                    try std.testing.expectEqual(@as(usize, n_bands), entry.concentration.len);
                    try std.testing.expect(entry.q_center_norm.ptr == cal[0].q_center_norm.ptr + i * n_bands);
                    try std.testing.expect(entry.rope_freqs.ptr == cal[0].rope_freqs.ptr);
                }
            }

            // -- run: calls std.process.exit on bad args, so verify at comptime only --
            comptime {
                _ = &run;
            }
        }
    }.f, .{});
}

test "calPathForModel names match what calibrate writes and what tri loads" {
    var buf: [64]u8 = undefined;
    try std.testing.expectEqualStrings("model.cal", calPathForModel(&buf, "model.gguf").?);
    try std.testing.expectEqualStrings("models/model.cal", calPathForModel(&buf, "models/model.gguf").?);
    // SafeTensors directory: trailing slash trimmed, no .gguf stem to strip.
    try std.testing.expectEqualStrings("model-dir.cal", calPathForModel(&buf, "model-dir/").?);
    try std.testing.expectEqualStrings("model-dir.cal", calPathForModel(&buf, "model-dir").?);
    try std.testing.expect(calPathForModel(&buf, "/") == null);
    try std.testing.expect(calPathForModel(&buf, "") == null);
    // Buffer too small: no truncated path that could read the wrong file.
    var tiny: [4]u8 = undefined;
    try std.testing.expect(calPathForModel(&tiny, "model.gguf") == null);
}

test "readCalFile rejects header with overflow-inducing dimensions" {
    const allocator = std.testing.allocator;

    // Build a minimal .cal file with valid magic + version but n_layers * n_q_heads
    // that overflows usize when multiplied together.
    var buf: [28]u8 = undefined;
    @memcpy(buf[0..4], &cal_magic); // magic
    std.mem.writeInt(u32, buf[4..8], cal_version, .little); // version
    std.mem.writeInt(u32, buf[8..12], std.math.maxInt(u32), .little); // n_layers (huge)
    std.mem.writeInt(u32, buf[12..16], std.math.maxInt(u32), .little); // n_q_heads (huge)
    std.mem.writeInt(u32, buf[16..20], 64, .little); // head_dim
    std.mem.writeInt(u32, buf[20..24], 32, .little); // n_bands
    @as(*align(1) f32, @ptrCast(buf[24..28])).* = 10000.0; // rope_theta

    // Write to temp file
    var tmp_path_buf: [64]u8 = undefined;
    const tmp_path = std.mem.print(&tmp_path_buf, "test_overflow_{d}.cal", .{std.c.getpid()}) catch unreachable;
    const file = try Io.Dir.cwd().createFile(std.testing.io, tmp_path, .{ .read = true });
    try file.writePositionalAll(std.testing.io, &buf, 0);
    file.close(std.testing.io);
    defer Io.Dir.cwd().deleteFile(std.testing.io, tmp_path) catch {};

    // readCalFile should catch the multiplication overflow and return InvalidFormat
    try std.testing.expectError(error.InvalidFormat, readCalFile(allocator, std.testing.io, tmp_path));
}

test "readCalFile checks the file size before allocating the arrays" {
    // A 28-byte file whose header claims 4M bands must fail on size, not
    // after allocating 64 MiB on the strength of untrusted header fields.
    var buf: [28]u8 = undefined;
    @memcpy(buf[0..4], &cal_magic);
    std.mem.writeInt(u32, buf[4..8], cal_version, .little);
    std.mem.writeInt(u32, buf[8..12], 1024, .little); // n_layers
    std.mem.writeInt(u32, buf[12..16], 64, .little); // n_q_heads
    std.mem.writeInt(u32, buf[16..20], 128, .little); // head_dim
    std.mem.writeInt(u32, buf[20..24], 64, .little); // n_bands
    std.mem.writeInt(u32, buf[24..28], @bitCast(@as(f32, 10000.0)), .little); // rope_theta
    var path_buf: [64]u8 = undefined;
    const path = try std.mem.print(&path_buf, "test_cal_size_{d}.cal", .{std.c.getpid()});
    const file = try Io.Dir.cwd().createFile(std.testing.io, path, .{});
    defer Io.Dir.cwd().deleteFile(std.testing.io, path) catch {};
    try file.writePositionalAll(std.testing.io, &buf, 0);
    file.close(std.testing.io);
    var failing = std.testing.FailingAllocator.init(std.testing.allocator, .{ .fail_index = 0 });
    try std.testing.expectError(error.TruncatedFile, readCalFile(failing.allocator(), std.testing.io, path));
}
