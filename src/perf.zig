//! Per-operation profiling for inference bottleneck detection.
//! Enable with `--profile` to sync and time each operation type.
//! Results are printed after generation completes.
//!
//! WARNING: profiling inserts GPU syncs between every operation,
//! which destroys pipeline overlap and roughly halves throughput.
//! The relative percentages are still meaningful for identifying bottlenecks.

const std = @import("std");
const builtin = @import("builtin");
const is_freestanding = builtin.target.os.tag == .freestanding;
const Io = if (is_freestanding) void else std.Io;
const sim_clock = @import("sim_clock.zig");

const us_per_ms: f64 = 1000.0;

/// Width in columns of the perf table's horizontal rule, matching the
/// `{s:<16} {s:>8} {s:>10} {s:>8} {s:>6}` header row.
const table_width: usize = 54;
/// The rule itself. Zig 0.17 removed `**`, and `@splat` repeats an element
/// rather than a multi-byte string, so the box-drawing char is splatted as a
/// 3-byte array and flattened.
const table_rule: []const u8 = blk: {
    const units: [table_width][3]u8 = @splat("─".*);
    break :blk std.mem.sliceAsBytes(&units);
};
const percent_scale: f64 = 100.0;

/// Stderr file handle via std.Io.File (Zig 0.16 idiom).
const stderr_file = if (is_freestanding) {} else Io.File.stderr();

/// Nanosecond timestamp via sim_clock's MONOTONIC timeline.
/// Interval timing must not use REALTIME (NTP/step adjustments corrupt deltas).
/// Under a clock override, profile deltas follow virtual time so a replay
/// does not inherit host execution speed into --profile output.
fn nanoTimestamp() i128 {
    return sim_clock.monoNano();
}

/// Operation categories for profiling.
pub const Op = enum {
    emb_lookup,
    rms_norm,
    gemv_qkv,
    gemv_out,
    gemv_ffn,
    deinterleave,
    rope,
    sdpa,
    sigmoid_mul,
    silu_mul,
    gelu_mul,
    add,
    deltanet,
};

const n_ops = @typeInfo(Op).@"enum".field_names.len;

/// Buffer size for the profiling report output.
const report_buf_size: usize = 4096;

/// Accumulates wall-clock time per operation type across all tokens.
pub const PerfCounters = struct {
    /// Per-operation invocation counts, indexed by `@backingInt(Op)`.
    counts: [n_ops]u64 = @splat(0),
    /// Cumulative elapsed monotonic microseconds per operation, indexed by
    /// `@backingInt(Op)`.
    times_us: [n_ops]u64 = @splat(0),
    /// Total tokens generated since last reset (used for per-token averaging).
    n_tokens: u64 = 0,
    /// When false, `start`/`end` are no-ops and no timing overhead is incurred.
    enabled: bool = false,

    /// Begin timing an operation. Returns the current timestamp (or 0 if profiling is disabled).
    /// Inlined so the compiler can fold the `enabled` check at each call site,
    /// eliminating function-call overhead on the common (disabled) path.
    pub inline fn start(self: *PerfCounters) i128 {
        if (!self.enabled) return 0;
        return nanoTimestamp();
    }

    /// End timing for `op`, accumulating elapsed microseconds since `t0`.
    /// Inlined to eliminate per-call overhead when profiling is disabled.
    pub inline fn end(self: *PerfCounters, op: Op, t0: i128) void {
        if (!self.enabled) return;
        const delta = nanoTimestamp() - t0;
        const elapsed: u64 = if (delta > 0) @intCast(@divFloor(delta, 1000)) else 0;
        const idx = @backingInt(op);
        self.times_us[idx] +%= elapsed;
        self.counts[idx] +%= 1;
    }

    /// Increment the generated token count (used for per-token averaging in reports).
    /// Inlined to eliminate per-call overhead when profiling is disabled.
    pub inline fn addToken(self: *PerfCounters) void {
        if (self.enabled) self.n_tokens +%= 1;
    }

    /// Print a table of per-op timing breakdown.
    pub fn report(self: *const PerfCounters) void {
        if (!self.enabled or self.n_tokens == 0) return;
        var total_us: u64 = 0;
        for (self.times_us) |t| total_us +%= t;
        if (total_us == 0) return;

        var buf: [report_buf_size]u8 = undefined;
        const eprintFn = struct {
            fn w(b: []u8, comptime fmt: []const u8, args: anytype) void {
                const text = std.mem.print(b, fmt, args) catch return;
                _ = std.posix.system.write(stderr_file.handle, text.ptr, text.len);
            }
        }.w;

        eprintFn(&buf, "\n\x1b[1m── Profile ({d} tokens, {d:.1}ms avg) ──\x1b[0m\n", .{
            self.n_tokens,
            @as(f64, @floatFromInt(total_us)) / @as(f64, @floatFromInt(self.n_tokens)) / us_per_ms,
        });
        eprintFn(&buf, "{s:<16} {s:>8} {s:>10} {s:>8} {s:>6}\n", .{ "Operation", "Calls", "Total(ms)", "Avg(µs)", "%" });
        eprintFn(&buf, "{s}\n", .{table_rule});

        const info = @typeInfo(Op).@"enum";
        inline for (info.field_names, info.field_values) |field_name, field_value| {
            const idx = field_value;
            if (self.counts[idx] > 0) {
                const pct = @as(f64, @floatFromInt(self.times_us[idx])) / @as(f64, @floatFromInt(total_us)) * percent_scale;
                const avg = @as(f64, @floatFromInt(self.times_us[idx])) / @as(f64, @floatFromInt(self.counts[idx]));
                eprintFn(&buf, "{s:<16} {d:>8} {d:>10.1} {d:>8.0} {d:>5.1}%\n", .{
                    field_name,
                    self.counts[idx],
                    @as(f64, @floatFromInt(self.times_us[idx])) / us_per_ms,
                    avg,
                    pct,
                });
            }
        }
        eprintFn(&buf, "{s}\n", .{table_rule});
        eprintFn(&buf, "{s:<16} {s:>8} {d:>10.1}\n", .{
            "TOTAL",                                       "",
            @as(f64, @floatFromInt(total_us)) / us_per_ms,
        });
    }
};

test "PerfCounters disabled is no-op" {
    var pc = PerfCounters{};
    const t0 = pc.start();
    try std.testing.expectEqual(@as(i128, 0), t0);
    pc.end(.rope, t0); // should not crash or accumulate
    try std.testing.expectEqual(@as(u64, 0), pc.counts[@backingInt(Op.rope)]);
    try std.testing.expectEqual(@as(u64, 0), pc.times_us[@backingInt(Op.rope)]);
    pc.addToken(); // should not increment
    try std.testing.expectEqual(@as(u64, 0), pc.n_tokens);
}

test "PerfCounters enabled tracks calls" {
    var pc = PerfCounters{ .enabled = true };
    pc.addToken();
    try std.testing.expectEqual(@as(u64, 1), pc.n_tokens);
    pc.addToken();
    try std.testing.expectEqual(@as(u64, 2), pc.n_tokens);
    // Verify start/end actually accumulates count (timing may be 0 on fast hardware)
    const t0 = pc.start();
    try std.testing.expect(t0 != 0); // enabled → non-zero timestamp
    pc.end(.rope, t0);
    try std.testing.expectEqual(@as(u64, 1), pc.counts[@backingInt(Op.rope)]);
    // Second end call should increment count
    const t1 = pc.start();
    pc.end(.rope, t1);
    try std.testing.expectEqual(@as(u64, 2), pc.counts[@backingInt(Op.rope)]);
}

test "PerfCounters multiple ops accumulate independently" {
    var pc = PerfCounters{ .enabled = true };
    const t0 = pc.start();
    pc.end(.rope, t0);
    const t1 = pc.start();
    pc.end(.sdpa, t1);
    const t2 = pc.start();
    pc.end(.rope, t2);

    try std.testing.expectEqual(@as(u64, 2), pc.counts[@backingInt(Op.rope)]);
    try std.testing.expectEqual(@as(u64, 1), pc.counts[@backingInt(Op.sdpa)]);
    // Other ops should be zero
    try std.testing.expectEqual(@as(u64, 0), pc.counts[@backingInt(Op.gemv_qkv)]);
}

test "PerfCounters follows sim_clock override" {
    defer sim_clock.setOverrideMs(null);
    sim_clock.setOverrideMs(1_000_000);
    var pc = PerfCounters{ .enabled = true };
    const t0 = pc.start();
    try std.testing.expectEqual(@as(i128, 1_000_000) * 1_000_000, t0);
    pc.end(.rope, t0);
    // Frozen virtual clock: zero elapsed, still counted.
    try std.testing.expectEqual(@as(u64, 1), pc.counts[@backingInt(Op.rope)]);
    try std.testing.expectEqual(@as(u64, 0), pc.times_us[@backingInt(Op.rope)]);
    const t1 = pc.start();
    sim_clock.advanceMs(3);
    pc.end(.sdpa, t1);
    try std.testing.expectEqual(@as(u64, 3_000), pc.times_us[@backingInt(Op.sdpa)]);
    const t2 = pc.start();
    sim_clock.setOverrideMs(999_000);
    pc.end(.sdpa, t2);
    try std.testing.expectEqual(@as(u64, 2), pc.counts[@backingInt(Op.sdpa)]);
    try std.testing.expectEqual(@as(u64, 3_000), pc.times_us[@backingInt(Op.sdpa)]);
}

test "PerfCounters Op enum has expected fields" {
    // The enum and n_ops must stay in lockstep: adding a variant without
    // bumping the array sizes (or vice versa) silently drops its timing.
    const fields = @typeInfo(Op).@"enum".field_names;
    try std.testing.expectEqual(n_ops, fields.len);
    // Spot-check the variants report() iterates, so a rename that breaks
    // the printed table fails here instead of shipping a blank row.
    try std.testing.expectEqualStrings("emb_lookup", fields[@backingInt(Op.emb_lookup)]);
    try std.testing.expectEqualStrings("rope", fields[@backingInt(Op.rope)]);
    try std.testing.expectEqualStrings("sdpa", fields[@backingInt(Op.sdpa)]);
    try std.testing.expectEqualStrings("deltanet", fields[@backingInt(Op.deltanet)]);
}

test "fuzz: PerfCounters" {
    try std.testing.fuzz({}, struct {
        fn f(_: void, smith: *std.testing.Smith) !void {
            var pc = PerfCounters{ .enabled = true };

            var raw: [8]u8 = undefined;
            smith.bytesWithHash(&raw, 0);

            // Use random bytes to select ops and call counts.
            const op_idx = raw[0] % n_ops;
            const call_count = (raw[1] % 10) + 1;
            const op: Op = @fromBackingInt(@intCast(op_idx));

            for (0..call_count) |_| {
                const t0 = pc.start();
                try std.testing.expect(t0 != 0); // enabled → non-zero
                pc.end(op, t0);
                pc.addToken();
            }

            // Invariant: counts match number of end() calls, and the elapsed
            // time for a fast (or frozen-clock) interval is small: a regression
            // that accumulates a raw timestamp instead of the delta would land
            // orders of magnitude above any plausible per-call cost.
            try std.testing.expectEqual(@as(u64, call_count), pc.counts[op_idx]);
            try std.testing.expectEqual(@as(u64, call_count), pc.n_tokens);
            var total_us: u64 = 0;
            for (pc.times_us) |t| total_us += t;
            try std.testing.expect(total_us < @as(u64, call_count) * 1_000_000);
        }
    }.f, .{});
}
