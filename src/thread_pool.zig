//! Lightweight thread pool for parallel-for workloads.
//! Workers sleep on Io.futex when idle. Main thread participates in work.
//! Atomic counter provides dynamic work distribution across threads.

const std = @import("std");
const builtin = @import("builtin");
const Io = std.Io;

/// Maximum number of worker threads (excludes main thread which also participates).
const max_workers: usize = 31;

/// Minimum iterations per thread to avoid dispatch overhead dominating.
const min_grain: usize = 4;

/// Cache line size for padding to prevent false sharing between hot atomics.
const cache_line: usize = 64;

/// Spin iterations before yielding the dispatcher while waiting for workers.
/// Keeps microsecond GEMV batches syscall-free without burning a full OS
/// timeslice when a worker is preempted.
const wait_spin_budget: u32 = 256;

/// One bounded backoff step: hint during the fast spin budget, then yield.
inline fn spinOrYield(spins: *u32) void {
    if (spins.* < wait_spin_budget) {
        spins.* += 1;
        std.atomic.spinLoopHint();
    } else if (comptime builtin.target.os.tag != .freestanding) {
        std.Thread.yield() catch {};
    } else {
        std.atomic.spinLoopHint();
    }
}

/// Futex-based thread pool for parallel GEMV and other data-parallel ops.
pub const ThreadPool = struct {
    workers: [max_workers]Worker = undefined,
    n_workers: usize = 0,

    /// Io context for futex operations. Set during spawn().
    io: Io = undefined,

    /// Logical CPU each worker pins itself to, indexed by worker id. Only the
    /// first `n_core_ids` entries are set; a worker past that stays unpinned.
    /// Set by `setAffinity` before `spawn`.
    core_ids: [max_workers]u32 = undefined,
    n_core_ids: usize = 0,

    // ── Shared task descriptor ──────────────────────────────────
    // Written by dispatch(), read by workers. Protected by generation counter.
    task_func: ?*const fn (*anyopaque, usize, usize) void = null,
    task_ctx: ?*anyopaque = null,
    task_total: usize = 0,
    task_grain: usize = 1,

    // Isolate task_counter on its own cache line. Zig reorders non-extern
    // struct fields by alignment, so raw `[cache_line]u8` padding fields do
    // not stay adjacent to task_counter. An aligned 64-byte extern struct
    // prevents read-only task descriptor fields and generation/active from
    // sharing task_counter's cache line during fetchAdd invalidations.
    task_counter: PaddedCounter align(cache_line) = .{},

    // ── Synchronization ─────────────────────────────────────────
    /// Incremented each time new work is posted. Workers compare against
    /// their local copy to detect new work (avoids spurious wakes).
    generation: std.atomic.Value(u32) = .init(0),
    /// Number of workers still processing. Dispatcher waits until 0.
    active: std.atomic.Value(u32) = .init(0),
    shutdown: std.atomic.Value(bool) = .init(false),

    const PaddedCounter = extern struct {
        value: std.atomic.Value(usize) = .init(0),
        _pad: [cache_line - @sizeOf(std.atomic.Value(usize))]u8 = undefined,
    };

    const Worker = struct {
        thread: std.Thread,
    };

    /// Create a thread pool descriptor with `n` worker threads.
    /// Does NOT spawn threads, call `spawn()` after the pool is at its
    /// final memory location (e.g. embedded in a struct, not a stack local
    /// that will be returned by value).
    pub fn init(n: usize) ThreadPool {
        return .{ .n_workers = @min(n, max_workers) };
    }

    /// Pin worker `i` to `core_ids[i]`. Must be called before `spawn`.
    ///
    /// `core_ids` should hold one logical CPU per physical core
    /// (`backend.physicalCoreIds`): memory-bandwidth-bound kernels gain nothing
    /// from SMT siblings, which only contend for a core's load ports, and the
    /// spin-wait in `parallelFor` degrades badly when workers share a core.
    /// Ids past `n_workers` are ignored; extra workers run unpinned.
    ///
    /// No-op off Linux. macOS exposes no thread-to-core binding (its affinity
    /// API is an advisory hint and does nothing on Apple Silicon).
    pub fn setAffinity(self: *ThreadPool, core_ids: []const u32) void {
        if (comptime builtin.target.os.tag != .linux) return;
        const n = @min(core_ids.len, max_workers);
        @memcpy(self.core_ids[0..n], core_ids[0..n]);
        self.n_core_ids = n;
    }

    /// Bind the calling thread to one logical CPU. Failure is ignored: an
    /// unpinned worker is slower under SMT contention, never incorrect.
    fn pinSelf(cpu: u32) void {
        if (comptime builtin.target.os.tag != .linux) return;
        const linux = std.os.linux;
        // CPU_SETSIZE is the mask size in bytes, not in words: the bit capacity
        // is @bitSizeOf(cpu_set_t) (1024 on every word size). Multiplying by
        // @bitSizeOf(usize) overshoots 8x and indexes the mask out of bounds.
        if (cpu >= @bitSizeOf(linux.cpu_set_t)) return;
        var set: linux.cpu_set_t = @splat(0);
        set[cpu / @bitSizeOf(usize)] = @as(usize, 1) << @intCast(cpu % @bitSizeOf(usize));
        linux.sched_setaffinity(0, &set) catch {};
    }

    /// Spawn worker threads. Must be called exactly once, after the pool is
    /// at its final memory location. Workers capture `self` by pointer.
    pub fn spawn(self: *ThreadPool, io: Io) void {
        self.io = io;
        for (0..self.n_workers) |i| {
            self.workers[i] = .{
                .thread = std.Thread.spawn(.{}, workerLoop, .{ self, i }) catch |err| {
                    std.log.warn("ThreadPool: failed to spawn worker {d}: {t}", .{ i, err });
                    self.n_workers = i;
                    return;
                },
            };
        }
    }

    /// Shut down all worker threads.
    ///
    /// `shutdown` is published before waiting for `active == 0` so a racing
    /// `parallelFor` either completes its batch (workers still fetchSub) or
    /// sees the flag and runs inline instead of waking threads that `join`
    /// is about to reap.
    ///
    /// The store and the two `parallelFor` shutdown reads are sequentially
    /// consistent, as is the claim CAS on `active`. On a weaker ordering the
    /// store can sit in the store buffer while the claimer reads the pre-shutdown
    /// value, and the claim then outlives every worker: no one left to fetchSub
    /// and `parallelFor` spins on `active` forever.
    pub fn deinit(self: *ThreadPool) void {
        self.shutdown.store(true, .seq_cst);
        var spins: u32 = 0;
        while (self.active.load(.seq_cst) != 0) {
            spinOrYield(&spins);
        }
        _ = self.generation.fetchAdd(1, .release);
        self.io.futexWake(u32, &self.generation.raw, @intCast(self.n_workers));
        for (0..self.n_workers) |i| {
            self.workers[i].thread.join();
        }
        self.n_workers = 0;
    }

    /// Execute `func(ctx, start, end)` over the range [0, total) in parallel.
    /// Splits work into chunks of `max(grain, min_grain)` items. Main thread participates.
    /// Blocks until all work is complete.
    pub fn parallelFor(
        self: *ThreadPool,
        total: usize,
        grain: usize,
        ctx: *anyopaque,
        func: *const fn (*anyopaque, usize, usize) void,
    ) void {
        self.parallelForImpl(total, @max(grain, min_grain), ctx, func);
    }

    /// Execute `func(ctx, start, end)` over the range [0, total) in parallel
    /// without clamping `grain` up to `min_grain`. Intended for small work
    /// counts (e.g. attention heads) where per-item cost justifies dispatch.
    /// Main thread participates. Blocks until all work is complete.
    pub fn parallelForExact(
        self: *ThreadPool,
        total: usize,
        grain: usize,
        ctx: *anyopaque,
        func: *const fn (*anyopaque, usize, usize) void,
    ) void {
        self.parallelForImpl(total, @max(grain, 1), ctx, func);
    }

    fn parallelForImpl(
        self: *ThreadPool,
        total: usize,
        effective_grain: usize,
        ctx: *anyopaque,
        func: *const fn (*anyopaque, usize, usize) void,
    ) void {
        if (total == 0) return;

        // If work is too small for parallelism, run inline
        if (self.n_workers == 0 or total <= effective_grain or self.shutdown.load(.seq_cst)) {
            func(ctx, 0, total);
            return;
        }

        // Atomically claim the pool: active 0 -> n_workers.
        // CAS eliminates the TOCTOU in a load-then-store guard: if two callers
        // race, only one succeeds; the other falls back to inline execution.
        if (self.active.cmpxchgStrong(0, @intCast(self.n_workers), .seq_cst, .monotonic)) |still_active| {
            std.log.err("ThreadPool: concurrent parallelFor detected (active={d}), running inline", .{still_active});
            func(ctx, 0, total);
            return;
        }

        // deinit() may have set shutdown after the check above and be waiting
        // on active == 0. Drop the claim and run inline so join can proceed.
        if (self.shutdown.load(.seq_cst)) {
            self.active.store(0, .release);
            func(ctx, 0, total);
            return;
        }

        // Post task (published to workers by generation.fetchAdd release below)
        self.task_func = func;
        self.task_ctx = ctx;
        self.task_total = total;
        self.task_grain = effective_grain;
        self.task_counter.value.store(0, .release);

        // Wake workers by bumping generation
        _ = self.generation.fetchAdd(1, .release);
        self.io.futexWake(u32, &self.generation.raw, @intCast(self.n_workers));

        // Main thread participates
        self.doWork();

        // Spin briefly for microsecond GEMV chunks, then yield so a preempted
        // worker does not burn the dispatcher core for a full OS timeslice.
        // Bounded: every worker sees the new generation and decrements active
        // via fetchSub after doWork, so active reaches 0 once all finish.
        var spins: u32 = 0;
        while (self.active.load(.acquire) != 0) {
            spinOrYield(&spins);
        }
    }

    /// Grab and execute chunks until none remain.
    fn doWork(self: *ThreadPool) void {
        const func = self.task_func orelse return;
        const ctx = self.task_ctx orelse return;
        const total = self.task_total;
        const grain = self.task_grain;

        // Bounded by total/grain claims: each iteration claims a non-empty
        // grain until a claim lands at/past total, so the loop terminates.
        var start: usize = 0;
        while (start < total) {
            start = self.task_counter.value.fetchAdd(grain, .monotonic);
            if (start >= total) break;
            const end = @min(start + grain, total);
            func(ctx, start, end);
        }
    }

    /// Worker thread main loop. Sleeps on generation futex, wakes to do work.
    fn workerLoop(pool: *ThreadPool, worker_id: usize) void {
        if (worker_id < pool.n_core_ids) pinSelf(pool.core_ids[worker_id]);

        // Start at 0 to ensure workers wake on the first generation bump (0→1).
        var local_gen: u32 = 0;

        while (true) {
            // Sleep until generation advances past our local copy
            pool.io.futexWaitUncancelable(u32, &pool.generation.raw, local_gen);

            const new_gen = pool.generation.load(.acquire);
            if (new_gen != local_gen) {
                local_gen = new_gen;
                // Drain a posted batch even if deinit() already set shutdown.
                // parallelFor claims `active` for each worker and waits for
                // fetchSub; returning here without it deadlocks both.
                if (pool.active.load(.acquire) != 0) {
                    pool.doWork();
                    _ = pool.active.fetchSub(1, .release);
                }
            }

            if (pool.shutdown.load(.seq_cst) and pool.active.load(.seq_cst) == 0) return;
        }
    }
};

// ── Tests ────────────────────────────────────────────────────

/// Test context for parallelFor: atomically accumulates a sum of indices.
const SumContext = struct {
    result: std.atomic.Value(usize),

    fn callback(ctx_ptr: *anyopaque, start: usize, end: usize) void {
        const self: *SumContext = @ptrCast(@alignCast(ctx_ptr));
        var local_sum: usize = 0;
        for (start..end) |i| {
            local_sum += i;
        }
        _ = self.result.fetchAdd(local_sum, .acq_rel);
    }
};

test "parallelFor basic" {
    var threaded = Io.Threaded.init(std.testing.allocator, .{});
    defer threaded.deinit();

    var pool = ThreadPool.init(4);
    pool.spawn(threaded.io());
    defer pool.deinit();

    var ctx = SumContext{ .result = .init(0) };
    const n: usize = 1000;
    pool.parallelFor(n, 16, @ptrCast(&ctx), SumContext.callback);

    // Sum of 0..999 = 999 * 1000 / 2 = 499500
    const expected: usize = (n - 1) * n / 2;
    try std.testing.expectEqual(expected, ctx.result.load(.acquire));
}

test "parallelFor single element" {
    var threaded = Io.Threaded.init(std.testing.allocator, .{});
    defer threaded.deinit();

    var pool = ThreadPool.init(4);
    pool.spawn(threaded.io());
    defer pool.deinit();

    var ctx = SumContext{ .result = .init(0) };
    pool.parallelFor(1, 1, @ptrCast(&ctx), SumContext.callback);

    // Only index 0, so sum = 0
    try std.testing.expectEqual(@as(usize, 0), ctx.result.load(.acquire));
}

test "parallelFor zero elements" {
    var threaded = Io.Threaded.init(std.testing.allocator, .{});
    defer threaded.deinit();

    var pool = ThreadPool.init(4);
    pool.spawn(threaded.io());
    defer pool.deinit();

    var ctx = SumContext{ .result = .init(42) };
    pool.parallelFor(0, 1, @ptrCast(&ctx), SumContext.callback);

    // No work done, result should remain at initial value
    try std.testing.expectEqual(@as(usize, 42), ctx.result.load(.acquire));
}

test "init and deinit without work" {
    var threaded = Io.Threaded.init(std.testing.allocator, .{});
    defer threaded.deinit();

    var pool = ThreadPool.init(4);
    pool.spawn(threaded.io());

    // Verify workers were spawned
    try std.testing.expect(pool.n_workers > 0);
    try std.testing.expect(pool.n_workers <= max_workers);

    pool.deinit();

    // After deinit, n_workers should be 0
    try std.testing.expectEqual(@as(usize, 0), pool.n_workers);
}

/// Parallel work that publishes `started` before finishing, so a racing
/// `deinit` can overlap the batch.
const OverlapContext = struct {
    started: std.atomic.Value(bool) = .init(false),
    result: std.atomic.Value(usize),

    fn callback(ctx_ptr: *anyopaque, start: usize, end: usize) void {
        const self: *OverlapContext = @ptrCast(@alignCast(ctx_ptr));
        self.started.store(true, .release);
        const ts = std.posix.timespec{ .sec = 0, .nsec = 20 * std.time.ns_per_ms };
        _ = std.posix.system.nanosleep(&ts, null);
        var local_sum: usize = 0;
        for (start..end) |i| {
            local_sum += i;
        }
        _ = self.result.fetchAdd(local_sum, .acq_rel);
    }
};

test "deinit waits for in-flight parallelFor" {
    var threaded = Io.Threaded.init(std.testing.allocator, .{});
    defer threaded.deinit();

    var pool = ThreadPool.init(2);
    pool.spawn(threaded.io());

    var ctx = OverlapContext{ .result = .init(0) };
    const n: usize = 64;

    const Dispatch = struct {
        fn run(p: *ThreadPool, c: *OverlapContext, total: usize) void {
            p.parallelFor(total, 8, @ptrCast(c), OverlapContext.callback);
        }
    };
    const t = try std.Thread.spawn(.{}, Dispatch.run, .{ &pool, &ctx, n });
    while (!ctx.started.load(.acquire)) {
        std.atomic.spinLoopHint();
    }
    pool.deinit();
    t.join();

    const expected: usize = (n - 1) * n / 2;
    try std.testing.expectEqual(expected, ctx.result.load(.acquire));
}

test "fuzz: ThreadPool parallelFor" {
    try std.testing.fuzz({}, struct {
        fn f(_: void, smith: *std.testing.Smith) !void {
            var raw: [4]u8 = undefined;
            smith.bytesWithHash(&raw, 0);

            // Vary total and grain size with random inputs.
            const total: usize = @as(usize, raw[0]) * 4 + 1; // 1..1021
            const grain: usize = @as(usize, raw[1] % 32) + 1; // 1..32
            const n_threads: usize = @as(usize, raw[2] % 4) + 1; // 1..4

            var threaded = Io.Threaded.init(std.testing.allocator, .{});
            defer threaded.deinit();

            var pool = ThreadPool.init(n_threads);
            pool.spawn(threaded.io());
            defer pool.deinit();

            var ctx = SumContext{ .result = .init(0) };
            pool.parallelFor(total, grain, @ptrCast(&ctx), SumContext.callback);

            // Invariant: sum(0..total-1) must be exact regardless of grain/thread count.
            const expected: usize = (total - 1) * total / 2;
            try std.testing.expectEqual(expected, ctx.result.load(.acquire));
        }
    }.f, .{});
}

/// Banded-output context: writes out[i] from i alone (no cross-band
/// state), counts hits per index, and records which threads ran callbacks
/// so a run that secretly stayed on one thread cannot pass.
const BandedContext = struct {
    out: []f32,
    hits: []std.atomic.Value(u32),
    calls: std.atomic.Value(usize) = .init(0),
    tid0: std.atomic.Value(u64) = .init(0),
    tid1: std.atomic.Value(u64) = .init(0),

    fn expected(i: usize) f32 {
        return @as(f32, @floatFromInt(i * 7 + 1)) * 0.25;
    }

    fn reset_batch(self: *BandedContext) void {
        // Thread ids accumulate across batches: the first batch can be
        // drained by the calling thread before cold workers wake, so the
        // multi-thread assertion runs once after every batch (workers are
        // hot by then) instead of per batch.
        self.calls.store(0, .release);
    }

    fn callback(ctx_ptr: *anyopaque, start: usize, end: usize) void {
        const self: *BandedContext = @ptrCast(@alignCast(ctx_ptr));
        _ = self.calls.fetchAdd(1, .acq_rel);
        const tid = std.Thread.getCurrentId();
        // Record up to two distinct callback threads, retrying weak CAS.
        var tries: usize = 0;
        while (tries < 16) : (tries += 1) {
            const first = self.tid0.load(.acquire);
            if (first == tid or self.tid1.load(.acquire) == tid) break;
            if (first == 0) {
                if (self.tid0.cmpxchgWeak(0, tid, .acq_rel, .acquire) == null) break;
            } else if (self.tid1.load(.acquire) == 0) {
                if (self.tid1.cmpxchgWeak(0, tid, .acq_rel, .acquire) == null) break;
            } else break;
        }
        // Small fixed work per chunk so workers wake and claim bands
        // before the calling thread drains the range alone.
        for (0..4000) |_| std.atomic.spinLoopHint();
        for (start..end) |i| {
            self.out[i] = expected(i);
            _ = self.hits[i].fetchAdd(1, .acq_rel);
        }
    }
};

test "parallelFor banded output equals one-thread output, every index once, over repeated batches" {
    const allocator = std.testing.allocator;
    var threaded = Io.Threaded.init(allocator, .{});
    defer threaded.deinit();

    var pool = ThreadPool.init(4);
    pool.spawn(threaded.io());
    defer pool.deinit();
    try std.testing.expect(pool.n_workers >= 2);

    const total: usize = 257; // odd, not a multiple of the grain
    const hits = try allocator.alloc(std.atomic.Value(u32), total);
    defer allocator.free(hits);
    for (0..total) |i| hits[i] = .init(0);
    const out = try allocator.alloc(f32, total);
    defer allocator.free(out);

    var ctx = BandedContext{ .out = out, .hits = hits };
    // Warm-up batch: wakes the workers so later batches start hot.
    pool.parallelFor(total, 4, @ptrCast(&ctx), BandedContext.callback);
    for (0..total) |i| hits[i].store(0, .release);
    ctx.reset_batch();
    const batches: usize = 4;
    for (0..batches) |batch| {
        // Pre-fill with noise so an unwritten row cannot pass by accident.
        for (0..total) |i| out[i] = 999.0 + @as(f32, @floatFromInt(batch));
        ctx.reset_batch();
        pool.parallelFor(total, 4, @ptrCast(&ctx), BandedContext.callback);

        // More than one band per batch.
        try std.testing.expect(ctx.calls.load(.acquire) > 1);

        for (0..total) |i| {
            try std.testing.expectEqual(BandedContext.expected(i), out[i]);
        }
        // Every index ran exactly batch+1 times across all batches: no
        // job skipped, none run twice (including a worker still reading
        // the previous batch fields).
        for (0..total) |i| {
            try std.testing.expectEqual(@as(u32, @intCast(batch + 1)), hits[i].load(.acquire));
        }
    }
    // At least two distinct threads ran callbacks across the batches:
    // fails if the banded path ever fell back to the calling thread alone.
    try std.testing.expect(ctx.tid1.load(.acquire) != 0);
}

test "ThreadPool isolates task_counter on its own cache line" {
    const counter_off = @offsetOf(ThreadPool, "task_counter");
    try std.testing.expectEqual(@as(usize, 0), counter_off % cache_line);
    try std.testing.expectEqual(cache_line, @sizeOf(ThreadPool.PaddedCounter));
    const counter_line = counter_off / cache_line;
    const neighbors = [_][]const u8{
        "task_func",
        "task_ctx",
        "task_total",
        "task_grain",
        "generation",
        "active",
        "shutdown",
    };
    inline for (neighbors) |field| {
        try std.testing.expect(@offsetOf(ThreadPool, field) / cache_line != counter_line);
    }
}

test "parallelForExact dispatches below min_grain" {
    const allocator = std.testing.allocator;
    var threaded = Io.Threaded.init(allocator, .{});
    defer threaded.deinit();

    var pool = ThreadPool.init(4);
    pool.spawn(threaded.io());
    defer pool.deinit();
    try std.testing.expect(pool.n_workers >= 2);

    const total: usize = 4;
    const hits = try allocator.alloc(std.atomic.Value(u32), total);
    defer allocator.free(hits);
    for (0..total) |i| hits[i] = .init(0);
    const out = try allocator.alloc(f32, total);
    defer allocator.free(out);

    var ctx = BandedContext{ .out = out, .hits = hits };
    pool.parallelForExact(total, 1, @ptrCast(&ctx), BandedContext.callback);
    for (0..total) |i| {
        try std.testing.expectEqual(BandedContext.expected(i), out[i]);
        try std.testing.expectEqual(@as(u32, 1), hits[i].load(.acquire));
    }
    try std.testing.expectEqual(total, ctx.calls.load(.acquire));
}
