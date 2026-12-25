//! Continuous batching scheduler for multi-tenant LLM serving.
//!
//! Implements vLLM-style iteration-level continuous batching: maintains a waiting
//! queue and running list, processes one decode step across all active requests,
//! ejects finished/cancelled requests, and fills batch from waiting queue (cache-aware priority).

const std = @import("std");
const Io = std.Io;
const Mutex = Io.Mutex;
const sim_clock = @import("../sim_clock.zig");

/// Monotonic millisecond clock (injectable via sim_clock for deterministic
/// tests). All scheduler interval math, request timeouts, priority aging,
/// and TTFT stamps use this, so NTP steps cannot spuriously time out running
/// requests or invert queue priority.
fn milliTimestamp() i64 {
    return sim_clock.monoMilli();
}

const Model = @import("../models/model.zig").Model;
const Allocator = std.mem.Allocator;
const RadixTree = @import("../kvcache/manager.zig").RadixTree;
const Metrics = @import("metrics.zig").Metrics;
const TieredKvCache = @import("../kvcache/tiered.zig").TieredKvCache;
const Prefetcher = @import("../kvcache/prefetch.zig").Prefetcher;
const math_ops = @import("../ops/math.zig");
const sampler_stack = @import("../ops/sampler_stack.zig");
const SamplingParams = @import("json.zig").SamplingParams;

/// Scheduler loop poll interval (nanoseconds).
const scheduler_poll_ns: u64 = 1_000_000; // 1ms

/// Sleep via sim_clock so virtual time advances under a clock override.
fn sleepNs(ns: u64) void {
    sim_clock.sleepNs(ns);
}

/// Cache-aware priority coefficient (α in the priority formula).
/// Higher values give more weight to cached prefix length.
const cache_priority_alpha: f64 = 0.5;

/// Milliseconds per second, converts alpha from per-second to per-millisecond units.
const ms_per_second: f64 = 1000.0;

/// Maximum number of requests allowed in the waiting queue.
/// Prevents unbounded memory growth under sustained load.
const max_waiting_queue_size: usize = 1024;

/// Requests that may sit in `running` at the same time when the model has
/// only one KV sequence.
///
/// Two interleaved requests on one cache both prefill from position 0 into
/// the same physical slots, so each silently corrupts the other's attention
/// state and output. A model that reports more than one slot
/// (`Model.kvSlotCount`) gives each running request its own sequence and
/// lifts this; one that does not keeps running them one at a time.
pub const max_running_requests_single_sequence: usize = 1;

/// Concurrently running requests this model can serve: one per KV sequence,
/// never more than the configured batch size.
pub fn admissionLimit(model: *Model, max_batch_size: usize) usize {
    const slots: usize = @max(1, model.kvSlotCount());
    if (slots <= 1) return @min(max_batch_size, max_running_requests_single_sequence);
    return @min(max_batch_size, @min(slots, kv_slot_bits));
}

/// Slots the in-use bitmask can track.
const kv_slot_bits: usize = 64;

/// Lowest free KV sequence in `mask`, or null when all are taken.
fn firstFreeSlot(mask: u64, slots: usize) ?u32 {
    const i = @ctz(~mask);
    return if (i < @min(slots, kv_slot_bits)) i else null;
}

/// Initial token output buffer capacity per request.
/// Must be >= server's gen_ids_buf_size (4096) + cancellation margin.
/// Handler threads read tokens.items without locking, if append causes
/// reallocation, those reads hit freed memory. appendToken uses
/// appendAssumeCapacity to enforce this: if capacity is exhausted, the
/// request is cancelled instead of reallocating.
const initial_token_capacity: usize = 4096 + 8;

/// Maximum prefill tokens processed per scheduler step per request.
/// Limits prefill blocking so decode requests get timely service.
const prefill_chunk_size: u32 = 32;

/// Logit-bias slot count, derived from SamplingParams so the scheduler
/// buffer cannot drift from JSON parse capacity.
const max_scheduler_logit_bias: usize = @as(SamplingParams, .{}).logit_bias_ids.len;

/// Pick next token from the last forward()'s logits using request sampling.
/// Matches the direct generate path: temperature == 0 keeps forward()'s greedy
/// argmax unless penalties / logit bias mutate logits (then re-argmax). Falls
/// back to `greedy` when logits are empty.
fn sampleNextToken(req: *Request, model: *Model, greedy: u32) u32 {
    const logits = model.getLogits();
    if (logits.len == 0) return greedy;

    const gen_tokens = req.tokens.items;
    req.sampler.apply(logits, .{
        .tokens = gen_tokens,
        .repetition_penalty = req.repetition_penalty,
        .dry_multiplier = req.dry_multiplier,
        .dry_allowed_length = req.dry_allowed_length,
        .frequency_penalty = req.frequency_penalty,
        .presence_penalty = req.presence_penalty,
        .min_p = req.min_p,
        .xtc_probability = req.xtc_probability,
        .xtc_threshold = req.xtc_threshold,
        .logit_bias_ids = req.logit_bias_ids[0..],
        .logit_bias_vals = req.logit_bias_vals[0..],
        .logit_bias_count = req.logit_bias_count,
        .temperature = req.temperature,
        .rng = if (req.xtc_probability > 0) req.prng.random() else null,
    });
    const mutated = req.sampler.len > 0;

    if (req.temperature == 0) {
        return if (mutated) math_ops.argmax(logits) else greedy;
    }
    if (req.mirostat >= 2) {
        return math_ops.sampleMirostat(logits, req.mirostat_tau, req.mirostat_eta, &req.mirostat_mu, req.temperature, req.prng.random());
    }
    // min_p and xtc are applied here, not through `req.sampler`:
    // `rebuildSampler` does not register them, so this is their only
    // application on this path.
    if (req.min_p > 0) math_ops.applyMinP(logits, req.min_p);
    if (req.xtc_probability > 0) math_ops.applyXtc(logits, req.xtc_probability, req.xtc_threshold, req.prng.random());
    return math_ops.sampleToken(logits, req.temperature, req.top_k, req.top_p, req.prng.random());
}

/// Per-request state for continuous batching.
pub const Request = struct {
    id: u64,
    /// KV sequence this request owns while it is running. Assigned on
    /// admission and released when it leaves `running`, so no two
    /// concurrent requests ever write the same cache.
    kv_slot: u32 = 0,
    tokens: std.ArrayList(u32),
    last_token_id: u32,
    is_finished: std.atomic.Value(bool),
    is_cancelled: std.atomic.Value(bool),
    /// True when `is_cancelled` was set by the scheduler timeout path.
    /// Lets HTTP handlers avoid counting timeouts as `requests_failed`
    /// (which would poison `/ready` error-rate degradation).
    is_timed_out: std.atomic.Value(bool) = .init(false),
    visible_len: std.atomic.Value(u32),
    /// Tokens the HTTP handler has already streamed to the client. Written
    /// only by the handler thread (never the scheduler), so chunked delivery
    /// can resume from here without a handler-local counter duplicated per
    /// streaming route. Guard means nothing; the handler owns it.
    streamed_len: std.atomic.Value(u32) = .init(0),
    /// Set by the scheduler when the request is removed from its queues.
    /// The HTTP handler must wait on this before freeing the Request to
    /// prevent use-after-free when the scheduler is still iterating.
    scheduler_done: std.atomic.Value(bool) = .init(false),
    enqueued_at: i64,
    prompt_tokens: u32,
    cached_prefix_len: u32 = 0,
    prompt_tokens_slice: []const u32 = &[_]u32{},
    block_table: []u32 = &[_]u32{}, // Physical block IDs for cache-aware scheduling and prefetching
    /// Current position in prompt prefill. When < prompt_tokens, the scheduler
    /// feeds prompt tokens to the model. When == prompt_tokens, decode begins.
    prefill_pos: u32 = 0,
    /// Timestamp (milliTimestamp, monotonic) when prefill completed and
    /// decode began. Zero until prefill finishes. Used by the server to
    /// record TTFT metrics (paired with `enqueued_at`, same clock).
    prefill_done_at: i64 = 0,
    /// KV cache position for this request (for multi-request interleaving).
    kv_position: usize = 0,
    allocator: Allocator,

    /// Per-request sampling (set by the HTTP handler after enqueue).
    /// Defaults match greedy decoding so tests/enqueue alone stay correct.
    temperature: f32 = 0,
    top_k: u32 = 0,
    top_p: f32 = 1.0,
    min_p: f32 = 0,
    frequency_penalty: f32 = 0,
    presence_penalty: f32 = 0,
    repetition_penalty: f32 = 1.0,
    dry_multiplier: f32 = 0,
    dry_allowed_length: u32 = 2,
    xtc_probability: f32 = 0,
    xtc_threshold: f32 = 0.1,
    mirostat: u32 = 0,
    mirostat_tau: f32 = 5.0,
    mirostat_eta: f32 = 0.1,
    /// Mirostat running estimate; reset when sampling is configured.
    mirostat_mu: f32 = 10.0,
    logit_bias_ids: [max_scheduler_logit_bias]u32 = @splat(0),
    logit_bias_vals: [max_scheduler_logit_bias]f32 = @splat(0),
    logit_bias_count: u32 = 0,
    /// Sampling stream. A fixed placeholder until the handler publishes the
    /// request's sampling params: `id` is handed out in connection-accept
    /// order, so seeding from it would make a run's tokens depend on host
    /// scheduling and no seed would replay them. Defined (not `undefined`) so a
    /// request that samples before configuration draws from a known stream.
    prng: std.Random.DefaultPrng = std.Random.DefaultPrng.init(0),
    /// False until the handler finishes writing sampling fields. Scheduler
    /// must not admit the request while this is false (avoids racing
    /// temperature/top_p/prng with sampleNextToken).
    sampling_ready: std.atomic.Value(bool) = .init(true),
    /// Logit interceptors for this request. Built by `rebuildSampler`.
    sampler: sampler_stack.Stack = .{},
    /// Borrowed vision embeddings for this request (null = text-only).
    /// Handler publishes these before `sampling_ready`; the scheduler copies
    /// them onto the model under `model_mutex` so handler threads never race
    /// `forward()` on `Model.image_embeddings`.
    image_embeddings: ?[]const f32 = null,
    n_visual_tokens: u32 = 0,
    image_pad_token_id: u32 = 0,
    /// Sequence counter bumped whenever tokens are appended or terminal flags
    /// change while the scheduler still owns the request.
    notify_seq: std.atomic.Value(u32) = .init(0),
    /// Count of handlers parked or about to park on `notify_seq`. Skips the
    /// `futexWake` syscall when no handler is waiting.
    notify_waiters: std.atomic.Value(u32) = .init(0),
    /// True once `notify` has fired after `is_finished` or `is_cancelled`
    /// was observed by the scheduler. Prevents a second `futexWake` on
    /// `notify_seq` when the next `step()` drains the request.
    /// Scheduler-thread only.
    terminal_notified: bool = false,
    /// True only while `finishAndNotifyTerminal` is executing `futexWake` on
    /// `notify_seq` after publishing `scheduler_done = true`. `waitDone` spins
    /// until clear so the handler cannot free `req` mid-`futexWake`.
    terminal_waking: std.atomic.Value(bool) = .init(false),

    /// Fill `sampler` from current sampling fields. Call after configuring
    /// temperature/bias/penalties, not on the token loop.
    ///
    /// The stack carries the logit-mutating processors. `min_p` and `xtc` are
    /// deliberately not registered: the mirostat branch in `sampleNextToken`
    /// is mutually exclusive with them there, and both are applied explicitly on
    /// the sampling branch, so a registered copy would mutate the logits twice
    /// and draw a second number from the request's PRNG. See `sampleNextToken`.
    pub fn rebuildSampler(self: *Request) void {
        self.sampler.dispose();
        if (self.logit_bias_count > 0) self.sampler.push(.bias);
        if (self.repetition_penalty != 1.0) self.sampler.push(.repeat);
        if (self.dry_multiplier > 0) self.sampler.push(.dry);
        if (self.frequency_penalty != 0 or self.presence_penalty != 0) self.sampler.push(.penalties);
    }

    /// Current notification sequence value to pass into `waitForChange`.
    pub fn notifySeq(self: *const Request) u32 {
        return self.notify_seq.load(.acquire);
    }

    /// Wake handlers waiting for a token or state change on this request.
    /// Must only be called while `scheduler_done` is false (before ownership
    /// transfers back to the handler), so `self` cannot be freed concurrently.
    pub fn notify(self: *Request, io: Io) void {
        _ = self.notify_seq.fetchAdd(1, .seq_cst);
        if (self.notify_waiters.load(.seq_cst) > 0) {
            io.futexWake(u32, &self.notify_seq.raw, std.math.maxInt(u32));
        }
    }

    /// Publish `scheduler_done = true` and wake handlers waiting on
    /// `notify_seq` at most once. Publishing `scheduler_done` before
    /// `futexWake` avoids waking handlers onto `done_gen`, while
    /// `terminal_waking` keeps `self` alive until `futexWake` returns.
    /// Scheduler-thread only.
    fn finishAndNotifyTerminal(self: *Request, io: Io) void {
        if (self.terminal_notified) {
            self.scheduler_done.store(true, .seq_cst);
            return;
        }
        self.terminal_notified = true;
        _ = self.notify_seq.fetchAdd(1, .seq_cst);
        if (self.notify_waiters.load(.seq_cst) > 0) {
            self.terminal_waking.store(true, .seq_cst);
            self.scheduler_done.store(true, .seq_cst);
            io.futexWake(u32, &self.notify_seq.raw, std.math.maxInt(u32));
            self.terminal_waking.store(false, .release);
        } else {
            self.scheduler_done.store(true, .seq_cst);
        }
    }

    /// Block until `notify_seq` advances past `seen_seq.*`, updating `seen_seq.*`.
    /// Under a `sim_clock` override, falls back to a 1ms virtual sleep.
    pub fn waitForChange(self: *Request, io: Io, seen_seq: *u32) void {
        if (sim_clock.isOverridden()) {
            sleepNs(scheduler_poll_ns);
            return;
        }
        const expected = seen_seq.*;
        _ = self.notify_waiters.fetchAdd(1, .seq_cst);
        defer _ = self.notify_waiters.fetchSub(1, .release);
        if (self.notify_seq.load(.seq_cst) == expected) {
            io.futexWaitUncancelable(u32, &self.notify_seq.raw, expected);
        }
        seen_seq.* = self.notify_seq.load(.acquire);
    }

    /// Append a token to the output sequence.
    /// If the token matches any EOG (end-of-generation) ID, sets is_finished
    /// without appending the token, EOG tokens are stop signals, not output.
    pub fn appendToken(self: *Request, token: u32, eog_ids: []const u32) void {
        for (eog_ids) |eog_id| {
            if (token == eog_id) {
                self.is_finished.store(true, .release);
                return;
            }
        }

        if (self.tokens.items.len >= self.tokens.capacity) {
            std.log.warn("req={d} token capacity exhausted ({d}), cancelling request", .{ self.id, self.tokens.capacity });
            self.is_cancelled.store(true, .release);
            return;
        }
        self.tokens.appendAssumeCapacity(token);
        self.last_token_id = token;
        self.visible_len.store(@intCast(self.tokens.items.len), .release);
    }

    /// Whole seconds since enqueue, truncated toward zero (log/display only).
    /// Timeout decisions must use `requestTimedOut` so a 120s limit cannot
    /// silently become 121s via this truncation.
    /// Both stamps come from the monotonic clock, but the clamp is kept as a
    /// cheap invariant guard against any future non-monotonic source.
    pub fn elapsedSeconds(self: *const Request, now: i64) u32 {
        if (now <= self.enqueued_at) return 0;
        const elapsed_ms: u64 = @intCast(now - self.enqueued_at);
        return std.math.cast(u32, elapsed_ms / 1000) orelse std.math.maxInt(u32);
    }

    /// Clean up allocated resources.
    /// Zeros the token buffer before free so generated IDs (derived from
    /// prompts / completions) do not linger in the allocator freelist.
    pub fn deinit(self: *Request) void {
        self.sampler.dispose();
        if (self.tokens.capacity > 0) {
            @memset(std.mem.sliceAsBytes(self.tokens.allocatedSlice()), 0);
        }
        self.tokens.deinit(self.allocator);
    }
};

/// True when `now` is strictly after the request's timeout deadline.
///
/// Compares monotonic milliseconds, not truncated seconds: `elapsedSeconds`
/// divides by 1000 toward zero, so `elapsed_s > timeout_sec` would not fire
/// until `timeout_sec + 1` whole seconds had passed (a 120s server limit
/// would allow 121s). Exclusive at the exact deadline (1000ms with a 1s
/// limit is not yet timed out; 1001ms is).
fn requestTimedOut(enqueued_at: i64, now: i64, timeout_sec: u32) bool {
    // `timeout_sec` is u32: `@as(i64, timeout_sec) * 1000` overflows i64 (panic
    // in safe modes, wrap in release) for timeouts above ~292 years of seconds,
    // which a config value can reach. Compare in seconds + remainder instead:
    // elapsed > timeout_sec*1000  <=>  elapsed_sec > timeout_sec, or equal
    // seconds with a nonzero millisecond remainder past the deadline.
    const elapsed_ms = now -% enqueued_at;
    if (elapsed_ms < 0) return false;
    const elapsed_sec = @divFloor(elapsed_ms, @as(i64, std.time.ms_per_s));
    const elapsed_ms_rem = @mod(elapsed_ms, @as(i64, std.time.ms_per_s));
    const timeout_sec_i64: i64 = timeout_sec;
    if (elapsed_sec != timeout_sec_i64) return elapsed_sec > timeout_sec_i64;
    return elapsed_ms_rem > 0;
}

/// Mark `req` cancelled when it has exceeded `timeout_sec` since enqueue.
/// Returns true if the request was newly timed out so the caller drains it and
/// publishes `scheduler_done` before waking the handler.
fn timeoutRequest(req: *Request, now: i64, timeout_sec: u32, metrics: *Metrics) bool {
    if (req.is_cancelled.load(.acquire)) return false;
    if (!requestTimedOut(req.enqueued_at, now, timeout_sec)) return false;
    const elapsed = req.elapsedSeconds(now);
    std.log.warn("req={d} timed out after {d}s (limit {d}s), cancelling", .{ req.id, elapsed, timeout_sec });
    req.is_timed_out.store(true, .release);
    req.is_cancelled.store(true, .release);
    metrics.recordTimeout();
    return true;
}

/// Prompt tokens still to prefill across the running set. Published as
/// `agave_input_tokens_in_flight` for load-aware routers: it is the work the
/// next decode steps still owe, so it drops before the requests do and a
/// router that reads only `agave_active_requests` overestimates load.
fn prefillTokensInFlight(self: *const RequestManager) u32 {
    var total: u64 = 0;
    for (self.running.items) |req| {
        if (req.is_cancelled.load(.acquire)) continue;
        if (req.prefill_pos >= req.prompt_tokens) continue;
        total += req.prompt_tokens - req.prefill_pos;
    }
    return std.math.cast(u32, total) orelse std.math.maxInt(u32);
}

/// The request Phase B advances this step: one already part-way through its
/// prefill when there is one, so a started prefill is never interleaved with
/// another (the model's single visual token index belongs to it), else the
/// first unprefilled request in `running` order.
fn prefillTarget(running: []const *Request) ?*Request {
    var first: ?*Request = null;
    for (running) |req| {
        if (req.is_cancelled.load(.acquire) or req.is_finished.load(.acquire)) continue;
        if (req.prefill_pos >= req.prompt_tokens) continue;
        if (req.prefill_pos > 0) return req;
        if (first == null) first = req;
    }
    return first;
}

/// Calculate cache-aware priority for a request.
/// SGLang-style cache-aware scheduling: longer cached prefixes get priority boost.
/// Formula: priority = α × cached_prefix_length − elapsed_ms
/// Higher priority = better (should be scheduled sooner).
fn requestPriority(req: *const Request, now: i64) i64 {
    const cache_factor: i64 = comptime @as(i64, @intFromFloat(cache_priority_alpha * ms_per_second));
    const cache_bonus: i64 = std.math.mul(i64, @as(i64, req.cached_prefix_len), cache_factor) catch std.math.maxInt(i64);
    const elapsed: i64 = now -% req.enqueued_at;
    return cache_bonus -% elapsed;
}

/// Total order for the waiting queue (ascending). Pop from the end admits first.
/// Equal priority ties break by id descending so lower id (earlier enqueue) is
/// admitted first, independent of swapRemove layout from cancellations.
fn waitingOrderLessThan(now: i64, a: *const Request, b: *const Request) bool {
    const pa = requestPriority(a, now);
    const pb = requestPriority(b, now);
    if (pa != pb) return pa < pb;
    return a.id > b.id;
}

/// Scheduler statistics for monitoring.
pub const SchedulerStats = struct {
    waiting_count: u32,
    running_count: u32,
    completed_total: u32,
    cancelled_total: u32,
};

/// Request manager with continuous batching scheduler.
/// Thread-safe: uses mutex to protect queue manipulation.
pub const RequestManager = struct {
    waiting: std.ArrayList(*Request),
    running: std.ArrayList(*Request),
    radix_tree: RadixTree,
    metrics: *Metrics,
    max_batch_size: usize,
    /// One bit per KV sequence currently owned by a running request or a
    /// direct-path generator (claimDirectSlot). Guarded by `mutex` with the
    /// rest of the queue state.
    kv_slots_in_use: u64 = 0,
    /// Sequence most recently handed back by a finished request or a direct
    /// claim, so it still holds that owner's KV. Null until the first release.
    /// Guarded by `mutex`. /v1/kv_cache export reads this one (SlotPick).
    last_released_slot: ?u32 = null,
    /// Direct-path generators waiting in claimDirectSlot. Admission pauses
    /// while it is nonzero, so a freed sequence goes to the waiter instead
    /// of the next queued request (on a single-sequence model it never would).
    direct_waiting: std.atomic.Value(u32) = .init(0),
    timeout_sec: u32,
    allocator: Allocator,
    mutex: Mutex,
    io: Io,
    /// Serializes model forward execution against direct-path requests.
    /// step() holds this across the Phase A/B forward loops; server.zig's
    /// grammar/json_mode fallback paths take the same mutex before touching
    /// the model. Without it, a handler thread and the scheduler thread call
    /// model.forward() concurrently and corrupt the shared KV cache.
    /// Lock order: server.mutex → model_mutex → manager mutex (never reversed).
    model_mutex: Mutex = .init,
    completed_total: u32 = 0,
    cancelled_total: u32 = 0,
    /// Token forwarded at position 0 of every request's KV sequence before its
    /// prompt, as the direct generation paths do. The tokenizer does not add
    /// it, and models like Gemma degrade without it. 0 means the model has none.
    bos_token_id: u32 = 0,
    /// Dirty flag: set when enqueue adds a new request, cleared after sort.
    /// Avoids re-sorting an already-sorted waiting queue every 1ms step.
    queue_dirty: bool = false,
    /// Set when step() admits or removes a running request (either order
    /// change is still one sort per drained batch, not one per token step).
    /// Cleared by the id sort in step(). Written and read only by the
    /// scheduler thread.
    running_dirty: bool = false,
    /// True when the last `step` ran a forward pass. Written and read only
    /// by the scheduler thread; runSchedulerLoop waits after idle steps only.
    ran_forward: bool = false,
    /// Generation counter bumped when work arrives, a direct slot is released,
    /// sampling becomes ready, or shutdown is requested.
    work_gen: std.atomic.Value(u32) = .init(0),
    /// Count of threads parked or about to park on `work_gen`.
    work_waiters: std.atomic.Value(u32) = .init(0),
    /// Generation counter bumped whenever a KV slot is released.
    slot_gen: std.atomic.Value(u32) = .init(0),
    /// Count of threads parked or about to park in `claimDirectSlot`.
    slot_waiters: std.atomic.Value(u32) = .init(0),
    /// Generation counter bumped after the scheduler sets `scheduler_done`.
    /// Handlers wait on this manager-owned word rather than `req` so `req` is
    /// never touched after ownership transfers back to the handler.
    done_gen: std.atomic.Value(u32) = .init(0),
    /// Count of handlers parked or about to park in `waitDone`.
    done_waiters: std.atomic.Value(u32) = .init(0),

    /// Optional tiered KV cache (from Plan 02).
    tiered_cache: ?*TieredKvCache = null,
    /// Optional prefetch worker (Plan 03).
    prefetcher: ?Prefetcher = null,

    /// Note: an SSM state prefix cache (xxHash(prompt) → serialized SSM
    /// snapshot, restored at prefill start) was removed as incorrect: the
    /// snapshot was captured after prompt + generated tokens while prefill
    /// always recomputed from position 0 anyway, so a hit restored stale
    /// state and then re-applied the same tokens on top, corrupting the
    /// recurrent state. Re-introducing it requires capturing the state at
    /// end-of-prefix and skipping recompute of exactly those tokens (which
    /// additionally needs RadixTree block sharing to feed attention).
    /// Initialize request manager.
    ///
    /// If tiered_cache is provided, Prefetcher is constructed but not started.
    /// The scheduler loop starts it after this RequestManager is at its final
    /// address (workers capture `*Prefetcher`; starting before return-by-value
    /// or move leaves a dangling pointer).
    pub fn init(allocator: Allocator, metrics: *Metrics, max_batch_size: usize, timeout_sec: u32, tiered_cache: ?*TieredKvCache, io: Io) !RequestManager {
        var waiting: std.ArrayList(*Request) = .empty;
        try waiting.ensureTotalCapacity(allocator, max_waiting_queue_size);
        errdefer waiting.deinit(allocator);

        var running: std.ArrayList(*Request) = .empty;
        try running.ensureTotalCapacity(allocator, max_batch_size);
        errdefer running.deinit(allocator);

        var radix_tree = try RadixTree.init(allocator);
        errdefer radix_tree.deinit();

        var mgr = RequestManager{
            .waiting = waiting,
            .running = running,
            .radix_tree = radix_tree,
            .metrics = metrics,
            .max_batch_size = max_batch_size,
            .timeout_sec = timeout_sec,
            .allocator = allocator,
            .mutex = .init,
            .io = io,
            .tiered_cache = tiered_cache,
            .prefetcher = null,
        };

        // Construct only, runSchedulerLoop starts the worker at the final address.
        if (tiered_cache) |cache| {
            mgr.prefetcher = Prefetcher.init(cache);
        }

        return mgr;
    }

    /// Clean up allocated resources, including any requests still in queues.
    pub fn deinit(self: *RequestManager) void {
        // Stop prefetcher before deinit (shutdown worker thread)
        if (self.prefetcher) |*prefetcher| {
            prefetcher.deinit();
        }

        // Free any requests still in queues (e.g. on shutdown with pending work)
        for (self.waiting.items) |req| {
            req.deinit();
            self.allocator.destroy(req);
        }
        for (self.running.items) |req| {
            req.deinit();
            self.allocator.destroy(req);
        }

        self.radix_tree.deinit();
        self.waiting.deinit(self.allocator);
        self.running.deinit(self.allocator);
    }

    /// Wake the scheduler loop if it is parked waiting for work or shutdown.
    fn wakeWork(self: *RequestManager) void {
        _ = self.work_gen.fetchAdd(1, .seq_cst);
        if (self.work_waiters.load(.seq_cst) > 0) {
            self.io.futexWake(u32, &self.work_gen.raw, 1);
        }
    }

    /// Wake the scheduler loop if it is parked waiting for work or shutdown.
    pub fn wake(self: *RequestManager) void {
        self.wakeWork();
    }

    /// Wake all direct-path callers parked in `claimDirectSlot`.
    fn wakeSlots(self: *RequestManager) void {
        _ = self.slot_gen.fetchAdd(1, .seq_cst);
        if (self.slot_waiters.load(.seq_cst) > 0) {
            self.io.futexWake(u32, &self.slot_gen.raw, std.math.maxInt(u32));
        }
    }

    /// Wake all handlers waiting for `scheduler_done`.
    fn wakeDone(self: *RequestManager) void {
        _ = self.done_gen.fetchAdd(1, .seq_cst);
        if (self.done_waiters.load(.seq_cst) > 0) {
            self.io.futexWake(u32, &self.done_gen.raw, std.math.maxInt(u32));
        }
    }

    /// Block until the scheduler removes `req` from its queues and sets
    /// `req.scheduler_done`. Uses the manager-owned `done_gen` futex word so
    /// `req` is never touched after ownership transfers to the handler.
    pub fn waitDone(self: *RequestManager, req: *const Request) void {
        while (!req.scheduler_done.load(.acquire)) {
            if (sim_clock.isOverridden()) {
                sleepNs(scheduler_poll_ns);
                continue;
            }
            const gen = self.done_gen.load(.seq_cst);
            _ = self.done_waiters.fetchAdd(1, .seq_cst);
            defer _ = self.done_waiters.fetchSub(1, .release);
            if (!req.scheduler_done.load(.seq_cst) and self.done_gen.load(.seq_cst) == gen) {
                self.io.futexWaitUncancelable(u32, &self.done_gen.raw, gen);
            }
        }
        while (req.terminal_waking.load(.acquire)) std.atomic.spinLoopHint();
    }

    /// Park while both queues are empty and shutdown has not been requested.
    /// When queues are non-empty but `step()` did not run a forward pass (for
    /// example, waiting on `sampling_ready` or a direct KV slot), waits with a
    /// 1ms timeout so timeouts progress while `wake()` still resumes immediately.
    fn waitForWork(self: *RequestManager, shutdown: *const std.atomic.Value(bool)) void {
        const gen = self.work_gen.load(.seq_cst);
        _ = self.work_waiters.fetchAdd(1, .seq_cst);
        defer _ = self.work_waiters.fetchSub(1, .release);

        if (shutdown.load(.seq_cst)) return;
        const idle = blk: {
            self.mutex.lockUncancelable(self.io);
            defer self.mutex.unlock(self.io);
            break :blk self.waiting.items.len == 0 and self.running.items.len == 0;
        };
        if (shutdown.load(.seq_cst)) return;
        if (self.work_gen.load(.seq_cst) != gen) return;

        if (idle) {
            self.io.futexWaitUncancelable(u32, &self.work_gen.raw, gen);
        } else {
            self.io.futexWaitTimeout(
                u32,
                &self.work_gen.raw,
                gen,
                .{ .duration = .{ .raw = .fromNanoseconds(scheduler_poll_ns), .clock = .awake } },
            ) catch return;
        }
    }

    /// Enqueue a new request into the waiting queue.
    /// Returns pointer to the request (caller keeps reference for polling).
    /// Queries RadixTree for cached prefix match before allocating new blocks.
    /// Returns error.Overflow if the waiting queue is full.
    ///
    /// `request_id` is the HTTP correlation ID (`log_request_id`). Scheduler
    /// logs use `req={d}` with this value so an operator can grep one ID from
    /// the access log through prefill/decode failures.
    pub fn enqueue(self: *RequestManager, prompt_tokens_slice: []const u32, request_id: u64) !*Request {
        const req = try self.allocator.create(Request);
        errdefer self.allocator.destroy(req);

        const now = milliTimestamp();
        const id = request_id;

        {
            // Lock mutex for both RadixTree access and queue append (atomic check-and-insert)
            self.mutex.lockUncancelable(self.io);
            defer self.mutex.unlock(self.io);

            if (self.waiting.items.len >= max_waiting_queue_size) {
                return error.Overflow;
            }

            // Query RadixTree for longest matching prefix (under mutex to prevent
            // concurrent insert from corrupting tree traversal)
            const prefix_match = self.radix_tree.matchPrefix(prompt_tokens_slice);

            // Record cache hit or miss in metrics
            if (prefix_match.matched > 0) {
                self.metrics.recordCacheHit(@intCast(prefix_match.matched), @intCast(prompt_tokens_slice.len));
            } else {
                self.metrics.recordCacheMiss(@intCast(prompt_tokens_slice.len));
            }

            req.* = .{
                .id = id,
                .tokens = .empty,
                .last_token_id = 0,
                .is_finished = .init(false),
                .is_cancelled = .init(false),
                .visible_len = .init(0),
                .enqueued_at = now,
                .prompt_tokens = @intCast(prompt_tokens_slice.len),
                .cached_prefix_len = @intCast(prefix_match.matched),
                .prompt_tokens_slice = prompt_tokens_slice,
                .allocator = self.allocator,
                // Handler publishes sampling via configureSchedulerSampling before
                // the scheduler may admit this request, so the request id must not
                // seed the stream: it follows connection-accept order.
                .prng = std.Random.DefaultPrng.init(0),
                .sampling_ready = .init(false),
            };

            try req.tokens.ensureTotalCapacity(self.allocator, initial_token_capacity);
            errdefer req.tokens.deinit(self.allocator);

            try self.waiting.append(self.allocator, req);
            self.queue_dirty = true;
        }
        // Do not wake here: sampling_ready is still false, so the scheduler
        // cannot admit this request yet. Callers wake via wake() once sampling
        // is published (configureSchedulerSampling).
        return req;
    }

    /// Hand a finished request's KV sequence back. Caller holds `mutex` and
    /// must call `wakeSlots()` after unlocking.
    /// Idempotent: a request that never got one owns slot 0, which the
    /// single-sequence path also uses, and clearing a clear bit is a no-op.
    fn releaseKvSlot(self: *RequestManager, req: *Request) void {
        if (req.kv_slot >= kv_slot_bits) return;
        self.kv_slots_in_use &= ~(@as(u64, 1) << @intCast(req.kv_slot));
        self.last_released_slot = req.kv_slot;
    }

    /// Which sequence a direct claim takes.
    pub const SlotPick = enum {
        /// Any free sequence (the lowest). For callers that overwrite it.
        lowest_free,
        /// The most recently released sequence, waiting while it is in use,
        /// for callers that read the KV its last owner left. Before any
        /// release every sequence is fresh, so this takes the lowest free.
        last_released,
    };

    /// Claim a KV sequence for a direct-path generator (server.zig's
    /// grammar and json_mode paths, System One, /v1/kv_cache) so it never
    /// touches a sequence a running request owns. Waits while no sequence
    /// `pick` accepts is free: on a single-sequence model that lasts until
    /// the running request finishes. Call without holding `model_mutex`,
    /// which the scheduler needs to finish that request.
    /// Pair with releaseDirectSlot.
    pub fn claimDirectSlot(self: *RequestManager, slot_count: u32, pick: SlotPick) u32 {
        _ = self.direct_waiting.fetchAdd(1, .acq_rel);
        defer _ = self.direct_waiting.fetchSub(1, .acq_rel);
        while (true) {
            if (self.tryClaimSlot(slot_count, pick)) |slot| return slot;
            if (sim_clock.isOverridden()) {
                sleepNs(scheduler_poll_ns);
                continue;
            }
            const gen = self.slot_gen.load(.seq_cst);
            _ = self.slot_waiters.fetchAdd(1, .seq_cst);
            defer _ = self.slot_waiters.fetchSub(1, .release);
            // Re-check after registering waiter so a release between
            // tryClaimSlot and futexWait cannot be lost.
            if (self.tryClaimSlot(slot_count, pick)) |slot| return slot;
            if (self.slot_gen.load(.seq_cst) == gen) {
                self.io.futexWaitUncancelable(u32, &self.slot_gen.raw, gen);
            }
        }
    }

    /// One claim attempt: the sequence `pick` names, marked in use, or null
    /// when it is taken.
    fn tryClaimSlot(self: *RequestManager, slot_count: u32, pick: SlotPick) ?u32 {
        self.mutex.lockUncancelable(self.io);
        defer self.mutex.unlock(self.io);
        const slot = switch (pick) {
            .lowest_free => firstFreeSlot(self.kv_slots_in_use, @max(1, slot_count)),
            .last_released => if (self.last_released_slot) |last|
                (if (self.kv_slots_in_use & (@as(u64, 1) << @intCast(last)) == 0) last else null)
            else
                firstFreeSlot(self.kv_slots_in_use, @max(1, slot_count)),
        } orelse return null;
        self.kv_slots_in_use |= @as(u64, 1) << @intCast(slot);
        return slot;
    }

    /// Return a sequence taken by claimDirectSlot.
    pub fn releaseDirectSlot(self: *RequestManager, slot: u32) void {
        {
            self.mutex.lockUncancelable(self.io);
            defer self.mutex.unlock(self.io);
            std.debug.assert(self.kv_slots_in_use & (@as(u64, 1) << @intCast(slot)) != 0);
            self.kv_slots_in_use &= ~(@as(u64, 1) << @intCast(slot));
            self.last_released_slot = slot;
        }
        self.wakeSlots();
        self.wakeWork();
    }

    /// Point the model at this request's KV sequence before running it.
    /// A model with one sequence accepts slot 0 and nothing else, so this
    /// is a no-op there.
    fn useKvSlot(model: *Model, req: *Request) bool {
        if (model.selectKvSlot(req.kv_slot)) return true;
        std.log.err("req={d} could not select KV slot {d}; cancelling rather than sharing another request's cache", .{ req.id, req.kv_slot });
        req.is_cancelled.store(true, .release);
        return false;
    }

    /// Drain finished/cancelled entries from `running`. Caller holds `mutex`
    /// and must call `wakeSlots`/`wakeDone` after unlocking when flags are set.
    fn drainTerminalRunningLocked(self: *RequestManager, released_slot: *bool, released_done: *bool) void {
        var i: usize = 0;
        while (i < self.running.items.len) {
            const req = self.running.items[i];
            if (req.is_finished.load(.acquire)) {
                self.releaseKvSlot(req);
                released_slot.* = true;
                _ = self.running.swapRemove(i);
                self.running_dirty = true;
                self.completed_total += 1;
                req.finishAndNotifyTerminal(self.io);
                released_done.* = true;
            } else if (req.is_cancelled.load(.acquire)) {
                self.releaseKvSlot(req);
                released_slot.* = true;
                _ = self.running.swapRemove(i);
                self.running_dirty = true;
                self.cancelled_total += 1;
                req.finishAndNotifyTerminal(self.io);
                released_done.* = true;
            } else {
                i += 1;
            }
        }
    }

    /// Drain cancelled entries from `waiting`. Caller holds `mutex` and must
    /// call `wakeDone` after unlocking when `released_done.*` is set.
    fn drainCancelledWaitingLocked(self: *RequestManager, released_done: *bool) void {
        var j: usize = 0;
        while (j < self.waiting.items.len) {
            const req_w = self.waiting.items[j];
            if (req_w.is_cancelled.load(.acquire)) {
                _ = self.waiting.swapRemove(j);
                self.cancelled_total += 1;
                self.queue_dirty = true;
                req_w.finishAndNotifyTerminal(self.io);
                released_done.* = true;
            } else {
                j += 1;
            }
        }
    }

    /// Execute one scheduler iteration.
    /// 1. Remove finished/cancelled requests from running
    /// 2. Check timeout on all running requests
    /// 3. Fill batch from waiting queue (cache-aware priority, up to the
    ///    effective batch limit: `max_batch_size` capped by
    ///    `max_running_requests_single_sequence` while KV is single-sequence)
    /// 4. Call model.forward() for each running request
    pub fn step(self: *RequestManager, model: *Model, eog_ids: []const u32) !void {
        const now = milliTimestamp();
        self.ran_forward = false;

        // Lock during queue manipulation (scoped to ensure unlock on all paths)
        var released_slot = false;
        var released_done = false;
        {
            defer {
                if (released_slot) self.wakeSlots();
                if (released_done) self.wakeDone();
            }
            self.mutex.lockUncancelable(self.io);
            defer self.mutex.unlock(self.io);

            // Fast idle path: avoid sorting, gauge updates, tier_lock, and
            // model_mutex when both queues are already empty. Direct slots
            // remain untouched.
            if (self.waiting.items.len == 0 and self.running.items.len == 0) {
                return;
            }

            // 1. Remove finished/cancelled from running and waiting lists.
            // Do NOT free the request here, the HTTP handler thread holds a
            // pointer to it (via rm.enqueue()) and frees it in its defer block.
            // Freeing here would cause a double-free race with the handler.
            self.drainTerminalRunningLocked(&released_slot, &released_done);
            // Without draining waiting cancellations, a handler blocking on
            // scheduler_done deadlocks when the request is never admitted.
            self.drainCancelledWaitingLocked(&released_done);

            // 2. Check timeout on running and waiting requests. Waiting
            // requests used to sit past timeout_sec until admitted, so a
            // long queue blocked handlers far past the advertised limit.
            var running_timed_out = false;
            for (self.running.items) |req| {
                if (timeoutRequest(req, now, self.timeout_sec, self.metrics)) running_timed_out = true;
            }
            var waiting_timed_out = false;
            for (self.waiting.items) |req| {
                if (timeoutRequest(req, now, self.timeout_sec, self.metrics)) waiting_timed_out = true;
            }
            if (running_timed_out) self.drainTerminalRunningLocked(&released_slot, &released_done);
            if (waiting_timed_out) self.drainCancelledWaitingLocked(&released_done);

            // 3. Sort waiting queue by cache-aware priority before filling batch.
            // Skip sort when no new requests arrived, relative ordering is stable
            // because priority = α×cache_prefix − elapsed_ms and elapsed_ms changes
            // uniformly for all waiting requests between steps.
            if (self.queue_dirty and self.waiting.items.len > 1) {
                const SortCtx = struct { now: i64 };
                std.mem.sort(*Request, self.waiting.items, SortCtx{ .now = now }, struct {
                    fn lessThan(ctx: SortCtx, a: *Request, b: *Request) bool {
                        return waitingOrderLessThan(ctx.now, a, b);
                    }
                }.lessThan);
                self.queue_dirty = false;
            }

            // 4. Fill batch from waiting queue (ascending sort, pop takes highest priority).
            // Reverse-iterate and skip non-ready entries so a single unready request
            // at the head does not block admission of lower-priority ready requests.
            // Paused while a direct-path generator waits for a sequence.
            if (self.direct_waiting.load(.acquire) == 0) {
                const slot_count: usize = @max(1, model.kvSlotCount());
                const batch_limit = admissionLimit(model, self.max_batch_size);
                var idx: usize = self.waiting.items.len;
                while (idx > 0 and self.running.items.len < batch_limit) {
                    idx -= 1;
                    const candidate = self.waiting.items[idx];
                    if (!candidate.sampling_ready.load(.acquire)) continue;
                    if (candidate.is_cancelled.load(.acquire)) continue;
                    // Claim a sequence before admitting: without one the
                    // request would share another's cache.
                    const slot = firstFreeSlot(self.kv_slots_in_use, slot_count) orelse break;
                    candidate.kv_slot = slot;
                    self.kv_slots_in_use |= @as(u64, 1) << @intCast(slot);
                    _ = self.waiting.orderedRemove(idx);
                    self.running.append(self.allocator, candidate) catch |err| {
                        self.kv_slots_in_use &= ~(@as(u64, 1) << @intCast(slot));
                        // Re-queue to prevent request loss on allocation failure.
                        // If re-queue also fails (OOM), cancel the request so the
                        // handler thread unblocks instead of spinning forever.
                        self.waiting.append(self.allocator, candidate) catch {
                            std.log.err("req={d} OOM re-queuing after batch-fill failure, cancelling", .{candidate.id});
                            candidate.is_cancelled.store(true, .release);
                            candidate.finishAndNotifyTerminal(self.io);
                            released_done = true;
                        };
                        return err;
                    };
                    self.running_dirty = true;
                    // Record how long this request waited in the queue
                    const queue_ms: u64 = @intCast(@max(now - candidate.enqueued_at, 0));
                    self.metrics.recordQueueTime(queue_ms);
                }
            }

            // Update Prometheus gauges
            self.metrics.updateQueueDepth(@intCast(self.waiting.items.len));
            self.metrics.updateActiveRequests(@intCast(self.running.items.len));
            self.metrics.updateInputTokensInFlight(prefillTokensInFlight(self));
        }

        // Update KV cache block metrics from tiered cache under tier_lock
        // (prefetcher worker thread may be modifying free lists concurrently)
        if (self.tiered_cache) |cache| {
            const tiers = blk: {
                cache.lockTier();
                defer cache.unlockTier();
                break :blk .{
                    .vram_total = @as(u32, @intCast(cache.vram_block_count)),
                    .vram_free = @as(u32, @intCast(cache.vram_free_list.items.len)),
                    .ram_total = @as(u32, @intCast(cache.ram_block_count)),
                    .ram_free = @as(u32, @intCast(cache.ram_free_list.items.len)),
                    .ssd_total = @as(u32, @intCast(cache.ssd_block_count)),
                    .ssd_free = @as(u32, @intCast(cache.ssd_free_list.items.len)),
                };
            };
            const total = tiers.vram_total + tiers.ram_total + tiers.ssd_total;
            const free = tiers.vram_free + tiers.ram_free + tiers.ssd_free;
            self.metrics.updateKvBlocks(total - free, total);
            self.metrics.updateKvTiers(
                tiers.vram_total - tiers.vram_free,
                tiers.vram_total,
                tiers.ram_total - tiers.ram_free,
                tiers.ram_total,
                tiers.ssd_total - tiers.ssd_free,
                tiers.ssd_total,
            );
            // Absolute, read outside tier_lock: the counters are independent
            // atomics and only ever grow.
            const demotions = cache.demotionCounts();
            self.metrics.setKvDemotions(demotions.vram_to_ram, demotions.ram_to_ssd);
        }

        // 5. Promote all blocks in running requests' block tables to VRAM (if tiered cache enabled)
        // 6. Prefetch next N blocks during attention compute (if prefetcher enabled)
        // 7. Execute forward for all running requests.
        //
        // Promotion/eviction runs inside the model_mutex block below, not
        // here: demoteToSsd frees a block's K/V buffers, and a direct-path
        // handler thread holds that same model_mutex while its forward
        // reads tiered views. Promoting here, before the mutex is taken,
        // could free the buffers under a live view (use-after-free). The
        // prefetchNext calls stay here: they only enqueue work for the
        // prefetcher worker, which never invalidates a resident block.
        if (self.tiered_cache) |cache| {
            for (self.running.items) |req| {
                if (self.prefetcher) |*prefetcher| {
                    const current_block_idx = @divFloor(req.kv_position, cache.block_size);
                    prefetcher.prefetchNext(req.block_table, current_block_idx);
                }
            }
        }
        // Decode-first scheduling: process all decode requests before prefill.
        // This ensures low TPOT for actively generating requests while new
        // requests' prefill is chunked to avoid blocking.
        //
        // Sort by id so swapRemove of finished/cancelled requests cannot change
        // Phase B's choice of which prefiller advances (layout-dependent otherwise).
        //
        // model_mutex held across both phases: direct-path handler threads
        // (grammar / json_mode) take the same mutex before their own forward
        // loops, so model state (KV cache, logits) is never mutated by two
        // threads at once. The manager mutex is not held for the forward
        // passes; the RadixTree insert below re-takes it for that one call
        // (model_mutex → manager mutex, the documented order), so enqueue
        // stalls behind a single insert, not behind inference.
        var post_released_slot = false;
        var post_released_done = false;
        defer {
            if (post_released_slot) self.wakeSlots();
            if (post_released_done) self.wakeDone();
        }
        {
            self.model_mutex.lockUncancelable(self.io);
            defer self.model_mutex.unlock(self.io);

            // Only admissions and removals above change `running` order
            // (append at enqueue-admission, swapRemove at drain); a step
            // that changes neither leaves the previous sort intact.
            if (self.running_dirty and self.running.items.len > 1) {
                std.mem.sort(*Request, self.running.items, {}, struct {
                    fn lessThan(_: void, a: *Request, b: *Request) bool {
                        return a.id < b.id;
                    }
                }.lessThan);
            }
            self.running_dirty = false;

            // Promote running requests' blocks to VRAM under model_mutex:
            // eviction inside batchPromoteToVram frees the victim's K/V
            // buffers, which a direct-path forward (holding this mutex)
            // may be reading through a tiered view. Promote failures are
            // counted and reported once per step: this loop runs over every
            // running request, so a per-request warn would emit thousands
            // of lines per second under cache pressure and hide the log.
            if (self.tiered_cache) |cache| {
                var promote_failures: u64 = 0;
                var first_failed_req: u64 = 0;
                var first_failed_err: ?anyerror = null;
                for (self.running.items) |req| {
                    // batchPromoteToVram takes tier_lock once for the whole
                    // table instead of once per block, and skips blocks
                    // already in VRAM.
                    cache.batchPromoteToVram(req.block_table) catch |err| {
                        if (first_failed_err == null) {
                            first_failed_req = req.id;
                            first_failed_err = err;
                        }
                        promote_failures += 1;
                    };
                }
                if (promote_failures > 0) {
                    self.metrics.recordKvPromoteFailures(promote_failures);
                    std.log.warn("req={d} kv promote: {d} request(s) had a failed block this step (first: {t}); those blocks stay on a slower tier", .{
                        first_failed_req, promote_failures, first_failed_err.?,
                    });
                }
            }

            // Handler threads must not write Model.image_embeddings: they race
            // this forward loop. The model keeps one image and one visual
            // token index, and setImageEmbeddings resets that index, so the
            // prefiller's image is installed once, when its prefill starts,
            // and stays until that prefill ends (prefillTarget never switches
            // away from a part-done prefill). With nothing prefilling, the
            // borrowed handler buffer is dropped so it cannot dangle.
            const prefiller = prefillTarget(self.running.items);
            self.ran_forward = prefiller != null;
            if (prefiller) |p| {
                if (p.prefill_pos == 0) model.setImageEmbeddings(p.image_embeddings, p.n_visual_tokens, p.image_pad_token_id);
            } else {
                model.setImageEmbeddings(null, 0, 0);
            }

            var needs_drain = false;

            // Phase A: decode all requests that finished prefill (one token each)
            for (self.running.items) |req| {
                if (req.is_cancelled.load(.acquire)) continue;
                if (req.is_finished.load(.acquire)) continue;
                if (req.prefill_pos < req.prompt_tokens) continue;

                // Point the model at this request's own KV sequence, then
                // restore its position within it.
                if (!useKvSlot(model, req)) {
                    needs_drain = true;
                    continue;
                }
                model.setKvSeqLen(req.kv_position);

                self.ran_forward = true;
                const greedy = model.forward(req.last_token_id) catch |err| {
                    std.log.err("req={d} forward failed: {}", .{ req.id, err });
                    req.is_cancelled.store(true, .release);
                    needs_drain = true;
                    continue;
                };
                const next_token = sampleNextToken(req, model, greedy);

                req.kv_position = model.kvSeqLen();

                // Re-check after forward(): handler thread may have set is_cancelled
                // while forward() was running. Appending to a cancelled request races
                // with the handler reading req.tokens.items.
                if (req.is_cancelled.load(.acquire)) {
                    needs_drain = true;
                    continue;
                }

                req.appendToken(next_token, eog_ids);
                const is_terminal = req.is_finished.load(.acquire) or req.is_cancelled.load(.acquire);
                if (is_terminal) {
                    needs_drain = true;
                } else {
                    req.notify(self.io);
                }

                // On completion: RadixTree insert (prefix bookkeeping for
                // cache-hit metrics and queue priority; block sharing itself
                // is not wired yet, so prefill always recomputes).
                if (req.is_finished.load(.acquire) and req.tokens.items.len > 0) {
                    const block_ids = model.getBlockTable();
                    self.mutex.lockUncancelable(self.io);
                    defer self.mutex.unlock(self.io);
                    self.radix_tree.insert(req.prompt_tokens_slice, block_ids) catch |err| {
                        std.log.warn("req={d} failed to insert sequence into RadixTree: {}", .{ req.id, err });
                    };
                }
            }

            // Drain completed/cancelled decode requests immediately when no
            // prefill runs in this step so scheduler_done is published before
            // waking handlers (avoids sleeping on done_gen).
            if (needs_drain and prefiller == null) {
                self.mutex.lockUncancelable(self.io);
                defer self.mutex.unlock(self.io);
                self.drainTerminalRunningLocked(&post_released_slot, &post_released_done);
                needs_drain = false;
            }

            // Phase B: advance ONE prefilling request by chunk_size tokens
            // Only one prefill chunk per step to minimize decode latency impact
            if (prefiller) |req| prefill: {
                if (req.is_cancelled.load(.acquire)) {
                    needs_drain = true;
                    break :prefill;
                }

                // NOTE: no SSM state restore here. Prefill recomputes from
                // position 0 (cached_prefix_len only influences queue
                // priority until RadixTree block sharing is wired), so any
                // restored snapshot would be re-applied on top of the same
                // tokens and corrupt recurrent state. See the note on
                // RequestManager above.

                // This request's own KV sequence, then its position in it.
                if (!useKvSlot(model, req)) {
                    needs_drain = true;
                    break :prefill;
                }
                model.setKvSeqLen(req.kv_position);
                // setKvSeqLen rewinds attention KV only. Recurrent state (DeltaNet
                // conv/SSM, PLE history) still holds the previous request's end.
                if (req.prefill_pos == 0 and req.kv_position == 0 and model.ssmStateBytes() > 0) model.resetCache();

                if (req.prefill_pos == 0 and req.kv_position == 0 and self.bos_token_id > 0) {
                    _ = model.forward(self.bos_token_id) catch |err| {
                        std.log.err("req={d} BOS forward failed: {}", .{ req.id, err });
                        req.is_cancelled.store(true, .release);
                        needs_drain = true;
                        break :prefill;
                    };
                }

                // Process up to prefill_chunk_size tokens
                const remaining = req.prompt_tokens - req.prefill_pos;
                const chunk = @min(remaining, prefill_chunk_size);
                var last_token: u32 = 0;
                var i: u32 = 0;
                while (i < chunk) : (i += 1) {
                    last_token = model.forward(req.prompt_tokens_slice[req.prefill_pos]) catch |err| {
                        std.log.err("req={d} prefill failed: {}", .{ req.id, err });
                        req.is_cancelled.store(true, .release);
                        needs_drain = true;
                        break;
                    };
                    req.prefill_pos += 1;
                }

                req.kv_position = model.kvSeqLen();

                // Prefill complete, emit first generated token.
                // Re-check is_cancelled: handler may have cancelled during prefill.
                if (req.prefill_pos >= req.prompt_tokens and !req.is_cancelled.load(.acquire)) {
                    req.prefill_done_at = milliTimestamp();
                    // `last_token` is the greedy argmax from the final prefill forward;
                    // re-sample from logits so temperature/top-p apply to the first token.
                    const first = sampleNextToken(req, model, last_token);
                    req.last_token_id = first;
                    req.appendToken(first, eog_ids);
                    if (req.is_finished.load(.acquire) or req.is_cancelled.load(.acquire)) {
                        needs_drain = true;
                    } else {
                        req.notify(self.io);
                    }
                }
            }

            if (needs_drain) {
                self.mutex.lockUncancelable(self.io);
                defer self.mutex.unlock(self.io);
                self.drainTerminalRunningLocked(&post_released_slot, &post_released_done);
            }
        }
    }

    /// Get current scheduler statistics.
    pub fn getStats(self: *RequestManager) SchedulerStats {
        self.mutex.lockUncancelable(self.io);
        defer self.mutex.unlock(self.io);

        return .{
            .waiting_count = @intCast(self.waiting.items.len),
            .running_count = @intCast(self.running.items.len),
            .completed_total = self.completed_total,
            .cancelled_total = self.cancelled_total,
        };
    }
};

/// Background scheduler loop.
/// Continuously calls step() until shutdown flag is set.
/// NOT auto-started, server controls lifecycle.
pub fn runSchedulerLoop(
    manager: *RequestManager,
    model: *Model,
    eog_ids: []const u32,
    shutdown: *std.atomic.Value(bool),
) void {
    // Start prefetcher only now: manager is at its final address (init returns
    // by value; starting inside init would leave the worker with a dangling
    // pointer to the temporary Prefetcher).
    if (manager.prefetcher) |*prefetcher| {
        if (prefetcher.thread == null) {
            prefetcher.start(manager.io) catch |err| {
                std.log.err("Failed to start KV prefetcher: {}", .{err});
                manager.prefetcher = null;
            };
        }
    }
    model.setThreadContext();
    while (!shutdown.load(.acquire)) {
        manager.step(model, eog_ids) catch |err| {
            std.log.err("Scheduler step failed: {}", .{err});
            manager.metrics.recordSchedulerError();
        };
        // A sleep between steps that have work is a syscall per decoded
        // token; wait only while idle.
        if (!manager.ran_forward) {
            if (sim_clock.isOverridden()) {
                sleepNs(scheduler_poll_ns);
            } else {
                manager.waitForWork(shutdown);
            }
        }
    }

    // Shutdown cleanup: wake every queued request and remove it from the
    // queues so ownership transfers fully to its HTTP handler thread.
    drainForShutdown(manager);
}

/// Wake all queued requests and take them out of the queues.
///
/// Marking alone is not enough: RequestManager.deinit frees anything still
/// in these lists, so an entry left listed while its handler destroys it is a
/// deterministic double-free. Running requests must also observe
/// `is_cancelled`, handler threads wait on `is_finished`/`is_cancelled`
/// in their main wait loops, so `scheduler_done` alone leaves them waiting
/// forever (use-after-free once deinit runs).
/// Only call once the scheduler loop has stopped: no step() may re-add.
fn drainForShutdown(manager: *RequestManager) void {
    {
        manager.mutex.lockUncancelable(manager.io);
        defer manager.mutex.unlock(manager.io);

        for (manager.running.items) |req| {
            req.is_cancelled.store(true, .release);
            req.finishAndNotifyTerminal(manager.io);
        }
        for (manager.waiting.items) |req| {
            req.is_cancelled.store(true, .release);
            req.finishAndNotifyTerminal(manager.io);
        }
        // Drop the pointers without dereferencing: handlers that already saw both
        // flags may destroy their request concurrently with this drain.
        manager.running.clearRetainingCapacity();
        manager.waiting.clearRetainingCapacity();
    }
    manager.wakeDone();
    manager.wakeWork();
}

/// Tests enqueue without configureSchedulerSampling, mark ready so step can admit.
fn markSamplingReady(req: *Request) void {
    req.sampling_ready.store(true, .release);
}

/// Request with default fields, taking the token list the caller reserved.
fn testRequest(tokens: std.ArrayList(u32), allocator: Allocator) Request {
    return .{
        .id = 1,
        .tokens = tokens,
        .last_token_id = 0,
        .is_finished = .init(false),
        .is_cancelled = .init(false),
        .visible_len = .init(0),
        .enqueued_at = 0,
        .prompt_tokens = 0,
        .allocator = allocator,
    };
}

test "prefillTokensInFlight counts only unprefilled tokens of running requests" {
    const allocator = std.testing.allocator;
    var metrics = Metrics{};
    var manager = try RequestManager.init(allocator, &metrics, 4, 30, null, sim_clock.testIo());
    defer manager.deinit();

    // Queued requests are not in flight: their prefill has not started.
    const queued = [_]u32{ 1, 2, 3, 4, 5, 6, 7, 8 };
    const waiting = try manager.enqueue(&queued, 1);
    markSamplingReady(waiting);
    try std.testing.expectEqual(@as(u32, 0), prefillTokensInFlight(&manager));

    // Move it to running by hand: step() needs a Model, which the unit tests
    // here do not build.
    _ = manager.waiting.pop();
    try manager.running.append(allocator, waiting);
    try std.testing.expectEqual(@as(u32, 8), prefillTokensInFlight(&manager));

    // Partial prefill subtracts what has been consumed.
    waiting.prefill_pos = 3;
    try std.testing.expectEqual(@as(u32, 5), prefillTokensInFlight(&manager));

    // Fully prefilled requests owe no prefill work.
    waiting.prefill_pos = 8;
    try std.testing.expectEqual(@as(u32, 0), prefillTokensInFlight(&manager));

    // A cancelled request is not scheduled work.
    waiting.prefill_pos = 0;
    waiting.is_cancelled.store(true, .release);
    try std.testing.expectEqual(@as(u32, 0), prefillTokensInFlight(&manager));
}

test "enqueue increments waiting count" {
    const allocator = std.testing.allocator;
    var metrics = Metrics{};
    var manager = try RequestManager.init(allocator, &metrics, 4, 30, null, sim_clock.testIo());
    defer manager.deinit();

    const tokens_a = [_]u32{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10 };
    const req1 = try manager.enqueue(&tokens_a, 1);
    markSamplingReady(req1);
    // Requests in waiting queue are freed by manager.deinit(), no defer needed.
    const tokens_b = [_]u32{ 11, 12, 13, 14, 15, 16, 17, 18, 19, 20 };
    const req2 = try manager.enqueue(&tokens_b, 2);
    markSamplingReady(req2);

    const stats = manager.getStats();
    try std.testing.expectEqual(@as(u32, 2), stats.waiting_count);
    try std.testing.expectEqual(@as(u32, 0), stats.running_count);

    try std.testing.expectEqual(@as(u64, 1), req1.id);
    try std.testing.expectEqual(@as(u64, 2), req2.id);
}

test "enqueue uses HTTP request id for log correlation" {
    const allocator = std.testing.allocator;
    var metrics = Metrics{};
    var manager = try RequestManager.init(allocator, &metrics, 4, 30, null, sim_clock.testIo());
    defer manager.deinit();

    const tokens = [_]u32{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10 };
    const req = try manager.enqueue(&tokens, 47);
    markSamplingReady(req);
    try std.testing.expectEqual(@as(u64, 47), req.id);
}

test "step admits one request at a time while KV is single-sequence" {
    const allocator = std.testing.allocator;
    var metrics = Metrics{};
    var manager = try RequestManager.init(allocator, &metrics, 2, 30, null, sim_clock.testIo());
    defer manager.deinit();

    // Enqueue 3 requests, all freed by manager.deinit() (still in queues at test end)
    const dummy_tokens = [_]u32{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10 };
    markSamplingReady(try manager.enqueue(&dummy_tokens, 1));
    markSamplingReady(try manager.enqueue(&dummy_tokens, 2));
    markSamplingReady(try manager.enqueue(&dummy_tokens, 3));

    // Create mock model
    var mock_model = MockModel{};
    var model = Model.from(MockModel, &mock_model);

    // Step 1: only one request may be admitted, two interleaved requests
    // share one physical KV sequence and would corrupt each other.
    try manager.step(&model, &[_]u32{});

    var stats = manager.getStats();
    try std.testing.expectEqual(@as(u32, 2), stats.waiting_count);
    try std.testing.expectEqual(@as(u32, 1), stats.running_count);

    // Step 2: still one running; the rest wait for it to finish.
    try manager.step(&model, &[_]u32{});

    stats = manager.getStats();
    try std.testing.expectEqual(@as(u32, 2), stats.waiting_count);
    try std.testing.expectEqual(@as(u32, 1), stats.running_count);
}

test "a direct-path slot claim keeps scheduled requests out of that sequence" {
    // Direct-path generators used to prefill into whichever sequence the
    // scheduler selected last, overwriting a running request's KV.
    const allocator = std.testing.allocator;
    var metrics = Metrics{};
    var manager = try RequestManager.init(allocator, &metrics, 1, 30, null, sim_clock.testIo());
    defer manager.deinit();
    var mock_model = MockModel{};
    var model = Model.from(MockModel, &mock_model);

    const slot = manager.claimDirectSlot(1, .lowest_free);
    try std.testing.expectEqual(@as(u32, 0), slot);
    const prompt = [_]u32{ 1, 2, 3 };
    markSamplingReady(try manager.enqueue(&prompt, 1));
    try manager.step(&model, &[_]u32{});
    try std.testing.expectEqual(@as(usize, 0), manager.running.items.len);

    manager.releaseDirectSlot(slot);
    try manager.step(&model, &[_]u32{});
    try std.testing.expectEqual(@as(usize, 1), manager.running.items.len);
    // The running request now holds the only sequence.
    try std.testing.expectEqual(@as(?u32, null), manager.tryClaimSlot(1, .lowest_free));
}

test "a last_released claim takes the sequence its last owner left, or waits for it" {
    const allocator = std.testing.allocator;
    var metrics = Metrics{};
    var manager = try RequestManager.init(allocator, &metrics, 1, 30, null, sim_clock.testIo());
    defer manager.deinit();
    const slots = 4;

    // Before any release every sequence is fresh: take the lowest free.
    try std.testing.expectEqual(@as(?u32, 0), manager.tryClaimSlot(slots, .last_released));
    try std.testing.expectEqual(@as(?u32, 1), manager.tryClaimSlot(slots, .lowest_free));
    manager.releaseDirectSlot(1);
    try std.testing.expectEqual(@as(?u32, 1), manager.last_released_slot);
    try std.testing.expectEqual(@as(?u32, 1), manager.tryClaimSlot(slots, .last_released));
    // Sequences 2 and 3 are free, but neither holds the state asked for.
    try std.testing.expectEqual(@as(?u32, null), manager.tryClaimSlot(slots, .last_released));
    manager.releaseDirectSlot(1);
    manager.releaseDirectSlot(0);
    try std.testing.expectEqual(@as(?u32, 0), manager.tryClaimSlot(slots, .last_released));
    manager.releaseDirectSlot(0);
}

test "admission pauses while a direct-path generator waits for a sequence" {
    const allocator = std.testing.allocator;
    var metrics = Metrics{};
    var manager = try RequestManager.init(allocator, &metrics, 1, 30, null, sim_clock.testIo());
    defer manager.deinit();
    var mock_model = MockModel{};
    var model = Model.from(MockModel, &mock_model);

    const prompt = [_]u32{ 1, 2, 3 };
    markSamplingReady(try manager.enqueue(&prompt, 1));
    manager.direct_waiting.store(1, .release);
    try manager.step(&model, &[_]u32{});
    try std.testing.expectEqual(@as(usize, 0), manager.running.items.len);
    manager.direct_waiting.store(0, .release);
    try manager.step(&model, &[_]u32{});
    try std.testing.expectEqual(@as(usize, 1), manager.running.items.len);
}

test "step forwards BOS before the prompt" {
    // The tokenizer adds no BOS and the direct paths forward it themselves, so
    // a scheduled request that skipped it ran Gemma without one.
    const allocator = std.testing.allocator;
    var metrics = Metrics{};
    var manager = try RequestManager.init(allocator, &metrics, 1, 30, null, sim_clock.testIo());
    defer manager.deinit();
    manager.bos_token_id = 7;

    const prompt = [_]u32{ 1, 2, 3 };
    markSamplingReady(try manager.enqueue(&prompt, 1));

    var mock_model = MockModel{};
    var model = Model.from(MockModel, &mock_model);
    try manager.step(&model, &[_]u32{});
    try std.testing.expectEqual(@as(?u32, 7), mock_model.first_forwarded);
}

test "step clears recurrent state when a request starts its prefill" {
    // setKvSeqLen(0) rewinds attention KV only; a DeltaNet model would
    // otherwise prefill on top of the previous request's SSM state.
    const allocator = std.testing.allocator;
    const prompt = [_]u32{ 1, 2, 3 };
    for ([_]usize{ 0, 64 }, [_]u32{ 0, 1 }) |ssm_bytes, want_resets| {
        var metrics = Metrics{};
        var manager = try RequestManager.init(allocator, &metrics, 1, 30, null, sim_clock.testIo());
        defer manager.deinit();
        markSamplingReady(try manager.enqueue(&prompt, 4));
        var mock_model = MockModel{ .ssm_bytes = ssm_bytes };
        var model = Model.from(MockModel, &mock_model);
        try manager.step(&model, &[_]u32{}); // prefill
        try manager.step(&model, &[_]u32{}); // decode: no second reset
        try std.testing.expectEqual(want_resets, mock_model.resets);
    }
}

test "step reports whether it ran a forward, so the loop sleeps only when idle" {
    const allocator = std.testing.allocator;
    var metrics = Metrics{};
    var manager = try RequestManager.init(allocator, &metrics, 1, 30, null, sim_clock.testIo());
    defer manager.deinit();
    var mock_model = MockModel{};
    var model = Model.from(MockModel, &mock_model);

    try manager.step(&model, &[_]u32{});
    try std.testing.expect(!manager.ran_forward);

    const prompt = [_]u32{ 1, 2, 3 };
    markSamplingReady(try manager.enqueue(&prompt, 1));
    try manager.step(&model, &[_]u32{}); // prefill
    try std.testing.expect(manager.ran_forward);
    try manager.step(&model, &[_]u32{}); // decode
    try std.testing.expect(manager.ran_forward);
}

test "step keeps the visual token index across prefill chunks" {
    // setImageEmbeddings resets the model's visual index. Calling it every
    // step re-injected embeddings 0..chunk-1 into each chunk of a long image.
    const allocator = std.testing.allocator;
    var metrics = Metrics{};
    var manager = try RequestManager.init(allocator, &metrics, 1, 30, null, sim_clock.testIo());
    defer manager.deinit();

    const pad: u32 = 9;
    const n_pads = prefill_chunk_size + 8;
    var prompt: [n_pads + 2]u32 = @splat(pad);
    prompt[0] = 1;
    prompt[prompt.len - 1] = 2;
    const embd: [4]f32 = @splat(0);
    const req = try manager.enqueue(&prompt, 1);
    req.image_embeddings = &embd;
    req.n_visual_tokens = n_pads;
    req.image_pad_token_id = pad;
    markSamplingReady(req);

    var mock_model = MockModel{};
    var model = Model.from(MockModel, &mock_model);
    try manager.step(&model, &[_]u32{});
    try manager.step(&model, &[_]u32{});
    try std.testing.expectEqual(@as(u32, n_pads), mock_model.visual_token_idx);
}

test "drainForShutdown hands queued requests to their handlers" {
    // Regression: runSchedulerLoop used to mark queued requests without
    // removing them. Handlers then destroyed their request while it was
    // still listed, and RequestManager.deinit double-freed every entry left
    // in `waiting`; running requests were never cancelled, leaving handlers
    // spinning on freed memory after deinit.
    const allocator = std.testing.allocator;
    var metrics = Metrics{};
    var manager = try RequestManager.init(allocator, &metrics, 4, 30, null, sim_clock.testIo());

    const dummy_tokens = [_]u32{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10 };
    const running_req = try manager.enqueue(&dummy_tokens, 1);
    markSamplingReady(running_req);
    const waiting_req = try manager.enqueue(&dummy_tokens, 2);
    markSamplingReady(waiting_req);

    var mock_model = MockModel{};
    var model = Model.from(MockModel, &mock_model);
    try manager.step(&model, &[_]u32{}); // admit one request

    drainForShutdown(&manager);

    // Both requests must observe cancellation and scheduler completion...
    try std.testing.expect(running_req.is_cancelled.load(.acquire));
    try std.testing.expect(running_req.scheduler_done.load(.acquire));
    try std.testing.expect(waiting_req.is_cancelled.load(.acquire));
    try std.testing.expect(waiting_req.scheduler_done.load(.acquire));

    // ...and no longer be listed, so handler-side free is the last touch.
    try std.testing.expectEqual(@as(usize, 0), manager.running.items.len);
    try std.testing.expectEqual(@as(usize, 0), manager.waiting.items.len);

    // Handler side of the contract: destroy both after scheduler_done.
    running_req.deinit();
    allocator.destroy(running_req);
    waiting_req.deinit();
    allocator.destroy(waiting_req);

    // Queues are empty, so deinit must not free anything still listed
    // (double-free here is exactly the old bug).
    manager.deinit();
}

test "step removes finished requests" {
    const allocator = std.testing.allocator;
    var metrics = Metrics{};
    var manager = try RequestManager.init(allocator, &metrics, 2, 30, null, sim_clock.testIo());
    defer manager.deinit();

    const dummy_tokens = [_]u32{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10 };
    const req1 = try manager.enqueue(&dummy_tokens, 1);
    markSamplingReady(req1);
    // req1 is removed from running by step() when finished, handler (test) owns cleanup.
    defer {
        req1.deinit();
        allocator.destroy(req1);
    }
    // req2 stays in running, freed by manager.deinit()
    markSamplingReady(try manager.enqueue(&dummy_tokens, 2));

    // Create mock model that returns non-EOS
    var mock_model = MockModel{};
    var model = Model.from(MockModel, &mock_model);

    // Step admits req1 only (serialized admission while KV is single-sequence);
    // req2 keeps waiting.
    try manager.step(&model, &[_]u32{});

    var stats = manager.getStats();
    try std.testing.expectEqual(@as(u32, 1), stats.running_count);
    try std.testing.expectEqual(@as(u32, 1), stats.waiting_count);

    // Mark first request as finished
    req1.is_finished.store(true, .release);

    // Step again, should remove the finished request from running and admit
    // the waiter in its place within the same iteration.
    try manager.step(&model, &[_]u32{1}); // Pass EOS token ID

    stats = manager.getStats();
    try std.testing.expectEqual(@as(u32, 1), stats.running_count); // req1 removed, req2 admitted
    try std.testing.expectEqual(@as(u32, 0), stats.waiting_count);
    try std.testing.expectEqual(@as(u32, 1), stats.completed_total); // req1 counted once
    try std.testing.expectEqual(@as(u32, 0), stats.cancelled_total);
}

test "step cancels timed-out requests" {
    const allocator = std.testing.allocator;
    defer sim_clock.setOverrideMs(null);
    sim_clock.setOverrideMs(10_000);

    var metrics = Metrics{};
    var manager = try RequestManager.init(allocator, &metrics, 2, 1, null, sim_clock.testIo()); // 1 second timeout
    defer manager.deinit();

    const dummy_tokens = [_]u32{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10 };
    const req = try manager.enqueue(&dummy_tokens, 1);
    markSamplingReady(req);
    // After cancellation + remove, handler owns cleanup (not manager.deinit).
    defer {
        req.deinit();
        allocator.destroy(req);
    }

    var mock_model = MockModel{};
    var model = Model.from(MockModel, &mock_model);

    // At exactly timeout_sec seconds, elapsed_ms > timeout_ms is false, must not cancel yet.
    sim_clock.advanceMs(1000);
    try manager.step(&model, &[_]u32{}); // admit to running
    try std.testing.expect(!req.is_cancelled.load(.acquire));
    try std.testing.expectEqual(@as(u32, 1), manager.getStats().running_count);
    try std.testing.expectEqual(@as(u64, 0), metrics.requests_timeout.load(.monotonic));

    // One millisecond past the limit must fire (do not wait for the next
    // truncated whole second, which used to grant timeout_sec+1 seconds).
    sim_clock.advanceMs(1);
    try manager.step(&model, &[_]u32{});
    try std.testing.expect(req.is_cancelled.load(.acquire));
    try std.testing.expect(req.is_timed_out.load(.acquire));
    try std.testing.expectEqual(@as(u64, 1), metrics.requests_timeout.load(.monotonic));
    // Timed-out requests drain immediately so scheduler_done is published before wake.
    try std.testing.expectEqual(@as(u32, 0), manager.getStats().running_count);
    try std.testing.expectEqual(@as(u32, 1), manager.getStats().cancelled_total);
    try std.testing.expect(req.scheduler_done.load(.acquire));

    try manager.step(&model, &[_]u32{});
    try std.testing.expectEqual(@as(u32, 0), manager.getStats().running_count);
    try std.testing.expectEqual(@as(u32, 1), manager.getStats().cancelled_total);
    try std.testing.expect(req.scheduler_done.load(.acquire));
}

test "step cancels timed-out waiting requests without admitting them" {
    const allocator = std.testing.allocator;
    defer sim_clock.setOverrideMs(null);
    sim_clock.setOverrideMs(10_000);

    var metrics = Metrics{};
    var manager = try RequestManager.init(allocator, &metrics, 2, 1, null, sim_clock.testIo());
    defer manager.deinit();

    const dummy_tokens = [_]u32{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10 };
    const running_req = try manager.enqueue(&dummy_tokens, 1);
    markSamplingReady(running_req);
    defer {
        running_req.deinit();
        allocator.destroy(running_req);
    }
    const waiting_req = try manager.enqueue(&dummy_tokens, 2);
    markSamplingReady(waiting_req);
    defer {
        waiting_req.deinit();
        allocator.destroy(waiting_req);
    }

    var mock_model = MockModel{};
    var model = Model.from(MockModel, &mock_model);

    try manager.step(&model, &[_]u32{});
    try std.testing.expectEqual(@as(u32, 1), manager.getStats().running_count);
    try std.testing.expectEqual(@as(u32, 1), manager.getStats().waiting_count);

    sim_clock.advanceMs(1001);
    try manager.step(&model, &[_]u32{});
    try std.testing.expect(waiting_req.is_cancelled.load(.acquire));
    try std.testing.expect(waiting_req.is_timed_out.load(.acquire));
    try std.testing.expect(running_req.is_cancelled.load(.acquire));
    // Both timed-out requests drain immediately without promoting the waiter.
    try std.testing.expectEqual(@as(u32, 0), manager.getStats().running_count);
    try std.testing.expectEqual(@as(u32, 0), manager.getStats().waiting_count);
    try std.testing.expectEqual(@as(u64, 2), metrics.requests_timeout.load(.monotonic));
    try std.testing.expect(waiting_req.scheduler_done.load(.acquire));
    try std.testing.expect(running_req.scheduler_done.load(.acquire));

    try manager.step(&model, &[_]u32{});
    try std.testing.expectEqual(@as(u32, 0), manager.getStats().running_count);
    try std.testing.expectEqual(@as(u32, 0), manager.getStats().waiting_count);
    try std.testing.expect(waiting_req.scheduler_done.load(.acquire));
    try std.testing.expect(running_req.scheduler_done.load(.acquire));
}

test "step does not admit until sampling_ready" {
    const allocator = std.testing.allocator;
    var metrics = Metrics{};
    var manager = try RequestManager.init(allocator, &metrics, 2, 30, null, sim_clock.testIo());
    defer manager.deinit();

    const dummy_tokens = [_]u32{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10 };
    const req = try manager.enqueue(&dummy_tokens, 1);
    // Intentionally leave sampling_ready=false (handler has not configured yet).

    var mock_model = MockModel{};
    var model = Model.from(MockModel, &mock_model);
    try manager.step(&model, &[_]u32{});

    const stats = manager.getStats();
    try std.testing.expectEqual(@as(u32, 1), stats.waiting_count);
    try std.testing.expectEqual(@as(u32, 0), stats.running_count);

    markSamplingReady(req);
    try manager.step(&model, &[_]u32{});
    const after = manager.getStats();
    try std.testing.expectEqual(@as(u32, 0), after.waiting_count);
    try std.testing.expectEqual(@as(u32, 1), after.running_count);
}

test "enqueue placeholder PRNG ignores the connection-order request id" {
    const allocator = std.testing.allocator;
    var metrics = Metrics{};
    var manager = try RequestManager.init(allocator, &metrics, 2, 30, null, sim_clock.testIo());
    defer manager.deinit();

    const dummy_tokens = [_]u32{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10 };
    const first = try manager.enqueue(&dummy_tokens, 1);
    const second = try manager.enqueue(&dummy_tokens, 2);
    try std.testing.expect(first.id != second.id);

    // A run replays from a seed only if nothing on the sampling path carries
    // host scheduling. The request id is handed out in connection-accept
    // order, so two enqueues must leave the same placeholder stream; the
    // handler re-seeds from the request's sampling params before admission.
    var a = first.prng;
    var b = second.prng;
    var placeholder = std.Random.DefaultPrng.init(0);
    var draws_a: [8]u64 = undefined;
    var draws_b: [8]u64 = undefined;
    var draws_placeholder: [8]u64 = undefined;
    for (0..8) |i| {
        draws_a[i] = a.random().int(u64);
        draws_b[i] = b.random().int(u64);
        draws_placeholder[i] = placeholder.random().int(u64);
    }
    try std.testing.expectEqualSlices(u64, &draws_placeholder, &draws_a);
    try std.testing.expectEqualSlices(u64, &draws_placeholder, &draws_b);
}

test "appendToken marks finished on EOG" {
    const allocator = std.testing.allocator;
    var tokens: std.ArrayList(u32) = .empty;
    try tokens.ensureTotalCapacity(allocator, initial_token_capacity);
    defer tokens.deinit(allocator);
    var req = testRequest(tokens, allocator);

    const eog_ids = [_]u32{ 2, 128001 };
    req.appendToken(42, &eog_ids);
    try std.testing.expectEqual(@as(usize, 1), req.tokens.items.len);
    try std.testing.expect(!req.is_finished.load(.acquire));

    req.appendToken(128001, &eog_ids);
    try std.testing.expectEqual(@as(usize, 1), req.tokens.items.len);
    try std.testing.expect(req.is_finished.load(.acquire));
}

test "appendToken updates visible_len and last_token_id" {
    const allocator = std.testing.allocator;
    var tokens: std.ArrayList(u32) = .empty;
    try tokens.ensureTotalCapacity(allocator, initial_token_capacity);
    defer tokens.deinit(allocator);
    var req = testRequest(tokens, allocator);

    try std.testing.expectEqual(@as(u32, 0), req.visible_len.load(.acquire));

    req.appendToken(42, &[_]u32{});
    try std.testing.expectEqual(@as(u32, 1), req.visible_len.load(.acquire));
    try std.testing.expectEqual(@as(u32, 42), req.last_token_id);

    req.appendToken(99, &[_]u32{});
    try std.testing.expectEqual(@as(u32, 2), req.visible_len.load(.acquire));
    try std.testing.expectEqual(@as(u32, 99), req.last_token_id);
}

test "requestTimedOut fires one millisecond after the second limit" {
    // Exclusive at the exact deadline; truncation of elapsedSeconds must not
    // push a 1s timeout out to 2s or a 120s timeout out to 121s.
    try std.testing.expect(!requestTimedOut(0, 1000, 1));
    try std.testing.expect(requestTimedOut(0, 1001, 1));
    try std.testing.expect(!requestTimedOut(0, 120_000, 120));
    try std.testing.expect(requestTimedOut(0, 120_001, 120));
    try std.testing.expect(!requestTimedOut(5000, 4000, 1));
    // u32-max timeout: `timeout_sec * 1000` would overflow i64; the deadline
    // is ~4.29e12 ms out, so any reachable `now` is still before it.
    try std.testing.expect(!requestTimedOut(0, 4_000_000_000_000, std.math.maxInt(u32)));
    try std.testing.expect(requestTimedOut(0, std.math.maxInt(i64), std.math.maxInt(u32)));
}

test "elapsedSeconds clamps negative to zero" {
    const req = Request{
        .id = 1,
        .tokens = .empty,
        .last_token_id = 0,
        .is_finished = .init(false),
        .is_cancelled = .init(false),
        .visible_len = .init(0),
        .enqueued_at = 5000,
        .prompt_tokens = 0,
        .allocator = undefined,
    };
    try std.testing.expectEqual(@as(u32, 0), req.elapsedSeconds(4000));
    try std.testing.expectEqual(@as(u32, 0), req.elapsedSeconds(5000));
    try std.testing.expectEqual(@as(u32, 2), req.elapsedSeconds(7500));
}

test "requestPriority prefers longer cached prefix" {
    const now: i64 = 10000;
    const req_cached = Request{
        .id = 1,
        .tokens = .empty,
        .last_token_id = 0,
        .is_finished = .init(false),
        .is_cancelled = .init(false),
        .visible_len = .init(0),
        .enqueued_at = now - 100,
        .prompt_tokens = 100,
        .cached_prefix_len = 50,
        .allocator = undefined,
    };
    const req_uncached = Request{
        .id = 2,
        .tokens = .empty,
        .last_token_id = 0,
        .is_finished = .init(false),
        .is_cancelled = .init(false),
        .visible_len = .init(0),
        .enqueued_at = now - 100,
        .prompt_tokens = 100,
        .cached_prefix_len = 0,
        .allocator = undefined,
    };
    try std.testing.expect(requestPriority(&req_cached, now) > requestPriority(&req_uncached, now));
}

test "waitingOrderLessThan breaks equal-priority ties by id FIFO" {
    const now: i64 = 10_000;
    const older = Request{
        .id = 1,
        .tokens = .empty,
        .last_token_id = 0,
        .is_finished = .init(false),
        .is_cancelled = .init(false),
        .visible_len = .init(0),
        .enqueued_at = now - 100,
        .prompt_tokens = 10,
        .cached_prefix_len = 0,
        .allocator = undefined,
    };
    const newer = Request{
        .id = 2,
        .tokens = .empty,
        .last_token_id = 0,
        .is_finished = .init(false),
        .is_cancelled = .init(false),
        .visible_len = .init(0),
        .enqueued_at = now - 100,
        .prompt_tokens = 10,
        .cached_prefix_len = 0,
        .allocator = undefined,
    };
    try std.testing.expectEqual(requestPriority(&older, now), requestPriority(&newer, now));
    // Ascending sort: newer (higher id) is "less" so older sits at the high end and is popped first.
    try std.testing.expect(waitingOrderLessThan(now, &newer, &older));
    try std.testing.expect(!waitingOrderLessThan(now, &older, &newer));
}

test "waitingOrderLessThan prefers higher cache priority over id" {
    const now: i64 = 10_000;
    const low_cache = Request{
        .id = 1,
        .tokens = .empty,
        .last_token_id = 0,
        .is_finished = .init(false),
        .is_cancelled = .init(false),
        .visible_len = .init(0),
        .enqueued_at = now,
        .prompt_tokens = 10,
        .cached_prefix_len = 0,
        .allocator = undefined,
    };
    const high_cache = Request{
        .id = 99,
        .tokens = .empty,
        .last_token_id = 0,
        .is_finished = .init(false),
        .is_cancelled = .init(false),
        .visible_len = .init(0),
        .enqueued_at = now,
        .prompt_tokens = 10,
        .cached_prefix_len = 50,
        .allocator = undefined,
    };
    try std.testing.expect(requestPriority(&high_cache, now) > requestPriority(&low_cache, now));
    try std.testing.expect(waitingOrderLessThan(now, &low_cache, &high_cache));
    try std.testing.expect(!waitingOrderLessThan(now, &high_cache, &low_cache));
}

test "appendToken at capacity sets cancelled flag" {
    const allocator = std.testing.allocator;
    // Small requested cap; ArrayList may round capacity up.
    const cap: usize = 3;
    var tokens: std.ArrayList(u32) = .empty;
    try tokens.ensureTotalCapacity(allocator, cap);
    defer tokens.deinit(allocator);
    const actual_cap = tokens.capacity;

    var req = testRequest(tokens, allocator);

    var i: u32 = 0;
    while (i < actual_cap) : (i += 1) {
        req.appendToken(i + 1, &[_]u32{});
        try std.testing.expect(!req.is_cancelled.load(.acquire));
    }
    try std.testing.expectEqual(actual_cap, req.tokens.items.len);
    try std.testing.expectEqual(@as(u32, @intCast(actual_cap)), req.visible_len.load(.acquire));
    try std.testing.expectEqual(@as(u32, @intCast(actual_cap)), req.last_token_id);

    // Next append must cancel without growing the buffer or mutating state.
    req.appendToken(999, &[_]u32{});
    try std.testing.expect(req.is_cancelled.load(.acquire));
    try std.testing.expectEqual(actual_cap, req.tokens.items.len);
    try std.testing.expectEqual(@as(u32, @intCast(actual_cap)), req.last_token_id);
    try std.testing.expectEqual(@as(u32, @intCast(actual_cap)), req.visible_len.load(.acquire));
}

test "elapsedSeconds large elapsed" {
    const req = Request{
        .id = 1,
        .tokens = .empty,
        .last_token_id = 0,
        .is_finished = .init(false),
        .is_cancelled = .init(false),
        .visible_len = .init(0),
        .enqueued_at = 1000,
        .prompt_tokens = 0,
        .allocator = undefined,
    };
    // 60 seconds elapsed
    try std.testing.expectEqual(@as(u32, 60), req.elapsedSeconds(61000));
    // Exact boundary
    try std.testing.expectEqual(@as(u32, 1), req.elapsedSeconds(2000));
    // Sub-second rounds down
    try std.testing.expectEqual(@as(u32, 0), req.elapsedSeconds(1999));
}

test "requestPriority older request has lower priority" {
    const now: i64 = 10000;
    const req_old = Request{
        .id = 1,
        .tokens = .empty,
        .last_token_id = 0,
        .is_finished = .init(false),
        .is_cancelled = .init(false),
        .visible_len = .init(0),
        .enqueued_at = now - 5000, // 5 seconds ago
        .prompt_tokens = 100,
        .cached_prefix_len = 0,
        .allocator = undefined,
    };
    const req_new = Request{
        .id = 2,
        .tokens = .empty,
        .last_token_id = 0,
        .is_finished = .init(false),
        .is_cancelled = .init(false),
        .visible_len = .init(0),
        .enqueued_at = now - 100, // 100ms ago
        .prompt_tokens = 100,
        .cached_prefix_len = 0,
        .allocator = undefined,
    };
    // With no cache, older request should have lower priority (more negative elapsed)
    try std.testing.expect(requestPriority(&req_old, now) < requestPriority(&req_new, now));
}

test "getStats reports queue membership on a fresh manager" {
    const allocator = std.testing.allocator;
    var metrics = Metrics{};
    var manager = try RequestManager.init(allocator, &metrics, 4, 30, null, sim_clock.testIo());
    defer manager.deinit();

    const empty = manager.getStats();
    try std.testing.expectEqual(@as(u32, 0), empty.waiting_count);
    try std.testing.expectEqual(@as(u32, 0), empty.running_count);
    try std.testing.expectEqual(@as(u32, 0), empty.completed_total);
    try std.testing.expectEqual(@as(u32, 0), empty.cancelled_total);

    const tokens = [_]u32{ 1, 2, 3, 4, 5, 6, 7, 8 };
    const req = try manager.enqueue(&tokens, 1);
    markSamplingReady(req);
    try std.testing.expectEqual(@as(u32, 1), manager.getStats().waiting_count);

    // Admission moves the request between the two queues, not into both.
    _ = manager.waiting.pop();
    try manager.running.append(allocator, req);
    const admitted = manager.getStats();
    try std.testing.expectEqual(@as(u32, 0), admitted.waiting_count);
    try std.testing.expectEqual(@as(u32, 1), admitted.running_count);
}

test "Request.deinit frees tokens" {
    const allocator = std.testing.allocator;
    var tokens: std.ArrayList(u32) = .empty;
    try tokens.ensureTotalCapacity(allocator, initial_token_capacity);
    var req = testRequest(tokens, allocator);
    req.appendToken(42, &[_]u32{});
    req.appendToken(43, &[_]u32{});
    try std.testing.expectEqual(@as(usize, 2), req.tokens.items.len);
    try std.testing.expectEqual(@as(u32, 43), req.last_token_id);
    try std.testing.expectEqual(@as(u32, 2), req.visible_len.load(.acquire));
    // deinit should not leak (testing allocator will catch leaks)
    req.deinit();
}

test "milliTimestamp follows the sim_clock override exactly" {
    // The old test only asserted the live value is > 0, which a REALTIME
    // (wall) implementation passes on every host while silently breaking
    // the scheduler's timeout math on an NTP step. The contract is that
    // milliTimestamp is monoMilli: under override both must agree exactly,
    // and a backwards wall step cannot make successive reads decrease.
    defer sim_clock.setOverrideMs(null);
    sim_clock.setOverrideMs(1_700_000_000_000);
    try std.testing.expectEqual(@as(i64, 1_700_000_000_000), milliTimestamp());
    try std.testing.expectEqual(sim_clock.milliNow(), milliTimestamp());
    sim_clock.advanceMs(250);
    try std.testing.expectEqual(@as(i64, 1_700_000_000_250), milliTimestamp());

    sim_clock.setOverrideMs(null);
    const a = milliTimestamp();
    const b = milliTimestamp();
    try std.testing.expect(b >= a);
}

test "sleepNs does not move the clock on a zero or sub-ms poll" {
    // Zero-duration and sub-millisecond sleeps must complete without moving
    // the (virtual) clock; exact advancing behaviour is pinned by the
    // override test below. The wall-clock form only checks monotonicity,
    // which is the property timeouts depend on.
    defer sim_clock.setOverrideMs(null);
    sim_clock.setOverrideMs(50_000);
    sleepNs(0);
    try std.testing.expectEqual(@as(i64, 50_000), milliTimestamp());
    sleepNs(1_000); // 1 microsecond: below the ms clock's resolution
    try std.testing.expectEqual(@as(i64, 50_000), milliTimestamp());

    sim_clock.setOverrideMs(null);
    const before = milliTimestamp();
    sleepNs(0);
    sleepNs(1_000);
    const after = milliTimestamp();
    try std.testing.expect(after >= before);
}

test "sleepNs advances under sim_clock override" {
    defer sim_clock.setOverrideMs(null);
    sim_clock.setOverrideMs(50_000);
    // A zero-duration poll must not burn virtual time: the scheduler's
    // shutdown check calls sleepNs(0) on every already-idle iteration, and a
    // virtual clock that jumped there would expire request timeouts that had
    // not actually elapsed.
    sleepNs(0);
    try std.testing.expectEqual(@as(i64, 50_000), milliTimestamp());

    sleepNs(scheduler_poll_ns); // 1ms poll
    try std.testing.expectEqual(@as(i64, 50_001), milliTimestamp());

    // Two more polls compose: the sleep is applied per call, not idempotent.
    sleepNs(scheduler_poll_ns);
    sleepNs(scheduler_poll_ns);
    try std.testing.expectEqual(@as(i64, 50_003), milliTimestamp());
}

test "sampleNextToken applies logit bias at temperature 0" {
    const allocator = std.testing.allocator;
    var logits = [_]f32{ 1.0, 5.0, 2.0 };
    var mock = MockModel{ .logits_buf = &logits };
    var model = Model.from(MockModel, &mock);

    var tokens: std.ArrayList(u32) = .empty;
    try tokens.ensureTotalCapacity(allocator, 8);
    defer tokens.deinit(allocator);

    var req = testRequest(tokens, allocator);
    req.temperature = 0;
    req.logit_bias_count = 1;
    req.logit_bias_ids[0] = 0;
    req.logit_bias_vals[0] = 10.0; // boost token 0 above greedy argmax at index 1
    req.rebuildSampler();

    // forward()'s greedy would be 1 (score 5); bias makes 0 win (1+10=11)
    const next = sampleNextToken(&req, &model, 1);
    try std.testing.expectEqual(@as(u32, 0), next);
}

test "rebuildSampler registers only the processors sampleNextToken does not apply itself" {
    // min_p and xtc are applied by the explicit calls at the end of
    // sampleNextToken, so the stack must not carry them: a registered copy
    // would mutate the logits a second time and draw the PRNG twice per token.
    var req = testRequest(.empty, std.testing.allocator);
    defer req.deinit();
    req.min_p = 0.1;
    req.xtc_probability = 0.5;
    req.rebuildSampler();
    try std.testing.expectEqual(@as(u8, 0), req.sampler.len);

    // The processors sampleNextToken leaves to the stack are registered, in
    // the order Stack.apply runs them.
    req.logit_bias_count = 1;
    req.repetition_penalty = 1.1;
    req.dry_multiplier = 0.5;
    req.frequency_penalty = 0.1;
    req.rebuildSampler();
    try std.testing.expectEqual(@as(u8, 4), req.sampler.len);
    try std.testing.expectEqual(sampler_stack.Kind.bias, req.sampler.kinds[0]);
    try std.testing.expectEqual(sampler_stack.Kind.repeat, req.sampler.kinds[1]);
    try std.testing.expectEqual(sampler_stack.Kind.dry, req.sampler.kinds[2]);
    try std.testing.expectEqual(sampler_stack.Kind.penalties, req.sampler.kinds[3]);
}

test "sampleNextToken applies min_p on the sampling branch" {
    const allocator = std.testing.allocator;
    var logits = [_]f32{ 10.0, 0.0, -5.0 };
    var mock = MockModel{ .logits_buf = &logits };
    var model = Model.from(MockModel, &mock);

    var tokens: std.ArrayList(u32) = .empty;
    try tokens.ensureTotalCapacity(allocator, 8);
    defer tokens.deinit(allocator);

    var req = testRequest(tokens, allocator);
    req.temperature = 1.0;
    req.min_p = 0.5; // keeps logit 10, masks 0 and -5
    req.rebuildSampler();
    try std.testing.expectEqual(@as(u32, 0), sampleNextToken(&req, &model, 1));
}

// Mock model for testing
const MockModel = struct {
    const MockBackend = struct {
        pub fn setThreadContext(_: *MockBackend) void {}
    };
    be: MockBackend = .{},
    eos_token_id: u32 = 1,
    vocab_size: u32 = 1000,
    n_layers: u32 = 12,
    n_embd: u32 = 768,
    n_head: u32 = 12,
    n_head_kv: u32 = 12,
    kv_seq_len: usize = 0,
    logits_buf: []f32 = &.{},
    /// First token passed to forward, for tests that check prompt order.
    first_forwarded: ?u32 = null,
    // Vision fields Model.from wires to setImageEmbeddings. forward advances
    // visual_token_idx per pad token, as a real model consumes one embedding.
    image_embeddings: ?[]const f32 = null,
    n_visual_tokens: u32 = 0,
    image_pad_token_id: u32 = 0,
    visual_token_idx: u32 = 0,
    /// Recurrent-state size `ssmStateBytes` reports; 0 = attention-only.
    ssm_bytes: usize = 0,
    /// resetCache calls.
    resets: u32 = 0,

    pub fn forward(self: *MockModel, token: u32) !u32 {
        if (self.first_forwarded == null) self.first_forwarded = token;
        if (self.image_embeddings != null and token == self.image_pad_token_id) self.visual_token_idx += 1;
        return 42; // Return dummy token
    }

    pub fn prefill(self: *MockModel, token_ids: []const u32) !u32 {
        var last: u32 = 0;
        for (token_ids) |tid| last = self.forward(tid) catch return error.Cancelled;
        return last;
    }

    pub fn resetCache(self: *MockModel) void {
        self.resets += 1;
    }

    pub fn ssmStateBytes(self: *const MockModel) usize {
        return self.ssm_bytes;
    }

    pub fn cancel(_: *MockModel) void {}

    pub fn getBlockTable(_: *MockModel) []const u32 {
        return &[_]u32{};
    }
};

test "fuzz: all scheduler functions" {
    try std.testing.fuzz({}, struct {
        fn f(_: void, smith: *std.testing.Smith) !void {
            const allocator = std.testing.allocator;

            // --- Request.elapsedSeconds ---
            const enqueued_at: i64 = @intCast(smith.valueWithHash(u32, 0));
            const now_offset: i64 = @intCast(smith.valueWithHash(u32, 1));
            const now = enqueued_at +% now_offset;
            const req_const = Request{
                .id = smith.valueWithHash(u64, 2),
                .tokens = .empty,
                .last_token_id = 0,
                .is_finished = .init(false),
                .is_cancelled = .init(false),
                .visible_len = .init(0),
                .enqueued_at = enqueued_at,
                .prompt_tokens = 0,
                .allocator = undefined,
            };
            const elapsed = req_const.elapsedSeconds(now);
            // Must not overflow: result is always a valid u32
            try std.testing.expect(elapsed <= std.math.maxInt(u32));

            // --- Request.appendToken + Request.deinit ---
            var tokens: std.ArrayList(u32) = .empty;
            try tokens.ensureTotalCapacity(allocator, initial_token_capacity);
            var req = testRequest(tokens, allocator);
            req.id = smith.valueWithHash(u64, 3);
            defer req.deinit(); // exercises Request.deinit

            const token = smith.valueWithHash(u32, 4);
            const eog_val = smith.valueWithHash(u32, 5);
            const eog_ids = [_]u32{eog_val};
            req.appendToken(token, &eog_ids);
            // After append: either finished (token == eog) or token was appended
            if (token == eog_val) {
                try std.testing.expect(req.is_finished.load(.acquire));
            } else {
                try std.testing.expect(req.tokens.items.len <= initial_token_capacity);
            }

            // --- SchedulerStats (pub struct) ---
            const stats = SchedulerStats{
                .waiting_count = smith.valueWithHash(u32, 6),
                .running_count = smith.valueWithHash(u32, 7),
                .completed_total = smith.valueWithHash(u32, 8),
                .cancelled_total = smith.valueWithHash(u32, 9),
            };
            // Fields must round-trip
            try std.testing.expectEqual(smith.valueWithHash(u32, 6), stats.waiting_count);

            // --- RequestManager.init + getStats + enqueue + step + deinit ---
            var metrics = Metrics{};
            const batch_size = @as(usize, @intCast((smith.valueWithHash(u8, 10) % 8))) + 1;
            const timeout = @as(u32, smith.valueWithHash(u16, 11)) + 1;
            var manager = RequestManager.init(allocator, &metrics, batch_size, timeout, null, sim_clock.testIo()) catch return;
            defer manager.deinit(); // exercises RequestManager.deinit

            // RequestManager.getStats
            const mgr_stats = manager.getStats();
            try std.testing.expectEqual(@as(u32, 0), mgr_stats.waiting_count);
            try std.testing.expectEqual(@as(u32, 0), mgr_stats.running_count);

            // RequestManager.enqueue with random prompt length
            const prompt_len = @as(usize, @intCast(smith.valueWithHash(u8, 12) % 16)) + 1;
            var prompt_buf: [16]u32 = undefined;
            for (0..prompt_len) |pi| {
                prompt_buf[pi] = smith.valueWithHash(u32, @intCast(13 + pi));
            }
            _ = manager.enqueue(prompt_buf[0..prompt_len], smith.valueWithHash(u64, 14)) catch return;
            // Publish sampling so step can admit (mirrors configureSchedulerSampling).
            if (manager.waiting.last()) |last_req| {
                last_req.sampling_ready.store(true, .release);
            }

            const after_enqueue = manager.getStats();
            try std.testing.expectEqual(@as(u32, 1), after_enqueue.waiting_count);

            // RequestManager.step (uses MockModel)
            var mock_model = MockModel{};
            var model = Model.from(MockModel, &mock_model);
            const step_eog = [_]u32{smith.valueWithHash(u32, 30)};
            manager.step(&model, &step_eog) catch return;

            // After step: the admitted request must be running, none waiting.
            // (Serialized admission: step admits at most one while KV is
            // single-sequence — see the deterministic step tests.)
            const after_step = manager.getStats();
            try std.testing.expectEqual(@as(u32, 0), after_step.waiting_count);
            try std.testing.expectEqual(@as(u32, 1), after_step.running_count);

            // --- runSchedulerLoop (comptime reference check) ---
            // Cannot run the loop (it blocks until shutdown), so verify linkage
            comptime {
                _ = &runSchedulerLoop;
            }
        }
    }.f, .{});
}

test "firstFreeSlot hands out each sequence once" {
    // Two running requests must never be given the same slot: they would
    // write the same cache and corrupt each other silently, which is the
    // whole reason admission was serialized before.
    var mask: u64 = 0;
    const slots: usize = 4;
    for (0..slots) |expect| {
        const got = firstFreeSlot(mask, slots) orelse return error.TestUnexpectedResult;
        try std.testing.expectEqual(@as(u32, @intCast(expect)), got);
        mask |= @as(u64, 1) << @intCast(got);
    }
    // All taken.
    try std.testing.expect(firstFreeSlot(mask, slots) == null);

    // Releasing the middle one makes exactly that slot available again.
    mask &= ~(@as(u64, 1) << 1);
    try std.testing.expectEqual(@as(?u32, 1), firstFreeSlot(mask, slots));
}

test "firstFreeSlot respects the model's slot count and the bitmask width" {
    // A model with one sequence only ever yields slot 0.
    try std.testing.expectEqual(@as(?u32, 0), firstFreeSlot(0, 1));
    try std.testing.expect(firstFreeSlot(1, 1) == null);
    // Never past the mask width, whatever the model claims.
    try std.testing.expect(firstFreeSlot(std.math.maxInt(u64), 1000) == null);
    try std.testing.expectEqual(@as(?u32, 63), firstFreeSlot(std.math.maxInt(u64) >> 1, 1000));
}

test "admissionLimit serializes a single-sequence model and opens up a multi-slot one" {
    const model_mod = @import("../models/model.zig");
    var mock = model_mod.SchedulerSlotMock{ .slots = 1 };
    var one = model_mod.Model.from(model_mod.SchedulerSlotMock, &mock);
    // One sequence: still one at a time, however large the batch size.
    try std.testing.expectEqual(@as(usize, 1), admissionLimit(&one, 8));
    try std.testing.expectEqual(@as(usize, 1), admissionLimit(&one, 1));

    var multi_mock = model_mod.SchedulerSlotMock{ .slots = 4 };
    var multi = model_mod.Model.from(model_mod.SchedulerSlotMock, &multi_mock);
    // Several sequences: the batch size becomes the binding limit.
    try std.testing.expectEqual(@as(usize, 4), admissionLimit(&multi, 8));
    try std.testing.expectEqual(@as(usize, 2), admissionLimit(&multi, 2));
    // And the model's count binds when it is the smaller of the two.
    var big_mock = model_mod.SchedulerSlotMock{ .slots = 3 };
    var big = model_mod.Model.from(model_mod.SchedulerSlotMock, &big_mock);
    try std.testing.expectEqual(@as(usize, 3), admissionLimit(&big, 64));
}
