//! N-gram speculative decoding: propose continuation tokens from output history.
//!
//! Searches the generated token history for n-gram matches of the most recent
//! tokens. When a match is found, the tokens that followed that match in history
//! are proposed as draft tokens for tree verification.
//!
//! Zero overhead, no draft model, no extra forward passes for drafting.
//! Works best for repetitive text: code, lists, structured output, templates.
//!
//! Inspired by vLLM's n-gram speculative decoding (v0.10.1).

const std = @import("std");

/// Maximum number of tokens retained in the per-request history ring buffer.
/// When full, the oldest half is discarded to make room (amortized O(1) push).
const history_capacity: usize = 2048;
/// Minimum n-gram length to search for when proposing draft tokens.
/// Shorter n-grams produce too many false matches.
const min_ngram: usize = 3;
/// Maximum n-gram length to search for. The search starts at max_ngram and
/// falls back to shorter lengths, so longer values prefer higher-quality matches.
pub const max_ngram: usize = 10;

/// Append `token` to a fixed-capacity history buffer. When full, keep the most
/// recent half to make room (amortized O(1) push). Shared by NgramState,
/// SharedNgramPool, and SuffixState, which all compact identically.
fn historyPush(history: []u32, len: *usize, token: u32) void {
    std.debug.assert(history.len > 0);
    std.debug.assert(len.* <= history.len);
    if (len.* < history.len) {
        history[len.*] = token;
        len.* += 1;
    } else {
        const keep = history.len / 2;
        @memmove(history[0..keep], history[history.len - keep ..]);
        @memset(history[keep..], 0);
        len.* = keep;
        history[len.*] = token;
        len.* += 1;
    }
    std.debug.assert(len.* > 0);
    std.debug.assert(len.* <= history.len);
}

/// Latest earlier occurrence of `pattern` in `hist` that leaves at least one
/// continuation token. Returns the index where that continuation begins, or null.
///
/// Searches `hist[0 .. hist.len - pattern.len]` from the right so recency wins.
/// Bounded: `pos` walks from `hist.len - pattern.len - 1` down to 0.
/// Returns the continuation index `pos + pattern.len` (always > 0 and
/// < hist.len) when the latest match has a following token, else null.
///
/// The scan jumps candidate positions with `nextCandidate`, which skips
/// positions whose first token cannot start `pattern`. For patterns whose
/// first token repeats (e.g. all same token) no position is skipped, so the
/// worst case stays the same rightmost scan.
fn findLatestContinuation(hist: []const u32, pattern: []const u32) ?usize {
    const n = pattern.len;
    if (n == 0) return null;
    if (hist.len < n + 1) return null;
    const first = pattern[0];
    var pos: usize = hist.len - n;
    while (pos > 0) {
        pos = std.mem.findScalarLast(u32, hist[0..pos], first) orelse return null;
        if (n == 1 or std.mem.eql(u32, hist[pos .. pos + n], pattern)) {
            const cont_pos = pos + n;
            std.debug.assert(cont_pos > 0);
            std.debug.assert(cont_pos < hist.len);
            return cont_pos;
        }
    }
    return null;
}

/// Copy up to `max_draft` tokens from `hist[cont_pos..]` into `out`.
fn copyContinuation(hist: []const u32, cont_pos: usize, max_draft: usize, out: []u32) usize {
    std.debug.assert(cont_pos < hist.len);
    const avail = hist.len - cont_pos;
    const n_out = @min(@min(avail, max_draft), out.len);
    @memcpy(out[0..n_out], hist[cont_pos..][0..n_out]);
    return n_out;
}

/// Find the continuation index of the longest suffix match (length in `[min_n, max_n]`)
/// between the tail of `query` and an earlier position in `hist` in a single
/// backward pass. Recency breaks ties within the same match length.
/// `self_match_excluded`: when true (`hist` aliases `query`), skips the final
/// position `hist.len - 1` (already excluded since `end <= hist.len - 2`).
fn findLongestContinuation(hist: []const u32, query: []const u32, min_n: usize, max_n: usize) ?struct { cont_pos: usize, match_len: usize } {
    if (hist.len < min_n + 1 or query.len < min_n) return null;
    const cap_n = @min(max_n, @min(query.len, hist.len - 1));
    const last = query[query.len - 1];
    const prev = query[query.len - 2];

    var best_len: usize = 0;
    var best_cont: usize = 0;
    // end is the index in hist aligned with query[query.len - 1].
    // Need end + 1 < hist.len (continuation exists) and end + 1 >= min_n.
    var pos: usize = hist.len - 1;
    while (pos > min_n - 1) {
        const end = std.mem.findScalarLast(u32, hist[min_n - 1 .. pos], last) orelse break;
        const abs_end = (min_n - 1) + end;
        pos = abs_end;
        if (hist[abs_end - 1] != prev) continue;
        var m: usize = 2;
        const limit = @min(cap_n, abs_end + 1);
        while (m < limit and hist[abs_end - m] == query[query.len - 1 - m]) : (m += 1) {}
        if (m >= min_n and m > best_len) {
            best_len = m;
            best_cont = abs_end + 1;
            if (m == cap_n) break;
        }
    }
    if (best_len == 0) return null;
    return .{ .cont_pos = best_cont, .match_len = best_len };
}

/// N-gram proposal state. Maintains a ring buffer of generated tokens.
pub const NgramState = struct {
    history: [history_capacity]u32 = undefined,
    len: usize = 0,

    /// Record a generated token.
    pub fn push(self: *NgramState, token: u32) void {
        historyPush(&self.history, &self.len, token);
    }

    /// Propose up to `max_draft` continuation tokens based on n-gram matching.
    /// Returns the number of proposed tokens written to `out`.
    pub fn propose(self: *const NgramState, max_draft: usize, out: []u32) usize {
        if (self.len < min_ngram + 1 or max_draft == 0) return 0;
        std.debug.assert(self.len <= self.history.len);

        const hist = self.history[0..self.len];
        const match = findLongestContinuation(hist, hist, min_ngram, max_ngram) orelse return 0;
        return copyContinuation(hist, match.cont_pos, max_draft, out);
    }
};

/// Shared n-gram pool for server mode: all concurrent requests contribute to
/// and draw from a single global token history.  When a slot generates a token
/// it calls SharedNgramPool.push(); when drafting it searches both its own
/// NgramState AND the shared pool, taking whichever gives a longer match.
///
/// Inspired by llama.cpp ngram-mod (PR #19164): a shared pool means concurrent
/// requests on similar content benefit from each other's history for free.
///
/// Thread-safety: guarded by a `std.atomic.Mutex` spinlock.
///
/// Not on a token hot path today: `--serve --spec-mode ngram` creates
/// `global_pool` but server slots never speculate, so they only `clear` it,
/// and the CLI speculative loop runs with `global_pool == null`. Before a
/// server slot pushes per token, batch the pushes per round or replace the
/// lock (AGENTS.md: no locks on the token path).
pub const SharedNgramPool = struct {
    /// Maximum number of tokens in the shared pool ring buffer (~32 KB).
    /// Larger than the per-request history (2048 tokens, ~8 KB) so cross-request
    /// matches span more context.
    const pool_capacity: usize = 8192;

    history: [pool_capacity]u32 = undefined,
    len: usize = 0,
    mu: std.atomic.Mutex = .unlocked,

    fn lock(self: *SharedNgramPool) void {
        while (!self.mu.tryLock()) std.atomic.spinLoopHint();
    }
    fn unlock(self: *SharedNgramPool) void {
        self.mu.unlock();
    }

    /// Wipe shared token history so prior requests' tokens are not retained
    /// across idle periods or explicit clear.
    pub fn clear(self: *SharedNgramPool) void {
        self.lock();
        defer self.unlock();
        @memset(&self.history, 0);
        self.len = 0;
    }

    /// Record a generated token into the shared pool.
    pub fn push(self: *SharedNgramPool, token: u32) void {
        self.lock();
        defer self.unlock();
        historyPush(&self.history, &self.len, token);
    }

    /// Propose continuation tokens from shared history given the current tail.
    /// `tail` is the most recent tokens (the n-gram query); writes into `out`.
    /// Returns number of tokens proposed (0 if no match).
    ///
    /// Runs the single-pass search directly on the pool history under the
    /// spinlock to avoid a 32 KiB stack snapshot copy on every call.
    pub fn propose(self: *SharedNgramPool, tail: []const u32, max_draft: usize, out: []u32) usize {
        if (tail.len < min_ngram or max_draft == 0) return 0;

        self.lock();
        defer self.unlock();
        if (self.len < min_ngram + 1) return 0;

        const hist = self.history[0..self.len];
        const match = findLongestContinuation(hist, tail, min_ngram, max_ngram) orelse return 0;
        return copyContinuation(hist, match.cont_pos, max_draft, out);
    }
};

/// Global singleton for server mode.  Created once at server start; null in CLI mode.
pub var global_pool: ?SharedNgramPool = null;

/// Suffix Decoding: exact suffix matching with dynamic speculation depth.
///
/// vLLM-style suffix decoding (https://docs.vllm.ai/en/latest/features/speculative_decoding/suffix/):
/// - Maintains a per-request token history (10k tokens)
/// - Finds the LONGEST suffix of the current context that exists earlier in the history
/// - Longer matches -> deeper speculation (up to `max_k`)
/// - No draft model required; zero overhead beyond cache lookups
///
/// Dynamic depth: k = `max_k` * min(1, quality + 0.2) where quality ramps 0 at
/// `min_suffix` to 1 at `max_suffix`, floored at 1 token.
pub const SuffixState = struct {
    const cache_capacity: usize = 10_000;
    const min_suffix: usize = 2; // minimum suffix length to attempt
    const max_suffix: usize = 32; // maximum suffix length to search
    const default_max_k: usize = 96; // vLLM default max tree depth
    const hash_buckets: usize = 2048; // power of two
    const hash_mask: usize = hash_buckets - 1;
    const max_chain_probes: usize = 512;

    history: []u32,
    /// Open-chaining bigram index: `head[hash2(tok[i-1], tok[i])]` holds the
    /// latest end index `i`, and `prev[i]` links to the preceding occurrence.
    head: []i32,
    prev: []i32,
    len: usize = 0,
    max_k: usize = default_max_k,
    allocator: std.mem.Allocator,

    inline fn hashBigram(a: u32, b: u32) usize {
        const h = (a *% 0x9E3779B1) ^ (b *% 0x85EBCA77);
        return @as(usize, h ^ (h >> 16)) & hash_mask;
    }

    fn indexEnd(self: *SuffixState, end: usize) void {
        if (end == 0) {
            self.prev[0] = -1;
            return;
        }
        const bucket = hashBigram(self.history[end - 1], self.history[end]);
        self.prev[end] = self.head[bucket];
        self.head[bucket] = @intCast(end);
    }

    fn rebuildIndex(self: *SuffixState) void {
        @memset(self.head, -1);
        @memset(self.prev, -1);
        for (1..self.len) |end| {
            self.indexEnd(end);
        }
    }

    /// Allocate the suffix token cache (cache_capacity entries) and its bigram index.
    /// Caller owns the result.
    pub fn init(allocator: std.mem.Allocator) std.mem.Allocator.Error!SuffixState {
        const history = try allocator.alloc(u32, cache_capacity);
        errdefer allocator.free(history);
        const head = try allocator.alloc(i32, hash_buckets);
        errdefer allocator.free(head);
        const prev = try allocator.alloc(i32, cache_capacity);
        @memset(head, -1);
        @memset(prev, -1);
        return SuffixState{
            .history = history,
            .head = head,
            .prev = prev,
            .allocator = allocator,
        };
    }

    /// Free the suffix cache. Safe to call multiple times,
    /// subsequent calls are no-ops after the first free.
    pub fn deinit(self: *SuffixState) void {
        if (self.history.len == 0) return;
        @memset(self.history, 0);
        @memset(self.head, 0);
        @memset(self.prev, 0);
        self.allocator.free(self.history);
        self.allocator.free(self.head);
        self.allocator.free(self.prev);
        self.history = &.{};
        self.head = &.{};
        self.prev = &.{};
        self.len = 0;
    }

    /// Add a generated token to the suffix cache.
    pub fn push(self: *SuffixState, token: u32) void {
        const compacted = self.len >= self.history.len;
        historyPush(self.history, &self.len, token);
        if (compacted) {
            self.rebuildIndex();
        } else {
            self.indexEnd(self.len - 1);
        }
    }

    /// Propose up to `max_draft` tokens using suffix matching.
    /// Returns both the number proposed AND the effective match length
    /// (used to compute dynamic k: longer match -> more draft tokens).
    fn proposeWithDepth(self: *const SuffixState, max_draft: usize, out: []u32) struct { n: usize, match_len: usize } {
        if (self.len < min_suffix + 1 or max_draft == 0) return .{ .n = 0, .match_len = 0 };
        std.debug.assert(self.len <= self.history.len);

        const hist = self.history[0..self.len];
        const max_n = @min(max_suffix, self.len - 1);
        const last = hist[self.len - 1];
        const prev_tok = hist[self.len - 2];

        const bucket = hashBigram(prev_tok, last);
        var cur = self.head[bucket];
        var best_len: usize = 0;
        var best_cont: usize = 0;
        var probes: usize = 0;
        while (cur >= 0 and probes < max_chain_probes) : (probes += 1) {
            const end: usize = @intCast(cur);
            cur = self.prev[end];
            // Skip self-match at the tail and positions too short for min_suffix.
            if (end >= self.len - 1 or end < min_suffix - 1) continue;
            if (hist[end] != last or hist[end - 1] != prev_tok) continue;
            var m: usize = 2;
            const limit = @min(max_n, end + 1);
            while (m < limit and hist[end - m] == hist[self.len - 1 - m]) : (m += 1) {}
            if (m >= min_suffix and m > best_len) {
                best_len = m;
                best_cont = end + 1;
                if (m == max_n) break;
            }
        }
        if (best_len == 0) return .{ .n = 0, .match_len = 0 };
        return .{ .n = copyContinuation(hist, best_cont, max_draft, out), .match_len = best_len };
    }

    /// Propose tokens and compute dynamic speculation depth.
    /// Depth scales with match quality: `max_k` * min(1, quality + 0.2) where
    /// quality is 0 at `min_suffix` and 1 at `max_suffix`, floored at 1 token.
    pub fn propose(self: *const SuffixState, out: []u32) usize {
        const result = self.proposeWithDepth(self.max_k, out);
        if (result.n == 0) return 0;
        // Dynamic depth: scale proposed count by match quality.
        // Saturate: match_len < min_suffix (e.g. no match) must not underflow
        // `result.match_len - min_suffix` into a huge usize → quality ~ huge →
        // always propose full max_k. Clamp quality to [0,1] so the result is
        // 0.2*max_k, the intended degraded depth.
        const match_len_sat = if (result.match_len > min_suffix) result.match_len - min_suffix else 0;
        const quality = @as(f32, @floatFromInt(match_len_sat)) /
            @as(f32, @floatFromInt(max_suffix - min_suffix));
        const quality_clamped = @min(1.0, @max(0.0, quality));
        const dynamic_k: usize = @intFromFloat(@floor(@as(f32, @floatFromInt(self.max_k)) * @min(1.0, quality_clamped + 0.2)));
        return @min(result.n, @max(1, dynamic_k));
    }
};

test "suffix propose basic" {
    var s = try SuffixState.init(std.testing.allocator);
    defer s.deinit();

    // Sequence: [10,20,30,40,10,20], last 2 tokens "10,20" appear at pos 0.
    // Suffix matching should find hist[0..2] matches hist[4..6], propose hist[2..4] = [30,40].
    const tokens = [_]u32{ 10, 20, 30, 40, 10, 20 };
    for (tokens) |t| s.push(t);

    var draft: [8]u32 = undefined;
    const n = s.propose(&draft);
    // Suffix "10 20" (last 2) matches at pos 0 → propose "30 40"
    try std.testing.expect(n >= 1);
    try std.testing.expect(n <= s.max_k);
    try std.testing.expect(draft[0] == 30);
}

test "suffix no match" {
    var s = try SuffixState.init(std.testing.allocator);
    defer s.deinit();

    // History with no suffix match for current tail
    for ([_]u32{ 1, 2, 3, 4 }) |t| s.push(t);
    // Current tail (from history last 2 = "3 4"), no match earlier
    var draft: [4]u32 = undefined;
    const n = s.propose(&draft);
    try std.testing.expect(n == 0);
}

test "suffix propose finds late overlapping alignment" {
    var s = try SuffixState.init(std.testing.allocator);
    defer s.deinit();

    // [9,8,7,5,5,5]: suffix "5 5" matches at index 3. Starting the scan at
    // search_end - n skipped that slot and reported no match.
    const tokens = [_]u32{ 9, 8, 7, 5, 5, 5 };
    for (tokens) |t| s.push(t);
    var draft: [8]u32 = undefined;
    const result = s.proposeWithDepth(8, &draft);
    try std.testing.expectEqual(@as(usize, 1), result.n);
    try std.testing.expectEqual(@as(u32, 5), draft[0]);
    try std.testing.expectEqual(@as(usize, 2), result.match_len);
}

test "findLatestContinuation late overlapping alignment" {
    const hist = [_]u32{ 9, 8, 7, 5, 5, 5 };
    const pattern = [_]u32{ 5, 5 };
    const cont = findLatestContinuation(&hist, &pattern) orelse return error.NoMatch;
    try std.testing.expectEqual(@as(usize, 5), cont);
    try std.testing.expectEqual(@as(u32, 5), hist[cont]);
}

test "shared pool clear resets len" {
    var pool = SharedNgramPool{};
    for ([_]u32{ 10, 20, 30, 40, 50 }) |t| pool.push(t);
    try std.testing.expect(pool.len == 5);
    pool.clear();
    try std.testing.expect(pool.len == 0);
    for (pool.history) |tok| try std.testing.expectEqual(@as(u32, 0), tok);
    // After clear, propose returns nothing (empty pool).
    var draft: [4]u32 = undefined;
    const n = pool.propose(&[_]u32{ 10, 20, 30 }, 4, &draft);
    try std.testing.expectEqual(@as(usize, 0), n);
}

test "shared pool compaction zeros discarded tokens" {
    var pool = SharedNgramPool{};
    const cap = SharedNgramPool.pool_capacity;
    var i: u32 = 1;
    while (i <= cap + 1) : (i += 1) pool.push(i);
    const keep = cap / 2;
    try std.testing.expectEqual(keep + 1, pool.len);
    for (pool.history[pool.len..]) |tok| try std.testing.expectEqual(@as(u32, 0), tok);
}

test "shared pool propose finds late alignment" {
    // Regression: search used `pos + n <= hist.len - n`, which skipped the only
    // valid match near the end of a short history (e.g. pattern at index 3 of 7).
    var pool = SharedNgramPool{};
    for ([_]u32{ 1, 2, 3, 4, 5, 6, 7 }) |t| pool.push(t);
    const tail = [_]u32{ 4, 5, 6 }; // min_ngram = 3
    var draft: [4]u32 = undefined;
    const n = pool.propose(&tail, 2, &draft);
    try std.testing.expectEqual(@as(usize, 1), n);
    try std.testing.expectEqual(@as(u32, 7), draft[0]);
}

test "fuzz: SuffixState" {
    try std.testing.fuzz({}, struct {
        fn f(_: void, smith: *std.testing.Smith) !void {
            var s = try SuffixState.init(std.testing.allocator);
            defer s.deinit();

            const n_push = smith.valueWithHash(u8, 0);
            for (0..n_push) |i| {
                s.push(smith.valueWithHash(u32, @as(u32, @truncate(i)) +% 100));
            }
            var draft: [32]u32 = undefined;
            const n = s.propose(&draft);
            try std.testing.expect(n <= s.max_k);
        }
    }.f, .{});
}

test "ngram basic proposal" {
    var state = NgramState{};

    // Push a repeating pattern: 1 2 3 4 5 1 2 3 4 5 1 2 3
    const tokens = [_]u32{ 1, 2, 3, 4, 5, 1, 2, 3, 4, 5, 1, 2, 3 };
    for (tokens) |t| state.push(t);

    var draft: [8]u32 = undefined;
    const n = state.propose(5, &draft);

    // Last 8 tokens "1 2 3 4 5 1 2 3" match hist[0..8] → propose hist[8..13] = "4 5 1 2 3"
    try std.testing.expectEqual(@as(usize, 5), n);
    try std.testing.expectEqual(@as(u32, 4), draft[0]);
    try std.testing.expectEqual(@as(u32, 5), draft[1]);
    try std.testing.expectEqual(@as(u32, 1), draft[2]);
    try std.testing.expectEqual(@as(u32, 2), draft[3]);
    try std.testing.expectEqual(@as(u32, 3), draft[4]);
}

test "ngram no match" {
    var state = NgramState{};
    const tokens = [_]u32{ 1, 2, 3, 4, 5 };
    for (tokens) |t| state.push(t);

    var draft: [8]u32 = undefined;
    const n = state.propose(5, &draft);
    try std.testing.expectEqual(@as(usize, 0), n);
}

test "ngram short history" {
    var state = NgramState{};
    state.push(1);
    state.push(2);

    var draft: [8]u32 = undefined;
    const n = state.propose(5, &draft);
    try std.testing.expectEqual(@as(usize, 0), n);
}

test "fuzz: all ngram functions" {
    try std.testing.fuzz({}, struct {
        fn f(_: void, smith: *std.testing.Smith) !void {
            var state = NgramState{};

            // push: fill state with random tokens
            const num_pushes = smith.valueWithHash(u8, 0) | 4; // at least 4
            for (0..num_pushes) |i| {
                const token = smith.valueWithHash(u32, @truncate(i));
                state.push(token);
                // Invariant: len never exceeds capacity
                try std.testing.expect(state.len <= history_capacity);
            }

            // push: verify len is correct (capped by capacity)
            try std.testing.expect(state.len > 0);

            // propose: call with random max_draft
            var draft: [64]u32 = undefined;
            const max_draft = smith.valueWithHash(u8, 100) % 64;
            const n = state.propose(max_draft, &draft);

            // Invariant: proposed count never exceeds max_draft or output buffer
            try std.testing.expect(n <= max_draft);
            try std.testing.expect(n <= draft.len);

            // propose: with zero max_draft always returns 0
            const n_zero = state.propose(0, &draft);
            try std.testing.expect(n_zero == 0);

            // push: force ring buffer wrap by pushing beyond capacity
            var state2 = NgramState{};
            for (0..history_capacity + 10) |i| {
                state2.push(smith.valueWithHash(u32, @as(u32, @truncate(i)) +% 0xBEEF));
                try std.testing.expect(state2.len <= history_capacity);
            }

            // propose: on wrapped state still returns bounded result
            const n2 = state2.propose(8, draft[0..8]);
            try std.testing.expect(n2 <= 8);
        }
    }.f, .{});
}

/// Lookahead decoding (Jacobi/lookahead method, Fu et al. 2024).
///
/// Maintains a lookahead window of W branches, each of length N.
/// At each step, all W×N draft tokens are proposed simultaneously and verified
/// in one target forward pass. Unlike n-gram, lookahead generates NOVEL tokens
/// via parallel sampling rather than replaying history.
///
/// Algorithm (simplified):
///   Window W = 5 branches (`n_branches`), each holding up to N = 16 tokens (`max_window`)
///   1. Each branch advances: branch[i] = sample(target(branch[i][-1])) × N times
///   2. Check if any n-gram in the window matches the current context suffix
///   3. If match: propose that branch as draft tokens (up to N tokens)
///   4. If no match: fall back to single-token decode
///
/// In practice, lookahead gives lower acceptance than EAGLE but higher than n-gram,
/// since branches explore the likely continuation space rather than pure repetition.
pub const LookaheadState = struct {
    pub const max_branches: usize = 7;
    pub const max_window: usize = 16;
    const lookahead_min_match: usize = 2;
    /// Longest branch prefix `findMatch` compares against the context tail.
    const lookahead_max_match: usize = 5;

    /// Each branch is a sequence of candidate tokens generated by lookahead.
    branches: [max_branches][max_window]u32 = undefined,
    branch_len: [max_branches]usize = @splat(0),
    n_branches: usize = 5,

    /// Seed branches with continuations from an initial token set.
    /// Called after prefill; branch i starts from `history[history.len - n + i]`,
    /// where n = min(n_branches, history.len).
    pub fn seed(self: *LookaheadState, history: []const u32) void {
        std.debug.assert(self.n_branches <= max_branches);
        const n = @min(self.n_branches, history.len);
        for (0..n) |i| {
            self.branches[i][0] = history[history.len - n + i];
            self.branch_len[i] = 1;
        }
    }

    /// Advance all branches by one token (caller provides next tokens per branch).
    pub fn advance(self: *LookaheadState, next_tokens: []const u32) void {
        std.debug.assert(self.n_branches <= max_branches);
        const n = @min(next_tokens.len, self.n_branches);
        for (0..n) |i| {
            const bl = self.branch_len[i];
            if (bl < max_window) {
                self.branches[i][bl] = next_tokens[i];
                self.branch_len[i] = bl + 1;
            } else {
                // Shift branch left, append new token
                @memmove(self.branches[i][0 .. max_window - 1], self.branches[i][1..max_window]);
                self.branches[i][max_window - 1] = next_tokens[i];
            }
        }
    }

    /// Try to find an n-gram match between any branch and the current context tail.
    /// Returns the matched branch index and match length, or null if no match.
    pub fn findMatch(self: *const LookaheadState, context_tail: []const u32) ?struct { branch: usize, match_len: usize } {
        std.debug.assert(self.n_branches <= max_branches);
        if (context_tail.len < lookahead_min_match) return null;
        var best_branch: usize = 0;
        var best_len: usize = 0;
        for (0..self.n_branches) |b| {
            const br = self.branches[b][0..self.branch_len[b]];
            if (br.len < lookahead_min_match) continue;
            // Try longest suffix match
            var n: usize = @min(lookahead_max_match, @min(context_tail.len, br.len));
            while (n >= lookahead_min_match) : (n -= 1) {
                const tail = context_tail[context_tail.len - n ..];
                if (std.mem.eql(u32, br[0..n], tail)) {
                    if (n > best_len) {
                        best_len = n;
                        best_branch = b;
                    }
                    break;
                }
            }
        }
        if (best_len < lookahead_min_match) return null;
        return .{ .branch = best_branch, .match_len = best_len };
    }

    /// Copy continuation tokens from a matched branch into the draft buffer.
    /// Returns number of tokens copied (tokens AFTER the matched prefix).
    pub fn proposeContinuation(self: *const LookaheadState, branch: usize, match_len: usize, max_draft: usize, out: []u32) usize {
        std.debug.assert(branch < self.n_branches);
        std.debug.assert(branch < max_branches);
        const br = self.branches[branch][0..self.branch_len[branch]];
        if (match_len >= br.len) return 0;
        const start = match_len;
        const avail = br.len - start;
        const n = @min(@min(avail, max_draft), out.len);
        @memcpy(out[0..n], br[start..][0..n]);
        return n;
    }
};

test "lookahead seed and match" {
    var ls = LookaheadState{};
    ls.seed(&[_]u32{ 1, 2, 3, 4, 5 });
    // Branch 0 starts with token 1, branch 1 with 2, etc.
    try std.testing.expectEqual(@as(u32, 1), ls.branches[0][0]);
    try std.testing.expectEqual(@as(u32, 3), ls.branches[2][0]);

    // Advance branches
    ls.advance(&[_]u32{ 10, 20, 30, 40, 50 });
    try std.testing.expectEqual(@as(usize, 2), ls.branch_len[0]);
    try std.testing.expectEqual(@as(u32, 10), ls.branches[0][1]);
}

test "NgramState propose returns 0 with insufficient history" {
    var state = NgramState{};
    // Push fewer than min_ngram+1 tokens (min_ngram=3, need 4 tokens)
    state.push(1);
    state.push(2);
    state.push(3);
    var draft: [4]u32 = undefined;
    const n = state.propose(4, &draft);
    try std.testing.expectEqual(@as(usize, 0), n);
}

test "NgramState propose finds repeated pattern" {
    var state = NgramState{};
    // Pattern: [10,20,30,40,50,10,20,30], last 3 tokens "10,20,30" match at pos 0
    // Should propose continuation after that match: "40,50"
    for ([_]u32{ 10, 20, 30, 40, 50, 10, 20, 30 }) |t| state.push(t);
    var draft: [8]u32 = undefined;
    const n = state.propose(8, &draft);
    try std.testing.expect(n >= 2);
    try std.testing.expectEqual(@as(u32, 40), draft[0]);
    try std.testing.expectEqual(@as(u32, 50), draft[1]);
}

test "SuffixState compaction preserves functionality" {
    var s = try SuffixState.init(std.testing.allocator);
    defer s.deinit();

    // Push a repeating pattern many times (enough to trigger compaction)
    const pattern = [_]u32{ 100, 200, 300, 400 };
    for (0..3000) |_| {
        for (pattern) |t| s.push(t);
    }
    // After compaction, propose should still find the pattern
    var draft: [4]u32 = undefined;
    const n = s.propose(&draft);
    // The repeating pattern should be found
    try std.testing.expect(n >= 1);
}

test "SharedNgramPool propose no match returns 0" {
    var pool = SharedNgramPool{};
    for ([_]u32{ 1, 2, 3, 4, 5 }) |t| pool.push(t);
    // Query with tokens that don't appear in history
    const tail = [_]u32{ 99, 98, 97 };
    var draft: [4]u32 = undefined;
    const n = pool.propose(&tail, 4, &draft);
    try std.testing.expectEqual(@as(usize, 0), n);
}

test "SharedNgramPool propose on empty pool returns 0" {
    var pool = SharedNgramPool{};
    const tail = [_]u32{ 1, 2, 3 };
    var draft: [4]u32 = undefined;
    const n = pool.propose(&tail, 4, &draft);
    try std.testing.expectEqual(@as(usize, 0), n);
}

test "LookaheadState advance wraps at max_window" {
    var ls = LookaheadState{};
    ls.n_branches = 1;
    ls.seed(&[_]u32{1});

    // Advance past max_window to trigger the shift path
    for (0..LookaheadState.max_window + 2) |i| {
        ls.advance(&[_]u32{@intCast(i + 10)});
    }
    // Branch should not exceed max_window length
    try std.testing.expect(ls.branch_len[0] <= LookaheadState.max_window);
}

test "LookaheadState findMatch short context returns null" {
    var ls = LookaheadState{};
    ls.seed(&[_]u32{ 1, 2, 3, 4, 5 });
    // Context shorter than lookahead_min_match (2) should return null
    const short = [_]u32{1};
    try std.testing.expect(ls.findMatch(&short) == null);
}

test "LookaheadState proposeContinuation no continuation" {
    var ls = LookaheadState{};
    ls.seed(&[_]u32{ 1, 2, 3, 4, 5 });
    // If match_len >= branch_len, there are no continuation tokens
    var out: [4]u32 = undefined;
    const n = ls.proposeContinuation(0, ls.branch_len[0], 4, &out);
    try std.testing.expectEqual(@as(usize, 0), n);
}
