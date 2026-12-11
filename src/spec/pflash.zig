//! PFlash: Speculative prefill with block-sparse importance scoring.
//!
//! Algorithm (from Luce-Org/lucebox-hub):
//!   1. Score, lightweight draft model runs forward pass. The reference scores
//!              blocks from attention weights over the final tail positions; this
//!              implementation scores them by recency (later block, higher score)
//!              because attention-weight extraction is not integrated yet.
//!   2. Select, keep blocks above alpha × mean_score (adaptive threshold).
//!   3. Compress, build a reduced token list from selected block spans.
//!   4. Prefill, target model prefills only the compressed prompt.
//!
//! Usage:
//!   var cfg = PFlashConfig{};
//!   var state = try PFlashState.init(allocator, cfg, token_ids.len);
//!   defer state.deinit(allocator);
//!   try pflashPrefill(&state, draft_model, target_model, token_ids);

const std = @import("std");
const Allocator = std.mem.Allocator;
const Model = @import("../models/model.zig").Model;

/// Selected blocks `selectBlocks` sorts in a stack array; past this it falls
/// back to a repeated-minimum scan.
const max_sorted_pairs: usize = 4096;

/// Errors from `pflashPrefill`.
pub const PrefillError = error{ EmptyInput, InputTooLong } || @import("../models/model.zig").ForwardError;

/// PFlash configuration, tunable at the CLI level.
pub const PFlashConfig = struct {
    /// Alpha threshold: keep block if score > alpha × mean_score.
    /// 0.85 is the Luce PFlash default (keeps ~5% of blocks at 128K context).
    alpha: f32 = 0.85,
    /// Tokens per scored block. Must match draft model attention block size.
    block_size: u32 = 64,
    /// Hard cap on kept token fraction (prevents runaway selection at low alpha).
    max_kept_ratio: f32 = 0.20,
};

/// Per-block importance scores and selection state.
pub const PFlashState = struct {
    config: PFlashConfig,
    /// Importance score per KV block [n_blocks].
    block_scores: []f32,
    /// Whether each block is selected [n_blocks].
    selected: []bool,
    /// Compressed token list (selected spans concatenated) [selected_len].
    selected_tokens: []u32,
    selected_len: usize,
    /// Original sequence length.
    orig_len: usize,

    /// Allocate scoring and selection buffers sized for up to `max_tokens` tokens.
    /// The number of blocks is derived from `cfg.block_size`. On partial allocation
    /// failure, previously allocated buffers are freed via `errdefer`.
    pub fn init(allocator: Allocator, cfg: PFlashConfig, max_tokens: usize) error{ InvalidArgument, OutOfMemory }!PFlashState {
        if (cfg.block_size == 0) return error.InvalidArgument;
        const bs: usize = cfg.block_size;
        const n_blocks = @divCeil(max_tokens, bs);
        const block_scores = try allocator.alloc(f32, n_blocks);
        errdefer allocator.free(block_scores);
        const selected = try allocator.alloc(bool, n_blocks);
        errdefer allocator.free(selected);
        const selected_tokens = try allocator.alloc(u32, max_tokens);
        return .{
            .config = cfg,
            .block_scores = block_scores,
            .selected = selected,
            .selected_tokens = selected_tokens,
            .selected_len = 0,
            .orig_len = 0,
        };
    }

    /// Free the block_scores, selected, and selected_tokens buffers.
    pub fn deinit(self: *PFlashState, allocator: Allocator) void {
        allocator.free(self.block_scores);
        allocator.free(self.selected);
        allocator.free(self.selected_tokens);
    }

    /// Reset state for a new scoring run.
    pub fn reset(self: *PFlashState) void {
        @memset(self.block_scores, 0);
        @memset(self.selected, false);
        self.selected_len = 0;
    }
};

/// Select blocks above alpha × mean_score, respecting max_kept_ratio.
pub fn selectBlocks(state: *PFlashState) void {
    const cfg = state.config;
    const n_blocks = @divCeil(state.orig_len, @as(usize, cfg.block_size));
    if (n_blocks == 0) return;

    // Compute mean score
    var total: f32 = 0;
    for (state.block_scores[0..n_blocks]) |s| total += s;
    const mean = total / @as(f32, @floatFromInt(n_blocks));
    const threshold = cfg.alpha * mean;

    // Select blocks above threshold
    var n_selected: usize = 0;
    for (0..n_blocks) |bi| {
        state.selected[bi] = state.block_scores[bi] > threshold;
        if (state.selected[bi]) n_selected += 1;
    }

    // Enforce max_kept_ratio cap (strict floor: 25% of 16 = 4, not 5).
    // @floor makes the truncation explicit: @intFromFloat on a non-integer
    // operand is a safety panic in ReleaseSafe and UB in ReleaseFast.
    // A non-finite/negative ratio (config is a struct field, callers build
    // it directly) floor-casts to garbage/UB too; fall back to keeping none
    // beyond the structural minimum of 1 block.
    const ratio: f32 = if (std.math.isFinite(cfg.max_kept_ratio) and cfg.max_kept_ratio > 0) cfg.max_kept_ratio else 0;
    const capped = @min(@as(f32, @floatFromInt(n_blocks)) * ratio, @as(f32, @floatFromInt(n_blocks)));
    const max_blocks = @max(1, @as(usize, @intFromFloat(@floor(capped))));
    if (n_selected > max_blocks) {
        // Trim lowest-scoring selected blocks until within cap.
        // Collect selected (score, index) pairs once, then keep the top
        // `max_blocks` by sorting the pair list O(sel log sel) instead of
        // rescanning the whole block range once per excess block O(sel * n).
        const Pair = struct { score: f32, idx: usize };
        var pairs: [max_sorted_pairs]Pair = undefined;
        // Common case: fits on stack. Larger prompts fall back to the
        // repeated-minimum scan below (still correct, just slower).
        if (n_selected <= max_sorted_pairs) {
            var pn: usize = 0;
            for (0..n_blocks) |bi| {
                if (state.selected[bi]) {
                    pairs[pn] = .{ .score = state.block_scores[bi], .idx = bi };
                    pn += 1;
                }
            }
            std.mem.sort(Pair, pairs[0..pn], {}, struct {
                fn less(_: void, a: Pair, b: Pair) bool {
                    return a.score > b.score;
                }
            }.less);
            for (pairs[max_blocks..pn]) |pair| {
                state.selected[pair.idx] = false;
            }
        } else {
            var remaining = n_selected;
            var min_val: f32 = std.math.inf(f32);
            var min_idx: usize = 0;
            while (remaining > max_blocks) {
                min_val = std.math.inf(f32);
                for (0..n_blocks) |bi| {
                    if (state.selected[bi] and state.block_scores[bi] < min_val) {
                        min_val = state.block_scores[bi];
                        min_idx = bi;
                    }
                }
                state.selected[min_idx] = false;
                remaining -= 1;
            }
        }
    }
}

/// Build compressed token array from selected blocks.
/// Always includes the last block (most recent context).
pub fn buildCompressedPrompt(state: *PFlashState, token_ids: []const u32) []const u32 {
    const cfg = state.config;
    const bs: usize = cfg.block_size;
    std.debug.assert(token_ids.len >= state.orig_len);
    const n_blocks = @divCeil(state.orig_len, bs);
    // Force-select last block (tail context always needed)
    if (n_blocks > 0) state.selected[n_blocks - 1] = true;

    var out_len: usize = 0;
    for (0..n_blocks) |bi| {
        if (!state.selected[bi]) continue;
        const t_start = bi * bs;
        const t_end = @min(t_start + bs, token_ids.len);
        const span = token_ids[t_start..t_end];
        @memcpy(state.selected_tokens[out_len..][0..span.len], span);
        out_len += span.len;
    }
    state.selected_len = out_len;
    return state.selected_tokens[0..out_len];
}

/// Count how many blocks are currently selected.
pub fn countSelected(state: *const PFlashState) usize {
    const n_blocks = @divCeil(state.orig_len, @as(usize, state.config.block_size));
    return std.mem.count(bool, state.selected[0..n_blocks], &.{true});
}

/// Compression ratio: selected tokens / total tokens.
pub fn compressionRatio(state: *const PFlashState) f32 {
    if (state.orig_len == 0) return 1.0;
    return @as(f32, @floatFromInt(state.selected_len)) / @as(f32, @floatFromInt(state.orig_len));
}

/// Full PFlash prefill pipeline:
///   1. Draft model prefills the full prompt.
///   2. Score each block. The scores come from a recency heuristic, not from the
///      draft's attention weights; see the file header.
///   3. Select blocks above alpha × mean threshold.
///   4. Build compressed token list.
///   5. Target model prefills only the compressed prompt.
///   6. Reset and return the last token prediction.
///
/// Returns the argmax token ID from the target model's final forward pass.
/// Errors: `EmptyInput`, `InputTooLong` when `token_ids` is
/// longer than the `max_tokens` given to `PFlashState.init`, or a forward error.
pub fn pflashPrefill(
    state: *PFlashState,
    draft_model: *Model,
    target_model: *Model,
    token_ids: []const u32,
) PrefillError!u32 {
    if (token_ids.len == 0) return error.EmptyInput;
    if (token_ids.len > state.selected_tokens.len) return error.InputTooLong;

    state.reset();
    state.orig_len = token_ids.len;

    _ = try draft_model.prefill(token_ids);

    // Score blocks by recency heuristic (approximates attention-weight importance;
    // replace with KV-based scoring once attention weight extraction is integrated).
    const bs: usize = state.config.block_size;
    const n_blocks = @divCeil(token_ids.len, bs);
    for (0..n_blocks) |bi| {
        const recency = @as(f32, @floatFromInt(bi + 1)) / @as(f32, @floatFromInt(n_blocks));
        state.block_scores[bi] = recency;
    }

    selectBlocks(state);
    const compressed = buildCompressedPrompt(state, token_ids);

    // Log compression stats (debug)
    const ratio = compressionRatio(state);
    std.log.debug("PFlash: {d} → {d} tokens ({d:.1}% kept, alpha={d:.2})", .{
        token_ids.len, compressed.len, ratio * 100, state.config.alpha,
    });

    target_model.resetCache();
    return try target_model.prefill(compressed);
}

// ── Tests ────────────────────────────────────────────────────────────────────

test "PFlashState init and deinit" {
    const cfg = PFlashConfig{ .block_size = 64 };
    var state = try PFlashState.init(std.testing.allocator, cfg, 1024);
    defer state.deinit(std.testing.allocator);
    // 1024 tokens / 64 per block = 16 blocks: every buffer must be sized
    // from the config, not merely non-empty, or scoring for the tail blocks
    // would index out of bounds in selectBlocks/buildCompressedPrompt.
    try std.testing.expectEqual(@as(usize, 16), state.block_scores.len);
    try std.testing.expectEqual(@as(usize, 16), state.selected.len);
    try std.testing.expectEqual(@as(usize, 1024), state.selected_tokens.len);
    try std.testing.expectEqual(@as(usize, 0), state.selected_len);
    try std.testing.expectEqual(@as(usize, 0), state.orig_len);
    // block_size == 0 must be rejected, not divide-by-zero in init.
    try std.testing.expectError(
        error.InvalidArgument,
        PFlashState.init(std.testing.allocator, .{ .block_size = 0 }, 1024),
    );
}

test "selectBlocks alpha threshold" {
    const cfg = PFlashConfig{ .block_size = 8, .alpha = 0.5, .max_kept_ratio = 1.0 };
    var state = try PFlashState.init(std.testing.allocator, cfg, 64);
    defer state.deinit(std.testing.allocator);
    state.orig_len = 64;

    // Scores: [1,2,3,4,5,6,7,8], mean=4.5, threshold=0.5*4.5=2.25
    // Selected: blocks with score > 2.25 → indices 2..7 (6 blocks).
    // Exact, not >=: a threshold regression (e.g. >=, or a stale mean) that
    // keeps one extra block must fail here, not hide behind a loose bound.
    for (state.block_scores[0..8], 0..) |*s, i| s.* = @as(f32, @floatFromInt(i + 1));
    selectBlocks(&state);
    const expected = [_]bool{ false, false, true, true, true, true, true, true };
    try std.testing.expectEqualSlices(bool, &expected, state.selected[0..8]);
}

test "buildCompressedPrompt always includes last block" {
    const cfg = PFlashConfig{ .block_size = 4, .alpha = 100.0, .max_kept_ratio = 1.0 }; // alpha=100 selects nothing
    var state = try PFlashState.init(std.testing.allocator, cfg, 16);
    defer state.deinit(std.testing.allocator);
    state.orig_len = 16;
    @memset(state.selected[0..4], false);
    @memset(state.block_scores[0..4], 0);

    const tokens = [_]u32{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16 };
    const compressed = buildCompressedPrompt(&state, &tokens);

    // Last block (tokens 13-16) must always be included, and nothing else:
    // alpha=100 selects no block, so a regression that force-selects only
    // the first block (or duplicates the last) must fail, not pass a >= bound.
    try std.testing.expectEqualSlices(u32, &[_]u32{ 13, 14, 15, 16 }, compressed);
}

test "pflashPrefill rejects a prompt longer than the state was sized for" {
    var state = try PFlashState.init(std.testing.allocator, .{ .block_size = 8 }, 16);
    defer state.deinit(std.testing.allocator);
    const toks: [17]u32 = @splat(1);
    // The capacity check runs before either model is touched.
    var unused: Model = undefined;
    try std.testing.expectError(error.InputTooLong, pflashPrefill(&state, &unused, &unused, &toks));
}

test "compressionRatio" {
    const cfg = PFlashConfig{ .block_size = 8, .alpha = 0.5, .max_kept_ratio = 1.0 };
    var state = try PFlashState.init(std.testing.allocator, cfg, 64);
    defer state.deinit(std.testing.allocator);
    state.orig_len = 64;
    state.selected_len = 16; // 16/64 = 0.25
    try std.testing.expectApproxEqAbs(@as(f32, 0.25), compressionRatio(&state), 1e-5);
}

test "selectBlocks max_kept_ratio cap" {
    const cfg = PFlashConfig{ .block_size = 8, .alpha = 0.0, .max_kept_ratio = 0.25 }; // alpha=0 → all selected initially
    var state = try PFlashState.init(std.testing.allocator, cfg, 128);
    defer state.deinit(std.testing.allocator);
    state.orig_len = 128;

    // All scores = 1.0 → all blocks above threshold initially
    for (state.block_scores[0..16]) |*s| s.* = 1.0;
    selectBlocks(&state);

    // Cap at 25% of 16 blocks = 4, exactly: the trim loop must land on the
    // cap, not under it (a loop that over-trims by one would silently drop
    // a block the budget allows).
    const n = countSelected(&state);
    try std.testing.expectEqual(@as(usize, 4), n);
}

test "fuzz: all pflash functions" {
    try std.testing.fuzz({}, struct {
        fn f(_: void, smith: *std.testing.Smith) !void {
            const allocator = std.testing.allocator;
            const alpha = @as(f32, @floatFromInt(smith.valueWithHash(u8, 0))) / 255.0 * 2.0;
            const block_size: u32 = (@as(u32, smith.valueWithHash(u3, 1)) + 1) * 8; // 8..64
            const cfg = PFlashConfig{
                .alpha = alpha,
                .block_size = block_size,
                .max_kept_ratio = @as(f32, @floatFromInt(smith.valueWithHash(u8, 2))) / 255.0 + 0.01,
            };
            const n_tokens: usize = @as(usize, smith.valueWithHash(u6, 3)) * @as(usize, block_size) + @as(usize, block_size);

            var state = PFlashState.init(allocator, cfg, n_tokens) catch return;
            defer state.deinit(allocator);
            state.orig_len = n_tokens;

            // Set random scores
            const n_blocks = (n_tokens + @as(usize, block_size) - 1) / @as(usize, block_size);
            for (state.block_scores[0..n_blocks], 0..) |*s, i| {
                s.* = @as(f32, @floatFromInt(smith.valueWithHash(u8, @truncate(i + 10)))) / 50.0;
            }

            selectBlocks(&state);

            // Invariant: selected count <= max_kept_ratio * n_blocks + 1
            const max_b: usize = @intFromFloat(@as(f32, @floatFromInt(n_blocks)) * cfg.max_kept_ratio + 1.5);
            try std.testing.expect(countSelected(&state) <= @max(max_b, 1));

            const tokens = try allocator.alloc(u32, n_tokens);
            defer allocator.free(tokens);
            for (tokens, 0..) |*t, i| t.* = @intCast(i);
            const compressed = buildCompressedPrompt(&state, tokens);

            try std.testing.expect(compressed.len > 0);
            const ratio = compressionRatio(&state);
            try std.testing.expect(ratio > 0 and ratio <= 1.0);
        }
    }.f, .{});
}
