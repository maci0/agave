//! Speculative decoding orchestrator.
//!
//! `--spec-mode` values (CLI also accepts `auto`, and `medusa` as an alias of `mtp`):
//! - Standard: single-path draft, then sequential argmax verification.
//! - DDTree: tree-structured draft, then a greedy tree walk (Ringel & Romano, 2026).
//! - Self: layer-skip self-drafting (no separate draft model).
//! - N-gram / suffix / lookahead: history-based; no draft model.
//! - MTP: multi-token prediction heads (`waiting for mtp` if the target has none).
//! - EAGLE / EAGLE-3 / MLP / PFlash / DFlash2: require `--draft-model`.
//! - DSpark: confidence-scheduled trim on top of any drafter.
//!
//! Rejection sampling (Leviathan et al. 2023) is the stochastic accept path
//! inside standard/ddtree verify, not a separate `--spec-mode`.

const std = @import("std");
const Model = @import("../models/model.zig").Model;
const math_ops = @import("../ops/math.zig");
const ddtree = @import("ddtree.zig");
const ngram_mod = @import("ngram.zig");

pub const max_draft_tokens: usize = 32;
const log_softmax_eps: f32 = 1e-10;
/// Rounds in the adaptive-K sliding window; `optimalK` trusts `current_k` once
/// a full window has been recorded.
const adaptive_window: usize = 8;
/// Window acceptance rate below which adaptive K shrinks `current_k` by one.
const adaptive_shrink_rate: f32 = 0.30;
/// Window acceptance rate above which adaptive K grows `current_k` by one.
const adaptive_grow_rate: f32 = 0.80;
/// Rounds a draft position needs before `dsparkTrimDraft` trusts its history.
const dspark_min_samples: u32 = 5;
/// Per-position acceptance `dsparkTrimDraft` assumes before it has history.
const dspark_prior: f32 = 0.75;
/// Prefix survival below which `dsparkTrimDraft` stops (single-request threshold).
const dspark_min_survival: f32 = 0.15;

/// Pre-allocated state for speculative decoding.
pub const SpecState = struct {
    draft_tokens: [max_draft_tokens]u32 = undefined,
    /// Log-softmax distributions from draft model at each depth.
    draft_log_probs: []f32 = &.{},
    /// Slices into draft_log_probs for DDTree presort.
    depth_slices: [max_draft_tokens][]const f32 = undefined,
    /// Pre-allocated buffer for target probabilities (rejection sampling).
    sampling_buf: []f32 = &.{},
    n_draft: u32 = 0,
    k: u32,
    vocab_size: u32,

    total_accepted: u64 = 0,
    total_drafted: u64 = 0,
    total_rounds: u64 = 0,

    /// Per draft position p (recorded when adaptive K is enabled): rounds that
    /// reached p with every earlier position accepted, and of those, rounds
    /// that accepted p. Their ratio is the conditional acceptance `dsparkTrimDraft` uses.
    pos_accept_counts: [max_draft_tokens]u32 = @splat(0),
    pos_total_counts: [max_draft_tokens]u32 = @splat(0),
    adaptive_k_enabled: bool = false,
    /// Adaptive V2: current per-request k (starts at configured k, adjusts within request).
    current_k: u32 = 5,
    /// Sliding window (last `adaptive_window` rounds) for per-request acceptance rate tracking.
    recent_accepted: [adaptive_window]u32 = @splat(0),
    recent_drafted: [adaptive_window]u32 = @splat(0),

    /// FR-Spec token mask: if non-null, a boolean array of vocab_size where mask[id]=true
    /// means the token is in the high-frequency set. Draft logits for mask[id]=false tokens
    /// are set to -inf before argmax, restricting proposals to frequent tokens only.
    /// Improves acceptance rate by biasing draft toward tokens the target model prefers.
    /// Built from --spec-token-map <file> (one token ID per line) via loadTokenMask().
    /// Caller-owned, must be freed separately (not freed by deinit).
    token_mask: ?[]bool = null,

    /// Recurrent state as of `pre_draft_pos`, refilled by `beginRound`.
    ///
    /// Verification rewinds the target with `setKvSeqLen(pre_draft_pos)` and
    /// replays the accepted prefix. That is an exact rewind for attention,
    /// whose whole decode state is the KV cache, and no rewind at all for a
    /// hybrid DeltaNet model, whose conv and recurrence states have already
    /// absorbed every token the round forwarded. Replaying on top of them
    /// double-consumes the prefix and the drift compounds every round.
    /// Empty on attention-only models, where `ssmStateBytes()` is 0.
    ssm_snapshot: []u8 = &.{},
    /// Bytes `beginRound` actually wrote, so a round that never snapshotted
    /// does not restore a stale buffer.
    ssm_snapshot_len: usize = 0,

    /// Allocate draft log-prob and sampling buffers for speculative decoding.
    /// `k`: maximum draft length. `vocab_size`: model vocabulary size.
    /// Caller owns the returned state and must call `deinit` with the same allocator.
    /// A success is owned whatever `k` is: the buffers are allocated from
    /// `vocab_size` alone, so `k == 0` still returns memory the caller must
    /// release. Track success with a flag, not with `state.k > 0`.
    pub fn init(allocator: std.mem.Allocator, k: u32, vocab_size: u32) std.mem.Allocator.Error!SpecState {
        const slots = @min(@as(usize, k), max_draft_tokens);
        const n_log_probs = std.math.mul(usize, slots, vocab_size) catch return error.OutOfMemory;
        const draft_log_probs: []f32 = if (n_log_probs > 0) try allocator.alloc(f32, n_log_probs) else &.{};
        errdefer if (draft_log_probs.len > 0) allocator.free(draft_log_probs);
        const sampling_buf = try allocator.alloc(f32, vocab_size);
        return .{
            .k = k,
            .current_k = k, // adaptive V2: starts at configured k
            .vocab_size = vocab_size,
            .draft_log_probs = draft_log_probs,
            .sampling_buf = sampling_buf,
        };
    }

    /// Reserve the buffer that rewinds recurrent state on draft rejection.
    /// No-op on attention-only models. Call once per state, before the first
    /// round; without it `beginRound` and the rewinds are inert and a hybrid
    /// model silently decodes from a drifted state.
    pub fn reserveSsmRewind(self: *SpecState, allocator: std.mem.Allocator, model: *const Model) std.mem.Allocator.Error!void {
        const bytes = model.ssmStateBytes();
        if (bytes == 0 or self.ssm_snapshot.len == bytes) return;
        if (self.ssm_snapshot.len > 0) allocator.free(self.ssm_snapshot);
        // Empty until the alloc succeeds, so an OOM leaves nothing for deinit to free twice.
        self.ssm_snapshot = &.{};
        self.ssm_snapshot_len = 0;
        self.ssm_snapshot = try allocator.alloc(u8, bytes);
    }

    /// Capture the target's recurrent state at the round's committed position.
    /// Call right after reading `pre_draft_pos` and before any drafting, which
    /// on self-draft, ddtree and MTP modes runs through the target itself.
    pub fn beginRound(self: *SpecState, model: *const Model) void {
        if (self.ssm_snapshot.len == 0) return;
        self.ssm_snapshot_len = model.saveSsmState(self.ssm_snapshot);
    }

    /// Free draft_log_probs, sampling_buf and the SSM snapshot. Must use the
    /// same allocator passed to `init` and `reserveSsmRewind`.
    pub fn deinit(self: *SpecState, allocator: std.mem.Allocator) void {
        if (self.draft_log_probs.len > 0) allocator.free(self.draft_log_probs);
        if (self.sampling_buf.len > 0) allocator.free(self.sampling_buf);
        if (self.ssm_snapshot.len > 0) allocator.free(self.ssm_snapshot);
    }

    /// Overall acceptance rate: total_accepted / total_drafted. Returns 0 if nothing drafted.
    pub fn acceptanceRate(self: SpecState) f32 {
        if (self.total_drafted == 0) return 0;
        return @as(f32, @floatFromInt(self.total_accepted)) / @as(f32, @floatFromInt(self.total_drafted));
    }

    /// Mean accepted tokens per verification round. Returns 0 if no rounds recorded.
    pub fn meanAccepted(self: SpecState) f32 {
        if (self.total_rounds == 0) return 0;
        return @as(f32, @floatFromInt(self.total_accepted)) / @as(f32, @floatFromInt(self.total_rounds));
    }

    /// Record results of a speculative round: updates counters, per-position
    /// acceptance (when adaptive enabled), and sliding-window acceptance for adaptive V2.
    pub fn recordRound(self: *SpecState, accepted: u32) void {
        self.total_accepted += accepted;
        self.total_drafted += self.n_draft;
        self.total_rounds += 1;

        if (self.adaptive_k_enabled) {
            // Positions past the first rejection were never judged.
            const reached = @min(self.n_draft, accepted + 1, max_draft_tokens);
            for (0..reached) |p| {
                self.pos_total_counts[p] += 1;
                self.pos_accept_counts[p] += @intFromBool(p < accepted);
            }
        }

        // Adaptive V2: per-request sliding window (last `adaptive_window` rounds).
        // Shift window left, append new sample. When recent acceptance drops below
        // `adaptive_shrink_rate`, reduce current_k by 1 (floor at 1). Above
        // `adaptive_grow_rate`, increase it by 1 (ceiling at configured k).
        if (self.adaptive_k_enabled) {
            const last = adaptive_window - 1;
            @memmove(self.recent_accepted[0..last], self.recent_accepted[1..]);
            @memmove(self.recent_drafted[0..last], self.recent_drafted[1..]);
            self.recent_accepted[last] = accepted;
            self.recent_drafted[last] = self.n_draft;
            if (self.total_rounds >= adaptive_window) {
                var w_accepted: u32 = 0;
                var w_drafted: u32 = 0;
                for (self.recent_accepted) |a| w_accepted += a;
                for (self.recent_drafted) |d| w_drafted += d;
                if (w_drafted > 0) {
                    const rate = @as(f32, @floatFromInt(w_accepted)) / @as(f32, @floatFromInt(w_drafted));
                    if (rate < adaptive_shrink_rate and self.current_k > 1) {
                        self.current_k -= 1;
                    } else if (rate > adaptive_grow_rate and self.current_k < self.k) {
                        self.current_k += 1;
                    }
                }
            }
        }
    }

    /// Draft length for the next round: the sliding-window `current_k` once
    /// adaptive K has a full window of rounds, else the configured k.
    pub fn optimalK(self: *const SpecState) u32 {
        if (self.adaptive_k_enabled and self.total_rounds >= adaptive_window) return self.current_k;
        return self.k;
    }
};

/// Result of speculative verification: how many draft tokens were accepted
/// and the next token to emit after the accepted prefix.
pub const SpecResult = struct {
    /// Number of draft tokens accepted by the verifier.
    accepted: u32,
    /// The next token to emit (first rejected position's target-model prediction).
    next_token: u32,
    /// The first verify forward failed: nothing was committed and `next_token`
    /// is the round's input token, not a new one. Callers must not emit it.
    failed: bool = false,
};

/// DSpark: Confidence-Scheduled Verification trim (§3.2, Cheng et al. 2026).
///
/// Uses per-position acceptance history as a proxy for per-step survival probability
/// and trims the drafted block to the longest prefix with positive expected return
/// under the single-request degenerate case of Algorithm 1 (flat SPS(B) assumption).
///
/// Only the single-request path in `src/main.zig` runs DSpark.
pub fn dsparkTrimDraft(state: *SpecState) void {
    const n = state.n_draft;
    if (n <= 1) return;

    // c[k]: acceptance at depth k given every earlier depth was accepted,
    // from long-run history, or `dspark_prior` until there is enough of it.
    var survival: f32 = 1.0;
    for (0..n) |k| {
        const total = state.pos_total_counts[k];
        const c: f32 = if (total >= dspark_min_samples)
            @as(f32, @floatFromInt(state.pos_accept_counts[k])) / @as(f32, @floatFromInt(total))
        else
            dspark_prior;
        survival *= c;
        if (survival < dspark_min_survival) {
            state.n_draft = @intCast(k + 1);
            return;
        }
    }
}

/// Generate draft tokens using MTP (Multi-Token Prediction) heads.
/// Each depth produces one draft token from the target's MTP decoder.
pub fn draftMtp(state: *SpecState, model: *Model, last_token: u32) u32 {
    const max_depth = model.getMtpDepth();
    if (max_depth == 0) return 0;
    var n: u32 = 0;
    const effective_k = @min(state.k, max_depth);
    var prev_tok = last_token;
    while (n < effective_k and n < max_draft_tokens) {
        const tok = model.mtpForward(prev_tok, n) catch |err| {
            // Truncated draft is safe (verify covers only n tokens), but a
            // persistently failing MTP head would silently disable the mode.
            std.log.warn("spec mtp: draft stopped at depth {d}: {t}", .{ n, err });
            break;
        };
        state.draft_tokens[n] = tok;
        prev_tok = tok; // Chain: each draft uses the previous draft token
        n += 1;
    }
    state.n_draft = n;
    return n;
}

/// DFlash2 block-diffusion drafting (Inco AI, "DFlash 2", 2026).
///
/// One parallel pass drafts `k` proposal tokens conditioned on the injected
/// target-feature context; the candidate path selector picks a coherent chain
/// and exports per-slot q distributions for lossless rejection sampling.
///
/// `anchor` must equal the drafter's current context length position. At
/// temperature > 0 the selector rewrites each depth's row in
/// `state.draft_log_probs` into q form (chosen candidate keeps its probability,
/// everything else becomes −inf log-prob), which verifySampling consumes
/// unchanged.
pub fn draftDFlash2(
    state: *SpecState,
    drafter: anytype,
    anchor: u32,
    anchor_pos: usize,
    temperature: f32,
    rng: std.Random,
) u32 {
    const k = @min(@min(state.k, drafter.block_size -| 1), max_draft_tokens);
    if (k == 0) {
        state.n_draft = 0;
        return 0;
    }
    const vs = state.vocab_size;
    var rows: [max_draft_tokens][]f32 = undefined;
    for (0..k) |i| rows[i] = state.draft_log_probs[i * vs ..][0..vs];
    const n = drafter.proposeBlock(
        anchor,
        anchor_pos,
        k,
        temperature,
        rng,
        state.draft_tokens[0..k],
        rows[0..k],
    ) catch |err| {
        std.log.warn("dflash2: proposeBlock failed: {t}", .{err});
        state.n_draft = 0;
        return 0;
    };
    state.n_draft = @intCast(n);
    return @intCast(n);
}

/// Hybrid DFlash2 + n-gram extension (greedy decoding only; sampled rounds
/// keep pure DFlash2 output because extended slots carry no q distribution).
///
/// Proposes an n-gram continuation from history (with shared-pool fallback)
/// and splices it into the drafted block: positions where the n-gram agrees
/// with the drafter confirm its picks, and a block the n-gram matches in full
/// extends up to the budget. Any disagreement leaves the drafter untouched,
/// learned proposals are never clobbered by a blind history guess.
pub fn dflash2HybridNgram(
    state: *SpecState,
    ngram_state: *ngram_mod.NgramState,
    pool: ?*ngram_mod.SharedNgramPool,
    k_budget: u32,
) void {
    const budget = @min(k_budget, max_draft_tokens);
    if (budget == 0 or state.n_draft >= budget) return;
    var prop: [max_draft_tokens]u32 = undefined;
    var np = ngram_state.propose(budget, &prop);
    if (np == 0) {
        if (pool) |p| {
            const tail_start = ngram_state.len -| ngram_mod.max_ngram;
            np = p.propose(ngram_state.history[tail_start..ngram_state.len], budget, &prop);
        }
    }
    if (np == 0) return;
    var agree: usize = 0;
    while (agree < state.n_draft and agree < np and state.draft_tokens[agree] == prop[agree]) agree += 1;
    // The n-gram tail continues its own prefix, so only a fully agreeing block extends.
    if (agree == 0 or agree < state.n_draft) return;
    while (state.n_draft < np and state.n_draft < budget) {
        state.draft_tokens[state.n_draft] = prop[state.n_draft];
        state.n_draft += 1;
    }
}

/// EAGLE speculative decoding: condition each draft step on the target model's hidden state.
///
/// EAGLE-1 (Efficient Acceleration via Greedily-Embedded Token Entropy, ICML 2024):
/// The draft model is a small autoregressive model trained to predict the target's next
/// hidden state and token from the CURRENT hidden state. At each step:
///   1. target.forward(last_token) → target runs its full forward pass
///   2. target.getHiddenState() → extract last residual hidden (n_embd floats)
///   3. draft_model.eagleForward(tok, target_hidden) → draft token using hidden context
///   4. Repeat: draft_model.eagleForward(draft_tok, draft_hidden) for subsequent steps
///
/// If the draft model doesn't implement eagleForward (standard model), it falls back
/// to standard forward(), still benefits from the target model's logit reuse.
///
/// For EAGLE-2: this function extends naturally; the tree-verification path in DDTree
/// handles multi-candidate speculation. Pass use_tree=true to enable.
///
/// Requires: target and draft_model have been initialized with the same vocab/embedding dim.
///
/// `pre_norm` selects EAGLE-3 conditioning: the residual stream BEFORE the final
/// rmsNorm instead of the post-output-norm hidden state. That preserves magnitude
/// information normalization discards, a richer signal for the draft model. The
/// target must save hidden_pre_norm in its forward() (Gemma4, DiffusionGemma,
/// Qwen35, Llama4, DeepSeek4, and Qwen4Exp all do);
/// otherwise this falls back to the post-norm getHiddenState().
pub fn draftEagle(state: *SpecState, target_model: Model, draft_model: Model, last_token: u32, pre_norm: bool) u32 {
    // Caller must have run target.forward() first; hidden state is from that pass.
    var context_hidden = if (pre_norm) target_model.getPreNormHiddenState() else target_model.getHiddenState();

    var tok = last_token;
    var n: u32 = 0;
    while (n < state.k and n < max_draft_tokens) {
        // Draft step: use context hidden from the previous (target or draft) forward pass.
        tok = draft_model.eagleForward(tok, context_hidden) catch |err| {
            std.log.warn("spec eagle: draft stopped at depth {d}: {t}", .{ n, err });
            break;
        };
        state.draft_tokens[n] = tok;
        n += 1;
        // For subsequent draft steps, condition on the DRAFT model's own hidden state.
        // This implements the autoregressive chaining in EAGLE-1.
        context_hidden = if (pre_norm) draft_model.getPreNormHiddenState() else draft_model.getHiddenState();
    }
    state.n_draft = n;
    return n;
}

/// EAGLE with saved logits (for rejection sampling verification).
/// Same as draftEagle but saves log-prob distributions for stochastic verification.
pub fn draftEagleWithLogits(state: *SpecState, target_model: Model, draft_model: Model, last_token: u32, pre_norm: bool) u32 {
    var context_hidden = if (pre_norm) target_model.getPreNormHiddenState() else target_model.getHiddenState();
    var tok = last_token;
    var n: u32 = 0;
    while (n < state.k and n < max_draft_tokens) {
        _ = draft_model.eagleForward(tok, context_hidden) catch |err| {
            std.log.warn("spec eagle: draft stopped at depth {d}: {t}", .{ n, err });
            break;
        };
        tok = saveDraftStep(state, draft_model, n);
        n += 1;
        context_hidden = if (pre_norm) draft_model.getPreNormHiddenState() else draft_model.getHiddenState();
    }
    state.n_draft = n;
    return n;
}

/// MLP Speculator (vLLM, Chen et al. 2023): lightweight 3-layer MLP draft model.
///
/// Unlike EAGLE which autoregressively chains hidden states, the MLP Speculator uses
/// the TARGET MODEL'S hidden state as the SOLE context for all K draft steps.
/// Each draft step independently predicts: mlp_model.eagleForward(draft_tok, target_hidden).
/// This makes it cheaper than EAGLE (no draft model KV cache growth) but slightly less
/// accurate (doesn't adapt to its own prior draft outputs).
///
/// Suitable for any draft model with a simple MLP head, does not require the full
/// autoregressive chain. Effectively EAGLE-0 (single conditioning, no self-conditioning).
///
/// Usage: agave target.gguf --draft-model mlp-speculator.gguf --spec-mode mlp
pub fn draftMlpSpeculator(state: *SpecState, target_model: Model, draft_model: Model, last_token: u32) u32 {
    // Freeze the target's hidden state once, all draft steps use the same context.
    const target_hidden = target_model.getHiddenState();
    var tok = last_token;
    var n: u32 = 0;
    while (n < state.k and n < max_draft_tokens) {
        tok = draft_model.eagleForward(tok, target_hidden) catch |err| {
            std.log.warn("spec mlp: draft stopped at depth {d}: {t}", .{ n, err });
            break;
        };
        state.draft_tokens[n] = tok;
        n += 1;
    }
    state.n_draft = n;
    return n;
}

/// MLP Speculator with saved logits for rejection sampling.
pub fn draftMlpSpeculatorWithLogits(state: *SpecState, target_model: Model, draft_model: Model, last_token: u32) u32 {
    const target_hidden = target_model.getHiddenState();
    var tok = last_token;
    var n: u32 = 0;
    while (n < state.k and n < max_draft_tokens) {
        _ = draft_model.eagleForward(tok, target_hidden) catch |err| {
            std.log.warn("spec mlp: draft stopped at depth {d}: {t}", .{ n, err });
            break;
        };
        tok = saveDraftStep(state, draft_model, n);
        n += 1;
    }
    state.n_draft = n;
    return n;
}

/// Lookahead decoding (Fu et al. 2024 / Jacobi parallel decoding).
/// Advances all branches in the lookahead window by running target.forward() once
/// per branch slot. Then searches for any n-gram match with the current context.
/// Returns number of draft tokens proposed (0 = no match, fallback to single decode).
/// The branch forwards append to the target's cache; when nothing is drafted
/// the target is rewound to its position on entry, so the caller's single
/// decode fallback starts from the committed context.
pub fn draftLookahead(state: *SpecState, target_model: *Model, last_token: u32, la_state: *ngram_mod.LookaheadState, context: []const u32) u32 {
    const pre_draft_pos = target_model.kvSeqLen();
    // Advance each branch: run target.forward(branch_last_token) to extend
    var next_tokens: [ngram_mod.LookaheadState.max_branches]u32 = undefined;
    const n_branches = la_state.n_branches;
    for (0..n_branches) |b| {
        const branch_last = if (la_state.branch_len[b] > 0)
            la_state.branches[b][la_state.branch_len[b] - 1]
        else
            last_token;
        next_tokens[b] = target_model.forward(branch_last) catch |err| {
            std.log.warn("spec lookahead: branch forward failed: {t}", .{err});
            rewindTarget(state, target_model, pre_draft_pos);
            state.n_draft = 0;
            return 0;
        };
    }
    la_state.advance(next_tokens[0..n_branches]);

    // Search for n-gram match between any branch and current context tail
    const match = la_state.findMatch(context) orelse {
        rewindTarget(state, target_model, pre_draft_pos);
        state.n_draft = 0;
        return 0;
    };
    const n = la_state.proposeContinuation(match.branch, match.match_len, state.k, &state.draft_tokens);
    state.n_draft = @intCast(n);
    return @intCast(n);
}

/// Generate K draft tokens without saving logits (fastest for self-draft).
pub fn draft(state: *SpecState, draft_model: *Model, last_token: u32) u32 {
    var tok = last_token;
    var n: u32 = 0;
    while (n < state.k and n < max_draft_tokens) {
        tok = draft_model.forward(tok) catch |err| {
            std.log.warn("spec draft: stopped at depth {d}: {t}", .{ n, err });
            break;
        };
        state.draft_tokens[n] = tok;
        n += 1;
    }
    state.n_draft = n;
    return n;
}

/// Bookkeeping for one saved-logit draft step: copy the draft model's logits
/// into `state.draft_log_probs[n]`, apply the FR-Spec mask, log-softmax, then
/// take the argmax as the next draft token. Stores `state.draft_tokens[n]` and
/// `state.depth_slices[n]`. Returns the sampled token.
fn saveDraftStep(state: *SpecState, draft_model: Model, n: u32) u32 {
    const vs = state.vocab_size;
    std.debug.assert(n < max_draft_tokens);
    const logits = draft_model.getLogits();
    std.debug.assert(logits.len >= vs); // draft and target vocab must match state.vocab_size
    const dst = state.draft_log_probs[@as(usize, n) * vs ..][0..vs];
    @memcpy(dst, logits[0..vs]);
    if (state.token_mask) |tm| applyFrSpecMask(dst, tm);
    logSoftmax(dst);
    const tok = math_ops.argmax(dst);
    state.draft_tokens[n] = tok;
    state.depth_slices[n] = dst;
    return tok;
}

/// Restrict logits to the FR-Spec token set: positions where
/// `token_mask[i] == false` (and every position past `token_mask.len`) become
/// `-inf`, so the following argmax cannot pick a low-frequency token.
/// `O(vocab_size)` per call, applied to the draft step's saved logits.
fn applyFrSpecMask(dst: []f32, token_mask: []const bool) void {
    const n = @min(dst.len, token_mask.len);
    for (dst[0..n], token_mask[0..n]) |*v, in_map| {
        if (!in_map) v.* = -std.math.inf(f32);
    }
    // Any logits beyond token_mask.len are also masked out
    for (dst[n..]) |*v| v.* = -std.math.inf(f32);
}

/// Largest `--spec-token-map` file `loadTokenMask` reads.
const max_token_map_bytes: usize = 16 * 1024 * 1024;

/// Errors from `loadTokenMask`.
pub const TokenMapError = std.Io.Dir.ReadFileAllocError || error{InvalidTokenMap};

/// Build a boolean token mask from a list of token IDs separated by
/// whitespace or commas. Returns an allocated []bool of `vocab_size` entries
/// (caller frees with `allocator`). An entry that is not a decimal u32, or
/// is not below `vocab_size`, fails the whole load with `InvalidTokenMap`.
pub fn loadTokenMask(io: std.Io, allocator: std.mem.Allocator, token_map_path: []const u8, vocab_size: u32) TokenMapError![]bool {
    const content = try std.Io.Dir.cwd().readFileAlloc(io, token_map_path, allocator, .limited(max_token_map_bytes));
    defer allocator.free(content);
    const mask = try allocator.alloc(bool, vocab_size);
    errdefer allocator.free(mask);
    @memset(mask, false);

    var it = std.mem.tokenizeAny(u8, content, " \t\r\n,");
    var count: usize = 0;
    while (it.next()) |tok| {
        const id = std.fmt.parseInt(u32, tok, 10) catch return error.InvalidTokenMap;
        if (id >= vocab_size) return error.InvalidTokenMap;
        mask[id] = true;
        count += 1;
    }
    std.log.info("FR-Spec: loaded {d} tokens from {s} (vocab={d})", .{ count, token_map_path, vocab_size });
    return mask;
}

/// Generate draft tokens, saving per-depth log-prob distributions for rejection sampling.
/// Applies FR-Spec token mask if configured. Returns number of draft tokens generated.
pub fn draftWithLogits(state: *SpecState, draft_model: *Model, last_token: u32) u32 {
    var tok = last_token;
    var n: u32 = 0;
    while (n < state.k and n < max_draft_tokens) {
        _ = draft_model.forward(tok) catch |err| {
            std.log.warn("spec draft: draft stopped at depth {d}: {t}", .{ n, err });
            break;
        };
        tok = saveDraftStep(state, draft_model.*, n);
        n += 1;
    }
    state.n_draft = n;
    return n;
}

/// Logit masks the target's own decode path applies before picking a token
/// (repeat penalty, DRY). Speculative verification skips the non-spec sampler,
/// so it must apply the same masks to stay output-equivalent with it.
pub const Penalties = struct {
    /// Tokens generated so far, oldest first.
    history: []const u32 = &.{},
    repeat_penalty: f32 = 1.0,
    dry_multiplier: f32 = 0.0,
    dry_length: u32 = 0,

    /// True when a repeat or DRY penalty is configured and there is history to apply it to.
    pub fn active(self: Penalties) bool {
        return (self.repeat_penalty != 1.0 or self.dry_multiplier > 0) and self.history.len > 0;
    }
};

/// The mask chain the non-speculative sampler applies to the target's logits.
///
/// Verification has to accept a draft token against the distribution the
/// sampler would have drawn from, so these travel with the round. Dropping
/// them leaves `--top-k`, `--top-p`, `--min-p` and `--xtc-*` doing nothing
/// whenever `--spec-mode` is on.
pub const Sampling = struct {
    temperature: f32 = 0,
    top_k: u32 = 0,
    top_p: f32 = 1.0,
    min_p: f32 = 0,
    xtc_probability: f32 = 0,
    xtc_threshold: f32 = 0.1,
};

/// Normalized target distribution for one verify step, in `state.sampling_buf`.
/// Order matches the non-speculative path: penalties, min-p, XTC, then
/// temperature with top-k and top-p.
fn targetProbs(state: *SpecState, target_model: *Model, pen: Penalties, samp: Sampling, rng: std.Random) []f32 {
    const vs = state.vocab_size;
    const logits = applyPenalties(target_model, pen);
    const tp = state.sampling_buf[0..vs];
    @memcpy(tp, logits[0..vs]);
    if (samp.min_p > 0) math_ops.applyMinP(tp, samp.min_p);
    if (samp.xtc_probability > 0) math_ops.applyXtc(tp, samp.xtc_probability, samp.xtc_threshold, rng);

    if (samp.temperature == 0) {
        const best = math_ops.argmax(tp);
        @memset(tp, 0);
        tp[best] = 1.0;
        return tp;
    }

    const dist = math_ops.truncatedDist(tp, samp.temperature, samp.top_k, samp.top_p);
    if (dist.sum > 0 and std.math.isFinite(dist.sum)) {
        const inv = 1.0 / dist.sum;
        for (tp) |*p| p.* *= inv;
    } else {
        // Filtering left nothing. Collapse onto the token `sampleToken` would
        // have returned, so accept/reject still sees a real distribution.
        @memset(tp, 0);
        tp[dist.fallback] = 1.0;
    }
    return tp;
}

/// Draw one token from the target with the full mask chain, for the bonus
/// token after a fully accepted round. Mutates the model's logits buffer, the
/// same way the non-speculative path does.
fn sampleTarget(target_model: *Model, pen: Penalties, samp: Sampling, rng: std.Random) u32 {
    const logits = applyPenalties(target_model, pen);
    if (samp.min_p > 0) math_ops.applyMinP(logits, samp.min_p);
    if (samp.xtc_probability > 0) math_ops.applyXtc(logits, samp.xtc_probability, samp.xtc_threshold, rng);
    return math_ops.sampleToken(logits, samp.temperature, samp.top_k, samp.top_p, rng);
}

/// Mask the freshly computed target logits, then argmax. Falls back to the
/// forward return value when no mask is configured, so the default path is
/// unchanged and allocation free.
fn greedyWithPenalties(target_model: *Model, pen: Penalties, fallback: u32) u32 {
    if (!pen.active()) return fallback;
    return math_ops.argmax(applyPenalties(target_model, pen));
}

/// Apply the configured masks in place and return the logits.
fn applyPenalties(target_model: *Model, pen: Penalties) []f32 {
    const logits = target_model.getLogits();
    if (pen.repeat_penalty != 1.0)
        math_ops.applyRepeatPenalty(logits, pen.history, pen.repeat_penalty);
    if (pen.dry_multiplier > 0)
        math_ops.applyDry(logits, pen.history, pen.dry_multiplier, pen.dry_length);
    return logits;
}

/// Standard greedy verification: verify single draft path sequentially.
pub fn verifySequential(
    state: *SpecState,
    target_model: *Model,
    draft_model: *Model,
    last_accepted_token: u32,
    pre_draft_pos: usize,
    pen: Penalties,
) SpecResult {
    if (state.n_draft == 0) return .{ .accepted = 0, .next_token = last_accepted_token };
    rewindTarget(state, target_model, pre_draft_pos);
    // Penalties read the logits of every position; the batch keeps only argmaxes.
    if (!pen.active()) {
        if (verifyBatch(state, target_model, draft_model, last_accepted_token, pre_draft_pos)) |r| return r;
    }
    var accepted: u32 = 0;

    for (0..state.n_draft) |i| {
        const input = if (i == 0) last_accepted_token else state.draft_tokens[i - 1];
        const target_next = target_model.forward(input) catch |err| {
            std.log.warn("spec verify: target forward failed at draft {d}/{d}: {t}", .{ i, state.n_draft, err });
            return abortRound(state, target_model, draft_model, @intCast(i), pre_draft_pos, last_accepted_token);
        };
        const chosen = greedyWithPenalties(target_model, pen, target_next);

        if (chosen == state.draft_tokens[i]) {
            accepted += 1;
        } else {
            return finishRound(state, target_model, draft_model, accepted, pre_draft_pos, chosen);
        }
    }

    // All accepted, bonus token from target
    const last_draft = state.draft_tokens[state.n_draft - 1];
    const bonus = target_model.forward(last_draft) catch |err| {
        std.log.warn("spec verify: bonus forward failed: {t}", .{err});
        return abortRound(state, target_model, draft_model, state.n_draft, pre_draft_pos, last_accepted_token);
    };
    return finishRound(state, target_model, draft_model, accepted, pre_draft_pos, greedyWithPenalties(target_model, pen, bonus));
}

/// Greedy verify of `[last, drafts...]` in one `forwardBatch`. Null when the
/// target has no multi-token forward. A rejected draft leaves the cache past
/// the accepted prefix: the target keeps the `accepted + 1` tokens the
/// sequential path would have run through its batch checkpoints
/// (`keepBatchPrefix`), or else rewinds and replays them.
fn verifyBatch(state: *SpecState, target_model: *Model, draft_model: *Model, last_accepted_token: u32, pre_draft_pos: usize) ?SpecResult {
    const n: usize = state.n_draft;
    var toks: [max_draft_tokens + 1]u32 = undefined;
    var outs: [max_draft_tokens + 1]u32 = undefined;
    toks[0] = last_accepted_token;
    @memcpy(toks[1..][0..n], state.draft_tokens[0..n]);
    const ran = target_model.forwardBatch(toks[0 .. n + 1], outs[0 .. n + 1]) catch |err| {
        std.log.warn("spec verify: batched forward failed: {s}", .{@errorName(err)});
        rewindTarget(state, target_model, pre_draft_pos);
        return abortRound(state, target_model, draft_model, 0, pre_draft_pos, last_accepted_token);
    };
    if (!ran) return null;
    var accepted: u32 = 0;
    while (accepted < n and outs[accepted] == state.draft_tokens[accepted]) accepted += 1;
    if (accepted < n and !target_model.keepBatchPrefix(accepted + 1)) {
        rewindTarget(state, target_model, pre_draft_pos);
        var replay_outs: [max_draft_tokens + 1]u32 = undefined;
        const replay = toks[0 .. accepted + 1];
        _ = target_model.forwardBatch(replay, replay_outs[0..replay.len]) catch |err| {
            std.log.warn("spec verify: batched replay failed: {s}", .{@errorName(err)});
            rewindTarget(state, target_model, pre_draft_pos);
            return abortRound(state, target_model, draft_model, 0, pre_draft_pos, last_accepted_token);
        };
    }
    return finishRound(state, target_model, draft_model, accepted, pre_draft_pos, outs[accepted]);
}

/// Rejection sampling verification (Leviathan et al. 2023).
/// Requires draftWithLogits() to have been called first.
pub fn verifySampling(
    state: *SpecState,
    target_model: *Model,
    draft_model: *Model,
    last_accepted_token: u32,
    pre_draft_pos: usize,
    samp: Sampling,
    pen: Penalties,
    rng: std.Random,
) SpecResult {
    if (state.n_draft == 0) return .{ .accepted = 0, .next_token = last_accepted_token };
    rewindTarget(state, target_model, pre_draft_pos);
    const vs = state.vocab_size;
    var accepted: u32 = 0;

    for (0..state.n_draft) |i| {
        const input = if (i == 0) last_accepted_token else state.draft_tokens[i - 1];
        _ = target_model.forward(input) catch |err| {
            std.log.warn("spec sampling: target forward failed at draft {d}/{d}: {t}", .{ i, state.n_draft, err });
            return abortRound(state, target_model, draft_model, @intCast(i), pre_draft_pos, last_accepted_token);
        };

        // p is the target distribution we sample from, so the masks belong on it.
        // q stays unpenalized: it is only a proposal.
        const draft_lp = state.draft_log_probs[i * vs ..][0..vs];
        const tp = targetProbs(state, target_model, pen, samp, rng);

        const draft_tok = state.draft_tokens[i];
        const q_tok = @exp(draft_lp[draft_tok]);
        const p_tok = tp[draft_tok];

        // Accept with probability min(1, p/q)
        if (q_tok > 0 and rng.float(f32) < @min(1.0, p_tok / q_tok)) {
            accepted += 1;
        } else {
            const correction = sampleResidual(tp, draft_lp, vs, rng, state.sampling_buf);
            return finishRound(state, target_model, draft_model, accepted, pre_draft_pos, correction);
        }
    }

    // All accepted, sample bonus from target distribution
    const last_draft = state.draft_tokens[state.n_draft - 1];
    _ = target_model.forward(last_draft) catch |err| {
        std.log.warn("spec sampling: bonus forward failed: {t}", .{err});
        return abortRound(state, target_model, draft_model, state.n_draft, pre_draft_pos, last_accepted_token);
    };
    const bonus = sampleTarget(target_model, pen, samp, rng);
    return finishRound(state, target_model, draft_model, accepted, pre_draft_pos, bonus);
}

/// DDTree verification: build tree, verify via batch forwardTree or sequential fallback.
pub fn verifyDDTree(
    state: *SpecState,
    target_model: *Model,
    draft_model: *Model,
    last_accepted_token: u32,
    budget: u32,
    pre_draft_pos: usize,
) SpecResult {
    if (state.n_draft == 0) return .{ .accepted = 0, .next_token = last_accepted_token };

    rewindTarget(state, target_model, pre_draft_pos);

    var builder = ddtree.DDTreeBuilder{};
    // One mask row and bit go to the root token, so the tree gets the rest.
    builder.budget = @min(budget, ddtree.max_budget - 1);
    builder.presort(state.depth_slices[0..state.n_draft]);
    builder.buildTree();

    if (builder.n_nodes == 0) return .{ .accepted = 0, .next_token = last_accepted_token };

    var tree: ddtree.CompiledTree = undefined;
    builder.compileInto(@intCast(pre_draft_pos), &tree);

    batch: {
        var aug_ids: [ddtree.max_budget + 1]u32 = undefined;
        var aug_pos: [ddtree.max_budget + 1]u32 = undefined;
        var aug_masks: [ddtree.max_budget + 1][8]u64 = undefined;
        const total: u32 = tree.n_nodes + 1;

        aug_ids[0] = last_accepted_token;
        aug_pos[0] = @intCast(pre_draft_pos);
        aug_masks[0] = @splat(0);
        aug_masks[0][0] = 1;

        for (0..tree.n_nodes) |i| {
            aug_ids[i + 1] = tree.input_ids[i];
            aug_pos[i + 1] = tree.position_ids[i] + 1;
            const src = tree.ancestor_masks[i];
            // Shift all 512 ancestor bits left by 1 and set bit 0 for root token.
            // Safe because builder.budget <= max_budget - 1 keeps bit 511 zero.
            var carry: u64 = 1;
            inline for (0..8) |w| {
                aug_masks[i + 1][w] = (src[w] << 1) | carry;
                carry = src[w] >> 63;
            }
        }

        target_model.forwardTree(aug_ids[0..total], aug_pos[0..total], &aug_masks, total) catch |err| {
            std.log.warn("spec ddtree: forwardTree failed, falling back to single decode: {t}", .{err});
            break :batch;
        };

        var accepted: u32 = 0;
        var current_parent: i32 = -1;
        const first_target = target_model.treeLogits(0);

        if (tree.findChild(-1, first_target)) |first_child| {
            state.draft_tokens[0] = first_target;
            accepted = 1;
            current_parent = @intCast(first_child);
            var cur_child: u32 = first_child;

            // Bound by tree.n_nodes (compile() count), not builder.n_nodes: the
            // target window is 1..tree.n_nodes, and any accepted chain is a
            // path in the tree, so it cannot exceed tree.n_nodes.
            while (accepted < tree.n_nodes) {
                const next = target_model.treeLogits(cur_child + 1);
                if (tree.findChild(current_parent, next)) |next_child| {
                    state.draft_tokens[accepted] = next;
                    accepted += 1;
                    current_parent = @intCast(next_child);
                    cur_child = next_child;
                } else {
                    // The tree walk wrote nothing to the target's cache, so
                    // replay the context `next` was drawn from: the root token
                    // plus every accepted token, which is `accepted + 1`
                    // forwards. Leaving them out makes the next round read a
                    // context that predates the tokens this round emits.
                    const committed = commitTargetPrefix(state, target_model, last_accepted_token, pre_draft_pos, accepted + 1);
                    if (committed < accepted + 1) {
                        return abortRound(state, target_model, draft_model, committed, pre_draft_pos, last_accepted_token);
                    }
                    return finishRound(state, target_model, draft_model, accepted, pre_draft_pos, next);
                }
            }
        } else {
            // Commit the root token: first_target was drawn from the logits of
            // the root node, whose only input is the token itself.
            if (commitTargetPrefix(state, target_model, last_accepted_token, pre_draft_pos, 1) < 1) {
                return abortRound(state, target_model, draft_model, 0, pre_draft_pos, last_accepted_token);
            }
            return finishRound(state, target_model, draft_model, 0, pre_draft_pos, first_target);
        }

        // Commit accepted tokens to KV cache (forwardTree didn't modify cache)
        const committed = commitTargetPrefix(state, target_model, last_accepted_token, pre_draft_pos, accepted);
        if (committed < accepted) {
            return abortRound(state, target_model, draft_model, committed, pre_draft_pos, last_accepted_token);
        }
        const bonus = target_model.forward(state.draft_tokens[accepted - 1]) catch |err| {
            std.log.warn("spec commit: bonus forward failed: {t}", .{err});
            return abortRound(state, target_model, draft_model, accepted, pre_draft_pos, last_accepted_token);
        };
        return finishRound(state, target_model, draft_model, accepted, pre_draft_pos, bonus);
    }
    return verifyDDTreeSequential(state, target_model, draft_model, last_accepted_token, &builder, &tree, pre_draft_pos);
}

fn verifyDDTreeSequential(
    state: *SpecState,
    target_model: *Model,
    draft_model: *Model,
    last_accepted_token: u32,
    builder: *const ddtree.DDTreeBuilder,
    tree: *const ddtree.CompiledTree,
    pre_draft_pos: usize,
) SpecResult {
    var accepted: u32 = 0;
    var current_parent: i32 = -1;
    var input_tok = last_accepted_token;
    // The batch attempt may have left the cache wherever its failed
    // forwardTree stopped; this path replays the prefix from scratch.
    rewindTarget(state, target_model, pre_draft_pos);

    while (true) {
        const target_next = target_model.forward(input_tok) catch |err| {
            std.log.warn("spec ddtree: target forward failed after {d} accepted: {t}", .{ accepted, err });
            return abortRound(state, target_model, draft_model, accepted, pre_draft_pos, last_accepted_token);
        };

        if (tree.findChild(current_parent, target_next)) |child_idx| {
            state.draft_tokens[accepted] = target_next;
            accepted += 1;
            current_parent = @intCast(child_idx);
            input_tok = target_next;
        } else {
            return finishRound(state, target_model, draft_model, accepted, pre_draft_pos, target_next);
        }

        if (accepted >= builder.n_nodes) break;
    }

    const bonus = target_model.forward(input_tok) catch |err| {
        std.log.warn("spec ddtree: bonus forward failed: {t}", .{err});
        return abortRound(state, target_model, draft_model, accepted, pre_draft_pos, last_accepted_token);
    };
    return finishRound(state, target_model, draft_model, accepted, pre_draft_pos, bonus);
}

/// Replay the context a tree verification predicted from into the target's KV.
///
/// `forwardTree` fills scratch attention buffers instead of the target's cache,
/// so every branch that hands tokens back for emission has to replay them
/// through plain forwards. `count` is the length of that context, counting
/// `last_accepted_token` as its first token: the cache ends at
/// `pre_draft_pos + count`, holding every emitted token except the round's
/// `next_token`, which the next round feeds as its first input.
///
/// Returns how many tokens reached the cache: `count`, or fewer if a forward
/// failed. A short count must go to `abortRound`, never report a prefix the
/// cache cannot back.
fn commitTargetPrefix(
    state: *SpecState,
    target_model: *Model,
    last_accepted_token: u32,
    pre_draft_pos: usize,
    count: u32,
) u32 {
    rewindTarget(state, target_model, pre_draft_pos);
    var commit_tok = last_accepted_token;
    for (0..count) |i| {
        _ = target_model.forward(commit_tok) catch |err| {
            std.log.warn("spec commit: target forward failed at token {d}/{d}: {t}", .{ i, count, err });
            return @intCast(i);
        };
        // A full-depth chain has `count == max_draft_tokens + 1`: no input follows the last forward.
        if (i + 1 < count) commit_tok = state.draft_tokens[i];
    }
    return count;
}

/// Exit for a forward that failed after `committed` tokens of the round
/// reached the target cache (`last_accepted_token`, then the drafts in order).
/// The first draft missing from the cache becomes the next token, so the
/// caller's `draft_tokens[0..accepted]` then `next_token` emits nothing twice
/// and the next round feeds it in. With nothing committed there is no token to
/// hand back, and the caller emits `last_accepted_token` again.
fn abortRound(state: *SpecState, target_model: *Model, draft_model: *Model, committed: u32, pre_draft_pos: usize, last_accepted_token: u32) SpecResult {
    if (committed == 0) {
        var result = finishRound(state, target_model, draft_model, 0, pre_draft_pos, last_accepted_token);
        result.failed = true;
        return result;
    }
    return finishRound(state, target_model, draft_model, committed - 1, pre_draft_pos, state.draft_tokens[committed - 1]);
}

/// Rewind the target to the round's committed position.
///
/// `setKvSeqLen` alone only rewinds attention. On a hybrid model the conv and
/// recurrence states keep whatever the drafter and any earlier verify attempt
/// pushed through them, so the snapshot `beginRound` took has to be put back
/// before the accepted prefix is replayed.
fn rewindTarget(state: *const SpecState, target_model: *Model, pre_draft_pos: usize) void {
    target_model.setKvSeqLen(pre_draft_pos);
    if (state.ssm_snapshot_len > 0)
        target_model.restoreSsmState(state.ssm_snapshot[0..state.ssm_snapshot_len]);
}

/// Shared exit path: record stats, sync draft KV cache, return result.
/// The drafter wrote `last_accepted_token` at `pre_draft_pos`, then draft j at
/// `pre_draft_pos + j + 1` for j < n_draft - 1, so it keeps the target's
/// `accepted + 1` tokens. On full acceptance it never forwarded the last draft
/// and stays one token short of the target; main.zig forwards it for linear
/// drafters.
fn finishRound(state: *SpecState, target_model: *Model, draft_model: *Model, accepted: u32, pre_draft_pos: usize, next_token: u32) SpecResult {
    state.recordRound(accepted);
    if (target_model.ptr != draft_model.ptr)
        draft_model.setKvSeqLen(pre_draft_pos + @min(accepted + 1, state.n_draft));
    return .{ .accepted = accepted, .next_token = next_token };
}

// ── Helpers ──────────────────────────────────────────────────────────────────

/// Sample from norm(max(0, p_target - p_draft)).
fn sampleResidual(target_probs: []const f32, draft_log_probs: []const f32, vs: u32, rng: std.Random, buf: []f32) u32 {
    const V8 = @Vector(8, f32);
    const zero: V8 = @splat(@as(f32, 0.0));
    const n: usize = vs;
    var sum_v: V8 = zero;
    // `buf` aliases `target_probs` in every caller, so the most likely target
    // token is tracked as the residual is written. Reading it back afterwards
    // would argmax the residual instead.
    var best: u32 = 0;
    var best_p: f32 = -1.0;
    var i: usize = 0;
    while (i + 8 <= n) : (i += 8) {
        const p: V8 = target_probs[i..][0..8].*;
        const chunk_max = @reduce(.Max, p);
        if (chunk_max > best_p) {
            for (0..8) |j| {
                if (target_probs[i + j] > best_p) {
                    best_p = target_probs[i + j];
                    best = @intCast(i + j);
                }
            }
        }
        const q = @exp(@as(V8, draft_log_probs[i..][0..8].*));
        const diff = @max(zero, p - q);
        buf[i..][0..8].* = diff;
        sum_v += diff;
    }
    var sum = @reduce(.Add, sum_v);
    while (i < n) : (i += 1) {
        if (target_probs[i] > best_p) {
            best_p = target_probs[i];
            best = @intCast(i);
        }
        const diff = @max(0.0, target_probs[i] - @exp(draft_log_probs[i]));
        buf[i] = diff;
        sum += diff;
    }
    if (sum <= 0) return best;
    var r = rng.float(f32) * sum;
    for (0..n) |j| {
        r -= buf[j];
        if (r <= 0) return @intCast(j);
    }
    return vs - 1;
}

/// Log-softmax: v_i = v_i - max - log(sum(exp(v - max))).
/// SIMD-optimized (8-wide), called per draft token on vocab-sized arrays.
fn logSoftmax(logits: []f32) void {
    if (logits.len == 0) return;
    const V8 = @Vector(8, f32);
    const n = logits.len;

    var max_v: V8 = @splat(-std.math.inf(f32));
    var i: usize = 0;
    while (i + 8 <= n) : (i += 8) {
        max_v = @max(max_v, @as(V8, logits[i..][0..8].*));
    }
    var max_val = @reduce(.Max, max_v);
    while (i < n) : (i += 1) max_val = @max(max_val, logits[i]);

    // All logits are -inf (e.g. after FR-Spec masking with empty intersection):
    // exp(-inf - (-inf)) = exp(NaN) → NaN propagation. Fill uniform instead.
    if (max_val == -std.math.inf(f32)) {
        const uniform = -@log(@as(f32, @floatFromInt(n)));
        @memset(logits, uniform);
        return;
    }

    const mv: V8 = @splat(max_val);
    var sum_v: V8 = @splat(@as(f32, 0.0));
    i = 0;
    while (i + 8 <= n) : (i += 8) {
        sum_v += @exp(@as(V8, logits[i..][0..8].*) - mv);
    }
    var sum_exp = @reduce(.Add, sum_v);
    while (i < n) : (i += 1) sum_exp += @exp(logits[i] - max_val);

    const offset = max_val + @log(sum_exp + log_softmax_eps);
    const ov: V8 = @splat(offset);
    i = 0;
    while (i + 8 <= n) : (i += 8) {
        logits[i..][0..8].* = @as(V8, logits[i..][0..8].*) - ov;
    }
    while (i < n) : (i += 1) logits[i] -= offset;
}

// ── Tests ────────────────────────────────────────────────────────────────────

/// Mock of a hybrid model: `kv_seq_len` rewinds by assignment, `ssm_state`
/// does not. Every forward advances both, so a verify round that rewinds only
/// the KV length leaves `ssm_state` carrying whatever the drafter pushed
/// through it.
const RecurrentMock = struct {
    eos_token_id: u32 = 42,
    vocab_size: u32 = 8,
    n_layers: u32 = 1,
    n_embd: u32 = 4,
    n_head: u32 = 1,
    n_head_kv: u32 = 1,
    kv_seq_len: usize = 10,
    logits_buf: []f32 = &.{},
    cancelled: std.atomic.Value(bool) = .init(false),
    be: struct {
        pub fn setThreadContext(_: *@This()) void {}
    } = .{},
    /// Stand-in for conv + recurrence state: one f32 the forwards accumulate.
    ssm_state: f32 = 0,
    forward_count: u32 = 0,
    /// Forward call (0-based) that fails, leaving state untouched.
    fail_at: u32 = std.math.maxInt(u32),

    pub fn forward(self: *RecurrentMock, _: u32) @import("../models/model.zig").ForwardError!u32 {
        if (self.forward_count == self.fail_at) return error.KVCacheFull;
        self.ssm_state += 1.0;
        self.kv_seq_len += 1;
        self.forward_count += 1;
        return 7;
    }
    pub fn prefill(_: *RecurrentMock, _: []const u32) @import("../models/model.zig").ForwardError!u32 {
        return 7;
    }
    pub fn resetCache(self: *RecurrentMock) void {
        self.ssm_state = 0;
    }
    pub fn cancel(_: *RecurrentMock) void {}
    pub fn getBlockTable(_: *RecurrentMock) []const u32 {
        return &.{};
    }
    pub fn ssmStateBytes(_: *const RecurrentMock) usize {
        return @sizeOf(f32);
    }
    pub fn saveSsmState(self: *const RecurrentMock, buf: []u8) usize {
        if (buf.len < @sizeOf(f32)) return 0;
        @memcpy(buf[0..@sizeOf(f32)], std.mem.asBytes(&self.ssm_state));
        return @sizeOf(f32);
    }
    pub fn restoreSsmState(self: *RecurrentMock, snapshot: []const u8) void {
        if (snapshot.len != @sizeOf(f32)) return;
        @memcpy(std.mem.asBytes(&self.ssm_state), snapshot);
    }
};

test "verify rewinds recurrent state the drafter advanced" {
    // Self-draft, ddtree and MTP modes draft through the target model, so by
    // the time verification starts the recurrent state has already run past
    // the committed position. setKvSeqLen cannot undo that: only the snapshot
    // beginRound took can. Without the restore the state keeps the drafter's
    // tokens and every later round compounds the drift.
    const model_mod = @import("../models/model.zig");
    var mock = RecurrentMock{ .ssm_state = 1.0, .kv_seq_len = 10 };
    var logits = [_]f32{ 0, 0, 0, 0, 0, 0, 0, 0 };
    mock.logits_buf = &logits;
    var model = model_mod.Model.from(RecurrentMock, &mock);

    var s = try SpecState.init(std.testing.allocator, 4, mock.vocab_size);
    defer s.deinit(std.testing.allocator);
    try s.reserveSsmRewind(std.testing.allocator, &model);
    try std.testing.expectEqual(@as(usize, @sizeOf(f32)), s.ssm_snapshot.len);

    const pre_draft_pos = model.kvSeqLen();
    s.beginRound(&model);
    try std.testing.expectEqual(@as(usize, @sizeOf(f32)), s.ssm_snapshot_len);

    // The drafter runs three tokens through the target.
    mock.ssm_state = 99.0;
    mock.kv_seq_len = pre_draft_pos + 3;

    // One draft token, which the mock (always predicting 7) rejects.
    s.n_draft = 1;
    s.draft_tokens[0] = 3;
    const result = verifySequential(&s, &model, &model, 1, pre_draft_pos, .{});

    try std.testing.expectEqual(@as(u32, 0), result.accepted);
    try std.testing.expectEqual(@as(u32, 7), result.next_token);
    // Rewound to the snapshot (1.0), then exactly one verify forward.
    try std.testing.expectApproxEqAbs(@as(f32, 2.0), mock.ssm_state, 1e-6);
    try std.testing.expectEqual(@as(usize, pre_draft_pos + 1), model.kvSeqLen());
}

fn testMockModel(mock: *RecurrentMock, logits: []f32) Model {
    mock.logits_buf = logits;
    return Model.from(RecurrentMock, mock);
}

test "verify forward failure does not emit the last accepted token twice" {
    var logits: [8]f32 = @splat(0);
    var mock = RecurrentMock{ .kv_seq_len = 10, .fail_at = 2 };
    var model = testMockModel(&mock, &logits);
    var s = try SpecState.init(std.testing.allocator, 4, mock.vocab_size);
    defer s.deinit(std.testing.allocator);

    // The mock predicts 7, so all three drafts match until forward 2 fails.
    s.n_draft = 3;
    s.draft_tokens[0..3].* = .{ 7, 7, 7 };
    const r = verifySequential(&s, &model, &model, 1, 10, .{});
    // The cache holds 1 and draft 0. Draft 1 is not in it, so it is the
    // next token and only draft 0 counts as accepted.
    try std.testing.expectEqual(@as(u32, 1), r.accepted);
    try std.testing.expectEqual(@as(u32, 7), r.next_token);
    try std.testing.expectEqual(@as(usize, 10 + r.accepted + 1), model.kvSeqLen());
}

test "verify failure before any commit marks the round failed" {
    var logits: [8]f32 = @splat(0);
    var mock = RecurrentMock{ .kv_seq_len = 10, .fail_at = 0 };
    var model = testMockModel(&mock, &logits);
    var s = try SpecState.init(std.testing.allocator, 4, mock.vocab_size);
    defer s.deinit(std.testing.allocator);
    s.n_draft = 2;
    s.draft_tokens[0..2].* = .{ 7, 7 };
    const r = verifySequential(&s, &model, &model, 1, 10, .{});
    try std.testing.expect(r.failed);
    try std.testing.expectEqual(@as(u32, 0), r.accepted);
    try std.testing.expectEqual(@as(usize, 10), model.kvSeqLen());
}

test "verify bonus failure reports the last draft as next, not accepted" {
    var logits: [8]f32 = @splat(0);
    var mock = RecurrentMock{ .kv_seq_len = 10, .fail_at = 2 };
    var model = testMockModel(&mock, &logits);
    var s = try SpecState.init(std.testing.allocator, 4, mock.vocab_size);
    defer s.deinit(std.testing.allocator);
    s.n_draft = 2;
    s.draft_tokens[0..2].* = .{ 7, 7 };
    const r = verifySequential(&s, &model, &model, 1, 10, .{});
    try std.testing.expectEqual(@as(u32, 1), r.accepted);
    try std.testing.expectEqual(@as(usize, 10 + r.accepted + 1), model.kvSeqLen());
}

/// Hybrid-model mock with a multi-token forward that predicts `tok + 1`.
const BatchMock = struct {
    eos_token_id: u32 = 42,
    vocab_size: u32 = 64,
    n_layers: u32 = 1,
    n_embd: u32 = 4,
    n_head: u32 = 1,
    n_head_kv: u32 = 1,
    kv_seq_len: usize = 10,
    logits_buf: []f32 = &.{},
    cancelled: std.atomic.Value(bool) = std.atomic.Value(bool).init(false),
    be: struct {
        pub fn setThreadContext(_: *@This()) void {}
    } = .{},
    /// Tokens run since the last restore; a rewind must put it back.
    ssm_state: u32 = 0,
    batch_calls: u32 = 0,
    /// Whether `keepBatchPrefix` succeeds (a model with batch checkpoints).
    keeps: bool = false,
    /// `ssm_state` before the last `forwardBatch`.
    batch_base: u32 = 0,

    pub fn forward(_: *BatchMock, _: u32) @import("../models/model.zig").ForwardError!u32 {
        return error.MissingTensor; // verify must take the batched path
    }
    pub fn forwardBatch(self: *BatchMock, toks: []const u32, out: []u32) @import("../models/model.zig").ForwardError!void {
        for (toks, out) |t, *o| o.* = t + 1;
        self.batch_base = self.ssm_state;
        self.kv_seq_len += toks.len;
        self.ssm_state += @intCast(toks.len);
        self.batch_calls += 1;
    }
    pub fn keepBatchPrefix(self: *BatchMock, keep: usize) bool {
        if (!self.keeps) return false;
        self.kv_seq_len -= self.ssm_state - self.batch_base - keep;
        self.ssm_state = self.batch_base + @as(u32, @intCast(keep));
        return true;
    }
    pub fn prefill(_: *BatchMock, _: []const u32) @import("../models/model.zig").ForwardError!u32 {
        return 0;
    }
    pub fn resetCache(_: *BatchMock) void {}
    pub fn cancel(_: *BatchMock) void {}
    pub fn getBlockTable(_: *BatchMock) []const u32 {
        return &.{};
    }
    pub fn ssmStateBytes(_: *const BatchMock) usize {
        return @sizeOf(u32);
    }
    pub fn saveSsmState(self: *const BatchMock, buf: []u8) usize {
        @memcpy(buf[0..@sizeOf(u32)], std.mem.asBytes(&self.ssm_state));
        return @sizeOf(u32);
    }
    pub fn restoreSsmState(self: *BatchMock, snapshot: []const u8) void {
        @memcpy(std.mem.asBytes(&self.ssm_state), snapshot);
    }
};

test "batched verify replays only the accepted prefix on a rejection" {
    var mock = BatchMock{};
    var model = Model.from(BatchMock, &mock);
    var s = try SpecState.init(std.testing.allocator, 4, mock.vocab_size);
    defer s.deinit(std.testing.allocator);
    try s.reserveSsmRewind(std.testing.allocator, &model);
    s.beginRound(&model);
    // Last token 1 predicts 2, 3; the third draft (9) misses 4.
    s.n_draft = 4;
    s.draft_tokens[0..4].* = .{ 2, 3, 9, 10 };
    const r = verifySequential(&s, &model, &model, 1, 10, .{});
    try std.testing.expectEqual(@as(u32, 2), r.accepted);
    try std.testing.expectEqual(@as(u32, 4), r.next_token);
    // Cache and recurrent state hold 1, 2, 3: verify pass plus one replay.
    try std.testing.expectEqual(@as(usize, 13), model.kvSeqLen());
    try std.testing.expectEqual(@as(u32, 3), mock.ssm_state);
    try std.testing.expectEqual(@as(u32, 2), mock.batch_calls);
}

test "batched verify keeps the accepted prefix from checkpoints without a replay" {
    var mock = BatchMock{ .keeps = true };
    var model = Model.from(BatchMock, &mock);
    var s = try SpecState.init(std.testing.allocator, 4, mock.vocab_size);
    defer s.deinit(std.testing.allocator);
    s.n_draft = 4;
    s.draft_tokens[0..4].* = .{ 2, 9, 4, 5 };
    const r = verifySequential(&s, &model, &model, 1, 10, .{});
    try std.testing.expectEqual(@as(u32, 1), r.accepted);
    try std.testing.expectEqual(@as(u32, 3), r.next_token);
    try std.testing.expectEqual(@as(usize, 12), model.kvSeqLen());
    try std.testing.expectEqual(@as(u32, 2), mock.ssm_state);
    try std.testing.expectEqual(@as(u32, 1), mock.batch_calls);
}

test "batched verify takes the bonus token on full acceptance" {
    var mock = BatchMock{};
    var model = Model.from(BatchMock, &mock);
    var s = try SpecState.init(std.testing.allocator, 4, mock.vocab_size);
    defer s.deinit(std.testing.allocator);
    s.n_draft = 3;
    s.draft_tokens[0..3].* = .{ 2, 3, 4 };
    const r = verifySequential(&s, &model, &model, 1, 10, .{});
    try std.testing.expectEqual(@as(u32, 3), r.accepted);
    try std.testing.expectEqual(@as(u32, 5), r.next_token);
    try std.testing.expectEqual(@as(usize, 14), model.kvSeqLen());
    try std.testing.expectEqual(@as(u32, 1), mock.batch_calls);
}

test "verify keeps the separate drafter's copy of the last accepted token" {
    var logits: [8]f32 = @splat(0);
    var target_mock = RecurrentMock{ .kv_seq_len = 10 };
    var target = testMockModel(&target_mock, &logits);
    // The drafter forwarded 1, 7, 3 at slots 10, 11, 12.
    var draft_mock = RecurrentMock{ .kv_seq_len = 13 };
    var draft_model = testMockModel(&draft_mock, &logits);
    var s = try SpecState.init(std.testing.allocator, 4, target_mock.vocab_size);
    defer s.deinit(std.testing.allocator);
    s.n_draft = 3;
    s.draft_tokens[0..3].* = .{ 7, 3, 5 };
    const r = verifySequential(&s, &target, &draft_model, 1, 10, .{});
    try std.testing.expectEqual(@as(u32, 1), r.accepted);
    // Both caches hold 1 and 7.
    try std.testing.expectEqual(target.kvSeqLen(), draft_model.kvSeqLen());
}

test "commitTargetPrefix replays a full-depth chain without reading past draft_tokens" {
    var logits: [8]f32 = @splat(0);
    var mock = RecurrentMock{ .kv_seq_len = 0 };
    var model = testMockModel(&mock, &logits);
    var s = try SpecState.init(std.testing.allocator, max_draft_tokens, mock.vocab_size);
    defer s.deinit(std.testing.allocator);
    @memset(&s.draft_tokens, 7);
    const count: u32 = max_draft_tokens + 1;
    try std.testing.expectEqual(count, commitTargetPrefix(&s, &model, 1, 0, count));
    try std.testing.expectEqual(@as(usize, count), model.kvSeqLen());
}

test "verifyDDTree with the maximum budget keeps the root inside the mask" {
    var logits: [8]f32 = @splat(0);
    var mock = RecurrentMock{ .kv_seq_len = 0 };
    var model = testMockModel(&mock, &logits);
    var s = try SpecState.init(std.testing.allocator, max_draft_tokens, 100);
    defer s.deinit(std.testing.allocator);
    s.n_draft = max_draft_tokens;
    for (0..max_draft_tokens) |d| {
        const row = s.draft_log_probs[d * 100 ..][0..100];
        for (row, 0..) |*v, i| v.* = -@as(f32, @floatFromInt(i)) * 0.01;
        s.depth_slices[d] = row;
    }
    // Budget is clamped to max_budget - 1 for tree nodes plus the root, so
    // the aug arrays indexed [0..total] with total = n_nodes + 1 stay in
    // bounds; a max-budget overrun there traps or desyncs the result. The
    // RecurrentMock has no forwardTree, so verifyDDTree falls back to the
    // sequential walk. Its forward always returns 7, but the depth slices
    // rank token 0 first at every depth: the child chain under token 0 is
    // token 0 again, never 7, so nothing is accepted and 7 is reported as
    // next_token after exactly one committed forward (kv 0 -> 1). Pinning
    // that exact outcome (not just call-does-not-crash) means a walk that
    // accepted token 0's chain, skipped the commit, or failed the round
    // fails here. finishRound must also run exactly once.
    const result = verifyDDTree(&s, &model, &model, 1, ddtree.max_budget, 0);
    try std.testing.expect(!result.failed);
    try std.testing.expectEqual(@as(u32, 0), result.accepted);
    try std.testing.expectEqual(@as(u32, 7), result.next_token);
    try std.testing.expectEqual(@as(u64, 1), s.total_rounds);
    try std.testing.expectEqual(@as(usize, result.accepted + 1), model.kvSeqLen());
}

test "draftLookahead rewinds the target when no branch matches" {
    var logits: [8]f32 = @splat(0);
    var mock = RecurrentMock{ .kv_seq_len = 10 };
    var model = testMockModel(&mock, &logits);
    var s = try SpecState.init(std.testing.allocator, 4, mock.vocab_size);
    defer s.deinit(std.testing.allocator);
    var la = ngram_mod.LookaheadState{};
    la.seed(&.{ 1, 2, 3, 4, 5 });
    const n = draftLookahead(&s, &model, 5, &la, &.{ 0, 0 });
    try std.testing.expectEqual(@as(u32, 0), n);
    try std.testing.expectEqual(@as(usize, 10), model.kvSeqLen());
}

test "draftLookahead stops on a forward error instead of drafting from it" {
    var logits: [8]f32 = @splat(0);
    var mock = RecurrentMock{ .kv_seq_len = 10, .fail_at = 1 };
    var model = testMockModel(&mock, &logits);
    var s = try SpecState.init(std.testing.allocator, 4, mock.vocab_size);
    defer s.deinit(std.testing.allocator);
    var la = ngram_mod.LookaheadState{};
    la.seed(&.{ 1, 2, 3, 4, 5 });
    const before = la.branch_len;
    try std.testing.expectEqual(@as(u32, 0), draftLookahead(&s, &model, 5, &la, &.{ 0, 0 }));
    try std.testing.expectEqualSlices(usize, &before, &la.branch_len);
    try std.testing.expectEqual(@as(usize, 10), model.kvSeqLen());
}

test "verify leaves attention-only models untouched by the rewind" {
    // ssmStateBytes() is 0, so reserveSsmRewind allocates nothing and the
    // restore never fires. The KV length stays the only rewind.
    const model_mod = @import("../models/model.zig");
    var mock = RecurrentMock{ .ssm_state = 5.0, .kv_seq_len = 4 };
    var logits = [_]f32{ 0, 0, 0, 0, 0, 0, 0, 0 };
    mock.logits_buf = &logits;
    var model = model_mod.Model.from(RecurrentMock, &mock);

    var s = try SpecState.init(std.testing.allocator, 4, mock.vocab_size);
    defer s.deinit(std.testing.allocator);
    // Skip reserveSsmRewind: stands in for a model with no SSM layers.
    try std.testing.expectEqual(@as(usize, 0), s.ssm_snapshot.len);

    s.beginRound(&model);
    try std.testing.expectEqual(@as(usize, 0), s.ssm_snapshot_len);

    s.n_draft = 1;
    s.draft_tokens[0] = 3;
    _ = verifySequential(&s, &model, &model, 1, 4, .{});
    try std.testing.expectApproxEqAbs(@as(f32, 6.0), mock.ssm_state, 1e-6);
}

test "target distribution carries the sampler truncation" {
    // Without this, `--spec-mode` silently dropped --top-k/--top-p/--min-p:
    // verification compared the draft against an untruncated softmax, so
    // tokens the sampler had filtered out could still be accepted.
    const model_mod = @import("../models/model.zig");
    var mock = RecurrentMock{};
    var logits = [_]f32{ 0.0, 1.0, 2.0, 8.0, 0.0, 0.0, 0.0, 0.0 };
    mock.logits_buf = &logits;
    var model = model_mod.Model.from(RecurrentMock, &mock);

    var s = try SpecState.init(std.testing.allocator, 4, mock.vocab_size);
    defer s.deinit(std.testing.allocator);
    var prng = std.Random.DefaultPrng.init(1);

    // top_k = 1 leaves only the argmax with any mass.
    const one = targetProbs(&s, &model, .{}, .{ .temperature = 1.0, .top_k = 1 }, prng.random());
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), one[3], 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, 0.0), one[2], 1e-5);

    // Untruncated: every token keeps mass and the vector sums to one.
    @memcpy(&logits, &[_]f32{ 0.0, 1.0, 2.0, 8.0, 0.0, 0.0, 0.0, 0.0 });
    const all = targetProbs(&s, &model, .{}, .{ .temperature = 1.0 }, prng.random());
    var sum: f32 = 0;
    for (all) |p| {
        try std.testing.expect(p > 0);
        sum += p;
    }
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), sum, 1e-5);

    // temperature 0 is greedy: one-hot on the argmax.
    @memcpy(&logits, &[_]f32{ 0.0, 1.0, 2.0, 8.0, 0.0, 0.0, 0.0, 0.0 });
    const greedy = targetProbs(&s, &model, .{}, .{ .temperature = 0 }, prng.random());
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), greedy[3], 1e-5);
}

test "SpecState init and stats" {
    var s = try SpecState.init(std.testing.allocator, 5, 100);
    defer s.deinit(std.testing.allocator);
    try std.testing.expectEqual(@as(u32, 5), s.k);
    try std.testing.expectEqual(@as(f32, 0), s.acceptanceRate());

    s.total_accepted = 8;
    s.total_drafted = 10;
    s.total_rounds = 2;
    try std.testing.expectApproxEqAbs(@as(f32, 0.8), s.acceptanceRate(), 0.01);
    try std.testing.expectApproxEqAbs(@as(f32, 4.0), s.meanAccepted(), 0.01);
}

test "SpecState init owns its buffers even when k is zero" {
    // The server frees a SpecState on the strength of init having succeeded,
    // not on k > 0. std.testing.allocator reports a leak when the buffers
    // below outlive the test, so a caller that skips deinit fails here.
    var s = try SpecState.init(std.testing.allocator, 0, 100);
    defer s.deinit(std.testing.allocator);
    try std.testing.expectEqual(@as(u32, 0), s.k);
    try std.testing.expectEqual(@as(usize, 0), s.draft_log_probs.len);
    try std.testing.expectEqual(@as(usize, 100), s.sampling_buf.len);
}

test "SpecState recordRound updates stats" {
    var s = try SpecState.init(std.testing.allocator, 5, 100);
    defer s.deinit(std.testing.allocator);

    s.n_draft = 5;
    s.recordRound(4);
    try std.testing.expectEqual(@as(u64, 4), s.total_accepted);
    try std.testing.expectEqual(@as(u64, 5), s.total_drafted);
    try std.testing.expectEqual(@as(u64, 1), s.total_rounds);
    try std.testing.expectApproxEqAbs(@as(f32, 0.8), s.acceptanceRate(), 0.01);

    s.n_draft = 3;
    s.recordRound(3);
    try std.testing.expectEqual(@as(u64, 7), s.total_accepted);
    try std.testing.expectEqual(@as(u64, 8), s.total_drafted);
    try std.testing.expectEqual(@as(u64, 2), s.total_rounds);
    try std.testing.expectApproxEqAbs(@as(f32, 3.5), s.meanAccepted(), 0.01);
}

test "optimalK returns configured k without sufficient data" {
    var s = try SpecState.init(std.testing.allocator, 5, 100);
    defer s.deinit(std.testing.allocator);

    // Without adaptive enabled, always returns configured k
    try std.testing.expectEqual(@as(u32, 5), s.optimalK());

    // With adaptive enabled but insufficient rounds, still returns configured k
    s.adaptive_k_enabled = true;
    s.total_rounds = 3;
    try std.testing.expectEqual(@as(u32, 5), s.optimalK());

    // After enough rounds, V2 adaptive uses current_k (sliding-window).
    // V2 activates at total_rounds >= 8; set current_k=3 to verify V2 path.
    s.total_rounds = 10;
    s.current_k = 3; // simulate V2 having converged to k=3
    const optimal = s.optimalK();
    // V2 should return current_k = 3
    try std.testing.expectEqual(@as(u32, 3), optimal);
}

test "logSoftmax and sampleResidual lanes keep scalar bits" {
    // logSoftmax reduces max/sum over 8 lanes then the tail and subtracts
    // one offset per lane; sampleResidual builds max(0, p - exp(q)) per
    // lane and sums lanes then the tail. Speculative decoding feeds both
    // from target/draft probabilities at vocab size, so pin them to scalar
    // references mirroring that association, every lane as integer bits.
    // Sizes straddle 8 including a short batch; -0 and extreme logits in.
    const allocator = std.testing.allocator;
    const sameBits = struct {
        fn f(want: f32, got: f32) bool {
            return (std.math.isNan(want) and std.math.isNan(got)) or
                @as(u32, @bitCast(want)) == @as(u32, @bitCast(got));
        }
    }.f;
    const dims = [_]usize{ 1, 2, 7, 8, 9, 17, 100 };
    for (dims) |n| {
        var prng = std.Random.DefaultPrng.init(4417);
        const rand = prng.random();
        const base = try allocator.alloc(f32, n);
        defer allocator.free(base);
        for (base) |*x| {
            x.* = switch (rand.int(u8) % 10) {
                0 => -0.0,
                1 => 0.0,
                2 => -100.0,
                3 => 100.0,
                else => rand.float(f32) * 40.0 - 20.0,
            };
        }
        // logSoftmax reference
        {
            const got = try allocator.alloc(f32, n);
            defer allocator.free(got);
            @memcpy(got, base);
            logSoftmax(got);
            const want = try allocator.alloc(f32, n);
            defer allocator.free(want);
            @memcpy(want, base);
            const V8 = @Vector(8, f32);
            var max_v: V8 = @splat(-std.math.inf(f32));
            var i: usize = 0;
            while (i + 8 <= n) : (i += 8) max_v = @max(max_v, @as(V8, want[i..][0..8].*));
            var max_val = @reduce(.Max, max_v);
            while (i < n) : (i += 1) max_val = @max(max_val, want[i]);
            if (max_val == -std.math.inf(f32)) {
                const uniform = -@log(@as(f32, @floatFromInt(n)));
                @memset(want, uniform);
            } else {
                const mv: V8 = @splat(max_val);
                var sum_v: V8 = @splat(@as(f32, 0.0));
                i = 0;
                while (i + 8 <= n) : (i += 8) sum_v += @exp(@as(V8, want[i..][0..8].*) - mv);
                var sum_exp = @reduce(.Add, sum_v);
                while (i < n) : (i += 1) sum_exp += @exp(want[i] - max_val);
                const offset = max_val + @log(sum_exp + log_softmax_eps);
                const ov: V8 = @splat(offset);
                i = 0;
                while (i + 8 <= n) : (i += 8) want[i..][0..8].* = @as(V8, want[i..][0..8].*) - ov;
                while (i < n) : (i += 1) want[i] -= offset;
            }
            for (want, got) |w, g| try std.testing.expect(sameBits(w, g));
        }
        // sampleResidual reference: buf aliases target (caller contract)
        {
            const tp = try allocator.alloc(f32, n);
            defer allocator.free(tp);
            const dl = try allocator.alloc(f32, n);
            defer allocator.free(dl);
            var s: f32 = 0;
            for (0..n) |j| {
                tp[j] = rand.float(f32);
                s += tp[j];
            }
            for (tp) |*x| x.* /= s;
            for (dl) |*x| x.* = rand.float(f32) * 12.0 - 12.0;
            const buf_got = try allocator.alloc(f32, n);
            defer allocator.free(buf_got);
            const buf_want = try allocator.alloc(f32, n);
            defer allocator.free(buf_want);
            var prng2 = std.Random.DefaultPrng.init(2024);
            const tok_got = sampleResidual(tp, dl, @intCast(n), prng2.random(), buf_got);
            // Reference with a fresh identically seeded rng: same draw.
            const V8 = @Vector(8, f32);
            var sum_v: V8 = @splat(@as(f32, 0.0));
            var best: u32 = 0;
            var best_p: f32 = -1.0;
            var k: usize = 0;
            const abuf = buf_want;
            while (k + 8 <= n) : (k += 8) {
                const p: V8 = tp[k..][0..8].*;
                const chunk_max = @reduce(.Max, p);
                if (chunk_max > best_p) {
                    for (0..8) |j| {
                        if (tp[k + j] > best_p) {
                            best_p = tp[k + j];
                            best = @intCast(k + j);
                        }
                    }
                }
                const qv = @exp(@as(V8, dl[k..][0..8].*));
                const diff = @max(@as(V8, @splat(@as(f32, 0.0))), p - qv);
                abuf[k..][0..8].* = diff;
                sum_v += diff;
            }
            var sum = @reduce(.Add, sum_v);
            while (k < n) : (k += 1) {
                if (tp[k] > best_p) {
                    best_p = tp[k];
                    best = @intCast(k);
                }
                const diff = @max(@as(f32, 0.0), tp[k] - @exp(dl[k]));
                abuf[k] = diff;
                sum += diff;
            }
            var prng3 = std.Random.DefaultPrng.init(2024);
            var tok_want: u32 = undefined;
            if (sum <= 0) {
                tok_want = best;
            } else {
                var r = prng3.random().float(f32) * sum;
                tok_want = @intCast(n - 1);
                for (0..n) |j| {
                    r -= abuf[j];
                    if (r <= 0) {
                        tok_want = @intCast(j);
                        break;
                    }
                }
            }
            try std.testing.expectEqual(tok_want, tok_got);
            for (buf_want, buf_got) |w, g| try std.testing.expect(sameBits(w, g));
        }
    }
    // All -inf logSoftmax: uniform fill.
    {
        const n: usize = 9;
        const got = try allocator.alloc(f32, n);
        defer allocator.free(got);
        for (got) |*x| x.* = -std.math.inf(f32);
        logSoftmax(got);
        const uniform = -@log(@as(f32, 9.0));
        for (got) |g| try std.testing.expect(sameBits(uniform, g));
    }
}

test "logSoftmax produces valid log-probabilities" {
    var logits = [_]f32{ 1.0, 2.0, 3.0 };
    logSoftmax(&logits);

    // All values should be <= 0 (log of probability)
    for (logits) |v| try std.testing.expect(v <= 0);

    // exp(log_probs) should sum to ~1.0
    var sum: f32 = 0;
    for (logits) |v| sum += @exp(v);
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), sum, 1e-5);

    // Largest input should have largest log-prob
    try std.testing.expect(logits[2] > logits[1]);
    try std.testing.expect(logits[1] > logits[0]);

    // log_softmax([1,2,3]) = x - log(e^1 + e^2 + e^3), verify against known values
    const log_sum_exp = @log(@as(f32, @exp(1.0) + @exp(2.0) + @exp(3.0)));
    try std.testing.expectApproxEqAbs(1.0 - log_sum_exp, logits[0], 1e-5);
    try std.testing.expectApproxEqAbs(2.0 - log_sum_exp, logits[1], 1e-5);
    try std.testing.expectApproxEqAbs(3.0 - log_sum_exp, logits[2], 1e-5);
}

test "SpecState recordRound with adaptive K profiling" {
    var s = try SpecState.init(std.testing.allocator, 5, 100);
    defer s.deinit(std.testing.allocator);

    s.adaptive_k_enabled = true;

    // Counters are per draft position: every drafted position is a trial,
    // and positions before the first rejection are successes.
    s.n_draft = 3;
    s.recordRound(2);
    try std.testing.expectEqualSlices(u32, &.{ 1, 1, 1, 0, 0 }, s.pos_total_counts[0..5]);
    try std.testing.expectEqualSlices(u32, &.{ 1, 1, 0, 0, 0 }, s.pos_accept_counts[0..5]);

    s.n_draft = 5;
    s.recordRound(4);
    try std.testing.expectEqualSlices(u32, &.{ 2, 2, 2, 1, 1 }, s.pos_total_counts[0..5]);
    try std.testing.expectEqualSlices(u32, &.{ 2, 2, 1, 1, 0 }, s.pos_accept_counts[0..5]);

    // Positions after the first rejection were never judged.
    s.n_draft = 5;
    s.recordRound(0);
    try std.testing.expectEqualSlices(u32, &.{ 3, 2, 2, 1, 1 }, s.pos_total_counts[0..5]);
    try std.testing.expectEqualSlices(u32, &.{ 2, 2, 1, 1, 0 }, s.pos_accept_counts[0..5]);

    // Cumulative stats should be correct
    try std.testing.expectEqual(@as(u64, 6), s.total_accepted);
    try std.testing.expectEqual(@as(u64, 13), s.total_drafted);
    try std.testing.expectEqual(@as(u64, 3), s.total_rounds);
}

test "dsparkTrimDraft trims from recorded rounds that reject at depth 1" {
    var s = try SpecState.init(std.testing.allocator, 4, 100);
    defer s.deinit(std.testing.allocator);
    s.adaptive_k_enabled = true;
    for (0..10) |_| {
        s.n_draft = 4;
        s.recordRound(1);
    }
    s.n_draft = 4;
    dsparkTrimDraft(&s);
    try std.testing.expectEqual(@as(u32, 2), s.n_draft);
}

test "reserveSsmRewind leaves no freed buffer behind on OOM" {
    const model_mod = @import("../models/model.zig");
    var mock = RecurrentMock{ .ssm_state = 1.0, .kv_seq_len = 0 };
    var logits = [_]f32{ 0, 0, 0, 0, 0, 0, 0, 0 };
    mock.logits_buf = &logits;
    var model = model_mod.Model.from(RecurrentMock, &mock);

    var failing = std.testing.FailingAllocator.init(std.testing.allocator, .{ .fail_index = 1 });
    const fa = failing.allocator();
    var s = try SpecState.init(std.testing.allocator, 4, mock.vocab_size);
    defer s.deinit(std.testing.allocator);
    // A snapshot sized for another model, so the reserve must reallocate.
    s.ssm_snapshot = try fa.alloc(u8, 1);
    try std.testing.expectError(error.OutOfMemory, s.reserveSsmRewind(fa, &model));
    try std.testing.expectEqual(@as(usize, 0), s.ssm_snapshot.len);
}

test "SpecState zero draft round" {
    var s = try SpecState.init(std.testing.allocator, 5, 100);
    defer s.deinit(std.testing.allocator);

    s.n_draft = 0;
    s.recordRound(0);
    try std.testing.expectEqual(@as(u64, 0), s.total_drafted);
    try std.testing.expectEqual(@as(u64, 1), s.total_rounds);
    try std.testing.expectEqual(@as(f32, 0), s.acceptanceRate());
    try std.testing.expectEqual(@as(f32, 0), s.meanAccepted());
}

test "logSoftmax single element" {
    var logits = [_]f32{5.0};
    logSoftmax(&logits);
    // Single element: log(1.0) = 0
    try std.testing.expectApproxEqAbs(@as(f32, 0.0), logits[0], 1e-4);
}

test "logSoftmax large input" {
    // Test with larger input to exercise SIMD path (>8 elements)
    var logits: [16]f32 = undefined;
    for (0..16) |i| logits[i] = @floatFromInt(i);

    logSoftmax(&logits);

    // All should be <= 0
    for (logits) |v| try std.testing.expect(v <= 0);

    // exp(log_probs) should sum to ~1.0
    var sum: f32 = 0;
    for (logits) |v| sum += @exp(v);
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), sum, 1e-4);

    // Last element should have the largest log-prob
    try std.testing.expect(logits[15] > logits[14]);
    try std.testing.expect(logits[14] > logits[0]);
}

test "logSoftmax empty is no-op" {
    var empty: [0]f32 = .{};
    logSoftmax(&empty);
    // Empty input must remain empty (early return before SIMD reductions).
    try std.testing.expectEqual(@as(usize, 0), empty.len);
}

test "sampleResidual all mass on draft returns target argmax fallback" {
    // When target <= draft everywhere, residual is all zeros → fallback to argmax(target)
    const target = [_]f32{ 0.1, 0.3, 0.6 };
    const draft_lp = [_]f32{ @log(@as(f32, 0.2)), @log(@as(f32, 0.4)), @log(@as(f32, 0.7)) };
    var buf: [3]f32 = undefined;
    var prng = std.Random.DefaultPrng.init(42);
    const tok = sampleResidual(&target, &draft_lp, 3, prng.random(), &buf);
    // Sum of residual is 0, function returns argmax(target) = 2 (0.6 is largest)
    try std.testing.expectEqual(@as(u32, 2), tok);
}

test "sampleResidual returns valid token" {
    const target = [_]f32{ 0.1, 0.3, 0.6 };
    const draft_lp = [_]f32{ @log(@as(f32, 0.5)), @log(@as(f32, 0.3)), @log(@as(f32, 0.2)) };
    var buf: [3]f32 = undefined;
    // Residual mass: target - draft = {-0.4, 0, 0.4} → clamp negatives → {0, 0, 0.4} → normalized
    // Token 2 should be strongly favored (all residual mass)
    var counts = [_]u32{ 0, 0, 0 };
    for (0..100) |seed| {
        var prng = std.Random.DefaultPrng.init(seed);
        const tok = sampleResidual(&target, &draft_lp, 3, prng.random(), &buf);
        try std.testing.expect(tok < 3);
        counts[tok] += 1;
    }
    // Token 2 must dominate (has all positive residual mass)
    try std.testing.expect(counts[2] > 50);
}

test "fuzz: all spec_decode functions" {
    try std.testing.fuzz({}, struct {
        fn f(_: void, smith: *std.testing.Smith) !void {
            const vocab_size: u32 = 16;

            // -- SpecState.init / deinit --
            const k_raw: u32 = smith.valueWithHash(u8, 0);
            const k: u32 = k_raw % @as(u32, max_draft_tokens) + 1;
            var s = try SpecState.init(std.testing.allocator, k, vocab_size);
            defer s.deinit(std.testing.allocator);

            // -- SpecState.acceptanceRate (zero state) --
            const rate0 = s.acceptanceRate();
            try std.testing.expect(rate0 == 0);

            // -- SpecState.meanAccepted (zero state) --
            const mean0 = s.meanAccepted();
            try std.testing.expect(mean0 == 0);

            // -- SpecState.recordRound --
            const n_draft_raw: u32 = smith.valueWithHash(u8, 1);
            s.n_draft = n_draft_raw % @as(u32, max_draft_tokens);
            s.adaptive_k_enabled = (smith.valueWithHash(u8, 2) & 1) != 0;
            const accepted_val: u32 = @as(u32, smith.valueWithHash(u8, 3)) % (s.n_draft + 1);
            s.recordRound(accepted_val);
            try std.testing.expect(s.total_rounds == 1);
            try std.testing.expect(s.total_accepted == accepted_val);

            // -- SpecState.acceptanceRate (after round) --
            // One round with n_draft drafted and accepted_val accepted:
            // rate is their exact quotient, bounded in [0,1] by construction.
            const rate1 = s.acceptanceRate();
            const expected_rate: f32 = if (s.n_draft == 0)
                0
            else
                @as(f32, @floatFromInt(accepted_val)) / @as(f32, @floatFromInt(s.n_draft));
            try std.testing.expectApproxEqAbs(expected_rate, rate1, 1e-6);

            // -- SpecState.meanAccepted (after round) --
            // total_rounds == 1 and total_accepted == accepted_val, so the mean
            // is exactly the round's acceptance (not merely non-negative).
            const mean1 = s.meanAccepted();
            try std.testing.expectApproxEqAbs(
                @as(f32, @floatFromInt(accepted_val)),
                mean1,
                1e-6,
            );

            // -- SpecState.optimalK --
            // Populate enough rounds for the adaptive path
            s.total_rounds = 20;
            const ok = s.optimalK();
            try std.testing.expect(ok >= 1 and ok <= @as(u32, max_draft_tokens));

            // -- logSoftmax (private but accessible in-file tests) --
            var logits: [vocab_size]f32 = undefined;
            for (0..vocab_size) |i| {
                const raw = smith.valueWithHash(i16, @intCast(i + 100));
                logits[i] = @as(f32, @floatFromInt(raw)) * 0.01;
            }
            logSoftmax(&logits);
            var sum_exp: f32 = 0;
            for (logits) |v| {
                try std.testing.expect(v <= 0.001); // log-probs are <= 0 (with eps tolerance)
                sum_exp += @exp(v);
            }
            try std.testing.expectApproxEqAbs(@as(f32, 1.0), sum_exp, 1e-3);

            // -- sampleResidual --
            var target_probs: [vocab_size]f32 = undefined;
            var draft_lp: [vocab_size]f32 = undefined;
            var sample_buf: [vocab_size]f32 = undefined;
            const temp_raw = smith.valueWithHash(u8, 50);
            const temp: f32 = @as(f32, @floatFromInt(temp_raw)) * 0.02 + 0.01;
            for (0..vocab_size) |i| {
                const raw = smith.valueWithHash(i16, @intCast(i + 200));
                target_probs[i] = @as(f32, @floatFromInt(raw)) * 0.01;
            }
            const dist = math_ops.truncatedDist(&target_probs, temp, 0, 1.0);
            var prob_sum: f32 = 0;
            if (dist.sum > 0 and std.math.isFinite(dist.sum)) {
                for (&target_probs) |*p| {
                    p.* /= dist.sum;
                    try std.testing.expect(p.* >= 0);
                    prob_sum += p.*;
                }
                try std.testing.expectApproxEqAbs(@as(f32, 1.0), prob_sum, 1e-3);
            }
            for (0..vocab_size) |i| {
                const raw = smith.valueWithHash(i16, @intCast(i + 300));
                draft_lp[i] = @as(f32, @floatFromInt(raw)) * 0.01;
            }
            logSoftmax(&draft_lp);
            var prng = std.Random.DefaultPrng.init(smith.valueWithHash(u64, 99));
            const sampled = sampleResidual(&target_probs, &draft_lp, vocab_size, prng.random(), &sample_buf);
            try std.testing.expect(sampled < vocab_size);

            // sampleResidual is a probability distribution over vocab_size: the
            // residual buffer must be non-negative and integrate to at most
            // sum(target) = 1, so a regression that samples from the wrong
            // norm (e.g. unclamped negatives cancelling positives) fails here
            // even though the sampled index alone would still be in range.
            var resid_sum: f32 = 0;
            for (sample_buf) |v| {
                try std.testing.expect(v >= 0);
                resid_sum += v;
            }
            try std.testing.expect(resid_sum <= 1.0 + 1e-3);

            // SpecResult must carry the recorded acceptance through verbatim:
            // a field swap at construction would corrupt round accounting.
            const sr = SpecResult{ .accepted = accepted_val, .next_token = 0 };
            try std.testing.expectEqual(accepted_val, sr.accepted);
            try std.testing.expectEqual(@as(u32, 0), sr.next_token);

            // -- Model-dependent pub fns: comptime-verify reachability --
            // draftMtp, draft, draftWithLogits, verifySequential,
            // verifySampling, verifyDDTree all require *Model (vtable runtime).
            // Verify they exist and are callable at comptime.
            comptime {
                _ = &draftMtp;
                _ = &draft;
                _ = &draftWithLogits;
                _ = &verifySequential;
                _ = &verifySampling;
                _ = &verifyDDTree;
            }
        }
    }.f, .{});
}

test "dflash2HybridNgram extends agreeing blocks, keeps disagreeing ones" {
    var s = try SpecState.init(std.testing.allocator, 8, 64);
    defer s.deinit(std.testing.allocator);
    var ng = ngram_mod.NgramState{};
    // NgramState.propose matches the tail of *history* against an earlier
    // occurrence in history; it never sees draft_tokens. So the history has to
    // repeat a run of at least min_ngram (3) tokens or propose returns 0 and
    // this function is a no-op. Here the trailing "10 11 12" repeats the run at
    // index 0, so the proposal is whatever followed it: 13 14 7 8 9 10 11 12.
    for ([_]u32{ 10, 11, 12, 13, 14, 7, 8, 9, 10, 11, 12 }) |t| ng.push(t);

    // Drafter's picks match the proposal head, so the block extends to budget.
    s.draft_tokens[0] = 13;
    s.draft_tokens[1] = 14;
    s.n_draft = 2;
    dflash2HybridNgram(&s, &ng, null, 8);
    try std.testing.expectEqual(@as(u32, 8), s.n_draft);
    try std.testing.expectEqual(@as(u32, 7), s.draft_tokens[2]);

    // Pure disagreement: drafter proposes unrelated tokens; untouched.
    s.draft_tokens[0] = 99;
    s.draft_tokens[1] = 98;
    s.n_draft = 2;
    dflash2HybridNgram(&s, &ng, null, 8);
    try std.testing.expectEqual(@as(u32, 2), s.n_draft);
    try std.testing.expectEqual(@as(u32, 99), s.draft_tokens[0]);

    // Partial agreement: the n-gram tail continues a prefix the drafter left.
    s.draft_tokens[0] = 13;
    s.draft_tokens[1] = 98;
    s.n_draft = 2;
    dflash2HybridNgram(&s, &ng, null, 8);
    try std.testing.expectEqual(@as(u32, 2), s.n_draft);
}

test "dsparkTrimDraft with no history uses default prior" {
    var s = try SpecState.init(std.testing.allocator, 10, 100);
    defer s.deinit(std.testing.allocator);

    s.n_draft = 8;
    // No pos_accept_counts/pos_total_counts set, all zeros → uses 0.75 prior.
    // survival = 0.75^k: at k=1 → 0.75, k=2 → 0.5625, k=3 → 0.4219, k=4 → 0.3164,
    //                     k=5 → 0.2373, k=6 → 0.1780, k=7 → 0.1335 < 0.15 → trims at k=7
    dsparkTrimDraft(&s);
    // Should trim before reaching 8 since 0.75^7 ≈ 0.1335 < 0.15
    try std.testing.expect(s.n_draft < 8);
    try std.testing.expect(s.n_draft >= 6); // 0.75^6 ≈ 0.178 > 0.15, so at least 6
}

test "dsparkTrimDraft with high acceptance keeps all drafts" {
    var s = try SpecState.init(std.testing.allocator, 5, 100);
    defer s.deinit(std.testing.allocator);

    s.n_draft = 4;
    // Set high acceptance at all depths (90%)
    for (0..4) |k| {
        s.pos_total_counts[k] = 10;
        s.pos_accept_counts[k] = 9; // 0.9 acceptance
    }
    dsparkTrimDraft(&s);
    // 0.9^4 = 0.6561 >> 0.15 → should keep all 4
    try std.testing.expectEqual(@as(u32, 4), s.n_draft);
}

test "dsparkTrimDraft trims at low-acceptance depth" {
    var s = try SpecState.init(std.testing.allocator, 10, 100);
    defer s.deinit(std.testing.allocator);

    s.n_draft = 5;
    // Depth 0: good (0.9), Depth 1: terrible (0.1)
    s.pos_total_counts[0] = 10;
    s.pos_accept_counts[0] = 9;
    s.pos_total_counts[1] = 10;
    s.pos_accept_counts[1] = 1; // 0.1
    s.pos_total_counts[2] = 10;
    s.pos_accept_counts[2] = 9;
    dsparkTrimDraft(&s);
    // survival after depth 1 = 0.9 * 0.1 = 0.09 < 0.15 → trim at k=2
    try std.testing.expectEqual(@as(u32, 2), s.n_draft);
}

test "dsparkTrimDraft no-op for single draft" {
    var s = try SpecState.init(std.testing.allocator, 5, 100);
    defer s.deinit(std.testing.allocator);

    s.n_draft = 1;
    dsparkTrimDraft(&s);
    try std.testing.expectEqual(@as(u32, 1), s.n_draft);

    s.n_draft = 0;
    dsparkTrimDraft(&s);
    try std.testing.expectEqual(@as(u32, 0), s.n_draft);
}

test "applyFrSpecMask sets non-mapped to -inf" {
    var logits = [_]f32{ 1.0, 2.0, 3.0, 4.0 };
    const mask = [_]bool{ true, false, true, false };
    applyFrSpecMask(&logits, &mask);
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), logits[0], 1e-6);
    try std.testing.expect(logits[1] == -std.math.inf(f32));
    try std.testing.expectApproxEqAbs(@as(f32, 3.0), logits[2], 1e-6);
    try std.testing.expect(logits[3] == -std.math.inf(f32));
}

test "applyFrSpecMask masks excess logits beyond mask length" {
    var logits = [_]f32{ 1.0, 2.0, 3.0, 4.0, 5.0 };
    const mask = [_]bool{ true, true, false };
    applyFrSpecMask(&logits, &mask);
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), logits[0], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 2.0), logits[1], 1e-6);
    try std.testing.expect(logits[2] == -std.math.inf(f32));
    // Beyond mask length: also -inf
    try std.testing.expect(logits[3] == -std.math.inf(f32));
    try std.testing.expect(logits[4] == -std.math.inf(f32));
}

test "loadTokenMask rejects malformed and out-of-range ids" {
    const io = std.testing.io;
    const cases = [_]struct { body: []const u8, ok: bool }{
        .{ .body = "1 3,\n2\r\n", .ok = true },
        .{ .body = "1 x3 2\n", .ok = false },
        .{ .body = "1 4\n", .ok = false },
    };
    var path_buf: [64]u8 = undefined;
    const path = try std.mem.print(&path_buf, "test_token_map_{d}.txt", .{std.c.getpid()});
    defer std.Io.Dir.cwd().deleteFile(io, path) catch {};
    for (cases) |c| {
        {
            var f = try std.Io.Dir.cwd().createFile(io, path, .{ .truncate = true });
            defer f.close(io);
            try f.writePositionalAll(io, c.body, 0);
        }
        if (c.ok) {
            const mask = try loadTokenMask(io, std.testing.allocator, path, 4);
            defer std.testing.allocator.free(mask);
            try std.testing.expectEqualSlices(bool, &.{ false, true, true, true }, mask);
        } else {
            try std.testing.expectError(error.InvalidTokenMap, loadTokenMask(io, std.testing.allocator, path, 4));
        }
    }
}

test "adaptive K V2 sliding window adjusts current_k" {
    var s = try SpecState.init(std.testing.allocator, 5, 100);
    defer s.deinit(std.testing.allocator);
    s.adaptive_k_enabled = true;

    // Simulate 8 rounds with low acceptance to trigger k reduction
    for (0..8) |_| {
        s.n_draft = 5;
        s.recordRound(1); // only 1/5 accepted = 20% < 30% threshold
    }
    // After 8 rounds of low acceptance, current_k should have decreased
    try std.testing.expect(s.current_k < 5);

    // Now simulate 8 rounds with high acceptance to trigger k increase
    const low_k = s.current_k;
    for (0..8) |_| {
        s.n_draft = s.current_k;
        s.recordRound(s.current_k); // 100% accepted > 80% threshold
    }
    try std.testing.expect(s.current_k >= low_k);
}
