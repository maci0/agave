//! Math primitives (argmax, softplus, sigmoid, GELU), sampling strategies
//! (top-k/top-p/min-p/XTC/Mirostat), repetition penalties (frequency/presence/DRY),
//! and log-probability extraction, shared across model architectures and the HTTP server.

const std = @import("std");

/// Constant for GELU tanh approximation: sqrt(2/pi).
pub const sqrt_2_over_pi: f32 = 0.7978845608028654;
/// Cubic coefficient in the GELU tanh approximation.
pub const gelu_coeff: f32 = 0.044715;
/// Softplus stability threshold: for x > this value, softplus(x) ≈ x.
const softplus_threshold: f32 = 20.0;
/// GELU tanh-argument clamp upper bound (prevents exp overflow).
pub const gelu_clamp_hi: f32 = 10.0;
/// GELU tanh-argument clamp lower bound (prevents exp overflow).
pub const gelu_clamp_lo: f32 = -10.0;
/// Maximum top-k value for stack-allocated selection buffer in sampleToken.
pub const max_top_k: usize = 1024;
/// Largest DRY `allowed_length` the CLI and server accept.
pub const max_dry_length: u32 = 16;
/// Maximum candidates for top-p nucleus sampling buffer.
/// Caps the number of probabilities tracked during threshold computation.
const nucleus_max_candidates: usize = 1024;
/// Maximum top-N for stack-allocated logprob selection buffer in topLogProbs.
pub const max_top_logprobs: usize = 20;
/// Minimum probability floor for log-probability computation (prevents -inf from log(0)).
const log_prob_epsilon: f32 = 1e-10;
/// Mirostat mu clamp multiplier: mu is clamped to [0, mirostat_mu_clamp_factor * tau]
/// after each update to prevent exp(-mu) overflow when mu drifts very negative.
const mirostat_mu_clamp_factor: f32 = 2.0;
/// 8-wide SIMD vector type for f32, used across all SIMD helpers in this module.
const V8 = @Vector(8, f32);

/// SIMD max-reduce over f32 slice. Used by argmax, softmax, log-sum-exp, and sampling.
inline fn simdMaxF32(buf: []const f32) f32 {
    var max_v: V8 = @splat(-std.math.inf(f32));
    var i: usize = 0;
    while (i + 8 <= buf.len) : (i += 8) {
        max_v = @max(max_v, @as(V8, buf[i..][0..8].*));
    }
    var m = @reduce(.Max, max_v);
    while (i < buf.len) : (i += 1) m = @max(m, buf[i]);
    return m;
}

/// Set by the first all-NaN `maxWithIndex`, so a run of NaN logits costs one
/// stderr write instead of one per sampled token.
var argmax_nan_warned: std.atomic.Value(bool) = .init(false);

/// Maximum of `buf` and the index of its first occurrence, in one pass.
/// Callers that need both take this instead of a separate `argmax`, so a
/// vocabulary-sized sweep is not paid twice. An all-NaN buffer reports index 0.
inline fn maxWithIndex(buf: []const f32) struct { val: f32, idx: u32 } {
    if (buf.len == 0) return .{ .val = -std.math.inf(f32), .idx = 0 };
    const V8u = @Vector(8, u32);
    const neg_inf = -std.math.inf(f32);
    const neg_inf_v: V8 = @splat(neg_inf);
    var best_val: f32 = neg_inf;
    var best_idx: u32 = 0;
    var found_finite = false;
    var i: usize = 0;

    if (buf.len >= 8) {
        // Start aligned at index 0; NaN lanes stay un-found until a valid value appears.
        const first: V8 = buf[0..8].*;
        const valid = first == first;
        var best_v: V8 = @select(f32, valid, first, neg_inf_v);
        var best_idx_v: V8u = .{ 0, 1, 2, 3, 4, 5, 6, 7 };
        var found_arr: [8]bool = valid;
        var all_found = @reduce(.And, valid);
        var idx_v: V8u = .{ 8, 9, 10, 11, 12, 13, 14, 15 };
        const step_v: V8u = @splat(8);
        i = 8;

        while (i + 8 <= buf.len) : (i += 8) {
            const chunk: V8 = buf[i..][0..8].*;
            if (all_found) {
                // Strict `>` ignores NaNs and preserves first-occurrence tie-break.
                const better = chunk > best_v;
                if (@reduce(.Or, better)) {
                    best_v = @select(f32, better, chunk, best_v);
                    best_idx_v = @select(u32, better, idx_v, best_idx_v);
                }
            } else {
                const c_arr: [8]f32 = chunk;
                var b_arr: [8]f32 = best_v;
                var bi_arr: [8]u32 = best_idx_v;
                all_found = true;
                for (0..8) |l| {
                    const v = c_arr[l];
                    if (v != v) {
                        if (!found_arr[l]) all_found = false;
                        continue;
                    }
                    if (!found_arr[l] or v > b_arr[l]) {
                        b_arr[l] = v;
                        bi_arr[l] = @intCast(i + l);
                        found_arr[l] = true;
                    }
                }
                best_v = b_arr;
                best_idx_v = bi_arr;
            }
            idx_v += step_v;
        }

        const b_arr: [8]f32 = best_v;
        const bi_arr: [8]u32 = best_idx_v;
        for (0..8) |l| {
            if (!found_arr[l]) continue;
            if (!found_finite or b_arr[l] > best_val or (b_arr[l] == best_val and bi_arr[l] < best_idx)) {
                best_val = b_arr[l];
                best_idx = bi_arr[l];
                found_finite = true;
            }
        }
    }

    while (i < buf.len) : (i += 1) {
        const v = buf[i];
        if (std.math.isNan(v)) continue;
        if (!found_finite or v > best_val) {
            best_val = v;
            best_idx = @intCast(i);
            found_finite = true;
        }
    }
    if (!found_finite) {
        if (!argmax_nan_warned.swap(true, .monotonic)) std.log.warn("argmax: NaN detected in logits", .{});
        return .{ .val = neg_inf, .idx = 0 };
    }
    return .{ .val = best_val, .idx = best_idx };
}

/// Return index of maximum element (first occurrence on ties).
/// Single pass over `buf` (SIMD chunks + scalar tail), avoids the prior
/// max-then-rescan pattern that touched every logit twice on greedy decode.
/// Returns 0 for empty input.
pub fn argmax(buf: []const f32) u32 {
    return maxWithIndex(buf).idx;
}

/// Select the top-k elements from `scores` by value.
/// Uses min-replacement: for each score, replaces the smallest current
/// top-k entry if the new score is larger. O(n*k), no heap allocation.
/// Output order is not sorted, callers that need sorted results must
/// sort the output arrays themselves.
pub fn topKExperts(
    scores: []const f32,
    k: usize,
    out_indices: []usize,
    out_scores: []f32,
) void {
    std.debug.assert(k > 0);
    std.debug.assert(out_indices.len >= k);
    std.debug.assert(out_scores.len >= k);
    @memset(out_scores[0..k], -std.math.inf(f32));
    @memset(out_indices[0..k], 0);
    // Track min across iterations; rescan only after insertion.
    var min_idx: usize = 0;
    var min_val = out_scores[0];
    for (scores, 0..) |score, i| {
        if (score > min_val) {
            out_scores[min_idx] = score;
            out_indices[min_idx] = i;
            // Rescan for new min only when we insert
            min_idx = 0;
            min_val = out_scores[0];
            for (1..k) |j| {
                if (out_scores[j] < min_val) {
                    min_val = out_scores[j];
                    min_idx = j;
                }
            }
        }
    }
}

/// SIMD dot product of two f32 slices.
pub inline fn simdDotF32(a: [*]const f32, b: [*]const f32, n: usize) f32 {
    var acc: V8 = @splat(0.0);
    var i: usize = 0;
    while (i + 8 <= n) : (i += 8) {
        acc = @mulAdd(V8, @as(V8, a[i..][0..8].*), @as(V8, b[i..][0..8].*), acc);
    }
    var s = @reduce(.Add, acc);
    while (i < n) : (i += 1) s += a[i] * b[i];
    return s;
}

/// SIMD in-place uniform scale: buf[i] *= scale.
pub inline fn simdScaleF32(buf: [*]f32, scale: f32, n: usize) void {
    const sv: V8 = @splat(scale);
    var i: usize = 0;
    while (i + 8 <= n) : (i += 8) {
        buf[i..][0..8].* = @as(V8, buf[i..][0..8].*) * sv;
    }
    while (i < n) : (i += 1) buf[i] *= scale;
}

/// Numerically stable softplus: log(1 + exp(x)).
/// For large x (> 20), softplus(x) ≈ x since 1 + exp(x) ≈ exp(x) in float precision.
pub inline fn softplus(x: f32) f32 {
    return if (x > softplus_threshold) x else @log(1.0 + @exp(x));
}

/// Standard sigmoid activation: 1 / (1 + exp(-x)).
pub inline fn sigmoid(x: f32) f32 {
    return 1.0 / (1.0 + @exp(-x));
}

/// SiLU (Sigmoid Linear Unit) activation: x * sigmoid(x).
/// Scalar version for use in per-element loops (e.g., MoE expert paths).
pub inline fn silu(x: f32) f32 {
    return x * sigmoid(x);
}

/// Squared ReLU activation in-place: x[i] = max(0, x[i])². SIMD-optimized.
pub fn applyReluSquared(x: []f32) void {
    const zero: V8 = @splat(0.0);
    var i: usize = 0;
    while (i + 8 <= x.len) : (i += 8) {
        const v: V8 = x[i..][0..8].*;
        const r = @max(v, zero);
        x[i..][0..8].* = r * r;
    }
    while (i < x.len) : (i += 1) {
        const v = @max(x[i], 0.0);
        x[i] = v * v;
    }
}

/// GELU activation in-place (tanh approximation), SIMD-optimized.
/// Tanh computed via clamped exp to avoid overflow.
pub fn applyGelu(x: []f32) void {
    const one: V8 = @splat(1.0);
    const two: V8 = @splat(2.0);
    const coeff_v: V8 = @splat(gelu_coeff);
    const s2p_v: V8 = @splat(sqrt_2_over_pi);
    const clamp_hi: V8 = @splat(gelu_clamp_hi);
    const clamp_lo: V8 = @splat(gelu_clamp_lo);

    var i: usize = 0;
    while (i + 8 <= x.len) : (i += 8) {
        const a: V8 = x[i..][0..8].*;
        const inner = s2p_v * @mulAdd(V8, coeff_v * a * a, a, a);
        const clamped = @min(clamp_hi, @max(clamp_lo, inner));
        const e2 = @exp(two * clamped);
        x[i..][0..8].* = a - a / (e2 + one);
    }
    while (i < x.len) : (i += 1) {
        const a = x[i];
        const inner = sqrt_2_over_pi * @mulAdd(f32, gelu_coeff * a * a, a, a);
        const clamped = @min(gelu_clamp_hi, @max(gelu_clamp_lo, inner));
        const e2 = @exp(2.0 * clamped);
        x[i] = a - a / (e2 + 1.0);
    }
}

/// Empty marker for `UniqTokenSet`. Vocabulary ids stay far below it.
const uniq_set_empty: u32 = std.math.maxInt(u32);
/// Smallest `UniqTokenSet` table, in slots.
const uniq_set_min_bits: u5 = 6;
/// Largest `UniqTokenSet` table, in slots. Fixes the stack footprint at 32 KiB.
const uniq_set_max_bits: u5 = 13;

/// Stack-allocated open-addressing set of u32 token ids, so the samplers can
/// deduplicate a generation history without allocating.
const UniqTokenSet = struct {
    buf: [1 << uniq_set_max_bits]u32 = undefined,
    set: []u32,
    mask: u32,

    /// Right-sizes the table to ~2x `n` so the load factor stays under 50%,
    /// which is what makes the probe loop terminate on a miss.
    ///
    /// Fills the caller's instance: `set` points into `self.buf`, so a
    /// by-value `init` would leave it aimed at the callee's dead stack frame.
    fn init(self: *UniqTokenSet, n: usize) void {
        const needed = std.math.mul(usize, n, 2) catch (1 << uniq_set_max_bits);
        var bits: u5 = uniq_set_min_bits;
        while (bits < uniq_set_max_bits) : (bits += 1) {
            if ((@as(usize, 1) << bits) >= needed) break;
        }
        const size = @as(usize, 1) << bits;
        self.mask = @intCast(size - 1);
        self.set = self.buf[0..size];
        @memset(self.set, uniq_set_empty);
    }

    /// True the first time `tok` is inserted, false on every later repeat.
    /// A full table reports false rather than probing forever: the sizing
    /// invariant makes that unreachable, and a wrong answer beats a hang.
    fn insert(self: *UniqTokenSet, tok: u32) bool {
        var slot = tok & self.mask;
        for (0..self.set.len) |_| {
            if (self.set[slot] == uniq_set_empty) {
                self.set[slot] = tok;
                return true;
            }
            if (self.set[slot] == tok) return false;
            slot = (slot +% 1) & self.mask;
        }
        return false;
    }
};

/// Apply repetition penalty: divide positive logits, multiply negative by `penalty`.
/// Standard repeat penalty (Keskar et al. 2019). penalty > 1.0 = more suppression.
///
/// `penalty` is a single factor, so it is applied once per distinct token.
/// Re-applying it per occurrence would raise it to the number of times the
/// token appears: at `--repeat-penalty 1.2` a token generated 30 times would
/// be suppressed by 1.2^30 (about 237x) instead of 1.2x, and the error grows
/// with the length of the output rather than staying a fixed nudge.
pub fn applyRepeatPenalty(logits: []f32, recent_ids: []const u32, penalty: f32) void {
    // Non-finite or non-positive penalty (NaN from a caller) would turn
    // penalized logits NaN via / or *; ReleaseFast drops any assert here,
    // so guard before it.
    if (penalty == 1.0 or !(penalty > 0) or !std.math.isFinite(penalty) or recent_ids.len == 0) return;
    std.debug.assert(penalty > 0);
    var seen: UniqTokenSet = undefined;
    seen.init(recent_ids.len);
    for (recent_ids) |tok_id| {
        if (tok_id >= logits.len) continue;
        if (!seen.insert(tok_id)) continue;
        if (logits[tok_id] > 0) {
            logits[tok_id] /= penalty;
        } else {
            logits[tok_id] *= penalty;
        }
    }
}

/// Apply logit bias: add bias values to specific token logits.
/// OpenAI API `logit_bias` parameter: {"token_id": bias, ...}.
pub fn applyLogitBias(logits: []f32, ids: []const u32, biases: []const f32, count: u32) void {
    const n = @min(count, @min(ids.len, biases.len));
    for (0..n) |i| {
        if (ids[i] < logits.len) logits[ids[i]] += biases[i];
    }
}

/// Multiplicative base for the rolling polynomial hash over trailing `al`-grams in `applyDry`.
const dry_hash_base: u64 = 0x9e3779b97f4a7c15;

/// DRY (Don't Repeat Yourself) sampling: penalize tokens that would continue
/// a repeated n-gram sequence. For each candidate token, check if appending it
/// would create an n-gram that already appeared in the recent output.
/// `multiplier` scales the penalty; `allowed_length` sets minimum repeat length.
pub fn applyDry(logits: []f32, recent_ids: []const u32, multiplier: f32, allowed_length: u32) void {
    const al: usize = allowed_length;
    if (multiplier <= 0 or al == 0 or recent_ids.len <= al) return;
    const n = recent_ids.len;
    const limit = n - al;

    // Precompute rolling polynomial hash for the trailing `al`-gram and the
    // power dry_hash_base^(al-1) so non-matching positions skip in O(1).
    var pow_base: u64 = 1;
    for (0..al - 1) |_| pow_base *%= dry_hash_base;

    var tail_hash: u64 = 0;
    var h: u64 = 0;
    for (0..al) |j| {
        tail_hash = tail_hash *% dry_hash_base +% @as(u64, recent_ids[limit + j]);
        h = h *% dry_hash_base +% @as(u64, recent_ids[j]);
    }

    // Track the constant-token run immediately preceding the tail window so
    // degenerate constant repeats extend backward in O(1) instead of O(n).
    const run_tok = recent_ids[limit - 1];
    var run_tail: usize = 0;
    while (run_tail < limit and recent_ids[limit - 1 - run_tail] == run_tok) : (run_tail += 1) {}
    var run_cur: usize = 0;

    for (0..limit) |search_pos| {
        const tid = recent_ids[search_pos + al];
        if (h == tail_hash and tid < logits.len and logits[tid] != -std.math.inf(f32)) {
            // Confirm exact al-length match on hash hit.
            var j: usize = 0;
            while (j < al) : (j += 1) {
                if (recent_ids[search_pos + j] != recent_ids[limit + j]) break;
            }
            if (j == al) {
                // Skip the shared constant-run suffix in O(1), then extend any remaining match.
                var ext: usize = @min(run_cur, run_tail);
                while (search_pos >= ext + 1 and al + ext < n) {
                    if (recent_ids[search_pos - ext - 1] != recent_ids[limit - ext - 1]) break;
                    ext += 1;
                }
                const match_len = al + ext;
                const penalty = multiplier * @as(f32, @floatFromInt(match_len));
                logits[tid] -= penalty;
            }
        }
        if (recent_ids[search_pos] == run_tok) {
            run_cur += 1;
        } else {
            run_cur = 0;
        }
        if (search_pos + 1 < limit) {
            h = (h -% (@as(u64, recent_ids[search_pos]) *% pow_base)) *% dry_hash_base +% @as(u64, recent_ids[search_pos + al]);
        }
    }
}

/// Apply OpenAI-compatible frequency and presence penalties to logits.
/// frequency_penalty: penalize by count(token_in_output) * penalty
/// presence_penalty: penalize by 1 * penalty if token appeared at all
pub fn applyPenalties(logits: []f32, gen_tokens: []const u32, frequency_penalty: f32, presence_penalty: f32) void {
    if (frequency_penalty == 0 and presence_penalty == 0) return;
    if (gen_tokens.len == 0) return;

    // Fast path: frequency-only (skip 32KB hash set initialization)
    if (presence_penalty == 0) {
        for (gen_tokens) |tid| {
            if (tid < logits.len) logits[tid] -= frequency_penalty;
        }
        return;
    }

    // Single pass: frequency penalty per occurrence + presence penalty per unique token.
    var seen: UniqTokenSet = undefined;
    seen.init(gen_tokens.len);
    for (gen_tokens) |tid| {
        if (tid >= logits.len) continue;
        if (frequency_penalty != 0) logits[tid] -= frequency_penalty;
        if (seen.insert(tid)) logits[tid] -= presence_penalty;
    }
}

/// Compute log probability of a specific token from raw logits.
/// Returns log(softmax(logits)[token_id]).
///
/// All-`-inf` (or otherwise non-finite) logits used to yield NaN via
/// `(-inf) - (-inf)` in the log-sum-exp; that NaN was then written into
/// JSON logprobs. Non-finite softmax is reported as `-inf` (log of zero).
pub fn tokenLogProb(logits: []const f32, token_id: u32) f32 {
    if (token_id >= logits.len) return -std.math.inf(f32);

    const n = logits.len;
    const max_val = simdMaxF32(logits);
    if (!std.math.isFinite(max_val)) return -std.math.inf(f32);
    // SIMD exp-sum
    const log_sum: f32 = blk: {
        const max_v: V8 = @splat(max_val);
        var sum_v: V8 = @splat(@as(f32, 0.0));
        var si: usize = 0;
        while (si + 8 <= n) : (si += 8) {
            sum_v += @exp(@as(V8, logits[si..][0..8].*) - max_v);
        }
        var s = @reduce(.Add, sum_v);
        while (si < n) : (si += 1) s += @exp(logits[si] - max_val);
        break :blk s;
    };
    if (!(log_sum > 0) or !std.math.isFinite(log_sum)) return -std.math.inf(f32);
    const lp = (logits[token_id] - max_val) - @log(log_sum);
    return if (std.math.isFinite(lp)) lp else -std.math.inf(f32);
}

/// Compute top-N tokens by logit value and their log probabilities.
/// Writes to provided output slices. Returns actual count written (<= n).
pub fn topLogProbs(logits: []const f32, n: u32, out_ids: []u32, out_logprobs: []f32) u32 {
    const out_len: u32 = @intCast(@min(out_ids.len, out_logprobs.len, max_top_logprobs));
    const limit = @min(n, out_len);
    if (limit == 0) return 0;
    const len = logits.len;

    const max_val = simdMaxF32(logits);
    const log_norm: f32 = blk: {
        if (!std.math.isFinite(max_val)) break :blk std.math.inf(f32);
        const max_v: V8 = @splat(max_val);
        var sum_v: V8 = @splat(@as(f32, 0.0));
        var si: usize = 0;
        while (si + 8 <= len) : (si += 8) {
            sum_v += @exp(@as(V8, logits[si..][0..8].*) - max_v);
        }
        var s = @reduce(.Add, sum_v);
        while (si < len) : (si += 1) s += @exp(logits[si] - max_val);
        if (!(s > 0) or !std.math.isFinite(s)) break :blk std.math.inf(f32);
        break :blk @log(s);
    };

    // Find top-N by min-replacement scan
    var top_vals: [max_top_logprobs]f32 = @splat(-std.math.inf(f32));
    var top_ids: [max_top_logprobs]u32 = @splat(0);
    var mi: usize = 0;
    // Slots actually claimed by a logit. A slot keeps its -inf sentinel when no
    // logit beat it, so emitting 0..limit would report token id 0 repeatedly
    // (all-equal or fully masked logits: `-inf > -inf` never fires).
    var filled: usize = 0;

    for (logits, 0..) |v, i| {
        if (v > top_vals[mi]) {
            top_vals[mi] = v;
            top_ids[mi] = @intCast(i);
            if (filled < limit) filled += 1;
            mi = 0;
            for (1..limit) |j| {
                if (top_vals[j] < top_vals[mi]) mi = j;
            }
        }
    }

    for (0..filled) |i| {
        out_ids[i] = top_ids[i];
        const lp = (top_vals[i] - max_val) - log_norm;
        out_logprobs[i] = if (std.math.isFinite(lp)) lp else -std.math.inf(f32);
    }
    return @intCast(filled);
}

/// Apply min_p filtering: mask tokens with probability < min_p * max_probability
/// by setting their logits to `-inf`. Must be called AFTER temperature scaling
/// (logits are still pre-softmax). Works in log space: the threshold is
/// `max_logit + log(min_p)`, so no probability round trip is needed.
pub fn applyMinP(logits: []f32, min_p: f32) void {
    if (min_p <= 0 or min_p >= 1.0) return;

    const n = logits.len;
    const neg_inf = -std.math.inf(f32);

    const max_val = simdMaxF32(logits);
    const log_threshold = max_val + @log(min_p);

    // SIMD threshold masking
    const thresh_v: V8 = @splat(log_threshold);
    const neg_inf_v: V8 = @splat(neg_inf);
    var si: usize = 0;
    while (si + 8 <= n) : (si += 8) {
        const chunk: V8 = logits[si..][0..8].*;
        logits[si..][0..8].* = @select(f32, chunk < thresh_v, neg_inf_v, chunk);
    }
    while (si < n) : (si += 1) {
        if (logits[si] < log_threshold) logits[si] = neg_inf;
    }
}

/// XTC sampling: with probability `xtc_probability`, mask every token whose
/// probability exceeds `xtc_threshold`, except the last such token in vocabulary
/// order (ties in probability broken by index, not by logit rank).
/// Increases diversity by preventing mode collapse.
/// Must be called AFTER temperature scaling. Operates on pre-softmax logits.
pub fn applyXtc(logits: []f32, xtc_probability: f32, xtc_threshold: f32, rng: std.Random) void {
    if (xtc_probability <= 0 or xtc_threshold <= 0) return;
    if (rng.float(f32) > xtc_probability) return;

    const n = logits.len;
    const neg_inf = -std.math.inf(f32);

    const max_val = simdMaxF32(logits);
    if (!std.math.isFinite(max_val)) return;
    // Threshold on normalized softmax probability, not ratio to the max:
    // p_i >= threshold  <=>  logit_i >= logsumexp + log(threshold). The
    // ratio-to-max form treated the max token as probability 1.0, so a flat
    // distribution (each p well below threshold) masked every token but one.
    const max_v: V8 = @splat(max_val);
    var sum_v: V8 = @splat(@as(f32, 0.0));
    var si: usize = 0;
    while (si + 8 <= n) : (si += 8) {
        sum_v += @exp(@as(V8, logits[si..][0..8].*) - max_v);
    }
    var sum_exp = @reduce(.Add, sum_v);
    while (si < n) : (si += 1) sum_exp += @exp(logits[si] - max_val);
    if (!(sum_exp > 0) or !std.math.isFinite(sum_exp)) return;
    const log_threshold = max_val + @log(sum_exp) + @log(xtc_threshold);

    // Single pass: mask all above-threshold tokens except the last one.
    // When a new above-threshold token is found, mask the previous one.
    var prev_above: ?usize = null;
    for (0..n) |i| {
        if (logits[i] >= log_threshold) {
            if (prev_above) |prev| logits[prev] = neg_inf;
            prev_above = i;
        }
    }
}

/// Mirostat 2.0 sampling: maintain target surprise (entropy) during generation.
/// `mu` tracks the running surprise estimate, adjusted by learning rate `eta`.
/// Returns the sampled token ID. `mu` is updated in place for the next step.
/// When Mirostat is active, top-k/top-p are bypassed, Mirostat controls its own truncation.
pub fn sampleMirostat(logits: []f32, tau: f32, eta: f32, mu: *f32, temperature: f32, rng: std.Random) u32 {
    const n = logits.len;
    if (n == 0) return 0;
    // NaN/negative temperature must not fall through to the T=1 path below
    // (the `temperature > 0` scaling guard skips it), silently sampling
    // instead of greedy. Same for tau/eta: NaN mu poisons every later step.
    if (!(temperature > 0) or !std.math.isFinite(temperature)) return argmax(logits);
    const tau_eff: f32 = if (std.math.isFinite(tau) and tau > 0) tau else 5.0;
    const eta_eff: f32 = if (std.math.isFinite(eta) and eta > 0) eta else 0.1;
    if (!std.math.isFinite(mu.*)) mu.* = tau_eff * 2.0;

    // Temperature scaling (needed for max computation)
    if (temperature > 0 and temperature != 1.0) {
        const inv_temp = 1.0 / temperature;
        const inv_v: V8 = @splat(inv_temp);
        var si: usize = 0;
        while (si + 8 <= n) : (si += 8) {
            logits[si..][0..8].* = @as(V8, logits[si..][0..8].*) * inv_v;
        }
        while (si < n) : (si += 1) logits[si] *= inv_temp;
    }

    // Fused softmax + threshold + normalize (3 passes → 2).
    // Pass 1: exp and sum. Pass 2: threshold, zero, and normalize.
    const max_val = simdMaxF32(logits);
    var sum_exp: f32 = 0;
    {
        const max_v: V8 = @splat(max_val);
        var sum_v: V8 = @splat(@as(f32, 0.0));
        var si: usize = 0;
        while (si + 8 <= n) : (si += 8) {
            const exp_v = @exp(@as(V8, logits[si..][0..8].*) - max_v);
            logits[si..][0..8].* = exp_v;
            sum_v += exp_v;
        }
        sum_exp = @reduce(.Add, sum_v);
        while (si < n) : (si += 1) {
            logits[si] = @exp(logits[si] - max_val);
            sum_exp += logits[si];
        }
    }

    // Fused threshold + normalize: apply Mirostat truncation and normalize in one pass.
    // Tokens with p < exp(-mu) are zeroed; survivors are divided by their sum.
    const min_prob = @exp(-mu.*);
    var new_sum: f32 = 0;
    if (sum_exp > 0) {
        const inv_sum = 1.0 / sum_exp;
        // The argmax holds exp(0) = 1.0 here, so capping the threshold at 1.0
        // always keeps it. Without the cap a low `mu` zeroes every token.
        const min_unnorm = @min(min_prob * sum_exp, 1.0);
        const min_v: V8 = @splat(min_unnorm);
        const zero_v: V8 = @splat(@as(f32, 0.0));
        const inv_v: V8 = @splat(inv_sum);
        var new_sum_v: V8 = zero_v;
        var si: usize = 0;
        while (si + 8 <= n) : (si += 8) {
            const chunk: V8 = logits[si..][0..8].*;
            const kept = @select(f32, chunk < min_v, zero_v, chunk * inv_v);
            logits[si..][0..8].* = kept;
            new_sum_v += kept;
        }
        new_sum = @reduce(.Add, new_sum_v);
        while (si < n) : (si += 1) {
            const p = logits[si] * inv_sum;
            if (logits[si] < min_unnorm) {
                logits[si] = 0;
            } else {
                logits[si] = p;
                new_sum += p;
            }
        }
    }

    // Sample from filtered distribution, scale threshold by sum
    // instead of renormalizing the entire array (saves one SIMD pass over vocab).
    // Only survivors are candidates: r == 0 or float rounding must not land
    // on a zeroed token.
    var r = rng.float(f32) * new_sum;
    var chosen: u32 = 0;
    for (0..n) |i| {
        if (logits[i] <= 0) continue;
        chosen = @intCast(i);
        r -= logits[i];
        if (r <= 0) break;
    }

    // Update mu: normalize only the chosen token's probability
    const chosen_p = if (new_sum > 0) logits[chosen] / new_sum else log_prob_epsilon;
    const chosen_surprise = -@log(if (chosen_p > log_prob_epsilon) chosen_p else log_prob_epsilon);
    mu.* -= eta_eff * (chosen_surprise - tau_eff);

    // Clamp mu to [0, 2*tau] to prevent exp(-mu) overflow when mu drifts very negative
    // (which would zero all candidates and lock generation onto token 0).
    mu.* = @max(0.0, @min(mu.*, mirostat_mu_clamp_factor * tau_eff));

    return chosen;
}

/// Unnormalized distribution `truncatedDist` leaves in its logits buffer.
pub const Dist = struct {
    /// Sum of the surviving weights. Divide a weight by it for a probability.
    sum: f32,
    /// Token to use when filtering left nothing to sample.
    fallback: u32,
};

/// Candidate `(weight, token_id)` pair for zero-alloc top-k and top-p min-heaps.
const Cand = struct { v: f32, idx: u32 };

/// Restore binary min-heap ordering on `heap` (ordered by ascending `.v`).
inline fn heapSiftDown(heap: []Cand, start: usize) void {
    const len = heap.len;
    var root = start;
    while (true) {
        const left = root * 2 + 1;
        if (left >= len) break;
        const right = left + 1;
        var smallest = left;
        if (right < len and heap[right].v < heap[left].v) smallest = right;
        if (!(heap[smallest].v < heap[root].v)) break;
        const tmp = heap[root];
        heap[root] = heap[smallest];
        heap[smallest] = tmp;
        root = smallest;
    }
}

/// Select the top `buf_k` non-NaN logits using a SIMD pre-filtered binary min-heap.
/// Also captures the first-occurrence global maximum as `fallback`.
fn selectTopK(logits: []const f32, buf_k: usize, heap: []Cand) struct { count: usize, fallback: u32, max_val: f32 } {
    const neg_inf = -std.math.inf(f32);
    const n = logits.len;
    var n_filled: usize = 0;
    var fallback: u32 = 0;
    var fallback_logit: f32 = neg_inf;
    var found_fallback = false;
    var i: usize = 0;

    while (i < n and n_filled < buf_k) : (i += 1) {
        const v = logits[i];
        if (std.math.isNan(v)) continue;
        if (!found_fallback or v > fallback_logit) {
            fallback_logit = v;
            fallback = @intCast(i);
            found_fallback = true;
        }
        heap[n_filled] = .{ .v = v, .idx = @intCast(i) };
        n_filled += 1;
    }

    if (n_filled == buf_k) {
        var h = buf_k / 2;
        while (h > 0) {
            h -= 1;
            heapSiftDown(heap[0..buf_k], h);
        }
        var min_v: V8 = @splat(heap[0].v);
        while (i + 8 <= n) : (i += 8) {
            const chunk: V8 = logits[i..][0..8].*;
            // Strict `>` skips NaNs and values <= heap minimum.
            if (!@reduce(.Or, chunk > min_v)) continue;
            const arr: [8]f32 = chunk;
            for (arr, 0..) |v, l| {
                if (!(v > heap[0].v)) continue;
                if (v > fallback_logit) {
                    fallback_logit = v;
                    fallback = @intCast(i + l);
                }
                heap[0] = .{ .v = v, .idx = @intCast(i + l) };
                heapSiftDown(heap[0..buf_k], 0);
                min_v = @splat(heap[0].v);
            }
        }
        while (i < n) : (i += 1) {
            const v = logits[i];
            if (!(v > heap[0].v)) continue;
            if (v > fallback_logit) {
                fallback_logit = v;
                fallback = @intCast(i);
            }
            heap[0] = .{ .v = v, .idx = @intCast(i) };
            heapSiftDown(heap[0..buf_k], 0);
        }
    }

    return .{ .count = n_filled, .fallback = fallback, .max_val = fallback_logit };
}

/// Apply fused temperature-scaled softmax and optional top-p nucleus filtering
/// over the selected top-k candidates in O(k log k) time.
fn topKSoftmaxAndTopP(cands: []Cand, max_val: f32, eff_temp: f32, eff_top_p: f32) struct { sum: f32, kept: usize } {
    if (cands.len == 0) return .{ .sum = 0, .kept = 0 };
    var sum: f32 = 0;
    if (eff_temp == 1.0) {
        for (cands) |*c| {
            c.v = @exp(c.v - max_val);
            sum += c.v;
        }
    } else {
        const inv_temp = 1.0 / eff_temp;
        for (cands) |*c| {
            c.v = @exp((c.v - max_val) * inv_temp);
            sum += c.v;
        }
    }
    var kept = cands.len;
    if (eff_top_p < 1.0 and std.math.isFinite(sum) and sum > 0) {
        std.mem.sort(Cand, cands, {}, struct {
            fn less(_: void, a: Cand, b: Cand) bool {
                return a.v > b.v;
            }
        }.less);
        var cumsum: f32 = 0;
        const target = eff_top_p * sum;
        for (cands, 0..) |c, ci| {
            cumsum += c.v;
            if (cumsum >= target) {
                kept = ci + 1;
                break;
            }
        }
        sum = 0;
        for (cands[0..kept]) |c| sum += c.v;
    }
    return .{ .sum = sum, .kept = kept };
}

/// Apply temperature, top-k and top-p to `logits` in place, leaving the
/// unnormalized weight of every surviving token and zero elsewhere.
///
/// Callers that only need a token want `sampleToken`. Speculative
/// verification needs the weights themselves, to accept a draft token against
/// the same distribution the sampler would have drawn from; without that the
/// two paths disagree and `--spec-mode` silently changes the output
/// distribution.
///
///   1. If top_k > 0, select top_k via SIMD-filtered min-heap and run fused
///      temperature softmax + top_p in O(k), then scatter surviving weights.
///   2. Otherwise capture max/fallback from index 0 and fuse temperature
///      scaling into exp((x - max) * inv_temp) in one SIMD pass.
///   3. If top_p < 1.0, filter with a SIMD-filtered min-heap and tie fixup.
pub fn truncatedDist(logits: []f32, temperature: f32, top_k: u32, top_p: f32) Dist {
    if (logits.len == 0) return .{ .sum = 0, .fallback = 0 };
    // Invalid temperature/top_p must not silently become T=1 / no nucleus:
    // every `temperature > 0` / `top_p in (0,1)` guard below is false for
    // NaN and scaling is skipped for negatives, so temp=-1 sampled at T=1
    // and top_p=NaN disabled filtering. CLI/server already reject these;
    // this keeps direct callers honest. Greedy is safe: collapse to argmax.
    const eff_temp: f32 = if (std.math.isFinite(temperature) and temperature >= 0) temperature else 0;
    const eff_top_p: f32 = if (std.math.isFinite(top_p) and top_p > 0 and top_p <= 1.0) top_p else 1.0;
    if (eff_temp == 0) {
        const best = argmax(logits);
        @memset(logits, 0);
        logits[best] = 1.0;
        return .{ .sum = 1.0, .fallback = best };
    }

    const n = logits.len;

    // Fast O(V + k log k) path when top_k is active: keep `(val, idx)` pairs,
    // run fused temp softmax + top_p in O(k), then scatter surviving weights.
    if (top_k > 0 and top_k < n) {
        const buf_k = @min(@as(usize, top_k), max_top_k);
        var cands_buf: [max_top_k]Cand = undefined;
        const sel = selectTopK(logits, buf_k, cands_buf[0..buf_k]);
        if (sel.count == 0) {
            @memset(logits, 0);
            return .{ .sum = 0, .fallback = sel.fallback };
        }
        const res = topKSoftmaxAndTopP(cands_buf[0..sel.count], sel.max_val, eff_temp, eff_top_p);
        @memset(logits, 0);
        if (res.kept > 0 and res.sum > 0 and std.math.isFinite(res.sum)) {
            for (cands_buf[0..res.kept]) |c| logits[c.idx] = c.v;
        }
        return .{ .sum = res.sum, .fallback = sel.fallback };
    }

    // Whole-vocab path: capture max/fallback aligned from index 0, then fuse
    // temperature scaling into exp((x - max) * inv_temp) in a single SIMD sweep.
    const mx = maxWithIndex(logits);
    const max_val = mx.val;
    const fallback = mx.idx;
    const max_v: V8 = @splat(max_val);
    var sum_v: V8 = @splat(@as(f32, 0.0));
    var sum: f32 = 0;
    var si: usize = 0;
    if (eff_temp == 1.0) {
        while (si + 8 <= n) : (si += 8) {
            const exp_vals = @exp(@as(V8, logits[si..][0..8].*) - max_v);
            logits[si..][0..8].* = exp_vals;
            sum_v += exp_vals;
        }
        sum = @reduce(.Add, sum_v);
        while (si < n) : (si += 1) {
            logits[si] = @exp(logits[si] - max_val);
            sum += logits[si];
        }
    } else {
        const inv_temp = 1.0 / eff_temp;
        const inv_v: V8 = @splat(inv_temp);
        while (si + 8 <= n) : (si += 8) {
            const exp_vals = @exp((@as(V8, logits[si..][0..8].*) - max_v) * inv_v);
            logits[si..][0..8].* = exp_vals;
            sum_v += exp_vals;
        }
        sum = @reduce(.Add, sum_v);
        while (si < n) : (si += 1) {
            logits[si] = @exp((logits[si] - max_val) * inv_temp);
            sum += logits[si];
        }
    }

    // 4. Top-p (nucleus): SIMD-filtered binary min-heap over positive weights.
    if (eff_top_p < 1.0) {
        var top_cands: [nucleus_max_candidates]Cand = undefined;
        var n_top: usize = 0;
        var i: usize = 0;

        while (i < n and n_top < nucleus_max_candidates) : (i += 1) {
            const v = logits[i];
            // Negated so NaN drops out too.
            if (!(v > 0)) continue;
            top_cands[n_top] = .{ .v = v, .idx = @intCast(i) };
            n_top += 1;
        }

        if (n_top == nucleus_max_candidates) {
            var h = nucleus_max_candidates / 2;
            while (h > 0) {
                h -= 1;
                heapSiftDown(top_cands[0..nucleus_max_candidates], h);
            }
            var min_v: V8 = @splat(top_cands[0].v);
            while (i + 8 <= n) : (i += 8) {
                const chunk: V8 = logits[i..][0..8].*;
                if (!@reduce(.Or, chunk > min_v)) continue;
                const arr: [8]f32 = chunk;
                for (arr, 0..) |v, l| {
                    if (!(v > top_cands[0].v)) continue;
                    top_cands[0] = .{ .v = v, .idx = @intCast(i + l) };
                    heapSiftDown(top_cands[0..nucleus_max_candidates], 0);
                    min_v = @splat(top_cands[0].v);
                }
            }
            while (i < n) : (i += 1) {
                const v = logits[i];
                if (!(v > top_cands[0].v)) continue;
                top_cands[0] = .{ .v = v, .idx = @intCast(i) };
                heapSiftDown(top_cands[0..nucleus_max_candidates], 0);
            }
        }

        // Sort candidates descending by value.
        std.mem.sort(Cand, top_cands[0..n_top], {}, struct {
            fn less(_: void, a: Cand, b: Cand) bool {
                return a.v > b.v;
            }
        }.less);

        // Cumsum scan to find how many top candidates cover top_p.
        var cumsum: f32 = 0;
        var keep_count: usize = n_top;
        for (top_cands[0..n_top], 0..) |cand, ci| {
            cumsum += cand.v;
            if (cumsum >= eff_top_p * sum) {
                keep_count = ci + 1;
                break;
            }
        }

        // Zero out tokens outside the kept candidate set, recompute sum.
        const threshold = if (keep_count > 0) top_cands[keep_count - 1].v else 0;
        var has_tie: bool = false;
        if (keep_count > 0 and keep_count < n_top) has_tie = top_cands[keep_count].v == threshold;
        sum = 0;
        {
            const thresh_v: V8 = @splat(threshold);
            const zero_v: V8 = @splat(0.0);
            var sum_v2: V8 = zero_v;
            si = 0;
            while (si + 8 <= n) : (si += 8) {
                const chunk: V8 = logits[si..][0..8].*;
                const keep = chunk >= thresh_v;
                const result = @select(f32, keep, chunk, zero_v);
                logits[si..][0..8].* = result;
                sum_v2 += result;
            }
            sum = @reduce(.Add, sum_v2);
            while (si < n) : (si += 1) {
                if (logits[si] < threshold) {
                    logits[si] = 0;
                } else {
                    sum += logits[si];
                }
            }
        }
        // When ties straddle the cutoff, zero surplus tie tokens outside kept set.
        if (has_tie) {
            for (logits, 0..) |*v, idx| {
                if (v.* != threshold) continue;
                var kept: bool = false;
                for (top_cands[0..keep_count]) |cand| {
                    if (cand.idx == @as(u32, @intCast(idx))) {
                        kept = true;
                        break;
                    }
                }
                if (!kept) {
                    sum -= v.*;
                    v.* = 0;
                }
            }
        }
    }

    return .{ .sum = sum, .fallback = fallback };
}

/// Sample a token from logits using temperature, top-k, and top-p (nucleus)
/// filtering. May modify the logits buffer in place.
///
/// Returns 0 for empty input. When temperature <= 0 or NaN, returns argmax (greedy).
/// When `top_k > 0 and top_k < logits.len`, runs selection, fused softmax, top-p,
/// and weighted draw in O(k) without rescanning or rewriting the vocabulary.
/// If filtering zeroed everything, returns the largest pre-filter logit.
pub fn sampleToken(logits: []f32, temperature: f32, top_k: u32, top_p: f32, rng: std.Random) u32 {
    if (logits.len == 0) return 0;
    const eff_temp: f32 = if (std.math.isFinite(temperature) and temperature >= 0) temperature else 0;
    if (eff_temp == 0) return argmax(logits);

    if (top_k > 0 and top_k < logits.len) {
        const eff_top_p: f32 = if (std.math.isFinite(top_p) and top_p > 0 and top_p <= 1.0) top_p else 1.0;
        const buf_k = @min(@as(usize, top_k), max_top_k);
        var cands_buf: [max_top_k]Cand = undefined;
        const sel = selectTopK(logits, buf_k, cands_buf[0..buf_k]);
        if (sel.count == 0) return sel.fallback;
        const res = topKSoftmaxAndTopP(cands_buf[0..sel.count], sel.max_val, eff_temp, eff_top_p);
        if (res.kept == 0 or res.sum <= 0 or !std.math.isFinite(res.sum)) return sel.fallback;
        var cumulative: f32 = 0;
        const sample_threshold = rng.float(f32) * res.sum;
        for (cands_buf[0..res.kept]) |c| {
            cumulative += c.v;
            if (sample_threshold < cumulative) return c.idx;
        }
        return cands_buf[res.kept - 1].idx;
    }

    const dist = truncatedDist(logits, temperature, top_k, top_p);
    if (dist.sum <= 0 or !std.math.isFinite(dist.sum)) return dist.fallback;
    var cumulative: f32 = 0;
    const sample_threshold = rng.float(f32) * dist.sum;
    for (logits, 0..) |p, i| {
        cumulative += p;
        if (sample_threshold < cumulative) return @intCast(i);
    }
    return @intCast(logits.len - 1);
}

// ── Tests ─────────────────────────────────────────────────────────

test "argmax basic" {
    const buf = [_]f32{ 1.0, 3.0, 2.0, 0.5 };
    try std.testing.expectEqual(@as(u32, 1), argmax(&buf));
}

test "argmax single element" {
    const buf = [_]f32{42.0};
    try std.testing.expectEqual(@as(u32, 0), argmax(&buf));
}

test "sampleToken empty logits returns zero" {
    var empty: [0]f32 = .{};
    var prng = std.Random.DefaultPrng.init(1);
    try std.testing.expectEqual(@as(u32, 0), sampleToken(&empty, 1.0, 0, 1.0, prng.random()));
    try std.testing.expectEqual(@as(u32, 0), sampleToken(&empty, 0.0, 0, 1.0, prng.random()));
}

test "topKExperts basic" {
    const scores = [_]f32{ 0.1, 0.9, 0.5, 0.3, 0.7, 0.2 };
    var indices: [8]usize = undefined;
    var values: [8]f32 = undefined;
    topKExperts(&scores, 3, indices[0..3], values[0..3]);

    // Top 3 should be indices 1 (0.9), 4 (0.7), 2 (0.5)
    var found: [6]bool = @splat(false);
    for (0..3) |i| {
        found[indices[i]] = true;
        // Verify score values match the original scores
        try std.testing.expectApproxEqAbs(scores[indices[i]], values[i], 1e-6);
    }
    try std.testing.expect(found[1]);
    try std.testing.expect(found[4]);
    try std.testing.expect(found[2]);
    // Verify non-top indices were NOT selected
    try std.testing.expect(!found[0]); // 0.1
    try std.testing.expect(!found[3]); // 0.3
    try std.testing.expect(!found[5]); // 0.2
}

test "topKExperts single" {
    const scores = [_]f32{ 0.3, 0.1, 0.7 };
    var indices: [1]usize = undefined;
    var values: [1]f32 = undefined;
    topKExperts(&scores, 1, &indices, &values);
    try std.testing.expectEqual(@as(usize, 2), indices[0]);
    try std.testing.expectApproxEqAbs(@as(f32, 0.7), values[0], 0.001);
}

test "softplus" {
    try std.testing.expectApproxEqAbs(@as(f32, 0.6931), softplus(0.0), 0.001);
    // softplus(x) → x for large x
    try std.testing.expectApproxEqAbs(@as(f32, 10.0), softplus(10.0), 0.001);
    // Large values should not overflow
    try std.testing.expectApproxEqAbs(@as(f32, 100.0), softplus(100.0), 0.001);
    // At threshold boundary: softplus(20) ≈ 20.0 (linear regime)
    try std.testing.expectApproxEqAbs(@as(f32, 20.0), softplus(softplus_threshold), 1e-4);
    // Just below threshold: still computed via log(1+exp(x)), result ≈ 19.0
    try std.testing.expectApproxEqAbs(@as(f32, 19.0), softplus(19.0), 1e-4);
    // Negative value
    try std.testing.expectApproxEqAbs(@as(f32, 0.3133), softplus(-1.0), 0.001);
}

test "sigmoid" {
    try std.testing.expectApproxEqAbs(@as(f32, 0.5), sigmoid(0.0), 1e-6);
    // sigmoid(10) = 1/(1+exp(-10)) ≈ 0.9999546
    try std.testing.expectApproxEqAbs(@as(f32, 0.9999546), sigmoid(10.0), 1e-5);
    // sigmoid(-10) ≈ 0.0000454
    try std.testing.expectApproxEqAbs(@as(f32, 4.5397868e-5), sigmoid(-10.0), 1e-5);
}

test "applyReluSquared" {
    var buf = [_]f32{ -2.0, 0.0, 3.0, -1.0, 0.5, 4.0, -0.1, 2.0, 1.0 };
    applyReluSquared(&buf);
    // Negative values → 0
    try std.testing.expectEqual(@as(f32, 0.0), buf[0]);
    try std.testing.expectEqual(@as(f32, 0.0), buf[3]);
    try std.testing.expectEqual(@as(f32, 0.0), buf[6]);
    // Zero stays zero
    try std.testing.expectEqual(@as(f32, 0.0), buf[1]);
    // Positive values squared
    try std.testing.expectEqual(@as(f32, 9.0), buf[2]);
    try std.testing.expectEqual(@as(f32, 0.25), buf[4]);
    try std.testing.expectEqual(@as(f32, 16.0), buf[5]);
    // Last SIMD lane (index 7) and scalar tail (index 8)
    try std.testing.expectEqual(@as(f32, 4.0), buf[7]);
    try std.testing.expectEqual(@as(f32, 1.0), buf[8]);
}

test "applyGelu" {
    // 10 elements: 8 via SIMD loop + 2 via scalar tail
    var buf = [_]f32{ 0.0, 1.0, -1.0, 2.0, -2.0, 0.5, -0.5, 3.0, -3.0, 1.5 };
    applyGelu(&buf);
    // GELU(0) = 0 exactly
    try std.testing.expectApproxEqAbs(@as(f32, 0.0), buf[0], 1e-6);
    // GELU(1) ≈ 0.8412
    try std.testing.expectApproxEqAbs(@as(f32, 0.8412), buf[1], 0.001);
    // GELU(-1) ≈ -0.1588
    try std.testing.expectApproxEqAbs(@as(f32, -0.1588), buf[2], 0.001);
    // GELU(2) ≈ 1.9546
    try std.testing.expectApproxEqAbs(@as(f32, 1.9546), buf[3], 0.001);
    // GELU(-2) ≈ -0.0454
    try std.testing.expectApproxEqAbs(@as(f32, -0.0454), buf[4], 0.001);
    // Remaining SIMD lanes including the last (index 7)
    try std.testing.expectApproxEqAbs(@as(f32, 0.3457), buf[5], 0.001); // GELU(0.5)
    try std.testing.expectApproxEqAbs(@as(f32, -0.1543), buf[6], 0.001); // GELU(-0.5)
    try std.testing.expectApproxEqAbs(@as(f32, 2.9964), buf[7], 0.001); // GELU(3)
    // Scalar tail: GELU(-3) ≈ -0.00436
    try std.testing.expectApproxEqAbs(@as(f32, -0.00436), buf[8], 0.001);
    // Scalar tail: GELU(1.5) ≈ 1.3990
    try std.testing.expectApproxEqAbs(@as(f32, 1.3990), buf[9], 0.001);
}

fn f32Bits(x: f32) u32 {
    return @bitCast(x);
}

/// True when two f32s match as integer bits, with any NaN equal to any NaN.
fn f32SameBits(a: f32, b: f32) bool {
    if (std.math.isNan(a) and std.math.isNan(b)) return true;
    return f32Bits(a) == f32Bits(b);
}

test "simdScaleF32 lanes keep scalar bits, spare lanes untouched" {
    var prng = std.Random.DefaultPrng.init(1234);
    const rand = prng.random();
    const lens = [_]usize{ 0, 1, 7, 8, 9, 16, 17, 31 };
    for (lens) |n| {
        var buf: [31]f32 = undefined;
        var want: [31]f32 = undefined;
        for (0..n) |i| {
            // Mix magnitudes, signs, zeros (both signs) and infinities.
            const pick = rand.int(u8) % 8;
            buf[i] = switch (pick) {
                0 => 0.0,
                1 => -0.0,
                2 => std.math.inf(f32),
                3 => -3.5,
                4 => 1.0e30,
                else => rand.float(f32) * 200.0 - 100.0,
            };
            want[i] = buf[i] * @as(f32, -2.5);
        }
        // Poison spare lanes past n: scale must not touch them.
        for (n..31) |i| {
            buf[i] = 777.0;
            want[i] = 777.0;
        }
        simdScaleF32(&buf, -2.5, n);
        for (0..31) |i| {
            try std.testing.expect(f32SameBits(want[i], buf[i]));
        }
    }
}

test "applyReluSquared lanes keep scalar bits, spare lanes untouched" {
    var prng = std.Random.DefaultPrng.init(777);
    const rand = prng.random();
    const lens = [_]usize{ 0, 1, 7, 8, 9, 16, 17, 31 };
    for (lens) |n| {
        var buf: [31]f32 = undefined;
        var want: [31]f32 = undefined;
        for (0..n) |i| {
            buf[i] = switch (rand.int(u8) % 8) {
                0 => 0.0,
                1 => -0.0,
                2 => std.math.inf(f32),
                3 => -std.math.inf(f32),
                4 => std.math.nan(f32),
                5 => -1.0e30,
                else => rand.float(f32) * 20.0 - 10.0,
            };
            const v = @max(buf[i], 0.0);
            want[i] = v * v;
        }
        for (n..31) |i| {
            buf[i] = 777.0;
            want[i] = 777.0;
        }
        applyReluSquared(buf[0..n]);
        for (0..31) |i| {
            try std.testing.expect(f32SameBits(want[i], buf[i]));
        }
    }
}

test "applyGelu lanes keep scalar bits, spare lanes untouched" {
    var prng = std.Random.DefaultPrng.init(778);
    const rand = prng.random();
    const lens = [_]usize{ 0, 1, 7, 8, 9, 16, 17, 31 };
    for (lens) |n| {
        var buf: [31]f32 = undefined;
        var want: [31]f32 = undefined;
        for (0..n) |i| {
            buf[i] = switch (rand.int(u8) % 10) {
                0 => 0.0,
                1 => -0.0,
                2 => std.math.inf(f32),
                3 => -std.math.inf(f32),
                4 => std.math.nan(f32),
                5 => 100.0,
                6 => -100.0,
                else => rand.float(f32) * 16.0 - 8.0,
            };
            const a = buf[i];
            const inner = sqrt_2_over_pi * @mulAdd(f32, gelu_coeff * a * a, a, a);
            const clamped = @min(gelu_clamp_hi, @max(gelu_clamp_lo, inner));
            want[i] = a - a / (@exp(2.0 * clamped) + 1.0);
        }
        for (n..31) |i| {
            buf[i] = 777.0;
            want[i] = 777.0;
        }
        applyGelu(buf[0..n]);
        for (0..31) |i| {
            try std.testing.expect(f32SameBits(want[i], buf[i]));
        }
    }
}

test "simdDotF32 lanes keep reference lane-order bits at odd sizes" {
    // Pin the shipped lane order: eight accumulators by position i mod 8,
    // @reduce(.Add) in lane order, scalar tail after. This differs from a
    // left-to-right scalar sum by reassociation, but every caller uses this
    // one function, so its order is the contract; a width/order change or a
    // dropped tail element flips bits here while tolerance compares pass.
    var prng = std.Random.DefaultPrng.init(2024);
    const rand = prng.random();
    const lens = [_]usize{ 0, 1, 7, 8, 9, 16, 17, 37, 64 };
    for (lens) |n| {
        var a: [64]f32 = undefined;
        var b: [64]f32 = undefined;
        for (0..n) |i| {
            a[i] = switch (rand.int(u8) % 10) {
                0 => 0.0,
                1 => -0.0,
                2 => 1.0e20,
                3 => 1.0e-20,
                else => rand.float(f32) * 200.0 - 100.0,
            };
            b[i] = switch (rand.int(u8) % 8) {
                0 => -1.0,
                else => rand.float(f32) * 4.0 - 2.0,
            };
        }
        if (n > 16) {
            a[0] = 1.0e20;
            b[0] = 1.0;
            a[8] = -1.0e20;
            b[8] = 1.0;
            a[n - 1] = 3.25;
            b[n - 1] = -2.0;
        }
        var lanes: [8]f32 = @splat(0.0);
        var i: usize = 0;
        while (i + 8 <= n) : (i += 8) {
            for (0..8) |lane| lanes[lane] = @mulAdd(f32, a[i + lane], b[i + lane], lanes[lane]);
        }
        var want: f32 = lanes[0];
        for (1..8) |lane| want += lanes[lane];
        while (i < n) : (i += 1) want += a[i] * b[i];
        const got = simdDotF32(&a, &b, n);
        try std.testing.expect(f32SameBits(want, got));
    }
    var x: [37]f32 = undefined;
    for (&x) |*v| v.* = rand.float(f32) * 20.0 - 10.0;
    var lanes2: [8]f32 = @splat(0.0);
    var j: usize = 0;
    while (j + 8 <= x.len) : (j += 8) {
        for (0..8) |lane| lanes2[lane] = @mulAdd(f32, x[j + lane], x[j + lane], lanes2[lane]);
    }
    var want2: f32 = lanes2[0];
    for (1..8) |lane| want2 += lanes2[lane];
    while (j < x.len) : (j += 1) want2 += x[j] * x[j];
    try std.testing.expect(f32SameBits(want2, simdDotF32(&x, &x, x.len)));
}

test "applyMinP lanes keep scalar bits on random and edge inputs" {
    var prng = std.Random.DefaultPrng.init(779);
    const rand = prng.random();
    const lens = [_]usize{ 0, 1, 7, 8, 9, 16, 17, 64 };
    const min_ps = [_]f32{ 0.01, 0.1, 0.5 };
    for (min_ps) |min_p| {
        for (lens) |n| {
            var buf: [64]f32 = undefined;
            for (0..n) |i| {
                buf[i] = switch (rand.int(u8) % 6) {
                    0 => -std.math.inf(f32),
                    else => rand.float(f32) * 40.0 - 20.0,
                };
            }
            if (n > 0) buf[0] = 10.0;
            // Scalar reference: threshold from the scalar maximum, then a
            // per-element compare-and-mask matching the tail loop.
            var max_val: f32 = -std.math.inf(f32);
            for (0..n) |i| max_val = @max(max_val, buf[i]);
            const log_threshold = max_val + @log(min_p);
            var want: [64]f32 = undefined;
            for (0..n) |i| {
                want[i] = if (buf[i] < log_threshold) -std.math.inf(f32) else buf[i];
            }
            applyMinP(buf[0..n], min_p);
            for (0..n) |i| {
                try std.testing.expect(f32SameBits(want[i], buf[i]));
            }
        }
    }
}

test "argmax matches scalar first-max on every lane layout" {
    var prng = std.Random.DefaultPrng.init(99);
    const rand = prng.random();
    const lens = [_]usize{ 0, 1, 7, 8, 9, 16, 23, 64 };
    for (lens) |n| {
        var buf_mem: [64]f32 = undefined;
        for (0..n) |i| buf_mem[i] = rand.float(f32) * 10.0 - 5.0;
        // Ties and NaNs at lane boundaries.
        if (n > 8) {
            buf_mem[0] = 42.0;
            buf_mem[8] = 42.0;
            buf_mem[15] = 42.0;
        }
        if (n > 3) buf_mem[3] = std.math.nan(f32);
        if (n > 16) buf_mem[16] = std.math.nan(f32);
        const got = argmax(buf_mem[0..n]);
        // Scalar first-maximum reference over non-NaN values.
        var want_idx: u32 = 0;
        var want_val: f32 = -std.math.inf(f32);
        var found = false;
        for (0..n) |i| {
            const v = buf_mem[i];
            if (std.math.isNan(v)) continue;
            if (!found or v > want_val) {
                want_val = v;
                want_idx = @intCast(i);
                found = true;
            }
        }
        if (!found) want_idx = 0;
        try std.testing.expectEqual(want_idx, got);
    }
}

test "argmax all-NaN and empty report index zero" {
    const nans = [_]f32{ std.math.nan(f32), std.math.nan(f32), std.math.nan(f32) };
    try std.testing.expectEqual(@as(u32, 0), argmax(&nans));
    try std.testing.expectEqual(@as(u32, 0), argmax(&[_]f32{}));
}

test "sampleToken invalid temperature and penalty fall back safely" {
    var neg = [_]f32{ 1.0, 5.0, 2.0 };
    var p1 = std.Random.DefaultPrng.init(7);
    try std.testing.expectEqual(@as(u32, 1), sampleToken(&neg, -1.0, 0, 1.0, p1.random()));
    var nan_t = [_]f32{ 1.0, 5.0, 2.0 };
    var p2 = std.Random.DefaultPrng.init(7);
    try std.testing.expectEqual(@as(u32, 1), sampleToken(&nan_t, std.math.nan(f32), 0, 1.0, p2.random()));
    var nan_p = [_]f32{ 1.0, 5.0, 2.0 };
    var p3 = std.Random.DefaultPrng.init(7);
    const tok = sampleToken(&nan_p, 1.0, 0, std.math.nan(f32), p3.random());
    try std.testing.expect(tok < 3);
    var lits = [_]f32{ 2.0, -1.0 };
    applyRepeatPenalty(&lits, &[_]u32{ 0, 1 }, std.math.nan(f32));
    try std.testing.expectEqual(@as(f32, 2.0), lits[0]);
    try std.testing.expectEqual(@as(f32, -1.0), lits[1]);
    var ml = [_]f32{ 1.0, 5.0, 2.0 };
    var mu: f32 = 10.0;
    var p4 = std.Random.DefaultPrng.init(7);
    try std.testing.expectEqual(@as(u32, 1), sampleMirostat(&ml, 5.0, 0.1, &mu, std.math.nan(f32), p4.random()));
}

test "sampleToken greedy" {
    var logits = [_]f32{ 1.0, 5.0, 2.0, 0.5 };
    var prng = std.Random.DefaultPrng.init(42);
    // temperature=0 should return argmax regardless of RNG
    try std.testing.expectEqual(@as(u32, 1), sampleToken(&logits, 0, 0, 1.0, prng.random()));
}

test "sampleToken deterministic with seed" {
    // Same seed should produce same result, and result should be valid
    var logits1 = [_]f32{ 1.0, 2.0, 3.0, 2.0 };
    var logits2 = [_]f32{ 1.0, 2.0, 3.0, 2.0 };
    var prng1 = std.Random.DefaultPrng.init(123);
    var prng2 = std.Random.DefaultPrng.init(123);
    const result1 = sampleToken(&logits1, 1.0, 0, 1.0, prng1.random());
    const result2 = sampleToken(&logits2, 1.0, 0, 1.0, prng2.random());
    try std.testing.expectEqual(result1, result2);
    // Result must be a valid token index
    try std.testing.expect(result1 < 4);
}

test "sampleToken top_k filters" {
    // top_k=2 keeps only the two highest logits (indices 1=3.0 and 3=2.5)
    // Close values + temp=1.0 ensure both get sampled across many seeds
    var seen: [4]bool = @splat(false);
    for (0..500) |seed| {
        var l = [_]f32{ 0.1, 3.0, 0.2, 2.5 };
        var p = std.Random.DefaultPrng.init(seed);
        seen[sampleToken(&l, 1.0, 2, 1.0, p.random())] = true;
    }
    try std.testing.expect(!seen[0]); // index 0 (0.1) filtered out
    try std.testing.expect(seen[1]); // index 1 (3.0) kept
    try std.testing.expect(!seen[2]); // index 2 (0.2) filtered out
    try std.testing.expect(seen[3]); // index 3 (2.5) kept
}

test "sampleToken top_p nucleus sampling" {
    // top_p=0.5 should keep only the highest-probability token(s) until
    // cumulative probability >= 0.5. With logits [0.1, 5.0, 0.2, 0.3],
    // index 1 dominates after softmax and should be the only token sampled.
    var seen: [4]bool = @splat(false);
    for (0..500) |seed| {
        var l = [_]f32{ 0.1, 5.0, 0.2, 0.3 };
        var p = std.Random.DefaultPrng.init(seed);
        seen[sampleToken(&l, 1.0, 0, 0.5, p.random())] = true;
    }
    // Index 1 should always be selected (softmax(5.0) >> 0.5 cumulative)
    try std.testing.expect(seen[1]);
    // Other indices should be filtered out by nucleus
    try std.testing.expect(!seen[0]);
    try std.testing.expect(!seen[2]);
    try std.testing.expect(!seen[3]);
}

test "sampleToken top_p allows multiple tokens" {
    // With close logits and top_p=0.9, multiple tokens should be sampled.
    // logits [2.0, 2.1, 2.0, 2.1] are close → softmax near uniform.
    var seen: [4]bool = @splat(false);
    for (0..500) |seed| {
        var l = [_]f32{ 2.0, 2.1, 2.0, 2.1 };
        var p = std.Random.DefaultPrng.init(seed);
        seen[sampleToken(&l, 1.0, 0, 0.9, p.random())] = true;
    }
    // With near-uniform distribution and top_p=0.9, at least 3 tokens should appear
    var count: usize = 0;
    for (seen) |s| if (s) {
        count += 1;
    };
    try std.testing.expect(count >= 3);
}

test "sampleToken falls back to argmax when the distribution collapses" {
    // NaN logits make the softmax sum non-finite, so sampleToken returns the
    // argmax it captured on the way through. The peak is not index 0, so a
    // fallback that lost the index would be visible here.
    var l = [_]f32{ std.math.nan(f32), 5.0, std.math.nan(f32) };
    var prng = std.Random.DefaultPrng.init(7);
    try std.testing.expectEqual(@as(u32, 1), sampleToken(&l, 1.0, 0, 1.0, prng.random()));

    // Same through the top-k sweep, which captures the index in its own scan.
    var l2 = [_]f32{ std.math.nan(f32), 5.0, std.math.nan(f32), 1.0 };
    var prng2 = std.Random.DefaultPrng.init(7);
    try std.testing.expectEqual(@as(u32, 1), sampleToken(&l2, 0.7, 2, 1.0, prng2.random()));
}

test "sampleToken top_k at the vocab-size and k=1 boundaries" {
    // top_k == 1 keeps a single candidate, so every seed must return it.
    // top_k >= n (including top_k == n exactly) is the whole-vocab softmax
    // path: no token is filtered, so every index stays reachable.
    const n: u32 = 4;
    for (0..200) |seed| {
        var l1 = [_]f32{ 0.1, 3.0, 0.2, 2.5 };
        var p1 = std.Random.DefaultPrng.init(seed);
        try std.testing.expectEqual(@as(u32, 1), sampleToken(&l1, 1.0, 1, 1.0, p1.random()));

        var l_at_n = [_]f32{ 0.1, 3.0, 0.2, 2.5 };
        var p_at_n = std.Random.DefaultPrng.init(seed);
        try std.testing.expect(sampleToken(&l_at_n, 1.0, n, 1.0, p_at_n.random()) < n);

        var l_over_n = [_]f32{ 0.1, 3.0, 0.2, 2.5 };
        var p_over_n = std.Random.DefaultPrng.init(seed);
        try std.testing.expect(sampleToken(&l_over_n, 1.0, n + 8, 1.0, p_over_n.random()) < n);
    }

    // k=1 must return the largest logit itself, not index 0: the kept
    // candidate here is index 1 and must win over the whole-vocab path.
    var l = [_]f32{ 0.0, 9.0, 0.0, 0.0 };
    var p = std.Random.DefaultPrng.init(11);
    try std.testing.expectEqual(@as(u32, 1), sampleToken(&l, 1.0, 1, 1.0, p.random()));
}

test "argmax matches maxWithIndex on ties and NaN" {
    try std.testing.expectEqual(@as(u32, 0), argmax(&[_]f32{}));
    const tied = [_]f32{ 2.0, 2.0, 1.0, 2.0 };
    const mx = maxWithIndex(&tied);
    try std.testing.expectEqual(@as(f32, 2.0), mx.val);
    try std.testing.expectEqual(@as(u32, 0), mx.idx);
    const with_nan = [_]f32{ std.math.nan(f32), 3.0, std.math.nan(f32) };
    const mx2 = maxWithIndex(&with_nan);
    try std.testing.expectEqual(@as(f32, 3.0), mx2.val);
    try std.testing.expectEqual(@as(u32, 1), mx2.idx);
    const all_nan = [_]f32{ std.math.nan(f32), std.math.nan(f32) };
    try std.testing.expectEqual(@as(u32, 0), maxWithIndex(&all_nan).idx);
}

test "applyRepeatPenalty positive logits divided" {
    var logits = [_]f32{ 1.0, 2.0, 3.0, 4.0 };
    const recent = [_]u32{ 1, 3 };
    applyRepeatPenalty(&logits, &recent, 2.0);
    // Unpenalized tokens unchanged
    try std.testing.expectEqual(@as(f32, 1.0), logits[0]);
    try std.testing.expectEqual(@as(f32, 3.0), logits[2]);
    // Positive logits divided by penalty
    try std.testing.expectEqual(@as(f32, 1.0), logits[1]); // 2.0 / 2.0
    try std.testing.expectEqual(@as(f32, 2.0), logits[3]); // 4.0 / 2.0
}

test "applyRepeatPenalty negative logits multiplied" {
    var logits = [_]f32{ -1.0, 2.0, -3.0 };
    const recent = [_]u32{ 0, 2 };
    applyRepeatPenalty(&logits, &recent, 1.5);
    // Negative logits multiplied by penalty (made more negative)
    try std.testing.expectApproxEqAbs(@as(f32, -1.5), logits[0], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, -4.5), logits[2], 1e-6);
    // Unpenalized positive logit unchanged
    try std.testing.expectEqual(@as(f32, 2.0), logits[1]);
}

test "applyRepeatPenalty no-op at 1.0" {
    var logits = [_]f32{ 1.0, -2.0, 3.0 };
    const original = [_]f32{ 1.0, -2.0, 3.0 };
    const recent = [_]u32{ 0, 1, 2 };
    applyRepeatPenalty(&logits, &recent, 1.0);
    // penalty=1.0 should not change any logits
    for (0..3) |i| {
        try std.testing.expectEqual(original[i], logits[i]);
    }
}

test "applyRepeatPenalty out-of-range token ignored" {
    var logits = [_]f32{ 1.0, 2.0 };
    const recent = [_]u32{ 0, 999 }; // 999 is out of range
    applyRepeatPenalty(&logits, &recent, 2.0);
    try std.testing.expectEqual(@as(f32, 0.5), logits[0]); // 1.0 / 2.0
    try std.testing.expectEqual(@as(f32, 2.0), logits[1]); // unchanged
}

test "applyRepeatPenalty applies once per distinct token" {
    // Token 1 appears three times. The penalty is a factor, so the logit is
    // divided by 2.0 exactly once, not by 2.0^3 = 8.0.
    var logits = [_]f32{ 1.0, 8.0, 3.0 };
    const recent = [_]u32{ 1, 1, 1 };
    applyRepeatPenalty(&logits, &recent, 2.0);
    try std.testing.expectEqual(@as(f32, 4.0), logits[1]);
    try std.testing.expectEqual(@as(f32, 1.0), logits[0]);
    try std.testing.expectEqual(@as(f32, 3.0), logits[2]);
}

test "applyRepeatPenalty repeat count does not compound" {
    // A long history of one repeated token must stay a fixed nudge: 500
    // occurrences at penalty 1.2 give the same logit as one occurrence.
    var once = [_]f32{ 1.0, 10.0 };
    applyRepeatPenalty(&once, &[_]u32{1}, 1.2);
    var many = [_]f32{ 1.0, 10.0 };
    const recent: [500]u32 = @splat(1);
    applyRepeatPenalty(&many, &recent, 1.2);
    try std.testing.expectApproxEqAbs(once[1], many[1], 1e-6);
}

test "applyRepeatPenalty deduplicates a long mixed history" {
    // 40 distinct ids interleaved, more occurrences than the small set table
    // holds: every distinct token is still penalized exactly once.
    var ids: [200]u32 = undefined;
    var expect: [40]f32 = undefined;
    for (&ids, 0..) |*v, i| v.* = @intCast(i % 40);
    for (&expect) |*v| v.* = 4.0;
    var logits = expect;
    applyRepeatPenalty(&logits, &ids, 2.0);
    for (logits) |v| try std.testing.expectEqual(@as(f32, 2.0), v);
}

test "topKExperts bias-corrected selection vs raw weighting" {
    // Verify the Nemotron-Nano MoE routing pattern:
    // Use bias to shift expert SELECTION, but weight with raw sigmoid scores.
    const raw_sigmoid = [_]f32{ 0.3, 0.7, 0.1, 0.6, 0.2 };
    // Bias boosts expert 2 (raw=0.1) to top of selection
    const bias = [_]f32{ 0.0, 0.0, 0.9, 0.0, 0.0 };

    // Add bias for selection
    var biased: [5]f32 = undefined;
    for (0..5) |i| biased[i] = raw_sigmoid[i] + bias[i];

    // Select top-2 using biased scores
    var top_idx: [2]usize = undefined;
    var top_unused: [2]f32 = undefined;
    topKExperts(&biased, 2, &top_idx, &top_unused);

    // Expert 2 (biased=1.0) and expert 1 (biased=0.7) should be selected
    var selected: [5]bool = @splat(false);
    for (0..2) |i| selected[top_idx[i]] = true;
    try std.testing.expect(selected[2]); // boosted by bias
    try std.testing.expect(selected[1]); // naturally high

    // Gather RAW sigmoid scores for weighting (NOT biased)
    var raw_weights: [2]f32 = undefined;
    for (0..2) |i| raw_weights[i] = raw_sigmoid[top_idx[i]];

    // Expert 2's weight should be 0.1 (raw sigmoid), NOT 1.0 (biased)
    for (0..2) |i| {
        if (top_idx[i] == 2)
            try std.testing.expectApproxEqAbs(@as(f32, 0.1), raw_weights[i], 1e-6);
        if (top_idx[i] == 1)
            try std.testing.expectApproxEqAbs(@as(f32, 0.7), raw_weights[i], 1e-6);
    }

    // Normalized weights should sum to 1.0
    var sum: f32 = 0;
    for (0..2) |i| sum += raw_weights[i];
    for (0..2) |i| raw_weights[i] /= sum;
    var weight_sum: f32 = 0;
    for (0..2) |i| weight_sum += raw_weights[i];
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), weight_sum, 1e-5);
}

test "topKExperts duplicate scores tie breaking" {
    const scores = [_]f32{ 0.5, 0.5, 0.1 };
    var indices: [1]usize = undefined;
    var values: [1]f32 = undefined;
    topKExperts(&scores, 1, &indices, &values);
    // First 0.5 (index 0) wins, ties broken by position
    try std.testing.expectEqual(@as(usize, 0), indices[0]);
    try std.testing.expectApproxEqAbs(@as(f32, 0.5), values[0], 1e-6);
}

test "topKExperts k equals n" {
    const scores = [_]f32{ 0.3, 0.1, 0.7 };
    var indices: [3]usize = undefined;
    var values: [3]f32 = undefined;
    topKExperts(&scores, 3, &indices, &values);
    var found: [3]bool = @splat(false);
    for (0..3) |i| {
        found[indices[i]] = true;
        try std.testing.expectApproxEqAbs(scores[indices[i]], values[i], 1e-6);
    }
    try std.testing.expect(found[0]);
    try std.testing.expect(found[1]);
    try std.testing.expect(found[2]);
}

test "topKExperts negative scores" {
    const scores = [_]f32{ -0.5, -0.1, -0.9, -0.3 };
    var indices: [2]usize = undefined;
    var values: [2]f32 = undefined;
    topKExperts(&scores, 2, &indices, &values);
    var found: [4]bool = @splat(false);
    for (0..2) |i| found[indices[i]] = true;
    try std.testing.expect(found[1]); // -0.1 (highest)
    try std.testing.expect(found[3]); // -0.3 (second highest)
}

test "argmax all equal returns first" {
    const buf = [_]f32{ 5.0, 5.0, 5.0, 5.0 };
    // Ties broken by first occurrence (strict > keeps earlier index)
    try std.testing.expectEqual(@as(u32, 0), argmax(&buf));
}

test "argmax negative values" {
    const buf = [_]f32{ -10.0, -5.0, -20.0, -1.0 };
    try std.testing.expectEqual(@as(u32, 3), argmax(&buf));
}

test "argmax with inf" {
    const buf = [_]f32{ 1.0, std.math.inf(f32), 2.0, 0.5 };
    try std.testing.expectEqual(@as(u32, 1), argmax(&buf));
}

test "argmax with negative inf" {
    const buf = [_]f32{ -std.math.inf(f32), -1.0, -std.math.inf(f32) };
    try std.testing.expectEqual(@as(u32, 1), argmax(&buf));
}

test "argmax exercises SIMD path" {
    // 16 elements: the 8-wide SIMD reduction loop executes twice.
    // Max at index 13 ensures SIMD finds it in the second chunk.
    const buf = [_]f32{ 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.3, 9.9, 1.5, 1.6 };
    try std.testing.expectEqual(@as(u32, 13), argmax(&buf));
}

test "sigmoid symmetry" {
    // sigmoid(-x) = 1 - sigmoid(x)
    const x: f32 = 3.7;
    const pos = sigmoid(x);
    const neg = sigmoid(-x);
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), pos + neg, 1e-6);
}

test "applyGelu extreme values clamped" {
    // Values beyond clamp range should not produce NaN/Inf
    var buf = [_]f32{ 100.0, -100.0 };
    applyGelu(&buf);
    // GELU(large positive) ≈ x (linear regime)
    try std.testing.expectApproxEqAbs(@as(f32, 100.0), buf[0], 0.01);
    // GELU(large negative) ≈ 0
    try std.testing.expectApproxEqAbs(@as(f32, 0.0), buf[1], 0.01);
}

test "applyPenalties frequency" {
    var logits = [_]f32{ 1.0, 2.0, 3.0, 4.0 };
    const tokens = [_]u32{ 1, 1, 2 }; // token 1 appears 2x, token 2 appears 1x
    applyPenalties(&logits, &tokens, 0.5, 0);
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), logits[0], 0.001); // unchanged
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), logits[1], 0.001); // 2.0 - 2*0.5
    try std.testing.expectApproxEqAbs(@as(f32, 2.5), logits[2], 0.001); // 3.0 - 1*0.5
    try std.testing.expectApproxEqAbs(@as(f32, 4.0), logits[3], 0.001); // unchanged
}

test "applyPenalties presence" {
    var logits = [_]f32{ 1.0, 2.0, 3.0, 4.0 };
    const tokens = [_]u32{ 1, 1, 2 };
    applyPenalties(&logits, &tokens, 0, 1.0);
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), logits[0], 0.001); // unchanged
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), logits[1], 0.001); // 2.0 - 1.0 (once)
    try std.testing.expectApproxEqAbs(@as(f32, 2.0), logits[2], 0.001); // 3.0 - 1.0 (once)
    try std.testing.expectApproxEqAbs(@as(f32, 4.0), logits[3], 0.001); // unchanged
}

test "applyRepeatPenalty positive logit" {
    var logits = [_]f32{ 1.0, 2.0, 3.0 };
    const tokens = [_]u32{1};
    applyRepeatPenalty(&logits, &tokens, 2.0);
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), logits[0], 0.001); // unchanged
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), logits[1], 0.001); // 2.0 / 2.0
    try std.testing.expectApproxEqAbs(@as(f32, 3.0), logits[2], 0.001); // unchanged
}

test "applyRepeatPenalty negative logit" {
    var logits = [_]f32{ -2.0, 1.0 };
    const tokens = [_]u32{0};
    applyRepeatPenalty(&logits, &tokens, 2.0);
    try std.testing.expectApproxEqAbs(@as(f32, -4.0), logits[0], 0.001); // -2.0 * 2.0
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), logits[1], 0.001); // unchanged
}

test "applyMinP filters low probability tokens" {
    // min_p=0.01, max=10, threshold = 10 + ln(0.01) = 5.395
    // logit=10 ≥ 5.395 → kept, logit=5 < 5.395 → masked
    var logits = [_]f32{ 10, 5, 0, -5 };
    applyMinP(&logits, 0.01);
    try std.testing.expectEqual(@as(f32, 10), logits[0]);
    try std.testing.expectEqual(-std.math.inf(f32), logits[1]);
    try std.testing.expectEqual(-std.math.inf(f32), logits[2]);
    try std.testing.expectEqual(-std.math.inf(f32), logits[3]);
}

test "applyMinP keeps multiple tokens" {
    var logits = [_]f32{ 10, 9, 8, 0 };
    applyMinP(&logits, 0.1); // threshold = 10 + ln(0.1) = 10 - 2.303 = 7.697
    try std.testing.expectEqual(@as(f32, 10), logits[0]); // kept
    try std.testing.expectEqual(@as(f32, 9), logits[1]); // kept
    try std.testing.expectEqual(@as(f32, 8), logits[2]); // kept
    try std.testing.expectEqual(-std.math.inf(f32), logits[3]); // masked
}

test "tokenLogProb" {
    // logits [0, 0, 0] → uniform → each has prob 1/3 → logprob = ln(1/3) ≈ -1.0986
    const logits = [_]f32{ 0, 0, 0 };
    const lp = tokenLogProb(&logits, 0);
    try std.testing.expectApproxEqAbs(@as(f32, -1.0986), lp, 0.01);
}

test "tokenLogProb dominant" {
    // logits [10, 0, 0] → softmax(0) ≈ e^10/(e^10+2) ≈ 0.999909 → logprob ≈ -9.08e-5
    const logits = [_]f32{ 10, 0, 0 };
    const lp = tokenLogProb(&logits, 0);
    try std.testing.expect(lp <= 0);
    try std.testing.expectApproxEqAbs(@as(f32, 0.0), lp, 1e-4);
}

test "tokenLogProb all -inf is not NaN" {
    // Grammar masking can zero the whole vocab; (-inf)-(-inf) used to NaN.
    const logits = [_]f32{ -std.math.inf(f32), -std.math.inf(f32), -std.math.inf(f32) };
    const lp = tokenLogProb(&logits, 0);
    try std.testing.expect(!std.math.isNan(lp));
    try std.testing.expectEqual(-std.math.inf(f32), lp);
}

test "topLogProbs all -inf is not NaN" {
    const logits = [_]f32{ -std.math.inf(f32), -std.math.inf(f32) };
    var ids: [2]u32 = undefined;
    var probs: [2]f32 = undefined;
    // No logit beats the -inf sentinel, so no token is a candidate: emitting
    // unfilled slots would report token id 0 twice with logprob -inf.
    const n = topLogProbs(&logits, 2, &ids, &probs);
    try std.testing.expectEqual(@as(u32, 0), n);
}

test "topLogProbs reports only real candidates when all logits tie" {
    // Every token is equally likely; the scan claims exactly `limit` of them,
    // each a distinct id, and never falls back to the sentinel slot 0.
    const logits = [_]f32{ 1.0, 1.0, 1.0, 1.0 };
    var ids: [3]u32 = undefined;
    var probs: [3]f32 = undefined;
    const n = topLogProbs(&logits, 3, &ids, &probs);
    try std.testing.expectEqual(@as(u32, 3), n);
    var seen: [4]bool = @splat(false);
    for (ids[0..n]) |id| {
        try std.testing.expect(id < 4);
        try std.testing.expect(!seen[id]);
        seen[id] = true;
        try std.testing.expect(logits[id] == 1.0);
    }
    for (probs[0..n]) |p| {
        try std.testing.expect(std.math.isFinite(p));
        try std.testing.expectApproxEqAbs(-@as(f32, @log(4.0)), p, 1e-5);
    }
}

test "topLogProbs returns correct ids" {
    const logits = [_]f32{ 1.0, 5.0, 3.0, 2.0 };
    var ids: [2]u32 = undefined;
    var probs: [2]f32 = undefined;
    const n = topLogProbs(&logits, 2, &ids, &probs);
    try std.testing.expectEqual(@as(u32, 2), n);
    // Top 2 should be indices 1 (5.0) and 2 (3.0)
    var has_1 = false;
    var has_2 = false;
    for (ids[0..n]) |id| {
        if (id == 1) has_1 = true;
        if (id == 2) has_2 = true;
    }
    try std.testing.expect(has_1);
    try std.testing.expect(has_2);
    // Log probabilities must be finite, non-positive, and ordered (id=1 has higher logprob than id=2)
    for (probs[0..n]) |p| {
        try std.testing.expect(std.math.isFinite(p));
        try std.testing.expect(p <= 0);
    }
    // Verify logprob values: logprob(1) ≈ -0.185, logprob(2) ≈ -2.185
    const lp_1 = if (ids[0] == 1) probs[0] else probs[1];
    const lp_2 = if (ids[0] == 2) probs[0] else probs[1];
    try std.testing.expectApproxEqAbs(@as(f32, -0.185), lp_1, 0.01);
    try std.testing.expectApproxEqAbs(@as(f32, -2.185), lp_2, 0.01);
}

test "applyXtc excludes top tokens" {
    var logits = [_]f32{ 10.0, 9.0, 1.0, 0.5 };
    var prng = std.Random.Xoshiro256.init(42);
    // Force XTC to trigger (probability=1.0, threshold=0.01)
    // log_threshold = 10.0 + ln(0.01) ≈ 5.39 → tokens 0,1 above threshold
    // XTC masks all above-threshold except last → token 0 masked, token 1 kept
    applyXtc(&logits, 1.0, 0.01, prng.random());
    try std.testing.expectEqual(-std.math.inf(f32), logits[0]);
    try std.testing.expectEqual(@as(f32, 9.0), logits[1]);
    try std.testing.expectEqual(@as(f32, 1.0), logits[2]);
    try std.testing.expectEqual(@as(f32, 0.5), logits[3]);
}

test "applyXtc flat distribution below threshold is a no-op" {
    // 100 equal logits: each probability is 0.01, below the 0.1 threshold,
    // so no token exceeds the threshold and none may be masked. The old
    // ratio-to-max test marked every token above threshold (all equal to
    // the max) and masked all but the last.
    var logits: [100]f32 = @splat(0.0);
    var prng = std.Random.Xoshiro256.init(42);
    applyXtc(&logits, 1.0, 0.1, prng.random());
    for (logits) |v| try std.testing.expectEqual(@as(f32, 0.0), v);
}

test "applyXtc masks by normalized probability, not ratio to max" {
    // Logits [0, 0, -10]: probabilities ~0.5, 0.5, ~0.00002. At threshold
    // 0.6 no token exceeds it (0.5 < 0.6), so nothing is masked, even
    // though token 0 is the max and ratio-to-max would treat it as 1.0.
    var logits = [_]f32{ 0.0, 0.0, -10.0 };
    var prng = std.Random.Xoshiro256.init(42);
    applyXtc(&logits, 1.0, 0.6, prng.random());
    try std.testing.expectEqualSlices(f32, &[_]f32{ 0.0, 0.0, -10.0 }, &logits);

    // At threshold 0.1 both leading tokens exceed it, so the first is
    // masked and the last above-threshold token (index 1) is kept.
    var logits2 = [_]f32{ 0.0, 0.0, -10.0 };
    var prng2 = std.Random.Xoshiro256.init(42);
    applyXtc(&logits2, 1.0, 0.1, prng2.random());
    try std.testing.expectEqual(-std.math.inf(f32), logits2[0]);
    try std.testing.expectEqual(@as(f32, 0.0), logits2[1]);
    try std.testing.expectEqual(@as(f32, -10.0), logits2[2]);
}

test "applyXtc no-op at probability 0" {
    var logits = [_]f32{ 10.0, 9.0, 1.0 };
    const original = logits;
    var prng = std.Random.Xoshiro256.init(42);
    applyXtc(&logits, 0.0, 0.1, prng.random());
    try std.testing.expectEqualSlices(f32, &original, &logits);
}

test "applyDry penalizes repeated sequence" {
    var logits = [_]f32{ 0.0, 0.0, 0.0, 0.0, 0.0 };
    // History: [1, 2, 3, 1, 2], token 3 would continue the repeat.
    // search_pos=0: [1,2] matches tail [1,2]; no backward extension possible.
    // match_len=2, penalty = 1.0 * 2 = 2.0.
    const history = [_]u32{ 1, 2, 3, 1, 2 };
    applyDry(&logits, &history, 1.0, 2);
    try std.testing.expectEqual(@as(f32, -2.0), logits[3]);
    try std.testing.expectEqual(@as(f32, 0.0), logits[0]);
    try std.testing.expectEqual(@as(f32, 0.0), logits[1]);
    try std.testing.expectEqual(@as(f32, 0.0), logits[2]);
    try std.testing.expectEqual(@as(f32, 0.0), logits[4]);
}

test "applyDry scales penalty with match length" {
    // History: [1, 2, 3, 1, 2, 3, 1, 2], allowed_length=2.
    // search_pos=0: [1,2] matches [1,2]; no back-extension (pos=0). match_len=2. token 3 -= 2.
    // search_pos=3: [1,2] matches [1,2]; back-extends by 3 ([3,2,1] matches [3,2,1]). match_len=5. token 3 -= 5.
    // Token 3 total penalty: 2 + 5 = 7.  Without the extension it would be 2+2=4.
    var logits = [_]f32{ 0.0, 0.0, 0.0, 0.0 };
    const history = [_]u32{ 1, 2, 3, 1, 2, 3, 1, 2 };
    applyDry(&logits, &history, 1.0, 2);
    try std.testing.expectEqual(@as(f32, -7.0), logits[3]);
    try std.testing.expectEqual(@as(f32, 0.0), logits[0]);
    try std.testing.expectEqual(@as(f32, 0.0), logits[1]);
    try std.testing.expectEqual(@as(f32, 0.0), logits[2]);
}

test "applyDry no-op with no repeats" {
    var logits = [_]f32{ 0.0, 0.0, 0.0, 0.0 };
    const history = [_]u32{ 1, 2, 3 };
    applyDry(&logits, &history, 1.0, 2);
    // No repeated bigrams → no penalty
    for (logits) |v| try std.testing.expectEqual(@as(f32, 0.0), v);
}

test "sampleMirostat returns valid token" {
    var logits = [_]f32{ 1.0, 2.0, 3.0, 0.5 };
    // Start at tau, not the clamp ceiling (2*tau). Sampling a high-prob token
    // raises mu; starting already at 2*tau made that update a no-op.
    var mu: f32 = 5.0;
    var prng = std.Random.Xoshiro256.init(42);
    const token = sampleMirostat(&logits, 5.0, 0.1, &mu, 1.0, prng.random());
    try std.testing.expect(token < 4);
    // mu must be updated, remain finite, and stay positive (entropy target)
    try std.testing.expect(mu != 5.0);
    try std.testing.expect(std.math.isFinite(mu));
    try std.testing.expect(mu > 0);
    // Second call should also produce valid results with updated mu
    var logits2 = [_]f32{ 1.0, 2.0, 3.0, 0.5 };
    const mu_before = mu;
    const token2 = sampleMirostat(&logits2, 5.0, 0.1, &mu, 1.0, prng.random());
    try std.testing.expect(token2 < 4);
    try std.testing.expect(mu != mu_before);
    try std.testing.expect(std.math.isFinite(mu));
}

test "applyLogitBias basic" {
    var logits = [_]f32{ 1.0, 2.0, 3.0, 4.0 };
    const ids = [_]u32{ 0, 2 };
    const biases = [_]f32{ 5.0, -1.0 };
    applyLogitBias(&logits, &ids, &biases, 2);
    try std.testing.expectEqual(@as(f32, 6.0), logits[0]); // 1.0 + 5.0
    try std.testing.expectEqual(@as(f32, 2.0), logits[1]); // unchanged
    try std.testing.expectEqual(@as(f32, 2.0), logits[2]); // 3.0 + (-1.0)
    try std.testing.expectEqual(@as(f32, 4.0), logits[3]); // unchanged
}

test "applyLogitBias out-of-range id ignored" {
    var logits = [_]f32{ 1.0, 2.0 };
    const ids = [_]u32{ 0, 999 };
    const biases = [_]f32{ 1.0, 10.0 };
    applyLogitBias(&logits, &ids, &biases, 2);
    try std.testing.expectEqual(@as(f32, 2.0), logits[0]); // 1.0 + 1.0
    try std.testing.expectEqual(@as(f32, 2.0), logits[1]); // unchanged
}

test "applyLogitBias zero count is no-op" {
    var logits = [_]f32{ 1.0, 2.0 };
    const ids = [_]u32{0};
    const biases = [_]f32{99.0};
    applyLogitBias(&logits, &ids, &biases, 0);
    try std.testing.expectEqual(@as(f32, 1.0), logits[0]);
    try std.testing.expectEqual(@as(f32, 2.0), logits[1]);
}

test "applyDry zero allowed_length is a no-op" {
    // allowed_length=0 means every 0-length suffix "matches" everywhere: the
    // loop would penalize every token in recent history, indefinitely, on
    // any nonempty history. Guarded to a no-op like the other early returns.
    var logits = [_]f32{ 5.0, 5.0, 5.0, 5.0 };
    const history = [_]u32{ 0, 1, 2, 3 };
    applyDry(&logits, &history, 1.0, 0);
    for (logits) |v| try std.testing.expectEqual(@as(f32, 5.0), v);
}

test "applyDry maximal allowed_length is a no-op" {
    // `--dry-length` reaches here unclamped from the CLI.
    var logits = [_]f32{ 5.0, 5.0, 5.0, 5.0 };
    const history = [_]u32{ 0, 1, 0, 1 };
    applyDry(&logits, &history, 1.0, std.math.maxInt(u32));
    for (logits) |v| try std.testing.expectEqual(@as(f32, 5.0), v);
}

test "sampleMirostat keeps the most likely token when mu drops below its surprise" {
    // At mu = 0.001 the threshold exp(-mu) exceeds every probability, so
    // nothing passes it; the argmax must survive instead of token 0.
    var prng = std.Random.DefaultPrng.init(1);
    for (0..16) |_| {
        var logits = [_]f32{ 0, 5, 1, 1, 0, 0, 0, 0, 0 };
        var mu: f32 = 0.001;
        try std.testing.expectEqual(@as(u32, 1), sampleMirostat(&logits, 3.0, 0.1, &mu, 1.0, prng.random()));
    }
}

test "topLogProbs bounds writes by the shorter output slice" {
    const logits = [_]f32{ 1, 2, 3, 4 };
    var ids: [4]u32 = undefined;
    var lps: [2]f32 = undefined;
    try std.testing.expectEqual(@as(u32, 2), topLogProbs(&logits, 4, &ids, &lps));
}

test "fuzz: all math functions" {
    try std.testing.fuzz({}, struct {
        fn f(_: void, smith: *std.testing.Smith) !void {
            // -- pub constants (reference to prevent dead-code) --
            const constants_sum = sqrt_2_over_pi + gelu_coeff + gelu_clamp_hi + gelu_clamp_lo;
            std.debug.assert(std.math.isFinite(constants_sum));
            _ = max_top_k;
            _ = max_top_logprobs;

            // -- Deterministic PRNG seeded from fuzz input --
            const seed = smith.valueWithHash(u64, 0);
            var prng = std.Random.DefaultPrng.init(seed);
            const rng = prng.random();

            // -- Shared mutable buffers (16 elements = 2 full SIMD chunks) --
            const buf_len = 16;
            var buf: [buf_len]f32 = undefined;
            for (0..buf_len) |i| {
                const raw = smith.valueWithHash(u16, @intCast(i));
                buf[i] = @as(f32, @floatFromInt(@as(i16, @bitCast(raw)))) * 0.01;
            }

            {
                const idx = argmax(&buf);
                std.debug.assert(idx < buf_len);
            }

            {
                const k_raw = smith.valueWithHash(u8, 100) % 4;
                const k: usize = @as(usize, k_raw) + 1; // 1..4
                var out_idx: [4]usize = undefined;
                var out_sc: [4]f32 = undefined;
                topKExperts(&buf, k, out_idx[0..k], out_sc[0..k]);
                for (0..k) |i| std.debug.assert(out_idx[i] < buf_len);
            }

            {
                var buf2: [buf_len]f32 = undefined;
                for (0..buf_len) |i| {
                    const raw = smith.valueWithHash(u16, @intCast(i + 100));
                    buf2[i] = @as(f32, @floatFromInt(@as(i16, @bitCast(raw)))) * 0.01;
                }
                const dot = simdDotF32(&buf, &buf2, buf_len);
                std.debug.assert(std.math.isFinite(dot));
            }

            {
                var scale_buf: [buf_len]f32 = buf;
                const scale_raw = smith.valueWithHash(i16, 200);
                const scale = @as(f32, @floatFromInt(scale_raw)) * 0.001;
                simdScaleF32(&scale_buf, scale, buf_len);
                for (0..buf_len) |i| std.debug.assert(std.math.isFinite(scale_buf[i]));
            }

            {
                const x_raw = smith.valueWithHash(i16, 300);
                const x = @as(f32, @floatFromInt(x_raw)) * 0.01;
                const sp = softplus(x);
                std.debug.assert(sp >= 0);
                std.debug.assert(std.math.isFinite(sp));
            }

            {
                const x_raw = smith.valueWithHash(i16, 400);
                const x = @as(f32, @floatFromInt(x_raw)) * 0.01;
                const s = sigmoid(x);
                std.debug.assert(s >= 0 and s <= 1.0);
            }

            {
                const x_raw = smith.valueWithHash(i16, 500);
                const x = @as(f32, @floatFromInt(x_raw)) * 0.01;
                const s = silu(x);
                std.debug.assert(std.math.isFinite(s));
            }

            {
                var relu_buf: [buf_len]f32 = buf;
                applyReluSquared(&relu_buf);
                for (relu_buf) |v| std.debug.assert(v >= 0);
            }

            {
                var gelu_buf: [buf_len]f32 = buf;
                applyGelu(&gelu_buf);
                for (gelu_buf) |v| std.debug.assert(std.math.isFinite(v));
            }

            // penalty must be > 0
            {
                var rp_buf: [buf_len]f32 = buf;
                const pen_raw = smith.valueWithHash(u16, 600);
                const penalty = @as(f32, @floatFromInt(pen_raw % 1000 + 1)) * 0.01;
                const ids = [_]u32{ 0, 3, 15, 999 };
                applyRepeatPenalty(&rp_buf, &ids, penalty);
                for (rp_buf) |v| std.debug.assert(std.math.isFinite(v));
            }

            {
                var lb_buf: [buf_len]f32 = buf;
                const ids = [_]u32{ 1, 5, 999 };
                const biases = [_]f32{ 0.5, -0.5, 1.0 };
                applyLogitBias(&lb_buf, &ids, &biases, 3);
                for (lb_buf) |v| std.debug.assert(std.math.isFinite(v));
            }

            {
                var dry_buf: [buf_len]f32 = buf;
                const history = [_]u32{ 1, 2, 3, 1, 2, 4, 0, 3 };
                const mult_raw = smith.valueWithHash(u8, 700);
                const multiplier = @as(f32, @floatFromInt(mult_raw)) * 0.01;
                const al_raw = smith.valueWithHash(u8, 701);
                const allowed_length: u32 = @as(u32, al_raw % 4) + 1;
                applyDry(&dry_buf, &history, multiplier, allowed_length);
                for (dry_buf) |v| std.debug.assert(!std.math.isNan(v));
            }

            {
                var pen_buf: [buf_len]f32 = buf;
                const gen_toks = [_]u32{ 0, 2, 2, 5, 999 };
                const fp_raw = smith.valueWithHash(i16, 800);
                const fp = @as(f32, @floatFromInt(fp_raw)) * 0.001;
                const pp_raw = smith.valueWithHash(i16, 801);
                const pp = @as(f32, @floatFromInt(pp_raw)) * 0.001;
                applyPenalties(&pen_buf, &gen_toks, fp, pp);
                for (pen_buf) |v| std.debug.assert(std.math.isFinite(v));
            }

            {
                const tid_raw = smith.valueWithHash(u8, 900);
                const tid: u32 = @as(u32, tid_raw) % (buf_len + 2);
                const lp = tokenLogProb(&buf, tid);
                std.debug.assert(!std.math.isNan(lp));
            }

            {
                var out_ids: [4]u32 = undefined;
                var out_lp: [4]f32 = undefined;
                const n_raw = smith.valueWithHash(u8, 1000);
                const n: u32 = @as(u32, n_raw % 5);
                const count = topLogProbs(&buf, n, &out_ids, &out_lp);
                std.debug.assert(count <= n);
                for (0..count) |i| std.debug.assert(!std.math.isNan(out_lp[i]));
            }

            {
                var mp_buf: [buf_len]f32 = buf;
                const mp_raw = smith.valueWithHash(u8, 1100);
                const min_p = @as(f32, @floatFromInt(mp_raw)) / 256.0;
                applyMinP(&mp_buf, min_p);
                for (mp_buf) |v| std.debug.assert(!std.math.isNan(v));
            }

            {
                var xtc_buf: [buf_len]f32 = buf;
                const xp_raw = smith.valueWithHash(u8, 1200);
                const xt_raw = smith.valueWithHash(u8, 1201);
                const xp = @as(f32, @floatFromInt(xp_raw)) / 256.0;
                const xt = @as(f32, @floatFromInt(xt_raw)) / 256.0;
                applyXtc(&xtc_buf, xp, xt, rng);
                for (xtc_buf) |v| std.debug.assert(!std.math.isNan(v));
            }

            {
                var miro_buf: [buf_len]f32 = buf;
                var mu: f32 = @as(f32, @floatFromInt(smith.valueWithHash(u8, 1300) % 20 + 1));
                const tau_raw = smith.valueWithHash(u8, 1301);
                const tau = @as(f32, @floatFromInt(tau_raw % 20 + 1)) * 0.5;
                const eta = 0.1;
                const temp_raw = smith.valueWithHash(u8, 1302);
                const temp = @as(f32, @floatFromInt(temp_raw % 10 + 1)) * 0.1;
                const tok = sampleMirostat(&miro_buf, tau, eta, &mu, temp, rng);
                std.debug.assert(tok < buf_len);
                std.debug.assert(std.math.isFinite(mu));
            }

            {
                var st_buf: [buf_len]f32 = buf;
                const t_raw = smith.valueWithHash(u8, 1400);
                const temp = @as(f32, @floatFromInt(t_raw % 20)) * 0.1;
                const tk_raw = smith.valueWithHash(u8, 1401);
                const top_k: u32 = @as(u32, tk_raw) % (buf_len + 1);
                const tp_raw = smith.valueWithHash(u8, 1402);
                const top_p = @as(f32, @floatFromInt(tp_raw)) / 256.0;
                const tok = sampleToken(&st_buf, temp, top_k, top_p, rng);
                std.debug.assert(tok < buf_len);
            }
        }
    }.f, .{});
}
