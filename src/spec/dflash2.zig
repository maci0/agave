//! DFlash2 algorithm kernels: grouped dynamic depthwise convolution and top-K
//! selection (Inco AI, "DFlash 2: Keep Drafting Parallel", 2026).
//!
//! Pure, backend-independent math operating on caller-owned f32 buffers so it
//! can be unit-tested without a model or backend. The drafter model
//! (`src/models/dflash2.zig`) drives these functions with backend-dispatched
//! GEMV results.
//!
//! Reference semantics follow z-lab/dflash `model_mlx.py`:
//!   Conv_k(x)_t = Σ_{j<k} (base[j] + dyn[t,j,g(c)]) ⊙ x[t-j]

const std = @import("std");

/// Grouped dynamic depthwise convolution over row-major [L][E] buffers.
///
/// For row t, channel c (group g = c / group_size):
///   out[t,c] = Σ_j (base[j*E + c] + dyn[(t*K + j)*groups + g]) * h[(t-j)*E + c]
/// with out-of-range taps (t-j < 0) contributing zero.
///
/// Parameters:
///   h          - [L*E] input rows
///   dyn        - [L*K*groups] dynamic per-position corrections
///   base       - [K*E] learned base kernel for one tap stage
///   out        - [L*E] output buffer; must not alias `h`
pub fn groupedDynamicConv(
    h: []const f32,
    dyn: []const f32,
    base: []const f32,
    out: []f32,
    L: usize,
    E: usize,
    kernel: usize,
    group_size: usize,
) void {
    const groups = E / group_size;
    for (0..L) |t| {
        const out_row = out[t * E ..][0..E];
        var first = true;
        for (0..kernel) |j| {
            if (t < j) break; // zero padding before the block start
            // Source row for tap j is row t-j of the ORIGINAL input.
            const in_row = h[(t - j) * E ..][0..E];
            const base_row = base[j * E ..][0..E];
            const dyn_row = dyn[(t * kernel + j) * groups ..][0..groups];
            if (first) {
                for (0..groups) |g| {
                    const d = dyn_row[g];
                    const base_c = g * group_size;
                    for (0..group_size) |off| {
                        const c = base_c + off;
                        out_row[c] = (base_row[c] + d) * in_row[c];
                    }
                }
                first = false;
            } else {
                for (0..groups) |g| {
                    const d = dyn_row[g];
                    const base_c = g * group_size;
                    for (0..group_size) |off| {
                        const c = base_c + off;
                        out_row[c] += (base_row[c] + d) * in_row[c];
                    }
                }
            }
        }
        if (first) @memset(out_row, 0); // t=0 with kernel=0 guard; unreachable for kernel>=1
    }
}

/// Top-K selection over a vocab-sized score row.
///
/// Writes the K largest entries (ids and scores), ordered by descending score;
/// ties broken by lower token id. Deterministic. `ids`/`vals` must have length
/// >= top_k. Returns how many entries were written (== top_k when n >= top_k).
pub fn topK(
    scores: []const f32,
    ids: []u32,
    vals: []f32,
) usize {
    const want = @min(ids.len, vals.len);
    if (want == 0 or scores.len == 0) return 0;
    // Bounded insertion into a descending-sorted array of size `want`.
    var n: usize = 0;
    for (scores, 0..) |s, i| {
        if (n == want) {
            if (!(s > vals[n - 1])) continue;
            // Drop smallest, shift right from the insertion point.
            var pos = n - 1;
            while (pos > 0 and vals[pos - 1] < s) : (pos -= 1) {
                vals[pos] = vals[pos - 1];
                ids[pos] = ids[pos - 1];
            }
            vals[pos] = s;
            ids[pos] = @intCast(i);
        } else {
            var pos = n;
            while (pos > 0 and vals[pos - 1] < s) : (pos -= 1) {
                vals[pos] = vals[pos - 1];
                ids[pos] = ids[pos - 1];
            }
            vals[pos] = s;
            ids[pos] = @intCast(i);
            n += 1;
        }
    }
    return n;
}

// ── Tests ────────────────────────────────────────────────────────────────────

test "groupedDynamicConv matches hand computation" {
    // E=4 channels, group_size=2 (2 groups), kernel=2, L=3.
    const E = 4;
    const L = 3;
    const kernel = 2;
    const gs = 2;
    const groups = E / gs;
    const h = [_]f32{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12 };
    // base: tap0 scales by 1, tap1 scales by 10 (per channel identity-ish).
    const base = [_]f32{ 1, 1, 1, 1, 10, 10, 10, 10 };
    // dynamic corrections: tap0 adds 0.5 to group 0 only; tap1 adds 1 to group 1 only.
    var dyn: [(L * kernel * groups)]f32 = @splat(0);
    for (0..L) |t| {
        dyn[(t * kernel + 0) * groups + 0] = 0.5;
        dyn[(t * kernel + 1) * groups + 1] = 1.0;
    }
    var out: [L * E]f32 = undefined;
    groupedDynamicConv(&h, &dyn, &base, &out, L, E, kernel, gs);

    // Row 0: only tap0 (tap1 padded): c0,c1 group0 coeff 1.5; c2,c3 group1 coeff 1.
    try std.testing.expectEqualSlices(f32, &.{ 1.5, 3.0, 3.0, 4.0 }, out[0..4]);
    // Row 1: tap0 coeff row + tap1 coeff (10 + 1 on group1) times row0.
    // c0: 1.5*5 + 10*1 = 17.5 ; c1: 1.5*6 + 10*2 = 29 ; c2: 1*7 + 11*3 = 40 ; c3: 1*8 + 11*4 = 52
    try std.testing.expectEqualSlices(f32, &.{ 17.5, 29.0, 40.0, 52.0 }, out[4..8]);
    // Row 2: tap0*row2 + tap1 coeff*row1.
    // c0: 1.5*9 + 10*5 = 63.5 ; c1: 1.5*10 + 10*6 = 75 ;
    // c2: 1*11 + 11*7 = 88 ; c3: 1*12 + 11*8 = 100
    try std.testing.expectEqualSlices(f32, &.{ 63.5, 75.0, 88.0, 100.0 }, out[8..12]);
}

test "topK selects largest entries descending" {
    const scores = [_]f32{ 0.1, 5.0, -3.0, 4.0, 4.5, 5.0 };
    var ids: [3]u32 = undefined;
    var vals: [3]f32 = undefined;
    const n = topK(&scores, &ids, &vals);
    try std.testing.expectEqual(@as(usize, 3), n);
    try std.testing.expectEqual(@as(u32, 1), ids[0]); // 5.0 (lower id wins tie)
    try std.testing.expectEqual(@as(u32, 5), ids[1]); // 5.0
    try std.testing.expectEqual(@as(u32, 4), ids[2]); // 4.5
    try std.testing.expectEqual(vals[0], vals[1]);
    try std.testing.expect(vals[1] > vals[2]);
}

test "topK handles short inputs" {
    const scores = [_]f32{2.0};
    var ids: [4]u32 = undefined;
    var vals: [4]f32 = undefined;
    const n = topK(&scores, &ids, &vals);
    try std.testing.expectEqual(@as(usize, 1), n);
    try std.testing.expectEqual(@as(u32, 0), ids[0]);
}

test "fuzz conv against naive reference" {
    try std.testing.fuzz({}, struct {
        fn f(_: void, smith: *std.testing.Smith) !void {
            const E = 4;
            const gs = 2;
            const kernel: usize = 1 + smith.valueWithHash(u2, 0) % 3; // 1..3
            const L: usize = 1 + smith.valueWithHash(u3, 1) % 4; // 1..4
            var h: [16]f32 = undefined;
            var base: [12]f32 = undefined;
            var dyn: [48]f32 = undefined;
            var out: [16]f32 = undefined;
            for (&h) |*v| v.* = @as(f32, @floatFromInt(smith.valueWithHash(i8, 2))) / 8.0;
            for (&base) |*v| v.* = @as(f32, @floatFromInt(smith.valueWithHash(i8, 3))) / 8.0;
            for (&dyn) |*v| v.* = @as(f32, @floatFromInt(smith.valueWithHash(i8, 4))) / 8.0;
            groupedDynamicConv(&h, &dyn, &base, &out, L, E, kernel, gs);
            // Naive reference.
            for (0..L) |t| {
                for (0..E) |c| {
                    var expect: f32 = 0;
                    for (0..kernel) |j| {
                        if (t < j) continue;
                        const coeff = base[j * E + c] + dyn[(t * kernel + j) * (E / gs) + c / gs];
                        expect += coeff * h[(t - j) * E + c];
                    }
                    try std.testing.expectApproxEqAbs(expect, out[t * E + c], 1e-4);
                }
            }
        }
    }.f, .{});
}
