//! Batched causal prefill attention over a paged KV cache.
//!
//! `Backend.sdpaPrefill` reads and writes KV through one contiguous slice, so
//! a model can batch prefill only inside its first KV block. This version
//! addresses K/V through a `PagedKvView` (block table + block array), so a
//! prompt of any length prefills in batches across as many blocks as the
//! table holds, from a `PagedKvCache` or a `TieredKvCache.residentBlocks`
//! array alike.
//!
//! CPU, f32 KV only. Online softmax per (token, head): no score buffer, no
//! allocation, the output row doubles as the accumulator.

const std = @import("std");
const PagedKvView = @import("../kvcache/view.zig").PagedKvView;
const ThreadPool = @import("../thread_pool.zig").ThreadPool;

/// SIMD lanes for the dot product and weighted accumulate.
const simd_width: usize = 8;
const Vec = @Vector(simd_width, f32);

/// Which earlier positions a query at absolute position `p` attends to.
/// Always ends at `p` itself.
pub const Mask = union(enum) {
    /// Every position in [0, p].
    causal,
    /// Positions in p's chunk of this many: [p - p % n, p] (Llama 4 local layers).
    chunked: usize,
    /// The last this-many positions, p included: [p + 1 - n, p] (sliding-window layers).
    sliding: usize,

    /// First attended position for a query at `p`.
    fn first(self: Mask, p: usize) usize {
        return switch (self) {
            .causal => 0,
            .chunked => |n| p - p % n,
            .sliding => |n| (p + 1) -| n,
        };
    }
};

/// Append `n_tok` K/V rows at positions `kv.seq_len ..` and write causal
/// attention for each of the `n_tok` queries to `output`.
///
/// Layout (row-major): `q` and `output` are [n_tok][nh][hd]; `k` and `v` are
/// [n_tok][nkv][hd]. `kv.seq_len` is the number of positions already cached
/// (the first new token's position) and `kv.kv_dim` must be `nkv * hd`.
/// `kv.block_table` must already cover `kv.seq_len + n_tok` positions: the
/// caller allocates the blocks first. Query `t` sits at position
/// `kv.seq_len + t` and attends over `mask` up to and including itself.
/// `nh` must be a multiple of `nkv` (grouped-query attention).
/// `pool` spreads the (token, head) pairs over its workers; null runs inline.
pub fn sdpaPrefillPaged(
    pool: ?*ThreadPool,
    q: [*]const f32,
    k: [*]const f32,
    v: [*]const f32,
    kv: PagedKvView,
    output: [*]f32,
    nh: usize,
    nkv: usize,
    hd: usize,
    n_tok: usize,
    scale: f32,
    mask: Mask,
) void {
    if (n_tok == 0) return;
    const kvd = nkv * hd;
    std.debug.assert(kv.kv_dim == kvd);
    std.debug.assert(nkv > 0 and nh % nkv == 0);
    switch (mask) {
        .causal => {},
        .chunked, .sliding => |n| std.debug.assert(n > 0),
    }
    const prev_len = kv.seq_len;
    std.debug.assert((prev_len + n_tok + kv.block_size - 1) / kv.block_size <= kv.block_table.len);

    // The view's position bound covers the rows this call appends.
    var full = kv;
    full.seq_len = prev_len + n_tok;
    for (0..n_tok) |t| {
        @memcpy(full.keyPtrMut(prev_len + t)[0..kvd], k[t * kvd ..][0..kvd]);
        @memcpy(full.valuePtrMut(prev_len + t)[0..kvd], v[t * kvd ..][0..kvd]);
    }

    var ctx: Ctx = .{ .q = q, .kv = full, .output = output, .nh = nh, .nkv = nkv, .hd = hd, .prev_len = prev_len, .scale = scale, .mask = mask };
    const items = n_tok * nh;
    if (pool) |p| {
        p.parallelFor(items, 1, @ptrCast(&ctx), Ctx.work);
    } else {
        Ctx.work(@ptrCast(&ctx), 0, items);
    }
}

const Ctx = struct {
    q: [*]const f32,
    kv: PagedKvView,
    output: [*]f32,
    nh: usize,
    nkv: usize,
    hd: usize,
    prev_len: usize,
    scale: f32,
    mask: Mask,

    /// Items are (token, head) pairs, token-major.
    fn work(ctx_ptr: *anyopaque, start: usize, end: usize) void {
        const c: *const Ctx = @ptrCast(@alignCast(ctx_ptr));
        for (start..end) |item| {
            const t = item / c.nh;
            const h = item % c.nh;
            const row = (t * c.nh + h) * c.hd;
            const kv_off = (h / (c.nh / c.nkv)) * c.hd;
            head(c, c.q[row..][0..c.hd], c.output[row..][0..c.hd], kv_off, c.prev_len + t);
        }
    }

    /// Online-softmax attention for one query at position `p`, accumulating
    /// into `out` and normalizing at the end.
    fn head(c: *const Ctx, q_row: []const f32, out: []f32, kv_off: usize, p: usize) void {
        @memset(out, 0);
        var max: f32 = -std.math.inf(f32);
        var sum: f32 = 0;
        for (c.mask.first(p)..p + 1) |j| {
            const s = dot(q_row, c.kv.keyPtr(j)[kv_off..][0..c.hd]) * c.scale;
            if (s > max) {
                const correction = @exp(max - s);
                scaleInPlace(out, correction);
                sum *= correction;
                max = s;
            }
            const w = @exp(s - max);
            sum += w;
            axpy(out, w, c.kv.valuePtr(j)[kv_off..][0..c.hd]);
        }
        scaleInPlace(out, 1.0 / sum);
    }
};

inline fn dot(a: []const f32, b: []const f32) f32 {
    var acc: Vec = @splat(0);
    var i: usize = 0;
    while (i + simd_width <= a.len) : (i += simd_width) {
        const va: Vec = a[i..][0..simd_width].*;
        const vb: Vec = b[i..][0..simd_width].*;
        acc = @mulAdd(Vec, va, vb, acc);
    }
    var s = @reduce(.Add, acc);
    while (i < a.len) : (i += 1) s = @mulAdd(f32, a[i], b[i], s);
    return s;
}

/// out += w * x
inline fn axpy(out: []f32, w: f32, x: []const f32) void {
    const vw: Vec = @splat(w);
    var i: usize = 0;
    while (i + simd_width <= out.len) : (i += simd_width) {
        const vx: Vec = x[i..][0..simd_width].*;
        const vo: Vec = out[i..][0..simd_width].*;
        out[i..][0..simd_width].* = @mulAdd(Vec, vx, vw, vo);
    }
    while (i < out.len) : (i += 1) out[i] = @mulAdd(f32, x[i], w, out[i]);
}

inline fn scaleInPlace(out: []f32, f: f32) void {
    const vf: Vec = @splat(f);
    var i: usize = 0;
    while (i + simd_width <= out.len) : (i += simd_width) {
        const vo: Vec = out[i..][0..simd_width].*;
        out[i..][0..simd_width].* = vo * vf;
    }
    while (i < out.len) : (i += 1) out[i] *= f;
}

// ── Tests ─────────────────────────────────────────────────────────

const CacheBlock = @import("../kvcache/view.zig").CacheBlock;

const test_block_size: u16 = 256;
const test_nh: usize = 4;
const test_nkv: usize = 2;
/// Not a multiple of `simd_width`, so the scalar tails run too.
const test_hd: usize = 12;
const test_kvd = test_nkv * test_hd;
const test_max_tok: usize = 700;
const test_n_blocks = (test_max_tok + test_block_size - 1) / test_block_size;
/// Absolute tolerance: online and two-pass softmax round differently.
const test_tol: f32 = 1e-5;

/// A block pool with a reversed block table, so logical and physical block
/// order differ and a kernel that ignores the table reads the wrong block.
const TestCache = struct {
    keys: [test_n_blocks][test_block_size * test_kvd]f32,
    values: [test_n_blocks][test_block_size * test_kvd]f32,
    blocks: [test_n_blocks]CacheBlock,
    table: [test_n_blocks]u32,

    fn init(self: *TestCache) void {
        for (0..test_n_blocks) |i| {
            @memset(&self.keys[i], std.math.nan(f32));
            @memset(&self.values[i], std.math.nan(f32));
            self.blocks[i] = .{ .keys = &self.keys[i], .values = &self.values[i] };
            self.table[i] = @intCast(test_n_blocks - 1 - i);
        }
    }

    fn view(self: *TestCache, seq_len: usize) PagedKvView {
        return .initView(&self.table, &self.blocks, test_block_size, test_kvd, seq_len);
    }
};

/// Two-pass softmax attention over contiguous K/V, no paging.
fn referenceAttention(q: []const f32, k: []const f32, v: []const f32, out: []f32, n_tok: usize, scale: f32, mask: Mask) void {
    var scores: [test_max_tok]f32 = undefined;
    for (0..n_tok * test_nh) |item| {
        const t = item / test_nh;
        const h = item % test_nh;
        const kh = h / (test_nh / test_nkv);
        const qr = q[(t * test_nh + h) * test_hd ..][0..test_hd];
        const lo = mask.first(t);
        var max: f32 = -std.math.inf(f32);
        for (lo..t + 1) |j| {
            var s: f32 = 0;
            for (0..test_hd) |d| s += qr[d] * k[j * test_kvd + kh * test_hd + d];
            scores[j] = s * scale;
            max = @max(max, scores[j]);
        }
        var sum: f32 = 0;
        for (lo..t + 1) |j| {
            scores[j] = @exp(scores[j] - max);
            sum += scores[j];
        }
        const o = out[(t * test_nh + h) * test_hd ..][0..test_hd];
        for (0..test_hd) |d| {
            var acc: f32 = 0;
            for (lo..t + 1) |j| acc += scores[j] * v[j * test_kvd + kh * test_hd + d];
            o[d] = acc / sum;
        }
    }
}

fn fillRandom(rng: std.Random, buf: []f32) void {
    for (buf) |*x| x.* = rng.float(f32) * 2 - 1;
}

/// Prefill `n_tok` positions three ways (one batch, token by token, and two
/// uneven batches with a nonzero `prev_len`) and check all match the
/// reference and leave identical caches.
fn checkPrefill(allocator: std.mem.Allocator, n_tok: usize, mask: Mask) !void {
    const q = try allocator.alloc(f32, n_tok * test_nh * test_hd);
    defer allocator.free(q);
    const k = try allocator.alloc(f32, n_tok * test_kvd);
    defer allocator.free(k);
    const v = try allocator.alloc(f32, n_tok * test_kvd);
    defer allocator.free(v);
    var prng = std.Random.DefaultPrng.init(n_tok);
    fillRandom(prng.random(), q);
    fillRandom(prng.random(), k);
    fillRandom(prng.random(), v);
    const scale = 1.0 / @sqrt(@as(f32, test_hd));

    const expected = try allocator.alloc(f32, q.len);
    defer allocator.free(expected);
    referenceAttention(q, k, v, expected, n_tok, scale, mask);

    const caches = try allocator.alloc(TestCache, 3);
    defer allocator.free(caches);
    const outs = try allocator.alloc(f32, 3 * q.len);
    defer allocator.free(outs);
    for (caches) |*c| c.init();
    const qd = test_nh * test_hd;

    // One batch.
    sdpaPrefillPaged(null, q.ptr, k.ptr, v.ptr, caches[0].view(0), outs.ptr, test_nh, test_nkv, test_hd, n_tok, scale, mask);
    // Token by token, the decode-shaped call.
    for (0..n_tok) |t| {
        sdpaPrefillPaged(null, q[t * qd ..].ptr, k[t * test_kvd ..].ptr, v[t * test_kvd ..].ptr, caches[1].view(t), outs[q.len + t * qd ..].ptr, test_nh, test_nkv, test_hd, 1, scale, mask);
    }
    // Two batches; the split lands mid-block for every length here.
    const split = n_tok / 3;
    sdpaPrefillPaged(null, q.ptr, k.ptr, v.ptr, caches[2].view(0), outs[2 * q.len ..].ptr, test_nh, test_nkv, test_hd, split, scale, mask);
    sdpaPrefillPaged(null, q[split * qd ..].ptr, k[split * test_kvd ..].ptr, v[split * test_kvd ..].ptr, caches[2].view(split), outs[2 * q.len + split * qd ..].ptr, test_nh, test_nkv, test_hd, n_tok - split, scale, mask);

    for (0..3) |run| {
        const got = outs[run * q.len ..][0..q.len];
        for (expected, got) |e, g| try std.testing.expectApproxEqAbs(e, g, test_tol);
        const cv = caches[run].view(n_tok - 1);
        for (0..n_tok) |pos| {
            try std.testing.expectEqualSlices(f32, k[pos * test_kvd ..][0..test_kvd], cv.keyPtr(pos)[0..test_kvd]);
            try std.testing.expectEqualSlices(f32, v[pos * test_kvd ..][0..test_kvd], cv.valuePtr(pos)[0..test_kvd]);
        }
    }
}

test "sdpaPrefillPaged matches token-by-token and reference across block boundaries" {
    for ([_]usize{ 1, 255, 256, 257, 700 }) |n| try checkPrefill(std.testing.allocator, n, .causal);
}

test "sdpaPrefillPaged chunked and sliding masks match the reference" {
    for ([_]usize{ 257, 700 }) |n| {
        try checkPrefill(std.testing.allocator, n, .{ .chunked = test_block_size });
        try checkPrefill(std.testing.allocator, n, .{ .sliding = 100 });
    }
}

test "sdpaPrefillPaged on a thread pool matches the inline run" {
    const allocator = std.testing.allocator;
    var threaded = std.Io.Threaded.init(allocator, .{});
    defer threaded.deinit();
    var pool = ThreadPool.init(3);
    pool.spawn(threaded.io());
    defer pool.deinit();
    const n_tok: usize = 300;
    const q = try allocator.alloc(f32, n_tok * test_nh * test_hd);
    defer allocator.free(q);
    const kv_rows = try allocator.alloc(f32, 2 * n_tok * test_kvd);
    defer allocator.free(kv_rows);
    var prng = std.Random.DefaultPrng.init(7);
    fillRandom(prng.random(), q);
    fillRandom(prng.random(), kv_rows);
    const k = kv_rows[0 .. n_tok * test_kvd];
    const v = kv_rows[n_tok * test_kvd ..];

    const caches = try allocator.alloc(TestCache, 2);
    defer allocator.free(caches);
    const outs = try allocator.alloc(f32, 2 * q.len);
    defer allocator.free(outs);
    for (caches) |*c| c.init();
    // Noise-prefill both outputs so an unwritten row cannot pass, then
    // require the banded run to match the inline run bit for bit: each
    // (token, head) item is computed by one thread from its own rows, so
    // parallel scheduling must not change a single bit.
    for (outs) |*o| o.* = 777.0;
    sdpaPrefillPaged(null, q.ptr, k.ptr, v.ptr, caches[0].view(0), outs.ptr, test_nh, test_nkv, test_hd, n_tok, 0.25, .causal);
    sdpaPrefillPaged(&pool, q.ptr, k.ptr, v.ptr, caches[1].view(0), outs[q.len..].ptr, test_nh, test_nkv, test_hd, n_tok, 0.25, .causal);
    const inline_bits = std.mem.sliceAsBytes(outs[0..q.len]);
    const pooled_bits = std.mem.sliceAsBytes(outs[q.len..]);
    try std.testing.expectEqualSlices(u8, inline_bits, pooled_bits);
}
