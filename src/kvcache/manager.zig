//! KV cache management: flat per-layer allocation (`allocKvCache`/`freeKvCache`),
//! block-based paged caching (`PagedKvCache`), and prefix-aware radix tree
//! sharing (`RadixTree`).
//!
//! Kernel-facing layout types (`CacheBlock`, `PagedKvView`) live in `view.zig`
//! so SDPA kernels do not import this file.

const std = @import("std");
const builtin = @import("builtin");
const Allocator = std.mem.Allocator;

// Block tier classification lives in tiered.zig; import it from there directly
// (a convenience re-export here used to create a manager <-> tiered import cycle).

/// Kernel-facing KV block layout. Re-exported so existing `manager.CacheBlock`
/// / `manager.PagedKvView` paths keep working; new kernel/backend code should
/// import `view.zig` directly.
pub const CacheBlock = @import("view.zig").CacheBlock;
/// Block-table view passed to paged SDPA. See `view.zig`.
pub const PagedKvView = @import("view.zig").PagedKvView;
/// Flat f32 K/V slices for one layer or block. See `view.zig`.
pub const KvF32View = @import("view.zig").KvF32View;
/// Per-sequence block table. See `view.zig`.
pub const SeqBlockTable = @import("view.zig").SeqBlockTable;

/// Result of allocating a KV cache.
/// Slices are byte arrays, the actual format (f32, f16, q8_0, etc.)
/// is tracked by the model's `kv_type` field.
pub const KvCache = struct {
    keys: [][]u8,
    values: [][]u8,
};

/// Allocate per-layer key/value cache slices. `kv_bytes_per_layer` should come
/// from `kv_quant.kvSliceBytes()`. Caller must call `freeKvCache` when done.
pub fn allocKvCache(allocator: Allocator, n_layers: usize, kv_bytes_per_layer: usize) !KvCache {
    const keys = try allocator.alloc([]u8, n_layers);
    errdefer allocator.free(keys);
    const values = try allocator.alloc([]u8, n_layers);
    errdefer allocator.free(values);

    var init_count: usize = 0;
    errdefer {
        for (0..init_count) |i| {
            allocator.free(keys[i]);
            allocator.free(values[i]);
        }
    }

    for (0..n_layers) |i| {
        keys[i] = try allocator.alloc(u8, kv_bytes_per_layer);
        errdefer allocator.free(keys[i]);
        values[i] = try allocator.alloc(u8, kv_bytes_per_layer);
        init_count = i + 1;
    }

    return .{ .keys = keys, .values = values };
}

/// Free all per-layer KV cache slices and the outer arrays.
pub fn freeKvCache(allocator: Allocator, cache: KvCache) void {
    for (cache.keys, cache.values) |k, v| {
        allocator.free(k);
        allocator.free(v);
    }
    allocator.free(cache.keys);
    allocator.free(cache.values);
}

// ── PagedAttention ────────────────────────────────────────────────
//
// Block-based KV cache management following the vLLM PagedAttention paper.
// The cache is divided into fixed-size blocks of `block_size` positions each.
// Sequences reference blocks through a block table (indirection), allowing
// fine-grained memory reclamation.

/// Block-based paged KV cache allocator.
pub const PagedKvCache = struct {
    blocks: []CacheBlock,
    keys_slab: []f32,
    values_slab: []f32,
    free_list: std.ArrayList(u32),
    block_size: u16,
    kv_dim: usize,
    allocator: Allocator,

    /// Allocate a paged KV cache with `num_blocks` blocks of `block_size` positions each.
    /// The layer-count parameter is ignored: `num_blocks` is one pool shared by all
    /// layers, and each layer draws its own blocks through its block table
    /// (see `BlockAllocator.appendBlock`).
    pub fn init(allocator: Allocator, _: usize, kv_dim: usize, num_blocks: usize, block_size: u16) !PagedKvCache {
        const blocks = try allocator.alloc(CacheBlock, num_blocks);
        errdefer allocator.free(blocks);

        const slot_size = std.math.mul(usize, @as(usize, block_size), kv_dim) catch return error.OutOfMemory;
        const total_elems = std.math.mul(usize, num_blocks, slot_size) catch return error.OutOfMemory;

        const keys_slab: []f32 = if (total_elems > 0) try allocator.alloc(f32, total_elems) else &.{};
        errdefer if (keys_slab.len > 0) allocator.free(keys_slab);
        const values_slab: []f32 = if (total_elems > 0) try allocator.alloc(f32, total_elems) else &.{};
        errdefer if (values_slab.len > 0) allocator.free(values_slab);

        for (0..num_blocks) |i| {
            const off = i * slot_size;
            blocks[i] = .{
                .keys = keys_slab[off..][0..slot_size],
                .values = values_slab[off..][0..slot_size],
            };
        }

        var free_list: std.ArrayList(u32) = .empty;
        try free_list.ensureTotalCapacity(allocator, num_blocks);
        // Push all blocks onto the free list (reverse order so pop gives 0,1,2,...)
        var i: u32 = @intCast(num_blocks);
        while (i > 0) {
            i -= 1;
            free_list.appendAssumeCapacity(i);
        }

        return .{
            .blocks = blocks,
            .keys_slab = keys_slab,
            .values_slab = values_slab,
            .free_list = free_list,
            .block_size = block_size,
            .kv_dim = kv_dim,
            .allocator = allocator,
        };
    }

    /// Allocate a single physical block. Returns null if no blocks available.
    pub fn allocBlock(self: *PagedKvCache) ?u32 {
        if (self.free_list.items.len == 0) return null;
        const block_id = self.free_list.pop() orelse return null;
        self.blocks[block_id].ref_count = 1;
        return block_id;
    }

    /// Release a physical block back to the free list.
    /// Guards against double-free: checks both full-list overflow and per-block
    /// scan of the free list in debug mode.
    pub fn freeBlock(self: *PagedKvCache, block_id: u32) void {
        std.debug.assert(block_id < self.blocks.len);
        // Full-list guard (all blocks already free).
        if (self.free_list.items.len >= self.blocks.len) {
            std.log.warn("freeBlock: free list full, ignoring double-free of block {d}", .{block_id});
            return;
        }
        // Debug-mode per-block double-free check: scan free list for this block.
        if (builtin.mode.runtimeSafety() and std.mem.findScalar(u32, self.free_list.items, block_id) != null) {
            std.log.warn("freeBlock: block {d} already on free list, ignoring double-free", .{block_id});
            return;
        }
        // ref_count == 0 is the shared "block is free" marker (see CacheBlock);
        // the paged cache must agree with TieredKvCache or a released block
        // reads as live to any code that checks it.
        self.blocks[block_id].used = 0;
        self.blocks[block_id].ref_count = 0;
        self.free_list.appendAssumeCapacity(block_id);
    }

    /// Number of free blocks available.
    pub fn freeCount(self: *const PagedKvCache) usize {
        return self.free_list.items.len;
    }

    /// Free all cache blocks and the free list.
    pub fn deinit(self: *PagedKvCache) void {
        if (self.keys_slab.len > 0) self.allocator.free(self.keys_slab);
        if (self.values_slab.len > 0) self.allocator.free(self.values_slab);
        self.allocator.free(self.blocks);
        self.free_list.deinit(self.allocator);
    }
};

// ── RadixAttention ────────────────────────────────────────────────
//
// Radix tree (prefix trie) for KV cache sharing across requests.
// Enables automatic longest-common-prefix detection, efficient prefix
// lookup, and LRU tracking (SGLang-style). Nodes record the block ids of the
// sequence that inserted them; the tree never allocates or frees blocks.
//
// Each node represents a prefix of token IDs.

/// Maximum children per radix tree node. Token IDs are hashed into buckets.
const radix_fanout = 256;
/// Linear probes past a token's home bucket before a lookup or insert gives
/// up. matchPrefix and insert's pre-allocation and attach probes must agree.
const radix_max_probes: u8 = 4;
/// Node slots one insert must have free before it starts walking. A radix
/// insert creates at most a split node plus a new child; the margin covers
/// the walk reaching a second split.
const radix_insert_reserve: usize = 4;
/// Hard cap on total RadixTree nodes: without a bound the tree would grow
/// with every distinct prompt prefix for the lifetime of the server. At the
/// cap an insert evicts the coldest leaf (`evictLru`) and proceeds, so the
/// bound costs the least recently used prefix rather than all future
/// caching. `error.RadixTreeFull` survives for the case where nothing is
/// evictable, and the caller then continues uncached.
const radix_max_nodes: usize = 4096;

/// Hash a token ID to a radix tree child bucket index.
/// Uses multiplicative hashing (Knuth's golden ratio constant) for uniform
/// distribution, avoiding clustering from sequential token IDs.
inline fn tokenBucket(token_id: u32) u8 {
    return @truncate((token_id *% 0x9E3779B1) >> 24);
}

/// A single node in the radix tree. Each node owns a span of token IDs
/// and references the physical blocks that hold those tokens' KV data.
const RadixNode = struct {
    /// Token IDs stored at this node (the "edge label").
    tokens: []u32,
    /// Physical block IDs holding KV data for these tokens.
    block_ids: []u32,
    /// Child nodes indexed by hash of next token ID.
    children: [radix_fanout]?*RadixNode,
    /// Number of non-null entries in `children`.
    child_count: u16 = 0,
    /// Last access timestamp for LRU eviction.
    last_access: i64 = 0,

    /// A node with no children. Only these are safe to evict: see `lruLeaf`.
    inline fn isLeaf(self: *const RadixNode) bool {
        return self.child_count == 0;
    }

    fn init(allocator: Allocator, tokens: []const u32, block_ids: []const u32) !*RadixNode {
        const node = try allocator.create(RadixNode);
        errdefer allocator.destroy(node);
        const duped_tokens = try allocator.dupe(u32, tokens);
        errdefer allocator.free(duped_tokens);
        const duped_blocks = try allocator.dupe(u32, block_ids);
        node.* = .{
            .tokens = duped_tokens,
            .block_ids = duped_blocks,
            .children = @splat(null),
            .child_count = 0,
        };
        return node;
    }

    fn deinit(self: *RadixNode, allocator: Allocator) void {
        for (&self.children) |*child| {
            if (child.*) |c| {
                c.deinit(allocator);
                child.* = null;
            }
        }
        self.child_count = 0;
        allocator.free(self.tokens);
        allocator.free(self.block_ids);
        allocator.destroy(self);
    }
};

/// Result of a radix tree prefix match: how many tokens matched and their block IDs.
pub const PrefixMatch = struct { matched: usize, blocks: []const u32 };

/// Radix tree for prefix-aware KV cache management.
/// Supports insert (cache a token sequence) and match (find longest cached prefix).
/// Bounded by `radix_max_nodes` live nodes; insert() returns error.RadixTreeFull
/// at the cap so long-lived servers cannot grow the tree without limit.
/// At the cap an insert evicts the least recently used leaf (`evictLru`)
/// rather than refusing, so a long-lived server keeps caching after warm-up.
/// Only leaves are evictable, and eviction happens before the insert walk
/// starts so no pointer into the tree is live while a node is freed.
///
/// Eviction is uniform across layers. A hybrid sliding-window model could
/// free more: the SWA layers' KV older than the window is dead while the
/// full-attention layers' is not, so those blocks are reclaimable without
/// dropping the prefix. That needs `block_ids` split by layer class, which
/// it is not today, and the model's per-layer window exposed here.
pub const RadixTree = struct {
    root: *RadixNode,
    allocator: Allocator,
    access_counter: i64 = 0,
    /// Live node count (root included), bounded by radix_max_nodes.
    node_count: usize = 1,
    /// xxHash fast-path cache: maps hash(tokens) → (matched_len, node pointer).
    /// Avoids full tree walk for repeated prefix queries (e.g., same system prompt).
    hash_cache: std.AutoHashMap(u64, HashCacheEntry),

    const HashCacheEntry = struct { matched: usize, node: *RadixNode, query_len: usize, verify_hash: u64 };
    const hash_cache_max_entries: usize = 64;
    /// Independent xxHash seed used as a second fingerprint so a primary-hash
    /// collision cannot return another query's prefix match.
    const hash_seed_primary: u64 = 0;
    const hash_seed_verify: u64 = 1;

    /// Create an empty radix tree with a root node.
    pub fn init(allocator: Allocator) !RadixTree {
        return .{
            .root = try RadixNode.init(allocator, &.{}, &.{}),
            .allocator = allocator,
            .hash_cache = std.AutoHashMap(u64, HashCacheEntry).init(allocator),
        };
    }

    /// Allocate a node against the tree's node budget. Returns
    /// error.RadixTreeFull once `radix_max_nodes` nodes are live.
    fn createNode(self: *RadixTree, tokens: []const u32, block_ids: []const u32) !*RadixNode {
        if (self.node_count >= radix_max_nodes) return error.RadixTreeFull;
        const node = try RadixNode.init(self.allocator, tokens, block_ids);
        self.node_count += 1;
        return node;
    }

    /// Destroy a successfully created node and release its budget slot.
    fn destroyNode(self: *RadixTree, node: *RadixNode) void {
        node.deinit(self.allocator);
        self.node_count -= 1;
    }

    /// Mark a node as recently accessed and advance the global counter.
    fn touchNode(self: *RadixTree, node: *RadixNode) void {
        node.last_access = self.access_counter;
        self.access_counter +%= 1;
    }

    /// Hash a token sequence using xxHash64 for prefix cache lookup.
    fn hashTokens(tokens: []const u32, seed: u64) u64 {
        return std.hash.XxHash64.hash(seed, std.mem.sliceAsBytes(tokens));
    }

    /// Drop one arbitrary hash-cache entry so new prefixes can enter once
    /// `hash_cache_max_entries` is reached (no LRU list; hash order is enough
    /// to keep the map from freezing on the first 64 queries).
    fn evictOneHashCacheEntry(self: *RadixTree) void {
        var it = self.hash_cache.iterator();
        const entry = it.next() orelse return;
        const key = entry.key_ptr.*;
        _ = self.hash_cache.remove(key);
    }

    /// Find the longest prefix of `tokens` that exists in the tree.
    /// Uses xxHash fast path for repeated queries (same system prompt).
    pub fn matchPrefix(self: *RadixTree, tokens: []const u32) PrefixMatch {
        // Fast path: check hash cache for exact prefix match
        var primary_hash: u64 = 0;
        var verify_hash: ?u64 = null;
        if (tokens.len > 0) {
            primary_hash = hashTokens(tokens, hash_seed_primary);
            if (self.hash_cache.get(primary_hash)) |entry| {
                // Length plus a second independent hash: a single xxHash64
                // collision of two same-length queries must not return the
                // other query's node / block IDs.
                if (entry.query_len == tokens.len and entry.matched <= tokens.len) {
                    const vh = hashTokens(tokens, hash_seed_verify);
                    verify_hash = vh;
                    if (entry.verify_hash == vh) {
                        self.touchNode(entry.node);
                        return .{ .matched = entry.matched, .blocks = entry.node.block_ids };
                    }
                }
            }
        }

        // Full tree walk
        var node = self.root;
        var pos: usize = 0;

        while (pos < tokens.len) {
            const ideal_bucket = tokenBucket(tokens[pos]);
            var child: ?*RadixNode = null;
            // Linear probe: check ideal bucket and a few neighbors
            // to find children displaced by collisions during insert.
            var probe_bucket = ideal_bucket;
            var probes: u8 = 0;
            while (probes < radix_max_probes) : (probes += 1) {
                if (node.children[probe_bucket]) |c| {
                    if (c.tokens.len <= tokens[pos..].len and
                        std.mem.eql(u32, tokens[pos..][0..c.tokens.len], c.tokens))
                    {
                        child = c;
                        break;
                    }
                }
                probe_bucket +%= 1;
            }
            if (child == null) break;

            pos += child.?.tokens.len;
            self.touchNode(child.?);
            node = child.?;
        }

        // Cache result for future lookups using already-computed hashes.
        if (pos > 0 and tokens.len > 0) {
            if (self.hash_cache.count() >= hash_cache_max_entries and self.hash_cache.get(primary_hash) == null) {
                self.evictOneHashCacheEntry();
            }
            self.hash_cache.put(primary_hash, .{
                .matched = pos,
                .node = node,
                .query_len = tokens.len,
                .verify_hash = verify_hash orelse hashTokens(tokens, hash_seed_verify),
            }) catch |err| {
                std.log.debug("prefix cache hash insert failed: {t}", .{err});
            };
        }

        return .{ .matched = pos, .blocks = node.block_ids };
    }

    /// Insert a token sequence with its associated block IDs into the tree.
    pub fn insert(self: *RadixTree, tokens: []const u32, block_ids: []const u32) !void {
        self.reserveNodes();
        self.invalidateHashCache();
        var node = self.root;
        var pos: usize = 0;

        while (pos < tokens.len) {
            const ideal_bucket = tokenBucket(tokens[pos]);

            // Linear probe to find a child whose edge starts with tokens[pos],
            // or the first free slot if no matching child exists.
            var found_child: ?*RadixNode = null;
            var child_bucket: u8 = ideal_bucket;
            var first_free_bucket: ?u8 = null;
            {
                var probe_bucket = ideal_bucket;
                var probes: u8 = 0;
                while (probes < radix_max_probes) : (probes += 1) {
                    if (node.children[probe_bucket]) |c| {
                        if (c.tokens[0] == tokens[pos]) {
                            found_child = c;
                            child_bucket = probe_bucket;
                            break;
                        }
                    } else {
                        if (first_free_bucket == null) first_free_bucket = probe_bucket;
                    }
                    probe_bucket +%= 1;
                }
            }

            if (found_child) |child| {
                // Check how many tokens match
                const remaining = tokens[pos..];
                const edge = child.tokens;
                var match_len: usize = 0;
                while (match_len < edge.len and match_len < remaining.len and
                    edge[match_len] == remaining[match_len]) : (match_len += 1)
                {}

                if (match_len == edge.len) {
                    // Full edge match, descend
                    pos += match_len;
                    node = child;
                } else {
                    // Partial match, split the edge.
                    // Pre-allocate all new memory before mutating the tree,
                    // so a failed allocation leaves the tree untouched.

                    const prefix_blocks = if (match_len <= child.block_ids.len)
                        child.block_ids[0..match_len]
                    else
                        child.block_ids;

                    // 1. Allocate intermediate node for the shared prefix
                    const mid = try self.createNode(edge[0..match_len], prefix_blocks);
                    errdefer self.destroyNode(mid);

                    // 2. Pre-allocate shortened suffix slices for existing child
                    const new_child_tokens = try self.allocator.dupe(u32, edge[match_len..]);
                    errdefer self.allocator.free(new_child_tokens);
                    const new_child_blocks = if (match_len < child.block_ids.len)
                        try self.allocator.dupe(u32, child.block_ids[match_len..])
                    else
                        try self.allocator.dupe(u32, &.{});
                    errdefer self.allocator.free(new_child_blocks);

                    // 3. Pre-allocate new leaf for remaining input tokens (if any)
                    pos += match_len;
                    const new_remaining = tokens[pos..];
                    var new_leaf: ?*RadixNode = null;
                    errdefer if (new_leaf) |nl| self.destroyNode(nl);
                    if (new_remaining.len > 0) {
                        const new_blocks = if (pos < block_ids.len) block_ids[pos..] else &[_]u32{};
                        const suffix_bucket = tokenBucket(new_child_tokens[0]);
                        const leaf_ideal = tokenBucket(new_remaining[0]);
                        // Linear probe for a free slot (max 4 probes to bound worst case)
                        var leaf_bucket = leaf_ideal;
                        var leaf_probes: u8 = 0;
                        while (leaf_probes < radix_max_probes) : (leaf_probes += 1) {
                            if (leaf_bucket != suffix_bucket and mid.children[leaf_bucket] == null) break;
                            leaf_bucket +%= 1;
                        }
                        if (leaf_probes < radix_max_probes) {
                            new_leaf = try self.createNode(new_remaining, new_blocks);
                        }
                    }

                    // === All allocations succeeded, now mutate (cannot fail) ===

                    self.touchNode(mid);

                    // Shorten existing child: swap in pre-allocated slices, free old
                    const old_tokens = child.tokens;
                    const old_blocks = child.block_ids;
                    child.tokens = new_child_tokens;
                    child.block_ids = new_child_blocks;
                    self.allocator.free(old_tokens);
                    self.allocator.free(old_blocks);

                    // Re-attach shortened child under intermediate node
                    const suffix_attach = tokenBucket(child.tokens[0]);
                    mid.children[suffix_attach] = child;
                    mid.child_count += 1;

                    // Attach new leaf if created
                    if (new_leaf) |nl| {
                        self.touchNode(nl);
                        const nl_bucket = tokenBucket(nl.tokens[0]);
                        // Use same probing to find the slot (mirrors the pre-allocation probe)
                        var attach_bucket = nl_bucket;
                        var attach_probes: u8 = 0;
                        while (attach_probes < radix_max_probes) : (attach_probes += 1) {
                            if (attach_bucket != suffix_attach and mid.children[attach_bucket] == null) break;
                            attach_bucket +%= 1;
                        }
                        if (attach_probes >= radix_max_probes) {
                            // Probe exhaustion, all slots occupied; free leaf to avoid
                            // overwriting an existing child or leaking memory.
                            self.destroyNode(nl);
                        } else {
                            mid.children[attach_bucket] = nl;
                            mid.child_count += 1;
                        }
                    }

                    // Replace original child with intermediate node in parent
                    node.children[child_bucket] = mid;
                    break;
                }
            } else {
                // No matching child, create one at first free slot
                const free_bucket = first_free_bucket orelse return error.RadixTreeFull;
                const remaining_tokens = tokens[pos..];
                const remaining_blocks = if (pos < block_ids.len) block_ids[pos..] else &[_]u32{};
                const new_child = try self.createNode(remaining_tokens, remaining_blocks);
                self.touchNode(new_child);
                node.children[free_bucket] = new_child;
                node.child_count += 1;
                break;
            }
        }
    }

    /// Invalidate hash cache (call after tree structure changes).
    pub fn invalidateHashCache(self: *RadixTree) void {
        self.hash_cache.clearRetainingCapacity();
    }

    /// Evict until one insert's worth of nodes fits, or nothing is left to
    /// evict.
    ///
    /// Runs before the insert walk starts, never during it: `evictLru` frees
    /// a node, and mid-walk that node can be the one the walk is standing on
    /// or an ancestor of it. Doing it up front means no pointer into the tree
    /// is live when anything is freed.
    fn reserveNodes(self: *RadixTree) void {
        var attempts: usize = 0;
        while (self.node_count + radix_insert_reserve > radix_max_nodes) : (attempts += 1) {
            // A tree of nothing but interior nodes has no evictable leaf;
            // stop rather than spin, and let createNode refuse.
            if (attempts >= radix_insert_reserve) break;
            if (!self.evictLru()) break;
        }
    }

    /// A leaf and the parent slot holding it.
    const LeafSlot = struct { parent: *RadixNode, bucket: u8, node: *RadixNode };

    /// Least recently used leaf, or null when the tree is just the root.
    ///
    /// Only leaves are evictable. An interior node's blocks hold the prefix
    /// every descendant continues from, so freeing one would leave the
    /// subtree naming blocks the pool has already handed to someone else.
    fn lruLeaf(self: *RadixTree) ?LeafSlot {
        var best: ?LeafSlot = null;
        var best_access: i64 = std.math.maxInt(i64);
        // Iterative DFS work stack, not recursion on untrusted token input.
        // Every node is pushed at most once, so the node bound sizes it.
        var stack: [radix_max_nodes]*RadixNode = undefined;
        stack[0] = self.root;
        var depth: usize = 1;
        while (depth > 0) {
            depth -= 1;
            const node = stack[depth];
            var remaining = node.child_count;
            if (remaining == 0) continue;
            for (&node.children, 0..) |*slot, bucket| {
                const child = slot.* orelse continue;
                remaining -= 1;
                if (child.isLeaf()) {
                    if (child.last_access < best_access) {
                        best_access = child.last_access;
                        best = .{ .parent = node, .bucket = @intCast(bucket), .node = child };
                    }
                } else {
                    std.debug.assert(depth < stack.len);
                    stack[depth] = child;
                    depth += 1;
                }
                if (remaining == 0) break;
            }
        }
        return best;
    }

    /// Drop the least recently used leaf. Returns false when nothing could be
    /// evicted.
    ///
    /// The tree is a prefix index and owns no blocks: the scheduler inserts
    /// the block ids of a live model cache, which the model frees itself, so
    /// eviction drops the node and never frees its `block_ids`.
    pub fn evictLru(self: *RadixTree) bool {
        const slot = self.lruLeaf() orelse return false;
        std.debug.assert(slot.parent.child_count > 0);
        slot.parent.children[slot.bucket] = null;
        slot.parent.child_count -= 1;
        self.destroyNode(slot.node);
        self.invalidateHashCache();
        return true;
    }

    /// Free the entire radix tree (all nodes and their token/block arrays).
    pub fn deinit(self: *RadixTree) void {
        self.hash_cache.deinit();
        self.root.deinit(self.allocator);
    }
};

// ── Tests ─────────────────────────────────────────────────────────

test "allocKvCache and freeKvCache" {
    const allocator = std.testing.allocator;
    const kv_bytes = 128 * 64 * 4; // 128 positions * 64 kv_dim * 4 bytes (f32)
    const cache = try allocKvCache(allocator, 4, kv_bytes);
    defer freeKvCache(allocator, cache);

    try std.testing.expectEqual(@as(usize, 4), cache.keys.len);
    try std.testing.expectEqual(@as(usize, 4), cache.values.len);
    try std.testing.expectEqual(@as(usize, kv_bytes), cache.keys[0].len);
}

test "PagedKvCache alloc and free blocks" {
    const allocator = std.testing.allocator;
    var paged = try PagedKvCache.init(allocator, 2, 64, 8, 16);
    defer paged.deinit();

    try std.testing.expectEqual(@as(usize, 8), paged.freeCount());

    const b0 = paged.allocBlock().?;
    const b1 = paged.allocBlock().?;
    try std.testing.expectEqual(@as(usize, 6), paged.freeCount());
    try std.testing.expect(b0 != b1);

    // Each block has block_size * kv_dim elements
    try std.testing.expectEqual(@as(usize, 16 * 64), paged.blocks[b0].keys.len);

    paged.freeBlock(b0);
    try std.testing.expectEqual(@as(usize, 7), paged.freeCount());
}

test "PagedKvCache exhaustion" {
    const allocator = std.testing.allocator;
    var paged = try PagedKvCache.init(allocator, 1, 32, 4, 8);
    defer paged.deinit();

    // Allocate all 4 blocks
    for (0..4) |_| {
        try std.testing.expect(paged.allocBlock() != null);
    }
    // Should be exhausted
    try std.testing.expectEqual(@as(?u32, null), paged.allocBlock());
    try std.testing.expectEqual(@as(usize, 0), paged.freeCount());
}

test "RadixTree insert and match" {
    const allocator = std.testing.allocator;
    var tree = try RadixTree.init(allocator);
    defer tree.deinit();

    // Insert a sequence [1, 2, 3] with block IDs [10, 11, 12]
    try tree.insert(&.{ 1, 2, 3 }, &.{ 10, 11, 12 });

    // Full prefix match, verify both count and block IDs
    const m1 = tree.matchPrefix(&.{ 1, 2, 3, 4, 5 });
    try std.testing.expectEqual(@as(usize, 3), m1.matched);
    try std.testing.expectEqual(@as(usize, 3), m1.blocks.len);
    try std.testing.expectEqual(@as(u32, 10), m1.blocks[0]);
    try std.testing.expectEqual(@as(u32, 11), m1.blocks[1]);
    try std.testing.expectEqual(@as(u32, 12), m1.blocks[2]);

    // Partial prefix match
    const m2 = tree.matchPrefix(&.{ 1, 2 });
    // Should match 0 since the edge is [1,2,3] and input is only [1,2]
    try std.testing.expectEqual(@as(usize, 0), m2.matched);

    // No match
    const m3 = tree.matchPrefix(&.{ 5, 6, 7 });
    try std.testing.expectEqual(@as(usize, 0), m3.matched);
    try std.testing.expectEqual(@as(usize, 0), m3.blocks.len);
}

test "RadixTree empty match" {
    const allocator = std.testing.allocator;
    var tree = try RadixTree.init(allocator);
    defer tree.deinit();

    const m = tree.matchPrefix(&.{ 1, 2, 3 });
    try std.testing.expectEqual(@as(usize, 0), m.matched);
}

test "RadixTree node count tracks inserts and splits" {
    const allocator = std.testing.allocator;
    var tree = try RadixTree.init(allocator);
    defer tree.deinit();

    // Root only
    try std.testing.expectEqual(@as(usize, 1), tree.node_count);

    // One insert: one leaf under root
    try tree.insert(&.{ 1, 2, 3 }, &.{ 7, 7 });
    try std.testing.expectEqual(@as(usize, 2), tree.node_count);

    // Disjoint insert: second leaf under root
    try tree.insert(&.{ 9, 9 }, &.{ 8, 8 });
    try std.testing.expectEqual(@as(usize, 3), tree.node_count);

    // Branching insert forces an edge split: mid + leaf (child stays)
    try tree.insert(&.{ 1, 2, 4 }, &.{});
    try std.testing.expectEqual(@as(usize, 5), tree.node_count);
}

test "RadixTree insert is bounded by radix_max_nodes" {
    const allocator = std.testing.allocator;
    var tree = try RadixTree.init(allocator);
    defer tree.deinit();

    // Grow one chain along a single root branch: every successful insert
    // appends exactly one node, so the cap is reached without exhausting
    // root's fanout slots.
    //
    // Reaching the cap no longer ends caching. It used to return
    // RadixTreeFull from then on, so a long-lived server stopped caching
    // after warm-up and missed on every prefix however hot. Inserts now
    // evict the least recently used leaf and keep going; the invariant that
    // survives is the node bound, not the refusal.
    var len: usize = 1;
    while (len <= radix_max_nodes + 64) : (len += 1) {
        const tokens = try allocator.alloc(u32, len);
        defer allocator.free(tokens);
        for (tokens, 0..) |*t, i| t.* = @intCast(i);
        try tree.insert(tokens, &.{});
        try std.testing.expect(tree.node_count <= radix_max_nodes);
    }
    // Well past the old cap and still serving.
    try std.testing.expect(tree.node_count > 0);
    try std.testing.expectEqual(@as(usize, 1), tree.matchPrefix(&.{0}).matched);
    try tree.insert(&.{ @intCast(radix_max_nodes * 3), 42 }, &.{});
    try std.testing.expect(tree.node_count <= radix_max_nodes);
}

test "RadixTree evicts the least recently used leaf" {
    const allocator = std.testing.allocator;
    var tree = try RadixTree.init(allocator);
    defer tree.deinit();

    try tree.insert(&.{ 1, 2 }, &.{});
    try tree.insert(&.{ 3, 4 }, &.{});
    try tree.insert(&.{ 5, 6 }, &.{});
    try std.testing.expectEqual(@as(usize, 4), tree.node_count);

    // Touch the first two so the third is coldest. matchPrefix updates
    // last_access, which is what eviction orders on.
    _ = tree.matchPrefix(&.{ 1, 2 });
    _ = tree.matchPrefix(&.{ 3, 4 });

    try std.testing.expect(tree.evictLru());
    try std.testing.expectEqual(@as(usize, 3), tree.node_count);
    // The cold branch is gone, the touched ones remain.
    try std.testing.expectEqual(@as(usize, 0), tree.matchPrefix(&.{ 5, 6 }).matched);
    try std.testing.expectEqual(@as(usize, 2), tree.matchPrefix(&.{ 1, 2 }).matched);
    try std.testing.expectEqual(@as(usize, 2), tree.matchPrefix(&.{ 3, 4 }).matched);
}

test "RadixTree eviction finds the coldest leaf past 64 pending interior nodes" {
    const allocator = std.testing.allocator;
    var tree = try RadixTree.init(allocator);
    defer tree.deinit();

    // 100 interior children of the root, each in its own bucket, each with
    // one leaf. The walk pushes interior nodes in bucket order.
    const n_branches = 100;
    var firsts: [n_branches]u32 = undefined;
    var used: [radix_fanout]bool = @splat(false);
    var n: usize = 0;
    var t: u32 = 1;
    while (n < n_branches) : (t += 1) {
        if (used[tokenBucket(t)]) continue;
        used[tokenBucket(t)] = true;
        firsts[n] = t;
        n += 1;
    }
    var coldest = firsts[0];
    for (firsts) |f| {
        if (tokenBucket(f) > tokenBucket(coldest)) coldest = f;
        try tree.insert(&.{ f, 1 }, &.{});
        try tree.insert(&.{ f, 1, 2 }, &.{});
    }
    // Touch every leaf except the one in the highest bucket, the last
    // interior node the walk reaches.
    for (firsts) |f| if (f != coldest) {
        _ = tree.matchPrefix(&.{ f, 1, 2 });
    };

    try std.testing.expect(tree.evictLru());
    try std.testing.expectEqual(@as(usize, 2), tree.matchPrefix(&.{ coldest, 1, 2 }).matched);
}

test "RadixTree eviction leaves the blocks with their owner" {
    const allocator = std.testing.allocator;
    var paged = try PagedKvCache.init(allocator, 2, 64, 8, 16);
    defer paged.deinit();
    var tree = try RadixTree.init(allocator);
    defer tree.deinit();

    const b0 = paged.allocBlock() orelse return error.TestUnexpectedResult;
    const b1 = paged.allocBlock() orelse return error.TestUnexpectedResult;
    const before = paged.freeCount();
    try tree.insert(&.{ 7, 8 }, &.{ b0, b1 });

    // The blocks still belong to the sequence that inserted them; freeing
    // them here would hand a live sequence's KV to the next allocation.
    try std.testing.expect(tree.evictLru());
    try std.testing.expectEqual(before, paged.freeCount());
    try std.testing.expectEqual(@as(u16, 1), paged.blocks[b0].ref_count);
    paged.freeBlock(b0);
    paged.freeBlock(b1);
}

test "RadixTree eviction never frees a node with children" {
    // An interior node's blocks are the prefix every descendant continues
    // from. Freeing one would leave the subtree naming blocks the pool has
    // handed to someone else.
    const allocator = std.testing.allocator;
    var tree = try RadixTree.init(allocator);
    defer tree.deinit();

    // One chain: root -> A -> B. Only B is a leaf.
    try tree.insert(&.{ 1, 2 }, &.{});
    try tree.insert(&.{ 1, 2, 3, 4 }, &.{});
    const before = tree.node_count;
    try std.testing.expect(before >= 2);

    try std.testing.expect(tree.evictLru());
    try std.testing.expectEqual(before - 1, tree.node_count);
    // The interior prefix survives; only the deeper leaf went.
    try std.testing.expectEqual(@as(usize, 2), tree.matchPrefix(&.{ 1, 2 }).matched);
}

test "RadixTree eviction reports when nothing can be evicted" {
    const allocator = std.testing.allocator;
    var tree = try RadixTree.init(allocator);
    defer tree.deinit();
    // Root alone has no evictable leaf, and the root itself is never a
    // candidate: evicting it would leave the tree without a walk origin.
    try std.testing.expect(!tree.evictLru());
    try std.testing.expectEqual(@as(usize, 1), tree.node_count);
}

test "tokenBucket distributes different IDs to different buckets" {
    // Sequential token IDs should not all map to the same bucket
    // (multiplicative hashing avoids clustering)
    var buckets_seen: [256]bool = @splat(false);
    var unique: usize = 0;
    for (0..256) |i| {
        const b = tokenBucket(@intCast(i));
        if (!buckets_seen[b]) {
            buckets_seen[b] = true;
            unique += 1;
        }
    }
    // At least 200 of 256 sequential IDs should map to distinct buckets
    try std.testing.expect(unique >= 200);
}

test "tokenBucket pins the multiplicative hash" {
    // Exact values, so a changed multiplier or shift fails here instead of
    // silently reshuffling every radix tree's fanout.
    try std.testing.expectEqual(@as(u8, 0), tokenBucket(0));
    try std.testing.expectEqual(@as(u8, 158), tokenBucket(1));
    try std.testing.expectEqual(@as(u8, 245), tokenBucket(42));
    try std.testing.expectEqual(@as(u8, 97), tokenBucket(0xFFFFFFFF));

    // High-bit-only IDs still spread: a non-wrapping multiply would map them
    // onto a narrow slice of the fanout.
    try std.testing.expectEqual(@as(u8, 55), tokenBucket(256));
    try std.testing.expectEqual(@as(u8, 128), tokenBucket(0x8000_0000));
}

test "PagedKvView initView and pointer access" {
    const allocator = std.testing.allocator;
    var paged = try PagedKvCache.init(allocator, 1, 4, 4, 8);
    defer paged.deinit();

    // Allocate 2 blocks and set up a block table
    const b0 = paged.allocBlock().?;
    const b1 = paged.allocBlock().?;

    var block_table = [_]u32{ b0, b1 };
    const view = PagedKvView.initView(&block_table, paged.blocks, 8, 4, 12);

    // block_size=8 is power of 2, so bit-shift path is used
    try std.testing.expectEqual(@as(u16, 8), view.block_size);
    try std.testing.expectEqual(@as(u16, 7), view.block_mask);
    try std.testing.expectEqual(@as(usize, 4), view.kv_dim);
    try std.testing.expectEqual(@as(usize, 12), view.seq_len);

    // Write data to block 0 position 3 and verify round-trip
    const key_ptr = view.keyPtrMut(3);
    key_ptr[0] = 42.0;
    key_ptr[1] = 43.0;
    const read_ptr = view.keyPtr(3);
    try std.testing.expectEqual(@as(f32, 42.0), read_ptr[0]);
    try std.testing.expectEqual(@as(f32, 43.0), read_ptr[1]);

    // Write to block 1 position 9 (position 9 => block_idx=1, pos_in_block=1)
    const val_ptr = view.valuePtrMut(9);
    val_ptr[0] = 99.0;
    const val_read = view.valuePtr(9);
    try std.testing.expectEqual(@as(f32, 99.0), val_read[0]);
}

test "PagedKvView non-power-of-two block size" {
    const allocator = std.testing.allocator;
    // block_size=12 is not power of 2, so division path is used
    var paged = try PagedKvCache.init(allocator, 1, 4, 4, 12);
    defer paged.deinit();

    const b0 = paged.allocBlock().?;
    const b1 = paged.allocBlock().?;

    var block_table = [_]u32{ b0, b1 };
    const view = PagedKvView.initView(&block_table, paged.blocks, 12, 4, 20);

    // Non-power-of-2: mask should be 0 (use division path)
    try std.testing.expectEqual(@as(u16, 0), view.block_mask);

    // Position 11 => block 0, pos 11
    const k11 = view.keyPtrMut(11);
    k11[0] = 11.0;
    try std.testing.expectEqual(@as(f32, 11.0), view.keyPtr(11)[0]);

    // Position 12 => block 1, pos 0
    const k12 = view.keyPtrMut(12);
    k12[0] = 12.0;
    try std.testing.expectEqual(@as(f32, 12.0), view.keyPtr(12)[0]);
}

test "PagedKvCache freeBlock and reallocation" {
    const allocator = std.testing.allocator;
    var paged = try PagedKvCache.init(allocator, 1, 32, 4, 8);
    defer paged.deinit();

    // Allocate all 4 blocks
    var ids: [4]u32 = undefined;
    for (0..4) |i| ids[i] = paged.allocBlock().?;

    // Exhausted
    try std.testing.expectEqual(@as(?u32, null), paged.allocBlock());

    // Free block 1 and 3
    paged.freeBlock(ids[1]);
    paged.freeBlock(ids[3]);
    try std.testing.expectEqual(@as(usize, 2), paged.freeCount());

    // Reallocate, should get back the freed blocks
    const r0 = paged.allocBlock().?;
    const r1 = paged.allocBlock().?;
    try std.testing.expect(r0 == ids[1] or r0 == ids[3]);
    try std.testing.expect(r1 == ids[1] or r1 == ids[3]);
    try std.testing.expect(r0 != r1);

    // Exhausted again
    try std.testing.expectEqual(@as(?u32, null), paged.allocBlock());
}

test "PagedKvCache block used field reset on free" {
    const allocator = std.testing.allocator;
    var paged = try PagedKvCache.init(allocator, 1, 32, 4, 8);
    defer paged.deinit();

    const b0 = paged.allocBlock().?;
    // Simulate usage: mark block as partially filled with ref_count > 1
    paged.blocks[b0].used = 5;
    paged.blocks[b0].ref_count = 3;

    paged.freeBlock(b0);

    // After free, used and ref_count are cleared: ref_count == 0 is the shared
    // "block is free" marker TieredKvCache uses for its own double-free guard.
    try std.testing.expectEqual(@as(u16, 0), paged.blocks[b0].used);
    try std.testing.expectEqual(@as(u16, 0), paged.blocks[b0].ref_count);
    try std.testing.expectEqual(@as(usize, 4), paged.freeCount());
}

test "RadixTree insert and overwrite" {
    const allocator = std.testing.allocator;
    var tree = try RadixTree.init(allocator);
    defer tree.deinit();

    // Insert same prefix twice, second should update
    try tree.insert(&.{ 1, 2, 3 }, &.{ 10, 11, 12 });
    try tree.insert(&.{ 1, 2, 3, 4, 5 }, &.{ 10, 11, 12, 13, 14 });

    // Longer sequence should match fully
    const m1 = tree.matchPrefix(&.{ 1, 2, 3, 4, 5 });
    try std.testing.expectEqual(@as(usize, 5), m1.matched);

    // Original prefix should still match
    const m2 = tree.matchPrefix(&.{ 1, 2, 3 });
    try std.testing.expectEqual(@as(usize, 3), m2.matched);
}

test "RadixTree hash cache invalidation" {
    const allocator = std.testing.allocator;
    var tree = try RadixTree.init(allocator);
    defer tree.deinit();

    try tree.insert(&.{ 10, 20, 30 }, &.{ 1, 2, 3 });

    // First match populates hash cache
    const m1 = tree.matchPrefix(&.{ 10, 20, 30 });
    try std.testing.expectEqual(@as(usize, 3), m1.matched);

    // Second match should use hash cache (same result)
    const m2 = tree.matchPrefix(&.{ 10, 20, 30 });
    try std.testing.expectEqual(@as(usize, 3), m2.matched);

    // Insert invalidates cache
    try tree.insert(&.{ 10, 20, 30, 40 }, &.{ 1, 2, 3, 4 });

    // Now should match longer prefix
    const m3 = tree.matchPrefix(&.{ 10, 20, 30, 40 });
    try std.testing.expectEqual(@as(usize, 4), m3.matched);
}

test "RadixTree edge splitting" {
    const allocator = std.testing.allocator;
    var tree = try RadixTree.init(allocator);
    defer tree.deinit();

    // Insert [1, 2, 3] then [1, 2, 4], should split at position 2
    try tree.insert(&.{ 1, 2, 3 }, &.{ 10, 11, 12 });
    try tree.insert(&.{ 1, 2, 4 }, &.{ 10, 11, 14 });

    // Both should match their full sequences with correct block IDs
    const m1 = tree.matchPrefix(&.{ 1, 2, 3 });
    try std.testing.expectEqual(@as(usize, 3), m1.matched);
    try std.testing.expectEqual(@as(u32, 12), m1.blocks[m1.blocks.len - 1]);

    const m2 = tree.matchPrefix(&.{ 1, 2, 4 });
    try std.testing.expectEqual(@as(usize, 3), m2.matched);
    try std.testing.expectEqual(@as(u32, 14), m2.blocks[m2.blocks.len - 1]);

    // Shared prefix [1, 2] should match for novel continuations
    const m3 = tree.matchPrefix(&.{ 1, 2, 5 });
    try std.testing.expectEqual(@as(usize, 2), m3.matched);

    // Unrelated sequence: no match
    const m4 = tree.matchPrefix(&.{ 9, 8, 7 });
    try std.testing.expectEqual(@as(usize, 0), m4.matched);
}

test "PagedKvView position mapping" {
    // Verify blockIdx and posInBlock for power-of-2 block size
    const allocator = std.testing.allocator;
    var paged = try PagedKvCache.init(allocator, 1, 4, 4, 16);
    defer paged.deinit();

    const b0 = paged.allocBlock().?;
    const b1 = paged.allocBlock().?;
    var block_table = [_]u32{ b0, b1 };
    const view = PagedKvView.initView(&block_table, paged.blocks, 16, 4, 20);

    // Position 0 should map to block 0, offset 0
    const k0 = view.keyPtrMut(0);
    k0[0] = 1.0;
    try std.testing.expectEqual(@as(f32, 1.0), view.keyPtr(0)[0]);

    // Position 15 should map to block 0, offset 15
    const k15 = view.keyPtrMut(15);
    k15[0] = 15.0;
    try std.testing.expectEqual(@as(f32, 15.0), view.keyPtr(15)[0]);

    // Position 16 should map to block 1, offset 0
    const k16 = view.keyPtrMut(16);
    k16[0] = 16.0;
    try std.testing.expectEqual(@as(f32, 16.0), view.keyPtr(16)[0]);
}

test "allocKvCache zero layers" {
    const allocator = std.testing.allocator;
    const cache = try allocKvCache(allocator, 0, 128);
    defer freeKvCache(allocator, cache);
    try std.testing.expectEqual(@as(usize, 0), cache.keys.len);
    try std.testing.expectEqual(@as(usize, 0), cache.values.len);
}

test "fuzz: all manager functions" {
    try std.testing.fuzz({}, struct {
        fn f(_: void, smith: *std.testing.Smith) !void {
            const allocator = std.testing.allocator;

            // ── Pub type existence: KvCache, CacheBlock, SeqBlockTable, PrefixMatch ──
            comptime {
                _ = KvCache;
                _ = CacheBlock;
                _ = SeqBlockTable;
                _ = PrefixMatch;
            }

            // ── allocKvCache / freeKvCache ──
            const n_layers = @as(usize, smith.valueWithHash(u2, 0)) + 1; // 1..4
            const bytes_per = @as(usize, smith.valueWithHash(u4, 1)) * 16 + 16; // 16..256
            const cache = allocKvCache(allocator, n_layers, bytes_per) catch return;
            defer freeKvCache(allocator, cache);
            try std.testing.expectEqual(n_layers, cache.keys.len);
            try std.testing.expectEqual(n_layers, cache.values.len);

            // ── PagedKvCache: init, allocBlock, freeBlock, freeCount, deinit ──
            const kv_dim: usize = @as(usize, smith.valueWithHash(u3, 2)) + 1; // 1..8
            const num_blocks: usize = @as(usize, smith.valueWithHash(u3, 3)) + 2; // 2..9
            const block_size: u16 = @as(u16, smith.valueWithHash(u3, 4)) + 1; // 1..8
            var paged = PagedKvCache.init(allocator, 1, kv_dim, num_blocks, block_size) catch return;
            defer paged.deinit();

            try std.testing.expectEqual(num_blocks, paged.freeCount());

            // Allocate some blocks
            const alloc_count = @as(usize, smith.valueWithHash(u2, 5)) + 1; // 1..4
            const safe_count = @min(alloc_count, num_blocks);
            var allocated: [4]u32 = undefined;
            for (0..safe_count) |i| {
                allocated[i] = paged.allocBlock() orelse break;
            }
            try std.testing.expect(paged.freeCount() <= num_blocks);

            // Free first block if we allocated any
            if (safe_count > 0) {
                paged.freeBlock(allocated[0]);
                try std.testing.expect(paged.freeCount() >= 1);
            }

            // ── PagedKvView: initView, keyPtr, valuePtr, keyPtrMut, valuePtrMut ──
            // Need at least 1 block allocated for view
            var paged2 = PagedKvCache.init(allocator, 1, 4, 4, 8) catch return;
            defer paged2.deinit();
            const b0 = paged2.allocBlock().?;
            const b1 = paged2.allocBlock().?;
            var block_table = [_]u32{ b0, b1 };
            const view = PagedKvView.initView(&block_table, paged2.blocks, 8, 4, 12);

            // Random position within bounds
            const pos = @as(usize, smith.valueWithHash(u3, 6)) % 12;

            // keyPtrMut / keyPtr round-trip
            const kw = view.keyPtrMut(pos);
            const val = smith.valueWithHash(f32, 7);
            if (std.math.isFinite(val)) {
                kw[0] = val;
                try std.testing.expectEqual(val, view.keyPtr(pos)[0]);
            }

            // valuePtrMut / valuePtr round-trip
            const vw = view.valuePtrMut(pos);
            const val2 = smith.valueWithHash(f32, 8);
            if (std.math.isFinite(val2)) {
                vw[0] = val2;
                try std.testing.expectEqual(val2, view.valuePtr(pos)[0]);
            }

            // ── RadixTree: init, insert, matchPrefix, invalidateHashCache, deinit ──
            var tree = RadixTree.init(allocator) catch return;
            defer tree.deinit();

            // Build random token sequence (1..8 tokens)
            var tok_buf: [8]u32 = undefined;
            var blk_buf: [8]u32 = undefined;
            const tok_len = @as(usize, smith.valueWithHash(u3, 9)) + 1;
            for (0..tok_len) |i| {
                tok_buf[i] = smith.valueWithHash(u32, @intCast(10 + i));
                blk_buf[i] = smith.valueWithHash(u32, @intCast(20 + i));
            }
            const tokens = tok_buf[0..tok_len];
            const blocks = blk_buf[0..tok_len];

            tree.insert(tokens, blocks) catch return;

            const m = tree.matchPrefix(tokens);
            try std.testing.expect(m.matched > 0);

            // Empty match
            const m0 = tree.matchPrefix(&.{});
            try std.testing.expectEqual(@as(usize, 0), m0.matched);

            // invalidateHashCache
            tree.invalidateHashCache();

            // After invalidation, match still works (just no cache hit)
            const m2 = tree.matchPrefix(tokens);
            try std.testing.expect(m2.matched > 0);
        }
    }.f, .{});
}

test "RadixTree multiple disjoint sequences" {
    const allocator = std.testing.allocator;
    var tree = try RadixTree.init(allocator);
    defer tree.deinit();

    try tree.insert(&.{ 1, 2, 3 }, &.{ 10, 11, 12 });
    try tree.insert(&.{ 100, 200, 300 }, &.{ 20, 21, 22 });

    const m1 = tree.matchPrefix(&.{ 1, 2, 3 });
    try std.testing.expectEqual(@as(usize, 3), m1.matched);

    const m2 = tree.matchPrefix(&.{ 100, 200, 300 });
    try std.testing.expectEqual(@as(usize, 3), m2.matched);

    // Neither should interfere with the other
    const m3 = tree.matchPrefix(&.{ 1, 200, 300 });
    try std.testing.expectEqual(@as(usize, 0), m3.matched);
}

test "RadixTree hash cache verify hash rejects a planted collision" {
    const allocator = std.testing.allocator;
    var tree = try RadixTree.init(allocator);
    defer tree.deinit();

    try tree.insert(&.{ 1, 2, 3 }, &.{ 10, 11, 12 });
    const genuine = [_]u32{ 1, 2, 3 };
    const m1 = tree.matchPrefix(&genuine);
    try std.testing.expectEqual(@as(usize, 3), m1.matched);

    const h = RadixTree.hashTokens(&genuine, RadixTree.hash_seed_primary);
    // Same primary hash key, same length, wrong verify fingerprint: the
    // fast path must miss and the tree walk must not return the planted node.
    const planted_verify: u64 = 0xdead_beef_dead_beef;
    try tree.hash_cache.put(h, .{
        .matched = 3,
        .node = tree.root,
        .query_len = genuine.len,
        .verify_hash = planted_verify,
    });

    const m2 = tree.matchPrefix(&genuine);
    try std.testing.expectEqual(@as(usize, 3), m2.matched);
    try std.testing.expectEqual(@as(u32, 12), m2.blocks[m2.blocks.len - 1]);
}

test "RadixTree hash cache evicts when full so new prefixes can enter" {
    const allocator = std.testing.allocator;
    var tree = try RadixTree.init(allocator);
    defer tree.deinit();

    var i: u32 = 1;
    while (i <= RadixTree.hash_cache_max_entries + 8) : (i += 1) {
        const tokens = [_]u32{ i, i + 1 };
        const blocks = [_]u32{ i * 10, i * 10 + 1 };
        try tree.insert(&tokens, &blocks);
        const m = tree.matchPrefix(&tokens);
        try std.testing.expectEqual(@as(usize, 2), m.matched);
    }
    try std.testing.expect(tree.hash_cache.count() <= RadixTree.hash_cache_max_entries);
}

test "freeBlock double-free guard" {
    const allocator = std.testing.allocator;
    var paged = try PagedKvCache.init(allocator, 1, 4, 4, 16);
    defer paged.deinit();

    const b0 = paged.allocBlock().?;
    paged.freeBlock(b0);
    // Second free should be caught by the debug guard and not crash.
    paged.freeBlock(b0);
    // Free list should have 4 blocks (3 original free + 1 freed), not 5.
    try std.testing.expectEqual(@as(usize, 4), paged.freeCount());
}
