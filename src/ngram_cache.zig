//! Ngram cache for Qwen4-Exp PLE (N-gram lookup embedding).
//! Mirrors src/expert_cache.zig but for the PLE ngram table.
//! 20M ngrams × 2560 hidden ≈ 51B, 128 shards (~400MB each). Demand-paged
//! the same way as ExpertCache, with madvise(WILLNEED) prefetch. Keep this
//! module standalone so it doesn't pollute ExpertCache's MoE semantics: the
//! ngram working set is tiny (a few shards per sequence) vs MoE's per-layer
//! routing.
//!
//! Not wired into `src/main.zig` yet: `--ssd-streaming` builds an ExpertCache
//! for MoE experts only, so the PLE ngram path currently has no page source.

const std = @import("std");
const Allocator = std.mem.Allocator;
const backend_mod = @import("backend/backend.zig");

/// LRU cache for PLE ngram shards (mirrors ExpertCache but 1-D by shard).
pub const NgramCache = struct {
    /// Upper bound on cache slots; `init` clamps the requested count to it.
    pub const max_cache_shards: usize = 128;

    n_shards: u32,
    n_slots: u32,
    slots: []Slot,
    lookup: []?u32,
    access_counter: u64 = 0,
    hits: u64 = 0,
    misses: u64 = 0,
    first_unoccupied: u32 = 0,

    const Slot = struct {
        shard_id: u32 = 0,
        last_access: u64 = 0,
        occupied: bool = false,
    };

    /// Allocates the slot table (at most `max_cache_shards`) and a shard lookup of `n_shards`. Caller owns; free with `deinit`. Errors with ZeroCacheSlots or OutOfMemory.
    pub fn init(allocator: Allocator, n_shards: u32, n_cache_slots: u32) !NgramCache {
        const n_slots = @min(n_cache_slots, @as(u32, @intCast(max_cache_shards)));
        if (n_slots == 0) return error.ZeroCacheSlots;
        const slots = try allocator.alloc(Slot, n_slots);
        errdefer allocator.free(slots);
        @memset(slots, Slot{});
        const lookup = try allocator.alloc(?u32, n_shards);
        @memset(lookup, null);
        return .{ .n_shards = n_shards, .n_slots = n_slots, .slots = slots, .lookup = lookup };
    }

    /// Frees the slot and lookup tables.
    pub fn deinit(self: *NgramCache, allocator: Allocator) void {
        allocator.free(self.slots);
        allocator.free(self.lookup);
        self.slots = &.{};
        self.lookup = &.{};
    }

    pub inline fn touch(self: *NgramCache, shard_id: u32) bool {
        if (shard_id >= self.n_shards) return false;
        if (self.lookup[shard_id]) |slot_idx| {
            std.debug.assert(slot_idx < self.n_slots);
            self.tick();
            self.slots[slot_idx].last_access = self.access_counter;
            self.hits += 1;
            return true;
        }
        self.misses += 1;
        return false;
    }

    /// Advance the LRU clock, re-stamping on wrap so ordering stays monotonic.
    inline fn tick(self: *NgramCache) void {
        self.access_counter = self.access_counter +% 1;
        if (self.access_counter == 0) {
            for (self.slots, 0..) |*slot, i| {
                if (slot.occupied) slot.last_access = @as(u64, @intCast(i)) + 1;
            }
            self.access_counter = @as(u64, @intCast(self.n_slots));
        }
    }

    /// Marks `shard_id` resident and returns its slot, evicting the least recently used shard when full. Returns maxInt(u32) for an out-of-range shard.
    pub fn admit(self: *NgramCache, shard_id: u32) u32 {
        if (shard_id >= self.n_shards) return std.math.maxInt(u32);
        if (self.lookup[shard_id]) |slot_idx| {
            std.debug.assert(slot_idx < self.n_slots);
            self.tick();
            self.slots[slot_idx].last_access = self.access_counter;
            return slot_idx;
        }
        var target: u32 = 0;
        var found_free = false;
        if (self.first_unoccupied < self.n_slots) {
            target = self.first_unoccupied;
            self.first_unoccupied += 1;
            found_free = true;
        } else {
            var min_access: u64 = std.math.maxInt(u64);
            for (self.slots, 0..) |slot, i| {
                if (!slot.occupied) {
                    target = @intCast(i);
                    found_free = true;
                    break;
                }
                if (slot.last_access < min_access) {
                    min_access = slot.last_access;
                    target = @intCast(i);
                }
            }
        }
        if (!found_free and self.slots[target].occupied) {
            const old = self.slots[target];
            std.debug.assert(old.shard_id < self.n_shards);
            self.lookup[old.shard_id] = null;
        }
        self.tick();
        self.slots[target] = .{ .shard_id = shard_id, .last_access = self.access_counter, .occupied = true };
        self.lookup[shard_id] = target;
        return target;
    }

    /// Demand-page a shard via madvise(WILLNEED) on its mapped region.
    pub fn prefetch(self: *NgramCache, shard_id: u32, base_ptr: [*]const u8, shard_bytes: usize) void {
        if (shard_id >= self.n_shards) return;
        _ = self.admit(shard_id);
        if (shard_bytes == 0) return;
        // @as(u64, shard_id) * shard_bytes must fit the mapped region; the
        // usize product below is only checked by @mulWithOverflow, so the
        // explicit overflow check keeps a truncated offset from prefaulting
        // the wrong bytes on 32-bit targets where it could wrap.
        const offset = std.math.mul(usize, @as(usize, shard_id), shard_bytes) catch return;
        backend_mod.hostPrefault(base_ptr + offset, shard_bytes);
    }

    /// Logs slot count, hits, misses and hit rate.
    pub fn reportStats(self: *const NgramCache) void {
        const total = self.hits + self.misses;
        const hit_rate: f32 = if (total > 0) @as(f32, @floatFromInt(self.hits)) / @as(f32, @floatFromInt(total)) else 0;
        std.log.info("ngram cache: {d} slots, {d} hits, {d} misses, hit_rate={d:.1}%", .{ self.n_slots, self.hits, self.misses, hit_rate * 100 });
    }
};

test "NgramCache basic" {
    const a = std.testing.allocator;
    var c = try NgramCache.init(a, 128, 4);
    defer c.deinit(a);
    try std.testing.expect(!c.touch(5));
    _ = c.admit(5);
    try std.testing.expect(c.touch(5));
}

test "NgramCache LRU" {
    const a = std.testing.allocator;
    var c = try NgramCache.init(a, 8, 2);
    defer c.deinit(a);
    _ = c.admit(0);
    _ = c.admit(1);
    _ = c.touch(0);
    _ = c.admit(2); // evicts 1
    try std.testing.expect(c.touch(0));
    try std.testing.expect(!c.touch(1));
    try std.testing.expect(c.touch(2));
}

test "NgramCache init frees slots when lookup allocation fails" {
    const initAndDeinit = struct {
        fn f(allocator: std.mem.Allocator) !void {
            var cache = try NgramCache.init(allocator, 8, 2);
            cache.deinit(allocator);
        }
    }.f;
    try std.testing.checkAllAllocationFailures(std.testing.allocator, initAndDeinit, .{});
}

test "NgramCache rejects zero slots and out-of-range shards" {
    const a = std.testing.allocator;
    // Zero slots must fail closed, not build a cache that can hold nothing.
    try std.testing.expectError(error.ZeroCacheSlots, NgramCache.init(a, 8, 0));

    var c = try NgramCache.init(a, 8, 2);
    defer c.deinit(a);
    // Out-of-range shards are rejected by both entry points, and neither
    // may perturb hit/miss accounting or occupy a slot.
    try std.testing.expect(!c.touch(8));
    try std.testing.expectEqual(std.math.maxInt(u32), c.admit(8));
    try std.testing.expectEqual(@as(u64, 0), c.hits);
    try std.testing.expectEqual(@as(u64, 0), c.misses);
    try std.testing.expect(c.slots[0].occupied == false);
}

test "NgramCache re-admit refreshes LRU position" {
    const a = std.testing.allocator;
    var c = try NgramCache.init(a, 8, 2);
    defer c.deinit(a);
    _ = c.admit(0);
    _ = c.admit(1);
    // Re-admitting 0 refreshes it; the next admit must evict 1, not 0.
    _ = c.admit(0);
    _ = c.admit(2);
    try std.testing.expect(c.touch(0));
    try std.testing.expect(!c.touch(1));
    try std.testing.expect(c.touch(2));
}
