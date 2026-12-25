//! Block table allocator for PagedAttention.
//! Manages per-request SeqBlockTable allocation and block append operations.
//! Provides both `BlockAllocator` (backed by `PagedKvCache`) and
//! `TieredBlockAllocator` (backed by `TieredKvCache`) for tiered storage.

const std = @import("std");
const Allocator = std.mem.Allocator;
const kvcache = @import("manager.zig");
const PagedKvCache = kvcache.PagedKvCache;
const SeqBlockTable = @import("view.zig").SeqBlockTable;
const TieredKvCache = @import("tiered.zig").TieredKvCache;

/// Shared helper: allocate a new SeqBlockTable with empty block tables for all layers.
fn allocateSeqTableImpl(allocator: Allocator, n_layers: usize) !SeqBlockTable {
    const block_table = try allocator.alloc([]u32, n_layers);
    @memset(block_table, &[_]u32{});
    return .{ .block_table = block_table, .seq_len = 0 };
}

/// Errors from appending a block to every layer of a sequence table.
pub const AppendError = error{ OutOfBlocks, OutOfMemory };

/// Errors from appending a tiered block: `AppendError` plus the SSD restore
/// failures `TieredKvCache.allocBlock` can hit (`tiered.RestoreError`).
pub const TieredAppendError = AppendError || error{ SsdNotConfigured, SsdBlockNotSpilled, ReadError, Overflow };

const u32s_per_usize: usize = @sizeOf(usize) / @sizeOf(u32);
const min_layer_cap: usize = 8;
const stack_layer_limit: usize = 128;

/// Allocate a `[]u32` layer table backed by a `[]usize` slab whose element 0
/// stores the usable `u32` capacity. Keeps `SeqBlockTable` layout unchanged
/// (`view.zig`) and works even when two `BlockAllocator` instances share an
/// allocator and table.
fn allocLayerTable(allocator: Allocator, min_cap: usize) Allocator.Error![]u32 {
    const n_data_words = if (min_cap == 0) 0 else (min_cap - 1) / u32s_per_usize + 1;
    const total_words = std.math.add(usize, 1, n_data_words) catch return error.OutOfMemory;
    const backing = try allocator.alloc(usize, total_words);
    backing[0] = n_data_words * u32s_per_usize;
    const data_ptr: [*]u32 = @ptrCast(backing.ptr + 1);
    return data_ptr[0..0];
}

fn layerBacking(layer_table: []u32) []usize {
    std.debug.assert(layer_table.len > 0);
    const data_addr = @intFromPtr(layer_table.ptr);
    const backing_ptr: [*]usize = @ptrFromInt(data_addr - @sizeOf(usize));
    const cap_u32 = backing_ptr[0];
    return backing_ptr[0 .. 1 + cap_u32 / u32s_per_usize];
}

fn layerCapacity(layer_table: []u32) usize {
    if (layer_table.len == 0) return 0;
    const data_addr = @intFromPtr(layer_table.ptr);
    const backing_ptr: [*]usize = @ptrFromInt(data_addr - @sizeOf(usize));
    return backing_ptr[0];
}

fn freeLayerTable(allocator: Allocator, layer_table: []u32) void {
    if (layer_table.len == 0) return;
    allocator.free(layerBacking(layer_table));
}

/// Shared helper: append one physical block from `cache` to every layer.
/// Reuses existing geometric capacity when available; grows only layers that
/// are full and takes blocks only after all growths succeed, so a failure at
/// any layer leaves `seq_table` untouched and every taken block back in the
/// pool (a block freed but left in a table would be freed again by
/// `freeSeqTable` and handed to two sequences).
fn appendBlockImpl(allocator: Allocator, seq_table: *SeqBlockTable, cache: anytype) (if (@TypeOf(cache) == *PagedKvCache) AppendError else TieredAppendError)!void {
    const n_layers = seq_table.block_table.len;
    var stack_tables: [stack_layer_limit][]u32 = undefined;
    var stack_is_new: [stack_layer_limit]bool = undefined;
    const use_stack = n_layers <= stack_layer_limit;
    const new_tables = if (use_stack) stack_tables[0..n_layers] else try allocator.alloc([]u32, n_layers);
    defer if (!use_stack) allocator.free(new_tables);
    const is_new = if (use_stack) stack_is_new[0..n_layers] else try allocator.alloc(bool, n_layers);
    defer if (!use_stack) allocator.free(is_new);

    var grown: usize = 0;
    errdefer for (0..grown) |i| {
        if (is_new[i]) freeLayerTable(allocator, new_tables[i]);
    };
    for (seq_table.block_table, new_tables, is_new) |old, *t, *allocated| {
        const cap = layerCapacity(old);
        if (old.len < cap) {
            t.* = old.ptr[0 .. old.len + 1];
            allocated.* = false;
        } else {
            const next_cap = if (cap == 0) min_layer_cap else std.math.mul(usize, cap, 2) catch (std.math.add(usize, old.len, 1) catch return error.OutOfMemory);
            const fresh = try allocLayerTable(allocator, next_cap);
            if (old.len > 0) @memcpy(fresh.ptr[0..old.len], old);
            t.* = fresh.ptr[0 .. old.len + 1];
            allocated.* = true;
        }
        grown += 1;
    }

    var taken: usize = 0;
    errdefer for (new_tables[0..taken]) |t| cache.freeBlock(t[t.len - 1]);
    for (new_tables) |t| {
        t[t.len - 1] = switch (@TypeOf(cache)) {
            *PagedKvCache => cache.allocBlock() orelse return error.OutOfBlocks,
            *TieredKvCache => cache.allocBlock() catch |err| return switch (err) {
                error.OutOfKvMemory => error.OutOfBlocks,
                else => |e| e,
            },
            else => @compileError("unsupported cache type"),
        };
        taken += 1;
    }

    for (seq_table.block_table, new_tables, is_new) |*layer_table, t, allocated| {
        if (allocated and layer_table.len > 0) freeLayerTable(allocator, layer_table.*);
        layer_table.* = t;
    }
    seq_table.seq_len += cache.block_size;
}

/// Free the layer tables and the table array, then leave `seq_table` empty so
/// a repeated `freeSeqTable` is a no-op instead of a double free.
fn freeSeqTableImpl(allocator: Allocator, seq_table: *SeqBlockTable) void {
    for (seq_table.block_table) |layer_table| {
        freeLayerTable(allocator, layer_table);
    }
    allocator.free(seq_table.block_table);
    seq_table.* = .{ .block_table = &.{} };
}

/// BlockAllocator manages SeqBlockTable creation and physical block allocation.
pub const BlockAllocator = struct {
    cache: *PagedKvCache,
    allocator: Allocator,

    /// Initialize a block allocator with a reference to the paged cache.
    pub fn init(cache: *PagedKvCache, allocator: Allocator) BlockAllocator {
        return .{ .cache = cache, .allocator = allocator };
    }

    /// Update the cache pointer after the parent struct has been moved.
    /// Must be called when the struct containing PagedKvCache is moved
    /// (e.g., after returning from init by value).
    pub fn setCachePtr(self: *BlockAllocator, cache: *PagedKvCache) void {
        self.cache = cache;
    }

    /// Allocate a new SeqBlockTable with empty block tables for all layers.
    /// Caller must call freeSeqTable when done.
    pub fn allocateSeqTable(self: *BlockAllocator, n_layers: usize) !SeqBlockTable {
        return allocateSeqTableImpl(self.allocator, n_layers);
    }

    /// Append a new physical block to each layer of the sequence table.
    /// Each layer gets its own independent block so layers don't overwrite
    /// each other's KV cache data.
    pub fn appendBlock(self: *BlockAllocator, seq_table: *SeqBlockTable) AppendError!void {
        // Check capacity first so we don't partially allocate on OOB.
        if (self.cache.freeCount() < seq_table.block_table.len) return error.OutOfBlocks;
        return appendBlockImpl(self.allocator, seq_table, self.cache);
    }

    /// Free all blocks and memory associated with a SeqBlockTable.
    pub fn freeSeqTable(self: *BlockAllocator, seq_table: *SeqBlockTable) void {
        if (seq_table.block_table.len == 0) return;
        for (seq_table.block_table) |layer_table| {
            for (layer_table) |block_id| {
                self.cache.freeBlock(block_id);
            }
        }
        freeSeqTableImpl(self.allocator, seq_table);
    }

    /// Map (layer, logical_block_idx) to physical block ID via indirection.
    pub fn getPhysicalBlock(seq_table: *const SeqBlockTable, layer: usize, logical_idx: usize) u32 {
        std.debug.assert(logical_idx < seq_table.block_table[layer].len);
        return seq_table.block_table[layer][logical_idx];
    }
};

/// TieredBlockAllocator manages SeqBlockTable creation and block allocation
/// backed by a `TieredKvCache` instead of `PagedKvCache`. Provides the same
/// interface as `BlockAllocator` so models can use either via an optional field.
pub const TieredBlockAllocator = struct {
    cache: *TieredKvCache,
    allocator: Allocator,

    /// Initialize a tiered block allocator with a reference to the tiered cache.
    pub fn init(cache: *TieredKvCache, allocator: Allocator) TieredBlockAllocator {
        return .{ .cache = cache, .allocator = allocator };
    }

    /// Allocate a new SeqBlockTable with empty block tables for all layers.
    /// Caller must call freeSeqTable when done.
    pub fn allocateSeqTable(self: *TieredBlockAllocator, n_layers: usize) !SeqBlockTable {
        return allocateSeqTableImpl(self.allocator, n_layers);
    }

    /// Append a new physical block to each layer of the sequence table.
    /// Each layer gets its own independent block.
    pub fn appendBlock(self: *TieredBlockAllocator, seq_table: *SeqBlockTable) TieredAppendError!void {
        const free_ct = self.cache.vram_free_list.items.len + self.cache.ram_free_list.items.len + self.cache.ssd_free_list.items.len;
        if (free_ct < seq_table.block_table.len) return error.OutOfBlocks;
        return appendBlockImpl(self.allocator, seq_table, self.cache);
    }

    /// Free all blocks and memory associated with a SeqBlockTable.
    pub fn freeSeqTable(self: *TieredBlockAllocator, seq_table: *SeqBlockTable) void {
        if (seq_table.block_table.len == 0) return;
        for (seq_table.block_table) |layer_table| {
            for (layer_table) |block_id| {
                self.cache.freeBlock(block_id);
            }
        }
        freeSeqTableImpl(self.allocator, seq_table);
    }
};

// ── Tests ─────────────────────────────────────────────────────────

test "allocateSeqTable creates empty block tables" {
    const allocator = std.testing.allocator;
    var paged = try PagedKvCache.init(allocator, 3, 64, 16, 16);
    defer paged.deinit();

    var block_alloc = BlockAllocator.init(&paged, allocator);
    var seq_table = try block_alloc.allocateSeqTable(3);
    defer block_alloc.freeSeqTable(&seq_table);

    // All layers should have empty block tables
    try std.testing.expectEqual(@as(usize, 3), seq_table.block_table.len);
    try std.testing.expectEqual(@as(usize, 0), seq_table.block_table[0].len);
    try std.testing.expectEqual(@as(usize, 0), seq_table.block_table[1].len);
    try std.testing.expectEqual(@as(usize, 0), seq_table.block_table[2].len);
    try std.testing.expectEqual(@as(usize, 0), seq_table.seq_len);
}

test "appendBlock allocates and appends to all layers" {
    const allocator = std.testing.allocator;
    var paged = try PagedKvCache.init(allocator, 2, 64, 16, 16);
    defer paged.deinit();

    var block_alloc = BlockAllocator.init(&paged, allocator);
    var seq_table = try block_alloc.allocateSeqTable(2);
    defer block_alloc.freeSeqTable(&seq_table);

    const initial_free = paged.freeCount();

    try block_alloc.appendBlock(&seq_table);

    // Should have allocated one block PER LAYER from cache
    try std.testing.expectEqual(initial_free - 2, paged.freeCount());

    // Both layers should have one block appended (different block IDs)
    try std.testing.expectEqual(@as(usize, 1), seq_table.block_table[0].len);
    try std.testing.expectEqual(@as(usize, 1), seq_table.block_table[1].len);
    try std.testing.expect(seq_table.block_table[0][0] != seq_table.block_table[1][0]);

    // seq_len should be incremented by block_size
    try std.testing.expectEqual(@as(usize, 16), seq_table.seq_len);

    // Append another block
    try block_alloc.appendBlock(&seq_table);
    try std.testing.expectEqual(@as(usize, 2), seq_table.block_table[0].len);
    try std.testing.expectEqual(@as(usize, 32), seq_table.seq_len);
}

test "freeSeqTable returns blocks to free list" {
    const allocator = std.testing.allocator;
    var paged = try PagedKvCache.init(allocator, 2, 64, 16, 16);
    defer paged.deinit();

    var block_alloc = BlockAllocator.init(&paged, allocator);
    var seq_table = try block_alloc.allocateSeqTable(2);
    errdefer block_alloc.freeSeqTable(&seq_table);

    try block_alloc.appendBlock(&seq_table);
    try block_alloc.appendBlock(&seq_table);

    const free_before = paged.freeCount();
    block_alloc.freeSeqTable(&seq_table);
    const free_after = paged.freeCount();

    // Should have freed 2 blocks per layer = 4 total (2 layers × 2 blocks)
    try std.testing.expectEqual(free_before + 4, free_after);

    // The table is empty afterwards, so a second free is a no-op rather than
    // a double free of the layer tables and the blocks.
    try std.testing.expectEqual(@as(usize, 0), seq_table.block_table.len);
    try std.testing.expectEqual(@as(usize, 0), seq_table.seq_len);
    block_alloc.freeSeqTable(&seq_table);
    try std.testing.expectEqual(free_after, paged.freeCount());
}

test "appendBlock until exhaustion returns OutOfBlocks" {
    const allocator = std.testing.allocator;
    // 2 layers, 4 blocks total. Each appendBlock uses 2 blocks (1 per layer).
    // So we can append exactly 2 blocks before exhaustion.
    var paged = try PagedKvCache.init(allocator, 2, 32, 4, 8);
    defer paged.deinit();

    var block_alloc = BlockAllocator.init(&paged, allocator);
    var seq_table = try block_alloc.allocateSeqTable(2);
    defer block_alloc.freeSeqTable(&seq_table);

    // First two appends should succeed (4 blocks total: 2 layers x 2 appends)
    try block_alloc.appendBlock(&seq_table);
    try block_alloc.appendBlock(&seq_table);
    try std.testing.expectEqual(@as(usize, 0), paged.freeCount());

    // Third append should fail with OutOfBlocks
    const result = block_alloc.appendBlock(&seq_table);
    try std.testing.expectError(error.OutOfBlocks, result);

    // Verify seq_len was not incremented on failure (rollback worked)
    try std.testing.expectEqual(@as(usize, 16), seq_table.seq_len);
}

test "appendBlock errdefer rollback frees partial allocations" {
    const allocator = std.testing.allocator;
    // 3 layers, 5 blocks. First appendBlock needs 3 blocks (1 per layer) → succeeds.
    // Second appendBlock: allocates block for layer 0, layer 1, but layer 2 fails (only 2 free).
    // Should rollback the 2 blocks allocated for layers 0 and 1.
    var paged = try PagedKvCache.init(allocator, 3, 32, 5, 8);
    defer paged.deinit();

    var block_alloc = BlockAllocator.init(&paged, allocator);
    var seq_table = try block_alloc.allocateSeqTable(3);
    defer block_alloc.freeSeqTable(&seq_table);

    // First append: uses 3 blocks, 2 remain free
    try block_alloc.appendBlock(&seq_table);
    try std.testing.expectEqual(@as(usize, 2), paged.freeCount());
    try std.testing.expectEqual(@as(usize, 1), seq_table.block_table[0].len);

    // Second append: needs 3 blocks but only 2 free → fails.
    // errdefer should roll back partial allocations.
    const result = block_alloc.appendBlock(&seq_table);
    try std.testing.expectError(error.OutOfBlocks, result);

    // After rollback, free count should be restored to 2
    try std.testing.expectEqual(@as(usize, 2), paged.freeCount());

    // Block tables should be unchanged (still 1 block per layer)
    try std.testing.expectEqual(@as(usize, 1), seq_table.block_table[0].len);
    try std.testing.expectEqual(@as(usize, 1), seq_table.block_table[1].len);
    try std.testing.expectEqual(@as(usize, 1), seq_table.block_table[2].len);
}

test "appendBlock leaves no freed block in a table when a later table allocation fails" {
    const allocator = std.testing.allocator;
    var paged = try PagedKvCache.init(allocator, 3, 32, 8, 8);
    defer paged.deinit();
    var tiered = try TieredKvCache.initIo(allocator, std.testing.io, 3, 32, 8, 0, 0, 8, null);
    defer tiered.deinit();

    // Every allocation index up to the last one an append makes.
    for (0..6) |fail_index| {
        var failing = std.testing.FailingAllocator.init(allocator, .{ .fail_index = fail_index });
        var setup = BlockAllocator.init(&paged, allocator);
        var seq_table = try setup.allocateSeqTable(3);
        defer setup.freeSeqTable(&seq_table);
        var block_alloc = BlockAllocator.init(&paged, failing.allocator());
        if (block_alloc.appendBlock(&seq_table)) |_| {
            try std.testing.expectEqual(@as(usize, 5), paged.freeCount());
        } else |err| {
            try std.testing.expectEqual(error.OutOfMemory, err);
            for (seq_table.block_table) |t| try std.testing.expectEqual(@as(usize, 0), t.len);
            try std.testing.expectEqual(@as(usize, 8), paged.freeCount());
        }
    }
    for (0..6) |fail_index| {
        var failing = std.testing.FailingAllocator.init(allocator, .{ .fail_index = fail_index });
        var setup = TieredBlockAllocator.init(&tiered, allocator);
        var seq_table = try setup.allocateSeqTable(3);
        defer setup.freeSeqTable(&seq_table);
        var block_alloc = TieredBlockAllocator.init(&tiered, failing.allocator());
        if (block_alloc.appendBlock(&seq_table)) |_| {
            try std.testing.expectEqual(@as(usize, 3), tiered.vram_used.load(.monotonic));
        } else |err| {
            try std.testing.expectEqual(error.OutOfMemory, err);
            for (seq_table.block_table) |t| try std.testing.expectEqual(@as(usize, 0), t.len);
            try std.testing.expectEqual(@as(usize, 0), tiered.vram_used.load(.monotonic));
        }
    }
}

test "freeSeqTable on empty table is a no-op" {
    const allocator = std.testing.allocator;
    var paged = try PagedKvCache.init(allocator, 2, 32, 4, 8);
    defer paged.deinit();

    var block_alloc = BlockAllocator.init(&paged, allocator);
    // Create an "empty" SeqBlockTable with zero layers
    var empty = SeqBlockTable{ .block_table = &.{}, .seq_len = 0 };
    const free_before = paged.freeCount();
    block_alloc.freeSeqTable(&empty);
    try std.testing.expectEqual(free_before, paged.freeCount());
    try std.testing.expectEqual(@as(usize, 0), empty.seq_len);
}

test "free and re-allocate produces valid blocks" {
    const allocator = std.testing.allocator;
    var paged = try PagedKvCache.init(allocator, 1, 16, 8, 4);
    defer paged.deinit();

    var block_alloc = BlockAllocator.init(&paged, allocator);

    // Allocate sequence, append blocks, then free
    var seq1 = try block_alloc.allocateSeqTable(1);
    try block_alloc.appendBlock(&seq1);
    try block_alloc.appendBlock(&seq1);
    const b0 = BlockAllocator.getPhysicalBlock(&seq1, 0, 0);
    const b1 = BlockAllocator.getPhysicalBlock(&seq1, 0, 1);
    block_alloc.freeSeqTable(&seq1);

    // Re-allocate, should reuse freed blocks
    var seq2 = try block_alloc.allocateSeqTable(1);
    defer block_alloc.freeSeqTable(&seq2);
    try block_alloc.appendBlock(&seq2);
    try block_alloc.appendBlock(&seq2);
    const r0 = BlockAllocator.getPhysicalBlock(&seq2, 0, 0);
    const r1 = BlockAllocator.getPhysicalBlock(&seq2, 0, 1);

    // The freed blocks should be the ones we get back (LIFO from free list)
    try std.testing.expect(r0 == b0 or r0 == b1);
    try std.testing.expect(r1 == b0 or r1 == b1);
}

test "getPhysicalBlock returns correct block ID" {
    const allocator = std.testing.allocator;
    var paged = try PagedKvCache.init(allocator, 2, 64, 16, 16);
    defer paged.deinit();

    var block_alloc = BlockAllocator.init(&paged, allocator);
    var seq_table = try block_alloc.allocateSeqTable(2);
    defer block_alloc.freeSeqTable(&seq_table);

    try block_alloc.appendBlock(&seq_table);
    try block_alloc.appendBlock(&seq_table);

    // Get block IDs via indirection
    const block0 = BlockAllocator.getPhysicalBlock(&seq_table, 0, 0);
    const block1 = BlockAllocator.getPhysicalBlock(&seq_table, 0, 1);

    // Each layer should have DIFFERENT block IDs
    try std.testing.expect(block0 != BlockAllocator.getPhysicalBlock(&seq_table, 1, 0));
    try std.testing.expect(block1 != BlockAllocator.getPhysicalBlock(&seq_table, 1, 1));
}

test "setCachePtr updates pointer" {
    const allocator = std.testing.allocator;
    var paged1 = try PagedKvCache.init(allocator, 1, 16, 4, 8);
    defer paged1.deinit();
    var paged2 = try PagedKvCache.init(allocator, 1, 16, 4, 8);
    defer paged2.deinit();

    var block_alloc = BlockAllocator.init(&paged1, allocator);
    // Verify it points to paged1
    try std.testing.expect(block_alloc.cache == &paged1);

    // Update to point to paged2
    block_alloc.setCachePtr(&paged2);
    try std.testing.expect(block_alloc.cache == &paged2);
}

test "TieredBlockAllocator allocateSeqTable" {
    const allocator = std.testing.allocator;
    var tiered = try TieredKvCache.initIo(allocator, std.testing.io, 2, 4, 4, 2, 0, 16, null);
    defer tiered.deinit();

    var block_alloc = TieredBlockAllocator.init(&tiered, allocator);
    var seq_table = try block_alloc.allocateSeqTable(2);
    defer block_alloc.freeSeqTable(&seq_table);

    try std.testing.expectEqual(@as(usize, 2), seq_table.block_table.len);
    try std.testing.expectEqual(@as(usize, 0), seq_table.block_table[0].len);
    try std.testing.expectEqual(@as(usize, 0), seq_table.seq_len);
}

test "fuzz: all block_allocator functions" {
    try std.testing.fuzz({}, struct {
        fn f(_: void, smith: *std.testing.Smith) !void {
            const allocator = std.testing.allocator;

            // Constrain random inputs to safe ranges
            const raw_layers = smith.valueWithHash(u8, 0);
            const n_layers: usize = @as(usize, raw_layers % 4) + 1; // 1..4
            const raw_appends = smith.valueWithHash(u8, 1);
            const n_appends: usize = @as(usize, raw_appends % 3) + 1; // 1..3
            // Need n_layers * n_appends blocks; provide exactly that + 1 spare
            const num_blocks: usize = n_layers * n_appends + 1;

            // ── BlockAllocator ──
            {
                // BlockAllocator.init
                var paged = PagedKvCache.init(allocator, n_layers, 4, num_blocks, 8) catch return;
                defer paged.deinit();

                var ba = BlockAllocator.init(&paged, allocator);

                // BlockAllocator.setCachePtr
                ba.setCachePtr(&paged);
                try std.testing.expect(ba.cache == &paged);

                // BlockAllocator.allocateSeqTable
                var seq = ba.allocateSeqTable(n_layers) catch return;
                defer ba.freeSeqTable(&seq);

                try std.testing.expectEqual(n_layers, seq.block_table.len);
                try std.testing.expectEqual(@as(usize, 0), seq.seq_len);

                // BlockAllocator.appendBlock (multiple appends)
                var appended: usize = 0;
                for (0..n_appends) |_| {
                    ba.appendBlock(&seq) catch break;
                    appended += 1;
                }
                try std.testing.expectEqual(appended * 8, seq.seq_len);

                // BlockAllocator.getPhysicalBlock, verify each allocated block ID
                for (0..n_layers) |layer| {
                    for (0..appended) |idx| {
                        const bid = BlockAllocator.getPhysicalBlock(&seq, layer, idx);
                        try std.testing.expect(bid < num_blocks);
                    }
                }

                // freeSeqTable exercised by defer above
            }

            // ── TieredBlockAllocator ──
            {
                // TieredBlockAllocator.init
                var tiered = TieredKvCache.initIo(allocator, std.testing.io, n_layers, 4, num_blocks, 0, 0, 8, null) catch return;
                defer tiered.deinit();

                var tba = TieredBlockAllocator.init(&tiered, allocator);

                // TieredBlockAllocator.allocateSeqTable
                var tseq = tba.allocateSeqTable(n_layers) catch return;
                defer tba.freeSeqTable(&tseq);

                try std.testing.expectEqual(n_layers, tseq.block_table.len);

                // TieredBlockAllocator.appendBlock
                for (0..n_appends) |_| {
                    tba.appendBlock(&tseq) catch break;
                }

                // freeSeqTable exercised by defer above
            }
        }
    }.f, .{});
}
