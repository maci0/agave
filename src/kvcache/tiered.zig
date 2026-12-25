//! Three-tier KV cache (VRAM + RAM + SSD) with promotion and demotion between
//! tiers.
//!
//! Provides memory-bounded serving at scale by spilling cold KV blocks from
//! VRAM to RAM (and eventually SSD) when a promotion needs the VRAM slot.
//! Blocks in use by active requests are promoted back to VRAM.
//!
//! Tier migration uses frequency×cost eviction (NOT simple LRU) to protect
//! shared prefix blocks from thrashing.
//!
//! Storage is two parallel arrays: `blocks` ([]CacheBlock, the K/V a
//! `PagedKvView` reads) and `meta` ([]TieredBlock, tier and eviction state),
//! so a sequence spanning several tiered blocks attends through the same
//! paged SDPA path as `PagedKvCache` (`residentBlocks`).

const std = @import("std");
const builtin = @import("builtin");
const is_freestanding = builtin.target.os.tag == .freestanding;
/// `void` on freestanding (wasm32): no file I/O, so no SSD tier.
const Io = if (is_freestanding) void else std.Io;
const SsdFile = if (is_freestanding) void else std.Io.File;
const sim_clock = @import("../sim_clock.zig");
const Allocator = std.mem.Allocator;
const view = @import("view.zig");
const CacheBlock = view.CacheBlock;
const KvF32View = view.KvF32View;

/// Monotonic millisecond clock (injectable via sim_clock; 0 on freestanding).
/// Access-ordering stamps only compare against each other within this
/// process, so they must not shift with wall-clock (NTP) adjustments.
fn milliTimestamp() i64 {
    return sim_clock.monoMilli();
}

/// Eviction cost multiplier for shared prefix blocks (ref_count > 1).
/// Higher cost protects shared prefixes from thrashing.
const shared_prefix_cost: f32 = 100.0;
/// Owner-only mode for the spill file: it holds prompt-derived KV state.
const ssd_file_mode = 0o600;

/// Errors from restoring a spilled block to RAM.
pub const RestoreError = error{
    OutOfMemory,
    SsdNotConfigured,
    SsdBlockNotSpilled,
    /// A spill read failed or came back short.
    ReadError,
    Overflow,
};

/// Errors from `allocBlock`: a restore, or every tier exhausted.
pub const AllocError = RestoreError || error{OutOfKvMemory};

/// Errors from promotion to VRAM: a restore, or the demotion that makes room.
pub const PromoteError = RestoreError || error{
    NoVramBlocksToDemote,
    NoRamBlocksToEvict,
    /// A spill write failed.
    WriteError,
};

const OpenError = if (is_freestanding) error{} else std.Io.File.OpenError;

/// Errors from `initIo`: allocation, a rejected spill path, or creating,
/// restricting or sizing the spill file.
pub const InitError = error{ OutOfMemory, InvalidPath, AccessDenied, WriteError, SsdNotConfigured } || OpenError;

/// Block tier enum: VRAM (T0), RAM (T1), SSD (T2).
pub const BlockTier = enum {
    /// Tier 0, GPU video memory (fastest, capacity-limited).
    vram,
    /// Tier 1, host RAM (medium latency, larger capacity).
    ram,
    /// Tier 2, SSD-backed sparse file (highest latency, virtually unlimited).
    ssd,
};

/// Tier and eviction state for one block. Its K/V live in the `blocks` entry
/// with the same index.
pub const TieredBlock = struct {
    /// Current tier location.
    tier: BlockTier = .vram,
    /// Access count for frequency×cost eviction.
    access_count: u32 = 0,
    /// Last access timestamp (milliseconds) for LRU within tier.
    last_access_ms: i64 = 0,

    /// Byte offset into the SSD sparse file where this block's KV data is stored.
    /// `null` means the block has never been spilled to SSD (lives in VRAM or RAM only).
    ssd_offset: ?u64 = null,
    /// Bumped on every free and every spill to SSD, under tier_lock. A
    /// promoteFromSsd read issued outside the lock installs only if it is
    /// unchanged, so it cannot install a previous owner's spilled KV.
    generation: u32 = 0,
};

/// Best-effort removal of the spill file: called on teardown and on a failed
/// init, where a leftover file is disk usage, not lost state.
fn deleteSpill(io: Io, path: []const u8) void {
    if (comptime !is_freestanding) std.Io.Dir.cwd().deleteFile(io, path) catch {};
}

/// Create (or reopen) the spill file at `path`, owner-only and sized to
/// `total_size` bytes. A failure after the file is open closes and removes it.
fn openSpill(io: std.Io, path: []const u8, total_size: u64) InitError!std.Io.File {
    // Reject path traversal, null bytes, and absolute paths in user-supplied SSD cache path.
    if (std.mem.find(u8, path, "..") != null or
        std.mem.findScalar(u8, path, 0) != null or
        (path.len > 0 and (path[0] == '/' or path[0] == '\\')))
        return error.InvalidPath;
    const perms: std.Io.File.Permissions = .fromMode(ssd_file_mode);
    const f = try std.Io.Dir.cwd().createFile(io, path, .{ .read = true, .permissions = perms });
    errdefer {
        f.close(io);
        deleteSpill(io, path);
    }
    // The spill holds prompt-derived KV state, like the conversation store.
    // A file created 0644 by an older agave, or loosened since, keeps its
    // mode under create, so tighten it on the open file and refuse to spill
    // if that fails.
    f.setPermissions(io, perms) catch return error.AccessDenied;
    f.setLength(io, total_size) catch |err| {
        std.log.err("SSD sparse file allocation failed: {t}", .{err});
        return error.WriteError;
    };
    std.log.debug("Created SSD sparse file: {s} ({d} bytes)", .{ path, total_size });
    return f;
}

/// Tiered KV cache allocator supporting VRAM, RAM, and SSD tiers.
/// Blocks are allocated from the highest tier with a free block. Promoting a
/// block into a full VRAM tier demotes the coldest VRAM block to RAM.
///
/// SSD tier: Sparse file with fixed-size block slots.
/// Block offset = block_id × block_bytes. Blocks spilled to SSD have no RAM
/// backing (empty slices), restored on-demand via promoteFromSsd().
///
/// UMA only. The VRAM and RAM tiers are a residency budget over one shared
/// address space, so a tier change is a tag change and the block's K/V slices
/// never move. On a discrete GPU the host and device addresses differ, so the
/// same tag would mislabel device memory as host memory. There is no transfer
/// path: do not enable this cache on a discrete backend.
pub const TieredKvCache = struct {
    /// K/V storage for all blocks (VRAM + RAM + SSD), indexed by block id.
    /// The `blocks` argument of `PagedKvView.initView`; see `residentBlocks`.
    blocks: []CacheBlock,
    /// Tier state, parallel to `blocks`.
    meta: []TieredBlock,
    /// Free list for VRAM tier blocks.
    vram_free_list: std.ArrayList(u32),
    /// Free list for RAM tier blocks.
    ram_free_list: std.ArrayList(u32),
    /// Free list for SSD tier blocks.
    ssd_free_list: std.ArrayList(u32),

    /// Tier budgets (in blocks).
    vram_block_count: usize,
    ram_block_count: usize,
    ssd_block_count: usize,

    /// Number of VRAM blocks currently in use (avoids O(n) scan).
    /// Atomic: accessed by both scheduler and prefetch worker threads.
    vram_used: std.atomic.Value(usize),
    /// Number of RAM blocks currently in use (avoids O(n) scan).
    /// Atomic: accessed by both scheduler and prefetch worker threads.
    ram_used: std.atomic.Value(usize),

    /// Blocks demoted VRAM→RAM since init. Read by the scheduler each step
    /// to publish `agave_kv_cache_demotions_vram_to_ram_total`; the only
    /// in-band signal of VRAM pressure, since the per-event log is debug-level.
    ///
    /// `usize`, not `u64`: this file is in the wasm32 graph (`zig build wasm`),
    /// whose baseline CPU has no 64-bit atomics at all. A `Value(u64)` here is
    /// a compile error there; `usize` is 64-bit on the 64-bit targets and 32-bit
    /// on wasm32, and a monotonic demotion count cannot overflow either.
    demotions_vram_to_ram: std.atomic.Value(usize) = .init(0),
    /// Blocks demoted RAM→SSD since init. Same publication path and same
    /// `usize` width as `demotions_vram_to_ram`.
    demotions_ram_to_ssd: std.atomic.Value(usize) = .init(0),

    /// Block size (tokens per block).
    block_size: u16,
    /// KV dimension per position.
    kv_dim: usize,
    /// Number of model layers.
    n_layers: usize,
    /// Allocator for block memory.
    allocator: Allocator,
    /// I/O for the spill file. Used from the scheduler and the prefetch
    /// worker, so it must be safe to call from both threads.
    io: Io,

    /// Sparse file handle for KV block spill/restore.
    ssd_file: ?SsdFile = null,
    /// Path to SSD sparse file.
    ssd_path: []const u8,
    /// Bytes per block (kv_dim × block_size × @sizeOf(f32) × 2).
    block_bytes: usize,

    /// Tier-mutation lock: serializes metadata updates and tier transitions
    /// across scheduler and prefetch worker threads. Promote paths release
    /// this lock across blocking SSD reads (`readSpill`) and re-validate
    /// `generation` on re-entry; `demoteToSsd` and `allocBlockInner` hold it.
    tier_lock: std.atomic.Value(u32) = .init(0),

    /// Acquire the tier-mutation spinlock. Callers must hold this lock for
    /// the duration of any promote/demote operation to prevent concurrent
    /// tier migrations from corrupting block state. Always pair with `unlockTier`.
    pub fn lockTier(self: *TieredKvCache) void {
        while (self.tier_lock.cmpxchgWeak(0, 1, .acquire, .monotonic) != null)
            std.atomic.spinLoopHint();
    }

    /// Release the tier-mutation spinlock (store-release to publish writes).
    pub fn unlockTier(self: *TieredKvCache) void {
        self.tier_lock.store(0, .release);
    }

    /// Initialize tiered cache with VRAM, RAM, and SSD budgets.
    ///
    /// Parameters:
    ///   - allocator: Memory allocator.
    ///   - io: I/O for the spill file; kept for the cache's lifetime.
    ///   - n_layers: Number of model layers.
    ///   - kv_dim: KV dimension per position.
    ///   - vram_blocks: Number of VRAM tier blocks (from existing PagedKvCache budget).
    ///   - ram_blocks: Number of RAM tier blocks. A block count, not a byte
    ///     budget: the caller derives it (the CLI budgets 50% of free system RAM
    ///     unless `--kv-ram-budget` overrides).
    ///   - ssd_blocks: Number of SSD tier blocks (virtual allocation, no RAM backing).
    ///   - block_size: Tokens per block. Required, not defaulted.
    ///   - ssd_path: Optional relative path to the SSD sparse file. If null,
    ///     SSD tier disabled. Not supported on freestanding.
    ///
    /// Returns: TieredKvCache with initialized VRAM, RAM, and SSD tiers.
    /// Errors: `InitError`. On error nothing is leaked and no spill file is left.
    pub fn initIo(
        allocator: Allocator,
        io: Io,
        n_layers: usize,
        kv_dim: usize,
        vram_blocks: usize,
        ram_blocks: usize,
        ssd_blocks: usize,
        block_size: u16,
        ssd_path: ?[]const u8,
    ) InitError!TieredKvCache {
        const total_blocks = std.math.add(usize, std.math.add(usize, vram_blocks, ram_blocks) catch return error.OutOfMemory, ssd_blocks) catch return error.OutOfMemory;
        const blocks = try allocator.alloc(CacheBlock, total_blocks);
        errdefer allocator.free(blocks);
        const meta = try allocator.alloc(TieredBlock, total_blocks);
        errdefer allocator.free(meta);

        var vram_free: std.ArrayList(u32) = .empty;
        errdefer vram_free.deinit(allocator);
        var ram_free: std.ArrayList(u32) = .empty;
        errdefer ram_free.deinit(allocator);
        var ssd_free: std.ArrayList(u32) = .empty;
        errdefer ssd_free.deinit(allocator);

        // Reserve capacity for free lists, use total_blocks for each list because
        // blocks can migrate between tiers (e.g., a RAM block promoted to VRAM and
        // then freed pushes to vram_free_list). Tier-specific capacity would overflow
        // appendAssumeCapacity in freeBlockInner.
        try vram_free.ensureTotalCapacity(allocator, total_blocks);
        try ram_free.ensureTotalCapacity(allocator, total_blocks);
        try ssd_free.ensureTotalCapacity(allocator, total_blocks);

        // Calculate block bytes (keys + values)
        const slot_size = std.math.mul(usize, @as(usize, block_size), kv_dim) catch return error.OutOfMemory;
        const block_bytes = std.math.mul(usize, slot_size, @sizeOf(f32) * 2) catch return error.OutOfMemory; // keys + values

        // Create sparse file for SSD tier if path provided
        var ssd_file: ?SsdFile = null;
        // Function scope: a block allocation below can fail after the file exists.
        errdefer if (ssd_file) |f| {
            if (comptime !is_freestanding) f.close(io);
            deleteSpill(io, ssd_path.?);
        };
        if (ssd_path) |path| {
            const total_size = std.math.mul(u64, ssd_blocks, block_bytes) catch return error.OutOfMemory;
            if (comptime is_freestanding) return error.SsdNotConfigured;
            // A spill left by an unclean shutdown holds only prompt-derived
            // KV state no live cache references (T11). Remove it before
            // reopening: openSpill would truncate and resize it anyway,
            // but an explicit delete keeps a failed init from leaving the
            // stale file behind and bounds the leftover to this run.
            deleteSpill(io, path);
            ssd_file = try openSpill(io, path, total_size);
        }

        var init_count: usize = 0;
        errdefer {
            for (blocks[0..init_count]) |b| {
                // Only free non-empty slices (SSD blocks have empty slices, never allocated)
                if (b.keys.len > 0) allocator.free(b.keys);
                if (b.values.len > 0) allocator.free(b.values);
            }
        }

        // VRAM and RAM tier blocks get backing now; SSD tier blocks get it on
        // first allocation.
        for (0..total_blocks) |i| {
            const tier: BlockTier = if (i < vram_blocks) .vram else if (i < vram_blocks + ram_blocks) .ram else .ssd;
            if (tier == .ssd) {
                blocks[i] = .{ .keys = &.{}, .values = &.{}, .ref_count = 0 };
            } else {
                const keys = try allocator.alloc(f32, slot_size);
                errdefer allocator.free(keys);
                const values = try allocator.alloc(f32, slot_size);
                blocks[i] = .{ .keys = keys, .values = values, .ref_count = 0 };
            }
            meta[i] = .{ .tier = tier };
            switch (tier) {
                .vram => vram_free.appendAssumeCapacity(@intCast(i)),
                .ram => ram_free.appendAssumeCapacity(@intCast(i)),
                .ssd => ssd_free.appendAssumeCapacity(@intCast(i)),
            }
            init_count = i + 1;
        }

        return .{
            .blocks = blocks,
            .meta = meta,
            .vram_free_list = vram_free,
            .ram_free_list = ram_free,
            .ssd_free_list = ssd_free,
            .vram_used = .init(0),
            .ram_used = .init(0),
            .vram_block_count = vram_blocks,
            .ram_block_count = ram_blocks,
            .ssd_block_count = ssd_blocks,
            .block_size = block_size,
            .kv_dim = kv_dim,
            .n_layers = n_layers,
            .allocator = allocator,
            .io = io,
            .ssd_file = ssd_file,
            .ssd_path = ssd_path orelse "",
            .block_bytes = block_bytes,
        };
    }

    /// Free all cache blocks and free lists, and remove the spill file.
    pub fn deinit(self: *TieredKvCache) void {
        if (self.ssd_file) |f| {
            if (comptime !is_freestanding) f.close(self.io);
            if (self.ssd_path.len > 0) deleteSpill(self.io, self.ssd_path);
        }

        for (self.blocks) |b| {
            // Only free non-empty slices (SSD blocks have empty slices)
            if (b.keys.len > 0) self.allocator.free(b.keys);
            if (b.values.len > 0) self.allocator.free(b.values);
        }
        self.allocator.free(self.blocks);
        self.allocator.free(self.meta);
        self.vram_free_list.deinit(self.allocator);
        self.ram_free_list.deinit(self.allocator);
        self.ssd_free_list.deinit(self.allocator);
    }

    /// Write `bytes` to the spill file at `offset`. The underlying error is
    /// logged; callers see `error.WriteError`.
    fn writeSlot(self: *const TieredKvCache, file: SsdFile, bytes: []const u8, offset: u64) PromoteError!void {
        if (comptime is_freestanding) {
            return error.WriteError;
        } else {
            file.writePositionalAll(self.io, bytes, offset) catch |err| {
                std.log.err("KV spill write at offset {d} failed: {t}", .{ offset, err });
                return error.WriteError;
            };
        }
    }

    /// Fill `buf` from the spill file at `offset`. A failed or short read is
    /// `error.ReadError`, with the underlying error logged.
    fn readSlot(self: *const TieredKvCache, file: SsdFile, buf: []u8, offset: u64) RestoreError!void {
        if (comptime is_freestanding) {
            return error.ReadError;
        } else {
            const n = file.readPositionalAll(self.io, buf, offset) catch |err| {
                std.log.err("KV spill read at offset {d} failed: {t}", .{ offset, err });
                return error.ReadError;
            };
            if (n != buf.len) return error.ReadError;
        }
    }

    /// Allocate a block from highest available tier.
    ///
    /// Allocation order:
    /// 1. VRAM free list (fastest tier)
    /// 2. RAM free list
    /// 3. SSD free list (fresh RAM backing, or a restore of its spill)
    /// 4. `error.OutOfKvMemory` when all tiers are exhausted
    ///
    /// Allocation never demotes. Re-tagging a live VRAM block frees no VRAM
    /// slot, so it would only move that block to RAM and, with RAM counted
    /// full, spill a live block to SSD while RAM blocks were still free.
    /// Demotion happens on promotion (`promoteToVram`), which needs the slot.
    ///
    /// Returns: Physical block ID.
    pub fn allocBlock(self: *TieredKvCache) AllocError!u32 {
        self.lockTier();
        defer self.unlockTier();
        return self.allocBlockInner();
    }

    /// Allocate without acquiring tier_lock. Caller must hold tier_lock.
    fn allocBlockInner(self: *TieredKvCache) AllocError!u32 {
        if (self.vram_free_list.pop()) |block_id| {
            self.meta[block_id].tier = .vram;
            self.blocks[block_id].ref_count = 1;
            self.blocks[block_id].used = 0;
            _ = self.vram_used.fetchAdd(1, .monotonic);
            return block_id;
        }

        if (self.ram_free_list.pop()) |block_id| {
            self.meta[block_id].tier = .ram;
            self.blocks[block_id].ref_count = 1;
            self.blocks[block_id].used = 0;
            _ = self.ram_used.fetchAdd(1, .monotonic);
            return block_id;
        }

        // Fallback to SSD tier (promote from SSD to RAM before use)
        if (self.ssd_free_list.pop()) |block_id| {
            errdefer self.ssd_free_list.appendAssumeCapacity(block_id);
            if (self.meta[block_id].ssd_offset == null) {
                // Fresh block never spilled to SSD, allocate RAM backing directly
                const slot_size = std.math.mul(usize, @as(usize, self.block_size), self.kv_dim) catch return error.OutOfMemory;
                const keys = try self.allocator.alloc(f32, slot_size);
                errdefer self.allocator.free(keys);
                const values = try self.allocator.alloc(f32, slot_size);
                self.blocks[block_id].keys = keys;
                self.blocks[block_id].values = values;
                self.meta[block_id].tier = .ram;
                _ = self.ram_used.fetchAdd(1, .monotonic);
            } else {
                // Promote from SSD to RAM before use (inner: lock already held).
                // promoteFromSsdInner already counted the block in ram_used.
                try self.promoteFromSsdInner(block_id);
            }
            self.blocks[block_id].ref_count = 1;
            self.blocks[block_id].used = 0;
            return block_id;
        }

        return error.OutOfKvMemory;
    }

    /// Frequency×cost eviction score: lower is colder. Shared prefixes
    /// (ref_count > 1) cost `shared_prefix_cost` times more to evict.
    fn evictionScore(self: *const TieredKvCache, id: usize) f32 {
        const cost: f32 = if (self.blocks[id].ref_count > 1) shared_prefix_cost else 1.0;
        return @as(f32, @floatFromInt(self.meta[id].access_count)) * cost;
    }

    /// Coldest allocated block on `tier`, never `exclude`, or null.
    /// Scans every block: migrations put any index on any tier.
    fn coldest(self: *const TieredKvCache, tier: BlockTier, exclude: ?u32) ?u32 {
        var min_score: f32 = std.math.floatMax(f32);
        var victim: ?u32 = null;
        for (self.meta, 0..) |m, id| {
            if (m.tier != tier or self.blocks[id].ref_count == 0) continue;
            if (exclude) |x| if (x == id) continue;
            const score = self.evictionScore(id);
            if (score < min_score) {
                min_score = score;
                victim = @intCast(id);
            }
        }
        return victim;
    }

    /// Demote coldest VRAM block to RAM tier.
    ///
    /// If RAM is full, spills the coldest RAM block to SSD first.
    /// `exclude` is never chosen as the VRAM victim (the block being promoted).
    /// Caller must hold tier_lock.
    ///
    /// Returns: Block ID of demoted block.
    fn demoteToRam(self: *TieredKvCache, exclude: ?u32) PromoteError!u32 {
        if (self.ram_used.load(.monotonic) >= self.ram_block_count and self.ssd_block_count > 0) {
            const ram_victim = self.coldest(.ram, null) orelse return error.NoRamBlocksToEvict;
            try self.demoteToSsd(ram_victim);
            std.log.debug("RAM full, demoted block {d} to SSD before VRAM→RAM demotion", .{ram_victim});
        }

        const victim_id = self.coldest(.vram, exclude) orelse return error.NoVramBlocksToDemote;
        self.meta[victim_id].tier = .ram;
        _ = self.vram_used.fetchSub(1, .monotonic);
        _ = self.ram_used.fetchAdd(1, .monotonic);
        _ = self.demotions_vram_to_ram.fetchAdd(1, .monotonic);
        return victim_id;
    }

    /// Spill RAM block to SSD tier.
    ///
    /// Writes block data to SSD file at fixed offset (block_id × block_bytes).
    /// Sparse file format: each block occupies a fixed slot regardless of content.
    ///
    /// After spill, frees RAM backing and sets tier tag to .ssd.
    /// Caller must hold tier_lock. `tier_lock` stays held across `writeSlot`:
    /// releasing it without an in-flight-spill state would allow concurrent
    /// `freeBlock`/`allocBlock`/`promote` to recycle or mutate the live K/V
    /// slices mid-write while `demoteToRam`'s tier counts are transiently over budget.
    fn demoteToSsd(self: *TieredKvCache, block_id: u32) PromoteError!void {
        const blk = &self.blocks[block_id];
        const m = &self.meta[block_id];
        std.debug.assert(m.tier == .ram); // Only demote from RAM

        const ssd = self.ssd_file orelse return error.SsdNotConfigured;
        const offset = std.math.mul(u64, block_id, self.block_bytes) catch return error.Overflow;
        const keys_bytes = std.mem.sliceAsBytes(blk.keys);
        const values_off = std.math.add(u64, offset, keys_bytes.len) catch return error.Overflow;
        try self.writeSlot(ssd, keys_bytes, offset);
        try self.writeSlot(ssd, std.mem.sliceAsBytes(blk.values), values_off);

        self.allocator.free(blk.keys);
        self.allocator.free(blk.values);
        blk.keys = &.{};
        blk.values = &.{};

        m.tier = .ssd;
        m.ssd_offset = offset;
        m.generation +%= 1;
        _ = self.ram_used.fetchSub(1, .monotonic);
        _ = self.demotions_ram_to_ssd.fetchAdd(1, .monotonic);

        std.log.debug("Demoted block {d} from RAM to SSD (offset: {d})", .{ block_id, offset });
    }

    /// Spill slot of an SSD block: file, offset, and slot length in f32s.
    const SpillSlot = struct { file: SsdFile, offset: u64, len: usize };

    /// Locate `block_id`'s spill. Caller must hold tier_lock.
    fn spillSlot(self: *const TieredKvCache, block_id: u32) RestoreError!SpillSlot {
        return .{
            .file = self.ssd_file orelse return error.SsdNotConfigured,
            .offset = self.meta[block_id].ssd_offset orelse return error.SsdBlockNotSpilled,
            .len = std.math.mul(usize, self.block_size, self.kv_dim) catch return error.OutOfMemory,
        };
    }

    /// Read a spill into freshly allocated keys and values. Caller owns them.
    fn readSpill(self: *TieredKvCache, slot: SpillSlot) RestoreError!KvF32View {
        const keys = try self.allocator.alloc(f32, slot.len);
        errdefer self.allocator.free(keys);
        const values = try self.allocator.alloc(f32, slot.len);
        errdefer self.allocator.free(values);
        const keys_bytes = std.mem.sliceAsBytes(keys);
        const values_off = std.math.add(u64, slot.offset, keys_bytes.len) catch return error.Overflow;
        try self.readSlot(slot.file, keys_bytes, slot.offset);
        try self.readSlot(slot.file, std.mem.sliceAsBytes(values), values_off);
        return .{ .keys = keys, .values = values };
    }

    /// Install restored K/V on an SSD block and move it to RAM.
    /// Caller must hold tier_lock.
    fn installRestored(self: *TieredKvCache, block_id: u32, kv: KvF32View) void {
        self.blocks[block_id].keys = kv.keys;
        self.blocks[block_id].values = kv.values;
        self.meta[block_id].tier = .ram;
        self.meta[block_id].last_access_ms = milliTimestamp();
        _ = self.ram_used.fetchAdd(1, .monotonic);
        std.log.debug("Promoted block {d} from SSD to RAM", .{block_id});
    }

    /// Restore SSD block to RAM tier, reading under the lock.
    /// Validates the slot before allocating, so a failed promote leaves the
    /// block on SSD with no dangling slices. Caller must hold tier_lock.
    fn promoteFromSsdInner(self: *TieredKvCache, block_id: u32) RestoreError!void {
        if (self.meta[block_id].tier != .ssd) return; // Already promoted by another thread
        const kv = try self.readSpill(try self.spillSlot(block_id));
        self.installRestored(block_id, kv);
    }

    /// Promote SSD→RAM with I/O outside tier_lock so the prefetcher worker
    /// does not freeze alloc/free/promote for the duration of pread.
    /// Concurrent promoters of the same block: loser discards its buffers.
    pub fn promoteFromSsd(self: *TieredKvCache, block_id: u32) RestoreError!void {
        const slot, const generation = blk: {
            self.lockTier();
            defer self.unlockTier();
            if (self.meta[block_id].tier != .ssd) return;
            break :blk .{ try self.spillSlot(block_id), self.meta[block_id].generation };
        };

        const kv = try self.readSpill(slot);

        self.lockTier();
        defer self.unlockTier();
        // Drop the read if another promoter won, or the block was freed (and
        // possibly reallocated and spilled again to the same slot) while we
        // read: the bytes would belong to the previous owner.
        const m = self.meta[block_id];
        if (m.tier != .ssd or m.generation != generation) {
            self.allocator.free(kv.keys);
            self.allocator.free(kv.values);
            return;
        }
        self.installRestored(block_id, kv);
    }

    /// Free a block and return to appropriate tier free list.
    /// Free lists are pre-allocated to tier capacity in init(), so append cannot fail.
    pub fn freeBlock(self: *TieredKvCache, block_id: u32) void {
        self.lockTier();
        defer self.unlockTier();
        self.freeBlockInner(block_id);
    }

    /// Free without acquiring tier_lock. Caller must hold tier_lock.
    /// Guards against double-free: checks full-list overflow and per-block
    /// scan of the appropriate free list in debug mode (mirrors PagedKvCache).
    fn freeBlockInner(self: *TieredKvCache, block_id: u32) void {
        std.debug.assert(block_id < self.blocks.len);

        // Full-list guard: all blocks already free across all tiers.
        const total_free = self.vram_free_list.items.len + self.ram_free_list.items.len + self.ssd_free_list.items.len;
        if (total_free >= self.blocks.len) {
            std.log.err("freeBlockInner: free lists full, double-free of block {d}", .{block_id});
            return;
        }

        const blk = &self.blocks[block_id];
        if (blk.ref_count == 0) {
            std.log.err("freeBlockInner: double-free of block {d} (ref_count==0)", .{block_id});
            return;
        }

        // Debug-mode per-block double-free check: scan ALL tier free lists (tier
        // may have changed since previous free due to promotion/demotion).
        if (builtin.mode.runtimeSafety()) {
            const lists = [_]struct { []const u8, []const u32 }{
                .{ "vram", self.vram_free_list.items },
                .{ "ram", self.ram_free_list.items },
                .{ "ssd", self.ssd_free_list.items },
            };
            for (lists) |l| {
                if (std.mem.findScalar(u32, l[1], block_id) != null) {
                    std.log.err("freeBlockInner: block {d} already on {s} free list (double-free)", .{ block_id, l[0] });
                    return;
                }
            }
        }

        const m = &self.meta[block_id];
        blk.ref_count = 0;
        blk.used = 0;
        m.generation +%= 1;
        m.access_count = 0;

        switch (m.tier) {
            .vram => {
                _ = self.vram_used.fetchSub(1, .monotonic);
                self.vram_free_list.appendAssumeCapacity(block_id);
            },
            .ram => {
                _ = self.ram_used.fetchSub(1, .monotonic);
                self.ram_free_list.appendAssumeCapacity(block_id);
            },
            .ssd => {
                // The spill slot still holds the released sequence's keys and
                // values. Drop the offset so the next allocation of this block
                // takes the fresh-backing path instead of promoting stale KV
                // into a block that belongs to a different request.
                m.ssd_offset = null;
                self.ssd_free_list.appendAssumeCapacity(block_id);
            },
        }
    }

    /// Restore an SSD block outside `tier_lock`, re-acquiring the lock before
    /// returning. Caller must hold `tier_lock` on entry with `meta[block_id].tier == .ssd`.
    /// On error, `tier_lock` is released before returning. On success, `tier_lock`
    /// is held again and the caller re-checks `meta[block_id].tier` (it may now be
    /// `.ram`, `.vram`, or a newer `.ssd` generation if concurrently re-spilled).
    fn restoreSsdUnlocked(self: *TieredKvCache, block_id: u32) RestoreError!void {
        const slot = self.spillSlot(block_id) catch |err| {
            self.unlockTier();
            return err;
        };
        const generation = self.meta[block_id].generation;
        self.unlockTier();

        const kv = try self.readSpill(slot);

        self.lockTier();
        const m = self.meta[block_id];
        if (m.tier != .ssd or m.generation != generation) {
            self.allocator.free(kv.keys);
            self.allocator.free(kv.values);
            return;
        }
        self.installRestored(block_id, kv);
    }

    /// Promote block from RAM or SSD to VRAM tier.
    ///
    /// RAM→VRAM is a tier tag change, no data movement. Physical memory is
    /// shared between CPU and GPU, so "RAM" and "VRAM" are the same memory.
    /// Backends use zero-copy access (Metal newBufferWithBytesNoCopy,
    /// CUDA cuMemAllocManaged, Vulkan HOST_VISIBLE|DEVICE_LOCAL).
    ///
    /// SSD→VRAM promotion requires two steps:
    /// 1. Restore SSD block to RAM (outside `tier_lock`, with `generation` ABA guard)
    /// 2. Promote RAM block to VRAM (tier tag change under `tier_lock`)
    ///
    /// If VRAM is full, evicts coldest VRAM block to make room.
    pub fn promoteToVram(self: *TieredKvCache, block_id: u32) PromoteError!void {
        self.lockTier();
        while (true) {
            switch (self.meta[block_id].tier) {
                .vram => {
                    self.unlockTier();
                    return;
                },
                .ssd => {
                    // Releases tier_lock on error; re-acquires it on success.
                    try self.restoreSsdUnlocked(block_id);
                    continue;
                },
                .ram => {
                    self.retagRamToVram(block_id) catch |err| {
                        self.unlockTier();
                        return err;
                    };
                    self.unlockTier();
                    std.log.debug("Promoted block {d} to VRAM", .{block_id});
                    return;
                },
            }
        }
    }

    /// Re-tag a RAM block as VRAM, demoting the coldest other VRAM block when
    /// that takes VRAM over budget. The target leaves RAM before any victim is
    /// chosen, so a full RAM tier never spills the block being promoted to SSD.
    /// On error the target is back in RAM. Caller must hold tier_lock.
    fn retagRamToVram(self: *TieredKvCache, block_id: u32) PromoteError!void {
        const m = &self.meta[block_id];
        std.debug.assert(m.tier == .ram);
        m.tier = .vram;
        _ = self.ram_used.fetchSub(1, .monotonic);
        _ = self.vram_used.fetchAdd(1, .monotonic);
        errdefer {
            m.tier = .ram;
            _ = self.vram_used.fetchSub(1, .monotonic);
            _ = self.ram_used.fetchAdd(1, .monotonic);
        }
        // Budget check on usage, not the free list: its length can be non-zero
        // even when usage has reached the budget due to tier migrations.
        if (self.vram_used.load(.monotonic) > self.vram_block_count) {
            const evicted = try self.demoteToRam(block_id);
            std.log.debug("Evicted block {d} to make room for promotion of {d}", .{ evicted, block_id });
        }
        m.last_access_ms = milliTimestamp();
        m.access_count +|= 1;
    }

    /// Batch promote multiple blocks to VRAM under one lock acquisition for
    /// in-memory promotions; releases `tier_lock` across any SSD `readSpill`.
    ///
    /// Steady state (every block already on VRAM, the common case once a
    /// table is promoted) returns after the probe without per-block work or
    /// the access restamp `retagRamToVram` does on a real promotion: the
    /// scheduler calls this per request per decode step, so skipping restamp
    /// keeps lock hold minimal. A block demoted after the probe is still
    /// promoted on the next step's call.
    pub fn batchPromoteToVram(self: *TieredKvCache, block_ids: []const u32) PromoteError!void {
        // The probe runs under tier_lock: the prefetcher thread mutates
        // tier/ref_count under the same lock, so an unlocked needsPromotion
        // read races demoteToRam/retagRamToVram writes (TSan-confirmed).
        // The probe is a few loads and shares the lock hold with RAM retags.
        self.lockTier();
        var all_resident = true;
        for (block_ids) |bid| {
            if (!self.needsPromotion(bid)) continue;
            all_resident = false;
            break;
        }
        if (all_resident) {
            self.unlockTier();
            return;
        }

        // Promote in order so each restored SSD block leaves RAM before later
        // SSD blocks are read, avoiding spurious spills from inflating ram_used.
        var idx: usize = 0;
        while (idx < block_ids.len) {
            const bid = block_ids[idx];
            switch (self.meta[bid].tier) {
                .vram => idx += 1,
                .ssd => try self.restoreSsdUnlocked(bid),
                .ram => {
                    self.retagRamToVram(bid) catch |err| {
                        self.unlockTier();
                        return err;
                    };
                    idx += 1;
                },
            }
        }
        self.unlockTier();
    }

    /// Restore every SSD block in `block_table` to RAM and return the block
    /// array for `PagedKvView.initView(block_table, blocks, block_size,
    /// kv_dim, seq_len)`, so one sequence can attend across many tiered
    /// blocks through `sdpaPaged` like a `PagedKvCache` sequence.
    ///
    /// Releases `tier_lock` across each SSD `readSpill` and re-validates
    /// `generation` on re-entry.
    ///
    /// The slice lives as long as the cache. Each listed block's K/V stay
    /// valid until that block is freed or spilled to SSD; a spill happens only
    /// inside `promoteToVram`/`batchPromoteToVram` with RAM full, so callers
    /// must not promote other blocks between this call and the attention
    /// that reads the view. The prefetch worker only restores SSD blocks and
    /// never invalidates a resident one.
    /// Errors: `RestoreError`; blocks restored before the failure stay restored.
    pub fn residentBlocks(self: *TieredKvCache, block_table: []const u32) RestoreError![]const CacheBlock {
        self.lockTier();
        var idx: usize = 0;
        while (idx < block_table.len) {
            const id = block_table[idx];
            std.debug.assert(id < self.blocks.len);
            if (self.meta[id].tier == .ssd) {
                try self.restoreSsdUnlocked(id);
                continue;
            }
            idx += 1;
        }
        self.unlockTier();
        return self.blocks;
    }

    /// Check if block needs promotion before use in attention.
    ///
    /// Returns true if block is allocated (ref_count > 0) and in a lower tier than VRAM.
    /// Unallocated blocks in lower tiers are on free lists and must not be promoted.
    /// Caller must hold `tier_lock` (prefetch worker and scheduler both mutate `tier`).
    pub fn needsPromotion(self: *const TieredKvCache, block_id: u32) bool {
        if (block_id >= self.blocks.len) return false;
        return self.blocks[block_id].ref_count > 0 and self.meta[block_id].tier != .vram;
    }

    /// Cumulative demotion counts since init, for metrics publication.
    /// Monotonic and lock-free: readers take a torn pair at worst, and each
    /// counter only ever grows.
    pub fn demotionCounts(self: *const TieredKvCache) struct { vram_to_ram: u64, ram_to_ssd: u64 } {
        return .{
            .vram_to_ram = self.demotions_vram_to_ram.load(.monotonic),
            .ram_to_ssd = self.demotions_ram_to_ssd.load(.monotonic),
        };
    }

    /// Snapshot this block's key/value slices under `tier_lock`.
    ///
    /// The prefetch worker assigns `keys`/`values` when promoting SSD→RAM, so a
    /// torn slice (new pointer, old length) would send attention through freed
    /// or empty memory. The returned slices stay valid until this block is
    /// demoted (scheduler, not the prefetcher) or the cache is destroyed.
    pub fn keysValues(self: *TieredKvCache, block_id: u32) KvF32View {
        std.debug.assert(block_id < self.blocks.len);
        self.lockTier();
        defer self.unlockTier();
        const b = self.blocks[block_id];
        return .{ .keys = b.keys, .values = b.values };
    }
};

test "TieredKvCache init and deinit" {
    const allocator = std.testing.allocator;
    var cache = try TieredKvCache.initIo(allocator, std.testing.io, 2, 4, 4, 2, 0, 16, null);
    defer cache.deinit();
    try std.testing.expectEqual(@as(usize, 4), cache.vram_block_count);
    try std.testing.expectEqual(@as(usize, 2), cache.ram_block_count);
    try std.testing.expectEqual(@as(usize, 0), cache.ssd_block_count);
    try std.testing.expectEqual(@as(usize, 0), cache.vram_used.load(.monotonic));
}

test "keysValues matches locked block slices and drops the lock" {
    const allocator = std.testing.allocator;
    var cache = try TieredKvCache.initIo(allocator, std.testing.io, 1, 2, 2, 0, 0, 16, null);
    defer cache.deinit();

    const b0 = try cache.allocBlock();
    const kv = cache.keysValues(b0);
    try std.testing.expectEqual(cache.blocks[b0].keys.ptr, kv.keys.ptr);
    try std.testing.expectEqual(cache.blocks[b0].keys.len, kv.keys.len);
    try std.testing.expectEqual(cache.blocks[b0].values.ptr, kv.values.ptr);
    try std.testing.expectEqual(@as(u32, 0), cache.tier_lock.load(.monotonic));
}

test "TieredKvCache allocBlock returns VRAM first" {
    const allocator = std.testing.allocator;
    var cache = try TieredKvCache.initIo(allocator, std.testing.io, 1, 2, 2, 2, 0, 16, null);
    defer cache.deinit();

    const b0 = try cache.allocBlock();
    try std.testing.expectEqual(BlockTier.vram, cache.meta[b0].tier);
    try std.testing.expectEqual(@as(usize, 1), cache.vram_used.load(.monotonic));

    const b1 = try cache.allocBlock();
    try std.testing.expectEqual(BlockTier.vram, cache.meta[b1].tier);
    try std.testing.expectEqual(@as(usize, 2), cache.vram_used.load(.monotonic));

    // Free both
    cache.freeBlock(b0);
    cache.freeBlock(b1);
    try std.testing.expectEqual(@as(usize, 0), cache.vram_used.load(.monotonic));
}

test "TieredKvCache allocBlock falls back to RAM when VRAM full" {
    const allocator = std.testing.allocator;
    // 1 VRAM block, 1 RAM block, no SSD
    var cache = try TieredKvCache.initIo(allocator, std.testing.io, 1, 2, 1, 1, 0, 16, null);
    defer cache.deinit();

    const b0 = try cache.allocBlock();
    try std.testing.expectEqual(BlockTier.vram, cache.meta[b0].tier);
    try std.testing.expectEqual(@as(u64, 0), cache.demotionCounts().vram_to_ram);

    // VRAM full: the next alloc takes the RAM free list and leaves b0 in
    // VRAM. Re-tagging b0 would free no VRAM slot, only move it to RAM.
    const b1 = try cache.allocBlock();
    try std.testing.expectEqual(BlockTier.ram, cache.meta[b1].tier);
    try std.testing.expectEqual(BlockTier.vram, cache.meta[b0].tier);
    try std.testing.expectEqual(@as(usize, 1), cache.vram_used.load(.monotonic));
    try std.testing.expectEqual(@as(usize, 1), cache.ram_used.load(.monotonic));
    try std.testing.expectEqual(@as(u64, 0), cache.demotionCounts().vram_to_ram);
    try std.testing.expectEqual(@as(u64, 0), cache.demotionCounts().ram_to_ssd);

    cache.freeBlock(b0);
    cache.freeBlock(b1);
}

test "TieredKvCache demotion counts start at zero and never decrement" {
    const allocator = std.testing.allocator;
    var cache = try TieredKvCache.initIo(allocator, std.testing.io, 1, 2, 2, 2, 0, 16, null);
    defer cache.deinit();

    const counts = cache.demotionCounts();
    try std.testing.expectEqual(@as(u64, 0), counts.vram_to_ram);
    try std.testing.expectEqual(@as(u64, 0), counts.ram_to_ssd);

    _ = try cache.allocBlock();
    _ = try cache.allocBlock();
    const b2 = try cache.allocBlock();
    try std.testing.expectEqual(@as(u64, 0), cache.demotionCounts().vram_to_ram);
    // Promoting into a full VRAM tier demotes the coldest VRAM block. That
    // demotion is the only in-band signal of VRAM pressure, so it is counted:
    // the per-event log line is debug-level and gone in ReleaseFast.
    try cache.promoteToVram(b2);
    const after = cache.demotionCounts();
    try std.testing.expectEqual(@as(u64, 1), after.vram_to_ram);
    try std.testing.expectEqual(@as(u64, 0), after.ram_to_ssd);
}

test "TieredKvCache needsPromotion" {
    const allocator = std.testing.allocator;
    // 2 VRAM + 3 RAM blocks so we always have a spare unallocated RAM block
    var cache = try TieredKvCache.initIo(allocator, std.testing.io, 1, 2, 2, 3, 0, 16, null);
    defer cache.deinit();

    // VRAM block does not need promotion
    const b0 = try cache.allocBlock();
    try std.testing.expect(!cache.needsPromotion(b0));

    // Allocate remaining VRAM
    const b1 = try cache.allocBlock();
    try std.testing.expect(!cache.needsPromotion(b1));

    // Exhaust VRAM, next alloc falls back to RAM
    const b2 = try cache.allocBlock();
    try std.testing.expectEqual(BlockTier.ram, cache.meta[b2].tier);
    // Allocated RAM block needs promotion
    try std.testing.expect(cache.needsPromotion(b2));

    // Block 2 (first RAM block, still on free list) must NOT need promotion
    // because it has ref_count = 0 (unallocated).
    try std.testing.expect(!cache.needsPromotion(2));

    cache.freeBlock(b0);
    cache.freeBlock(b1);
    cache.freeBlock(b2);
}

test "TieredKvCache freeBlock returns to correct tier" {
    const allocator = std.testing.allocator;
    var cache = try TieredKvCache.initIo(allocator, std.testing.io, 1, 2, 2, 1, 0, 16, null);
    defer cache.deinit();

    const initial_vram_free = cache.vram_free_list.items.len;
    const b0 = try cache.allocBlock();
    try std.testing.expectEqual(initial_vram_free - 1, cache.vram_free_list.items.len);

    cache.freeBlock(b0);
    try std.testing.expectEqual(initial_vram_free, cache.vram_free_list.items.len);
    try std.testing.expectEqual(@as(u32, 0), cache.blocks[b0].ref_count);
}

test "TieredKvCache lockTier and unlockTier" {
    const allocator = std.testing.allocator;
    var cache = try TieredKvCache.initIo(allocator, std.testing.io, 1, 2, 2, 1, 0, 16, null);
    defer cache.deinit();

    cache.lockTier();
    try std.testing.expectEqual(@as(u32, 1), cache.tier_lock.load(.monotonic));
    cache.unlockTier();
    try std.testing.expectEqual(@as(u32, 0), cache.tier_lock.load(.monotonic));
}

test "TieredKvCache access_count increments on promote" {
    const allocator = std.testing.allocator;
    var cache = try TieredKvCache.initIo(allocator, std.testing.io, 1, 2, 2, 2, 0, 16, null);
    defer cache.deinit();

    const b0 = try cache.allocBlock();
    const b1 = try cache.allocBlock();
    _ = b0;
    _ = b1;

    // Allocate a RAM block
    const b2 = try cache.allocBlock();
    try std.testing.expectEqual(BlockTier.ram, cache.meta[b2].tier);

    // Promote b2 to VRAM should increment access_count
    try cache.promoteToVram(b2);
    try std.testing.expectEqual(BlockTier.vram, cache.meta[b2].tier);
    try std.testing.expectEqual(@as(u32, 1), cache.meta[b2].access_count);
}

test "TieredKvCache batchPromoteToVram all-resident is a no-op" {
    const allocator = std.testing.allocator;
    var cache = try TieredKvCache.initIo(allocator, std.testing.io, 1, 2, 2, 1, 0, 16, null);
    defer cache.deinit();

    // allocBlock serves VRAM first, so both blocks are resident already.
    const b0 = try cache.allocBlock();
    const b1 = try cache.allocBlock();
    // Stamp far past so any restamp on the fast path would be visible.
    cache.meta[b0].last_access_ms = -9_000;
    cache.meta[b1].last_access_ms = -9_000;
    const counts0 = cache.meta[b0].access_count;
    const counts1 = cache.meta[b1].access_count;
    const vram_before = cache.vram_used.load(.monotonic);
    const ram_before = cache.ram_used.load(.monotonic);

    try cache.batchPromoteToVram(&.{ b0, b1 });

    try std.testing.expectEqual(BlockTier.vram, cache.meta[b0].tier);
    try std.testing.expectEqual(BlockTier.vram, cache.meta[b1].tier);
    try std.testing.expectEqual(counts0, cache.meta[b0].access_count);
    try std.testing.expectEqual(counts1, cache.meta[b1].access_count);
    try std.testing.expectEqual(@as(i64, -9_000), cache.meta[b0].last_access_ms);
    try std.testing.expectEqual(@as(i64, -9_000), cache.meta[b1].last_access_ms);
    try std.testing.expectEqual(vram_before, cache.vram_used.load(.monotonic));
    try std.testing.expectEqual(ram_before, cache.ram_used.load(.monotonic));
}

test "TieredKvCache batchPromoteToVram empty list" {
    const allocator = std.testing.allocator;
    var cache = try TieredKvCache.initIo(allocator, std.testing.io, 1, 2, 2, 1, 0, 16, null);
    defer cache.deinit();

    const vram_before = cache.vram_used.load(.monotonic);
    const ram_before = cache.ram_used.load(.monotonic);
    try cache.batchPromoteToVram(&[_]u32{});
    try std.testing.expectEqual(vram_before, cache.vram_used.load(.monotonic));
    try std.testing.expectEqual(ram_before, cache.ram_used.load(.monotonic));
}

test "TieredKvCache block_bytes calculation" {
    const allocator = std.testing.allocator;
    var cache = try TieredKvCache.initIo(allocator, std.testing.io, 1, 4, 2, 1, 0, 16, null);
    defer cache.deinit();
    // block_bytes = kv_dim * block_size * sizeof(f32) * 2 = 4 * 16 * 4 * 2 = 512
    try std.testing.expectEqual(@as(usize, 4 * 16 * 4 * 2), cache.block_bytes);
}

test "TieredKvCache SSD round-trip preserves data" {
    const allocator = std.testing.allocator;
    // Use PID-based unique name to avoid collisions between parallel test runs.
    var path_buf: [128]u8 = undefined;
    const ssd_path = std.mem.print(&path_buf, "test_ssd_{d}.tmp", .{std.c.getpid()}) catch unreachable;

    // 0 VRAM, 1 RAM, 1 SSD, first allocBlock goes to RAM
    var cache = try TieredKvCache.initIo(allocator, std.testing.io, 1, 4, 0, 1, 1, 16, ssd_path);
    defer {
        cache.deinit();
        deleteSpill(std.testing.io, ssd_path);
    }

    const b0 = try cache.allocBlock();
    try std.testing.expectEqual(BlockTier.ram, cache.meta[b0].tier);
    try std.testing.expectEqual(@as(usize, 1), cache.ram_used.load(.monotonic));

    // Write known pattern to block keys and values
    const slot_size = @as(usize, cache.block_size) * cache.kv_dim;
    for (0..slot_size) |i| {
        cache.blocks[b0].keys[i] = @floatFromInt(i + 1);
        cache.blocks[b0].values[i] = @floatFromInt(i + 100);
    }

    // Demote to SSD: writes data to file, frees RAM backing
    try cache.demoteToSsd(b0);
    try std.testing.expectEqual(BlockTier.ssd, cache.meta[b0].tier);
    try std.testing.expectEqual(@as(usize, 0), cache.ram_used.load(.monotonic));
    try std.testing.expectEqual(@as(usize, 0), cache.blocks[b0].keys.len);

    // Promote from SSD: reads data from file, allocates new RAM backing
    try cache.promoteFromSsd(b0);
    try std.testing.expectEqual(BlockTier.ram, cache.meta[b0].tier);
    try std.testing.expectEqual(@as(usize, 1), cache.ram_used.load(.monotonic));

    // Verify data survived the round-trip
    for (0..slot_size) |i| {
        try std.testing.expectEqual(@as(f32, @floatFromInt(i + 1)), cache.blocks[b0].keys[i]);
        try std.testing.expectEqual(@as(f32, @floatFromInt(i + 100)), cache.blocks[b0].values[i]);
    }

    cache.freeBlock(b0);
}

test "reopening a stale spill from an unclean shutdown truncates and resizes it" {
    const allocator = std.testing.allocator;
    var path_buf: [128]u8 = undefined;
    const ssd_path = std.mem.print(&path_buf, "test_ssd_stale_{d}.tmp", .{std.c.getpid()}) catch unreachable;
    defer deleteSpill(std.testing.io, ssd_path);

    // Simulate a crashed run: spill file left behind with larger content.
    {
        var f = try std.Io.Dir.cwd().createFile(std.testing.io, ssd_path, .{ .read = true, .truncate = true });
        defer f.close(std.testing.io);
        const filler: [8192]u8 = @splat(0xAB);
        try f.writePositionalAll(std.testing.io, &filler, 0);
    }

    // New init with 1 SSD block of 512 bytes must not keep the 8192-byte
    // stale file: openSpill truncates via setLength, so blocks reduced
    // after a crash cannot resurrect bytes past the new size.
    var cache = try TieredKvCache.initIo(allocator, std.testing.io, 1, 4, 0, 0, 1, 16, ssd_path);
    defer cache.deinit();
    const stat = try cache.ssd_file.?.stat(std.testing.io);
    try std.testing.expectEqual(@as(u64, 512), stat.size);
}

test "freed SSD slot is not resurrected with a stale spill" {
    const allocator = std.testing.allocator;
    var path_buf: [128]u8 = undefined;
    const ssd_path = std.mem.print(&path_buf, "test_ssd_free_{d}.tmp", .{std.c.getpid()}) catch unreachable;

    // 0 VRAM, 0 RAM, 1 SSD: every allocation comes off the SSD free list.
    var cache = try TieredKvCache.initIo(allocator, std.testing.io, 1, 4, 0, 0, 1, 16, ssd_path);
    defer {
        cache.deinit();
        deleteSpill(std.testing.io, ssd_path);
    }

    const b0 = try cache.allocBlock();
    @memset(cache.blocks[b0].keys, 7.0);
    try cache.demoteToSsd(b0);
    cache.freeBlock(b0);

    // Same physical block, handed out again: it must come back as fresh
    // uninitialized RAM backing, not the spill of the sequence that just
    // released it.
    const b1 = try cache.allocBlock();
    try std.testing.expectEqual(b0, b1);
    try std.testing.expectEqual(@as(?u64, null), cache.meta[b1].ssd_offset);
    try std.testing.expectEqual(@as(usize, 16 * 4), cache.blocks[b1].keys.len);
    try std.testing.expectEqual(BlockTier.ram, cache.meta[b1].tier);

    cache.freeBlock(b1);
}

test "promoteToVram from SSD frees each buffer once when the values allocation fails" {
    var failing = std.testing.FailingAllocator.init(std.testing.allocator, .{});
    var path_buf: [128]u8 = undefined;
    const ssd_path = std.mem.print(&path_buf, "test_ssd_oom_{d}.tmp", .{std.c.getpid()}) catch unreachable;
    var cache = try TieredKvCache.initIo(failing.allocator(), std.testing.io, 1, 4, 1, 1, 1, 16, ssd_path);
    defer cache.deinit();

    const b0 = try cache.allocBlock();
    cache.meta[b0].tier = .ram;
    _ = cache.vram_used.fetchSub(1, .monotonic);
    _ = cache.ram_used.fetchAdd(1, .monotonic);
    try cache.demoteToSsd(b0);
    // The keys allocation succeeds, the values allocation fails.
    failing.fail_index = failing.alloc_index + 1;
    try std.testing.expectError(error.OutOfMemory, cache.promoteToVram(b0));
    try std.testing.expectEqual(BlockTier.ssd, cache.meta[b0].tier);
    failing.fail_index = std.math.maxInt(usize);
    cache.freeBlock(b0);
}

test "TieredKvCache.init removes the spill file when a later allocation fails" {
    var path_buf: [128]u8 = undefined;
    const ssd_path = std.mem.print(&path_buf, "test_ssd_init_oom_{d}.tmp\x00", .{std.c.getpid()}) catch unreachable;
    const path = ssd_path[0 .. ssd_path.len - 1];
    // The block and meta arrays, three free lists, then the first VRAM block's keys:
    // fail there, after the spill file exists.
    var failing = std.testing.FailingAllocator.init(std.testing.allocator, .{ .fail_index = 5 });
    try std.testing.expectError(error.OutOfMemory, TieredKvCache.initIo(failing.allocator(), std.testing.io, 1, 4, 1, 1, 1, 16, path));
    try std.testing.expect(std.c.access(@ptrCast(ssd_path.ptr), std.c.F_OK) != 0);
}

test "residentBlocks gives one paged view across VRAM, RAM and spilled blocks" {
    var path_buf: [128]u8 = undefined;
    const ssd_path = std.mem.print(&path_buf, "test_ssd_view_{d}.tmp", .{std.c.getpid()}) catch unreachable;
    const block_size: u16 = 4;
    const kv_dim: usize = 2;
    // 1 VRAM, 1 RAM, 1 SSD: a three-block sequence lands on all three lists.
    var cache = try TieredKvCache.initIo(std.testing.allocator, std.testing.io, 1, kv_dim, 1, 1, 1, block_size, ssd_path);
    defer cache.deinit();

    const table = [_]u32{ try cache.allocBlock(), try cache.allocBlock(), try cache.allocBlock() };
    try std.testing.expectEqual(BlockTier.vram, cache.meta[table[0]].tier);
    try std.testing.expectEqual(BlockTier.ram, cache.meta[table[1]].tier);
    const seq_len: usize = 2 * block_size + 1;

    const write = view.PagedKvView.initView(&table, cache.blocks, block_size, kv_dim, seq_len);
    for (0..seq_len + 1) |pos| {
        for (0..kv_dim) |d| {
            write.keyPtrMut(pos)[d] = @floatFromInt(pos * 10 + d);
            write.valuePtrMut(pos)[d] = -@as(f32, @floatFromInt(pos * 10 + d));
        }
    }
    // The middle block goes to SSD and loses its backing.
    cache.lockTier();
    try cache.demoteToSsd(table[1]);
    cache.unlockTier();
    try std.testing.expectEqual(@as(usize, 0), cache.blocks[table[1]].keys.len);

    const blocks = try cache.residentBlocks(&table);
    try std.testing.expect(cache.meta[table[1]].tier != .ssd);
    const read = view.PagedKvView.initView(&table, blocks, block_size, kv_dim, seq_len);
    for (0..seq_len + 1) |pos| {
        for (0..kv_dim) |d| {
            try std.testing.expectEqual(@as(f32, @floatFromInt(pos * 10 + d)), read.keyPtr(pos)[d]);
            try std.testing.expectEqual(-@as(f32, @floatFromInt(pos * 10 + d)), read.valuePtr(pos)[d]);
        }
    }
    for (table) |b| cache.freeBlock(b);
}

test "promoteToVram does not spill the block it is promoting" {
    var path_buf: [128]u8 = undefined;
    const ssd_path = std.mem.print(&path_buf, "test_ssd_self_{d}.tmp", .{std.c.getpid()}) catch unreachable;
    // 1 VRAM, 1 RAM, 1 SSD.
    var cache = try TieredKvCache.initIo(std.testing.allocator, std.testing.io, 1, 4, 1, 1, 1, 16, ssd_path);
    defer cache.deinit();

    // b0 fills VRAM, b1 lands in RAM, and both tiers are full.
    const b0 = try cache.allocBlock();
    const b1 = try cache.allocBlock();
    try std.testing.expectEqual(BlockTier.vram, cache.meta[b0].tier);
    try std.testing.expectEqual(BlockTier.ram, cache.meta[b1].tier);
    // b1 is the only (so the coldest) RAM block: promoting it must not
    // first spill it to SSD. b0 is demoted to make room.
    try cache.promoteToVram(b1);
    try std.testing.expectEqual(BlockTier.vram, cache.meta[b1].tier);
    try std.testing.expectEqual(@as(usize, 16 * 4), cache.blocks[b1].keys.len);
    try std.testing.expectEqual(BlockTier.ram, cache.meta[b0].tier);
    try std.testing.expectEqual(@as(usize, 1), cache.vram_used.load(.monotonic));
    try std.testing.expectEqual(@as(usize, 1), cache.ram_used.load(.monotonic));

    try cache.batchPromoteToVram(&.{b0});
    try std.testing.expectEqual(BlockTier.vram, cache.meta[b0].tier);
    try std.testing.expectEqual(@as(usize, 16 * 4), cache.blocks[b0].keys.len);
    try std.testing.expectEqual(BlockTier.ram, cache.meta[b1].tier);
    try std.testing.expectEqual(@as(usize, 1), cache.vram_used.load(.monotonic));
    try std.testing.expectEqual(@as(usize, 1), cache.ram_used.load(.monotonic));
    cache.freeBlock(b0);
    cache.freeBlock(b1);
}

test "fuzz: all tiered functions" {
    try std.testing.fuzz({}, struct {
        fn f(_: void, smith: *std.testing.Smith) !void {
            const allocator = std.testing.allocator;

            // --- BlockTier enum ---
            const tier_val = smith.valueWithHash(u8, 0) % 3;
            const tier: BlockTier = @fromBackingInt(@intCast(tier_val));
            _ = @backingInt(tier);

            // --- TieredBlock struct fields ---
            var tb: TieredBlock = undefined;
            tb.tier = .ram;
            tb.access_count = smith.valueWithHash(u32, 1);
            tb.last_access_ms = smith.valueWithHash(i64, 2);
            tb.ssd_offset = null;
            std.debug.assert(tb.tier == .ram);

            // --- TieredKvCache: init, lockTier, unlockTier, allocBlock, freeBlock, needsPromotion, promoteToVram, batchPromoteToVram, promoteFromSsd, deinit ---
            const vram_ct = @as(usize, smith.valueWithHash(u4, 3) % 5) + 2; // 2..6
            const ram_ct = @as(usize, smith.valueWithHash(u4, 4) % 4) + 1; // 1..4
            const kv_dim: usize = @as(usize, smith.valueWithHash(u4, 5) % 4) + 1; // 1..4
            const block_size: u16 = @as(u16, smith.valueWithHash(u4, 6) % 4) + 1; // 1..4

            var cache = TieredKvCache.initIo(allocator, std.testing.io, 1, kv_dim, vram_ct, ram_ct, 0, block_size, null) catch return;
            defer cache.deinit();

            // lockTier / unlockTier
            cache.lockTier();
            std.debug.assert(cache.tier_lock.load(.monotonic) == 1);
            cache.unlockTier();
            std.debug.assert(cache.tier_lock.load(.monotonic) == 0);

            // allocBlock, fill VRAM
            const n_alloc = smith.valueWithHash(u8, 7) % @as(u8, @intCast(vram_ct + ram_ct));
            var alloc_ids: [10]u32 = undefined;
            var alloc_count: usize = 0;
            for (0..n_alloc) |_| {
                const bid = cache.allocBlock() catch break;
                std.debug.assert(bid < cache.blocks.len);
                alloc_ids[alloc_count] = bid;
                alloc_count += 1;
                if (alloc_count >= 10) break;
            }

            // needsPromotion on allocated blocks
            for (alloc_ids[0..alloc_count]) |bid| {
                const needs = cache.needsPromotion(bid);
                if (cache.meta[bid].tier == .vram) {
                    std.debug.assert(!needs);
                }
            }

            // promoteToVram, promote any RAM blocks. No SSD tier is configured
            // and RAM-to-VRAM promotion allocates nothing, so the only errors
            // left are eviction failures from counter drift: propagate them
            // instead of swallowing the invariant break this fuzz exists to catch.
            for (alloc_ids[0..alloc_count]) |bid| {
                if (cache.meta[bid].tier == .ram) {
                    try cache.promoteToVram(bid);
                }
            }

            // batchPromoteToVram, empty and non-empty
            try cache.batchPromoteToVram(&[_]u32{});
            if (alloc_count > 0) {
                try cache.batchPromoteToVram(alloc_ids[0..alloc_count]);
            }

            // promoteFromSsd on a non-SSD block is a no-op (early return).
            if (alloc_count > 0) {
                try cache.promoteFromSsd(alloc_ids[0]);
            }

            // freeBlock
            for (alloc_ids[0..alloc_count]) |bid| {
                cache.freeBlock(bid);
            }

            // Verify counters after freeing all
            std.debug.assert(cache.vram_used.load(.monotonic) == 0);
            std.debug.assert(cache.ram_used.load(.monotonic) == 0);
        }
    }.f, .{});
}

test "promoteToVram and batchPromoteToVram restore SSD blocks and release tier_lock" {
    var path_buf: [128]u8 = undefined;
    const ssd_path = std.mem.print(&path_buf, "test_ssd_promote_vram_{d}.tmp", .{std.c.getpid()}) catch unreachable;
    var cache = try TieredKvCache.initIo(std.testing.allocator, std.testing.io, 1, 4, 2, 1, 2, 8, ssd_path);
    defer {
        cache.deinit();
        deleteSpill(std.testing.io, ssd_path);
    }

    const b0 = try cache.allocBlock();
    const b1 = try cache.allocBlock();
    const slot_size = @as(usize, cache.block_size) * cache.kv_dim;
    for (0..slot_size) |i| {
        cache.blocks[b0].keys[i] = @floatFromInt(i + 1);
        cache.blocks[b0].values[i] = @floatFromInt(i + 200);
        cache.blocks[b1].keys[i] = @floatFromInt(i + 50);
        cache.blocks[b1].values[i] = @floatFromInt(i + 300);
    }

    // Move both blocks to SSD.
    cache.lockTier();
    cache.meta[b0].tier = .ram;
    cache.meta[b1].tier = .ram;
    _ = cache.vram_used.fetchSub(2, .monotonic);
    _ = cache.ram_used.fetchAdd(2, .monotonic);
    try cache.demoteToSsd(b0);
    try cache.demoteToSsd(b1);
    cache.unlockTier();

    try cache.promoteToVram(b0);
    try std.testing.expectEqual(@as(u32, 0), cache.tier_lock.load(.monotonic));
    try std.testing.expectEqual(BlockTier.vram, cache.meta[b0].tier);

    try cache.batchPromoteToVram(&.{ b0, b1 });
    try std.testing.expectEqual(@as(u32, 0), cache.tier_lock.load(.monotonic));
    try std.testing.expectEqual(BlockTier.vram, cache.meta[b1].tier);

    for (0..slot_size) |i| {
        try std.testing.expectEqual(@as(f32, @floatFromInt(i + 1)), cache.blocks[b0].keys[i]);
        try std.testing.expectEqual(@as(f32, @floatFromInt(i + 200)), cache.blocks[b0].values[i]);
        try std.testing.expectEqual(@as(f32, @floatFromInt(i + 50)), cache.blocks[b1].keys[i]);
        try std.testing.expectEqual(@as(f32, @floatFromInt(i + 300)), cache.blocks[b1].values[i]);
    }

    cache.freeBlock(b0);
    cache.freeBlock(b1);
}
