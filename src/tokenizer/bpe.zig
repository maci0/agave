//! Byte-level BPE tokenizer supporting BPE, SPM, and SPM-no-dummy modes.

const std = @import("std");
const Allocator = std.mem.Allocator;
const tok_iface = @import("tokenizer.zig");
const TokenizerIface = tok_iface.Tokenizer;
const TokenizerKind = @import("tokenizer.zig").TokenizerKind;

const merge_key_buf_size: usize = 512;
const max_spm_token_len: usize = 64;
/// SPM word-initial marker: U+2581 LOWER ONE EIGHTH BLOCK (▁), UTF-8 encoded.
const spm_prefix = "\xe2\x96\x81";
/// Default Qwen EOS token ID, used when tokenizer.json doesn't specify one.
const qwen_default_eos_id: u32 = 151645;
/// Default Qwen BOS token ID, used when tokenizer.json doesn't specify one.
const qwen_default_bos_id: u32 = 151643;
/// Max bytes per cached BPE segment (longer segments skip the cache).
const max_word_cache_seg_bytes: usize = 4096;
/// Cap on word_cache entries to bound memory in long-lived --serve processes.
const max_word_cache_entries: usize = 8192;
/// Cap on the heap owned by word_cache keys and values. Entry count alone is a
/// weak bound: a 4096-byte segment costs a 4096-byte key plus up to 4 bytes per
/// token id, so the entry cap admits well over 100 MiB of pretoken heap.
const max_word_cache_bytes: usize = 32 * 1024 * 1024;
/// Linked-list node index sentinel used by the heap-based BPE merger.
const bpe_none: u32 = std.math.maxInt(u32);
/// UTF-8 start bytes that registered special tokens may begin with.
const special_scan_needles = [_]u8{ '<', '[' };
/// Sentinel in `unicode_to_byte` for codepoints with no byte mapping.
/// Wider than u8 so byte 0xFF, which legitimately maps, stays distinct.
const bpe_no_byte: u16 = 0x1FF;

/// One special token for longest-match scans (sorted longest-first after load).
const SpecialTok = struct {
    text: []const u8,
    id: u32,
};

/// SPM encode trie node: longest-match is found by walking bytes until a
/// missing child instead of trying every length. Nodes are stored in an
/// arena slice.
const SpmTrieNode = struct {
    child_head: u32 = bpe_none,
    token_id: u32 = bpe_none,
};

/// One child edge of an `SpmTrieNode`.
const SpmTrieChild = struct {
    byte: u8,
    next: u32,
    node: u32,
};

/// SPM longest-match index: byte trie over vocab tokens. Lookups walk bytes
/// until a missing child, then use the deepest token seen: O(match length)
/// instead of one hash per length tried. Built once by `loadFromGGUFSpm`, then
/// read-only, so concurrent encodes need no lock.
const SpmTrie = struct {
    nodes: std.ArrayList(SpmTrieNode) = .empty,
    children: std.ArrayList(SpmTrieChild) = .empty,
    built: bool = false,

    fn deinit(self: *SpmTrie, allocator: Allocator) void {
        self.nodes.deinit(allocator);
        self.children.deinit(allocator);
    }

    fn build(self: *SpmTrie, allocator: Allocator, vocab: []const []const u8, token_to_id: *const std.StringHashMap(u32)) !void {
        std.debug.assert(!self.built);
        try self.nodes.append(allocator, .{});
        for (vocab) |tok| {
            var node_idx: u32 = 0;
            var i: usize = 0;
            while (i < tok.len) : (i += 1) {
                const b = tok[i];
                var found: bool = false;
                var cur = self.nodes.items[node_idx].child_head;
                while (cur != bpe_none) {
                    const child = self.children.items[cur];
                    if (child.byte == b) {
                        node_idx = child.node;
                        found = true;
                        break;
                    }
                    cur = child.next;
                }
                if (!found) {
                    const new_idx: u32 = @intCast(self.nodes.items.len);
                    try self.nodes.append(allocator, .{});
                    const entry_idx: u32 = @intCast(self.children.items.len);
                    try self.children.append(allocator, .{ .byte = b, .next = self.nodes.items[node_idx].child_head, .node = new_idx });
                    self.nodes.items[node_idx].child_head = entry_idx;
                    node_idx = new_idx;
                }
            }
            if (token_to_id.get(tok)) |id| {
                self.nodes.items[node_idx].token_id = id;
            }
        }
        self.built = true;
    }

    /// Longest token id matching a prefix of `text`, or null.
    fn longestMatch(self: *const SpmTrie, text: []const u8, max_reach: usize) ?struct { len: usize, id: u32 } {
        const limit = @min(max_reach, text.len);
        var node_idx: u32 = 0;
        var best_len: usize = 0;
        var best_id: u32 = bpe_none;
        var i: usize = 0;
        while (i < limit) : (i += 1) {
            const b = text[i];
            var child_idx = self.nodes.items[node_idx].child_head;
            var next_node: u32 = bpe_none;
            while (child_idx != bpe_none) {
                const child = self.children.items[child_idx];
                if (child.byte == b) {
                    next_node = child.node;
                    break;
                }
                child_idx = child.next;
            }
            if (next_node == bpe_none) break;
            node_idx = next_node;
            const tok_id = self.nodes.items[node_idx].token_id;
            if (tok_id != bpe_none) {
                best_len = i + 1;
                best_id = tok_id;
            }
        }
        if (best_id == bpe_none) return null;
        return .{ .len = best_len, .id = best_id };
    }
};

/// Lazy-invalidated BPE merge candidate. `left_gen`/`right_gen` detect stale
/// heap entries after a neighbor merge rewrites a node's piece.
const BpeHeapItem = struct {
    pri: u32,
    left: u32,
    right: u32,
    left_gen: u32,
    right_gen: u32,
};

fn bpeHeapOrder(_: void, a: BpeHeapItem, b: BpeHeapItem) std.math.Order {
    // Match findBestMerge: lower numeric priority wins; leftmost pair on ties.
    if (a.pri != b.pri) return std.math.order(a.pri, b.pri);
    return std.math.order(a.left, b.left);
}

const BpeHeap = std.PriorityQueue(BpeHeapItem, void, bpeHeapOrder);

// ── GPT-2 byte-to-unicode mapping ranges (OpenAI BPE specification) ──
/// First printable ASCII codepoint (maps 1:1 in GPT-2 byte encoder).
const gpt2_printable_min: u8 = 33; // '!'
/// Last printable ASCII codepoint (maps 1:1 in GPT-2 byte encoder).
const gpt2_printable_max: u8 = 126; // '~'
/// Start of Latin-1 Supplement passthrough range (maps 1:1 in GPT-2 byte encoder).
const gpt2_latin1_min: u8 = 161; // '¡'
/// End of first Latin-1 Supplement passthrough sub-range (soft hyphen excluded).
const gpt2_latin1_mid: u8 = 172; // '¬'
/// Start of second Latin-1 Supplement passthrough sub-range (after soft hyphen).
const gpt2_latin1_resume: u8 = 174; // '®'

/// Errors from `BpeTokenizer.loadFromGGUF` and `loadFromGGUFSpm`: more than
/// `maxInt(u32)` vocab entries or merges, an empty SPM vocab, or allocation.
pub const LoadError = Allocator.Error || error{ VocabTooLarge, EmptyVocab };

/// Byte-level BPE tokenizer supporting both BPE (with merges) and SPM (greedy longest-match) modes.
pub const BpeTokenizer = struct {
    token_to_id: std.StringHashMap(u32),
    id_to_token: std.ArrayList([]const u8) = .empty,
    special_tokens: std.StringHashMap(u32),
    /// Dense longest-first copy of `special_tokens` for encode scans. Avoids
    /// hashing and iterator overhead at every `'<'` / `'['` in the prompt.
    special_list: std.ArrayList(SpecialTok) = .empty,
    /// Special-token ids sorted ascending, for O(log n) `isSpecialId`.
    /// Built by `sortSpecialList` after loading.
    special_ids_sorted: std.ArrayList(u32) = .empty,
    spm_trie: SpmTrie = .{},
    merge_map: std.StringHashMap(u32),
    byte_to_unicode: [256][]const u8 = @splat(&.{}),
    /// Reverse GPT-2 mapping by codepoint (0..=255 passthrough, 256..511 the
    /// remapped range), `bpe_no_byte` when unmapped. Array lookup replaces a
    /// string hash per decoded char on the batch-decode path.
    unicode_to_byte: [512]u16 = @splat(bpe_no_byte),
    byte_mappings_init: bool = false,
    vocab_size: u32 = 0,
    /// SPM id for a byte with no token and no `<0xNN>` piece: the vocab's `<unk>`, else 0.
    unk_token_id: u32 = 0,
    eos_token_id: u32 = qwen_default_eos_id,
    bos_token_id: u32 = qwen_default_bos_id,
    tok_kind: TokenizerKind = .bpe,
    allocator: Allocator,
    // Owned memory for duped strings
    owned_strings: std.ArrayList([]const u8) = .empty,
    // Word-level BPE cache: maps pretoken bytes → token ID slice.
    // Avoids re-running bytesToUnicode + applyBpe for recurring words.
    // Keys and values are owned by this allocator.
    // Atomic spinlock guards concurrent encode from server connection threads
    // (Zig 0.16 Mutex lives on Io; tokenizer has no Io context).
    word_cache: std.StringHashMapUnmanaged([]u32) = .empty,
    /// Heap owned by word_cache keys plus values, tracked so the entry cap
    /// cannot be the only bound on memory. Guarded by word_cache_lock.
    word_cache_bytes: usize = 0,
    word_cache_lock: std.atomic.Value(u8) = .init(0),

    /// Return the generic Tokenizer interface backed by this BPE tokenizer.
    pub fn tokenizer(self: *BpeTokenizer) TokenizerIface {
        return .{ .ptr = self, .vtable = &tok_vtable };
    }
    const tok_vtable = TokenizerIface.VTable{
        .encode = @ptrCast(&tokEncode),
        .decode = @ptrCast(&tokDecode),
        .get_vocab_size = @ptrCast(&tokGetVocabSize),
        .get_vocab_texts = @ptrCast(&tokGetVocabTexts),
        .decode_one = @ptrCast(&tokDecodeOne),
    };
    fn tokEncode(self: *BpeTokenizer, text: []const u8) tok_iface.TokenizerError![]u32 {
        return switch (self.tok_kind) {
            .bpe => self.encode(text),
            .spm => self.encodeSpm(text),
            .spm_no_dummy => self.encodeSpmNoDummy(text),
        };
    }
    fn tokDecode(self: *BpeTokenizer, tokens: []const u32) tok_iface.TokenizerError![]u8 {
        return switch (self.tok_kind) {
            .spm, .spm_no_dummy => self.decodeSpm(tokens),
            .bpe => self.decode(tokens),
        };
    }
    fn tokDecodeOne(self: *BpeTokenizer, token_id: u32, buf: []u8) ?[]const u8 {
        return self.decodeOne(token_id, buf);
    }
    fn tokGetVocabSize(self: *BpeTokenizer) u32 {
        return self.vocab_size;
    }
    fn tokGetVocabTexts(self: *BpeTokenizer) []const []const u8 {
        return self.id_to_token.items;
    }

    /// True when `id` is one of the tokenizer's special tokens (chat-template
    /// markers such as <|im_start|> or <start_of_turn>). Consults the loaded
    /// special-token table rather than assuming specials occupy the top of the
    /// ID range, which does not hold for every vocab (e.g. Gemma's
    /// <start_of_turn> sits at 105). Binary search over the sorted special
    /// ids: called once per prompt token when seeding suffix matching, so
    /// O(log n) replaces a linear scan per token.
    pub fn isSpecialId(self: *const BpeTokenizer, id: u32) bool {
        const ids = self.special_ids_sorted.items;
        var lo: usize = 0;
        var hi: usize = ids.len;
        while (lo < hi) {
            const mid = lo + (hi - lo) / 2;
            if (ids[mid] < id) {
                lo = mid + 1;
            } else if (ids[mid] > id) {
                hi = mid;
            } else {
                return true;
            }
        }
        // Fall back to the unsorted list if the sorted index was not built
        // (specials registered after load, tests that skip both loaders).
        if (ids.len == 0) {
            for (self.special_list.items) |st| {
                if (st.id == id) return true;
            }
        }
        return false;
    }

    /// Create a new BPE tokenizer. Caller must call deinit() when done.
    pub fn init(allocator: Allocator) BpeTokenizer {
        return .{
            .token_to_id = std.StringHashMap(u32).init(allocator),
            .special_tokens = std.StringHashMap(u32).init(allocator),
            .merge_map = std.StringHashMap(u32).init(allocator),
            .allocator = allocator,
        };
    }

    fn lockWordCache(self: *BpeTokenizer) void {
        while (self.word_cache_lock.cmpxchgWeak(0, 1, .acquire, .monotonic) != null) {
            std.atomic.spinLoopHint();
        }
    }

    fn unlockWordCache(self: *BpeTokenizer) void {
        self.word_cache_lock.store(0, .release);
    }

    /// Heap cost of one word_cache entry: its owned key plus its id slice.
    fn wordCacheEntryBytes(key: []const u8, value: []const u32) usize {
        return key.len + value.len * @sizeOf(u32);
    }

    /// Drop one arbitrary word_cache entry. Called under `word_cache_lock`
    /// when the map is at `max_word_cache_entries` so a long-lived --serve
    /// process can still admit newly hot segments instead of freezing on
    /// the first 8192 unique pretokens.
    fn evictOneWordCacheEntry(self: *BpeTokenizer) void {
        var it = self.word_cache.iterator();
        const entry = it.next() orelse return;
        const old_key = entry.key_ptr.*;
        const old_val = entry.value_ptr.*;
        const freed = BpeTokenizer.wordCacheEntryBytes(old_key, old_val);
        _ = self.word_cache.remove(old_key);
        self.allocator.free(old_key);
        self.allocator.free(old_val);
        self.word_cache_bytes -|= freed;
    }

    /// Evict until `incoming` bytes fit under `max_word_cache_bytes`. Returns
    /// false when a single entry is larger than the whole budget and can never
    /// be admitted, so the caller skips caching rather than thrashing.
    /// Caller must hold `word_cache_lock`.
    fn evictWordCacheToFit(self: *BpeTokenizer, incoming: usize) bool {
        if (incoming > max_word_cache_bytes) return false;
        while (self.word_cache_bytes + incoming > max_word_cache_bytes) {
            const before = self.word_cache.count();
            self.evictOneWordCacheEntry();
            if (self.word_cache.count() == before) return false;
        }
        return true;
    }

    /// Free all owned memory (vocab, merges, byte mappings).
    pub fn deinit(self: *BpeTokenizer) void {
        // Free byte_to_unicode mappings allocated by initByteMappings
        if (self.byte_mappings_init) {
            for (&self.byte_to_unicode) |s| {
                // Only free heap-allocated slices (allocated via self.allocator in initByteMappings).
                if (s.len > 0) self.allocator.free(s);
            }
        }
        self.token_to_id.deinit();
        self.id_to_token.deinit(self.allocator);
        self.special_tokens.deinit();
        self.special_list.deinit(self.allocator);
        self.special_ids_sorted.deinit(self.allocator);
        self.spm_trie.deinit(self.allocator);
        self.merge_map.deinit();
        for (self.owned_strings.items) |s| self.allocator.free(s);
        self.owned_strings.deinit(self.allocator);
        // Free word cache: keys and values are both owned.
        self.lockWordCache();
        defer self.unlockWordCache();
        var it = self.word_cache.iterator();
        while (it.next()) |entry| {
            self.allocator.free(entry.key_ptr.*);
            self.allocator.free(entry.value_ptr.*);
        }
        self.word_cache.deinit(self.allocator);
        self.word_cache_bytes = 0;
    }

    /// Duplicate `s` into owned memory and track it for cleanup in `deinit`.
    fn own(self: *BpeTokenizer, s: []const u8) ![]const u8 {
        const d = try self.allocator.dupe(u8, s);
        errdefer self.allocator.free(d);
        try self.owned_strings.append(self.allocator, d);
        return d;
    }

    /// Record a special token in both the lookup map and the scan list.
    fn registerSpecial(self: *BpeTokenizer, tok: []const u8, id: u32) !void {
        try self.special_tokens.put(tok, id);
        try self.special_list.append(self.allocator, .{ .text = tok, .id = id });
    }

    /// Longest-first order so the first match at a position is the longest.
    /// Also rebuilds the sorted-id index for `isSpecialId`. Allocation
    /// failure here leaves older ids in place and `isSpecialId` falls back
    /// to a scan; loading must not fail over an optimization index.
    fn sortSpecialList(self: *BpeTokenizer) void {
        std.mem.sort(SpecialTok, self.special_list.items, {}, struct {
            fn less(_: void, a: SpecialTok, b: SpecialTok) bool {
                return a.text.len > b.text.len;
            }
        }.less);
        self.special_ids_sorted.clearRetainingCapacity();
        self.special_ids_sorted.ensureTotalCapacity(self.allocator, self.special_list.items.len) catch return;
        for (self.special_list.items) |st| self.special_ids_sorted.appendAssumeCapacity(st.id);
        std.mem.sort(u32, self.special_ids_sorted.items, {}, std.sort.asc(u32));
    }

    /// Longest special token starting at `pos`, or null. `special_list` is
    /// longest-first, so the first match wins.
    fn matchSpecialAt(self: *const BpeTokenizer, text: []const u8, pos: usize) ?SpecialTok {
        const remain = text.len - pos;
        if (remain == 0) return null;
        for (self.special_list.items) |st| {
            if (st.text.len > remain) continue;
            if (std.mem.eql(u8, text[pos..][0..st.text.len], st.text)) return st;
        }
        return null;
    }

    /// Composite key for zero-copy lookup in `merge_map` (stored as `"a\x00b"`).
    const MergePair = struct {
        a: []const u8,
        b: []const u8,
    };

    /// Hash/eql adapter matching `std.hash_map.StringContext` for `"a\x00b"` keys.
    const MergePairContext = struct {
        pub fn hash(_: @This(), k: MergePair) u64 {
            var h = std.hash.Wyhash.init(0);
            h.update(k.a);
            const sep = [1]u8{0};
            h.update(&sep);
            h.update(k.b);
            return h.final();
        }

        pub fn eql(_: @This(), k: MergePair, stored: []const u8) bool {
            if (k.a.len >= stored.len) return false;
            if (stored.len - k.a.len - 1 != k.b.len) return false;
            if (stored[k.a.len] != 0) return false;
            return std.mem.eql(u8, stored[0..k.a.len], k.a) and
                std.mem.eql(u8, stored[k.a.len + 1 ..], k.b);
        }
    };

    /// Merge-rule priority for adjacent pieces `a`,`b`, or null if none.
    fn mergePriority(self: *const BpeTokenizer, a: []const u8, b: []const u8) ?u32 {
        const kl = std.math.add(usize, std.math.add(usize, a.len, 1) catch return null, b.len) catch return null;
        if (kl > merge_key_buf_size) return null;
        return self.merge_map.getAdapted(MergePair{ .a = a, .b = b }, MergePairContext{});
    }

    /// One GPT-2 unicode char to byte. Mapped codepoints (0..512) read the
    /// array; unmapped ASCII passes through; anything else is '?', matching
    /// the former hash-lookup fallback byte for byte.
    fn unicodeCharByte(self: *const BpeTokenizer, uc: []const u8) u8 {
        var cp: u21 = 0;
        var valid = true;
        for (uc, 0..) |b, idx| {
            if (idx == 0) {
                if (b < 0x80) {
                    cp = b;
                } else if (b & 0xE0 == 0xC0) {
                    cp = b & 0x1F;
                } else if (b & 0xF0 == 0xE0) {
                    cp = b & 0x0F;
                } else if (b & 0xF8 == 0xF0) {
                    cp = b & 0x07;
                } else {
                    valid = false;
                }
            } else if (b & 0xC0 == 0x80) {
                cp = (cp << 6) | (b & 0x3F);
            } else {
                valid = false;
            }
        }
        if (valid and cp < self.unicode_to_byte.len and self.unicode_to_byte[cp] != bpe_no_byte) {
            return @intCast(self.unicode_to_byte[cp]);
        }
        if (uc.len == 1 and uc[0] < 128) return uc[0];
        return '?';
    }

    /// True when `s` points into the original `chars` buffer range.
    fn pieceIsOrig(s: []const u8, orig_lo: usize, orig_hi: usize) bool {
        const p = @intFromPtr(s.ptr);
        return p >= orig_lo and p < orig_hi;
    }

    /// Build the GPT-2 byte↔unicode lookup tables (`byte_to_unicode` / `unicode_to_byte`).
    /// Idempotent, subsequent calls are no-ops. On error, partially-allocated
    /// entries are freed and `byte_mappings_init` is reset so the caller can retry.
    fn initByteMappings(self: *BpeTokenizer) !void {
        if (self.byte_mappings_init) return;
        self.byte_mappings_init = true;
        errdefer {
            self.unicode_to_byte = @splat(bpe_no_byte);
            for (&self.byte_to_unicode) |*s| {
                if (s.len > 0) {
                    self.allocator.free(s.*);
                    s.* = &.{};
                }
            }
            self.byte_mappings_init = false;
        }
        var unicode_start: u21 = 256;
        for (0..256) |b| {
            const byte: u8 = @intCast(b);
            var cp: u21 = undefined;
            if ((byte >= gpt2_printable_min and byte <= gpt2_printable_max)) {
                self.byte_to_unicode[b] = try self.allocator.dupe(u8, &[_]u8{byte});
                cp = byte;
            } else if ((byte >= gpt2_latin1_min and byte <= gpt2_latin1_mid) or byte >= gpt2_latin1_resume) {
                // 2-byte UTF-8 for codepoints 161-255
                var buf: [2]u8 = undefined;
                buf[0] = 0xC0 | (byte >> 6);
                buf[1] = 0x80 | (byte & 0x3F);
                self.byte_to_unicode[b] = try self.allocator.dupe(u8, &buf);
                cp = byte;
            } else {
                // Map to unicode_start++
                var buf: [3]u8 = undefined;
                cp = unicode_start;
                unicode_start += 1;
                if (cp < 0x800) {
                    buf[0] = @intCast(0xC0 | (cp >> 6));
                    buf[1] = @intCast(0x80 | (cp & 0x3F));
                    self.byte_to_unicode[b] = try self.allocator.dupe(u8, buf[0..2]);
                } else {
                    buf[0] = @intCast(0xE0 | (cp >> 12));
                    buf[1] = @intCast(0x80 | ((cp >> 6) & 0x3F));
                    buf[2] = @intCast(0x80 | (cp & 0x3F));
                    self.byte_to_unicode[b] = try self.allocator.dupe(u8, buf[0..3]);
                }
            }
            self.unicode_to_byte[cp] = byte;
        }
    }

    /// Map raw bytes to their GPT-2 unicode representations.
    /// Returns a caller-owned UTF-8 slice that must be freed with `self.allocator`.
    fn bytesToUnicode(self: *const BpeTokenizer, text: []const u8) ![]u8 {
        var total: usize = 0;
        for (text) |byte| total += self.byte_to_unicode[byte].len;
        const result = try self.allocator.alloc(u8, total);
        var pos: usize = 0;
        for (text) |byte| {
            const m = self.byte_to_unicode[byte];
            @memcpy(result[pos..][0..m.len], m);
            pos += m.len;
        }
        return result;
    }

    /// Reverse the GPT-2 unicode mapping for one token's text into `out`
    /// (capacity must hold the token text length: each unicode-mapped unit
    /// decodes to one byte, so output ≤ text len, and `?` fallbacks are
    /// one byte per unit). Returns bytes written. Mirrors the batch
    /// char-walk exactly so single-pass decode matches the old two-pass one.
    fn unicodeTokenToBytes(self: *const BpeTokenizer, text: []const u8, out: []u8) usize {
        var n: usize = 0;
        var i: usize = 0;
        while (i < text.len) {
            var char_len: usize = std.unicode.utf8ByteSequenceLength(text[i]) catch 1;
            if (i + char_len > text.len) char_len = 1;
            const uc = text[i .. i + char_len];
            out[n] = self.unicodeCharByte(uc);
            n += 1;
            i += char_len;
        }
        return n;
    }

    /// Split a UTF-8 string into individual codepoint slices (each pointing into `text`).
    /// Invalid lead bytes are treated as single-byte sequences.
    fn splitUtfChars(self: *const BpeTokenizer, text: []const u8) !std.ArrayList([]const u8) {
        var chars: std.ArrayList([]const u8) = .empty;
        try chars.ensureTotalCapacity(self.allocator, text.len);
        var i: usize = 0;
        while (i < text.len) {
            const raw_cl: usize = std.unicode.utf8ByteSequenceLength(text[i]) catch 1;
            const cl: usize = if (i + raw_cl > text.len) 1 else raw_cl;
            chars.appendAssumeCapacity(text[i .. i + cl]);
            i += cl;
        }
        return chars;
    }

    /// Scan adjacent token pairs and return the position and priority of the
    /// highest-priority (lowest numeric priority) merge. Returns `pos = -1`
    /// when no applicable merge exists. Uses a stack buffer for the merge key.
    fn findBestMerge(self: *const BpeTokenizer, tokens: []const []const u8) struct { pos: i32, priority: u32 } {
        var best_pos: i32 = -1;
        var best_pri: u32 = std.math.maxInt(u32);
        if (tokens.len < 2) return .{ .pos = -1, .priority = best_pri };
        for (0..tokens.len - 1) |i| {
            if (self.mergePriority(tokens[i], tokens[i + 1])) |pri| {
                if (pri < best_pri) {
                    best_pri = pri;
                    best_pos = @intCast(i);
                }
            }
        }
        return .{ .pos = best_pos, .priority = best_pri };
    }

    /// Iteratively apply BPE merges to a list of unicode character slices until
    /// no more merges are possible. Returns the merged token slices pointing
    /// directly into `unicode_text` (zero allocation or copy per merge).
    ///
    /// Uses a linked list of `{ start, len }` spans plus a min-heap of adjacent
    /// pairs so each merge is O(log n) rather than a full O(n) rescan. Same
    /// merge order as `findBestMerge` (lowest priority, leftmost on ties).
    /// `chars` must be contiguous, non-overlapping slices covering `unicode_text`
    /// in order (as produced by `splitUtfChars`).
    fn applyBpe(self: *const BpeTokenizer, unicode_text: []const u8, chars: []const []const u8) !std.ArrayList([]const u8) {
        var current: std.ArrayList([]const u8) = .empty;
        errdefer current.deinit(self.allocator);
        if (chars.len <= 1) {
            try current.appendSlice(self.allocator, chars);
            return current;
        }
        std.debug.assert(unicode_text.len <= std.math.maxInt(u32));

        const Node = struct {
            start: u32,
            len: u32,
            prev: u32,
            next: u32,
            live: bool,
            gen: u32,
        };
        const nodes = try self.allocator.alloc(Node, chars.len);
        defer self.allocator.free(nodes);

        var offset: u32 = 0;
        for (chars, 0..) |ch, i| {
            const idx: u32 = @intCast(i);
            const ch_len: u32 = @intCast(ch.len);
            std.debug.assert(ch.ptr == unicode_text.ptr + offset);
            nodes[i] = .{
                .start = offset,
                .len = ch_len,
                .prev = if (i == 0) bpe_none else idx - 1,
                .next = if (i + 1 == chars.len) bpe_none else idx + 1,
                .live = true,
                .gen = 0,
            };
            offset += ch_len;
        }
        std.debug.assert(offset == unicode_text.len);

        var heap = BpeHeap.initContext({});
        defer heap.deinit(self.allocator);
        try heap.ensureTotalCapacity(self.allocator, chars.len);

        var pair_i: usize = 0;
        while (pair_i + 1 < chars.len) : (pair_i += 1) {
            if (self.mergePriority(chars[pair_i], chars[pair_i + 1])) |pri| {
                try heap.push(self.allocator, .{
                    .pri = pri,
                    .left = @intCast(pair_i),
                    .right = @intCast(pair_i + 1),
                    .left_gen = 0,
                    .right_gen = 0,
                });
            }
        }

        while (heap.pop()) |item| {
            if (item.left >= nodes.len or item.right >= nodes.len) continue;
            const left = &nodes[item.left];
            const right = &nodes[item.right];
            if (!left.live or !right.live) continue;
            if (left.next != item.right) continue;
            if (left.gen != item.left_gen or right.gen != item.right_gen) continue;

            std.debug.assert(left.start + left.len == right.start);
            const merged_len = left.len + right.len;
            const merged = unicode_text[left.start..][0..merged_len];

            left.len = merged_len;
            left.gen += 1;
            right.live = false;
            const new_next = right.next;
            left.next = new_next;
            if (new_next != bpe_none) nodes[new_next].prev = item.left;

            if (left.prev != bpe_none) {
                const p = &nodes[left.prev];
                if (self.mergePriority(unicode_text[p.start..][0..p.len], merged)) |pri| {
                    try heap.push(self.allocator, .{
                        .pri = pri,
                        .left = left.prev,
                        .right = item.left,
                        .left_gen = p.gen,
                        .right_gen = left.gen,
                    });
                }
            }
            if (new_next != bpe_none) {
                const nxt = &nodes[new_next];
                if (self.mergePriority(merged, unicode_text[nxt.start..][0..nxt.len])) |pri| {
                    try heap.push(self.allocator, .{
                        .pri = pri,
                        .left = item.left,
                        .right = new_next,
                        .left_gen = left.gen,
                        .right_gen = nxt.gen,
                    });
                }
            }
        }

        try current.ensureTotalCapacity(self.allocator, chars.len);
        var nidx: u32 = 0;
        while (nidx != bpe_none) {
            const nd = nodes[nidx];
            if (nd.live) current.appendAssumeCapacity(unicode_text[nd.start..][0..nd.len]);
            nidx = nd.next;
        }
        return current;
    }

    /// Encode text to token IDs using byte-level BPE with merge rules.
    /// Word-level cache: segments seen before skip bytesToUnicode + applyBpe entirely.
    pub fn encode(self: *BpeTokenizer, text: []const u8) Allocator.Error![]u32 {
        if (text.len == 0) return try self.allocator.alloc(u32, 0);
        var result: std.ArrayList(u32) = .empty;
        errdefer result.deinit(self.allocator);
        // Upper bound on token count is text.len, but reserving all of it
        // over-allocates about 4x for typical text (multi-byte tokens). Start
        // at half and let ArrayList growth (doubling) cover the rare
        // byte-per-token worst case with one extra realloc.
        try result.ensureTotalCapacity(self.allocator, text.len / 2);

        // Split by special tokens, encoding each segment as found instead
        // of collecting segments first: the common case (no specials) is
        // one segment and paid two list allocations for nothing.
        var start: usize = 0;
        while (start < text.len) {
            var best_pos: usize = text.len;
            var best_len: usize = 0;
            var best_tok: ?[]const u8 = null;
            // Specials start with '<' or '['. Jump via indexOfAny (SIMD)
            // and match the dense longest-first list at each candidate.
            {
                var scan = start;
                while (scan < text.len) {
                    const rel = std.mem.findAny(u8, text[scan..], &special_scan_needles) orelse break;
                    scan += rel;
                    if (self.matchSpecialAt(text, scan)) |st| {
                        best_pos = scan;
                        best_len = st.text.len;
                        best_tok = st.text;
                        break;
                    }
                    scan += 1;
                }
            }
            if (best_tok != null and best_pos < text.len) {
                if (best_pos > start) try self.encodeSegment(&result, text[start..best_pos]);
                try self.encodeSegment(&result, text[best_pos..][0..best_len]);
                start = best_pos + best_len;
            } else {
                if (start < text.len) try self.encodeSegment(&result, text[start..]);
                break;
            }
        }

        return result.toOwnedSlice(self.allocator);
    }

    /// Encode one segment appending IDs to `result`: a special-token match
    /// appends its ID, anything else goes through the word cache / BPE.
    fn encodeSegment(self: *BpeTokenizer, result: *std.ArrayList(u32), seg: []const u8) Allocator.Error!void {
        if (self.special_tokens.get(seg)) |id| {
            try result.append(self.allocator, id);
            return;
        }
        // Byte-level BPE, check word cache first.
        self.lockWordCache();
        const cached_opt = self.word_cache.get(seg);
        if (cached_opt) |cached_ids| {
            // Copy data under lock so concurrent deinit cannot free the
            // slice between unlock and read. Stack buffer handles the
            // common case; oversized entries (>1024 tokens, extremely rare)
            // are duplicated under lock to avoid use-after-free.
            var tmp_ids: [1024]u32 = undefined;
            const n_ids = cached_ids.len;
            if (n_ids <= tmp_ids.len) {
                @memcpy(tmp_ids[0..n_ids], cached_ids);
                self.unlockWordCache();
                try result.appendSlice(self.allocator, tmp_ids[0..n_ids]);
            } else {
                // Allocate and copy under lock, the slice must not be
                // read after unlock (concurrent deinit could free it).
                const owned = self.allocator.dupe(u32, cached_ids) catch {
                    self.unlockWordCache();
                    return error.OutOfMemory;
                };
                self.unlockWordCache();
                defer self.allocator.free(owned);
                try result.appendSlice(self.allocator, owned);
            }
        } else {
            self.unlockWordCache();
            const unicode_text = try self.bytesToUnicode(seg);
            defer self.allocator.free(unicode_text);
            var chars = try self.splitUtfChars(unicode_text);
            defer chars.deinit(self.allocator);
            var bpe_tokens = try self.applyBpe(unicode_text, chars.items);
            defer bpe_tokens.deinit(self.allocator);
            // Collect IDs for this segment.
            const seg_start = result.items.len;
            for (bpe_tokens.items) |tok| {
                if (self.token_to_id.get(tok)) |id| {
                    try result.append(self.allocator, id);
                } else {
                    try result.append(self.allocator, 0); // unk
                }
            }
            // Store in cache: key = owned copy of seg, value = owned copy of IDs.
            const seg_ids = result.items[seg_start..];
            if (seg_ids.len > 0 and seg.len <= max_word_cache_seg_bytes) {
                self.lockWordCache();
                defer self.unlockWordCache();
                if (!self.word_cache.contains(seg)) {
                    if (self.word_cache.count() >= max_word_cache_entries) {
                        self.evictOneWordCacheEntry();
                    }
                    const owned_key = try self.allocator.dupe(u8, seg);
                    errdefer self.allocator.free(owned_key);
                    const owned_val = try self.allocator.dupe(u32, seg_ids);
                    errdefer self.allocator.free(owned_val);
                    if (self.evictWordCacheToFit(BpeTokenizer.wordCacheEntryBytes(owned_key, owned_val))) {
                        try self.word_cache.put(self.allocator, owned_key, owned_val);
                        self.word_cache_bytes += BpeTokenizer.wordCacheEntryBytes(owned_key, owned_val);
                    } else {
                        self.allocator.free(owned_key);
                        self.allocator.free(owned_val);
                    }
                }
            }
        }
    }

    /// Decode token IDs back to text using byte-level BPE mappings.
    /// Fused: each token's unicode chars map straight to output bytes, so
    /// batch decode (the per-request final decode in server.zig and main.zig)
    /// costs one allocation and no intermediate concatenation buffer. Each
    /// mapped unit decodes to one byte, so the summed token lengths bound
    /// the output. Char-walk and '?' fallback mirror `decodeOneBpe`.
    pub fn decode(self: *const BpeTokenizer, tokens: []const u32) Allocator.Error![]u8 {
        // Exact-size single allocation: the output length is not the
        // concatenated token-text length, because multi-byte unicode units
        // collapse to one byte each. Count units first (same char-walk the
        // decode below performs), then decode once into the exact buffer.
        // One allocation and no intermediate unicode copy, replacing the
        // old two-allocation decode; the counting pass is a cheap scan
        // over token texts with no hash lookups.
        var total: usize = 0;
        for (tokens) |id| {
            if (id >= self.id_to_token.items.len) continue;
            total += self.unicodeTokenByteCount(self.id_to_token.items[id]);
        }
        const result = try self.allocator.alloc(u8, total);
        errdefer self.allocator.free(result);
        var pos: usize = 0;
        for (tokens) |id| {
            if (id >= self.id_to_token.items.len) continue;
            const tok = self.id_to_token.items[id];
            pos += self.unicodeTokenToBytes(tok, result[pos..]);
        }
        std.debug.assert(pos == result.len);
        return result;
    }

    /// Number of bytes one token's unicode text decodes to, using the same
    /// char-walk as `unicodeTokenToBytes`.
    fn unicodeTokenByteCount(self: *const BpeTokenizer, text: []const u8) usize {
        _ = self;
        var n: usize = 0;
        var i: usize = 0;
        while (i < text.len) {
            var char_len: usize = std.unicode.utf8ByteSequenceLength(text[i]) catch 1;
            if (i + char_len > text.len) char_len = 1;
            n += 1;
            i += char_len;
        }
        return n;
    }

    /// Decode a single token ID into `buf` without allocating.
    /// Byte-for-byte equivalent to decoding a one-element slice via `decode`
    /// (BPE mode: reverse byte↔unicode mapping; SPM modes: `<0xNN>` hex-byte
    /// tokens and ▁→space). Returns a slice of `buf`, or null when the token
    /// is out of range or its text does not fit, callers then fall back to
    /// the allocating `decode`.
    pub fn decodeOne(self: *const BpeTokenizer, token_id: u32, buf: []u8) ?[]const u8 {
        if (token_id >= self.id_to_token.items.len) return null;
        const text = self.id_to_token.items[token_id];
        return switch (self.tok_kind) {
            .bpe => self.decodeOneBpe(text, buf),
            .spm, .spm_no_dummy => decodeOneSpm(text, buf),
        };
    }

    /// Allocation-free single-token reverse of the GPT-2 unicode mapping.
    /// Mirrors `unicodeToBytes` char-walk and fallback behavior exactly.
    fn decodeOneBpe(self: *const BpeTokenizer, text: []const u8, out: []u8) ?[]const u8 {
        var n: usize = 0;
        var i: usize = 0;
        while (i < text.len) {
            var char_len: usize = std.unicode.utf8ByteSequenceLength(text[i]) catch 1;
            if (i + char_len > text.len) char_len = 1;
            const uc = text[i .. i + char_len];
            if (n >= out.len) return null;
            out[n] = self.unicodeCharByte(uc);
            n += 1;
            i += char_len;
        }
        return out[0..n];
    }

    /// Allocation-free single-token SPM decode: mirrors the per-token branch
    /// of `decodeSpm` (`<0xNN>` hex-byte tokens, ▁ → space, raw copy).
    fn decodeOneSpm(text: []const u8, out: []u8) ?[]const u8 {
        // Handle <0xNN> hex-byte tokens, emit raw byte.
        if (text.len == 6 and text[0] == '<' and text[1] == '0' and text[2] == 'x' and text[5] == '>') {
            if (std.fmt.parseUnsigned(u8, text[3..5], 16)) |byte| {
                if (out.len < 1) return null;
                out[0] = byte;
                return out[0..1];
            } else |_| {}
        }
        // Replace ▁ (U+2581) with space; copy the rest verbatim.
        var n: usize = 0;
        var i: usize = 0;
        while (i < text.len) {
            if (i + spm_prefix.len <= text.len and std.mem.eql(u8, text[i..][0..spm_prefix.len], spm_prefix)) {
                if (n >= out.len) return null;
                out[n] = ' ';
                n += 1;
                i += spm_prefix.len;
            } else {
                const remaining = text[i..];
                const next = std.mem.find(u8, remaining, spm_prefix) orelse remaining.len;
                if (n + next > out.len) return null;
                @memcpy(out[n..][0..next], remaining[0..next]);
                n += next;
                i += next;
            }
        }
        return out[0..n];
    }

    /// Load vocabulary and merge rules from GGUF-embedded tokenizer data.
    pub fn loadFromGGUF(self: *BpeTokenizer, vocab: []const []const u8, merges: []const []const u8, eos_id: u32) LoadError!void {
        self.eos_token_id = eos_id;
        // Reject vocab/merge counts that overflow u32 (token IDs are u32).
        const vocab_len: u32 = std.math.cast(u32, vocab.len) orelse return error.VocabTooLarge;
        const merges_len: u32 = std.math.cast(u32, merges.len) orelse return error.VocabTooLarge;
        // Pre-allocate maps to avoid repeated rehashing during bulk insert.
        try self.token_to_id.ensureTotalCapacity(vocab_len);
        try self.id_to_token.ensureTotalCapacity(self.allocator, vocab.len);
        try self.merge_map.ensureTotalCapacity(merges_len);
        var special_count: usize = 0;
        for (vocab, 0..) |tok, i| {
            const id: u32 = std.math.cast(u32, i) orelse break;
            const owned_tok = try self.own(tok);
            try self.token_to_id.put(owned_tok, id);
            try self.id_to_token.append(self.allocator, owned_tok);
            if (tok.len > 0 and ((tok[0] == '<' and tok[tok.len - 1] == '>') or
                (tok[0] == '[' and tok[tok.len - 1] == ']')))
            {
                special_count += 1;
                if (std.mem.find(u8, tok, "im_start") != null or std.mem.find(u8, tok, "im_end") != null) {
                    std.log.info("[bpe] Found ChatML special token: '{s}' = {}", .{ tok, i });
                }
                try self.registerSpecial(owned_tok, id);
            }
        }
        self.sortSpecialList();
        self.vocab_size = vocab_len;
        std.log.info("[bpe] Loaded {} special tokens from GGUF vocab. Token 10='{s}', Token 11='{s}'", .{ special_count, if (10 < self.id_to_token.items.len) self.id_to_token.items[10] else "", if (11 < self.id_to_token.items.len) self.id_to_token.items[11] else "" });
        var priority: u32 = 0;
        for (merges) |merge_line| {
            if (merge_line.len == 0 or merge_line[0] == '#') continue;
            const sp = std.mem.find(u8, merge_line, " ") orelse continue;
            const first = merge_line[0..sp];
            const second = merge_line[sp + 1 ..];
            var key_buf: [merge_key_buf_size]u8 = undefined;
            const kl1 = std.math.add(usize, first.len, 1) catch continue;
            const key_len = std.math.add(usize, kl1, second.len) catch continue;
            if (key_len > key_buf.len) continue;
            @memcpy(key_buf[0..first.len], first);
            key_buf[first.len] = 0;
            @memcpy(key_buf[first.len + 1 ..][0..second.len], second);
            const key = try self.own(key_buf[0..key_len]);
            if (!self.merge_map.contains(key)) {
                try self.merge_map.put(key, priority);
            }
            priority += 1;
        }
        try self.initByteMappings();
    }

    /// Load vocabulary from GGUF for SPM-style tokenizer (no merges).
    /// Uses greedy longest-match encoding instead of BPE merges. Builds the
    /// longest-match trie here so concurrent encodes only read it.
    /// Errors: `EmptyVocab`, `VocabTooLarge`, `OutOfMemory`.
    pub fn loadFromGGUFSpm(self: *BpeTokenizer, vocab: []const []const u8, eos_id: u32) LoadError!void {
        self.eos_token_id = eos_id;
        // An empty vocab leaves no in-range id for the unknown-byte fallback.
        if (vocab.len == 0) return error.EmptyVocab;
        // Reject vocab counts that overflow u32 (token IDs are u32).
        const vocab_len: u32 = std.math.cast(u32, vocab.len) orelse return error.VocabTooLarge;
        // Pre-allocate maps to avoid repeated rehashing during bulk insert.
        try self.token_to_id.ensureTotalCapacity(vocab_len);
        try self.id_to_token.ensureTotalCapacity(self.allocator, vocab.len);
        var special_count: usize = 0;
        for (vocab, 0..) |tok, i| {
            const id: u32 = std.math.cast(u32, i) orelse break;
            const owned_tok = try self.own(tok);
            try self.token_to_id.put(owned_tok, id);
            try self.id_to_token.append(self.allocator, owned_tok);
            if (tok.len > 0 and ((tok[0] == '<' and tok[tok.len - 1] == '>') or
                (tok[0] == '[' and tok[tok.len - 1] == ']')))
            {
                special_count += 1;
                try self.registerSpecial(owned_tok, id);
            }
        }
        self.sortSpecialList();
        self.vocab_size = vocab_len;
        self.unk_token_id = self.token_to_id.get("<unk>") orelse 0;
        try self.spm_trie.build(self.allocator, self.id_to_token.items, &self.token_to_id);
        std.log.info("[bpe] Loaded {} special tokens from GGUF vocab (SPM mode)", .{special_count});
        // No merges for SPM, encode uses greedy longest match
        // No byte mappings needed, SPM tokens are raw UTF-8
    }

    /// Greedy longest-match encoding for SPM tokenizers (no BPE merges).
    /// Spaces are consumed and represented as ▁ (U+2581) prefix on the following
    /// word, matching the SentencePiece convention the model was trained with.
    /// A dummy ▁ prefix is prepended to the input (add_dummy_prefix=true).
    /// Longest match is answered by a byte trie over the vocab, so each token
    /// costs O(match length) instead of one hash per length tried.
    pub fn encodeSpm(self: *BpeTokenizer, text: []const u8) Allocator.Error![]u32 {
        return self.encodeSpmInner(text, true);
    }

    /// Like encodeSpm but without add_dummy_prefix, used by tokenizers
    /// (like Gemma) where ▁ prefix only appears for actual spaces.
    pub fn encodeSpmNoDummy(self: *BpeTokenizer, text: []const u8) Allocator.Error![]u32 {
        return self.encodeSpmInner(text, false);
    }

    fn encodeSpmInner(self: *BpeTokenizer, text: []const u8, add_dummy_prefix: bool) ![]u32 {
        if (text.len == 0) return try self.allocator.alloc(u32, 0);
        std.debug.assert(self.spm_trie.built);
        var result: std.ArrayList(u32) = .empty;
        errdefer result.deinit(self.allocator);
        // See encode(): text.len is a loose upper bound (one token per byte).
        try result.ensureTotalCapacity(self.allocator, text.len / 2);

        // When add_dummy_prefix is true (traditional SPM), the first word and
        // every word after whitespace/special tokens/newlines gets a ▁ prefix.
        // When false (Gemma), ▁ only appears for actual space characters.
        var word_start = add_dummy_prefix;

        var start: usize = 0;
        while (start < text.len) {
            // Try to match special tokens first (longest match wins).
            var best_sp_len: usize = 0;
            var best_sp_id: u32 = 0;
            if (text[start] == '<' or text[start] == '[') {
                if (self.matchSpecialAt(text, start)) |st| {
                    best_sp_len = st.text.len;
                    best_sp_id = st.id;
                }
            }
            if (best_sp_len > 0) {
                try result.append(self.allocator, best_sp_id);
                start += best_sp_len;
                // After a special token: traditional SPM adds ▁, Gemma doesn't
                word_start = add_dummy_prefix;
                continue;
            }

            // Consume spaces, they become ▁ prefix on the next token
            if (text[start] == ' ') {
                word_start = true;
                start += 1;
                continue;
            }

            // Limit greedy match to not cross a special token boundary.
            // Jump to each '<' / '[' via indexOfAny (SIMD-accelerated).
            // Only the next `max_spm_token_len` bytes can be consumed by one
            // token (both trie lookups below cap at that length), so check
            // specials only in that window: scanning to end of text at every
            // position made a run of '<' with no match O(n^2).
            var max_reach: usize = @min(text.len - start, max_spm_token_len);
            {
                var scan: usize = start + 1;
                const scan_end = start + max_reach;
                while (scan < scan_end) {
                    const rel = std.mem.findAny(u8, text[scan..scan_end], &special_scan_needles) orelse break;
                    scan += rel;
                    if (self.matchSpecialAt(text, scan)) |_| {
                        max_reach = scan - start;
                        break;
                    }
                    scan += 1;
                }
            }

            var best_len: usize = 0;
            var best_id: u32 = 0;

            // SPM uses ▁ (U+2581, 3 bytes: 0xE2 0x96 0x81) as word separator.
            // At word boundaries, try ▁-prefixed tokens first via the trie.
            if (word_start) {
                var buf: [spm_prefix.len + max_spm_token_len]u8 = undefined;
                const max_try = @min(max_reach, max_spm_token_len);
                const prefixed_len = spm_prefix.len + max_try;
                if (prefixed_len <= buf.len) {
                    @memcpy(buf[0..spm_prefix.len], spm_prefix);
                    @memcpy(buf[spm_prefix.len..][0..max_try], text[start..][0..max_try]);
                    if (self.spm_trie.longestMatch(buf[0..prefixed_len], prefixed_len)) |m| {
                        // The match includes the 3-byte ▁ prefix.
                        best_len = m.len - spm_prefix.len;
                        best_id = m.id;
                    }
                }
                // If no ▁-prefixed token matched, emit standalone ▁ as a token
                if (best_len == 0) {
                    if (self.token_to_id.get(spm_prefix)) |sp_id| {
                        try result.append(self.allocator, sp_id);
                    }
                    word_start = false;
                    // Don't advance start, re-process current char without ▁
                    continue;
                }
            }

            // Fallback: greedy longest match without ▁ prefix
            if (best_len == 0) {
                if (self.spm_trie.longestMatch(text[start..], @min(max_reach, max_spm_token_len))) |m| {
                    best_len = m.len;
                    best_id = m.id;
                }
            }

            if (best_len > 0) {
                try result.append(self.allocator, best_id);
                // After a newline: traditional SPM adds ▁, Gemma doesn't
                word_start = add_dummy_prefix and (text[start + best_len - 1] == '\n');
                start += best_len;
            } else {
                // Fall back to single byte as unknown
                // Try to find the byte as a hex token like <0xNN>
                var hex_buf: [6]u8 = undefined;
                const hex = std.mem.print(&hex_buf, "<0x{X:0>2}>", .{text[start]}) catch {
                    start += 1;
                    continue;
                };
                if (self.token_to_id.get(hex)) |id| {
                    try result.append(self.allocator, id);
                } else {
                    try result.append(self.allocator, self.unk_token_id);
                }
                word_start = add_dummy_prefix and (text[start] == '\n');
                start += 1;
            }
        }

        return result.toOwnedSlice(self.allocator);
    }

    /// Decode for SPM tokenizer, tokens are raw UTF-8, ▁ maps to space
    pub fn decodeSpm(self: *const BpeTokenizer, tokens: []const u32) Allocator.Error![]u8 {
        var result: std.ArrayList(u8) = .empty;
        var total: usize = 0;
        for (tokens) |id| {
            if (id < self.id_to_token.items.len) total += self.id_to_token.items[id].len;
        }
        try result.ensureTotalCapacity(self.allocator, total);
        for (tokens) |id| {
            if (id >= self.id_to_token.items.len) continue;
            const tok = self.id_to_token.items[id];
            // Handle <0xNN> hex-byte tokens, emit raw byte (`result` is
            // pre-sized to the sum of token lengths, so appendAssumeCapacity).
            if (tok.len == 6 and tok[0] == '<' and tok[1] == '0' and tok[2] == 'x' and tok[5] == '>') {
                const byte = std.fmt.parseUnsigned(u8, tok[3..5], 16) catch |err| {
                    // Malformed byte token from a corrupt vocab: emitting its
                    // literal text makes corrupt output look like model text.
                    std.log.warn("bpe: malformed byte token '{s}' in vocab ({}); emitting it literally", .{ tok, err });
                    result.appendSliceAssumeCapacity(tok);
                    continue;
                };
                result.appendAssumeCapacity(byte);
                continue;
            }
            // Replace ▁ (U+2581) with space, bulk-copy non-prefix segments
            var i: usize = 0;
            while (i < tok.len) {
                if (i + spm_prefix.len <= tok.len and std.mem.eql(u8, tok[i..][0..spm_prefix.len], spm_prefix)) {
                    result.appendAssumeCapacity(' ');
                    i += spm_prefix.len;
                } else {
                    const remaining = tok[i..];
                    const next = std.mem.find(u8, remaining, spm_prefix) orelse remaining.len;
                    result.appendSliceAssumeCapacity(remaining[0..next]);
                    i += next;
                }
            }
        }
        return result.toOwnedSlice(self.allocator);
    }
};

// ── Tests ─────────────────────────────────────────────────────────

test "BpeTokenizer SPM encode/decode roundtrip" {
    const allocator = std.testing.allocator;
    var tok = BpeTokenizer.init(allocator);
    defer tok.deinit();

    // Build a minimal SPM vocabulary with ▁-prefixed word tokens
    const vocab = [_][]const u8{ "\xe2\x96\x81hello", "\xe2\x96\x81world", "h", "e", "l", "o", "w", "r", "d" };
    try tok.loadFromGGUFSpm(&vocab, 0);

    // SPM encode: "hello world" → [▁hello, ▁world]
    const ids = try tok.encodeSpm("hello world");
    defer allocator.free(ids);
    try std.testing.expectEqual(@as(usize, 2), ids.len);

    // First token should be "▁hello" (id 0), second "▁world" (id 1)
    try std.testing.expectEqual(@as(u32, 0), ids[0]);
    try std.testing.expectEqual(@as(u32, 1), ids[1]);
}

test "BpeTokenizer SPM decode produces text" {
    const allocator = std.testing.allocator;
    var tok = BpeTokenizer.init(allocator);
    defer tok.deinit();

    const vocab = [_][]const u8{ "\xe2\x96\x81hello", "\xe2\x96\x81world" };
    try tok.loadFromGGUFSpm(&vocab, 0);

    // Decode token id 0 → " hello" (▁ maps to space)
    const decoded = try tok.decodeSpm(&.{0});
    defer allocator.free(decoded);
    try std.testing.expectEqualStrings(" hello", decoded);
}

test "BpeTokenizer SPM decode multiple tokens" {
    const allocator = std.testing.allocator;
    var tok = BpeTokenizer.init(allocator);
    defer tok.deinit();

    const vocab = [_][]const u8{ "\xe2\x96\x81hello", "\xe2\x96\x81", "\xe2\x96\x81world" };
    try tok.loadFromGGUFSpm(&vocab, 0);

    // Decode [▁hello, ▁world] → " hello world"
    const decoded = try tok.decodeSpm(&.{ 0, 2 });
    defer allocator.free(decoded);
    try std.testing.expectEqualStrings(" hello world", decoded);
}

test "BpeTokenizer empty encode" {
    const allocator = std.testing.allocator;
    var tok = BpeTokenizer.init(allocator);
    defer tok.deinit();

    const vocab = [_][]const u8{"a"};
    try tok.loadFromGGUFSpm(&vocab, 0);

    const ids = try tok.encodeSpm("");
    defer allocator.free(ids);
    try std.testing.expectEqual(@as(usize, 0), ids.len);
}

test "BpeTokenizer vocabSize" {
    const allocator = std.testing.allocator;
    var tok = BpeTokenizer.init(allocator);
    defer tok.deinit();

    const vocab = [_][]const u8{ "a", "b", "c", "d", "e" };
    try tok.loadFromGGUFSpm(&vocab, 4);

    try std.testing.expectEqual(@as(u32, 5), tok.vocab_size);
    try std.testing.expectEqual(@as(u32, 4), tok.eos_token_id);
}

test "BpeTokenizer decode out of range token" {
    const allocator = std.testing.allocator;
    var tok = BpeTokenizer.init(allocator);
    defer tok.deinit();

    const vocab = [_][]const u8{"a"};
    try tok.loadFromGGUFSpm(&vocab, 0);

    // Token id 999 is out of range, should be skipped
    const decoded = try tok.decodeSpm(&.{999});
    defer allocator.free(decoded);
    try std.testing.expectEqual(@as(usize, 0), decoded.len);
}

test "SPM encode does not cross a special token inside the match window" {
    const allocator = std.testing.allocator;
    var tok = BpeTokenizer.init(allocator);
    defer tok.deinit();
    // "ab" is a vocab token, but a special starting inside it must bound
    // the greedy match: "a<special>" encodes as "a" + special, not "ab".
    const vocab = [_][]const u8{ "a", "ab", "<pad>", "<unk>" };
    try tok.loadFromGGUFSpm(&vocab, 0);
    const ids = try tok.encodeSpmNoDummy("a<pad>");
    defer allocator.free(ids);
    try std.testing.expectEqual(@as(usize, 2), ids.len);
    try std.testing.expectEqual(@as(u32, 0), ids[0]);
    try std.testing.expectEqual(@as(u32, 2), ids[1]);
    // A long run of unmatched '<' still encodes one byte at a time.
    var buf: [512]u8 = @splat('<');
    const many = try tok.encodeSpmNoDummy(&buf);
    defer allocator.free(many);
    try std.testing.expectEqual(@as(usize, 512), many.len);
}

test "BpeTokenizer interface via VTable" {
    const allocator = std.testing.allocator;
    var tok = BpeTokenizer.init(allocator);
    defer tok.deinit();

    const vocab = [_][]const u8{ "hi", "!" };
    try tok.loadFromGGUFSpm(&vocab, 0);

    // Use the VTable interface
    var iface = tok.tokenizer();
    try std.testing.expectEqual(@as(u32, 2), iface.vocabSize());
}

test "BPE encode matches bracket special tokens" {
    const allocator = std.testing.allocator;
    var tok = BpeTokenizer.init(allocator);
    defer tok.deinit();

    const vocab = [_][]const u8{ "a", "[INST]", "[/INST]" };
    try tok.loadFromGGUF(&vocab, &.{}, 0);

    const ids = try tok.encode("[INST]a[/INST]");
    defer allocator.free(ids);
    try std.testing.expectEqual(@as(usize, 3), ids.len);
    try std.testing.expectEqual(@as(u32, 1), ids[0]);
    try std.testing.expectEqual(@as(u32, 0), ids[1]);
    try std.testing.expectEqual(@as(u32, 2), ids[2]);
}

test "isSpecialId uses loaded special-token table, not id range" {
    const allocator = std.testing.allocator;
    var tok = BpeTokenizer.init(allocator);
    defer tok.deinit();

    // Gemma-like layout: specials at the BOTTOM of the vocab, content above.
    const vocab = [_][]const u8{ "<pad>", "<bos>", "hello", "world" };
    try tok.loadFromGGUFSpm(&vocab, 1);

    // Specials detected by table membership regardless of id value.
    try std.testing.expect(tok.isSpecialId(0)); // <pad>
    try std.testing.expect(tok.isSpecialId(1)); // <bos>
    // Content ids stay content even when numerically adjacent.
    try std.testing.expect(!tok.isSpecialId(2));
    try std.testing.expect(!tok.isSpecialId(3));
    try std.testing.expect(!tok.isSpecialId(9999));
}

test "BPE encode with merge rules" {
    const allocator = std.testing.allocator;
    var tok = BpeTokenizer.init(allocator);
    defer tok.deinit();

    // Vocab in unicode-mapped form (ASCII printable chars map 1:1).
    // "a"=0, "b"=1, "c"=2, "ab"=3
    const vocab = [_][]const u8{ "a", "b", "c", "ab" };

    // Merge rule: "a b" → priority 0 (merge "a"+"b" into "ab")
    const merges = [_][]const u8{"a b"};

    try tok.loadFromGGUF(&vocab, &merges, 0);

    // Encode "ab": bytesToUnicode→"ab", splitUtfChars→["a","b"],
    // applyBpe merges at pos 0→["ab"], lookup→3
    const ids = try tok.encode("ab");
    defer allocator.free(ids);
    try std.testing.expectEqual(@as(usize, 1), ids.len);
    try std.testing.expectEqual(@as(u32, 3), ids[0]);
}

test "BPE encode no merge match falls back to individual tokens" {
    const allocator = std.testing.allocator;
    var tok = BpeTokenizer.init(allocator);
    defer tok.deinit();

    const vocab = [_][]const u8{ "a", "b", "c", "ab" };
    const merges = [_][]const u8{"a b"};

    try tok.loadFromGGUF(&vocab, &merges, 0);

    // Encode "c": no merge rules for "c" → stays as single char → id 2
    const ids = try tok.encode("c");
    defer allocator.free(ids);
    try std.testing.expectEqual(@as(usize, 1), ids.len);
    try std.testing.expectEqual(@as(u32, 2), ids[0]);
}

test "BPE decode reverses encode" {
    const allocator = std.testing.allocator;
    var tok = BpeTokenizer.init(allocator);
    defer tok.deinit();

    const vocab = [_][]const u8{ "a", "b", "c", "ab" };
    const merges = [_][]const u8{"a b"};

    try tok.loadFromGGUF(&vocab, &merges, 0);

    // Decode [3, 2] → "ab" + "c" → unicodeToBytes → "abc"
    const decoded = try tok.decode(&.{ 3, 2 });
    defer allocator.free(decoded);
    try std.testing.expectEqualStrings("abc", decoded);
}

test "BPE heap merge order matches naive findBestMerge" {
    const allocator = std.testing.allocator;
    var tok = BpeTokenizer.init(allocator);
    defer tok.deinit();

    const vocab = [_][]const u8{ "a", "b", "ab" };
    const merges = [_][]const u8{"a b"};
    try tok.loadFromGGUF(&vocab, &merges, 0);

    // 128 repeats of "ab": heap and naive must both collapse to 128 "ab" tokens.
    const n_pairs: usize = 128;
    const text = comptime blk: {
        const u: [n_pairs][2]u8 = @splat("ab".*);
        break :blk std.mem.sliceAsBytes(&u);
    };
    const ids = try tok.encode(text);
    defer allocator.free(ids);
    try std.testing.expectEqual(n_pairs, ids.len);
    for (ids) |id| try std.testing.expectEqual(@as(u32, 2), id);

    // Oracle: naive leftmost-lowest scan on the same unicode chars.
    const unicode = try tok.bytesToUnicode(text);
    defer allocator.free(unicode);
    var chars = try tok.splitUtfChars(unicode);
    defer chars.deinit(allocator);
    var naive: std.ArrayList([]const u8) = .empty;
    defer {
        const lo = @intFromPtr(unicode.ptr);
        for (naive.items) |s| {
            if (!BpeTokenizer.pieceIsOrig(s, lo, lo + unicode.len)) allocator.free(s);
        }
        naive.deinit(allocator);
    }
    try naive.appendSlice(allocator, chars.items);
    while (naive.items.len > 1) {
        const m = tok.findBestMerge(naive.items);
        if (m.pos < 0) break;
        const pos: usize = @intCast(m.pos);
        const a = naive.items[pos];
        const b = naive.items[pos + 1];
        const merged = try allocator.alloc(u8, a.len + b.len);
        @memcpy(merged[0..a.len], a);
        @memcpy(merged[a.len..], b);
        naive.items[pos] = merged;
        _ = naive.orderedRemove(pos + 1);
        if (@intFromPtr(a.ptr) < @intFromPtr(unicode.ptr) or
            @intFromPtr(a.ptr) >= @intFromPtr(unicode.ptr) + unicode.len)
        {
            allocator.free(a);
        }
        if (@intFromPtr(b.ptr) < @intFromPtr(unicode.ptr) or
            @intFromPtr(b.ptr) >= @intFromPtr(unicode.ptr) + unicode.len)
        {
            allocator.free(b);
        }
    }
    try std.testing.expectEqual(ids.len, naive.items.len);
}

test "word_cache evicts an entry so a new segment can be admitted" {
    const allocator = std.testing.allocator;
    var tok = BpeTokenizer.init(allocator);
    defer tok.deinit();

    const k1 = try allocator.dupe(u8, "alpha");
    const v1 = try allocator.dupe(u32, &.{1});
    try tok.word_cache.put(allocator, k1, v1);
    tok.word_cache_bytes += BpeTokenizer.wordCacheEntryBytes(k1, v1);
    const k2 = try allocator.dupe(u8, "beta");
    const v2 = try allocator.dupe(u32, &.{2});
    try tok.word_cache.put(allocator, k2, v2);
    tok.word_cache_bytes += BpeTokenizer.wordCacheEntryBytes(k2, v2);
    try std.testing.expectEqual(@as(usize, 2), tok.word_cache.count());

    tok.evictOneWordCacheEntry();
    try std.testing.expectEqual(@as(usize, 1), tok.word_cache.count());
    // The surviving entry is the one whose bytes are still accounted for.
    const bytes_k1 = BpeTokenizer.wordCacheEntryBytes(k1, v1);
    const bytes_k2 = BpeTokenizer.wordCacheEntryBytes(k2, v2);
    try std.testing.expect(tok.word_cache_bytes == bytes_k1 or tok.word_cache_bytes == bytes_k2);
    try std.testing.expect(tok.word_cache_bytes <= bytes_k1 + bytes_k2);

    const k3 = try allocator.dupe(u8, "gamma");
    const v3 = try allocator.dupe(u32, &.{3});
    try tok.word_cache.put(allocator, k3, v3);
    tok.word_cache_bytes += BpeTokenizer.wordCacheEntryBytes(k3, v3);
    try std.testing.expectEqual(@as(usize, 2), tok.word_cache.count());
    try std.testing.expect(tok.word_cache.contains("gamma"));
}

test "word_cache byte accounting tracks entries across eviction" {
    const allocator = std.testing.allocator;
    var tok = BpeTokenizer.init(allocator);
    defer tok.deinit();

    const keys = [_][]const u8{ "alpha", "beta", "gamma" };
    var total: usize = 0;
    for (keys) |k| {
        const kk = try allocator.dupe(u8, k);
        const vv = try allocator.dupe(u32, &.{1});
        try tok.word_cache.put(allocator, kk, vv);
        total += BpeTokenizer.wordCacheEntryBytes(kk, vv);
        tok.word_cache_bytes += BpeTokenizer.wordCacheEntryBytes(kk, vv);
    }
    try std.testing.expectEqual(total, tok.word_cache_bytes);

    // Every eviction must release exactly the bytes of the entry it removed,
    // otherwise the counter drifts and the budget stops bounding the heap.
    while (tok.word_cache.count() > 0) {
        const before_count = tok.word_cache.count();
        const before_bytes = tok.word_cache_bytes;
        tok.evictOneWordCacheEntry();
        try std.testing.expect(tok.word_cache.count() == before_count - 1);
        try std.testing.expect(tok.word_cache_bytes < before_bytes);
    }
    try std.testing.expectEqual(@as(usize, 0), tok.word_cache_bytes);

    // An entry larger than the whole budget is refused, not admitted by
    // evicting everything else first.
    try std.testing.expect(!tok.evictWordCacheToFit(max_word_cache_bytes + 1));
    // A fitting entry leaves the budget satisfiable.
    try std.testing.expect(tok.evictWordCacheToFit(4096));
    try std.testing.expectEqual(@as(usize, 0), tok.word_cache_bytes);
}

test "decodeOne matches single-token decode in all modes" {
    const allocator = std.testing.allocator;
    var buf: [256]u8 = undefined;

    // BPE mode: mapped bytes, raw ASCII, and an unmapped codepoint ('?' fallback).
    {
        var tok = BpeTokenizer.init(allocator);
        defer tok.deinit();
        const vocab = [_][]const u8{ "a", "\xc3\xa9", "\xe2\x96\x81", "ab" };
        try tok.loadFromGGUF(&vocab, &.{}, 0);

        for (0..vocab.len) |id| {
            const batch = try tok.decode(&.{@intCast(id)});
            defer allocator.free(batch);
            const one = tok.decodeOne(@intCast(id), &buf) orelse return error.TestUnexpectedResult;
            try std.testing.expectEqualStrings(batch, one);
        }
        // Out-of-range ID behaves like batch decode (empty).
        const oob_batch = try tok.decode(&.{99});
        defer allocator.free(oob_batch);
        try std.testing.expectEqual(@as(usize, 0), oob_batch.len);
        try std.testing.expect(tok.decodeOne(99, &buf) == null);
    }

    // SPM mode: hex-byte tokens, ▁ prefix, plain text, malformed hex.
    {
        var tok = BpeTokenizer.init(allocator);
        defer tok.deinit();
        const vocab = [_][]const u8{ "<0x41>", "\xe2\x96\x81hello", "world", "<0xZZ>" };
        try tok.loadFromGGUFSpm(&vocab, 0);
        tok.tok_kind = .spm; // set by callers after loading (see main.zig)

        for (0..vocab.len) |id| {
            const batch = try tok.decodeSpm(&.{@intCast(id)});
            defer allocator.free(batch);
            const one = tok.decodeOne(@intCast(id), &buf) orelse return error.TestUnexpectedResult;
            try std.testing.expectEqualStrings(batch, one);
        }
    }

    // Undersized buffer must return null (caller falls back), never truncate.
    {
        var tok = BpeTokenizer.init(allocator);
        defer tok.deinit();
        const long_tok = &@as([100]u8, @splat(0x78));
        const vocab = [_][]const u8{ long_tok, "y" };
        try tok.loadFromGGUFSpm(&vocab, 0);
        tok.tok_kind = .spm;
        var small: [4]u8 = undefined;
        try std.testing.expect(tok.decodeOne(0, &small) == null);
        const ok = tok.decodeOne(1, &small) orelse return error.TestUnexpectedResult;
        try std.testing.expectEqualStrings("y", ok);
    }
}

test "fuzz: all bpe functions" {
    try std.testing.fuzz({}, struct {
        fn f(_: void, smith: *std.testing.Smith) !void {
            const allocator = std.testing.allocator;

            // --- init / deinit ---
            var tok = BpeTokenizer.init(allocator);
            defer tok.deinit();

            // --- loadFromGGUFSpm ---
            // Build a small vocab with SPM-prefixed and special tokens
            const vocab = [_][]const u8{
                "<unk>",
                "<s>",
                "</s>",
                "\xe2\x96\x81hello",
                "\xe2\x96\x81world",
                "\xe2\x96\x81",
                "h",
                "e",
                "l",
                "o",
                "<0x0A>",
            };
            const eos_id = smith.valueWithHash(u32, 0) % @as(u32, vocab.len);
            tok.loadFromGGUFSpm(&vocab, eos_id) catch return;

            // --- vocab_size ---
            const vs = tok.vocab_size;
            try std.testing.expect(vs == vocab.len);

            // --- tokenizer (vtable interface) ---
            var iface = tok.tokenizer();
            try std.testing.expect(iface.vocabSize() == vs);

            // --- encodeSpm with random text ---
            var text_buf: [32]u8 = undefined;
            const text_len = smith.valueWithHash(u5, 1) | 1; // 1..31
            for (text_buf[0..text_len]) |*b| {
                b.* = smith.valueWithHash(u8, 2);
            }
            const spm_ids = tok.encodeSpm(text_buf[0..text_len]) catch return;
            defer allocator.free(spm_ids);
            // Invariant: every ID must be a valid vocab index (unk is 0).
            for (spm_ids) |tid| try std.testing.expect(tid < vocab.len);

            // --- decodeSpm with the encoded ids ---
            const spm_decoded = tok.decodeSpm(spm_ids) catch return;
            defer allocator.free(spm_decoded);

            // --- decodeSpm with random token ids (including out-of-range) ---
            var rand_ids: [4]u32 = undefined;
            for (&rand_ids, 0..) |*r, i| {
                r.* = smith.valueWithHash(u32, @intCast(10 + i));
            }
            const spm_dec2 = tok.decodeSpm(&rand_ids) catch return;
            defer allocator.free(spm_dec2);

            // --- encodeSpmNoDummy ---
            const nodummy_ids = tok.encodeSpmNoDummy(text_buf[0..text_len]) catch return;
            defer allocator.free(nodummy_ids);

            // --- encodeSpm / encodeSpmNoDummy with empty string ---
            const empty_spm = tok.encodeSpm("") catch return;
            defer allocator.free(empty_spm);
            try std.testing.expect(empty_spm.len == 0);

            const empty_nodummy = tok.encodeSpmNoDummy("") catch return;
            defer allocator.free(empty_nodummy);
            try std.testing.expect(empty_nodummy.len == 0);

            // --- Now test BPE mode: create a second tokenizer with merges ---
            var tok2 = BpeTokenizer.init(allocator);
            defer tok2.deinit();

            const bpe_vocab = [_][]const u8{ "a", "b", "c", "ab", "bc", "abc" };

            const bpe_merges = [_][]const u8{ "a b", "ab c" };

            // --- loadFromGGUF ---
            const bpe_eos = smith.valueWithHash(u32, 3) % @as(u32, bpe_vocab.len);
            tok2.loadFromGGUF(&bpe_vocab, &bpe_merges, bpe_eos) catch return;

            // --- encode (BPE mode) with mixed vocab chars, special-token
            // markers, and hostile bytes. Pure a/b/c input never reaches the
            // '<' special-token scan or the byte→unicode mapping of controls
            // and invalid UTF-8, so bias the generator toward those.
            var bpe_text: [8]u8 = undefined;
            const bpe_len = (smith.valueWithHash(u3, 4) | 1); // 1..7
            for (bpe_text[0..bpe_len]) |*b| {
                switch (smith.valueWithHash(u8, 5) % 4) {
                    0 => b.* = 'a' + (smith.valueWithHash(u8, 6) % 3), // a, b, or c, merge logic
                    1 => b.* = '<', // triggers special-token scanning
                    else => b.* = smith.valueWithHash(u8, 7), // arbitrary bytes incl. invalid UTF-8
                }
            }
            const bpe_ids = tok2.encode(bpe_text[0..bpe_len]) catch return;
            defer allocator.free(bpe_ids);
            // Invariant: every ID must be a valid vocab index (unk is 0).
            for (bpe_ids) |tid| try std.testing.expect(tid < bpe_vocab.len);

            // --- decode (BPE mode) ---
            const bpe_decoded = tok2.decode(bpe_ids) catch return;
            defer allocator.free(bpe_decoded);

            // --- decode with random ids ---
            var rand_bpe_ids: [3]u32 = undefined;
            for (&rand_bpe_ids, 0..) |*r, i| {
                r.* = smith.valueWithHash(u32, @intCast(20 + i));
            }
            const bpe_dec2 = tok2.decode(&rand_bpe_ids) catch return;
            defer allocator.free(bpe_dec2);

            // --- encode / decode empty ---
            const empty_enc = tok2.encode("") catch return;
            defer allocator.free(empty_enc);
            try std.testing.expect(empty_enc.len == 0);

            const empty_dec = tok2.decode(&.{}) catch return;
            defer allocator.free(empty_dec);
            try std.testing.expect(empty_dec.len == 0);
        }
    }.f, .{});
}

test "fuzz: loadFromGGUF with fuzzed vocab and merges" {
    try std.testing.fuzz({}, struct {
        fn f(_: void, smith: *std.testing.Smith) !void {
            const allocator = std.testing.allocator;

            // GGUF carries the vocab and merge table as attacker-controlled
            // string arrays, so the loader is the untrusted boundary, not the
            // prompt. Feed it fuzzer-derived token text and merge rules rather
            // than a fixed table: merge keys longer than merge_key_buf_size,
            // empty tokens, rules naming absent pieces, and NUL-bearing text
            // only occur on this path.
            var blob: [512]u8 = undefined;
            smith.bytesWithHash(&blob, 0);
            const blob_len = smith.indexWithHash(blob.len + 1, 1);
            const blob_s = blob[0..blob_len];
            // A fuzzer-chosen '\n' splits vocab entries from merge rules, so
            // both halves carry attacker bytes and the split moves each run.
            const cut = @min(
                (std.mem.findScalar(u8, blob_s, '\n') orelse blob_s.len -| 1) + 1,
                blob_s.len,
            );

            var vocab: std.ArrayList([]const u8) = .empty;
            defer vocab.deinit(allocator);
            var merges: std.ArrayList([]const u8) = .empty;
            defer merges.deinit(allocator);
            var it = std.mem.splitScalar(u8, blob_s[0..cut], '\n');
            while (it.next()) |line| try vocab.append(allocator, line);
            it = std.mem.splitScalar(u8, blob_s[cut..], '\n');
            while (it.next()) |line| try merges.append(allocator, line);
            // Every emitted id is a vocab index; an empty table would make the
            // id-range invariant vacuous and hide the unk fallback.
            if (vocab.items.len == 0) try vocab.append(allocator, "<unk>");

            const eos_id: u32 = @intCast(smith.valueWithHash(u16, 2) % @as(u16, @intCast(vocab.items.len)));

            // --- BPE mode: merges drive applyBpe and the linked-list piece heap ---
            var tok = BpeTokenizer.init(allocator);
            defer tok.deinit();
            tok.loadFromGGUF(vocab.items, merges.items, eos_id) catch return;
            try std.testing.expectEqual(@as(u32, @intCast(vocab.items.len)), tok.vocab_size);

            // Special tokens are scanned longest-first, so a fuzzed '<..>' or
            // '[..]' vocab entry must be registered, never silently dropped
            // into the text body.
            for (vocab.items, 0..) |v, i| {
                if (v.len > 0 and ((v[0] == '<' and v[v.len - 1] == '>') or
                    (v[0] == '[' and v[v.len - 1] == ']')))
                {
                    try std.testing.expect(tok.isSpecialId(@intCast(i)));
                }
            }

            var text: [96]u8 = undefined;
            const text_len = smith.indexWithHash(text.len + 1, 3);
            smith.bytesWithHash(text[0..text_len], 4);

            const ids = tok.encode(text[0..text_len]) catch return;
            defer allocator.free(ids);
            // Invariant: unknown pieces fall back to id 0, so nothing may ever
            // name a slot outside the loaded table.
            for (ids) |id| try std.testing.expect(id < tok.vocab_size);

            const decoded = tok.decode(ids) catch return;
            defer allocator.free(decoded);
            // Invariant: encoding a vocab entry's own text cannot outrun the
            // table, and decoding never fails for ids encode produced.
            for (ids) |id| {
                // Wider than any blob line, so a null return can only mean the
                // id is out of range, never that the token failed to fit.
                var buf: [blob.len]u8 = undefined;
                if (tok.decodeOne(id, &buf)) |one| {
                    // Pair assertion across the encode/decode boundary: the
                    // allocation-free path must agree with the allocating one.
                    const via_decode = tok.decode(&.{id}) catch return;
                    defer allocator.free(via_decode);
                    try std.testing.expectEqualStrings(via_decode, one);
                } else {
                    // Null means out of range, never a silent wrong answer.
                    try std.testing.expect(id >= tok.id_to_token.items.len);
                }
            }

            // --- SPM mode: greedy longest match over a fuzzed table ---
            var spm = BpeTokenizer.init(allocator);
            defer spm.deinit();
            spm.loadFromGGUFSpm(vocab.items, eos_id) catch return;
            const spm_ids = spm.encodeSpm(text[0..text_len]) catch return;
            defer allocator.free(spm_ids);
            for (spm_ids) |id| try std.testing.expect(id < spm.vocab_size);
            const spm_nodummy = spm.encodeSpmNoDummy(text[0..text_len]) catch return;
            defer allocator.free(spm_nodummy);
            for (spm_nodummy) |id| try std.testing.expect(id < spm.vocab_size);
        }
    }.f, .{});
}

test "SPM unmatched byte maps to the vocab's own unk id" {
    const allocator = std.testing.allocator;
    {
        // No <unk> and no <0xNN> tokens: the fallback must stay in range.
        var tok = BpeTokenizer.init(allocator);
        defer tok.deinit();
        const vocab = [_][]const u8{ "a", "b" };
        try tok.loadFromGGUFSpm(&vocab, 0);
        const ids = try tok.encodeSpmNoDummy("z");
        defer allocator.free(ids);
        try std.testing.expectEqualSlices(u32, &.{0}, ids);
    }
    {
        var tok = BpeTokenizer.init(allocator);
        defer tok.deinit();
        const vocab = [_][]const u8{ "<s>", "<unk>", "a" };
        try tok.loadFromGGUFSpm(&vocab, 0);
        const ids = try tok.encodeSpmNoDummy("z");
        defer allocator.free(ids);
        try std.testing.expectEqualSlices(u32, &.{1}, ids);
    }
}

test "loadFromGGUFSpm rejects an empty vocab" {
    var tok = BpeTokenizer.init(std.testing.allocator);
    defer tok.deinit();
    try std.testing.expectError(error.EmptyVocab, tok.loadFromGGUFSpm(&.{}, 0));
}

test "loadFromGGUFSpm builds the SPM trie before the first encode" {
    // Server threads encode concurrently; a lazy build on first encode races.
    var tok = BpeTokenizer.init(std.testing.allocator);
    defer tok.deinit();
    const vocab = [_][]const u8{ "a", "b" };
    try tok.loadFromGGUFSpm(&vocab, 0);
    try std.testing.expect(tok.spm_trie.built);
}

test "initByteMappings rollback clears unicode_to_byte on OOM" {
    var failing = std.testing.FailingAllocator.init(std.testing.allocator, .{ .fail_index = 20 });
    var tok = BpeTokenizer.init(failing.allocator());
    defer tok.deinit();
    try std.testing.expectError(error.OutOfMemory, tok.initByteMappings());
    for (tok.unicode_to_byte) |v| try std.testing.expectEqual(bpe_no_byte, v);
    failing.fail_index = std.math.maxInt(usize);
    try tok.initByteMappings();
    var mapped: usize = 0;
    for (tok.unicode_to_byte) |v| {
        if (v != bpe_no_byte) mapped += 1;
    }
    try std.testing.expectEqual(@as(usize, 256), mapped);
}

test "MergePairContext matches StringHashMap across lengths and NUL bytes" {
    const allocator = std.testing.allocator;
    var tok = BpeTokenizer.init(allocator);
    defer tok.deinit();

    const Pair = struct { a: []const u8, b: []const u8, pri: u32 };
    const long_47: [47]u8 = @splat('x');
    const long_48: [48]u8 = @splat('y');
    const long_255: [255]u8 = @splat('z');
    const long_256: [256]u8 = @splat('w');
    const pairs = [_]Pair{
        .{ .a = "", .b = "", .pri = 1 },
        .{ .a = "", .b = "b", .pri = 2 },
        .{ .a = "a", .b = "", .pri = 3 },
        .{ .a = "a\x00x", .b = "b", .pri = 4 },
        .{ .a = "a", .b = "y\x00b", .pri = 5 },
        .{ .a = &long_47, .b = "", .pri = 6 },
        .{ .a = &long_48, .b = "!", .pri = 7 },
        .{ .a = "abcdefgh", .b = "01234567", .pri = 8 },
        .{ .a = &long_255, .b = &long_256, .pri = 9 },
    };

    for (pairs) |p| {
        const key = try allocator.alloc(u8, p.a.len + 1 + p.b.len);
        defer allocator.free(key);
        @memcpy(key[0..p.a.len], p.a);
        key[p.a.len] = 0;
        @memcpy(key[p.a.len + 1 ..], p.b);
        const owned = try tok.own(key);
        try tok.merge_map.put(owned, p.pri);

        const want = std.hash_map.StringContext.hash(.{}, key);
        const got = BpeTokenizer.MergePairContext.hash(.{}, .{ .a = p.a, .b = p.b });
        try std.testing.expectEqual(want, got);
    }

    for (pairs) |p| {
        try std.testing.expectEqual(@as(?u32, p.pri), tok.mergePriority(p.a, p.b));
    }
    try std.testing.expectEqual(@as(?u32, null), tok.mergePriority("a", "x\x00c"));
    try std.testing.expectEqual(@as(?u32, null), tok.mergePriority(&long_256, &long_256));
    try std.testing.expect(!BpeTokenizer.MergePairContext.eql(.{}, .{ .a = "", .b = "" }, ""));
}

test "applyBpe spans return slices into unicode_text with exact tie order" {
    const allocator = std.testing.allocator;
    var tok = BpeTokenizer.init(allocator);
    defer tok.deinit();

    const vocab = [_][]const u8{ "a", "b", "c", "aa", "ab", "ba", "aaa", "aab", "aba", "baba" };
    const merges = [_][]const u8{ "a a", "a b", "b a", "aa a", "aa b", "ab a", "ba ba" };
    try tok.loadFromGGUF(&vocab, &merges, 0);

    const cases = [_][]const u8{ "a", "aaaaa", "ababab", "aabbab", "baaabaab" };
    for (cases) |text| {
        const unicode = try tok.bytesToUnicode(text);
        defer allocator.free(unicode);
        var chars = try tok.splitUtfChars(unicode);
        defer chars.deinit(allocator);

        var got = try tok.applyBpe(unicode, chars.items);
        defer got.deinit(allocator);

        const lo = @intFromPtr(unicode.ptr);
        const hi = lo + unicode.len;
        for (got.items) |s| {
            try std.testing.expect(@intFromPtr(s.ptr) >= lo);
            try std.testing.expect(@intFromPtr(s.ptr) + s.len <= hi);
        }

        // Compare against naive findBestMerge oracle.
        var naive: std.ArrayList([]const u8) = .empty;
        defer {
            for (naive.items) |s| {
                if (!BpeTokenizer.pieceIsOrig(s, lo, hi)) allocator.free(s);
            }
            naive.deinit(allocator);
        }
        try naive.appendSlice(allocator, chars.items);
        while (naive.items.len > 1) {
            const m = tok.findBestMerge(naive.items);
            if (m.pos < 0) break;
            const pos: usize = @intCast(m.pos);
            const a = naive.items[pos];
            const b = naive.items[pos + 1];
            const merged = try allocator.alloc(u8, a.len + b.len);
            @memcpy(merged[0..a.len], a);
            @memcpy(merged[a.len..], b);
            naive.items[pos] = merged;
            _ = naive.orderedRemove(pos + 1);
            if (!BpeTokenizer.pieceIsOrig(a, lo, hi)) allocator.free(a);
            if (!BpeTokenizer.pieceIsOrig(b, lo, hi)) allocator.free(b);
        }
        try std.testing.expectEqual(naive.items.len, got.items.len);
        for (naive.items, got.items) |want_s, got_s| {
            try std.testing.expectEqualStrings(want_s, got_s);
        }
    }
}
