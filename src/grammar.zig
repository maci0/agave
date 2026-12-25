//! GBNF grammar parser and constrained decoding state machine.
//!
//! Parses GBNF (GGML BNF) grammar strings into a rule-based representation,
//! then provides token-level constraint checking during generation.
//!
//! Usage:
//!   var grammar = try Grammar.parse(allocator, gbnf_text);
//!   defer grammar.deinit();
//!   var state = try grammar.initState();
//!   defer state.deinit();
//!   // In generation loop:
//!   grammar.maskLogits(&state, logits, vocab);
//!   // After sampling:
//!   state.acceptToken(token_text);

const std = @import("std");

// ── Parser Constants ───────────────────────────────────────────

/// Rule-name map value for a name seen in pass 1 whose rule is not parsed yet.
const unresolved_rule_id: u32 = std.math.maxInt(u32);
/// First placeholder id for a forward reference, above any real rule id (`max_rules`).
const forward_ref_base: u32 = 1 << 16;
const max_json_properties: usize = 32;
const max_schema_depth: usize = 16;
/// Longest generated schema rule name: "root", then one suffix per nesting
/// level, either "-N" with a two-digit property index or "-i" for array items.
const max_rule_name_len: usize = "root".len + "-NN".len * (max_schema_depth + 1);
comptime {
    std.debug.assert(max_json_properties <= 100); // property index fits "-NN"
}
/// Largest GBNF source `Grammar.parse` accepts, in bytes.
pub const max_grammar_input_size: usize = 64 * 1024;
const max_rules: usize = 512;
/// Maximum number of ranges in one `[...]` character class. Exceeding it is
/// `error.GrammarTooLarge` rather than a silent drop, which would build a
/// grammar that accepts fewer characters than it was written to.
const max_char_class_ranges: usize = 64;
/// Byte-level BPE markers whose UTF-8 form opens with a C3 or C4 lead byte:
/// Ġ (space), Ċ (newline), Ã (raw 0xC3). A leading byte pair that is not one of
/// these is text, not a marker, and must reach the grammar intact.
fn isBpeMarkerPrefix(lead: u8, trail: u8) bool {
    return switch (lead) {
        0xC4 => trail == 0xA0 or trail == 0x8A, // Ġ Ċ
        0xC3 => trail == 0x83, // Ã
        else => false,
    };
}

/// Decode the UTF-8 codepoint at `pos`, returning the codepoint and its byte
/// length. Invalid or truncated sequences decode as the lead byte itself
/// (one byte), so byte-oriented vocab text (byte-level BPE pieces that are
/// not valid UTF-8 on their own) still steps through the matcher one byte
/// at a time instead of stalling or skipping bytes.
fn decodeCodepoint(input: []const u8, pos: usize) struct { cp: u32, len: usize } {
    const seq_len = std.unicode.utf8ByteSequenceLength(input[pos]) catch
        return .{ .cp = input[pos], .len = 1 };
    if (pos + seq_len > input.len) return .{ .cp = input[pos], .len = 1 };
    const slice = input[pos..][0..seq_len];
    if (!std.unicode.utf8ValidateSlice(slice)) return .{ .cp = input[pos], .len = 1 };
    var it = std.unicode.Utf8View.initUnchecked(slice).iterator();
    return .{ .cp = @intCast(it.nextCodepoint().?), .len = seq_len };
}

// ── Grammar Elements ────────────────────────────────────────────

/// Categorizes grammar rule elements into character matches, rule references,
/// and their repetition/optionality variants.
pub const ElementType = enum {
    char_range, // Match character in range [lo..hi]
    char_not, // Match character NOT in range [lo..hi]
    char_range_star, // Match character in range, zero or more times (*)
    char_range_plus, // Match character in range, one or more times (+)
    char_range_opt, // Match character in range, zero or one time (?)
    char_not_star, // Match character NOT in range, zero or more times (*)
    char_not_plus, // Match character NOT in range, one or more times (+)
    char_not_opt, // Match character NOT in range, zero or one time (?)
    rule_ref, // Reference to another rule by index
    rule_ref_star, // Reference to another rule, zero or more times (*)
    rule_ref_plus, // Reference to another rule, one or more times (+)
    rule_ref_opt, // Reference to another rule, zero or one time (?)
    alt, // Alternative separator (|)
    end, // End of alternative/rule
};

/// A tagged element within a grammar rule, pairing an `ElementType` discriminator
/// with operand fields (`lo`/`hi`) whose meaning depends on the element kind.
pub const Element = struct {
    type: ElementType,
    lo: u32 = 0, // For char_range/char_not: low codepoint. For rule_ref: rule index.
    hi: u32 = 0, // For char_range/char_not: high codepoint (inclusive).
    /// For the first element of a `char_not` class: how many consecutive
    /// elements (one per range) form the class. Keeps `[^a][^b]` two classes.
    run: u32 = 1,
};

/// A named grammar production rule consisting of a sequence of `Element`s.
/// Alternatives within the rule are separated by `Element.alt` sentinels.
pub const Rule = struct {
    name: []const u8,
    elements: []Element,
    /// Index of the first element of each alternative. Owned by the `Grammar`.
    alt_starts: []const u32 = &.{},
};

// ── Grammar ─────────────────────────────────────────────────────

/// A parsed GBNF grammar: a set of named `Rule`s with a designated root.
/// Provides logit masking and jump-decoding for constrained generation.
pub const Grammar = struct {
    allocator: std.mem.Allocator,
    rules: []Rule,
    root_id: u32,
    rule_names: std.StringHashMap(u32),

    /// Errors from building a grammar with `parse` or `fromJsonSchema`.
    pub const Error = error{ OutOfMemory, GrammarTooLarge, TooManyRules, UndefinedRule, MissingRootRule, InvalidSchema };

    // Built-in grammars
    pub const json_grammar =
        \\root   ::= object | array
        \\object ::= "{" ws (pair (ws "," ws pair)*)? ws "}"
        \\pair   ::= string ws ":" ws value
        \\array  ::= "[" ws (value (ws "," ws value)*)? ws "]"
        \\value  ::= string | number | object | array | "true" | "false" | "null"
        \\string ::= "\"" ([^"\\] | "\\" (["\\/bfnrt] | "u" hex hex hex hex))* "\""
        \\hex    ::= [0-9a-fA-F]
        \\number ::= "-"? ("0" | [1-9] [0-9]*) ("." [0-9]+)? ([eE] [-+]? [0-9]+)?
        \\ws     ::= [ \t\n\r]*
    ;

    pub const bool_grammar = "root ::= \"true\" | \"false\"";
    pub const integer_grammar = "root ::= \"-\"? [0-9]+";

    /// Convert a JSON schema to GBNF grammar and parse it.
    /// Supports: object (with properties and `required`), string, number,
    /// integer, boolean, array (with items), enum, and nested schemas.
    /// `required` properties are emitted first and mandatory; other declared
    /// properties stay optional. A `required` name with no declared property
    /// still gates, with an unconstrained `value`. `additionalProperties` is
    /// not enforced here (no key closure), so extra keys can still appear.
    /// UTF-8 BOM (EF BB BF), dropped at ingestion: a grammar or schema file
    /// saved by a BOM-writing editor would otherwise lose its first rule
    /// (the parser reads the BOM as an empty rule name and skips the line)
    /// or fail JSON-schema conversion outright. Matches the prompt path in
    /// `main.zig` and the JSON string decoder (`format/json_string.zig`).
    const utf8_bom = "\xef\xbb\xbf";

    fn stripBom(s: []const u8) []const u8 {
        return if (std.mem.startsWith(u8, s, utf8_bom)) s[utf8_bom.len..] else s;
    }

    pub fn fromJsonSchema(allocator: std.mem.Allocator, schema_json: []const u8) Error!Grammar {
        const schema = stripBom(schema_json);
        if (schema.len > max_grammar_input_size) return error.GrammarTooLarge;
        var converter = SchemaConverter.init(allocator);
        defer converter.deinit();
        const gbnf = try converter.convert(schema);
        defer allocator.free(gbnf);
        return parse(allocator, gbnf);
    }

    /// Parse a GBNF grammar string into a `Grammar`. The returned grammar owns all
    /// allocated rule data; call `deinit` to release it.
    /// Returns `error.GrammarTooLarge` if `input` exceeds `max_grammar_input_size`.
    pub fn parse(allocator: std.mem.Allocator, input: []const u8) Error!Grammar {
        const text = stripBom(input);
        if (text.len > max_grammar_input_size) return error.GrammarTooLarge;
        var parser = Parser.init(allocator, text);
        return parser.parseGrammar();
    }

    /// Free all rule elements, alternative indexes, the rules slice, and the rule-name map.
    pub fn deinit(self: *Grammar) void {
        for (self.rules) |rule| {
            self.allocator.free(rule.elements);
            self.allocator.free(rule.alt_starts);
        }
        self.allocator.free(self.rules);
        self.rule_names.deinit();
    }

    /// Create a fresh `GrammarState` for constrained decoding, starting at the root rule.
    /// See `GrammarState.init` for the errors.
    pub fn initState(self: *const Grammar) error{ OutOfMemory, GrammarStateOverflow }!GrammarState {
        return GrammarState.init(self);
    }

    /// Mask logits for tokens that don't match the grammar.
    /// Sets disallowed token logits to -inf. Does not allocate: `state`
    /// owns all scratch storage, so the error set is empty.
    pub fn maskLogits(self: *const Grammar, state: *GrammarState, logits: []f32, vocab: []const []const u8) error{}!void {
        std.debug.assert(state.grammar == self);
        if (state.isComplete()) return;

        var first_byte: [256]u8 = undefined;
        state.initFirstByteCache(&first_byte);

        for (logits, 0..) |*logit, token_id| {
            if (token_id >= vocab.len) break;
            const text = vocab[token_id];
            if (text.len == 0) continue;
            const effective = getEffectiveText(text);
            if (effective.len == 0) {
                logit.* = -std.math.inf(f32);
                continue;
            }
            const ok = switch (state.checkFirstByte(&first_byte, effective)) {
                .reject => false,
                .accept_single => true,
                .check_full => state.acceptsText(effective),
            };
            if (!ok) {
                logit.* = -std.math.inf(f32);
            }
        }
    }

    /// Jump decoding: if the grammar allows exactly one token at the current state,
    /// return that token ID without needing a forward pass. Returns null if
    /// multiple tokens are valid (need model to choose) or zero tokens (grammar error).
    pub fn singleValidToken(self: *const Grammar, state: *GrammarState, vocab: []const []const u8) ?u32 {
        std.debug.assert(state.grammar == self);
        if (state.isComplete()) return null;

        var first_byte: [256]u8 = undefined;
        state.initFirstByteCache(&first_byte);

        var valid_id: ?u32 = null;
        for (vocab, 0..) |text, token_id| {
            if (text.len == 0) continue;
            const effective = getEffectiveText(text);
            if (effective.len == 0) continue;
            const ok = switch (state.checkFirstByte(&first_byte, effective)) {
                .reject => false,
                .accept_single => true,
                .check_full => state.acceptsText(effective),
            };
            if (ok) {
                if (valid_id != null) return null;
                valid_id = @intCast(token_id);
            }
        }
        return valid_id;
    }

    /// Strip BPE byte-level encoding prefix to get actual text.
    /// Qwen/GPT uses Ġ (U+0120) for space, Ċ (U+010A) for newline, and Ã (U+00C3)
    /// for a raw 0xC3 byte.
    ///
    /// Only those three markers are stripped. Every other C3/C4 lead byte also
    /// opens real text ("é" is C3 A9, "Ā" is C4 80), and a vocabulary that
    /// stores decoded text rather than the byte-level mapping would have that
    /// first character eaten, leaving the grammar to validate the wrong string.
    pub fn getEffectiveText(text: []const u8) []const u8 {
        if (text.len >= 2 and isBpeMarkerPrefix(text[0], text[1])) {
            return text[2..];
        }
        // Strip a leading ASCII space (0x20), the decoded form of the BPE Ġ prefix.
        // Some tokenizers store decoded text in id_to_token, so space-prefixed tokens
        // appear as " word" rather than "Ġword".
        if (text.len >= 2 and text[0] == ' ') {
            return text[1..];
        }
        return text;
    }
};

// ── Grammar State ───────────────────────────────────────────────

/// A position inside a rule: the element the stack will match next.
const Pos = extern struct {
    rule: u32,
    elem: u32,
};

/// Deepest rule stack a state may hold. A deeper stack (deep nesting, or
/// left recursion, which never stops growing) overflows instead of growing.
const max_stack_depth: usize = 128;
/// Distinct stacks one state may hold after a character. The grammar is
/// matched as a set of stacks so every alternative stays live until a
/// character rules it out.
const max_live_stacks: usize = 128;
/// Rule positions summed over the live stacks.
const max_live_positions: usize = max_live_stacks * 32;
/// Stacks generated while expanding one character, before deduplication
/// down to the live set.
const max_work_stacks: usize = 512;
const max_work_positions: usize = max_work_stacks * 32;

/// Stack count at which `StackSet.addUnique` builds its open-addressing index
/// to avoid O(n^2) linear scans during `expand`.
const stack_hash_threshold: u32 = 16;
const stack_empty_slot: u32 = std.math.maxInt(u32);

/// A deduplicated set of rule stacks in one preallocated position pool.
/// Fixed capacity: matching never allocates after `init`.
const StackSet = struct {
    positions: []Pos,
    starts: []u32,
    lens: []u32,
    /// Open-addressing slot -> stack index map (`stack_empty_slot` = vacant).
    /// Sized to `2 * max_stacks` (load factor <= 0.5). Built lazily on the
    /// first insert past `stack_hash_threshold` so small sets skip clearing it.
    hash_table: []u32,
    n: u32 = 0,
    used: u32 = 0,
    hash_indexed: bool = false,

    fn init(allocator: std.mem.Allocator, max_stacks: usize, max_positions: usize) error{OutOfMemory}!StackSet {
        std.debug.assert(std.math.isPowerOfTwo(max_stacks));
        const positions = try allocator.alloc(Pos, max_positions);
        errdefer allocator.free(positions);
        const starts = try allocator.alloc(u32, max_stacks);
        errdefer allocator.free(starts);
        const lens = try allocator.alloc(u32, max_stacks);
        errdefer allocator.free(lens);
        const hash_table = try allocator.alloc(u32, max_stacks * 2);
        return .{ .positions = positions, .starts = starts, .lens = lens, .hash_table = hash_table };
    }

    fn deinit(self: *StackSet, allocator: std.mem.Allocator) void {
        allocator.free(self.positions);
        allocator.free(self.starts);
        allocator.free(self.lens);
        allocator.free(self.hash_table);
    }

    fn clear(self: *StackSet) void {
        self.n = 0;
        self.used = 0;
        self.hash_indexed = false;
    }

    fn get(self: *const StackSet, i: usize) []const Pos {
        return self.positions[self.starts[i]..][0..self.lens[i]];
    }

    fn hashStack(s: []const Pos) u64 {
        return std.hash.Wyhash.hash(0, std.mem.sliceAsBytes(s));
    }

    fn buildHashIndex(self: *StackSet) void {
        @memset(self.hash_table, stack_empty_slot);
        const mask = self.hash_table.len - 1;
        for (0..self.n) |i| {
            var slot = @as(usize, @truncate(hashStack(self.get(i)))) & mask;
            while (self.hash_table[slot] != stack_empty_slot) {
                slot = (slot + 1) & mask;
            }
            self.hash_table[slot] = @intCast(i);
        }
        self.hash_indexed = true;
    }

    /// Add `s` unless an equal stack is already present.
    fn addUnique(self: *StackSet, s: []const Pos) error{GrammarStateOverflow}!void {
        const bytes = std.mem.sliceAsBytes(s);
        if (self.n >= stack_hash_threshold) {
            if (!self.hash_indexed) self.buildHashIndex();
            const mask = self.hash_table.len - 1;
            var slot = @as(usize, @truncate(hashStack(s))) & mask;
            while (true) {
                const idx = self.hash_table[slot];
                if (idx == stack_empty_slot) {
                    if (self.n == self.starts.len or self.used + s.len > self.positions.len) return error.GrammarStateOverflow;
                    @memcpy(self.positions[self.used..][0..s.len], s);
                    self.starts[self.n] = self.used;
                    self.lens[self.n] = @intCast(s.len);
                    self.used += @intCast(s.len);
                    self.hash_table[slot] = self.n;
                    self.n += 1;
                    return;
                }
                if (self.lens[idx] == s.len and std.mem.eql(u8, std.mem.sliceAsBytes(self.get(idx)), bytes)) return;
                slot = (slot + 1) & mask;
            }
        }
        for (0..self.n) |i| {
            if (self.lens[i] == s.len and std.mem.eql(u8, std.mem.sliceAsBytes(self.get(i)), bytes)) return;
        }
        if (self.n == self.starts.len or self.used + s.len > self.positions.len) return error.GrammarStateOverflow;
        @memcpy(self.positions[self.used..][0..s.len], s);
        self.starts[self.n] = self.used;
        self.lens[self.n] = @intCast(s.len);
        self.used += @intCast(s.len);
        self.n += 1;
    }
};

/// A stack under construction: a copy of a live stack plus the positions an
/// expansion step pushes.
const StackBuf = struct {
    items: [max_stack_depth]Pos = undefined,
    len: usize = 0,

    fn from(s: []const Pos) StackBuf {
        var b: StackBuf = .{};
        @memcpy(b.items[0..s.len], s);
        b.len = s.len;
        return b;
    }

    fn push(self: *StackBuf, p: Pos) error{GrammarStateOverflow}!void {
        if (self.len == max_stack_depth) return error.GrammarStateOverflow;
        self.items[self.len] = p;
        self.len += 1;
    }

    fn slice(self: *const StackBuf) []const Pos {
        return self.items[0..self.len];
    }
};

/// Tracks constrained decoding as the set of rule stacks consistent with the
/// text accepted so far. Every stack's top is a character element ready to
/// match, or the stack is empty (the root is fully matched). Alternatives
/// therefore backtrack: a branch dies only when a character rules it out.
/// All storage is allocated by `init`; accepting characters and masking
/// logits do not allocate.
pub const GrammarState = struct {
    grammar: *const Grammar,
    live: StackSet,
    /// Scratch for `acceptChar`, `maskLogits` and `singleValidToken`.
    next: StackSet,
    spare: StackSet,
    work: StackSet,

    /// Expand the root rule into the initial live set. Uses the grammar's
    /// allocator. `error.GrammarStateOverflow` means the grammar expands past
    /// the fixed capacity before the first character (left recursion, or
    /// nesting deeper than `max_stack_depth`).
    pub fn init(grammar: *const Grammar) error{ OutOfMemory, GrammarStateOverflow }!GrammarState {
        const a = grammar.allocator;
        var live = try StackSet.init(a, max_live_stacks, max_live_positions);
        errdefer live.deinit(a);
        var next = try StackSet.init(a, max_live_stacks, max_live_positions);
        errdefer next.deinit(a);
        var spare = try StackSet.init(a, max_live_stacks, max_live_positions);
        errdefer spare.deinit(a);
        var work = try StackSet.init(a, max_work_stacks, max_work_positions);
        errdefer work.deinit(a);
        var state = GrammarState{ .grammar = grammar, .live = live, .next = next, .spare = spare, .work = work };
        state.work.clear();
        for (grammar.rules[grammar.root_id].alt_starts) |start| {
            try state.work.addUnique(&.{.{ .rule = grammar.root_id, .elem = start }});
        }
        state.live.clear();
        try state.expand(&state.live);
        return state;
    }

    /// Free the stack sets.
    pub fn deinit(self: *GrammarState) void {
        const a = self.grammar.allocator;
        self.live.deinit(a);
        self.next.deinit(a);
        self.spare.deinit(a);
        self.work.deinit(a);
    }

    /// Accept byte `c` if any live stack allows it. Returns false and leaves
    /// the state unchanged when no stack does, or when matching would exceed
    /// the fixed capacity.
    pub fn acceptChar(self: *GrammarState, c: u8) bool {
        self.step(&self.live, c, &self.next) catch return false;
        if (self.next.n == 0) return false;
        std.mem.swap(StackSet, &self.live, &self.next);
        return true;
    }

    /// Feed a full token's text through the state machine, accepting characters one by one.
    /// Strips BPE multi-byte prefixes via `getEffectiveText` before processing.
    pub fn acceptToken(self: *GrammarState, text: []const u8) void {
        const effective = Grammar.getEffectiveText(text);
        var pos: usize = 0;
        while (pos < effective.len) {
            if (self.isComplete()) break;
            const decoded = decodeCodepoint(effective, pos);
            if (!self.stepCodepoint(decoded.cp)) break;
            pos += decoded.len;
        }
    }

    /// Accept one codepoint. A multi-byte character advances the grammar by
    /// one step, not one step per byte: a byte-wise walk consumes the lead
    /// byte, then rejects (or wrongly accepts) continuation bytes against
    /// the next element, so a literal "café" or a class [α-ω] could never
    /// match its own text. Invalid UTF-8 decodes byte-as-codepoint (see
    /// `decodeCodepoint`), preserving the old one-byte step for raw pieces.
    fn stepCodepoint(self: *GrammarState, cp: u32) bool {
        self.step(&self.live, cp, &self.next) catch return false;
        if (self.next.n == 0) return false;
        std.mem.swap(StackSet, &self.live, &self.next);
        return true;
    }

    /// True when the root is fully matched and no alternative can take more text.
    pub fn isComplete(self: *const GrammarState) bool {
        return completeSet(&self.live);
    }

    fn completeSet(set: *const StackSet) bool {
        return set.n == 1 and set.lens[0] == 0;
    }

    /// Whether `text` can follow the live set in full. Uses `next` and
    /// `spare` as scratch; `live` is untouched.
    fn acceptsText(self: *GrammarState, text: []const u8) bool {
        var src: *StackSet = &self.live;
        var dst: *StackSet = &self.next;
        var pos: usize = 0;
        while (pos < text.len) {
            if (completeSet(src)) return false; // grammar finished mid-token
            const decoded = decodeCodepoint(text, pos);
            self.step(src, decoded.cp, dst) catch return false;
            if (dst.n == 0) return false;
            pos += decoded.len;
            src = dst;
            dst = if (dst == &self.next) &self.spare else &self.next;
        }
        return true;
    }

    const FirstByteVerdict = enum { reject, accept_single, check_full };

    /// True if any live stack top can match a codepoint >= 0x80 (either via a
    /// char_range whose upper bound reaches 0x80 or via a negated class).
    fn allowsAnyNonAscii(self: *const GrammarState) bool {
        const rules = self.grammar.rules;
        for (0..self.live.n) |i| {
            const s = self.live.get(i);
            if (s.len == 0) continue;
            const top = s[s.len - 1];
            const e = rules[top.rule].elements[top.elem];
            switch (e.type) {
                .char_range, .char_range_opt, .char_range_star => {
                    if (e.hi >= 0x80) return true;
                },
                .char_not, .char_not_opt, .char_not_star => return true,
                else => unreachable,
            }
        }
        return false;
    }

    /// Initialize a stack-local tri-state first-byte cache:
    /// 0 = unknown, 1 = reject, 2 = single byte accepted.
    /// Rejects bytes >= 0x80 upfront only when no live stack can accept any
    /// codepoint >= 0x80.
    fn initFirstByteCache(self: *const GrammarState, cache: *[256]u8) void {
        @memset(cache, 0);
        if (!self.allowsAnyNonAscii()) {
            @memset(cache[0x80..], 1);
        }
    }

    /// Check `effective[0]` against the lazy tri-state cache. Only single-byte
    /// UTF-8 outcomes are cached directly (ASCII 0x00..0x7F and bytes outside
    /// 0xC2..0xF4, which `decodeCodepoint` always yields as raw 1-byte values);
    /// valid multi-byte UTF-8 lead bytes fall through unless rejected upfront
    /// by `initFirstByteCache`.
    fn checkFirstByte(self: *GrammarState, cache: *[256]u8, effective: []const u8) FirstByteVerdict {
        std.debug.assert(effective.len > 0);
        const b = effective[0];
        if (cache[b] == 0) {
            if (b >= 0xC2 and b <= 0xF4) return .check_full;
            cache[b] = if (self.acceptsText(&.{b})) 2 else 1;
        }
        if (cache[b] == 1) return .reject;
        return if (effective.len == 1) .accept_single else .check_full;
    }

    /// Match `c` against every stack in `src` and write the expanded result to `dst`.
    fn step(self: *GrammarState, src: *const StackSet, c: u32, dst: *StackSet) error{GrammarStateOverflow}!void {
        const rules = self.grammar.rules;
        self.work.clear();
        for (0..src.n) |i| {
            const s = src.get(i);
            if (s.len == 0) continue;
            const top = s[s.len - 1];
            const elems = rules[top.rule].elements;
            const e = elems[top.elem];
            const uc: u32 = c; // codepoint; ASCII literals arrive as their byte value
            var b = StackBuf.from(s[0 .. s.len - 1]);
            switch (e.type) {
                .char_range, .char_range_opt => {
                    if (uc < e.lo or uc > e.hi) continue;
                    try pushCont(&b, elems, top.rule, top.elem + 1);
                },
                .char_range_star => {
                    if (uc < e.lo or uc > e.hi) continue;
                    b = StackBuf.from(s); // match and stay on the repetition
                },
                .char_not, .char_not_opt, .char_not_star => {
                    const run = e.run;
                    if (!charNotAccepts(elems[top.elem..][0..run], uc)) continue;
                    if (e.type == .char_not_star) {
                        b = StackBuf.from(s);
                    } else {
                        try pushCont(&b, elems, top.rule, top.elem + run);
                    }
                },
                // Expansion leaves only character elements on top.
                else => unreachable,
            }
            try self.work.addUnique(b.slice());
        }
        dst.clear();
        try self.expand(dst);
    }

    /// Expand every stack in `work` until its top is a character element or
    /// it is empty, and add those to `dst`. `work` grows as it is processed;
    /// its deduplication ends cycles that consume no input.
    fn expand(self: *GrammarState, dst: *StackSet) error{GrammarStateOverflow}!void {
        const rules = self.grammar.rules;
        var wi: usize = 0;
        while (wi < self.work.n) : (wi += 1) {
            const s = self.work.get(wi);
            if (s.len == 0) {
                try dst.addUnique(s);
                continue;
            }
            const top = s[s.len - 1];
            const elems = rules[top.rule].elements;
            const e = elems[top.elem];
            const base = s[0 .. s.len - 1];
            switch (e.type) {
                .end, .alt => try self.work.addUnique(base), // alternative finished
                .char_range, .char_not => try dst.addUnique(s),
                .char_range_star, .char_range_opt, .char_not_star, .char_not_opt => {
                    try dst.addUnique(s);
                    const run: u32 = if (e.type == .char_not_star or e.type == .char_not_opt)
                        e.run
                    else
                        1;
                    var skip = StackBuf.from(base);
                    try pushCont(&skip, elems, top.rule, top.elem + run);
                    try self.work.addUnique(skip.slice());
                },
                .rule_ref, .rule_ref_opt, .rule_ref_star => {
                    if (e.type != .rule_ref) {
                        var skip = StackBuf.from(base);
                        try pushCont(&skip, elems, top.rule, top.elem + 1);
                        try self.work.addUnique(skip.slice());
                    }
                    for (rules[e.lo].alt_starts) |start| {
                        var enter = StackBuf.from(base);
                        if (e.type == .rule_ref_star) {
                            try enter.push(top); // come back to repeat
                        } else {
                            try pushCont(&enter, elems, top.rule, top.elem + 1);
                        }
                        try enter.push(.{ .rule = e.lo, .elem = start });
                        try self.work.addUnique(enter.slice());
                    }
                },
                // The parser rewrites x+ as x x*.
                .char_range_plus, .char_not_plus, .rule_ref_plus => unreachable,
            }
        }
    }

    /// Push the continuation at `elem` unless the alternative ends there, so a
    /// finished rule leaves the stack instead of waiting to be popped (keeps
    /// right recursion at constant depth).
    fn pushCont(b: *StackBuf, elems: []const Element, rule: u32, elem: u32) error{GrammarStateOverflow}!void {
        switch (elems[elem].type) {
            .end, .alt => {},
            else => try b.push(.{ .rule = rule, .elem = elem }),
        }
    }

    fn charNotAccepts(run: []const Element, c: u32) bool {
        for (run) |e| {
            if (c >= e.lo and c <= e.hi) return false;
        }
        return true;
    }
};

// ── GBNF Parser ─────────────────────────────────────────────────

const UnresolvedRef = struct {
    name: []const u8, // name to resolve
};

const Parser = struct {
    allocator: std.mem.Allocator,
    input: []const u8,
    pos: usize = 0,
    rules: std.ArrayList(Rule),
    rule_names: std.StringHashMap(u32),
    elements: std.ArrayList(Element),
    unresolved: std.ArrayList(UnresolvedRef) = .empty,

    fn init(allocator: std.mem.Allocator, input: []const u8) Parser {
        return .{
            .allocator = allocator,
            .input = input,
            .rules = .empty,
            .rule_names = std.StringHashMap(u32).init(allocator),
            .elements = .empty,
        };
    }

    fn parseGrammar(self: *Parser) !Grammar {
        errdefer {
            for (self.rules.items) |rule| {
                self.allocator.free(rule.elements);
                self.allocator.free(rule.alt_starts);
            }
            self.rules.deinit(self.allocator);
            self.elements.deinit(self.allocator);
            self.unresolved.deinit(self.allocator);
            self.rule_names.deinit();
        }
        // Pass 1: collect all rule names so forward references resolve correctly
        {
            var scan_pos: usize = 0;
            while (scan_pos < self.input.len) {
                // Skip whitespace
                while (scan_pos < self.input.len and (self.input[scan_pos] == ' ' or self.input[scan_pos] == '\t' or self.input[scan_pos] == '\r')) : (scan_pos += 1) {}
                if (scan_pos >= self.input.len) break;
                if (self.input[scan_pos] == '#' or self.input[scan_pos] == '\n') {
                    while (scan_pos < self.input.len and self.input[scan_pos] != '\n') : (scan_pos += 1) {}
                    if (scan_pos < self.input.len) scan_pos += 1;
                    continue;
                }
                // Read rule name
                const name_start = scan_pos;
                while (scan_pos < self.input.len and (std.ascii.isAlphanumeric(self.input[scan_pos]) or self.input[scan_pos] == '_' or self.input[scan_pos] == '-')) : (scan_pos += 1) {}
                const name = self.input[name_start..scan_pos];
                if (name.len == 0) {
                    scan_pos += 1;
                    continue;
                }
                // Skip to ::=
                while (scan_pos < self.input.len and (self.input[scan_pos] == ' ' or self.input[scan_pos] == '\t')) : (scan_pos += 1) {}
                if (scan_pos + 3 <= self.input.len and std.mem.eql(u8, self.input[scan_pos..][0..3], "::=")) {
                    // Pre-register with placeholder, actual ID assigned in pass 2
                    if (!self.rule_names.contains(name)) {
                        try self.rule_names.put(name, unresolved_rule_id);
                    }
                }
                // Skip to next line
                while (scan_pos < self.input.len and self.input[scan_pos] != '\n') : (scan_pos += 1) {}
                if (scan_pos < self.input.len) scan_pos += 1;
            }
        }

        // Pass 2: parse rule bodies (synthetic rules from groups get real IDs)
        while (self.pos < self.input.len) {
            if (self.rules.items.len >= max_rules) return error.TooManyRules;
            self.skipWs();
            if (self.pos >= self.input.len) break;
            if (self.input[self.pos] == '#' or self.input[self.pos] == '\n') {
                self.skipLine();
                continue;
            }
            try self.parseRule();
        }

        self.elements.deinit(self.allocator);
        self.elements = .empty;

        for (self.unresolved.items, 0..) |ref, i| {
            const placeholder: u32 = forward_ref_base + @as(u32, @intCast(i));
            const resolved_id = self.rule_names.get(ref.name) orelse return error.UndefinedRule;
            if (resolved_id == unresolved_rule_id) return error.UndefinedRule;
            for (self.rules.items) |rule| {
                for (rule.elements) |*elem| {
                    switch (elem.type) {
                        .rule_ref, .rule_ref_star, .rule_ref_opt, .rule_ref_plus => {
                            if (elem.lo == placeholder) elem.lo = resolved_id;
                        },
                        else => {},
                    }
                }
            }
        }

        self.unresolved.deinit(self.allocator);
        self.unresolved = .empty;
        // Pass 1 registers `root` with the placeholder even when pass 2
        // skips its line (junk before the name), so absence alone is not
        // proof a root rule was parsed; the placeholder means none was.
        const root_id = self.rule_names.get("root") orelse return error.MissingRootRule;
        if (root_id == unresolved_rule_id) return error.MissingRootRule;
        for (self.rules.items) |*rule| {
            var n_alts: usize = 1;
            for (rule.elements) |e| n_alts += @intFromBool(e.type == .alt);
            const starts = try self.allocator.alloc(u32, n_alts);
            starts[0] = 0;
            var k: usize = 1;
            for (rule.elements, 0..) |e, i| if (e.type == .alt) {
                starts[k] = @intCast(i + 1);
                k += 1;
            };
            rule.alt_starts = starts;
        }
        return Grammar{
            .allocator = self.allocator,
            .rules = try self.rules.toOwnedSlice(self.allocator),
            .root_id = root_id,
            .rule_names = self.rule_names,
        };
    }

    fn parseRule(self: *Parser) !void {
        const name_start = self.pos;
        while (self.pos < self.input.len and (std.ascii.isAlphanumeric(self.input[self.pos]) or self.input[self.pos] == '_' or self.input[self.pos] == '-')) : (self.pos += 1) {}
        const name = self.input[name_start..self.pos];
        if (name.len == 0) {
            self.skipLine();
            return;
        }

        self.skipWs();
        // Expect ::=
        if (self.pos + 3 <= self.input.len and std.mem.eql(u8, self.input[self.pos..][0..3], "::=")) {
            self.pos += 3;
        } else return;

        // The name keeps its pass-1 placeholder while the body is parsed: the
        // body may append synthetic rules, so this rule's ID is known only
        // afterwards, and a self-reference resolves with the forward refs.
        const elem_start = self.elements.items.len;
        try self.parseAlternatives();
        try self.elements.append(self.allocator, .{ .type = .end });

        const elems = try self.allocator.dupe(Element, self.elements.items[elem_start..]);
        self.elements.shrinkRetainingCapacity(elem_start);

        errdefer self.allocator.free(elems);
        try self.rule_names.put(name, @intCast(self.rules.items.len));
        try self.rules.append(self.allocator, .{ .name = name, .elements = elems });
    }

    const ParseError = error{ OutOfMemory, TooManyRules, GrammarTooLarge, UndefinedRule };

    fn parseAlternatives(self: *Parser) ParseError!void {
        try self.parseSequence();
        while (self.pos < self.input.len) {
            self.skipWs();
            if (self.pos < self.input.len and self.input[self.pos] == '|') {
                try self.elements.append(self.allocator, .{ .type = .alt });
                self.pos += 1;
                try self.parseSequence();
            } else break;
        }
    }

    fn parseSequence(self: *Parser) ParseError!void {
        while (self.pos < self.input.len) {
            self.skipWs();
            if (self.pos >= self.input.len) break;
            const c = self.input[self.pos];
            if (c == '\n' or c == '|' or c == ')') break;
            if (c == '#') {
                self.skipLine();
                break;
            }
            try self.parseElement();
        }
    }

    fn parseElement(self: *Parser) ParseError!void {
        self.skipWs();
        if (self.pos >= self.input.len) return;

        const elem_start = self.elements.items.len;
        const c = self.input[self.pos];
        if (c == '"') {
            try self.parseString();
        } else if (c == '[') {
            try self.parseCharClass();
        } else if (c == '(') {
            self.pos += 1;
            // Save current elements, parse group into separate buffer, create synthetic rule
            const group_start = self.elements.items.len;
            try self.parseAlternatives();
            if (self.pos < self.input.len and self.input[self.pos] == ')') self.pos += 1;
            try self.replaceWithSyntheticRule(group_start);
        } else if (std.ascii.isAlphanumeric(c) or c == '_' or c == '-') {
            try self.parseRuleRef();
        } else {
            self.pos += 1;
        }

        // Repetition modifiers: *, +, ? apply to the whole element just parsed.
        if (self.pos < self.input.len) {
            const mod = self.input[self.pos];
            if (mod == '*' or mod == '+' or mod == '?') {
                self.pos += 1;
                const produced = self.elements.items.len - elem_start;
                if (produced == 0) return; // `""*`: nothing to repeat
                // A multi-character string or a multi-range negated class
                // repeats as a unit only inside its own rule.
                if (produced > 1) try self.replaceWithSyntheticRule(elem_start);
                const last = self.elements.lastPtr().?;
                const star: ElementType, const opt: ElementType = switch (last.type) {
                    .char_range => .{ .char_range_star, .char_range_opt },
                    .char_not => .{ .char_not_star, .char_not_opt },
                    .rule_ref => .{ .rule_ref_star, .rule_ref_opt },
                    else => unreachable, // parsing emits only these as a lone element
                };
                switch (mod) {
                    // x+ is x x*: one mandatory match, then zero or more.
                    '+' => {
                        var rest = last.*;
                        rest.type = star;
                        try self.elements.append(self.allocator, rest);
                    },
                    '*' => last.type = star,
                    '?' => last.type = opt,
                    else => unreachable,
                }
            }
        }
    }

    /// Move `elements[start..]` into a new synthetic rule and emit one
    /// `rule_ref` to it in their place, so a following `*`/`+`/`?` and the
    /// rule's `.alt` sentinels apply to the whole construct.
    fn replaceWithSyntheticRule(self: *Parser, start: usize) ParseError!void {
        if (self.rules.items.len >= max_rules) return error.TooManyRules;
        const body = self.elements.items[start..];
        const rule_elems = try self.allocator.alloc(Element, body.len + 1);
        errdefer self.allocator.free(rule_elems);
        @memcpy(rule_elems[0..body.len], body);
        rule_elems[body.len] = .{ .type = .end };
        self.elements.shrinkRetainingCapacity(start);

        const synth_id: u32 = @intCast(self.rules.items.len);
        try self.rules.append(self.allocator, .{ .name = "_group", .elements = rule_elems });
        try self.elements.append(self.allocator, .{ .type = .rule_ref, .lo = synth_id });
    }

    fn parseString(self: *Parser) !void {
        self.pos += 1;
        while (self.pos < self.input.len and self.input[self.pos] != '"') {
            var cp = decodeCodepoint(self.input, self.pos).cp;
            var adv: usize = decodeCodepoint(self.input, self.pos).len;
            if (self.input[self.pos] == '\\' and self.pos + 1 < self.input.len) {
                cp = switch (self.input[self.pos + 1]) {
                    'n' => '\n',
                    't' => '\t',
                    'r' => '\r',
                    '\\' => '\\',
                    '"' => '"',
                    else => decodeCodepoint(self.input, self.pos + 1).cp,
                };
                adv = 1 + decodeCodepoint(self.input, self.pos + 1).len;
            }
            try self.elements.append(self.allocator, .{ .type = .char_range, .lo = cp, .hi = cp });
            self.pos += adv;
        }
        if (self.pos < self.input.len) self.pos += 1;
    }

    fn parseCharClass(self: *Parser) !void {
        self.pos += 1;
        var negate = false;
        if (self.pos < self.input.len and self.input[self.pos] == '^') {
            negate = true;
            self.pos += 1;
        }
        // Collect all ranges in the character class first.
        const RangePair = struct { lo: u32, hi: u32 };
        var ranges: [max_char_class_ranges]RangePair = undefined;
        var n_ranges: usize = 0;
        while (self.pos < self.input.len and self.input[self.pos] != ']') {
            // Codepoints, not bytes: [α-ω] is U+03B1..U+03C9; read byte-wise
            // the range was lo=0xCE hi=0xB1 (empty), so it matched nothing.
            var lo: u32 = decodeCodepoint(self.input, self.pos).cp;
            const lo_len: usize = decodeCodepoint(self.input, self.pos).len;
            self.pos += lo_len;
            // Handle escape sequences inside character class
            if (lo == '\\' and self.pos < self.input.len) {
                const esc = decodeCodepoint(self.input, self.pos);
                lo = switch (self.input[self.pos]) {
                    'n' => 0x0A,
                    't' => 0x09,
                    'r' => 0x0D,
                    '\\' => 0x5C,
                    ']' => 0x5D,
                    '-' => 0x2D,
                    else => esc.cp,
                };
                self.pos += esc.len;
            }
            var hi = lo;
            if (self.pos + 1 < self.input.len and self.input[self.pos] == '-' and self.input[self.pos + 1] != ']') {
                self.pos += 1;
                const hi_dec = decodeCodepoint(self.input, self.pos);
                hi = hi_dec.cp;
                self.pos += hi_dec.len;
                // Handle escape sequences for range endpoint
                if (hi == '\\' and self.pos < self.input.len) {
                    const esc = decodeCodepoint(self.input, self.pos);
                    hi = switch (self.input[self.pos]) {
                        'n' => 0x0A,
                        't' => 0x09,
                        'r' => 0x0D,
                        '\\' => 0x5C,
                        ']' => 0x5D,
                        '-' => 0x2D,
                        else => esc.cp,
                    };
                    self.pos += esc.len;
                }
            }
            if (n_ranges >= ranges.len) return error.GrammarTooLarge;
            ranges[n_ranges] = .{ .lo = lo, .hi = hi };
            n_ranges += 1;
        }
        if (self.pos < self.input.len) self.pos += 1;
        // An empty range (lo > hi): `[]` matches nothing, `[^]` matches any byte.
        if (n_ranges == 0) {
            try self.elements.append(self.allocator, .{ .type = if (negate) .char_not else .char_range, .lo = 1, .hi = 0 });
            return;
        }
        // Negated class: one element per range, the first carrying the count,
        // matched together as one class.
        if (negate) {
            for (ranges[0..n_ranges], 0..) |r, i| {
                try self.elements.append(self.allocator, .{ .type = .char_not, .lo = r.lo, .hi = r.hi, .run = if (i == 0) @intCast(n_ranges) else 1 });
            }
            return;
        }
        if (n_ranges == 1) {
            try self.elements.append(self.allocator, .{ .type = .char_range, .lo = ranges[0].lo, .hi = ranges[0].hi });
            return;
        }
        // Multi-range non-negated class: a synthetic rule of one-range
        // alternatives, so the matcher accepts any single character from the
        // union. Inline `.alt` sentinels would split the enclosing rule.
        const class_start = self.elements.items.len;
        for (ranges[0..n_ranges], 0..) |r, i| {
            if (i > 0) try self.elements.append(self.allocator, .{ .type = .alt });
            try self.elements.append(self.allocator, .{ .type = .char_range, .lo = r.lo, .hi = r.hi });
        }
        try self.replaceWithSyntheticRule(class_start);
    }

    fn parseRuleRef(self: *Parser) ParseError!void {
        const start = self.pos;
        while (self.pos < self.input.len and (std.ascii.isAlphanumeric(self.input[self.pos]) or self.input[self.pos] == '_' or self.input[self.pos] == '-')) : (self.pos += 1) {}
        const name = self.input[start..self.pos];
        // Pass 1 registered every defined name, so a miss is a typo or a missing rule.
        const rule_id = self.rule_names.get(name) orelse return error.UndefinedRule;
        if (rule_id != unresolved_rule_id) {
            try self.elements.append(self.allocator, .{ .type = .rule_ref, .lo = rule_id });
        } else {
            const placeholder: u32 = std.math.add(u32, forward_ref_base, std.math.cast(u32, self.unresolved.items.len) orelse
                return error.GrammarTooLarge) catch return error.GrammarTooLarge;
            if (placeholder == unresolved_rule_id) return error.GrammarTooLarge;
            try self.elements.append(self.allocator, .{ .type = .rule_ref, .lo = placeholder });
            try self.unresolved.append(self.allocator, .{
                .name = name,
            });
        }
    }

    fn skipWs(self: *Parser) void {
        while (self.pos < self.input.len and (self.input[self.pos] == ' ' or self.input[self.pos] == '\t' or self.input[self.pos] == '\r')) : (self.pos += 1) {}
    }

    fn skipLine(self: *Parser) void {
        while (self.pos < self.input.len and self.input[self.pos] != '\n') : (self.pos += 1) {}
        if (self.pos < self.input.len) self.pos += 1;
    }
};

// ── JSON Schema → GBNF Converter ────────────────────────────────

/// Primitive rules every converted schema can reference.
const schema_shared_rules =
    \\string ::= "\"" ([^"\\] | "\\" (["\\/bfnrt] | "u" hex hex hex hex))* "\""
    \\hex ::= [0-9a-fA-F]
    \\number ::= "-"? ("0" | [1-9] [0-9]*) ("." [0-9]+)? ([eE] [-+]? [0-9]+)?
    \\integer ::= "-"? ("0" | [1-9] [0-9]*)
    \\boolean ::= "true" | "false"
    \\null ::= "null"
    \\ws ::= [ \t\n\r]*
    \\value ::= object | array | string | number | boolean | null
    \\object ::= "{" ws (string ws ":" ws value (ws "," ws string ws ":" ws value)*)? ws "}"
    \\array ::= "[" ws (value (ws "," ws value)*)? ws "]"
    \\
;

/// Converts a JSON schema, parsed with std.json, to GBNF. Keywords are read
/// only from the schema object they belong to, never from nested schemas.
const SchemaConverter = struct {
    allocator: std.mem.Allocator,
    rules: std.ArrayList(u8),

    fn init(allocator: std.mem.Allocator) SchemaConverter {
        return .{
            .allocator = allocator,
            .rules = .empty,
        };
    }

    fn deinit(self: *SchemaConverter) void {
        self.rules.deinit(self.allocator);
    }

    const ConvertError = error{ OutOfMemory, InvalidSchema, GrammarTooLarge };

    /// Return the GBNF text for `schema_json`, owned by the caller.
    fn convert(self: *SchemaConverter, schema_json: []const u8) ConvertError![]u8 {
        var arena = std.heap.ArenaAllocator.init(self.allocator);
        defer arena.deinit();
        // Numbers stay as their source text so enum literals match it exactly.
        const schema = std.json.parseFromSliceLeaky(std.json.Value, arena.allocator(), schema_json, .{ .parse_numbers = false }) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            else => return error.InvalidSchema,
        };
        try self.emit(schema_shared_rules);
        try self.emitRule(arena.allocator(), "root", schema, 0);
        return self.rules.toOwnedSlice(self.allocator);
    }

    fn emitRule(self: *SchemaConverter, arena: std.mem.Allocator, name: []const u8, schema: std.json.Value, depth: usize) ConvertError!void {
        // Past the depth limit, or a non-object schema (`true`, `{}`'s
        // boolean form): accept any JSON value.
        const obj = switch (schema) {
            .object => |o| o,
            else => return self.emitAlias(name, "value"),
        };
        if (depth > max_schema_depth) return self.emitAlias(name, "value");

        if (obj.get("enum")) |values| {
            const items = switch (values) {
                .array => |a| a.items,
                else => return error.InvalidSchema,
            };
            if (items.len == 0) return error.InvalidSchema;
            try self.emit(name);
            try self.emit(" ::= ");
            for (items, 0..) |v, i| {
                if (i > 0) try self.emit(" | ");
                try self.emitJsonLiteral(arena, v);
            }
            try self.emit("\n");
            return;
        }

        const type_name = if (obj.get("type")) |t| switch (t) {
            .string => |s| s,
            else => return error.InvalidSchema,
        } else return self.emitAlias(name, "value");

        if (std.mem.eql(u8, type_name, "object")) return self.emitObject(arena, name, obj, depth);
        if (std.mem.eql(u8, type_name, "array")) return self.emitArray(arena, name, obj, depth);
        const simple_types = [_][]const u8{ "string", "number", "integer", "boolean", "null" };
        for (simple_types) |st| {
            if (std.mem.eql(u8, type_name, st)) return self.emitAlias(name, st);
        }
        return error.InvalidSchema;
    }

    fn emitAlias(self: *SchemaConverter, name: []const u8, target: []const u8) ConvertError!void {
        try self.emit(name);
        try self.emit(" ::= ");
        try self.emit(target);
        try self.emit("\n");
    }

    fn emitObject(self: *SchemaConverter, arena: std.mem.Allocator, name: []const u8, obj: std.json.ObjectMap, depth: usize) ConvertError!void {
        const props = if (obj.get("properties")) |p| switch (p) {
            .object => |o| o,
            else => return error.InvalidSchema,
        } else return self.emitAlias(name, "object");
        if (props.count() > max_json_properties) return error.GrammarTooLarge;

        // Emission order: required properties first (mandatory, in listed
        // order), then the rest optional. A required name with no declared
        // property still gates, against an unconstrained `value`. Ignoring
        // `required` let the model omit fields the caller declared
        // mandatory while the response still claimed schema conformance.
        var entry_keys: [max_json_properties][]const u8 = undefined;
        var entry_schemas: [max_json_properties]?std.json.Value = undefined;
        var n_req: usize = 0;
        var n_total: usize = 0;
        if (obj.get("required")) |req| switch (req) {
            .array => |arr| for (arr.items) |item| {
                if (item != .string) continue;
                const key = item.string;
                var dup = false;
                for (entry_keys[0..n_total]) |seen_key| {
                    if (std.mem.eql(u8, seen_key, key)) {
                        dup = true;
                        break;
                    }
                }
                if (dup) continue;
                if (n_total >= max_json_properties) return error.GrammarTooLarge;
                entry_keys[n_total] = key;
                entry_schemas[n_total] = props.get(key);
                n_total += 1;
                n_req += 1;
            },
            else => return error.InvalidSchema,
        };
        for (props.keys()) |key| {
            var dup = false;
            for (entry_keys[0..n_total]) |seen_key| {
                if (std.mem.eql(u8, seen_key, key)) {
                    dup = true;
                    break;
                }
            }
            if (dup) continue;
            // props.count() <= cap and required entries already counted, so
            // a required name outside `properties` can push past it.
            if (n_total >= max_json_properties) return error.GrammarTooLarge;
            entry_keys[n_total] = key;
            entry_schemas[n_total] = props.get(key);
            n_total += 1;
        }
        if (n_total == 0) {
            try self.emit(name);
            try self.emit(" ::= \"{\" ws \"}\"\n");
            return;
        }

        // Emit: root ::= "{" ws "\"req1\"" ws ":" ws root-0 ws "," ws
        // "\"req2\"" ... (ws "," ws "\"opt\"" ws ":" ws root-N)? ws "}",
        // then one sub-rule per property. The line is finished first: a
        // sub-rule written mid-line would land inside this rule's body.
        var sub_name_bufs: [max_json_properties][max_rule_name_len]u8 = undefined;
        var sub_names: [max_json_properties][]const u8 = undefined;
        try self.emit(name);
        try self.emit(" ::= \"{\" ws ");
        for (entry_keys[0..n_total], 0..) |key, i| {
            // Index, not property name: unique, and always a valid rule name.
            sub_names[i] = std.mem.print(&sub_name_bufs[i], "{s}-{d}", .{ name, i }) catch unreachable; // max_rule_name_len covers max_schema_depth
            if (i < n_req) {
                if (i > 0) try self.emit(" ws \",\" ws ");
                try self.emitJsonLiteral(arena, .{ .string = key });
                try self.emit(" ws \":\" ws ");
                try self.emit(sub_names[i]);
            } else if (i == 0) {
                // No required entry precedes it: bare key, still optional.
                try self.emit("(");
                try self.emitJsonLiteral(arena, .{ .string = key });
                try self.emit(" ws \":\" ws ");
                try self.emit(sub_names[i]);
                try self.emit(")?");
            } else {
                try self.emit(" (ws \",\" ws ");
                try self.emitJsonLiteral(arena, .{ .string = key });
                try self.emit(" ws \":\" ws ");
                try self.emit(sub_names[i]);
                try self.emit(")?");
            }
        }
        try self.emit(" ws \"}\"\n");
        for (entry_schemas[0..n_total], 0..) |maybe_schema, i| {
            if (maybe_schema) |prop_schema| {
                try self.emitRule(arena, sub_names[i], prop_schema, depth + 1);
            } else {
                try self.emitAlias(sub_names[i], "value");
            }
        }
    }

    fn emitArray(self: *SchemaConverter, arena: std.mem.Allocator, name: []const u8, obj: std.json.ObjectMap, depth: usize) ConvertError!void {
        var sub_name_buf: [max_rule_name_len]u8 = undefined;
        const item_rule: []const u8 = if (obj.get("items")) |items| blk: {
            const sub = std.mem.print(&sub_name_buf, "{s}-i", .{name}) catch unreachable; // max_rule_name_len covers max_schema_depth
            try self.emitRule(arena, sub, items, depth + 1);
            break :blk sub;
        } else "value";

        try self.emit(name);
        try self.emit(" ::= \"[\" ws (");
        try self.emit(item_rule);
        try self.emit(" (ws \",\" ws ");
        try self.emit(item_rule);
        try self.emit(")*)? ws \"]\"\n");
    }

    /// Emit a GBNF literal matching the JSON text of `v`: strings keep their
    /// quotes and escapes, numbers their source text.
    fn emitJsonLiteral(self: *SchemaConverter, arena: std.mem.Allocator, v: std.json.Value) ConvertError!void {
        const json_text = std.json.Stringify.valueAlloc(arena, v, .{}) catch return error.OutOfMemory;
        try self.emit("\"");
        for (json_text) |ch| {
            switch (ch) {
                '"', '\\' => {
                    try self.rules.append(self.allocator, '\\');
                    try self.rules.append(self.allocator, ch);
                },
                '\n' => try self.emit("\\n"),
                '\r' => try self.emit("\\r"),
                '\t' => try self.emit("\\t"),
                else => try self.rules.append(self.allocator, ch),
            }
        }
        try self.emit("\"");
    }

    fn emit(self: *SchemaConverter, s: []const u8) ConvertError!void {
        try self.rules.appendSlice(self.allocator, s);
    }
};

// ── Tests ───────────────────────────────────────────────────────

test "parse simple grammar" {
    const allocator = std.testing.allocator;
    var grammar = try Grammar.parse(allocator, "root ::= \"hello\"");
    defer grammar.deinit();
    try std.testing.expectEqual(@as(usize, 1), grammar.rules.len);
    try std.testing.expectEqualStrings("root", grammar.rules[0].name);
}

test "parse strips a leading UTF-8 BOM" {
    // A grammar file saved by a BOM-writing editor must parse like the same
    // file without one: the BOM is not a rule name, and skipping to end of
    // line dropped the first rule (and with it the root) silently.
    var grammar = try Grammar.parse(std.testing.allocator, "\xef\xbb\xbfroot ::= \"hello\"");
    defer grammar.deinit();
    try std.testing.expectEqual(@as(usize, 1), grammar.rules.len);
    try std.testing.expectEqualStrings("root", grammar.rules[0].name);

    var schema_grammar = try Grammar.fromJsonSchema(std.testing.allocator, "\xef\xbb\xbf{\"type\":\"object\",\"properties\":{\"a\":{\"type\":\"string\"}}}");
    defer schema_grammar.deinit();
    try std.testing.expect(schema_grammar.rules.len > 0);
}

test "parse bool grammar" {
    const allocator = std.testing.allocator;
    var grammar = try Grammar.parse(allocator, Grammar.bool_grammar);
    defer grammar.deinit();
    try std.testing.expectEqual(@as(usize, 1), grammar.rules.len);
}

test "char repetition star" {
    const allocator = std.testing.allocator;
    var grammar = try Grammar.parse(allocator, "root ::= [a-z]*");
    defer grammar.deinit();
    var state = try grammar.initState();
    defer state.deinit();

    // Zero matches, should complete immediately (empty string valid)
    try std.testing.expect(state.acceptChar('1') == false);
}

test "char repetition plus" {
    const allocator = std.testing.allocator;
    var grammar = try Grammar.parse(allocator, "root ::= [0-9]+");
    defer grammar.deinit();
    var state = try grammar.initState();
    defer state.deinit();

    // Must match at least one digit
    try std.testing.expect(state.acceptChar('5'));
    try std.testing.expect(state.acceptChar('3'));
    try std.testing.expect(state.acceptChar('a') == false); // stops
}

test "char repetition plus rejects zero matches" {
    const allocator = std.testing.allocator;
    var grammar = try Grammar.parse(allocator, "root ::= [0-9]+ \"x\"");
    defer grammar.deinit();
    var state = try grammar.initState();
    defer state.deinit();

    // Cannot start with 'x', need at least one digit first
    try std.testing.expect(state.acceptChar('x') == false);
    try std.testing.expect(!state.isComplete());

    // Valid path on a fresh state: one-or-more digits then literal x
    var ok = try grammar.initState();
    defer ok.deinit();
    try std.testing.expect(ok.acceptChar('9'));
    try std.testing.expect(ok.acceptChar('x'));
    try std.testing.expect(ok.isComplete());
}

test "grouped repetition star" {
    const allocator = std.testing.allocator;
    // ("ab")* should match "", "ab", "abab", etc.
    var grammar = try Grammar.parse(allocator, "root ::= (\"ab\")*");
    defer grammar.deinit();

    // Verify parse structure: should have 2 rules (synthetic _group + root)
    // _group rule: char_range('a'), char_range('b'), end
    // root rule: rule_ref_star(_group), end
    try std.testing.expectEqual(@as(usize, 2), grammar.rules.len);

    var state = try grammar.initState();
    defer state.deinit();

    // First match
    try std.testing.expect(state.acceptChar('a'));
    try std.testing.expect(state.acceptChar('b'));
    // Second match (repetition)
    try std.testing.expect(state.acceptChar('a'));
    try std.testing.expect(state.acceptChar('b'));
    // 'c' should fail (not 'a' or end)
    try std.testing.expect(state.acceptChar('c') == false);
}

test "json grammar parses" {
    const allocator = std.testing.allocator;
    var grammar = try Grammar.parse(allocator, Grammar.json_grammar);
    defer grammar.deinit();
    // json_grammar defines 9 named rules (root, object, pair, array, value, string, hex, number, ws)
    // plus synthetic groups from repetition/optional expansions
    try std.testing.expect(grammar.rules.len >= 9);
    // Verify rule names include all core JSON rules
    var found_root = false;
    var found_object = false;
    var found_value = false;
    var found_string = false;
    for (grammar.rules) |rule| {
        if (std.mem.eql(u8, rule.name, "root")) found_root = true;
        if (std.mem.eql(u8, rule.name, "object")) found_object = true;
        if (std.mem.eql(u8, rule.name, "value")) found_value = true;
        if (std.mem.eql(u8, rule.name, "string")) found_string = true;
    }
    try std.testing.expect(found_root);
    try std.testing.expect(found_object);
    try std.testing.expect(found_value);
    try std.testing.expect(found_string);

    // Full documents, not just a leading '{': a grammar that accepts the
    // opener but mangles the body (or never completes) must fail here.
    try expectAccepts(&grammar, "{}");
    try expectAccepts(&grammar, "{\"a\":1}");
    try expectAccepts(&grammar, "[1,2]");
    try expectRejects(&grammar, "{\"a\":}");
    try expectRejects(&grammar, "[1,");
}

test "integer grammar" {
    const allocator = std.testing.allocator;
    var grammar = try Grammar.parse(allocator, Grammar.integer_grammar);
    defer grammar.deinit();

    try expectAcceptsPrefix(&grammar, "42");
    try expectAcceptsPrefix(&grammar, "0");
    try expectRejects(&grammar, "4a");
    try expectRejects(&grammar, "");
    try expectRejects(&grammar, "-");
    try expectRejects(&grammar, "4.5");
}

test "integer grammar negative" {
    const allocator = std.testing.allocator;
    var grammar = try Grammar.parse(allocator, Grammar.integer_grammar);
    defer grammar.deinit();

    try expectAcceptsPrefix(&grammar, "-7");
    try expectRejects(&grammar, "-x");
    try expectRejects(&grammar, "--7");
}

test "json schema string type" {
    const allocator = std.testing.allocator;
    var grammar = try Grammar.fromJsonSchema(allocator, "{\"type\": \"string\"}");
    defer grammar.deinit();

    try expectAccepts(&grammar, "\"hi\"");
    try expectAccepts(&grammar, "\"\"");
    try expectRejects(&grammar, "hi");
    try expectRejects(&grammar, "\"hi");
    try expectRejects(&grammar, "\"hi\"x");
}

test "json schema boolean type" {
    const allocator = std.testing.allocator;
    var grammar = try Grammar.fromJsonSchema(allocator, "{\"type\": \"boolean\"}");
    defer grammar.deinit();
    try expectAccepts(&grammar, "true");
    try expectAccepts(&grammar, "false");
    try expectRejects(&grammar, "tru");
    try expectRejects(&grammar, "truex");
    try expectRejects(&grammar, "True");
    try expectRejects(&grammar, "yes");
}

test "json schema enum" {
    const allocator = std.testing.allocator;
    var grammar = try Grammar.fromJsonSchema(allocator, "{\"enum\": [\"red\", \"green\", \"blue\"]}");
    defer grammar.deinit();
    // An enum value is JSON text: strings keep their quotes. The converter
    // used to emit bare `red`, which no JSON document contains.
    try expectAccepts(&grammar, "\"red\"");
    try expectAccepts(&grammar, "\"green\"");
    try expectRejects(&grammar, "red");
    try expectRejects(&grammar, "\"x\"");
}

test "json schema object" {
    const allocator = std.testing.allocator;
    const schema =
        \\{"type": "object", "properties": {"name": {"type": "string"}, "age": {"type": "integer"}}}
    ;
    var grammar = try Grammar.fromJsonSchema(allocator, schema);
    defer grammar.deinit();
    try expectAccepts(&grammar, "{\"name\":\"x\",\"age\":3}");
    try expectAccepts(&grammar, "{}");
    try expectRejects(&grammar, "[1]");
    try expectRejects(&grammar, "{\"name\":1}");
    try expectRejects(&grammar, "{\"age\":\"three\"}");
    try expectRejects(&grammar, "{\"name\":\"x\"");
}

test "json schema array" {
    const allocator = std.testing.allocator;
    var grammar = try Grammar.fromJsonSchema(allocator, "{\"type\": \"array\", \"items\": {\"type\": \"integer\"}}");
    defer grammar.deinit();

    try expectAccepts(&grammar, "[1,2]");
    try expectAccepts(&grammar, "[]");
    try expectRejects(&grammar, "{\"a\":1}");
    try expectRejects(&grammar, "[\"x\"]");
    try expectRejects(&grammar, "[1,]");
}

test "json schema integer" {
    const allocator = std.testing.allocator;
    var grammar = try Grammar.fromJsonSchema(allocator, "{\"type\": \"integer\"}");
    defer grammar.deinit();

    try expectAcceptsPrefix(&grammar, "-5");
    try expectAcceptsPrefix(&grammar, "0");
    try expectRejects(&grammar, "5a");
    try expectRejects(&grammar, "\"5\"");
    try expectRejects(&grammar, "5.0");
}

test "parse empty input returns MissingRootRule" {
    const allocator = std.testing.allocator;
    try std.testing.expectError(error.MissingRootRule, Grammar.parse(allocator, ""));
}

test "parse nonsense input returns MissingRootRule" {
    const allocator = std.testing.allocator;
    try std.testing.expectError(error.MissingRootRule, Grammar.parse(allocator, "!@#$%^&*()"));
}

test "singleValidToken with bool grammar" {
    const allocator = std.testing.allocator;
    var grammar = try Grammar.parse(allocator, Grammar.bool_grammar);
    defer grammar.deinit();
    var state = try grammar.initState();
    defer state.deinit();
    // Vocab: ["t", "r", "true", "false", "f"]
    const vocab = [_][]const u8{ "t", "r", "true", "false", "f" };
    // Initially, both "true" and "false" (and "t" and "f") are valid prefixes
    // so singleValidToken should return null
    try std.testing.expect(grammar.singleValidToken(&state, &vocab) == null);
}

test "singleValidToken with fixed literal" {
    const allocator = std.testing.allocator;
    var grammar = try Grammar.parse(allocator, "root ::= \"yes\"");
    defer grammar.deinit();
    var state = try grammar.initState();
    defer state.deinit();
    // Vocab: "y", "e", "s", "yes", "no"
    const vocab = [_][]const u8{ "y", "e", "s", "yes", "no" };
    // "yes" (idx 3) and "y" (idx 0) are both valid prefixes → null
    try std.testing.expect(grammar.singleValidToken(&state, &vocab) == null);
    // After accepting "y", only "e" (idx 1) is valid
    state.acceptToken("y");
    const result = grammar.singleValidToken(&state, &vocab);
    try std.testing.expectEqual(@as(?u32, 1), result);
}

test "isComplete after full match" {
    const allocator = std.testing.allocator;
    var grammar = try Grammar.parse(allocator, "root ::= \"hi\"");
    defer grammar.deinit();
    var state = try grammar.initState();
    defer state.deinit();

    try std.testing.expect(!state.isComplete());
    try std.testing.expect(state.acceptChar('h'));
    try std.testing.expect(!state.isComplete());
    try std.testing.expect(state.acceptChar('i'));
    try std.testing.expect(state.isComplete());
}

test "maskLogits constrains vocab" {
    const allocator = std.testing.allocator;
    var grammar = try Grammar.parse(allocator, "root ::= \"yes\"");
    defer grammar.deinit();
    var state = try grammar.initState();
    defer state.deinit();

    // Vocab: ["y", "n", "yes", "no"]
    const vocab = [_][]const u8{ "y", "n", "yes", "no" };
    var logits = [_]f32{ 1.0, 2.0, 3.0, 4.0 };
    grammar.maskLogits(&state, &logits, &vocab) catch unreachable;
    // "y" (idx 0) valid prefix, "yes" (idx 2) valid full match
    try std.testing.expect(logits[0] != -std.math.inf(f32));
    try std.testing.expect(logits[2] != -std.math.inf(f32));
    // "n" and "no" should be masked
    try std.testing.expectEqual(-std.math.inf(f32), logits[1]);
    try std.testing.expectEqual(-std.math.inf(f32), logits[3]);
}

test "acceptToken advances state" {
    const allocator = std.testing.allocator;
    var grammar = try Grammar.parse(allocator, "root ::= \"hello\"");
    defer grammar.deinit();
    var state = try grammar.initState();
    defer state.deinit();

    state.acceptToken("hel");
    try std.testing.expect(!state.isComplete());
    try std.testing.expect(state.acceptChar('l'));
    try std.testing.expect(state.acceptChar('o'));
    try std.testing.expect(state.isComplete());
}

test "fuzz: all grammar functions" {
    try std.testing.fuzz({}, struct {
        fn f(_: void, smith: *std.testing.Smith) !void {
            const allocator = std.testing.allocator;

            // --- pub const Grammar.json_grammar / bool_grammar / integer_grammar ---
            const grammars = [_][]const u8{
                Grammar.bool_grammar,
                Grammar.integer_grammar,
                Grammar.json_grammar,
            };

            // --- pub fn Grammar.getEffectiveText ---
            var text_buf: [8]u8 = undefined;
            for (&text_buf, 0..) |*b, i| b.* = smith.valueWithHash(u8, @intCast(i));
            const effective = Grammar.getEffectiveText(&text_buf);
            std.debug.assert(effective.len <= text_buf.len);

            // --- pub fn Grammar.parse (random bytes, exercise error paths) ---
            var input_buf: [32]u8 = undefined;
            for (&input_buf, 0..) |*b, i| b.* = smith.valueWithHash(u8, @as(u32, @intCast(i)) +% 100);
            if (Grammar.parse(allocator, &input_buf)) |*g| {
                var gm = g.*;
                gm.deinit();
            } else |_| {}

            // --- pub fn Grammar.fromJsonSchema (random bytes, exercise error paths) ---
            var schema_buf: [48]u8 = undefined;
            for (&schema_buf, 0..) |*b, i| b.* = smith.valueWithHash(u8, @as(u32, @intCast(i)) +% 200);
            if (Grammar.fromJsonSchema(allocator, &schema_buf)) |*gs| {
                var gsm = gs.*;
                gsm.deinit();
            } else |_| {}

            // --- pub fn Grammar.parse (valid grammar) + pub fn Grammar.deinit ---
            const pick = smith.valueWithHash(u8, 300) % grammars.len;
            var grammar = Grammar.parse(allocator, grammars[pick]) catch return;
            defer grammar.deinit();

            // --- pub fn Grammar.initState ---
            var state = grammar.initState() catch return;
            defer state.deinit();

            // --- pub fn GrammarState.isComplete ---
            std.debug.assert(!state.isComplete());

            // --- pub fn GrammarState.acceptChar ---
            const ch = smith.valueWithHash(u8, 400);
            _ = state.acceptChar(ch);

            // --- pub fn GrammarState.acceptToken ---
            var tok_buf: [4]u8 = undefined;
            for (&tok_buf, 0..) |*b, i| b.* = smith.valueWithHash(u8, @as(u32, @intCast(i)) +% 500);
            state.acceptToken(&tok_buf);
            _ = state.isComplete();

            // --- pub fn Grammar.maskLogits ---
            const vocab = [_][]const u8{ "t", "f", "true", "false", "-", "1", "42", "{", "[" };
            var logits = [_]f32{ 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0 };
            var state2 = grammar.initState() catch return;
            defer state2.deinit();
            grammar.maskLogits(&state2, &logits, &vocab) catch return;
            for (logits) |l| {
                std.debug.assert(std.math.isFinite(l) or l == -std.math.inf(f32));
            }

            // --- pub fn Grammar.singleValidToken ---
            var state3 = grammar.initState() catch return;
            defer state3.deinit();
            const single = grammar.singleValidToken(&state3, &vocab);
            if (single) |id| std.debug.assert(id < vocab.len);

            // --- pub fn GrammarState.init + pub fn GrammarState.deinit (standalone) ---
            var state4 = GrammarState.init(&grammar) catch return;
            state4.deinit();

            // --- pub types: ElementType, Element, Rule (comptime verification) ---
            comptime {
                _ = @as(ElementType, .char_range);
                _ = Element{ .type = .end };
                _ = Rule{ .name = "", .elements = &.{} };
            }
        }
    }.f, .{});
}

test "Grammar.parse simple rule count" {
    var g = try Grammar.parse(std.testing.allocator, "root ::= \"hello\"");
    defer g.deinit();
    try std.testing.expectEqual(@as(usize, 1), g.rules.len);
    try std.testing.expectEqualStrings("root", g.rules[0].name);
}

test "GrammarState.acceptChar matches literal" {
    var g = try Grammar.parse(std.testing.allocator, "root ::= \"abc\"");
    defer g.deinit();
    var state = try g.initState();
    defer state.deinit();

    try std.testing.expect(state.acceptChar('a'));
    try std.testing.expect(!state.isComplete());
    try std.testing.expect(state.acceptChar('b'));
    try std.testing.expect(state.acceptChar('c'));
    try std.testing.expect(state.isComplete());
}

test "GrammarState.acceptChar rejects wrong char" {
    var g = try Grammar.parse(std.testing.allocator, "root ::= \"xy\"");
    defer g.deinit();
    var state = try g.initState();
    defer state.deinit();

    try std.testing.expect(state.acceptChar('x'));
    try std.testing.expect(!state.acceptChar('z')); // should reject 'z', expects 'y'
}

test "GrammarState.acceptToken processes full token" {
    var g = try Grammar.parse(std.testing.allocator, "root ::= \"hello\"");
    defer g.deinit();
    var state = try g.initState();
    defer state.deinit();

    state.acceptToken("hello");
    try std.testing.expect(state.isComplete());
}

test "GrammarState.acceptToken partial match" {
    var g = try Grammar.parse(std.testing.allocator, "root ::= \"hello\"");
    defer g.deinit();
    var state = try g.initState();
    defer state.deinit();

    state.acceptToken("hel");
    try std.testing.expect(!state.isComplete());
}

test "GrammarState.isComplete false at start" {
    var g = try Grammar.parse(std.testing.allocator, "root ::= \"x\"");
    defer g.deinit();
    var state = try g.initState();
    defer state.deinit();

    try std.testing.expect(!state.isComplete());
    try std.testing.expect(state.acceptChar('x'));
    try std.testing.expect(state.isComplete());
}

test "GrammarState char range acceptance" {
    var g = try Grammar.parse(std.testing.allocator, "root ::= [a-z]");
    defer g.deinit();
    var state = try g.initState();
    defer state.deinit();

    try std.testing.expect(state.acceptChar('m'));
    try std.testing.expect(state.isComplete());
}

test "grammar matches non-ASCII literal and class by codepoint" {
    // Byte-wise parsing split "é" (C3 A9) into two elements and read
    // [α-ω] as the empty byte range 0xCE..0xB1, so neither matched its text.
    var g = try Grammar.parse(std.testing.allocator, "root ::= \"café\"");
    defer g.deinit();
    try std.testing.expectEqual(@as(usize, 4), g.rules[g.root_id].elements.len - 1);
    var state = try g.initState();
    defer state.deinit();
    state.acceptToken("café");
    try std.testing.expect(state.isComplete());

    var g2 = try Grammar.parse(std.testing.allocator, "root ::= [α-ω]+");
    defer g2.deinit();
    var s2 = try g2.initState();
    defer s2.deinit();
    s2.acceptToken("αβω");
    // char_range+ compiles to char_range then char_range_star with run semantics:
    // after "+" the state still offers the star, so isComplete is false by design
    // (see acceptToken partial test). Assert the class consumed Greek and rejects Latin.
    try std.testing.expectEqual(@as(u32, 945), g2.rules[g2.root_id].elements[0].lo);
    try std.testing.expectEqual(@as(u32, 969), g2.rules[g2.root_id].elements[0].hi);
    var s3 = try g2.initState();
    defer s3.deinit();
    try std.testing.expect(!s3.acceptChar('a'));
}

test "GrammarState alternation" {
    var g = try Grammar.parse(std.testing.allocator, "root ::= \"yes\" | \"no\"");
    defer g.deinit();

    // Path 1: "yes"
    {
        var state = try g.initState();
        defer state.deinit();
        state.acceptToken("yes");
        try std.testing.expect(state.isComplete());
    }

    // Path 2: "no"
    {
        var state = try g.initState();
        defer state.deinit();
        state.acceptToken("no");
        try std.testing.expect(state.isComplete());
    }
}

test "Grammar.getEffectiveText strips BPE prefix" {
    // 0xC4 prefix (Qwen/GPT BPE): strip first 2 bytes
    const with_prefix = [_]u8{ 0xC4, 0xA0, 'h', 'i' };
    const effective = Grammar.getEffectiveText(&with_prefix);
    try std.testing.expectEqualStrings("hi", effective);

    // No prefix: identity
    const plain = "hello";
    try std.testing.expectEqualStrings(plain, Grammar.getEffectiveText(plain));
}

test "Grammar.getEffectiveText keeps non-marker non-ASCII text" {
    // "é" is C3 A9 and "Ā" is C4 80: C3/C4 lead bytes that are text, not
    // byte-level markers. Stripping them left the grammar with "gaux" for
    // "égaux" and no valid text at all for a bare "é".
    try std.testing.expectEqualStrings("\xc3\xa9gaux", Grammar.getEffectiveText("\xc3\xa9gaux"));
    try std.testing.expectEqualStrings("\xc4\x80bc", Grammar.getEffectiveText("\xc4\x80bc"));
    // Ċ and Ã are still markers.
    try std.testing.expectEqualStrings("hi", Grammar.getEffectiveText(&[_]u8{ 0xC4, 0x8A, 'h', 'i' }));
    try std.testing.expectEqualStrings("a", Grammar.getEffectiveText(&[_]u8{ 0xC3, 0x83, 'a' }));
}

test "Grammar.parse rejects oversized input" {
    const big = try std.testing.allocator.alloc(u8, 65 * 1024);
    defer std.testing.allocator.free(big);
    @memset(big, 'a');
    const result = Grammar.parse(std.testing.allocator, big);
    try std.testing.expectError(error.GrammarTooLarge, result);
}

test "Grammar.fromJsonSchema enum with non-string values" {
    // Regression test: emitEnum previously silently dropped numeric, boolean,
    // and null enum values, producing empty/incomplete grammar rules.
    const schema =
        \\{"type":"string","enum":[1,"active",true,null,42]}
    ;
    var g = try Grammar.fromJsonSchema(std.testing.allocator, schema);
    defer g.deinit();
    // Must produce at least one rule with alternatives for all 5 values.
    // A parse failure here is the regression, not an acceptable outcome.
    try expectAccepts(&g, "1");
    try expectAccepts(&g, "\"active\"");
    try expectAccepts(&g, "true");
    try expectAccepts(&g, "null");
    try expectAccepts(&g, "42");
}

test "Grammar.fromJsonSchema basic object" {
    const schema =
        \\{"type":"object","properties":{"name":{"type":"string"}},"required":["name"]}
    ;
    var g = try Grammar.fromJsonSchema(std.testing.allocator, schema);
    defer g.deinit();
    try expectAccepts(&g, "{\"name\":\"\"}");
}

fn expectAccepts(g: *const Grammar, text: []const u8) !void {
    var state = try g.initState();
    defer state.deinit();
    for (text, 0..) |ch, i| {
        if (!state.acceptChar(ch)) {
            std.debug.print("rejected {s} at byte {d}\n", .{ text, i });
            return error.TestUnexpectedResult;
        }
    }
    try std.testing.expect(state.isComplete());
}

/// Every byte accepted, with no completeness claim: for grammars whose tail
/// can always repeat (`[0-9]+`), `isComplete` is never true after digits, so
/// the only pinable contract is per-byte acceptance plus rejection of the
/// first invalid byte (covered by `expectRejects` on the same inputs).
fn expectAcceptsPrefix(g: *const Grammar, text: []const u8) !void {
    var state = try g.initState();
    defer state.deinit();
    for (text, 0..) |ch, i| {
        if (!state.acceptChar(ch)) {
            std.debug.print("rejected prefix {s} at byte {d}\n", .{ text, i });
            return error.TestUnexpectedResult;
        }
    }
}

test "Grammar.fromJsonSchema enforces required properties" {
    var g = try Grammar.fromJsonSchema(std.testing.allocator,
        \\{"type":"object","properties":{"name":{"type":"string"},"age":{"type":"integer"}},"required":["name"]}
    );
    defer g.deinit();
    try expectAccepts(&g, "{\"name\":\"x\"}");
    try expectAccepts(&g, "{\"name\":\"x\",\"age\":3}");
    try expectRejects(&g, "{}");
    try expectRejects(&g, "{\"age\":3}");
    try expectRejects(&g, "{\"name\":\"x\",\"age\":\"three\"}");
}

test "Grammar.fromJsonSchema required name without a property still gates" {
    var g = try Grammar.fromJsonSchema(std.testing.allocator,
        \\{"type":"object","properties":{"name":{"type":"string"}},"required":["name","zip"]}
    );
    defer g.deinit();
    try expectAccepts(&g, "{\"name\":\"x\",\"zip\":\"75001\"}");
    try expectRejects(&g, "{\"name\":\"x\"}");
    try expectRejects(&g, "{}");
}

/// Passes when some byte of `text` is rejected or the grammar is not complete after it.
fn expectRejects(g: *const Grammar, text: []const u8) !void {
    var state = try g.initState();
    defer state.deinit();
    for (text) |ch| if (!state.acceptChar(ch)) return;
    if (state.isComplete()) {
        std.debug.print("accepted {s}\n", .{text});
        return error.TestUnexpectedResult;
    }
}

test "multi-range char class stays one element of its sequence" {
    // `[ \t]*` must repeat the whole class: an inline alt would split the
    // rule into `"a" " " | "\t"* "b"`.
    var g = try Grammar.parse(std.testing.allocator, "root ::= \"a\" [ \\t]* \"b\"");
    defer g.deinit();
    try expectAccepts(&g, "ab");
    try expectAccepts(&g, "a \t \tb");
    var state = try g.initState();
    defer state.deinit();
    try std.testing.expect(state.acceptChar('a'));
    try std.testing.expect(!state.acceptChar('x'));
}

test "multi-range char class with plus and optional" {
    var g = try Grammar.parse(std.testing.allocator, "root ::= [a-c0-9]+ \"-\" [xy]? \".\"");
    defer g.deinit();
    try expectAccepts(&g, "a1b2-.");
    try expectAccepts(&g, "9-y.");
    var state = try g.initState();
    defer state.deinit();
    try std.testing.expect(!state.acceptChar('-'));
}

test "built-in JSON grammar accepts whitespace runs and escaped strings" {
    var g = try Grammar.parse(std.testing.allocator, Grammar.json_grammar);
    defer g.deinit();
    try expectAccepts(&g, "{ \"a\" :\n\t\"x\\ny\", \"b\":\"c\" \r\n}");
}

test "self-recursive rule with a multi-range class resolves to itself" {
    // The class adds a synthetic rule before `list` is appended, so a
    // self-reference must not be bound to the ID the rule had before parsing.
    var g = try Grammar.parse(std.testing.allocator, "root ::= list \".\"\nlist ::= [ab] list?");
    defer g.deinit();
    try expectAccepts(&g, "abba.");
}

test "Grammar.parse rejects a reference to an undefined rule" {
    try std.testing.expectError(error.UndefinedRule, Grammar.parse(std.testing.allocator, "root ::= \"a\" missing"));
}

test "Grammar.parse keeps every forward reference past 255" {
    const allocator = std.testing.allocator;
    const n_refs = 300;
    var src: std.ArrayList(u8) = .empty;
    defer src.deinit(allocator);
    try src.appendSlice(allocator, "root ::=");
    for (0..n_refs) |_| try src.appendSlice(allocator, " x");
    try src.appendSlice(allocator, " \".\"\nx ::= \"a\"");
    var g = try Grammar.parse(allocator, src.items);
    defer g.deinit();
    const text: [n_refs + 1]u8 = @as([n_refs]u8, @splat('a')) ++ ".".*;
    try expectAccepts(&g, &text);
}

test "schema property values may contain braces inside strings" {
    const allocator = std.testing.allocator;
    var conv = SchemaConverter.init(allocator);
    defer conv.deinit();
    const gbnf = try conv.convert(
        \\{"type":"object","properties":{"a":{"type":"string","description":"}"},"b":{"type":"integer"}}}
    );
    defer allocator.free(gbnf);
    // A value cut short at the quoted "}" turns the rest into bogus keys.
    // No `required` here, so both properties stay optional groups; the
    // second carries its comma inside its group.
    const root_line =
        \\root ::= "{" ws ("\"a\"" ws ":" ws root-0)? (ws "," ws "\"b\"" ws ":" ws root-1)? ws "}"
    ;
    try std.testing.expect(std.mem.find(u8, gbnf, root_line) != null);
    try std.testing.expect(std.mem.find(u8, gbnf, "root-1 ::= integer") != null);
}

test "json schema object grammar accepts a matching object" {
    // Each property sub-rule used to be written in the middle of the root
    // rule line, so the reference to it was undefined.
    var g = try Grammar.fromJsonSchema(std.testing.allocator,
        \\{"type":"object","properties":{"name":{"type":"string"},"tags":{"type":"array","items":{"type":"string"}}}}
    );
    defer g.deinit();
    try expectAccepts(&g, "{ \"name\": \"x\", \"tags\": [\"a\", \"b\"] }");
}

test "built-in JSON grammar accepts valid documents" {
    var g = try Grammar.parse(std.testing.allocator, Grammar.json_grammar);
    defer g.deinit();
    const docs = [_][]const u8{
        "[]",
        "{}",
        "[1, -2.5e3, 0, 3E+2, 1e-7, -0.5]",
        "{\"a\": {\"b\": [true, false, null]}, \"c\": \"x\\n\\u00e9\\\"q\"}",
        "[[[]], {}, [{\"k\": []}]]",
        "{ \"a\" : 1 , \"b\":2 }",
        "[\n  \"tab\\there\",\n  {\"nested\": {\"deep\": [1, [2, [3]]]}}\n]",
    };
    for (docs) |doc| try expectAccepts(&g, doc);
}

test "built-in JSON grammar rejects malformed documents" {
    var g = try Grammar.parse(std.testing.allocator, Grammar.json_grammar);
    defer g.deinit();
    const docs = [_][]const u8{
        "[1,]",
        "{\"a\":}",
        "{\"a\" 1}",
        "[1 2]",
        "[\"\\x\"]",
        "{\"a\":1}}",
        "[01]",
        "[-]",
        "{\"a\":1",
        "[1.]",
        "[tru]",
        "\"bare string\"",
        "{'a': 1}",
    };
    for (docs) |doc| try expectRejects(&g, doc);
}

test "alternatives sharing a prefix stay live until a byte decides" {
    var g = try Grammar.parse(std.testing.allocator, "root ::= x \"b\" | x \"c\"\nx ::= \"a\"");
    defer g.deinit();
    try expectAccepts(&g, "ab");
    try expectAccepts(&g, "ac");
    try expectRejects(&g, "ad");
}

test "adjacent negated classes are separate classes" {
    var g = try Grammar.parse(std.testing.allocator, "root ::= [^a] [^b]");
    defer g.deinit();
    try expectAccepts(&g, "ba");
    try expectRejects(&g, "ab");
}

test "a modifier repeats a whole string literal or negated class" {
    // Applying the modifier to the last element only made `"ab"*` mean `"a" "b"*`.
    var s = try Grammar.parse(std.testing.allocator, "root ::= \"ab\"* \".\"");
    defer s.deinit();
    try expectAccepts(&s, "abab.");
    try expectAccepts(&s, ".");
    try expectRejects(&s, "abb.");
    var n = try Grammar.parse(std.testing.allocator, "root ::= [^xy.]+ \".\"");
    defer n.deinit();
    try expectAccepts(&n, "zq.");
    try expectRejects(&n, "zy.");
    try expectRejects(&n, ".");
}

test "right recursion keeps a constant stack depth" {
    var g = try Grammar.parse(std.testing.allocator, "root ::= list \".\"\nlist ::= [ab] list?");
    defer g.deinit();
    const text: [2 * max_stack_depth + 1]u8 = @as([2 * max_stack_depth]u8, @splat('a')) ++ ".".*;
    try expectAccepts(&g, &text);
}

test "left recursion overflows at init instead of looping" {
    var g = try Grammar.parse(std.testing.allocator, "root ::= root \"a\" | \"b\"");
    defer g.deinit();
    try std.testing.expectError(error.GrammarStateOverflow, g.initState());
}

test "maskLogits and acceptToken do not allocate" {
    var failing = std.testing.FailingAllocator.init(std.testing.allocator, .{});
    var g = try Grammar.parse(failing.allocator(), Grammar.json_grammar);
    defer g.deinit();
    var state = try g.initState();
    defer state.deinit();
    failing.fail_index = failing.alloc_index; // every allocation from here on fails

    const vocab = [_][]const u8{ "{", "[", "x", "\"a\"", "}" };
    var logits: [vocab.len]f32 = @splat(0);
    try g.maskLogits(&state, &logits, &vocab);
    const neg_inf = -std.math.inf(f32);
    try std.testing.expectEqualSlices(f32, &.{ 0, 0, neg_inf, neg_inf, neg_inf }, &logits);
    state.acceptToken("{");
    logits = @splat(0);
    try g.maskLogits(&state, &logits, &vocab);
    try std.testing.expectEqualSlices(f32, &.{ neg_inf, neg_inf, neg_inf, 0, 0 }, &logits);
    try std.testing.expectEqual(@as(?u32, null), g.singleValidToken(&state, &vocab));
}

test "schema keywords are read only from their own schema object" {
    // A nested "enum" used to be found by substring search and taken as the
    // root schema's enum.
    const schema =
        \\{"type":"object","properties":{"color":{"enum":["red","blue"]},"n":{"type":"integer"}}}
    ;
    var g = try Grammar.fromJsonSchema(std.testing.allocator, schema);
    defer g.deinit();
    try expectAccepts(&g, "{\"color\": \"blue\", \"n\": -3}");
    try expectRejects(&g, "{\"color\": \"green\", \"n\": 1}");
    try expectRejects(&g, "\"red\"");
}

test "schema with invalid JSON or an unknown type is rejected" {
    try std.testing.expectError(error.InvalidSchema, Grammar.fromJsonSchema(std.testing.allocator, "{\"type\":"));
    try std.testing.expectError(error.InvalidSchema, Grammar.fromJsonSchema(std.testing.allocator, "{\"type\":\"widget\"}"));
}

test "schema property names are escaped as JSON" {
    var g = try Grammar.fromJsonSchema(std.testing.allocator,
        \\{"type":"object","properties":{"say \"hi\"":{"type":"boolean"}}}
    );
    defer g.deinit();
    try expectAccepts(&g, "{\"say \\\"hi\\\"\": true}");
}

test "maskLogits first-byte cache matches acceptsText for BPE prefixes and UTF-8" {
    const allocator = std.testing.allocator;
    const vocab = [_][]const u8{
        "",
        " ",
        " yes",
        "\xc4\xa0yes",
        "\xc4\x8ayes",
        "\xc3\x83yes",
        "\xc4\xa0",
        "y",
        "ye",
        "yes",
        "yx",
        "n",
        "\xc3\xa9",
        "\xc3\xa9x",
        "\xce\xb1",
        "\xce\xb1\xce\xb2",
        "\x80",
        "\xc0\x80",
        "\xff",
        "\"",
        "{",
        "a",
        "ab",
    };

    const grammars = [_][]const u8{
        "root ::= \"yes\"",
        "root ::= \"caf\xc3\xa9\" | \"\xc3\xa9\"",
        "root ::= [\xce\xb1-\xcf\x89]+",
        Grammar.json_grammar,
    };

    for (grammars) |src| {
        var g = try Grammar.parse(allocator, src);
        defer g.deinit();
        var state = try g.initState();
        defer state.deinit();

        var logits: [vocab.len]f32 = @splat(1.0);
        try g.maskLogits(&state, &logits, &vocab);

        var expected_single: ?u32 = null;
        var single_count: usize = 0;
        for (vocab, 0..) |text, i| {
            if (text.len == 0) {
                try std.testing.expectEqual(@as(f32, 1.0), logits[i]);
                continue;
            }
            const effective = Grammar.getEffectiveText(text);
            const want_ok = effective.len > 0 and state.acceptsText(effective);
            if (want_ok) {
                try std.testing.expectEqual(@as(f32, 1.0), logits[i]);
                expected_single = @intCast(i);
                single_count += 1;
            } else {
                try std.testing.expectEqual(-std.math.inf(f32), logits[i]);
            }
        }
        const want_single = if (single_count == 1) expected_single else null;
        try std.testing.expectEqual(want_single, g.singleValidToken(&state, &vocab));
    }
}

test "StackSet.addUnique deduplicates past hash threshold and across clear" {
    const allocator = std.testing.allocator;
    var set = try StackSet.init(allocator, max_live_stacks, max_live_positions);
    defer set.deinit(allocator);

    // Empty stack + 64 unique stacks crosses stack_hash_threshold (16).
    try set.addUnique(&.{});
    for (0..64) |i| {
        const s = [_]Pos{.{ .rule = @intCast(i % 7), .elem = @intCast(i) }};
        try set.addUnique(&s);
    }
    try std.testing.expect(set.hash_indexed);
    try std.testing.expectEqual(@as(u32, 65), set.n);

    // Re-inserting every existing stack must not grow the set.
    try set.addUnique(&.{});
    for (0..64) |i| {
        const s = [_]Pos{.{ .rule = @intCast(i % 7), .elem = @intCast(i) }};
        try set.addUnique(&s);
    }
    try std.testing.expectEqual(@as(u32, 65), set.n);

    // Clear resets hash_indexed cleanly and small sets stay valid.
    set.clear();
    try std.testing.expect(!set.hash_indexed);
    try std.testing.expectEqual(@as(u32, 0), set.n);
    for (0..32) |i| {
        const s = [_]Pos{.{ .rule = 1, .elem = @intCast(i) }};
        try set.addUnique(&s);
        try set.addUnique(&s);
    }
    try std.testing.expectEqual(@as(u32, 32), set.n);
}
