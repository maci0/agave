//! JSON field extraction, encoding, and form-parsing utilities for the HTTP server.
//! Pure functions with no server state dependencies.

const std = @import("std");
const Allocator = std.mem.Allocator;
const Message = @import("../chat_template.zig").Message;
const Role = @import("../chat_template.zig").Role;
const math_ops = @import("../ops/math.zig");

// ── Constants ───────────────────────────────────────────────────

const extract_field_buf_size: usize = 256;

/// Build a quoted JSON key needle (`"field"`) into the provided buffer.
fn quoteFieldKey(buf: *[extract_field_buf_size]u8, field: []const u8) ?[]const u8 {
    return std.mem.print(buf, "\"{s}\"", .{field}) catch null;
}

const max_api_messages: usize = 128;
/// Maximum valid sampling temperature (prevents numerical instability in softmax).
const max_temperature: f32 = 100.0;
/// Maximum valid top_k value, must match math_ops stack buffer size.
const max_top_k: u32 = math_ops.max_top_k;

// ── Types ───────────────────────────────────────────────────────

/// Maximum number of stop sequences per request.
const max_stop_sequences: usize = 4;

/// Inline storage bytes per decoded stop sequence. Sequences containing JSON
/// escapes are decoded into `SamplingParams.stop_storage`; longer sequences
/// fall back to raw (undecoded) matching.
const stop_seq_max_len: usize = 64;

/// Longest stop-sequence length (bytes) the server matches. The generation
/// loops keep only this many trailing bytes to test against stop sequences,
/// so a longer stop can never satisfy `matchesStop`. Escape-free stops
/// longer than this are stored but never fire; stops up to this length can.
pub const max_stop_len: usize = 1024;

/// Maximum number of logit bias entries per request.
const max_logit_bias: usize = 16;

/// Maximum number of tool definitions per request.
const max_tools: usize = 8;

/// Upper bound for a client-supplied thinking budget. extractIntField returns a
/// usize, so an unclamped value above maxInt(u32) would panic on the cast.
const max_thinking_budget_tokens: usize = std.math.maxInt(u32);

/// Zero heap bytes that may hold prompt/message text, then free.
fn wipeFree(allocator: Allocator, buf: []u8) void {
    @memset(buf, 0);
    allocator.free(buf);
}

/// A tool/function definition from the OpenAI tools array.
pub const ToolDef = struct {
    name: []const u8,
    description: []const u8,
    parameters_json: []const u8,
};

/// Tool definitions extracted from request.
pub const ToolParams = struct {
    tools: [max_tools]?ToolDef = @splat(null),
    tool_count: u32 = 0,
    tool_choice: []const u8 = "auto",

    /// True when `name` matches a tool declared in this request.
    pub fn hasTool(self: *const ToolParams, name: []const u8) bool {
        var i: u32 = 0;
        while (i < self.tool_count) : (i += 1) {
            if (self.tools[i]) |t| {
                if (std.mem.eql(u8, t.name, name)) return true;
            }
        }
        return false;
    }

    /// Declared tool `name`, or null when no request tool carries it.
    pub fn toolDef(self: *const ToolParams, name: []const u8) ?ToolDef {
        var i: u32 = 0;
        while (i < self.tool_count) : (i += 1) {
            if (self.tools[i]) |t| {
                if (std.mem.eql(u8, t.name, name)) return t;
            }
        }
        return null;
    }
};

/// Per-request sampling parameters. Defaults match greedy decoding.
/// Values are clamped to safe ranges by `parseSampling()`.
pub const SamplingParams = struct {
    temperature: f32 = 0,
    top_k: u32 = 0,
    top_p: f32 = 1.0,
    min_p: f32 = 0,
    frequency_penalty: f32 = 0,
    presence_penalty: f32 = 0,
    repetition_penalty: f32 = 1.0,
    xtc_probability: f32 = 0,
    xtc_threshold: f32 = 0.1,
    dry_multiplier: f32 = 0,
    dry_allowed_length: u32 = 2,
    mirostat: u32 = 0,
    mirostat_tau: f32 = 5.0,
    mirostat_eta: f32 = 0.1,
    seed: ?u64 = null,
    logprobs: bool = false,
    top_logprobs: u32 = 0,
    /// Logit bias: up to max_logit_bias token_id→bias pairs from {"logit_bias": {"123": 5.0}}
    logit_bias_ids: [max_logit_bias]u32 = @splat(0),
    logit_bias_vals: [max_logit_bias]f32 = @splat(0),
    logit_bias_count: u32 = 0,
    stream_include_usage: bool = true,
    user: ?[]const u8 = null,
    n: u32 = 1,
    json_mode: bool = false,
    /// Which side to truncate when prompt exceeds context: "right" (default) drops tail,
    /// "left" drops the beginning of the prompt (preserves recency over earlier context).
    truncation_side: enum { right, left } = .right,
    grammar_string: ?[]const u8 = null,
    json_schema: ?[]const u8 = null,
    stop: [max_stop_sequences]?[]const u8 = @splat(null),
    /// Inline storage for JSON-decoded stop sequences. Slices in `stop` may
    /// point here; `out: *SamplingParams` parse style keeps storage and slices
    /// in one caller-owned value.
    stop_storage: [max_stop_sequences][stop_seq_max_len]u8 = @splat(@splat(0)),
    n_stop: u32 = 0,
    /// Anthropic-style thinking budget: max tokens for <think>...</think> reasoning.
    /// 0 = unlimited. When exceeded, model is nudged out of thinking with </think>.
    thinking_budget_tokens: u32 = 0,

    /// Store a stop sequence, decoding JSON escapes (`"\\n"` → newline) into
    /// inline storage. Falls back to the raw slice when there are no escapes or
    /// the decoded form exceeds `stop_seq_max_len` (raw matching still works
    /// for escape-free sequences). The cap is on the decoded byte length, not
    /// the raw length: a `\uXXXX` escape is six raw bytes for at most four
    /// decoded bytes, so gating on raw length dropped every stop whose
    /// escaped spelling ran past 64 bytes even when its decoded form fit
    /// (twenty `\u00e9` sequences decode to 40 bytes and must stop).
    fn setStopSeq(self: *SamplingParams, idx: usize, raw: []const u8) void {
        self.stop[idx] = raw;
        if (std.mem.findScalar(u8, raw, '\\') == null) return;
        const decoded = jsonUnescapeInto(&self.stop_storage[idx], raw) orelse return;
        self.stop[idx] = decoded;
    }

    pub fn hasStop(self: *const SamplingParams) bool {
        return self.n_stop > 0;
    }

    pub fn matchesStop(self: *const SamplingParams, text: []const u8) bool {
        for (self.stop[0..self.n_stop]) |s| {
            if (s) |seq| {
                // Empty stop sequences match every string via endsWith("", ""); skip them.
                if (seq.len == 0) continue;
                if (text.len >= seq.len and std.mem.endsWith(u8, text, seq)) return true;
            }
        }
        return false;
    }

    /// Longest non-empty stop sequence. Generation loops keep only this
    /// many trailing bytes in their rolling stop window: a longer window
    /// can never change the outcome of `matchesStop`, but costs a
    /// full-window memmove on every token past the window.
    pub fn maxStopLen(self: *const SamplingParams) usize {
        var m: usize = 0;
        for (self.stop[0..self.n_stop]) |s| {
            if (s) |seq| m = @max(m, seq.len);
        }
        return @min(m, max_stop_len);
    }
};

/// Result of extracting messages from an OpenAI/Anthropic-format JSON body.
pub const ExtractedMessages = struct {
    messages: []Message,
    system: ?[]const u8,

    pub fn deinit(self: ExtractedMessages, allocator: Allocator) void {
        for (self.messages) |msg| wipeFree(allocator, @constCast(msg.content));
        if (self.system) |sys| wipeFree(allocator, @constCast(sys));
        allocator.free(self.messages);
    }
};

/// Cap on properties one tool-arg value may carry at any nesting level.
/// Bounds validation work on untrusted model output; a tool declaring more
/// properties than this validates nothing (see `toolArgsConforming`).
const max_tool_arg_properties: usize = 64;
/// Cap on nesting depth walked for a nested object validation.
const max_tool_arg_depth: usize = 8;
/// Cap on `enum` alternatives checked per property. Past this cap the
/// property validates nothing (see `toolArgsConforming`).
const max_tool_arg_enum_values: usize = 64;

/// True when raw (still escaped) object key `raw` decodes to `name`.
/// Keys without escapes compare directly; `jsonUnescapeInto` rejects keys
/// that decode past the buffer, and a miss there is a mismatch, not a crash.
fn rawKeyEql(raw: []const u8, name: []const u8) bool {
    if (std.mem.findScalar(u8, raw, '\\') == null) return std.mem.eql(u8, raw, name);
    var buf: [512]u8 = undefined;
    const decoded = jsonUnescapeInto(&buf, raw) orelse return false;
    return std.mem.eql(u8, decoded, name);
}

/// JSON type of one raw argument value, by its first byte after whitespace.
/// The caller holds a `Member.value` slice, already trimmed by the iterator.
fn valueKind(value: []const u8) enum { string, number, boolean, null, object, array, other } {
    if (value.len == 0) return .other;
    return switch (value[0]) {
        '"' => .string,
        '{' => .object,
        '[' => .array,
        't', 'f' => .boolean,
        'n' => .null,
        '-', '0'...'9' => .number,
        else => .other,
    };
}

/// Immediate member `name` of `obj`, or null. Level-aware on purpose:
/// `extractObjectField`/`extractField` find the first key at any depth, so
/// a nested schema's `properties`/`required`/`type` would shadow the outer
/// one being validated here.
fn memberOf(obj: []const u8, name: []const u8) ?[]const u8 {
    var it = ObjectIterator.init(obj);
    while (it.next()) |member| {
        if (rawKeyEql(member.key, name)) return member.value;
    }
    return null;
}

/// String member `name` of `obj` with its quotes stripped, or null when the
/// member is absent or is not a string.
fn stringMemberOf(obj: []const u8, name: []const u8) ?[]const u8 {
    const value = memberOf(obj, name) orelse return null;
    if (value.len < 2 or value[0] != '"') return null;
    return value[1 .. value.len - 1];
}

/// True when `value` satisfies the declared parameter `type_name`. An
/// `integer` accepts any JSON number; an unknown type name constrains
/// nothing, so a tool whose schema uses a keyword this pass does not know
/// is not rejected wholesale.
fn valueMatchesType(value: []const u8, type_name: []const u8) bool {
    if (std.mem.eql(u8, type_name, "string")) return valueKind(value) == .string;
    if (std.mem.eql(u8, type_name, "integer") or std.mem.eql(u8, type_name, "number")) return valueKind(value) == .number;
    if (std.mem.eql(u8, type_name, "boolean")) return valueKind(value) == .boolean;
    if (std.mem.eql(u8, type_name, "array")) return valueKind(value) == .array;
    if (std.mem.eql(u8, type_name, "object")) return valueKind(value) == .object;
    if (std.mem.eql(u8, type_name, "null")) return valueKind(value) == .null;
    return true;
}

/// True when raw JSON text `value` decodes to `decoded`, comparing raw
/// (still escaped) texts when either side carries escapes. String values
/// keep their quotes on both sides so `"1"` never equals `1`.
fn rawJsonValueEqDecoded(value: []const u8, decoded: []const u8) bool {
    if (std.mem.eql(u8, value, decoded)) return true;
    const quoted = value.len >= 2 and value[0] == '"' and decoded.len >= 2 and decoded[0] == '"';
    if (quoted) {
        return jsonStringEquals(value[1 .. value.len - 1], decoded[1 .. decoded.len - 1]);
    }
    return false;
}

/// True when `value` (raw JSON text) appears in the schema's `enum` array,
/// or when the enum cannot be read (not an array, empty, or over
/// `max_tool_arg_enum_values`): unreadable constraints validate nothing,
/// matching `toolArgsConforming`'s pass-through rule. String candidates
/// decode through a fixed buffer first; a candidate too large to decode
/// is compared on its raw text, misses included.
fn valueInEnum(value: []const u8, schema_obj: []const u8) bool {
    const enum_arr = memberOf(schema_obj, "enum") orelse return true;
    if (enum_arr.len == 0 or enum_arr[0] != '[') return true;
    var eit = ArrayIterator.init(enum_arr);
    var n: usize = 0;
    while (eit.next()) |cand| {
        n += 1;
        if (n > max_tool_arg_enum_values) return true;
        if (rawJsonValueEqDecoded(value, cand)) return true;
    }
    return n == 0;
}

/// Validate one arguments object against one nested schema object.
/// Returns false on a positive mismatch only (see `toolArgsConforming`).
fn nestedObjectConforms(args_obj: []const u8, schema_obj: []const u8, depth: usize) bool {
    const props_obj = memberOf(schema_obj, "properties") orelse return true;
    if (depth >= max_tool_arg_depth) return true;
    var required_names: [max_tool_arg_properties][]const u8 = undefined;
    var n_required: usize = 0;
    var required_seen: [max_tool_arg_properties]bool = @splat(false);
    if (memberOf(schema_obj, "required")) |req_arr| {
        var rit = ArrayIterator.init(req_arr);
        while (rit.next()) |elem| {
            if (elem.len < 2 or elem[0] != '"' or n_required >= required_names.len) continue;
            required_names[n_required] = elem[1 .. elem.len - 1];
            n_required += 1;
        }
    }
    var props: [max_tool_arg_properties]Member = undefined;
    var prop_values: [max_tool_arg_properties]?[]const u8 = @splat(null);
    var n_props: usize = 0;
    var overflow = false;
    var pit = ObjectIterator.init(props_obj);
    while (pit.next()) |prop| {
        if (n_props >= max_tool_arg_properties) {
            overflow = true;
            break;
        }
        props[n_props] = prop;
        n_props += 1;
    }
    if (overflow) return true;

    // Single pass over args_obj: last duplicate key wins (matching prior loop).
    var ait = ObjectIterator.init(args_obj);
    while (ait.next()) |member| {
        for (required_names[0..n_required], 0..) |rname, ri| {
            if (rawKeyEql(member.key, rname)) required_seen[ri] = true;
        }
        for (props[0..n_props], 0..) |prop, pi| {
            if (rawKeyEql(member.key, prop.key)) {
                prop_values[pi] = member.value;
            }
        }
    }
    for (props[0..n_props], 0..) |prop, pi| {
        const fvalue = prop_values[pi] orelse continue;
        if (!valueInEnum(fvalue, prop.value)) return false;
        if (stringMemberOf(prop.value, "type")) |tname| {
            if (!valueMatchesType(fvalue, tname)) return false;
            if (std.mem.eql(u8, tname, "object") and fvalue.len > 0 and fvalue[0] == '{') {
                if (!nestedObjectConforms(fvalue, prop.value, depth + 1)) return false;
            }
        }
    }
    for (required_seen[0..n_required]) |was_seen| {
        if (!was_seen) return false;
    }
    return true;
}

/// True when model-supplied tool `arguments` (the raw object text) conforms
/// to the tool's declared `parameters_json` schema, in the narrow sense
/// this pass can settle without a full JSON Schema engine:
///
/// - every `required` property is present; its value matches the declared
///   primitive `type` and, when the schema declares `enum`, one of the
///   listed `enum` values;
/// - a nested `type: object` property is checked the same way, recursively
///   to `max_tool_arg_depth`;
/// - a property the schema does not declare is allowed only when the
///   schema does not say `additionalProperties: false`.
///
/// Anything this pass cannot settle (no `properties` at all, a type name it
/// does not know, more properties than `max_tool_arg_properties`) returns
/// true: the caller keeps its existing shape-only behaviour rather than
/// dropping every call for a tool whose schema this narrow pass cannot
/// read. Only a positive mismatch (missing required, wrong primitive type,
/// undeclared property under `additionalProperties: false`) returns false.
pub fn toolArgsConforming(args_obj: []const u8, parameters_json: []const u8) bool {
    if (args_obj.len == 0 or args_obj[0] != '{') return true;
    const props_obj = memberOf(parameters_json, "properties") orelse return true;
    // Index declared properties once: past the cap this pass gives up (true)
    // rather than walking a caller-sized schema on every model token.
    var props: [max_tool_arg_properties]Member = undefined;
    var n_props: usize = 0;
    var pit = ObjectIterator.init(props_obj);
    while (pit.next()) |prop| {
        if (n_props >= max_tool_arg_properties) return true;
        props[n_props] = prop;
        n_props += 1;
    }
    // Required names, and whether extras are forbidden at the top level.
    var required_names: [max_tool_arg_properties][]const u8 = undefined;
    var n_required: usize = 0;
    if (memberOf(parameters_json, "required")) |req_arr| {
        var rit = ArrayIterator.init(req_arr);
        while (rit.next()) |elem| {
            if (elem.len < 2 or elem[0] != '"' or n_required >= required_names.len) continue;
            required_names[n_required] = elem[1 .. elem.len - 1];
            n_required += 1;
        }
    }
    // `"additionalProperties": false` only, at this schema's own level;
    // `true` or a schema object leaves extras alone.
    const forbid_extra: bool = blk: {
        const extra = memberOf(parameters_json, "additionalProperties") orelse break :blk false;
        break :blk std.mem.eql(u8, extra, "false");
    };
    var seen: [max_tool_arg_properties]bool = @splat(false);
    var ait = ObjectIterator.init(args_obj);
    while (ait.next()) |member| {
        // A required name may describe no declared property, so it is
        // matched against the argument itself, not only against `props`.
        for (required_names[0..n_required], 0..) |rname, ri| {
            if (rawKeyEql(member.key, rname)) seen[ri] = true;
        }
        // Locate the declared property this member names, if any.
        var declared: ?Member = null;
        for (props[0..n_props]) |prop| {
            if (rawKeyEql(member.key, prop.key)) {
                declared = prop;
                break;
            }
        }
        if (declared) |prop| {
            if (!valueInEnum(member.value, prop.value)) return false;
            if (stringMemberOf(prop.value, "type")) |tname| {
                if (!valueMatchesType(member.value, tname)) return false;
                if (std.mem.eql(u8, tname, "object") and member.value.len > 0 and member.value[0] == '{') {
                    if (!nestedObjectConforms(member.value, prop.value, 1)) return false;
                }
            }
        } else if (forbid_extra) {
            return false;
        }
    }
    for (seen[0..n_required]) |was_seen| {
        if (!was_seen) return false;
    }
    return true;
}

// ── JSON field extraction ───────────────────────────────────────

/// Check if a JSON body contains `"field": true`.
pub fn extractBoolField(json: []const u8, field: []const u8) bool {
    var buf: [extract_field_buf_size]u8 = undefined;
    const needle = quoteFieldKey(&buf, field) orelse return false;
    var search_start: usize = 0;
    const i = findFieldValuePos(json, needle, &search_start) orelse return false;
    return i + 4 <= json.len and std.mem.eql(u8, json[i..][0..4], "true");
}

/// Max characters consumed for a JSON number token (ints, floats, scientific).
const max_json_number_chars: usize = 32;
/// Largest integer exactly representable in f64 (2^53 - 1). Float fallback
/// for `extractIntField` stops here; larger digit strings still go through parseInt.
const max_exact_f64_int: f64 = @floatFromInt((@as(u64, 1) << 53) - 1);

/// True if `c` can appear in a JSON number (`-1.5e+2`).
fn isJsonNumberChar(c: u8) bool {
    return (c >= '0' and c <= '9') or c == '.' or c == '-' or c == '+' or c == 'e' or c == 'E';
}

/// Index just past a JSON number starting at `start`, capped at `max_json_number_chars`.
/// Returns null when the number continues past the cap: parsing the capped
/// prefix would silently return a different value (1e00...01 reads as 1).
fn scanJsonNumberEnd(json: []const u8, start: usize) ?usize {
    var end = start;
    while (end < json.len and end - start < max_json_number_chars and isJsonNumberChar(json[end])) : (end += 1) {}
    if (end < json.len and end - start == max_json_number_chars and isJsonNumberChar(json[end])) return null;
    return end;
}

/// Extract an integer field value from a JSON body (e.g., `"max_tokens": 128`).
/// Accepts whole-number JSON values including `128.0` and `1e3`. Rejects
/// negatives, non-integers (`1.5`), and overflow (`1e999` → Inf). Digit-only
/// strings parse exactly via `parseInt` so values above 2^53 stay intact.
pub fn extractIntField(json: []const u8, field: []const u8) ?usize {
    var buf: [extract_field_buf_size]u8 = undefined;
    const needle = quoteFieldKey(&buf, field) orelse return null;
    var search_start: usize = 0;
    while (findFieldValuePos(json, needle, &search_start)) |val_pos| {
        const end = scanJsonNumberEnd(json, val_pos) orelse continue;
        if (end == val_pos) continue;
        const raw = json[val_pos..end];
        if (std.fmt.parseInt(usize, raw, 10)) |v| return v else |_| {}
        const v = std.fmt.parseFloat(f64, raw) catch continue;
        if (!std.math.isFinite(v) or v < 0 or v > max_exact_f64_int) continue;
        const truncated = @floor(v);
        if (truncated != v) continue;
        return @intFromFloat(truncated);
    }
    return null;
}

/// Extract a floating-point field value from a JSON body (e.g., `"temperature": 0.7`).
/// Scans at most 32 characters to bound parsing cost on malicious input.
/// Rejects non-finite values (overflow like `1e999` → Inf) so callers never see Inf/NaN.
pub fn extractFloatField(json: []const u8, field: []const u8) ?f32 {
    var buf: [extract_field_buf_size]u8 = undefined;
    const needle = quoteFieldKey(&buf, field) orelse return null;
    var search_start: usize = 0;
    while (findFieldValuePos(json, needle, &search_start)) |val_pos| {
        const end = scanJsonNumberEnd(json, val_pos) orelse continue;
        if (end == val_pos) continue;
        const v = std.fmt.parseFloat(f32, json[val_pos..end]) catch continue;
        if (!std.math.isFinite(v)) continue;
        return v;
    }
    return null;
}

/// Format `v` as a JSON number. Non-finite values become `null` because JSON
/// has no Inf/NaN; callers must not emit `{d}` of a computed float into JSON.
pub fn formatFiniteF32(buf: []u8, v: f32) []const u8 {
    if (!std.math.isFinite(v)) return "null";
    return std.mem.print(buf, "{d:.6}", .{v}) catch "null";
}

/// Scan past a JSON string value starting at `start` (just after the opening `"`).
/// Returns the index of the closing `"`, or `json.len` if unterminated.
fn findJsonStringEnd(json: []const u8, start: usize) usize {
    var i = start;
    while (i < json.len and json[i] != '"') : (i += 1) {
        if (json[i] == '\\' and i + 1 < json.len) i += 1;
    }
    return i;
}

/// Skip to the start of a JSON string value after a field key match.
/// Returns the index just past the opening `"`, or null if no colon+string follows.
/// Requires a colon to distinguish JSON keys from false matches inside values.
fn skipToJsonValue(json: []const u8, pos: usize) ?usize {
    var i = pos;
    var saw_colon = false;
    while (i < json.len and (json[i] == ':' or json[i] == ' ' or json[i] == '\t' or json[i] == '\n' or json[i] == '\r')) : (i += 1) {
        if (json[i] == ':') saw_colon = true;
    }
    if (!saw_colon) return null;
    if (i >= json.len or json[i] != '"') return null;
    return i + 1;
}

/// Locate the start of a non-string JSON value for the given field key.
/// Skips false matches where the needle appears inside a string value (no colon follows).
/// Advances `search_start` past each match for retry on parse failure.
/// Returns the index of the first non-whitespace character after the colon, or null.
fn findFieldValuePos(json_buf: []const u8, needle: []const u8, search_start: *usize) ?usize {
    while (search_start.* < json_buf.len) {
        const rel = std.mem.find(u8, json_buf[search_start.*..], needle) orelse return null;
        const after = search_start.* + rel + needle.len;
        search_start.* = after;
        var i = after;
        var saw_colon = false;
        while (i < json_buf.len and (json_buf[i] == ':' or json_buf[i] == ' ' or json_buf[i] == '\t' or json_buf[i] == '\n' or json_buf[i] == '\r')) : (i += 1) {
            if (json_buf[i] == ':') saw_colon = true;
        }
        if (saw_colon) return i;
    }
    return null;
}

/// Extract the string value of a JSON field by key name.
/// Returns the raw quoted-string contents with JSON escapes intact (callers
/// that need decoded text must run `jsonUnescape` / `jsonUnescapeOwned`), or
/// null if the field is missing. Handles false matches inside string values
/// by requiring a colon after the key.
pub fn extractField(json: []const u8, field: []const u8) ?[]const u8 {
    var buf: [extract_field_buf_size]u8 = undefined;
    const needle = quoteFieldKey(&buf, field) orelse return null;
    // Retry loop: the needle may match inside a JSON string value (e.g.,
    // content containing "\"system\""). skipToJsonValue rejects those
    // (no colon follows), so we advance past false matches.
    var search_start: usize = 0;
    while (search_start < json.len) {
        const rel = std.mem.find(u8, json[search_start..], needle) orelse return null;
        const after = search_start + rel + needle.len;
        const start = skipToJsonValue(json, after) orelse {
            search_start = after;
            continue;
        };
        const end = findJsonStringEnd(json, start);
        return json[start..end];
    }
    return null;
}

/// Extract a JSON object or array value for a given field key.
/// Returns the raw slice including braces/brackets (e.g., `{"city":"Paris"}`).
pub fn extractObjectField(json_buf: []const u8, field: []const u8) ?[]const u8 {
    var buf: [extract_field_buf_size]u8 = undefined;
    const needle = quoteFieldKey(&buf, field) orelse return null;
    var search_start: usize = 0;
    while (search_start < json_buf.len) {
        const pos = findFieldValuePos(json_buf, needle, &search_start) orelse return null;
        if (pos >= json_buf.len) continue;
        const ch = json_buf[pos];
        if (ch != '{' and ch != '[') continue;
        const close: u8 = if (ch == '{') '}' else ']';
        var depth: usize = 1;
        var i = pos + 1;
        while (i < json_buf.len and depth > 0) : (i += 1) {
            if (json_buf[i] == ch) {
                depth += 1;
            } else if (json_buf[i] == close) {
                depth -= 1;
            } else if (json_buf[i] == '"') {
                i += 1;
                while (i < json_buf.len and json_buf[i] != '"') : (i += 1) {
                    if (json_buf[i] == '\\' and i + 1 < json_buf.len) i += 1;
                }
            }
        }
        return json_buf[pos..@min(i, json_buf.len)];
    }
    return null;
}

/// One `"key": value` pair from an object, both as raw slices. `key` still
/// carries its JSON escapes; `value` includes its braces, brackets or quotes.
pub const Member = struct {
    key: []const u8,
    value: []const u8,
};

/// Walk the members of a JSON object in source order.
///
/// `extractField` and friends look a key up by name, which is enough when the
/// schema names every field. `/v1/systemone` does not: its `questions` object
/// is keyed by caller-chosen question names, so the keys have to be read out
/// rather than searched for.
///
/// Takes the object including its braces. Malformed input ends iteration
/// rather than erroring: the caller sees fewer members and rejects the
/// request on its own count checks.
pub const ObjectIterator = struct {
    buf: []const u8,
    pos: usize,

    pub fn init(object: []const u8) ObjectIterator {
        // Step inside the opening brace when there is one, so a caller can
        // pass either the braced object or its contents.
        const start: usize = if (object.len > 0 and object[0] == '{') 1 else 0;
        return .{ .buf = object, .pos = start };
    }

    pub fn next(self: *ObjectIterator) ?Member {
        var i = self.pos;
        while (i < self.buf.len and (self.buf[i] == ',' or isJsonSpace(self.buf[i]))) : (i += 1) {}
        if (i >= self.buf.len or self.buf[i] != '"') return null;

        const key_start = i + 1;
        const key_end = findJsonStringEnd(self.buf, key_start);
        if (key_end >= self.buf.len) return null;
        i = key_end + 1;

        while (i < self.buf.len and isJsonSpace(self.buf[i])) : (i += 1) {}
        if (i >= self.buf.len or self.buf[i] != ':') return null;
        i += 1;
        while (i < self.buf.len and isJsonSpace(self.buf[i])) : (i += 1) {}
        if (i >= self.buf.len) return null;

        const value_end = scanJsonValueEnd(self.buf, i) orelse return null;
        self.pos = value_end;
        return .{ .key = self.buf[key_start..key_end], .value = self.buf[i..value_end] };
    }
};

fn isJsonSpace(c: u8) bool {
    return c == ' ' or c == '\t' or c == '\n' or c == '\r';
}

/// Index one past the end of the JSON value starting at `start`, or null when
/// the value runs off the end of the buffer.
fn scanJsonValueEnd(json: []const u8, start: usize) ?usize {
    if (start >= json.len) return null;
    switch (json[start]) {
        '"' => {
            const end = findJsonStringEnd(json, start + 1);
            return if (end < json.len) end + 1 else null;
        },
        '{', '[' => {
            const open = json[start];
            const close: u8 = if (open == '{') '}' else ']';
            var depth: usize = 1;
            var i = start + 1;
            while (i < json.len) : (i += 1) {
                if (json[i] == '"') {
                    i = findJsonStringEnd(json, i + 1);
                    if (i >= json.len) return null;
                } else if (json[i] == open) {
                    depth += 1;
                } else if (json[i] == close) {
                    depth -= 1;
                    if (depth == 0) return i + 1;
                }
            }
            return null;
        },
        else => {
            var i = start;
            while (i < json.len and json[i] != ',' and json[i] != '}' and json[i] != ']') : (i += 1) {}
            // Trim trailing whitespace so a bare value does not carry it.
            var end = i;
            while (end > start and isJsonSpace(json[end - 1])) end -= 1;
            return if (end > start) end else null;
        },
    }
}

/// Walk the elements of a JSON array in source order, as raw slices.
/// `/v1/systemone` score questions carry their levels as an array of strings
/// or objects, and the order is the score scale, so index matters.
pub const ArrayIterator = struct {
    buf: []const u8,
    pos: usize,

    pub fn init(array: []const u8) ArrayIterator {
        const start: usize = if (array.len > 0 and array[0] == '[') 1 else 0;
        return .{ .buf = array, .pos = start };
    }

    pub fn next(self: *ArrayIterator) ?[]const u8 {
        var i = self.pos;
        while (i < self.buf.len and (self.buf[i] == ',' or isJsonSpace(self.buf[i]))) : (i += 1) {}
        if (i >= self.buf.len or self.buf[i] == ']') return null;
        const end = scanJsonValueEnd(self.buf, i) orelse return null;
        self.pos = end;
        return self.buf[i..end];
    }
};

/// Extract the last "content" field value from a JSON body.
/// Scans for all "content" keys and returns the final match, or null if none found.
pub fn extractLastMessage(json: []const u8) ?[]const u8 {
    var last: ?[]const u8 = null;
    var pos: usize = 0;
    const content_key = "\"content\"";
    while (pos < json.len) {
        const idx = std.mem.find(u8, json[pos..], content_key) orelse break;
        const abs = pos + idx + content_key.len;
        if (skipToJsonValue(json, abs)) |start| {
            const end = findJsonStringEnd(json, start);
            last = json[start..end];
        }
        pos = abs + 1;
    }
    return last;
}

fn parseRawFloat(raw: []const u8) ?f32 {
    if (raw.len == 0 or raw.len > max_json_number_chars) return null;
    for (raw) |c| {
        if (!isJsonNumberChar(c)) return null;
    }
    const v = std.fmt.parseFloat(f32, raw) catch return null;
    return if (std.math.isFinite(v)) v else null;
}

fn parseRawInt(raw: []const u8) ?usize {
    if (raw.len == 0 or raw.len > max_json_number_chars) return null;
    for (raw) |c| {
        if (!isJsonNumberChar(c)) return null;
    }
    if (std.fmt.parseInt(usize, raw, 10)) |v| return v else |_| {}
    const v = std.fmt.parseFloat(f64, raw) catch return null;
    if (!std.math.isFinite(v) or v < 0 or v > max_exact_f64_int) return null;
    const truncated = @floor(v);
    if (truncated != v) return null;
    return @intFromFloat(truncated);
}

fn stripJsonQuotes(raw: []const u8) ?[]const u8 {
    if (raw.len < 2 or raw[0] != '"' or raw[raw.len - 1] != '"') return null;
    return raw[1 .. raw.len - 1];
}

fn parseStopValue(result: *SamplingParams, val: []const u8) void {
    if (stripJsonQuotes(val)) |stop_str| {
        if (stop_str.len > 0) {
            result.setStopSeq(0, stop_str);
            result.n_stop = 1;
        }
    } else if (val.len > 0 and val[0] == '[') {
        var it = ArrayIterator.init(val);
        while (result.n_stop < max_stop_sequences) {
            const elem = it.next() orelse break;
            if (elem.len < 2 or elem[0] != '"') break;
            const seq = elem[1 .. elem.len - 1];
            if (seq.len > 0) {
                result.setStopSeq(result.n_stop, seq);
                result.n_stop += 1;
            }
        }
    }
}

fn parseLogitBiasObject(result: *SamplingParams, lb_str: []const u8) void {
    var i: usize = 0;
    while (i < lb_str.len and result.logit_bias_count < max_logit_bias) {
        if (std.mem.findScalarPos(u8, lb_str, i, '"')) |q1| {
            if (std.mem.findScalarPos(u8, lb_str, q1 + 1, '"')) |q2| {
                const key = lb_str[q1 + 1 .. q2];
                const tid = std.fmt.parseInt(u32, key, 10) catch {
                    i = q2 + 1;
                    continue;
                };
                if (std.mem.findScalarPos(u8, lb_str, q2 + 1, ':')) |colon| {
                    var vi = colon + 1;
                    while (vi < lb_str.len and lb_str[vi] == ' ') vi += 1;
                    var ve = vi;
                    while (ve < lb_str.len and isJsonNumberChar(lb_str[ve])) ve += 1;
                    if (ve > vi) {
                        const bias = std.fmt.parseFloat(f32, lb_str[vi..ve]) catch {
                            i = ve;
                            continue;
                        };
                        if (!std.math.isFinite(bias)) {
                            i = ve;
                            continue;
                        }
                        const idx = result.logit_bias_count;
                        result.logit_bias_ids[idx] = tid;
                        result.logit_bias_vals[idx] = bias;
                        result.logit_bias_count += 1;
                    }
                    i = ve;
                } else i = q2 + 1;
            } else break;
        } else break;
    }
}

/// Parse and clamp sampling parameters from a JSON request body into `out`.
/// Negative temperature is treated as 0 (greedy). top_p is clamped to [0, 1].
/// Out-param style: decoded stop sequences live in `out.stop_storage`, so the
/// value must not be copied to a different address while its stop slices are
/// in use (handler stack frames satisfy this).
pub fn parseSampling(out: *SamplingParams, body: []const u8) void {
    const trimmed = std.mem.trimStart(u8, body, " \t\r\n");
    if (trimmed.len >= 2 and trimmed[0] == '{') {
        var result = SamplingParams{};
        var rf_schema: ?[]const u8 = null;
        var top_json_schema: ?[]const u8 = null;
        var stop_val: ?[]const u8 = null;
        var stop_seqs_val: ?[]const u8 = null;
        var logit_bias_val: ?[]const u8 = null;
        var thinking_obj: ?[]const u8 = null;
        var has_thinking_budget = false;

        var saw_temp = false;
        var saw_top_p = false;
        var saw_top_k = false;
        var saw_min_p = false;
        var saw_xtc_prob = false;
        var saw_xtc_thresh = false;
        var saw_dry_mult = false;
        var saw_dry_allowed = false;
        var saw_mirostat = false;
        var saw_mirostat_tau = false;
        var saw_mirostat_eta = false;
        var saw_freq_pen = false;
        var saw_pres_pen = false;
        var saw_rep_pen = false;
        var saw_seed = false;
        var saw_logprobs = false;
        var saw_top_logprobs = false;
        var saw_stream_opts = false;
        var saw_n = false;
        var saw_rf = false;
        var saw_grammar = false;
        var saw_trunc = false;

        var it = ObjectIterator.init(trimmed);
        while (it.next()) |m| {
            const k = m.key;
            const v = m.value;
            if (k.len == 0) continue;
            switch (k[0]) {
                't' => {
                    if (!saw_temp and std.mem.eql(u8, k, "temperature")) {
                        if (parseRawFloat(v)) |f| {
                            result.temperature = std.math.clamp(f, 0, max_temperature);
                            saw_temp = true;
                        }
                    } else if (!saw_top_p and std.mem.eql(u8, k, "top_p")) {
                        if (parseRawFloat(v)) |f| {
                            result.top_p = std.math.clamp(f, 0, 1.0);
                            saw_top_p = true;
                        }
                    } else if (!saw_top_k and std.mem.eql(u8, k, "top_k")) {
                        if (parseRawInt(v)) |n| {
                            result.top_k = @intCast(@min(n, max_top_k));
                            saw_top_k = true;
                        }
                    } else if (!saw_top_logprobs and std.mem.eql(u8, k, "top_logprobs")) {
                        if (parseRawInt(v)) |n| {
                            result.top_logprobs = @intCast(@min(n, 20));
                            saw_top_logprobs = true;
                        }
                    } else if (!saw_trunc and std.mem.eql(u8, k, "truncation_side")) {
                        if (stripJsonQuotes(v)) |ts| {
                            if (jsonStringEquals(ts, "left")) result.truncation_side = .left;
                            saw_trunc = true;
                        }
                    } else if (!has_thinking_budget and std.mem.eql(u8, k, "thinking_budget_tokens")) {
                        if (parseRawInt(v)) |b| {
                            result.thinking_budget_tokens = @intCast(@min(b, max_thinking_budget_tokens));
                            has_thinking_budget = true;
                        }
                    } else if (thinking_obj == null and std.mem.eql(u8, k, "thinking")) {
                        if (v.len > 0 and v[0] == '{') thinking_obj = v;
                    }
                },
                'm' => {
                    if (!saw_min_p and std.mem.eql(u8, k, "min_p")) {
                        if (parseRawFloat(v)) |f| {
                            result.min_p = std.math.clamp(f, 0, 1.0);
                            saw_min_p = true;
                        }
                    } else if (!saw_mirostat and std.mem.eql(u8, k, "mirostat")) {
                        if (parseRawInt(v)) |n| {
                            result.mirostat = @intCast(@min(n, 2));
                            saw_mirostat = true;
                        }
                    } else if (!saw_mirostat_tau and std.mem.eql(u8, k, "mirostat_tau")) {
                        if (parseRawFloat(v)) |f| {
                            result.mirostat_tau = if (f > 0) f else 5.0;
                            saw_mirostat_tau = true;
                        }
                    } else if (!saw_mirostat_eta and std.mem.eql(u8, k, "mirostat_eta")) {
                        if (parseRawFloat(v)) |f| {
                            result.mirostat_eta = if (f > 0) f else 0.1;
                            saw_mirostat_eta = true;
                        }
                    }
                },
                'f' => {
                    if (!saw_freq_pen and std.mem.eql(u8, k, "frequency_penalty")) {
                        if (parseRawFloat(v)) |f| {
                            result.frequency_penalty = std.math.clamp(f, -2.0, 2.0);
                            saw_freq_pen = true;
                        }
                    }
                },
                'p' => {
                    if (!saw_pres_pen and std.mem.eql(u8, k, "presence_penalty")) {
                        if (parseRawFloat(v)) |f| {
                            result.presence_penalty = std.math.clamp(f, -2.0, 2.0);
                            saw_pres_pen = true;
                        }
                    }
                },
                'r' => {
                    if (!saw_rep_pen and std.mem.eql(u8, k, "repetition_penalty")) {
                        if (parseRawFloat(v)) |f| {
                            result.repetition_penalty = if (f > 0) f else 1.0;
                            saw_rep_pen = true;
                        }
                    } else if (!saw_rf and std.mem.eql(u8, k, "response_format")) {
                        if (v.len > 0 and v[0] == '{') {
                            saw_rf = true;
                            if (stringMemberOf(v, "type")) |rf_type| {
                                if (std.mem.eql(u8, rf_type, "json_object")) {
                                    result.json_mode = true;
                                } else if (std.mem.eql(u8, rf_type, "json_schema")) {
                                    const nested = memberOf(v, "schema") orelse if (memberOf(v, "json_schema")) |js|
                                        (if (js.len > 0 and js[0] == '{') memberOf(js, "schema") else null)
                                    else
                                        null;
                                    if (nested) |s| {
                                        if (s.len > 0 and s[0] == '{') rf_schema = s;
                                    }
                                }
                            }
                        }
                    }
                },
                'x' => {
                    if (!saw_xtc_prob and std.mem.eql(u8, k, "xtc_probability")) {
                        if (parseRawFloat(v)) |f| {
                            result.xtc_probability = std.math.clamp(f, 0, 1.0);
                            saw_xtc_prob = true;
                        }
                    } else if (!saw_xtc_thresh and std.mem.eql(u8, k, "xtc_threshold")) {
                        if (parseRawFloat(v)) |f| {
                            result.xtc_threshold = std.math.clamp(f, 0, 1.0);
                            saw_xtc_thresh = true;
                        }
                    }
                },
                'd' => {
                    if (!saw_dry_mult and std.mem.eql(u8, k, "dry_multiplier")) {
                        if (parseRawFloat(v)) |f| {
                            result.dry_multiplier = @max(f, 0);
                            saw_dry_mult = true;
                        }
                    } else if (!saw_dry_allowed and std.mem.eql(u8, k, "dry_allowed_length")) {
                        if (parseRawInt(v)) |n| {
                            result.dry_allowed_length = @intCast(@min(n, math_ops.max_dry_length));
                            saw_dry_allowed = true;
                        }
                    }
                },
                's' => {
                    if (!saw_seed and std.mem.eql(u8, k, "seed")) {
                        if (parseRawInt(v)) |s| {
                            result.seed = @intCast(s);
                            saw_seed = true;
                        }
                    } else if (!saw_stream_opts and std.mem.eql(u8, k, "stream_options")) {
                        if (v.len > 0 and v[0] == '{') {
                            saw_stream_opts = true;
                            if (memberOf(v, "include_usage")) |iu| {
                                result.stream_include_usage = std.mem.startsWith(u8, iu, "true");
                            }
                        }
                    } else if (stop_val == null and std.mem.eql(u8, k, "stop")) {
                        stop_val = v;
                    } else if (stop_seqs_val == null and std.mem.eql(u8, k, "stop_sequences")) {
                        stop_seqs_val = v;
                    }
                },
                'l' => {
                    if (!saw_logprobs and std.mem.eql(u8, k, "logprobs")) {
                        result.logprobs = std.mem.startsWith(u8, v, "true");
                        saw_logprobs = true;
                    } else if (logit_bias_val == null and std.mem.eql(u8, k, "logit_bias")) {
                        if (v.len > 0 and (v[0] == '{' or v[0] == '[')) logit_bias_val = v;
                    }
                },
                'n' => {
                    if (!saw_n and k.len == 1) {
                        if (parseRawInt(v)) |n| {
                            result.n = @intCast(@max(1, @min(n, 128)));
                            saw_n = true;
                        }
                    }
                },
                'g' => {
                    if (!saw_grammar and std.mem.eql(u8, k, "grammar")) {
                        if (stripJsonQuotes(v)) |gs| {
                            result.grammar_string = gs;
                            saw_grammar = true;
                        }
                    }
                },
                'j' => {
                    if (top_json_schema == null and std.mem.eql(u8, k, "json_schema")) {
                        if (stripJsonQuotes(v)) |js| {
                            top_json_schema = js;
                        }
                    }
                },
                else => {},
            }
        }

        // Verify the iterator reached the closing brace; otherwise fall back to
        // the legacy field scanner for malformed/truncated bodies.
        var tail = it.pos;
        while (tail < trimmed.len and isJsonSpace(trimmed[tail])) : (tail += 1) {}
        if (tail < trimmed.len and trimmed[tail] == '}') {
            result.json_schema = top_json_schema orelse rf_schema;
            if (stop_val) |sv| parseStopValue(&result, sv);
            if (result.n_stop == 0) {
                if (stop_seqs_val) |sv| parseStopValue(&result, sv);
            }
            if (logit_bias_val) |lb| parseLogitBiasObject(&result, lb);
            if (!has_thinking_budget) {
                if (thinking_obj) |to| {
                    if (extractIntField(to, "budget_tokens")) |b| {
                        result.thinking_budget_tokens = @intCast(@min(b, max_thinking_budget_tokens));
                    }
                }
            }
            out.* = result;
            return;
        }
    }

    parseSamplingFallback(out, body);
}

fn parseSamplingFallback(out: *SamplingParams, body: []const u8) void {
    const raw_temp = extractFloatField(body, "temperature") orelse 0;
    const raw_top_p = extractFloatField(body, "top_p") orelse 1.0;
    const raw_top_k = extractIntField(body, "top_k") orelse 0;
    const raw_freq_pen = extractFloatField(body, "frequency_penalty") orelse 0;
    const raw_pres_pen = extractFloatField(body, "presence_penalty") orelse 0;
    var json_mode = false;
    var schema_from_rf: ?[]const u8 = null;
    if (extractObjectField(body, "response_format")) |rf_obj| {
        if (extractField(rf_obj, "type")) |rf_type| {
            if (std.mem.eql(u8, rf_type, "json_object")) {
                json_mode = true;
            } else if (std.mem.eql(u8, rf_type, "json_schema")) {
                if (extractObjectField(rf_obj, "schema")) |s| {
                    schema_from_rf = s;
                }
            }
        }
    }
    const raw_min_p = extractFloatField(body, "min_p") orelse 0;
    var result = SamplingParams{
        .temperature = if (std.math.isFinite(raw_temp)) std.math.clamp(raw_temp, 0, max_temperature) else 0,
        .top_k = @intCast(@min(raw_top_k, max_top_k)),
        .top_p = if (std.math.isFinite(raw_top_p)) std.math.clamp(raw_top_p, 0, 1.0) else 1.0,
        .min_p = if (std.math.isFinite(raw_min_p)) std.math.clamp(raw_min_p, 0, 1.0) else 0,
        .xtc_probability = blk: {
            const raw = extractFloatField(body, "xtc_probability") orelse 0;
            break :blk if (std.math.isFinite(raw)) std.math.clamp(raw, 0, 1.0) else 0;
        },
        .xtc_threshold = blk: {
            const raw = extractFloatField(body, "xtc_threshold") orelse 0.1;
            break :blk if (std.math.isFinite(raw)) std.math.clamp(raw, 0, 1.0) else 0.1;
        },
        .dry_multiplier = blk: {
            const raw = extractFloatField(body, "dry_multiplier") orelse 0;
            break :blk if (std.math.isFinite(raw)) @max(raw, 0) else 0;
        },
        .dry_allowed_length = @intCast(@min(extractIntField(body, "dry_allowed_length") orelse 2, math_ops.max_dry_length)),
        .mirostat = @intCast(@min(extractIntField(body, "mirostat") orelse 0, 2)),
        .mirostat_tau = blk: {
            const raw = extractFloatField(body, "mirostat_tau") orelse 5.0;
            break :blk if (std.math.isFinite(raw) and raw > 0) raw else 5.0;
        },
        .mirostat_eta = blk: {
            const raw = extractFloatField(body, "mirostat_eta") orelse 0.1;
            break :blk if (std.math.isFinite(raw) and raw > 0) raw else 0.1;
        },
        .frequency_penalty = if (std.math.isFinite(raw_freq_pen)) std.math.clamp(raw_freq_pen, -2.0, 2.0) else 0,
        .presence_penalty = if (std.math.isFinite(raw_pres_pen)) std.math.clamp(raw_pres_pen, -2.0, 2.0) else 0,
        .repetition_penalty = blk: {
            const raw = extractFloatField(body, "repetition_penalty") orelse 1.0;
            break :blk if (std.math.isFinite(raw) and raw > 0) raw else 1.0;
        },
        .seed = if (extractIntField(body, "seed")) |s| @intCast(s) else null,
        .logprobs = extractBoolField(body, "logprobs"),
        .top_logprobs = @intCast(@min(extractIntField(body, "top_logprobs") orelse 0, 20)),
        .stream_include_usage = blk: {
            if (extractObjectField(body, "stream_options")) |so| {
                var key_buf: [extract_field_buf_size]u8 = undefined;
                const needle = quoteFieldKey(&key_buf, "include_usage") orelse break :blk true;
                var search_start: usize = 0;
                if (findFieldValuePos(so, needle, &search_start) != null) {
                    break :blk extractBoolField(so, "include_usage");
                }
            }
            break :blk true;
        },
        .user = null,
        .n = @intCast(@max(1, @min(extractIntField(body, "n") orelse 1, 128))),
        .json_mode = json_mode,
        .grammar_string = extractField(body, "grammar"),
        .json_schema = extractField(body, "json_schema") orelse schema_from_rf,
    };

    const stop_field_names = [_][]const u8{ "stop", "stop_sequences" };
    for (stop_field_names) |stop_field| {
        if (result.n_stop > 0) break;
        if (extractField(body, stop_field)) |stop_str| {
            if (stop_str.len > 0) {
                result.setStopSeq(0, stop_str);
                result.n_stop = 1;
            }
        } else if (extractObjectField(body, stop_field)) |arr| {
            if (arr[0] != '[') continue;
            var it = ArrayIterator.init(arr);
            while (result.n_stop < max_stop_sequences) {
                const elem = it.next() orelse break;
                if (elem.len < 2 or elem[0] != '"') break;
                const seq = elem[1 .. elem.len - 1];
                if (seq.len > 0) {
                    result.setStopSeq(result.n_stop, seq);
                    result.n_stop += 1;
                }
            }
        }
    }

    if (extractObjectField(body, "logit_bias")) |lb_str| {
        parseLogitBiasObject(&result, lb_str);
    }

    if (extractField(body, "truncation_side")) |ts| {
        if (jsonStringEquals(ts, "left")) result.truncation_side = .left;
    }

    if (extractIntField(body, "thinking_budget_tokens")) |b| {
        result.thinking_budget_tokens = @intCast(@min(b, max_thinking_budget_tokens));
    } else if (extractObjectField(body, "thinking")) |thinking_obj| {
        if (extractIntField(thinking_obj, "budget_tokens")) |b| {
            result.thinking_budget_tokens = @intCast(@min(b, max_thinking_budget_tokens));
        }
    }

    out.* = result;
}

/// Parse tool definitions from "tools" array in request body.
/// Extracts function name, description, and parameters JSON for each tool.
pub fn parseTools(body: []const u8) ToolParams {
    var result = ToolParams{};

    // Find the tools array in the body
    const tools_arr = extractObjectField(body, "tools") orelse return result;

    // Parse tool_choice, can be string ("auto"/"none"/"required") or object
    result.tool_choice = extractField(body, "tool_choice") orelse "auto";

    // Extract each function definition from the tools array.
    // Look for "function" keys (not values) by requiring a colon after.
    var search_pos: usize = 0;
    while (result.tool_count < max_tools) {
        const fn_key = "\"function\"";
        // Use findFieldValuePos which requires a colon after the key
        const val_pos = findFieldValuePos(tools_arr, fn_key, &search_pos) orelse break;
        if (val_pos >= tools_arr.len or tools_arr[val_pos] != '{') continue;

        // Find the end of this function object
        var depth: usize = 1;
        var fn_end: usize = val_pos + 1;
        while (fn_end < tools_arr.len and depth > 0) : (fn_end += 1) {
            if (tools_arr[fn_end] == '{') {
                depth += 1;
            } else if (tools_arr[fn_end] == '}') {
                depth -= 1;
            } else if (tools_arr[fn_end] == '"') {
                fn_end += 1;
                while (fn_end < tools_arr.len and tools_arr[fn_end] != '"') : (fn_end += 1) {
                    if (tools_arr[fn_end] == '\\' and fn_end + 1 < tools_arr.len) fn_end += 1;
                }
            }
        }
        const fn_obj = tools_arr[val_pos..fn_end];
        search_pos = fn_end;

        const name = extractField(fn_obj, "name") orelse continue;
        const desc = extractField(fn_obj, "description") orelse "";
        const params = extractObjectField(fn_obj, "parameters") orelse "{}";

        const idx = result.tool_count;
        result.tools[idx] = .{ .name = name, .description = desc, .parameters_json = params };
        result.tool_count += 1;
    }
    return result;
}

/// Parse tools from a flat `tools` array into a ToolParams.
/// Anthropic Messages format is `tools: [{"name", "description", "input_schema"}]`
/// and the OpenAI Responses format spells the schema key "parameters"; neither
/// uses the OpenAI Chat Completions `"function"` wrapper, so this is a separate
/// scanner. `tool_choice` accepts "auto"/"any"/"tool"/"none"; callers normalize
/// "any"/"tool" to "required" semantics.
pub fn parseToolsAnthropic(body: []const u8) ToolParams {
    var result = ToolParams{};

    // Locate the top-level "tools" array (same key as OpenAI).
    const tools_arr = extractObjectField(body, "tools") orelse return result;
    result.tool_choice = extractField(body, "tool_choice") orelse "auto";

    // Walk each object element of the array.
    var search_pos: usize = 0;
    while (result.tool_count < max_tools) {
        const obj = nextArrayObject(tools_arr, &search_pos) orelse break;

        const name = extractField(obj, "name") orelse continue;
        const desc = extractField(obj, "description") orelse "";
        const params = extractObjectField(obj, "input_schema") orelse
            extractObjectField(obj, "parameters") orelse "{}";

        const idx = result.tool_count;
        result.tools[idx] = .{ .name = name, .description = desc, .parameters_json = params };
        result.tool_count += 1;
    }
    return result;
}

/// Return the interior of the next `{...}` element of the JSON array slice
/// `arr` at or after `*pos`, advancing `*pos` past it. Returns null at the
/// closing bracket or on a non-object element. Brace depth and string escapes
/// are tracked so nested objects and braces inside strings do not end the scan.
fn nextArrayObject(arr: []const u8, pos: *usize) ?[]const u8 {
    const obj_pos = findObjectStart(arr, pos) orelse return null;
    var depth: usize = 1;
    var obj_end = obj_pos + 1;
    while (obj_end < arr.len and depth > 0) : (obj_end += 1) {
        if (arr[obj_end] == '{') {
            depth += 1;
        } else if (arr[obj_end] == '}') {
            depth -= 1;
        } else if (arr[obj_end] == '"') {
            obj_end += 1;
            while (obj_end < arr.len and arr[obj_end] != '"') : (obj_end += 1) {
                if (arr[obj_end] == '\\' and obj_end + 1 < arr.len) obj_end += 1;
            }
        }
    }
    pos.* = obj_end;
    return arr[obj_pos..obj_end];
}

/// Decoded text of every `"type": "text"` element of the JSON array `arr`,
/// joined with newlines in order. Elements of any other type are skipped.
/// Returns an owned slice; an array with no text element yields "".
fn joinTextElements(allocator: Allocator, arr: []const u8) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(allocator);
    // Decoded text is never longer than its raw form; arr.len bounds it.
    try out.ensureTotalCapacity(allocator, arr.len);
    var pos: usize = 0;
    var first = true;
    while (nextArrayObject(arr, &pos)) |part| {
        const type_val = extractField(part, "type") orelse continue;
        if (!jsonStringEquals(type_val, "text")) continue;
        const raw = extractField(part, "text") orelse "";
        // Decode straight into the reserved output: no per-part alloc+copy.
        // Spare capacity always holds (out sized to arr.len; decoded text
        // plus one separator per part stays within the raw array bytes).
        const sep_at = out.items.len;
        if (!first) out.appendAssumeCapacity('\n');
        if (!jsonUnescapeAppendBOMStripped(&out, raw)) {
            // Reserve proved short (cannot happen per the bound above);
            // rewind the separator and take the allocating path.
            out.items.len = sep_at;
            const decoded = try jsonUnescapeOwned(allocator, raw);
            defer allocator.free(decoded);
            if (!first) try out.append(allocator, '\n');
            try out.appendSlice(allocator, decoded);
        }
        first = false;
    }
    return out.toOwnedSlice(allocator);
}

/// Append decoded text of `field` in `part` (JSON string or array of text
/// elements) to `out`. Null when `field` is absent or is neither form;
/// false when a nested string outgrew `out` spare capacity (caller falls
/// back to the allocating path). `out` needs initial reserve by the caller.
fn appendDecodedContent(allocator: Allocator, out: *std.ArrayList(u8), part: []const u8, field: []const u8) !?bool {
    if (extractField(part, field)) |s| {
        // Grow once for this part when the reserve does not cover it.
        if (out.capacity - out.items.len < s.len) {
            try out.ensureTotalCapacity(allocator, out.items.len + s.len);
        }
        return jsonUnescapeAppendBOMStripped(out, s);
    }
    const arr = extractObjectField(part, field) orelse return null;
    if (arr.len == 0 or arr[0] != '[') return null;
    // Nested array: join into a temp (bounded by part bytes, still one
    // alloc for the whole nested array, as before) and append once.
    const joined = try joinTextElements(allocator, arr);
    defer allocator.free(joined);
    try out.appendSlice(allocator, joined);
    return true;
}

/// Decoded text of `field` in `part` when it is a JSON string or an array of
/// text elements. Returns null when `field` is absent or is neither form.
/// Allocating fallback for `appendDecodedContent`.
fn decodeContentValue(allocator: Allocator, part: []const u8, field: []const u8) !?[]u8 {
    if (extractField(part, field)) |s| return try jsonUnescapeOwned(allocator, s);
    const arr = extractObjectField(part, field) orelse return null;
    if (arr.len == 0 or arr[0] != '[') return null;
    return try joinTextElements(allocator, arr);
}

/// Text of a message `content` array plus the `tool_use_id` of its first
/// `tool_result` element.
const JoinedContent = struct {
    /// Decoded text of every text-bearing element, joined with newlines.
    text: []u8,
    /// `tool_use_id` of the first `tool_result` element, when the array holds
    /// an Anthropic tool result. Callers keep the tool role for that turn.
    tool_use_id: ?[]const u8 = null,
};

/// Join the text of a message `content` array: `text` elements contribute
/// their `text`, Anthropic `tool_result` elements contribute their `content`.
/// Image and other non-text elements are skipped. Returns null when
/// `content` is absent or is not an array. Caller owns `text`.
fn joinContentParts(allocator: Allocator, obj: []const u8) !?JoinedContent {
    const arr = extractObjectField(obj, "content") orelse return null;
    if (arr.len == 0 or arr[0] != '[') return null;
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(allocator);
    // Decoded text with plain joins is bounded by the array's raw length
    // plus one separator per element; arr.len covers both.
    try out.ensureTotalCapacity(allocator, arr.len);
    var tool_use_id: ?[]const u8 = null;
    var pos: usize = 0;
    var first = true;
    while (nextArrayObject(arr, &pos)) |part| {
        const type_val = extractField(part, "type") orelse continue;
        const is_tool_result = jsonStringEquals(type_val, "tool_result");
        if (!is_tool_result and !jsonStringEquals(type_val, "text")) continue;
        if (is_tool_result and tool_use_id == null) {
            tool_use_id = extractField(part, "tool_use_id");
        }
        const field = if (is_tool_result) "content" else "text";
        const sep_at = out.items.len;
        if (!first) out.appendAssumeCapacity('\n');
        const appended = (try appendDecodedContent(allocator, &out, part, field)) orelse {
            // Field absent: drop the tentative separator, skip the part.
            // (A part with no text contributed nothing before either.)
            out.items.len = sep_at;
            continue;
        };
        if (!appended) {
            out.items.len = sep_at;
            const text = (try decodeContentValue(allocator, part, field)) orelse continue;
            defer allocator.free(text);
            if (!first) try out.append(allocator, '\n');
            try out.appendSlice(allocator, text);
        }
        first = false;
    }
    return .{ .text = try out.toOwnedSlice(allocator), .tool_use_id = tool_use_id };
}

/// Anthropic top-level `system`: a string or an array of text blocks. Returns
/// the decoded text (caller owns it), or null when the field is absent or is
/// neither form.
pub fn extractSystemOwned(allocator: Allocator, body: []const u8) !?[]u8 {
    if (extractField(body, "system")) |s| return try jsonUnescapeOwned(allocator, s);
    if (extractObjectField(body, "system")) |arr| {
        if (arr.len == 0 or arr[0] != '[') return null;
        return try joinTextElements(allocator, arr);
    }
    return null;
}

/// Find the start index of the next `{` object at or after `*pos`, skipping
/// whitespace, commas, and the surrounding array brackets. Advances `*pos`
/// past the returned index.
fn findObjectStart(json: []const u8, pos: *usize) ?usize {
    while (pos.* < json.len) {
        switch (json[pos.*]) {
            '{' => {
                const found = pos.*;
                pos.* += 1;
                return found;
            },
            ' ', '\n', '\r', '\t', ',', '[', ']' => pos.* += 1,
            else => return null,
        }
    }
    return null;
}

/// Extract all messages from an OpenAI-format `"messages"` JSON array.
/// Returns conversation messages (user/assistant) and an optional system message.
/// Message content slices point into the original JSON body, valid for the request lifetime.
pub fn extractMessages(json: []const u8, allocator: Allocator) ?ExtractedMessages {
    // An allocation failure mid-message must not silently drop that turn and
    // keep the rest: a partial conversation is worse than none, and the caller
    // falls back to the last message only when nothing was extracted.
    return extractMessagesOrError(json, allocator) catch |err| {
        std.log.err("extractMessages: allocation failure decoding message content ({t}); discarding partial conversation", .{err});
        return null;
    };
}

fn extractMessagesOrError(json: []const u8, allocator: Allocator) !?ExtractedMessages {
    const msgs_key = "\"messages\"";
    const msgs_pos = std.mem.find(u8, json, msgs_key) orelse return null;
    var i = msgs_pos + msgs_key.len;

    // Skip to array start
    while (i < json.len and (json[i] == ':' or json[i] == ' ' or json[i] == '\n' or json[i] == '\r' or json[i] == '\t')) : (i += 1) {}
    if (i >= json.len or json[i] != '[') return null;
    i += 1;

    var messages_buf: [max_api_messages]Message = undefined;
    var count: usize = 0;
    var system_msg: ?[]const u8 = null;
    errdefer {
        for (messages_buf[0..count]) |msg| wipeFree(allocator, @constCast(msg.content));
        if (system_msg) |sys| wipeFree(allocator, @constCast(sys));
    }

    while (i < json.len and count < max_api_messages) {
        // Skip whitespace and commas
        while (i < json.len and (json[i] == ' ' or json[i] == '\n' or json[i] == '\r' or json[i] == '\t' or json[i] == ',')) : (i += 1) {}
        if (i >= json.len or json[i] == ']') break;
        if (json[i] != '{') break;

        // Find end of this object (handle nested braces and strings)
        var depth: usize = 1;
        const obj_start = i + 1;
        i += 1;
        while (i < json.len and depth > 0) : (i += 1) {
            if (json[i] == '{') {
                depth += 1;
            } else if (json[i] == '}') {
                depth -= 1;
            } else if (json[i] == '"') {
                i += 1;
                while (i < json.len and json[i] != '"') : (i += 1) {
                    if (json[i] == '\\' and i + 1 < json.len) i += 1;
                }
            }
        }
        // Guard against malformed JSON (unmatched brace or empty object).
        const obj_end = if (i > 0) i - 1 else 0;
        if (obj_end < obj_start) continue;
        const obj_slice = json[obj_start..obj_end];

        const role_str = extractField(obj_slice, "role") orelse continue;
        // Content can be a string or an array of content parts (OpenAI vision format).
        // Array format: [{"type":"text","text":"..."}, {"type":"image_url",...}]
        // Assistant tool-call turns legitimately carry "content": null; keep them
        // with empty text so multi-turn tool conversations stay intact.
        const is_assistant = jsonStringEquals(role_str, "assistant");
        // An Anthropic tool result is a user message whose content array holds
        // a `tool_result` block; keep the tool role and its id for that turn.
        var tool_use_id: ?[]const u8 = null;
        // The array form is checked first: extractField retries past a key whose
        // value is not a string, so on `"content": [{...}]` it would return the
        // first nested string (a part's type, or a tool result's content).
        const owned_content: []u8 = if (try joinContentParts(allocator, obj_slice)) |joined| blk: {
            tool_use_id = joined.tool_use_id;
            break :blk joined.text;
        } else if (extractField(obj_slice, "content")) |c|
            try jsonUnescapeOwned(allocator, c)
        else if (is_assistant)
            try allocator.dupe(u8, "")
        else
            continue;

        // OpenAI o1/o3 SDK sends "developer" role instead of "system", normalize.
        if (jsonStringEquals(role_str, "system") or jsonStringEquals(role_str, "developer")) {
            if (system_msg) |prev_sys| wipeFree(allocator, @constCast(prev_sys));
            system_msg = owned_content;
        } else if (tool_use_id != null or jsonStringEquals(role_str, "tool")) {
            const tcid = if (jsonStringEquals(role_str, "tool"))
                extractField(obj_slice, "tool_call_id")
            else
                tool_use_id;
            messages_buf[count] = .{ .role = .tool, .content = owned_content, .tool_call_id = tcid };
            count += 1;
        } else if (jsonStringEquals(role_str, "user")) {
            messages_buf[count] = .{ .role = .user, .content = owned_content };
            count += 1;
        } else if (jsonStringEquals(role_str, "assistant")) {
            messages_buf[count] = .{ .role = .assistant, .content = owned_content };
            count += 1;
        } else {
            wipeFree(allocator, owned_content);
        }
    }

    if (count == 0) {
        if (system_msg) |sys| wipeFree(allocator, @constCast(sys));
        return null;
    }

    const messages = try allocator.alloc(Message, count);
    @memcpy(messages, messages_buf[0..count]);

    return .{ .messages = messages, .system = system_msg };
}

// ── Form field extraction ───────────────────────────────────────

/// Extract a value from a URL-encoded form body (e.g. "key=value&key2=value2").
/// Returns the raw value string after the `=`, or null if the field is not present.
pub fn extractFormField(body: []const u8, field: []const u8) ?[]const u8 {
    var parts = std.mem.splitScalar(u8, body, '&');
    while (parts.next()) |part| {
        const eq = std.mem.find(u8, part, "=") orelse continue;
        if (std.mem.eql(u8, part[0..eq], field)) return part[eq + 1 ..];
    }
    return null;
}

/// Extract a boolean value from a URL-encoded form field.
/// Returns true for values "1", "true", "yes", "on" (case-insensitive).
/// Returns false if the field is missing, empty, or has any other value.
pub fn extractFormBool(allocator: Allocator, body: []const u8, field: []const u8) bool {
    const raw = extractFormField(body, field) orelse return false;
    if (raw.len == 0) return false;
    const decoded = urlDecode(allocator, raw) catch return false;
    defer allocator.free(decoded);
    if (std.mem.eql(u8, decoded, "1")) return true;
    if (decoded.len == 4 and std.ascii.eqlIgnoreCase(decoded, "true")) return true;
    if (decoded.len == 3 and std.ascii.eqlIgnoreCase(decoded, "yes")) return true;
    if (decoded.len == 2 and std.ascii.eqlIgnoreCase(decoded, "on")) return true;
    return false;
}

/// Extract a float value from a URL-encoded form field.
/// Returns null if the field is missing, cannot be parsed, or is non-finite
/// (overflow like `1e999` → Inf), matching `extractFloatField`.
pub fn extractFormFloat(allocator: Allocator, body: []const u8, field: []const u8) ?f32 {
    const raw = extractFormField(body, field) orelse return null;
    if (raw.len == 0) return null;
    const decoded = urlDecode(allocator, raw) catch return null;
    defer allocator.free(decoded);
    const v = std.fmt.parseFloat(f32, decoded) catch return null;
    if (!std.math.isFinite(v)) return null;
    return v;
}

/// Extract an unsigned integer value from a URL-encoded form field.
/// Returns null if the field is missing or cannot be parsed.
pub fn extractFormInt(allocator: Allocator, body: []const u8, field: []const u8) ?usize {
    const raw = extractFormField(body, field) orelse return null;
    if (raw.len == 0) return null;
    const decoded = urlDecode(allocator, raw) catch return null;
    defer allocator.free(decoded);
    return std.fmt.parseInt(usize, decoded, 10) catch null;
}

/// Parse and clamp sampling parameters from a URL-encoded form body into `out`.
/// Negative temperature is treated as 0 (greedy). top_p is clamped to [0, 1].
/// min_p and seed match the JSON parser (`parseSampling`): both doors set the
/// same SamplingParams, so a form client that sends them must not be dropped.
pub fn parseFormSampling(allocator: Allocator, out: *SamplingParams, body: []const u8) void {
    const raw_temp = extractFormFloat(allocator, body, "temperature") orelse 0;
    const raw_top_p = extractFormFloat(allocator, body, "top_p") orelse 1.0;
    const raw_top_k = extractFormInt(allocator, body, "top_k") orelse 0;
    const raw_min_p = extractFormFloat(allocator, body, "min_p") orelse 0;
    out.* = .{
        .temperature = if (std.math.isFinite(raw_temp)) std.math.clamp(raw_temp, 0, max_temperature) else 0,
        .top_k = @intCast(@min(raw_top_k, max_top_k)),
        .top_p = if (std.math.isFinite(raw_top_p)) std.math.clamp(raw_top_p, 0, 1.0) else 1.0,
        .min_p = if (std.math.isFinite(raw_min_p)) std.math.clamp(raw_min_p, 0, 1.0) else 0,
        .seed = if (extractFormInt(allocator, body, "seed")) |s| @intCast(s) else null,
    };
}

/// Extract base64 image data from a URL-encoded form body.
/// Looks for field "image" with a data URI value (e.g., "data:image/png;base64,...").
/// Returns the raw base64 string (after the "base64," prefix), or null if
/// no image field is present or the data URI format is unrecognized.
/// The returned slice points into the original body, valid for the request lifetime.
pub fn extractFormImage(body: []const u8) ?[]const u8 {
    const field_val = extractFormField(body, "image") orelse return null;
    // URL-encoded form values encode ',' as '%2C', so check both variants.
    const marker = "base64,";
    if (std.mem.find(u8, field_val, marker)) |idx| {
        return field_val[idx + marker.len ..];
    }
    // Try URL-encoded comma
    const encoded_marker = "base64%2C";
    if (std.mem.find(u8, field_val, encoded_marker)) |idx| {
        return field_val[idx + encoded_marker.len ..];
    }
    return null;
}

/// Extract base64 image data from a JSON body.
/// Supports two formats:
/// - OpenAI: `"image_url": {"url": "data:image/png;base64,..."}`
/// - Anthropic: `"source": {"type": "base64", "data": "..."}`
/// Returns the raw base64 string, or null if no image found.
pub fn extractJsonImage(body: []const u8) ?[]const u8 {
    // OpenAI format: data URI with base64
    const marker = "data:image/";
    if (std.mem.find(u8, body, marker)) |idx| {
        const after = body[idx + marker.len ..];
        const b64_marker = ";base64,";
        if (std.mem.find(u8, after, b64_marker)) |b64_idx| {
            const start = idx + marker.len + b64_idx + b64_marker.len;
            const remaining = body[start..];
            const end = std.mem.findScalar(u8, remaining, '"') orelse return null;
            if (end > 0) return body[start .. start + end];
        }
    }
    // Anthropic format: {"type": "base64", ..., "data": "..."}
    if (std.mem.find(u8, body, "\"base64\"")) |_| {
        if (extractField(body, "data")) |data| {
            if (data.len > 100 and std.mem.find(u8, data[0..10], "image") == null) {
                return data;
            }
        }
    }
    return null;
}

/// True when `field` is present as a JSON key with a following colon (any value
/// type). Distinguishes "missing" from "present but not a string" for 400s.
pub fn hasField(body: []const u8, field: []const u8) bool {
    var buf: [extract_field_buf_size]u8 = undefined;
    const needle = quoteFieldKey(&buf, field) orelse return false;
    var search_start: usize = 0;
    return findFieldValuePos(body, needle, &search_start) != null;
}

/// True when any `"type"` string value equals `want` (scans every occurrence so
/// a leading `"type":"text"` part does not hide a later image part).
fn jsonHasTypeValue(body: []const u8, want: []const u8) bool {
    var buf: [extract_field_buf_size]u8 = undefined;
    const needle = quoteFieldKey(&buf, "type") orelse return false;
    var search_start: usize = 0;
    while (search_start < body.len) {
        const rel = std.mem.find(u8, body[search_start..], needle) orelse return false;
        const after = search_start + rel + needle.len;
        const start = skipToJsonValue(body, after) orelse {
            search_start = after;
            continue;
        };
        const end = findJsonStringEnd(body, start);
        if (jsonStringEquals(body[start..end], want)) return true;
        search_start = after;
    }
    return false;
}

/// True when the JSON body includes an OpenAI `image_url` part or an Anthropic
/// image `source` block, even if the payload is not a data URI we can decode.
/// Used to 400 instead of silently dropping HTTP(S) URLs or unknown shapes.
pub fn hasJsonImagePart(body: []const u8) bool {
    if (extractJsonImage(body) != null) return true;
    if (jsonHasTypeValue(body, "image_url")) return true;
    if (extractObjectField(body, "image_url") != null) return true;
    if (extractField(body, "image_url") != null) return true;
    if (jsonHasTypeValue(body, "image") and extractObjectField(body, "source") != null) return true;
    return false;
}

// ── URL decoding ────────────────────────────────────────────────

/// Decode a URL-encoded (percent-encoded) string. `+` becomes space, `%XX` becomes the byte.
/// Caller owns the returned slice.
pub fn urlDecode(allocator: Allocator, input: []const u8) ![]u8 {
    // Decoded output is always <= input length (%XX → 1 byte).
    // Pre-allocate with ensureTotalCapacity to avoid per-byte realloc.
    var result: std.ArrayList(u8) = .empty;
    errdefer result.deinit(allocator);
    try result.ensureTotalCapacity(allocator, input.len);
    var i: usize = 0;
    while (i < input.len) {
        if (input[i] == '+') {
            result.appendAssumeCapacity(' ');
            i += 1;
        } else if (input[i] == '%' and i + 2 < input.len) {
            const hi = hexVal(input[i + 1]);
            const lo = hexVal(input[i + 2]);
            if (hi != null and lo != null) {
                const byte = hi.? * 16 + lo.?;
                if (byte == 0) {
                    i += 3;
                    continue;
                } // Strip null bytes
                result.appendAssumeCapacity(byte);
                i += 3;
            } else {
                result.appendAssumeCapacity(input[i]);
                i += 1;
            }
        } else {
            result.appendAssumeCapacity(input[i]);
            i += 1;
        }
    }
    // Percent-decoding manufactures bytes; a multi-byte sequence split
    // across chunks or truncated yields invalid UTF-8. Replace each invalid
    // run with U+FFFD so downstream text (tokenizer, JSON) sees well-formed
    // UTF-8 instead of silently mangled bytes.
    if (std.unicode.utf8ValidateSlice(result.items)) {
        return result.toOwnedSlice(allocator);
    }
    i = 0;
    while (i < result.items.len) {
        const seq_len = std.unicode.utf8ByteSequenceLength(result.items[i]) catch {
            try result.replaceRange(allocator, i, 1, utf8_replacement);
            i += utf8_replacement.len;
            continue;
        };
        if (i + seq_len > result.items.len or !std.unicode.utf8ValidateSlice(result.items[i..][0..seq_len])) {
            try result.replaceRange(allocator, i, 1, utf8_replacement);
            i += utf8_replacement.len;
            continue;
        }
        i += seq_len;
    }
    return result.toOwnedSlice(allocator);
}

fn hexVal(c: u8) ?u8 {
    if (c >= '0' and c <= '9') return c - '0';
    if (c >= 'a' and c <= 'f') return c - 'a' + 10;
    if (c >= 'A' and c <= 'F') return c - 'A' + 10;
    return null;
}

// ── JSON / HTML escaping ────────────────────────────────────────
// The string codec lives in `format/json_string.zig` (shared with the
// SafeTensors parser, which must not import the server layer). Re-exported
// here so existing `json.jsonEscape`-style call sites are unchanged.

const json_string = @import("../format/json_string.zig");
pub const jsonEscape = json_string.jsonEscape;
pub const jsonEscapeInto = json_string.jsonEscapeInto;
pub const jsonEscapeBounded = json_string.jsonEscapeBounded;
pub const promLabelEscapeInto = json_string.promLabelEscapeInto;
pub const jsonUnescape = json_string.jsonUnescape;
pub const jsonUnescapeInto = json_string.jsonUnescapeInto;
pub const jsonUnescapeOwned = json_string.jsonUnescapeOwned;
pub const jsonUnescapeAppendBOMStripped = json_string.jsonUnescapeAppendBOMStripped;
pub const htmlEscape = json_string.htmlEscape;
const utf8_replacement = json_string.utf8_replacement;

/// True when raw JSON string contents `raw` (escapes intact) decode to
/// exactly `want`. Protocol values (`"type"`, `"role"`, `"tool_choice"`)
/// compared byte-wise against the raw slice read `"\u0074ext"` as a
/// different value from `"text"`, so a client spelling the same token
/// with escapes had it silently treated as an unknown part or role while
/// the content decoder (which unescapes) kept the text. Decoding through
/// `jsonUnescapeInto` into a stack buffer keeps the comparison
/// escape-aware without allocating. Lone-surrogate escapes decode to
/// U+FFFD, which can never equal the ASCII protocol tokens this gates.
pub fn jsonStringEquals(raw: []const u8, want: []const u8) bool {
    if (std.mem.eql(u8, raw, want)) return true;
    if (std.mem.indexOfScalar(u8, raw, '\\') == null) return false;
    var buf: [256]u8 = undefined;
    const decoded = json_string.jsonUnescapeInto(&buf, raw) orelse return false;
    return std.mem.eql(u8, decoded, want);
}

// ── Tests ───────────────────────────────────────────────────────

test "jsonStringEquals matches escaped spellings of protocol tokens" {
    try std.testing.expect(jsonStringEquals("text", "text"));
    try std.testing.expect(jsonStringEquals("\\u0074ext", "text"));
    try std.testing.expect(jsonStringEquals("a\\/b", "a/b"));
    try std.testing.expect(!jsonStringEquals("\\u0074ext", "tool_result"));
    try std.testing.expect(!jsonStringEquals("user", "assistant"));
    // Lone surrogate escape decodes to U+FFFD, not to any protocol token.
    try std.testing.expect(!jsonStringEquals("\\ud800", "text"));
    try std.testing.expect(!jsonStringEquals("plain", "other"));
}

test "extractMessages reads escaped role and type tokens" {
    const allocator = std.testing.allocator;
    const body =
        "{\"messages\":[{\"role\":\"\\u0075ser\",\"content\":[{\"type\":\"\\u0074ext\",\"text\":\"hi\"}]}]}";
    const extracted = extractMessages(body, allocator) orelse return error.TestUnexpectedResult;
    defer {
        for (extracted.messages) |m| allocator.free(m.content);
        allocator.free(extracted.messages);
        if (extracted.system) |sys| allocator.free(sys);
    }
    try std.testing.expectEqual(@as(usize, 1), extracted.messages.len);
    try std.testing.expectEqualStrings("hi", extracted.messages[0].content);
}

test "extractField skips false matches in string values" {
    // "system" appears as a value before it appears as a key
    const json = "{\"role\": \"system\", \"system\": \"You are helpful\"}";
    const result = extractField(json, "system");
    try std.testing.expect(result != null);
    try std.testing.expectEqualStrings("You are helpful", result.?);
}

test "extractField handles normal case" {
    const json = "{\"model\": \"gpt-4\", \"prompt\": \"hello\"}";
    try std.testing.expectEqualStrings("gpt-4", extractField(json, "model").?);
    try std.testing.expectEqualStrings("hello", extractField(json, "prompt").?);
}

test "extractMessages keeps assistant tool-call turns with null content" {
    const allocator = std.testing.allocator;
    const json =
        \\{"messages": [
        \\  {"role": "user", "content": "Weather in Paris?"},
        \\  {"role": "assistant", "content": null, "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": "get_weather", "arguments": "{}"}}]},
        \\  {"role": "tool", "tool_call_id": "call_1", "content": "{\"temp\": 18}"}
        \\]}
    ;
    const extracted = extractMessages(json, allocator) orelse return error.TestUnexpectedResult;
    defer extracted.deinit(allocator);
    try std.testing.expectEqual(@as(usize, 3), extracted.messages.len);
    try std.testing.expectEqual(Role.user, extracted.messages[0].role);
    try std.testing.expectEqualStrings("Weather in Paris?", extracted.messages[0].content);
    try std.testing.expectEqual(Role.assistant, extracted.messages[1].role);
    try std.testing.expectEqualStrings("", extracted.messages[1].content);
    try std.testing.expectEqual(Role.tool, extracted.messages[2].role);
    try std.testing.expectEqualStrings("call_1", extracted.messages[2].tool_call_id.?);
}

test "extractField returns null for missing field" {
    const json = "{\"model\": \"gpt-4\"}";
    try std.testing.expect(extractField(json, "prompt") == null);
}

test "extractIntField skips false matches" {
    // "max_tokens" as a string value before it as a key
    const json = "{\"name\": \"max_tokens\", \"max_tokens\": 256}";
    const result = extractIntField(json, "max_tokens");
    try std.testing.expect(result != null);
    try std.testing.expectEqual(@as(usize, 256), result.?);
}

test "extractBoolField skips false matches" {
    const json = "{\"label\": \"stream\", \"stream\": true}";
    try std.testing.expect(extractBoolField(json, "stream"));
}

test "extractBoolField returns false when value is false" {
    const json = "{\"stream\": false}";
    try std.testing.expect(!extractBoolField(json, "stream"));
}

test "extractFloatField skips false matches" {
    const json = "{\"label\": \"temperature\", \"temperature\": 0.7}";
    const result = extractFloatField(json, "temperature");
    try std.testing.expect(result != null);
    try std.testing.expect(@abs(result.? - 0.7) < 0.001);
}

test "extractBoolField ignores escaped key inside string value" {
    // The escaped \"stream\": true inside the note value is string content,
    // not a key. The real "stream" key is false, so the answer must be false.
    const json = "{\"note\": \"see \\\"stream\\\": true\", \"stream\": false}";
    try std.testing.expect(!extractBoolField(json, "stream"));
    // And the mirror: false inside the note must not hide a real true.
    const json2 = "{\"note\": \"see \\\"stream\\\": false\", \"stream\": true}";
    try std.testing.expect(extractBoolField(json2, "stream"));
}

test "extractBoolField with spaces around colon" {
    const json = "{\"stream\" : true}";
    try std.testing.expect(extractBoolField(json, "stream"));
}

test "jsonUnescape basic escapes" {
    const allocator = std.testing.allocator;

    // No escapes, returns input unchanged
    const plain = try jsonUnescape(allocator, "hello world");
    try std.testing.expectEqualStrings("hello world", plain);
    // ptr should be the same (no allocation)
    try std.testing.expect(plain.ptr == "hello world".ptr);

    // Newline and tab
    const nl = try jsonUnescape(allocator, "line1\\nline2\\ttab");
    defer allocator.free(nl);
    try std.testing.expectEqualStrings("line1\nline2\ttab", nl);

    // Escaped quotes and backslash
    const quotes = try jsonUnescape(allocator, "say \\\"hello\\\"");
    defer allocator.free(quotes);
    try std.testing.expectEqualStrings("say \"hello\"", quotes);

    const bs = try jsonUnescape(allocator, "path\\\\to\\\\file");
    defer allocator.free(bs);
    try std.testing.expectEqualStrings("path\\to\\file", bs);
}

test "jsonUnescape \\uXXXX" {
    const allocator = std.testing.allocator;

    // ASCII range: \u0041 = 'A'
    const ascii = try jsonUnescape(allocator, "\\u0041BC");
    defer allocator.free(ascii);
    try std.testing.expectEqualStrings("ABC", ascii);

    // BMP: \u00e9 = 'é' (UTF-8: 0xC3 0xA9)
    const bmp = try jsonUnescape(allocator, "caf\\u00e9");
    defer allocator.free(bmp);
    try std.testing.expectEqualStrings("café", bmp);

    // CJK: \u4e16 = '世' (UTF-8: 0xE4 0xB8 0x96)
    const cjk = try jsonUnescape(allocator, "\\u4e16\\u754c");
    defer allocator.free(cjk);
    try std.testing.expectEqualStrings("世界", cjk);
}

test "jsonUnescape surrogate pair and lone surrogate" {
    const allocator = std.testing.allocator;

    // 😀 is U+1F600 = high D83D + low DE00
    const emoji = try jsonUnescape(allocator, "\\uD83D\\uDE00");
    defer allocator.free(emoji);
    try std.testing.expectEqualStrings("\xf0\x9f\x98\x80", emoji);

    // Lone high surrogate becomes U+FFFD
    const lone = try jsonUnescape(allocator, "\\uD83Dhello");
    defer allocator.free(lone);
    try std.testing.expectEqualStrings("\xef\xbf\xbdhello", lone);
}

test "jsonUnescapeOwned always allocates" {
    const allocator = std.testing.allocator;

    // Even without escapes, returns an owned copy
    const owned = try jsonUnescapeOwned(allocator, "hello");
    defer allocator.free(owned);
    try std.testing.expectEqualStrings("hello", owned);
    // Must be a different allocation
    try std.testing.expect(owned.ptr != "hello".ptr);
}

test "jsonUnescapeOwned strips a leading BOM" {
    const allocator = std.testing.allocator;

    const raw = try jsonUnescapeOwned(allocator, "\xef\xbb\xbfhello");
    defer allocator.free(raw);
    try std.testing.expectEqualStrings("hello", raw);

    const escaped = try jsonUnescapeOwned(allocator, "\\uFEFFhello");
    defer allocator.free(escaped);
    try std.testing.expectEqualStrings("hello", escaped);

    // A BOM mid-string is content, not a marker.
    const mid = try jsonUnescapeOwned(allocator, "a\xef\xbb\xbfb");
    defer allocator.free(mid);
    try std.testing.expectEqualStrings("a\xef\xbb\xbfb", mid);
}

test "extractFormFloat parses valid floats" {
    const body = "temperature=0.7&top_p=0.9&message=hello";
    const temp = extractFormFloat(std.testing.allocator, body, "temperature");
    try std.testing.expect(temp != null);
    try std.testing.expect(@abs(temp.? - 0.7) < 0.001);
    const top_p = extractFormFloat(std.testing.allocator, body, "top_p");
    try std.testing.expect(top_p != null);
    try std.testing.expect(@abs(top_p.? - 0.9) < 0.001);
}

test "extractFormFloat returns null for missing or invalid" {
    try std.testing.expect(extractFormFloat(std.testing.allocator, "message=hello", "temperature") == null);
    try std.testing.expect(extractFormFloat(std.testing.allocator, "temperature=abc", "temperature") == null);
    try std.testing.expect(extractFormFloat(std.testing.allocator, "temperature=", "temperature") == null);
}

test "extractFormInt parses valid integers" {
    const body = "max_tokens=256&stream=1";
    const mt = extractFormInt(std.testing.allocator, body, "max_tokens");
    try std.testing.expect(mt != null);
    try std.testing.expectEqual(@as(usize, 256), mt.?);
}

test "extractFormInt returns null for missing or invalid" {
    try std.testing.expect(extractFormInt(std.testing.allocator, "message=hello", "max_tokens") == null);
    try std.testing.expect(extractFormInt(std.testing.allocator, "max_tokens=abc", "max_tokens") == null);
    try std.testing.expect(extractFormInt(std.testing.allocator, "max_tokens=", "max_tokens") == null);
}

test "extractFormImage with data URI" {
    const body = "message=hello&image=data%3Aimage%2Fpng%3Bbase64%2CiVBORw0KGgo&stream=1";
    const result = extractFormImage(body);
    try std.testing.expect(result != null);
    try std.testing.expectEqualStrings("iVBORw0KGgo", result.?);
}

test "extractFormImage returns null when missing" {
    try std.testing.expect(extractFormImage("message=hello&stream=1") == null);
}

test "extractFormBool returns true for truthy values" {
    try std.testing.expect(extractFormBool(std.testing.allocator, "stream=1&message=hi", "stream"));
    try std.testing.expect(extractFormBool(std.testing.allocator, "stream=true&message=hi", "stream"));
    try std.testing.expect(extractFormBool(std.testing.allocator, "stream=TRUE&message=hi", "stream"));
    try std.testing.expect(extractFormBool(std.testing.allocator, "stream=yes", "stream"));
    try std.testing.expect(extractFormBool(std.testing.allocator, "stream=on", "stream"));
}

test "extractFormBool returns false for falsy or missing values" {
    try std.testing.expect(!extractFormBool(std.testing.allocator, "stream=0&message=hi", "stream"));
    try std.testing.expect(!extractFormBool(std.testing.allocator, "stream=false&message=hi", "stream"));
    try std.testing.expect(!extractFormBool(std.testing.allocator, "stream=&message=hi", "stream"));
    try std.testing.expect(!extractFormBool(std.testing.allocator, "message=hi", "stream"));
    try std.testing.expect(!extractFormBool(std.testing.allocator, "stream=no", "stream"));
}

test "extractFormImage with unencoded comma" {
    const body = "image=data:image/png;base64,AAAA&message=hi";
    const result = extractFormImage(body);
    try std.testing.expect(result != null);
    try std.testing.expectEqualStrings("AAAA", result.?);
}

test "parseFormSampling clamps values" {
    // Within range
    var s1 = SamplingParams{};
    parseFormSampling(std.testing.allocator, &s1, "temperature=0.8&top_p=0.95&top_k=50");
    try std.testing.expectApproxEqAbs(@as(f32, 0.8), s1.temperature, 0.001);
    try std.testing.expectApproxEqAbs(@as(f32, 0.95), s1.top_p, 0.001);
    try std.testing.expectEqual(@as(u32, 50), s1.top_k);

    // Defaults when missing
    var s2 = SamplingParams{};
    parseFormSampling(std.testing.allocator, &s2, "message=hello");
    try std.testing.expectEqual(@as(f32, 0), s2.temperature);
    try std.testing.expectEqual(@as(f32, 1.0), s2.top_p);
    try std.testing.expectEqual(@as(u32, 0), s2.top_k);

    // Negative temperature clamped to 0
    var s3 = SamplingParams{};
    parseFormSampling(std.testing.allocator, &s3, "temperature=-1.0");
    try std.testing.expectEqual(@as(f32, 0), s3.temperature);

    // top_p > 1 clamped to 1
    var s4 = SamplingParams{};
    parseFormSampling(std.testing.allocator, &s4, "top_p=2.0");
    try std.testing.expectEqual(@as(f32, 1.0), s4.top_p);

    // top_k clamped to max_top_k (1024)
    var s5 = SamplingParams{};
    parseFormSampling(std.testing.allocator, &s5, "top_k=9999");
    try std.testing.expectEqual(@as(u32, 1024), s5.top_k);

    // min_p and seed match parseSampling; absent seed stays null (auto-seed).
    var s6 = SamplingParams{};
    parseFormSampling(std.testing.allocator, &s6, "min_p=0.05&seed=42");
    try std.testing.expectApproxEqAbs(@as(f32, 0.05), s6.min_p, 0.001);
    try std.testing.expectEqual(@as(?u64, 42), s6.seed);
    try std.testing.expect(s2.seed == null);
    try std.testing.expectEqual(@as(f32, 0), s2.min_p);

    // min_p clamped to [0, 1] like top_p.
    var s7 = SamplingParams{};
    parseFormSampling(std.testing.allocator, &s7, "min_p=2.0");
    try std.testing.expectEqual(@as(f32, 1.0), s7.min_p);
}

test "extractJsonImage with OpenAI format" {
    const body =
        \\{"messages":[{"role":"user","content":[{"type":"text","text":"What?"},{"type":"image_url","image_url":{"url":"data:image/png;base64,iVBORw0KGgo"}}]}]}
    ;
    const result = extractJsonImage(body);
    try std.testing.expect(result != null);
    try std.testing.expectEqualStrings("iVBORw0KGgo", result.?);
}

test "extractJsonImage returns null when missing" {
    const body =
        \\{"messages":[{"role":"user","content":"hello"}]}
    ;
    try std.testing.expect(extractJsonImage(body) == null);
}

test "extractJsonImage with jpeg" {
    const body =
        \\{"content":[{"type":"image_url","image_url":{"url":"data:image/jpeg;base64,/9j/4AAQ"}}]}
    ;
    const result = extractJsonImage(body);
    try std.testing.expect(result != null);
    try std.testing.expectEqualStrings("/9j/4AAQ", result.?);
}

// ── Error-path tests ──────────────────────────────────────────────

test "extractField handles empty JSON" {
    try std.testing.expect(extractField("", "key") == null);
    try std.testing.expect(extractField("{}", "key") == null);
}

test "extractField handles malformed JSON" {
    try std.testing.expect(extractField("{\"key\":", "key") == null);
    try std.testing.expect(extractField("{\"key\" \"val\"}", "key") == null);
}

test "extractIntField handles negative and zero" {
    try std.testing.expect(extractIntField("{\"n\": 0}", "n") != null);
    try std.testing.expectEqual(@as(usize, 0), extractIntField("{\"n\": 0}", "n").?);
    // Negative numbers are not valid for usize
    try std.testing.expect(extractIntField("{\"n\": -1}", "n") == null);
}

test "extractIntField accepts whole JSON numbers including scientific" {
    try std.testing.expectEqual(@as(usize, 1000), extractIntField("{\"n\": 1e3}", "n").?);
    try std.testing.expectEqual(@as(usize, 128), extractIntField("{\"n\": 128.0}", "n").?);
    // Fractional values must not truncate ({\"n\": 1.5} used to parse as 1)
    try std.testing.expect(extractIntField("{\"n\": 1.5}", "n") == null);
    try std.testing.expect(extractIntField("{\"n\": 1e999}", "n") == null);
}

test "extractIntField does not truncate a number past the scan cap" {
    // 33-char valid JSON number: 1e followed by 30 zeros and a 1 is 10.
    // Scanning only the first 32 chars reads 1e00...0 = 1 instead.
    var body_buf: [48]u8 = undefined;
    var pos: usize = 0;
    for ("{\"n\": 1e") |c| {
        body_buf[pos] = c;
        pos += 1;
    }
    for (0..30) |_| {
        body_buf[pos] = '0';
        pos += 1;
    }
    body_buf[pos] = '1';
    pos += 1;
    body_buf[pos] = '}';
    pos += 1;
    const body = body_buf[0..pos];
    // scanJsonNumberEnd refuses a number continuing past the 32-char cap,
    // so the result must be null here, never the truncated prefix value 1
    // (and never 10: the capped tail is not parsed). An unconditional null
    // assertion fails if refusal regresses to a truncated parse; a
    // conditional `if (got) |v| expectEqual(10, v)` passed even when got
    // was null, asserting nothing.
    try std.testing.expect(extractIntField(body, "n") == null);
}

test "formatFiniteF32 rejects Inf and NaN" {
    var buf: [32]u8 = undefined;
    try std.testing.expectEqualStrings("1.500000", formatFiniteF32(&buf, 1.5));
    try std.testing.expectEqualStrings("null", formatFiniteF32(&buf, std.math.inf(f32)));
    try std.testing.expectEqualStrings("null", formatFiniteF32(&buf, std.math.nan(f32)));
}

test "extractFloatField handles edge values" {
    try std.testing.expectApproxEqAbs(@as(f32, 0.0), extractFloatField("{\"t\": 0.0}", "t").?, 0.001);
    try std.testing.expectApproxEqAbs(@as(f32, -1.5), extractFloatField("{\"t\": -1.5}", "t").?, 0.001);
    try std.testing.expectApproxEqAbs(@as(f32, 1.5e2), extractFloatField("{\"t\": 1.5e2}", "t").?, 0.1);
    try std.testing.expect(extractFloatField("{\"t\": not_a_number}", "t") == null);
    try std.testing.expect(extractFloatField("{\"other\": 1.0}", "t") == null);
    try std.testing.expect(extractFloatField("{}", "t") == null);
    // Overflow → Inf from parseFloat; must not surface as a value
    try std.testing.expect(extractFloatField("{\"t\": 1e999}", "t") == null);
}

test "extractJsonImage handles truncated base64 marker" {
    // Has "base64," but no data after it, closing quote immediately follows,
    // so end == 0 and extractJsonImage returns null.
    const body =
        \\{"content":[{"type":"image_url","image_url":{"url":"data:image/png;base64,"}}]}
    ;
    try std.testing.expect(extractJsonImage(body) == null);
}

test "hasField distinguishes missing from non-string values" {
    try std.testing.expect(!hasField("{}", "prompt"));
    try std.testing.expect(hasField("{\"prompt\":\"hi\"}", "prompt"));
    try std.testing.expect(hasField("{\"prompt\":[\"hi\"]}", "prompt"));
    try std.testing.expect(hasField("{\"prompt\":null}", "prompt"));
    try std.testing.expect(hasField("{\"input\":{\"text\":\"x\"}}", "input"));
    try std.testing.expect(!hasField("{\"content\":\"prompt: yes\"}", "prompt"));
}

test "hasJsonImagePart detects OpenAI and Anthropic image blocks" {
    try std.testing.expect(!hasJsonImagePart("{\"messages\":[{\"role\":\"user\",\"content\":\"hello\"}]}"));
    try std.testing.expect(hasJsonImagePart(
        \\{"messages":[{"role":"user","content":[{"type":"text","text":"What?"},{"type":"image_url","image_url":{"url":"data:image/png;base64,iVBORw0KGgo"}}]}]}
    ));
    // HTTP(S) URL: not a data URI, still an image part the server must reject.
    try std.testing.expect(hasJsonImagePart(
        \\{"messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":"https://example.com/a.png"}}]}]}
    ));
    try std.testing.expect(hasJsonImagePart(
        \\{"messages":[{"role":"user","content":[{"type":"image","source":{"type":"url","url":"https://example.com/a.png"}}]}]}
    ));
    // Text part first must not hide a later image part.
    try std.testing.expect(hasJsonImagePart(
        \\{"content":[{"type":"text","text":"hi"},{"type":"image_url","image_url":{"url":"https://example.com/a.png"}}]}
    ));
}

test "extractFormFloat handles boundary values" {
    const zero = extractFormFloat(std.testing.allocator, "v=0", "v");
    try std.testing.expectApproxEqAbs(@as(f32, 0.0), zero.?, 0.001);
    const large = extractFormFloat(std.testing.allocator, "v=1e10", "v");
    try std.testing.expectApproxEqAbs(@as(f32, 1e10), large.?, 1e6);
    const half = extractFormFloat(std.testing.allocator, "v=.5", "v");
    try std.testing.expectApproxEqAbs(@as(f32, 0.5), half.?, 0.001);
    // Overflow → Inf; must not surface as a value
    try std.testing.expect(extractFormFloat(std.testing.allocator, "v=1e999", "v") == null);
}

test "parseFormSampling handles extreme values" {
    // Temperature > max_temperature (100) clamped to exactly max_temperature
    var s = SamplingParams{};
    parseFormSampling(std.testing.allocator, &s, "temperature=999.0");
    try std.testing.expectEqual(max_temperature, s.temperature);
}

test "parseSampling stop string" {
    var s = SamplingParams{};
    parseSampling(&s, "{\"stop\": \"\\n\"}");
    try std.testing.expectEqual(@as(u32, 1), s.n_stop);
    try std.testing.expect(s.hasStop());
}

test "parseSampling stop array" {
    var s = SamplingParams{};
    parseSampling(&s, "{\"stop\": [\"end\", \"quit\"]}");
    try std.testing.expectEqual(@as(u32, 2), s.n_stop);
    try std.testing.expect(s.hasStop());
    try std.testing.expectEqualStrings("end", s.stop[0].?);
    try std.testing.expectEqualStrings("quit", s.stop[1].?);
}

test "parseSampling stop array after a \"stop\" string value" {
    // A message whose text is "stop" sits before the real key; the first
    // match is a value, not a key, and must not hide the stop list.
    var s = SamplingParams{};
    parseSampling(&s, "{\"messages\":[{\"content\":\"stop\"}],\"stop\":\n[\"end\",\n\"quit\"]}");
    try std.testing.expectEqual(@as(u32, 2), s.n_stop);
    try std.testing.expectEqualStrings("end", s.stop[0].?);
    try std.testing.expectEqualStrings("quit", s.stop[1].?);
}

test "parseSampling penalties" {
    var s = SamplingParams{};
    parseSampling(&s, "{\"frequency_penalty\": 0.5, \"presence_penalty\": -1.0, \"repetition_penalty\": 1.2}");
    try std.testing.expectApproxEqAbs(@as(f32, 0.5), s.frequency_penalty, 0.01);
    try std.testing.expectApproxEqAbs(@as(f32, -1.0), s.presence_penalty, 0.01);
    try std.testing.expectApproxEqAbs(@as(f32, 1.2), s.repetition_penalty, 0.01);
}

test "parseSampling min_p and seed" {
    var s = SamplingParams{};
    parseSampling(&s, "{\"min_p\": 0.05, \"seed\": 42}");
    try std.testing.expectApproxEqAbs(@as(f32, 0.05), s.min_p, 0.001);
    try std.testing.expectEqual(@as(u64, 42), s.seed.?);
}

test "parseSampling does not ingest OpenAI user field" {
    var s = SamplingParams{};
    parseSampling(&s, "{\"user\": \"user@example.com\", \"temperature\": 0.2}");
    try std.testing.expect(s.user == null);
    try std.testing.expectApproxEqAbs(@as(f32, 0.2), s.temperature, 0.001);
}

test "parseSampling json_schema" {
    var s = SamplingParams{};
    parseSampling(&s, "{\"json_schema\": \"{\\\"type\\\": \\\"string\\\"}\"}");
    try std.testing.expect(s.json_schema != null);
    try std.testing.expect(std.mem.find(u8, s.json_schema.?, "string") != null);
}

test "parseSampling response_format object json_object" {
    var s = SamplingParams{};
    parseSampling(&s, "{\"response_format\": {\"type\": \"json_object\"}, \"temperature\": 0.5}");
    try std.testing.expect(s.json_mode);
}

test "parseSampling response_format object json_object compact" {
    var s = SamplingParams{};
    parseSampling(&s, "{\"response_format\":{\"type\":\"json_object\"},\"max_tokens\":100}");
    try std.testing.expect(s.json_mode);
}

test "parseSampling no response_format" {
    var s = SamplingParams{};
    parseSampling(&s, "{\"temperature\": 0.5}");
    try std.testing.expect(!s.json_mode);
}

test "matchesStop" {
    var s = SamplingParams{};
    s.stop[0] = "END";
    s.n_stop = 1;
    try std.testing.expect(s.matchesStop("hello world END"));
    try std.testing.expect(!s.matchesStop("hello world"));
    try std.testing.expect(s.matchesStop("END"));
}

test "parseSampling decodes long escaped stop whose decoded form fits" {
    // Twenty \u00e9 escapes: 120 raw bytes, 40 decoded bytes. Gating on raw
    // length left the raw backslash spelling in place, which never matches
    // generated text ending in the decoded characters.
    var s = SamplingParams{};
    parseSampling(&s, "{\"stop\":[\"\\u00e9\\u00e9\\u00e9\\u00e9\\u00e9" ++
        "\\u00e9\\u00e9\\u00e9\\u00e9\\u00e9" ++
        "\\u00e9\\u00e9\\u00e9\\u00e9\\u00e9" ++
        "\\u00e9\\u00e9\\u00e9\\u00e9\\u00e9\"]}");
    try std.testing.expectEqual(@as(u32, 1), s.n_stop);
    const expected: [20][2]u8 = @splat(.{ 0xc3, 0xa9 });
    try std.testing.expectEqualStrings(std.mem.sliceAsBytes(&expected), s.stop[0].?);
    var haystack_buf: [44]u8 = undefined;
    @memcpy(haystack_buf[0..4], "text");
    @memcpy(haystack_buf[4..], std.mem.sliceAsBytes(&expected));
    try std.testing.expect(s.matchesStop(&haystack_buf));
    try std.testing.expect(!s.matchesStop("text"));
}

test "stop sequence at max_stop_len matches a haystack of exactly that length" {
    // The server rolling window is max_stop_len bytes; matchesStop needs
    // haystack.len >= seq.len, so a stop longer than the window could
    // never fire. Pin both sides of that contract.
    comptime {
        // (window size lives in server.zig; json.max_stop_len is the shared cap)
    }
    var s = SamplingParams{};
    var seq: [max_stop_len]u8 = @splat('x');
    s.stop[0] = &seq;
    s.n_stop = 1;
    try std.testing.expect(s.matchesStop(&seq));
    try std.testing.expect(!s.matchesStop(seq[0 .. max_stop_len - 1]));
}

test "matchesStop ignores empty sequence" {
    var s = SamplingParams{};
    s.stop[0] = "";
    s.n_stop = 1;
    try std.testing.expect(!s.matchesStop("hello"));
    try std.testing.expect(!s.matchesStop(""));
}

test "parseSampling empty stop string ignored" {
    var s = SamplingParams{};
    parseSampling(&s, "{\"stop\":\"\"}");
    try std.testing.expectEqual(@as(u32, 0), s.n_stop);
    try std.testing.expect(!s.matchesStop("anything"));
}

test "parseSampling empty stop array entries skipped" {
    var s = SamplingParams{};
    parseSampling(&s, "{\"stop\":[\"\",\"end\",\"\"]}");
    try std.testing.expectEqual(@as(u32, 1), s.n_stop);
    try std.testing.expectEqualStrings("end", s.stop[0].?);
}

test "extractObjectField" {
    const j =
        \\{"name":"test","params":{"type":"object","props":{"x":1}},"other":"val"}
    ;
    const obj = extractObjectField(j, "params") orelse return error.TestUnexpectedResult;
    try std.testing.expectEqualStrings("{\"type\":\"object\",\"props\":{\"x\":1}}", obj);
    try std.testing.expect(extractObjectField(j, "name") == null);
    try std.testing.expect(extractObjectField(j, "missing") == null);
}

test "extractObjectField array" {
    const j =
        \\{"items":[1,2,3],"name":"x"}
    ;
    const arr = extractObjectField(j, "items") orelse return error.TestUnexpectedResult;
    try std.testing.expectEqualStrings("[1,2,3]", arr);
}

test "parseTools basic" {
    const body =
        \\{"messages":[],"tools":[{"type":"function","function":{"name":"get_weather","description":"Get weather","parameters":{"type":"object","properties":{"city":{"type":"string"}}}}}],"tool_choice":"required"}
    ;
    const tp = parseTools(body);
    try std.testing.expectEqual(@as(u32, 1), tp.tool_count);
    try std.testing.expectEqualStrings("required", tp.tool_choice);
    const tool = tp.tools[0].?;
    try std.testing.expectEqualStrings("get_weather", tool.name);
    try std.testing.expectEqualStrings("Get weather", tool.description);
    try std.testing.expect(std.mem.find(u8, tool.parameters_json, "object") != null);
}

test "parseTools no tools" {
    const body =
        \\{"messages":[]}
    ;
    const tp = parseTools(body);
    try std.testing.expectEqual(@as(u32, 0), tp.tool_count);
    try std.testing.expectEqualStrings("auto", tp.tool_choice);
}

test "parseToolsAnthropic flat format" {
    const body =
        \\{"messages":[{"role":"user","content":"Hi"}],"tools":[{"name":"get_weather","description":"Get weather","input_schema":{"type":"object","properties":{"city":{"type":"string"}}}},{"name":"search","description":"Web search","input_schema":{"type":"object"}}],"tool_choice":"any"}
    ;
    const tp = parseToolsAnthropic(body);
    try std.testing.expectEqual(@as(u32, 2), tp.tool_count);
    try std.testing.expectEqualStrings("any", tp.tool_choice);
    try std.testing.expectEqualStrings("get_weather", tp.tools[0].?.name);
    try std.testing.expectEqualStrings("Get weather", tp.tools[0].?.description);
    try std.testing.expect(std.mem.find(u8, tp.tools[0].?.parameters_json, "properties") != null);
    try std.testing.expectEqualStrings("search", tp.tools[1].?.name);
}

test "parseToolsAnthropic reads the Responses API parameters spelling" {
    const body =
        \\{"input":"hi","tools":[{"type":"function","name":"get_weather","description":"Get weather","parameters":{"type":"object","properties":{"city":{"type":"string"}}}}]}
    ;
    const tp = parseToolsAnthropic(body);
    try std.testing.expectEqual(@as(u32, 1), tp.tool_count);
    try std.testing.expectEqualStrings("get_weather", tp.tools[0].?.name);
    try std.testing.expectEqualStrings("Get weather", tp.tools[0].?.description);
    try std.testing.expect(std.mem.find(u8, tp.tools[0].?.parameters_json, "properties") != null);
}

test "parseToolsAnthropic absent or malformed" {
    // No tools key
    const none = parseToolsAnthropic("{\"messages\":[]}");
    try std.testing.expectEqual(@as(u32, 0), none.tool_count);
    // Object without input_schema still registers with default empty schema
    const partial = parseToolsAnthropic(
        \\{"tools":[{"name":"ping"}]}
    );
    try std.testing.expectEqual(@as(u32, 1), partial.tool_count);
    try std.testing.expectEqualStrings("{}", partial.tools[0].?.parameters_json);
    // Entry without a name is skipped
    const unnamed = parseToolsAnthropic(
        \\{"tools":[{"description":"no name"},{"name":"ok"}]}
    );
    try std.testing.expectEqual(@as(u32, 1), unnamed.tool_count);
    try std.testing.expectEqualStrings("ok", unnamed.tools[0].?.name);
}

test "fuzz: parseToolsAnthropic" {
    try std.testing.fuzz({}, struct {
        fn slicesLiveIn(tp: ToolParams, body: []const u8) !void {
            try std.testing.expect(tp.tool_count <= max_tools);
            var i: u32 = 0;
            while (i < tp.tool_count) : (i += 1) {
                const t = tp.tools[i] orelse return error.TestUnexpectedResult;
                try std.testing.expect(std.mem.find(u8, body, t.name) != null);
                if (t.description.len > 0)
                    try std.testing.expect(std.mem.find(u8, body, t.description) != null);
                // Default "{}" is a static literal; otherwise it is a body subslice.
                if (!std.mem.eql(u8, t.parameters_json, "{}"))
                    try std.testing.expect(std.mem.find(u8, body, t.parameters_json) != null);
            }
            if (!std.mem.eql(u8, tp.tool_choice, "auto"))
                try std.testing.expect(std.mem.find(u8, body, tp.tool_choice) != null);
        }

        fn f(_: void, smith: *std.testing.Smith) !void {
            var buf: [512]u8 = undefined;
            smith.bytesWithHash(&buf, 0);
            const raw_len = smith.indexWithHash(buf.len + 1, 1);
            const random_tp = parseToolsAnthropic(buf[0..raw_len]);
            try slicesLiveIn(random_tp, buf[0..raw_len]);

            // Structure-aware Anthropic Messages tools array so findObjectStart
            // and input_schema extraction run on nested objects, not only junk.
            var inner: [96]u8 = undefined;
            smith.bytesWithHash(&inner, 2);
            const inner_len = smith.indexWithHash(inner.len + 1, 3);
            for (inner[0..inner_len]) |*b| {
                var c: u8 = 0x20 + (b.* % 0x5f);
                if (c == '"' or c == '\\') c = 'x';
                b.* = c;
            }
            const name = inner[0..@min(inner_len, 24)];
            const desc = inner[0..@min(inner_len, 40)];
            var body: [384]u8 = undefined;
            const n = std.mem.print(&body,
                \\{{"tools":[{{"name":"{s}","description":"{s}","input_schema":{{"type":"object","properties":{{"q":{{"type":"string"}}}}}}}},{{"description":"skip"}},{{"name":"{s}"}}],"tool_choice":"any"}}
            , .{ name, desc, name }) catch return;
            const tp = parseToolsAnthropic(body[0..n.len]);
            try slicesLiveIn(tp, body[0..n.len]);
            if (name.len > 0) {
                try std.testing.expectEqual(@as(u32, 2), tp.tool_count);
                try std.testing.expectEqualStrings(name, tp.tools[0].?.name);
                try std.testing.expectEqualStrings(desc, tp.tools[0].?.description);
                try std.testing.expect(std.mem.find(u8, tp.tools[0].?.parameters_json, "properties") != null);
                try std.testing.expectEqualStrings(name, tp.tools[1].?.name);
                try std.testing.expectEqualStrings("any", tp.tool_choice);
            }
        }
    }.f, .{});
}

test "joinContentParts" {
    const allocator = std.testing.allocator;
    const obj =
        \\{"role":"user","content":[{"type":"text","text":"What is in this image?"},{"type":"image_url","image_url":{"url":"data:image/png;base64,abc"}}]}
    ;
    const joined = (try joinContentParts(allocator, obj)).?;
    defer allocator.free(joined.text);
    try std.testing.expectEqualStrings("What is in this image?", joined.text);
    try std.testing.expect(joined.tool_use_id == null);
}

test "joinContentParts joins every text part in order" {
    const allocator = std.testing.allocator;
    const obj =
        \\{"role":"user","content":[{"type":"text","text":"first"},{"type":"image_url","image_url":{}},{"text":"second","type":"text"}]}
    ;
    const joined = (try joinContentParts(allocator, obj)).?;
    defer allocator.free(joined.text);
    try std.testing.expectEqualStrings("first\nsecond", joined.text);
}

test "joinContentParts image-only returns empty string" {
    const allocator = std.testing.allocator;
    const obj =
        \\{"role":"user","content":[{"type":"image_url","image_url":{"url":"data:image/png;base64,abc"}}]}
    ;
    const joined = (try joinContentParts(allocator, obj)).?;
    defer allocator.free(joined.text);
    try std.testing.expectEqualStrings("", joined.text);
}

test "joinContentParts string content" {
    const allocator = std.testing.allocator;
    const obj =
        \\{"role":"user","content":"hello"}
    ;
    try std.testing.expect((try joinContentParts(allocator, obj)) == null);
}

test "joinContentParts reads an anthropic tool_result" {
    const allocator = std.testing.allocator;
    const obj =
        \\{"role":"user","content":[{"type":"tool_result","tool_use_id":"toolu_1","content":"18 degrees"}]}
    ;
    const joined = (try joinContentParts(allocator, obj)).?;
    defer allocator.free(joined.text);
    try std.testing.expectEqualStrings("18 degrees", joined.text);
    try std.testing.expectEqualStrings("toolu_1", joined.tool_use_id.?);
}

test "extractMessages keeps an anthropic tool result turn" {
    const allocator = std.testing.allocator;
    const json =
        \\{"messages": [
        \\  {"role": "user", "content": "Weather in Paris?"},
        \\  {"role": "assistant", "content": [{"type": "text", "text": "checking"}]},
        \\  {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "toolu_1", "content": "{\"temp\": 18}"}]}
        \\]}
    ;
    const extracted = extractMessages(json, allocator) orelse return error.TestUnexpectedResult;
    defer extracted.deinit(allocator);
    try std.testing.expectEqual(@as(usize, 3), extracted.messages.len);
    try std.testing.expectEqual(Role.tool, extracted.messages[2].role);
    try std.testing.expectEqualStrings("toolu_1", extracted.messages[2].tool_call_id.?);
    try std.testing.expectEqualStrings("{\"temp\": 18}", extracted.messages[2].content);
}

test "extractSystemOwned accepts a string and a block array" {
    const allocator = std.testing.allocator;
    const as_string = try extractSystemOwned(allocator,
        \\{"system": "be brief", "messages": []}
    );
    defer allocator.free(as_string.?);
    try std.testing.expectEqualStrings("be brief", as_string.?);

    const as_array = try extractSystemOwned(allocator,
        \\{"system": [{"type": "text", "text": "be brief"}, {"type": "text", "text": "be kind"}]}
    );
    defer allocator.free(as_array.?);
    try std.testing.expectEqualStrings("be brief\nbe kind", as_array.?);
}

test "extractSystemOwned returns null when absent" {
    const allocator = std.testing.allocator;
    try std.testing.expect((try extractSystemOwned(allocator, "{\"messages\": []}")) == null);
}

test "extractMessages keeps image-only user turns" {
    const allocator = std.testing.allocator;
    const json =
        \\{"messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":"data:image/png;base64,abc"}}]}]}
    ;
    const extracted = extractMessages(json, allocator) orelse return error.TestUnexpectedResult;
    defer extracted.deinit(allocator);
    try std.testing.expectEqual(@as(usize, 1), extracted.messages.len);
    try std.testing.expectEqual(Role.user, extracted.messages[0].role);
    try std.testing.expectEqualStrings("", extracted.messages[0].content);
}

test "parseSampling logit_bias object" {
    var s = SamplingParams{};
    parseSampling(&s,
        \\{"logit_bias": {"123": 5.0, "456": -2.0}, "temperature": 0.5}
    );
    try std.testing.expectEqual(@as(u32, 2), s.logit_bias_count);
    try std.testing.expectEqual(@as(u32, 123), s.logit_bias_ids[0]);
    try std.testing.expectApproxEqAbs(@as(f32, 5.0), s.logit_bias_vals[0], 0.01);
    try std.testing.expectEqual(@as(u32, 456), s.logit_bias_ids[1]);
    try std.testing.expectApproxEqAbs(@as(f32, -2.0), s.logit_bias_vals[1], 0.01);
}

test "parseSampling logit_bias scientific notation" {
    // Digit-only scan used to stop at 'e', turning 1e2 into bias 1.
    var s = SamplingParams{};
    parseSampling(&s,
        \\{"logit_bias": {"7": 1e2, "8": -2.5e-1}}
    );
    try std.testing.expectEqual(@as(u32, 2), s.logit_bias_count);
    try std.testing.expectEqual(@as(u32, 7), s.logit_bias_ids[0]);
    try std.testing.expectApproxEqAbs(@as(f32, 100.0), s.logit_bias_vals[0], 0.01);
    try std.testing.expectEqual(@as(u32, 8), s.logit_bias_ids[1]);
    try std.testing.expectApproxEqAbs(@as(f32, -0.25), s.logit_bias_vals[1], 0.01);
}

test "parseSampling logit_bias rejects non-finite values" {
    // Digit overflow → Inf from parseFloat; must not enter logit_bias_vals.
    const huge = "999999999999999999999999999999999999999999999";
    const body = try std.testing.allocator.print("{{\"logit_bias\": {{\"1\": {s}, \"2\": 1.5}}}}", .{huge});
    defer std.testing.allocator.free(body);
    var s = SamplingParams{};
    parseSampling(&s, body);
    try std.testing.expectEqual(@as(u32, 1), s.logit_bias_count);
    try std.testing.expectEqual(@as(u32, 2), s.logit_bias_ids[0]);
    try std.testing.expectApproxEqAbs(@as(f32, 1.5), s.logit_bias_vals[0], 0.01);
    try std.testing.expect(std.math.isFinite(s.logit_bias_vals[0]));
}

test "parseSampling stream_options object" {
    var s1 = SamplingParams{};
    parseSampling(&s1,
        \\{"stream": true, "stream_options": {"include_usage": false}}
    );
    try std.testing.expect(!s1.stream_include_usage);

    var s2 = SamplingParams{};
    parseSampling(&s2,
        \\{"stream": true, "stream_options": {"include_usage": true}}
    );
    try std.testing.expect(s2.stream_include_usage);

    // Empty stream_options (or object without include_usage): default true
    var s3 = SamplingParams{};
    parseSampling(&s3,
        \\{"stream": true, "stream_options": {}}
    );
    try std.testing.expect(s3.stream_include_usage);

    var s4 = SamplingParams{};
    parseSampling(&s4,
        \\{"stream": true}
    );
    try std.testing.expect(s4.stream_include_usage);
}

test "parseSampling response_format json_schema with nested schema" {
    var s = SamplingParams{};
    parseSampling(&s,
        \\{"response_format": {"type": "json_schema", "json_schema": {"schema": {"type": "object", "properties": {"name": {"type": "string"}}}}}}
    );
    try std.testing.expect(s.json_schema != null);
    try std.testing.expect(std.mem.find(u8, s.json_schema.?, "object") != null);
    try std.testing.expect(!s.json_mode);
}

test "parseSampling json_schema type is not confused by json_object in schema" {
    var s = SamplingParams{};
    parseSampling(&s,
        \\{"response_format": {"type": "json_schema", "json_schema": {"schema": {"type": "object", "description": "json_object"}}}}
    );
    try std.testing.expect(!s.json_mode);
    try std.testing.expect(s.json_schema != null);
}

test "parseSampling json_schema is taken from response_format not a sibling schema" {
    var s = SamplingParams{};
    parseSampling(&s,
        \\{"schema": {"type": "string"}, "response_format": {"type": "json_schema", "json_schema": {"schema": {"type": "object"}}}}
    );
    try std.testing.expect(s.json_schema != null);
    try std.testing.expect(std.mem.find(u8, s.json_schema.?, "object") != null);
    try std.testing.expect(std.mem.find(u8, s.json_schema.?, "string") == null);
}

test "extractLastMessage returns last content" {
    const body =
        \\{"messages":[{"role":"system","content":"You help"},{"role":"user","content":"Hello"}]}
    ;
    const last = extractLastMessage(body);
    try std.testing.expect(last != null);
    try std.testing.expectEqualStrings("Hello", last.?);
}

test "extractLastMessage returns null for empty" {
    try std.testing.expect(extractLastMessage("{}") == null);
    try std.testing.expect(extractLastMessage("") == null);
}

test "urlDecode basic" {
    const allocator = std.testing.allocator;
    const decoded = try urlDecode(allocator, "hello+world%21");
    defer allocator.free(decoded);
    try std.testing.expectEqualStrings("hello world!", decoded);
}

test "urlDecode percent encoding" {
    const allocator = std.testing.allocator;
    const decoded = try urlDecode(allocator, "%48%65%6C%6Co");
    defer allocator.free(decoded);
    try std.testing.expectEqualStrings("Hello", decoded);
}

test "urlDecode strips null bytes" {
    const allocator = std.testing.allocator;
    const decoded = try urlDecode(allocator, "a%00b");
    defer allocator.free(decoded);
    try std.testing.expectEqualStrings("ab", decoded);
}

test "urlDecode replaces malformed multi-byte sequences" {
    const allocator = std.testing.allocator;
    // Bad continuation byte, overlong NUL, truncated 3-byte lead at end.
    const decoded = try urlDecode(allocator, "%C3%28a%C0%80b%E2%82");
    defer allocator.free(decoded);
    try std.testing.expect(std.unicode.utf8ValidateSlice(decoded));
    try std.testing.expectEqualStrings("\xef\xbf\xbd(a\xef\xbf\xbd\xef\xbf\xbdb\xef\xbf\xbd\xef\xbf\xbd", decoded);
}

test "urlDecode decodes a trailing escape at end of input" {
    const allocator = std.testing.allocator;
    // "%41" is the whole input: the last hex pair ends at end of input.
    const decoded = try urlDecode(allocator, "%41");
    defer allocator.free(decoded);
    try std.testing.expectEqualStrings("A", decoded);
    // An incomplete trailing escape stays literal.
    const short = try urlDecode(allocator, "a%4");
    defer allocator.free(short);
    try std.testing.expectEqualStrings("a%4", short);
}

test "urlDecode passthrough" {
    const allocator = std.testing.allocator;
    const decoded = try urlDecode(allocator, "plain");
    defer allocator.free(decoded);
    try std.testing.expectEqualStrings("plain", decoded);
}

test "htmlEscape special chars" {
    const allocator = std.testing.allocator;
    const escaped = try htmlEscape(allocator, "<b>\"hi\"&</b>");
    defer allocator.free(escaped);
    try std.testing.expectEqualStrings("&lt;b&gt;&quot;hi&quot;&amp;&lt;/b&gt;", escaped);
}

test "htmlEscape replaces invalid UTF-8 with U+FFFD" {
    const allocator = std.testing.allocator;
    // Responses declare charset=utf-8, so raw invalid bytes would emit
    // ill-formed HTML. Mirrors the jsonEscape policy above.
    const src = "ok\xff\xc3\x28<";
    const esc = try htmlEscape(allocator, src);
    defer if (esc.ptr != src.ptr) allocator.free(esc);
    try std.testing.expectEqualStrings("ok\xef\xbf\xbd\xef\xbf\xbd(&lt;", esc);
    try std.testing.expect(std.unicode.utf8ValidateSlice(esc));
    // Valid non-ASCII passes through without allocation.
    const cafe = "caf\xc3\xa9 \xf0\x9f\x8c\xb5";
    const cafe_esc = try htmlEscape(allocator, cafe);
    try std.testing.expect(cafe_esc.ptr == cafe.ptr);
}

test "htmlEscape no-op for plain text" {
    const allocator = std.testing.allocator;
    const input = "hello world";
    const escaped = try htmlEscape(allocator, input);
    // No escaping needed, returns input pointer, no allocation
    try std.testing.expect(escaped.ptr == input.ptr);
    try std.testing.expectEqualStrings("hello world", escaped);
}

test "jsonEscapeBounded escapes controls and clips whole steps" {
    var buf: [64]u8 = undefined;
    try std.testing.expectEqualStrings("a\\\"b\\\\c\\nd\\u0001", jsonEscapeBounded("a\"b\\c\nd\x01", &buf));
    try std.testing.expectEqualStrings("ok\xef\xbf\xbd", jsonEscapeBounded("ok\xff", &buf));
    // Cut inside a multi-byte char or an escape: dropped whole.
    var cut: [3]u8 = undefined;
    try std.testing.expectEqualStrings("ab", jsonEscapeBounded("ab\xc3\xa9", &cut));
    var cut_escape: [2]u8 = undefined;
    try std.testing.expectEqualStrings("a", jsonEscapeBounded("a\n", &cut_escape));
}

test "jsonEscapeInto escapes without allocating" {
    var buf: [64]u8 = undefined;
    // Quotes, backslashes, newline, and control chars.
    const out = jsonEscapeInto(&buf, "a\"b\\c\nd\x01").?;
    try std.testing.expectEqualStrings("a\\\"b\\\\c\\nd\\u0001", out);

    // No escaping needed, byte-identical copy.
    const plain = jsonEscapeInto(&buf, "hello").?;
    try std.testing.expectEqualStrings("hello", plain);

    // Output that does not fit must return null, never truncate.
    var small: [4]u8 = undefined;
    try std.testing.expect(jsonEscapeInto(&small, "abcde") == null);
    var tiny: [1]u8 = undefined;
    try std.testing.expect(jsonEscapeInto(&tiny, "\n") == null); // \n → \\n needs 2 bytes
    const fits = jsonEscapeInto(&tiny, "a").?;
    try std.testing.expectEqualStrings("a", fits);
}

test "jsonEscapeInto matches jsonEscape output" {
    const allocator = std.testing.allocator;
    const inputs = [_][]const u8{
        "plain text",
        "with \"quotes\" and \\ backslash",
        "line1\nline2\ttabbed\r",
        "\x00\x01\x1f control",
        "café 世界",
        "\xff\xfe incomplete",
        "",
    };
    for (inputs) |input| {
        const heap_escaped = try jsonEscape(allocator, input);
        defer if (heap_escaped.ptr != input.ptr) allocator.free(heap_escaped);
        var buf: [256]u8 = undefined;
        const into_escaped = jsonEscapeInto(&buf, input).?;
        try std.testing.expectEqualStrings(heap_escaped, into_escaped);
    }
}

test "jsonEscape replaces invalid UTF-8 with U+FFFD" {
    const allocator = std.testing.allocator;
    const input = "ok\xffmore";
    const escaped = try jsonEscape(allocator, input);
    defer allocator.free(escaped);
    try std.testing.expectEqualStrings("ok\xef\xbf\xbdmore", escaped);
    try std.testing.expect(std.unicode.utf8ValidateSlice(escaped));

    // Valid non-ASCII is passed through unchanged (no allocation).
    const cafe = "café";
    const cafe_esc = try jsonEscape(allocator, cafe);
    try std.testing.expect(cafe_esc.ptr == cafe.ptr);
    try std.testing.expectEqualStrings(cafe, cafe_esc);
}

test "extractFormField basic" {
    const result = extractFormField("name=alice&age=30", "name");
    try std.testing.expect(result != null);
    try std.testing.expectEqualStrings("alice", result.?);
}

test "extractFormField missing" {
    try std.testing.expect(extractFormField("name=alice", "age") == null);
}

test "extractFormField empty value" {
    const result = extractFormField("key=&other=1", "key");
    try std.testing.expect(result != null);
    try std.testing.expectEqualStrings("", result.?);
}

test "extractJsonImage OpenAI data URI" {
    const body =
        \\{"messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":"data:image/png;base64,iVBORw0KGgo"}}]}]}
    ;
    const img = extractJsonImage(body) orelse return error.TestUnexpectedResult;
    try std.testing.expectEqualStrings("iVBORw0KGgo", img);
}

test "extractJsonImage no image" {
    const body =
        \\{"messages":[{"role":"user","content":"hello"}]}
    ;
    try std.testing.expect(extractJsonImage(body) == null);
}

test "parseTools multiple tools" {
    const body =
        \\{"tools":[{"type":"function","function":{"name":"add","description":"Add numbers","parameters":{"type":"object"}}},{"type":"function","function":{"name":"sub","description":"Subtract","parameters":{"type":"object"}}}]}
    ;
    const tp = parseTools(body);
    try std.testing.expectEqual(@as(u32, 2), tp.tool_count);
    const t0 = tp.tools[0].?;
    try std.testing.expectEqualStrings("add", t0.name);
    const t1 = tp.tools[1].?;
    try std.testing.expectEqualStrings("sub", t1.name);
    try std.testing.expect(tp.hasTool("add"));
    try std.testing.expect(tp.hasTool("sub"));
    try std.testing.expect(!tp.hasTool("mul"));
    try std.testing.expect(!tp.hasTool(""));
}

test "extractField grammar from API request body" {
    // Reproduce: grammar-constrained generation works from CLI (--grammar-string)
    // but NOT from the HTTP API ("grammar" field in POST /v1/chat/completions).
    // Verify extractField correctly extracts the grammar string value.

    // 1. Simple grammar in a realistic request body
    {
        const body =
            \\{"grammar":"root ::= [0-9]+","messages":[{"role":"user","content":"count"}],"max_tokens":5}
        ;
        const result = extractField(body, "grammar");
        try std.testing.expect(result != null);
        try std.testing.expectEqualStrings("root ::= [0-9]+", result.?);
    }

    // 2. Grammar with escaped quotes (GBNF often contains quoted strings)
    {
        const body =
            \\{"grammar":"root ::= \"hello\" | \"world\"","messages":[]}
        ;
        const result = extractField(body, "grammar");
        try std.testing.expect(result != null);
        // extractField returns raw JSON content, escapes intact
        try std.testing.expectEqualStrings(
            \\root ::= \"hello\" | \"world\"
        , result.?);
    }

    // 3. Grammar field appears AFTER messages (field order shouldn't matter)
    {
        const body =
            \\{"messages":[{"role":"user","content":"hi"}],"grammar":"root ::= [a-z]+"}
        ;
        const result = extractField(body, "grammar");
        try std.testing.expect(result != null);
        try std.testing.expectEqualStrings("root ::= [a-z]+", result.?);
    }

    // 4. No grammar field, should return null
    {
        const body =
            \\{"messages":[{"role":"user","content":"hi"}],"max_tokens":5}
        ;
        try std.testing.expect(extractField(body, "grammar") == null);
    }

    // 5. The word "grammar" appears inside a content value (false match rejection)
    {
        const body =
            \\{"messages":[{"role":"user","content":"use grammar rules"}],"grammar":"root ::= [0-9]+"}
        ;
        const result = extractField(body, "grammar");
        try std.testing.expect(result != null);
        // Must extract the actual field value, not the word inside content
        try std.testing.expectEqualStrings("root ::= [0-9]+", result.?);
    }

    // 6. Grammar with whitespace around colon
    {
        const body =
            \\{"grammar" : "root ::= [0-9]+"}
        ;
        const result = extractField(body, "grammar");
        try std.testing.expect(result != null);
        try std.testing.expectEqualStrings("root ::= [0-9]+", result.?);
    }

    // 7. Verify parseSampling propagates grammar_string
    {
        const body =
            \\{"grammar":"root ::= [0-9]+","temperature":0.5}
        ;
        var sp = SamplingParams{};
        parseSampling(&sp, body);
        try std.testing.expect(sp.grammar_string != null);
        try std.testing.expectEqualStrings("root ::= [0-9]+", sp.grammar_string.?);
    }

    // 8. Complex multi-rule GBNF grammar with newlines (JSON-escaped)
    {
        const body =
            \\{"grammar":"root ::= digit+\ndigit ::= [0-9]"}
        ;
        const result = extractField(body, "grammar");
        try std.testing.expect(result != null);
        try std.testing.expectEqualStrings("root ::= digit+\\ndigit ::= [0-9]", result.?);
    }
}

test "fuzz: all json functions" {
    try std.testing.fuzz({}, struct {
        fn f(_: void, smith: *std.testing.Smith) !void {
            const allocator = std.testing.allocator;

            // Generate random input bytes to use as JSON/form bodies and field names
            var input_buf: [256]u8 = undefined;
            const input_len = smith.valueWithHash(u8, 0) % 200;
            for (input_buf[0..input_len]) |*b| b.* = smith.valueWithHash(u8, 1);
            const input = input_buf[0..input_len];

            var field_buf: [32]u8 = undefined;
            const field_len = smith.valueWithHash(u8, 2) % 20 + 1;
            for (field_buf[0..field_len]) |*b| b.* = smith.valueWithHash(u8, 3);
            const field = field_buf[0..field_len];

            if (input_len == std.math.maxInt(usize)) return;
            // 1. extractBoolField, always returns bool
            _ = extractBoolField(input, field);

            // 2. extractIntField, returns optional usize
            _ = extractIntField(input, field);

            // 3. extractFloatField, returns optional f32; must be finite when present
            if (extractFloatField(input, field)) |v| {
                try std.testing.expect(std.math.isFinite(v));
            }

            // 4. extractField, returns optional slice into input
            if (extractField(input, field)) |s| {
                std.debug.assert(s.len <= input.len);
            }

            // 5. extractObjectField, returns optional slice into input
            if (extractObjectField(input, field)) |s| {
                std.debug.assert(s.len <= input.len);
            }

            // 6. extractLastMessage, returns optional slice into input
            if (extractLastMessage(input)) |s| {
                std.debug.assert(s.len <= input.len);
            }

            // 7. parseSampling, always returns valid SamplingParams
            var sp = SamplingParams{};
            parseSampling(&sp, input);
            std.debug.assert(sp.temperature >= 0 and sp.temperature <= max_temperature);
            std.debug.assert(sp.top_p >= 0 and sp.top_p <= 1.0);
            std.debug.assert(sp.min_p >= 0 and sp.min_p <= 1.0);
            std.debug.assert(sp.frequency_penalty >= -2.0 and sp.frequency_penalty <= 2.0);
            std.debug.assert(sp.presence_penalty >= -2.0 and sp.presence_penalty <= 2.0);
            std.debug.assert(sp.n_stop <= max_stop_sequences);
            std.debug.assert(sp.logit_bias_count <= max_logit_bias);

            // 8. SamplingParams.hasStop / matchesStop
            _ = sp.hasStop();
            _ = sp.matchesStop(input);

            // 9. parseTools, always returns valid ToolParams
            const tp = parseTools(input);
            std.debug.assert(tp.tool_count <= max_tools);

            // 9b. parseToolsAnthropic (flat tools array, untrusted HTTP body)
            const tp_a = parseToolsAnthropic(input);
            std.debug.assert(tp_a.tool_count <= max_tools);

            // 10. extractMessages, may allocate, must clean up
            if (extractMessages(input, allocator)) |em| {
                std.debug.assert(em.messages.len > 0);
                em.deinit(allocator);
            }

            // 11. extractFormField, returns optional slice into input
            if (extractFormField(input, field)) |s| {
                std.debug.assert(s.len <= input.len);
            }

            // 12. extractFormBool, always returns bool
            _ = extractFormBool(std.testing.allocator, input, field);

            // 13. extractFormFloat, returns optional f32; must be finite when present
            if (extractFormFloat(std.testing.allocator, input, field)) |v| {
                try std.testing.expect(std.math.isFinite(v));
            }

            // 14. extractFormInt, returns optional usize
            _ = extractFormInt(std.testing.allocator, input, field);

            // 15. parseFormSampling, always returns valid SamplingParams
            var fs = SamplingParams{};
            parseFormSampling(std.testing.allocator, &fs, input);
            std.debug.assert(fs.temperature >= 0 and fs.temperature <= max_temperature);
            std.debug.assert(fs.top_p >= 0 and fs.top_p <= 1.0);

            // 16. extractFormImage, returns optional slice into input
            if (extractFormImage(input)) |s| {
                std.debug.assert(s.len <= input.len);
            }

            // 17. extractJsonImage, returns optional slice into input
            if (extractJsonImage(input)) |s| {
                std.debug.assert(s.len <= input.len);
            }

            // 17b. hasField / hasJsonImagePart, always return bool
            _ = hasField(input, field);
            _ = hasJsonImagePart(input);

            // 17c. jsonStringEquals gates role/type/tool_choice on raw
            // untrusted slices. It must agree with a plain compare on
            // escape-free input, and a match may only fire when the
            // shared decoder reproduces the wanted token.
            {
                const wants = [_][]const u8{ "text", "user", "assistant", "tool_result", "none" };
                const want = wants[smith.indexWithHash(wants.len, 0x30)];
                const eq = jsonStringEquals(input, want);
                if (std.mem.indexOfScalar(u8, input, '\\') == null) {
                    try std.testing.expectEqual(std.mem.eql(u8, input, want), eq);
                }
                if (eq) {
                    var dec_buf: [256]u8 = undefined;
                    const decoded = json_string.jsonUnescapeInto(&dec_buf, input);
                    try std.testing.expect(decoded != null);
                    try std.testing.expectEqualStrings(want, decoded.?);
                }
            }

            // 17d. formatFiniteF32 only emits valid JSON numbers: the
            // null fallback for Inf/NaN or a too-small buffer (the
            // shortest "{d:.6}" output, "0.000000", needs 8 bytes), else
            // a decimal that re-parses to the input within rounding.
            // Full buffer is 64 bytes: the largest finite f32 needs 47.
            {
                var num_buf: [64]u8 = undefined;
                const v: f32 = @bitCast(smith.valueWithHash(u32, 0x31));
                const small = smith.valueWithHash(u8, 0x32) % 2 == 0;
                const formatted = formatFiniteF32(num_buf[0..if (small) @as(usize, 4) else num_buf.len], v);
                if (!std.math.isFinite(v) or small) {
                    try std.testing.expectEqualStrings("null", formatted);
                } else {
                    const reparsed = std.fmt.parseFloat(f32, formatted) catch return error.TestUnexpectedResult;
                    try std.testing.expectApproxEqAbs(v, reparsed, @abs(v) * 1e-5 + 1e-6);
                }
            }

            // 18. urlDecode, allocates, must free
            const decoded = urlDecode(allocator, input) catch return;
            defer allocator.free(decoded);
            std.debug.assert(decoded.len <= input.len);

            // 19. jsonEscape, may allocate
            const escaped = jsonEscape(allocator, input) catch return;
            if (escaped.ptr != input.ptr) allocator.free(escaped);

            // 20. jsonUnescape, may allocate
            const unescaped = jsonUnescape(allocator, input) catch return;
            if (unescaped.ptr != input.ptr) allocator.free(unescaped);

            // 21. jsonUnescapeOwned, always allocates
            const owned = jsonUnescapeOwned(allocator, input) catch return;
            allocator.free(owned);

            // 22. htmlEscape, may allocate
            const html = htmlEscape(allocator, input) catch return;
            if (html.ptr != input.ptr) allocator.free(html);

            // 23. ExtractedMessages.deinit, tested via extractMessages above

            // 24. extractField finds grammar field
            {
                const body = "{\"grammar\":\"root ::= [0-9]+\",\"messages\":[],\"max_tokens\":5}";
                const result = extractField(body, "grammar");
                try std.testing.expect(result != null);
                try std.testing.expectEqualStrings("root ::= [0-9]+", result.?);
            }

            // 25. Pub types exist and are usable
            comptime {
                _ = ToolDef;
                _ = ToolParams;
                _ = SamplingParams;
                _ = ExtractedMessages;
            }
        }
    }.f, .{});
}

test "thinking budget above u32 range clamps instead of panicking" {
    var sp = SamplingParams{};
    parseSampling(&sp, "{\"thinking_budget_tokens\":99999999999}");
    try std.testing.expectEqual(@as(u32, std.math.maxInt(u32)), sp.thinking_budget_tokens);

    var sp2 = SamplingParams{};
    parseSampling(&sp2, "{\"thinking\":{\"type\":\"enabled\",\"budget_tokens\":4294967296}}");
    try std.testing.expectEqual(@as(u32, std.math.maxInt(u32)), sp2.thinking_budget_tokens);

    var sp3 = SamplingParams{};
    parseSampling(&sp3, "{\"thinking_budget_tokens\":2000}");
    try std.testing.expectEqual(@as(u32, 2000), sp3.thinking_budget_tokens);
}

test "ObjectIterator walks caller-named keys in order" {
    const body =
        \\{"urgent":{"type":"noul"},"tier":{"type":"choice","criteria":{"low":"a","high":"b"}},"n":3}
    ;
    var it = ObjectIterator.init(body);
    const a = it.next() orelse return error.TestUnexpectedResult;
    try std.testing.expectEqualStrings("urgent", a.key);
    try std.testing.expectEqualStrings("{\"type\":\"noul\"}", a.value);

    const b = it.next() orelse return error.TestUnexpectedResult;
    try std.testing.expectEqualStrings("tier", b.key);
    // Nested braces must not end the value early.
    try std.testing.expectEqualStrings(
        "{\"type\":\"choice\",\"criteria\":{\"low\":\"a\",\"high\":\"b\"}}",
        b.value,
    );

    const c = it.next() orelse return error.TestUnexpectedResult;
    try std.testing.expectEqualStrings("n", c.key);
    try std.testing.expectEqualStrings("3", c.value);

    try std.testing.expect(it.next() == null);
}

test "ObjectIterator is not fooled by braces and colons inside strings" {
    const body =
        \\{"a":"}{:,","b":"x"}
    ;
    var it = ObjectIterator.init(body);
    const a = it.next() orelse return error.TestUnexpectedResult;
    try std.testing.expectEqualStrings("a", a.key);
    try std.testing.expectEqualStrings("\"}{:,\"", a.value);
    const b = it.next() orelse return error.TestUnexpectedResult;
    try std.testing.expectEqualStrings("b", b.key);
    try std.testing.expect(it.next() == null);
}

test "ObjectIterator ends rather than loops on truncated input" {
    // An unterminated object must not spin or read past the buffer.
    var truncated = ObjectIterator.init("{\"a\":{\"b\":1");
    try std.testing.expect(truncated.next() == null);
    var no_colon = ObjectIterator.init("{\"a\" 1}");
    try std.testing.expect(no_colon.next() == null);
    var empty = ObjectIterator.init("{}");
    try std.testing.expect(empty.next() == null);
    var nothing = ObjectIterator.init("");
    try std.testing.expect(nothing.next() == null);
}

test "ArrayIterator yields elements in order" {
    var it = ArrayIterator.init("[\"calm\",\"annoyed\",{\"label\":\"angry\"}]");
    try std.testing.expectEqualStrings("\"calm\"", it.next() orelse return error.TestUnexpectedResult);
    try std.testing.expectEqualStrings("\"annoyed\"", it.next() orelse return error.TestUnexpectedResult);
    try std.testing.expectEqualStrings("{\"label\":\"angry\"}", it.next() orelse return error.TestUnexpectedResult);
    try std.testing.expect(it.next() == null);

    var empty = ArrayIterator.init("[]");
    try std.testing.expect(empty.next() == null);
}

test "jsonUnescape reports OOM when the shrink cannot be done in place" {
    // A shrinking realloc that cannot remap allocates a new buffer, and that
    // can fail. Handing back a prefix of the old buffer instead makes the
    // caller free it with the wrong length.
    var failing = std.testing.FailingAllocator.init(std.testing.allocator, .{
        .fail_index = 1,
        .resize_fail_index = 0,
    });
    const allocator = failing.allocator();
    if (jsonUnescape(allocator, "a\\nb")) |out| {
        allocator.free(out);
        return error.TestUnexpectedResult;
    } else |err| try std.testing.expectEqual(error.OutOfMemory, err);
}

test "toolArgsConforming accepts complete arguments of the right types" {
    const schema =
        \\{"type":"object","properties":{"city":{"type":"string"},"units":{"type":"string"},"days":{"type":"integer"}},"required":["city"]}
    ;
    try std.testing.expect(toolArgsConforming("{\"city\":\"Paris\"}", schema));
    try std.testing.expect(toolArgsConforming("{\"city\":\"Paris\",\"days\":3}", schema));
    try std.testing.expect(toolArgsConforming("{\"city\":\"Paris\",\"extra\":true}", schema));
}

test "toolArgsConforming rejects a missing required property and wrong types" {
    const schema =
        \\{"type":"object","properties":{"city":{"type":"string"},"days":{"type":"integer"},"flag":{"type":"boolean"}},"required":["city"]}
    ;
    try std.testing.expect(!toolArgsConforming("{\"days\":3}", schema));
    try std.testing.expect(!toolArgsConforming("{}", schema));
    try std.testing.expect(!toolArgsConforming("{\"city\":42}", schema));
    try std.testing.expect(!toolArgsConforming("{\"city\":\"Paris\",\"days\":\"three\"}", schema));
    try std.testing.expect(!toolArgsConforming("{\"city\":\"Paris\",\"flag\":\"yes\"}", schema));
    try std.testing.expect(toolArgsConforming("{\"city\":\"Paris\",\"flag\":true}", schema));
}

test "toolArgsConforming rejects extras only under additionalProperties false" {
    const closed =
        \\{"type":"object","properties":{"city":{"type":"string"}},"required":["city"],"additionalProperties":false}
    ;
    try std.testing.expect(toolArgsConforming("{\"city\":\"Paris\"}", closed));
    try std.testing.expect(!toolArgsConforming("{\"city\":\"Paris\",\"path\":\"/\"}", closed));
    const open =
        \\{"type":"object","properties":{"city":{"type":"string"}},"required":["city"],"additionalProperties":true}
    ;
    try std.testing.expect(toolArgsConforming("{\"city\":\"Paris\",\"path\":\"/\"}", open));
}

test "toolArgsConforming passes schemas it cannot read" {
    try std.testing.expect(toolArgsConforming("{\"anything\":1}", "{}"));
    try std.testing.expect(toolArgsConforming("{\"anything\":1}", "{\"type\":\"object\"}"));
    try std.testing.expect(toolArgsConforming("", "{}"));
    const exotic =
        \\{"type":"object","properties":{"when":{"type":"date-time"}},"required":["when"]}
    ;
    try std.testing.expect(toolArgsConforming("{\"when\":\"now\"}", exotic));
}

test "toolArgsConforming required name without property still gates" {
    const ghost =
        \\{"type":"object","properties":{"city":{"type":"string"}},"required":["city","zip"]}
    ;
    try std.testing.expect(!toolArgsConforming("{\"city\":\"Paris\"}", ghost));
    try std.testing.expect(toolArgsConforming("{\"city\":\"Paris\",\"zip\":\"75001\"}", ghost));
}

test "toolArgsConforming validates nested objects" {
    const nested =
        \\{"type":"object","properties":{"range":{"type":"object","properties":{"lo":{"type":"number"}},"required":["lo"]}},"required":["range"]}
    ;
    try std.testing.expect(toolArgsConforming("{\"range\":{\"lo\":1}}", nested));
}

test "toolArgsConforming nested object rejects missing and wrong type" {
    const nested =
        \\{"type":"object","properties":{"range":{"type":"object","properties":{"lo":{"type":"number"}},"required":["lo"]}},"required":["range"]}
    ;
    try std.testing.expect(!toolArgsConforming("{\"range\":{}}", nested));
    try std.testing.expect(!toolArgsConforming("{\"range\":{\"lo\":\"low\"}}", nested));
}

test "toolArgsConforming nested object rejects non-object" {
    const nested =
        \\{"type":"object","properties":{"range":{"type":"object","properties":{"lo":{"type":"number"}},"required":["lo"]}},"required":["range"]}
    ;
    try std.testing.expect(!toolArgsConforming("{\"range\":5}", nested));
}

test "toolArgsConforming enforces enum values" {
    const schema =
        \\{"type":"object","properties":{"action":{"type":"string","enum":["read","write"]},"count":{"enum":[1,2]}},"required":["action"]}
    ;
    try std.testing.expect(toolArgsConforming("{\"action\":\"read\"}", schema));
    try std.testing.expect(toolArgsConforming("{\"action\":\"write\",\"count\":2}", schema));
    try std.testing.expect(!toolArgsConforming("{\"action\":\"delete\"}", schema));
    try std.testing.expect(!toolArgsConforming("{\"action\":\"read\",\"count\":3}", schema));
    // A quoted candidate never equals a bare number.
    try std.testing.expect(!toolArgsConforming("{\"action\":\"read\",\"count\":\"1\"}", schema));
}

test "toolArgsConforming enum compares escaped spellings" {
    const schema =
        \\{"type":"object","properties":{"city":{"type":"string","enum":["Paris"]}},"required":["city"]}
    ;
    try std.testing.expect(toolArgsConforming("{\"city\":\"Paris\"}", schema));
    try std.testing.expect(toolArgsConforming("{\"city\":\"Par\\u0069s\"}", schema));
    try std.testing.expect(!toolArgsConforming("{\"city\":\"Par\\\"is\"}", schema));
}

test "toolArgsConforming enforces nested enum values" {
    const nested =
        \\{"type":"object","properties":{"range":{"type":"object","properties":{"unit":{"type":"string","enum":["m","km"]}},"required":["unit"]}},"required":["range"]}
    ;
    try std.testing.expect(toolArgsConforming("{\"range\":{\"unit\":\"km\"}}", nested));
    try std.testing.expect(!toolArgsConforming("{\"range\":{\"unit\":\"mi\"}}", nested));
}
