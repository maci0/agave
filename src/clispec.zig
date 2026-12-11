//! CLI Spec 0.4 document for the agave binary.
//! `schema` and `version` run before a model is loaded.

const std = @import("std");
const display = @import("display.zig");

const Io = std.Io;
const stdout_file = Io.File.stdout();
const stderr_file = Io.File.stderr();

const output_values = [_][]const u8{ "auto", "text", "json" };
const bad_output_msg = "agave: --output requires auto, text, or json";

const Command = struct {
    name: []const u8,
    description: []const u8,
    effects: []const u8,
    /// JSON fields after `effects`, without a leading comma.
    tail: []const u8,
};

const commands = [_]Command{
    .{
        .name = "schema",
        .description = "Print this CLI spec document. Needs no model, no config, and no network.",
        .effects = "read_only",
        .tail = "\"cardinality\":\"single\",\"output_fields\":[{\"name\":\"clispec\",\"type\":\"string\"},{\"name\":\"name\",\"type\":\"string\"},{\"name\":\"version\",\"type\":\"string\"},{\"name\":\"commands\",\"type\":\"array\",\"items\":{\"type\":\"object\"}}]",
    },
    .{
        .name = "version",
        .description = "Print the product version.",
        .effects = "read_only",
        .tail = "\"cardinality\":\"single\",\"output_fields\":[{\"name\":\"version\",\"type\":\"string\"},{\"name\":\"build_mode\",\"type\":\"string\"}]",
    },
    .{
        .name = "pull",
        .description = "Download a model from Hugging Face. A retry is not safe.",
        .effects = "non_idempotent",
        .tail = "\"output_kind\":\"opaque\",\"media_type\":\"text/plain\"",
    },
    .{
        .name = "calibrate",
        .description = "Write TriAttention calibration data for a model. A retry is not safe.",
        .effects = "non_idempotent",
        .tail = "\"output_kind\":\"opaque\",\"media_type\":\"text/plain\"",
    },
    .{
        .name = "update",
        .description = "Replace this binary with a published release. A retry is not safe.",
        .effects = "non_idempotent",
        .tail = "\"output_kind\":\"opaque\",\"media_type\":\"text/plain\"",
    },
    .{
        .name = "run",
        .description = "Generate, serve, print model info, or benchmark. Invoked as agave [options] <model> [prompt], without the word run. A retry is not safe.",
        .effects = "non_idempotent",
        .tail = "\"cardinality\":\"single\",\"output_fields\":[{\"name\":\"model\",\"type\":\"string\"},{\"name\":\"arch\",\"type\":\"string\"},{\"name\":\"quant\",\"type\":\"string\"},{\"name\":\"backend\",\"type\":\"string\"},{\"name\":\"version\",\"type\":\"string\"},{\"name\":\"output\",\"type\":\"string\"},{\"name\":\"build_mode\",\"type\":\"string\"},{\"name\":\"tokens\",\"type\":\"integer\"},{\"name\":\"tok_per_sec\",\"type\":\"number\"},{\"name\":\"prefill_tokens\",\"type\":\"integer\"},{\"name\":\"prefill_ms\",\"type\":\"integer\"},{\"name\":\"prefill_tok_per_sec\",\"type\":\"number\"},{\"name\":\"gen_ms\",\"type\":\"integer\"}]",
    },
};

fn writeStdout(text: []const u8) void {
    _ = std.posix.system.write(stdout_file.handle, text.ptr, text.len);
}

fn writeStderr(text: []const u8) void {
    _ = std.posix.system.write(stderr_file.handle, text.ptr, text.len);
}

fn parseMode(value: []const u8) ?[]const u8 {
    for (output_values) |allowed| {
        if (std.mem.eql(u8, value, allowed)) return allowed;
    }
    return null;
}

fn isColorValue(value: []const u8) bool {
    return std.mem.eql(u8, value, "auto") or std.mem.eql(u8, value, "always") or std.mem.eql(u8, value, "never");
}

const Scan = struct {
    word: ?[]const u8 = null,
    bad: ?[]const u8 = null,
};

/// Global flags main.zig accepts before a subcommand word. `--color` is an
/// option (its value is the next argv token, e.g. `never`, which must not be
/// mistaken for the command); the rest are boolean flags. Short forms that
/// are clusters of flag letters (`-q`, `-qv`) are handled by the caller scan:
/// any single-dash token whose letters are all known flag shorts is skipped
/// whole. Unknown flags are not skipped: they fall through as the word so
/// the run path rejects them as before.
fn isGlobalFlag(arg: []const u8) bool {
    return std.mem.eql(u8, arg, "--json") or
        std.mem.eql(u8, arg, "--no-color") or
        std.mem.eql(u8, arg, "--quiet") or
        std.mem.eql(u8, arg, "--verbose") or
        std.mem.eql(u8, arg, "--debug") or
        std.mem.eql(u8, arg, "--color") or
        std.mem.startsWith(u8, arg, "--color=");
}

fn isGlobalShortCluster(arg: []const u8) bool {
    // `-q`, `-V`, `-d` clusters only. Clusters carrying `h` (help) or `v`
    // (version) stay the scan word, like `--help`/`--version`: skipping them
    // let the subcommand dispatch swallow `-h pull` (missing repo) and run
    // `-h update`, where the long forms print global help/version. Option
    // shorts (-o, -n, -t, ...) are not clusters to skip here: -o is handled
    // by the output scan below, others carry a value the main parser owns.
    if (arg.len < 2 or arg[0] != '-' or arg[1] == '-') return false;
    for (arg[1..]) |c| {
        switch (c) {
            'q', 'V', 'd' => {},
            else => return false,
        }
    }
    return true;
}

fn scan(args: std.process.Args) Scan {
    var iter = args.iterate();
    _ = iter.next();
    var out = Scan{};
    while (iter.next()) |arg| {
        if (std.mem.eql(u8, arg, "--")) return out;
        if (std.mem.eql(u8, arg, "--color")) {
            // Consume the value (or run out of argv): it is not the command.
            _ = iter.next();
            continue;
        }
        if (isGlobalFlag(arg) or isGlobalShortCluster(arg)) continue;
        const value: ?[]const u8 = if (std.mem.eql(u8, arg, "-o") or std.mem.eql(u8, arg, "--output"))
            iter.next()
        else if (std.mem.startsWith(u8, arg, "--output="))
            arg["--output=".len..]
        else if (arg.len > 2 and arg[0] == '-' and arg[1] == 'o') blk: {
            const rest = arg[2..];
            break :blk if (rest.len > 0 and rest[0] == '=') rest[1..] else rest;
        } else null;
        if (value != null or std.mem.eql(u8, arg, "-o") or std.mem.eql(u8, arg, "--output") or std.mem.startsWith(u8, arg, "--output=") or (arg.len > 2 and arg[0] == '-' and arg[1] == 'o')) {
            const got = value orelse {
                out.bad = bad_output_msg;
                return out;
            };
            if (parseMode(got) == null) {
                out.bad = bad_output_msg;
                return out;
            }
            continue;
        }
        out.word = arg;
        return out;
    }
    return out;
}

/// The error message for a missing or invalid `-o`/`--output` value, or null when the value is valid or absent.
pub fn badOutput(args: std.process.Args) ?[]const u8 {
    return scan(args).bad;
}

/// First non-flag argument before `--`, skipping output flags, their values,
/// and the global flags main.zig accepts before a subcommand.
pub fn commandWord(args: std.process.Args) ?[]const u8 {
    return scan(args).word;
}

/// True when a `--color` value token and `--no-color` both appear before the
/// command word, or anywhere after `version`. `--color` and `--no-color` are
/// a conflicting pair on the run path; subcommand dispatch must reject them
/// too instead of silently dropping one.
pub fn hasColorConflict(args: std.process.Args) bool {
    var iter = args.iterate();
    _ = iter.next();
    var seen_no_color = false;
    var seen_color = false;
    var seen_version = false;
    while (iter.next()) |arg| {
        if (std.mem.eql(u8, arg, "--")) break;
        if (std.mem.eql(u8, arg, "version")) seen_version = true;
        if (std.mem.eql(u8, arg, "--no-color")) seen_no_color = true;
        if (std.mem.eql(u8, arg, "--color")) {
            seen_color = true;
            _ = iter.next();
            continue;
        }
        if (std.mem.startsWith(u8, arg, "--color=")) seen_color = true;
        if (seen_version) continue;
        if (std.mem.eql(u8, arg, "-o") or std.mem.eql(u8, arg, "--output")) {
            _ = iter.next();
            continue;
        }
        if (arg.len > 0 and arg[0] != '-') break;
    }
    return seen_color and seen_no_color;
}

/// True when `--json` or `--output json` precedes the command. An explicit
/// `--output` wins over `--json` regardless of order, matching
/// `outputSelectsJson` on the run path: `--output text --json` is text.
pub fn wantsJson(args: std.process.Args) bool {
    var iter = args.iterate();
    _ = iter.next();
    var json = false;
    var seen_output = false;
    var bad_output = false;
    var word: ?[]const u8 = null;
    while (iter.next()) |arg| {
        if (std.mem.eql(u8, arg, "--")) break;
        if (std.mem.eql(u8, arg, "--json")) {
            if (!seen_output and !bad_output) json = true;
            continue;
        }
        const short_o = arg.len > 2 and arg[0] == '-' and arg[1] == 'o';
        const is_output = std.mem.eql(u8, arg, "-o") or std.mem.eql(u8, arg, "--output") or std.mem.startsWith(u8, arg, "--output=") or short_o;
        if (is_output) {
            const value: ?[]const u8 = if (std.mem.eql(u8, arg, "-o") or std.mem.eql(u8, arg, "--output"))
                iter.next()
            else if (std.mem.startsWith(u8, arg, "--output="))
                arg["--output=".len..]
            else blk: {
                const rest = arg[2..];
                break :blk if (rest.len > 0 and rest[0] == '=') rest[1..] else rest;
            };
            // `agave calibrate --output` is the .cal path, not the format.
            if (word != null and std.mem.eql(u8, word.?, "calibrate")) continue;
            seen_output = true;
            if (value) |got| {
                if (parseMode(got)) |mode| {
                    json = std.mem.eql(u8, mode, "json");
                } else {
                    // A bad --output is a usage error before format
                    // selection settles: `--output=bogus --json` must not
                    // acquire a JSON error line from the trailing --json.
                    bad_output = true;
                    json = false;
                }
            } else {
                bad_output = true;
                json = false;
            }
            continue;
        }
        if (word == null and arg.len > 0 and arg[0] != '-') word = arg;
    }
    return json;
}

/// Writes `{"error":{"kind","message"}}` to stderr when JSON output is selected; does nothing otherwise. `message` must not need JSON escaping.
pub fn writeError(args: std.process.Args, kind: []const u8, message: []const u8) void {
    if (!wantsJson(args)) return;
    var buf: [192]u8 = undefined;
    const line = std.mem.print(&buf, "{{\"error\":{{\"kind\":\"{s}\",\"message\":\"{s}\"}}}}\n", .{ kind, message }) catch return;
    writeStderr(line);
}

/// Whether a `--color`/`--no-color` token in `args` suppresses the version
/// cactus: `--color never` and `--no-color` anywhere, plus `--color` with a
/// missing value. `--color always` forces it. Mirrors the run-path
/// `--version` decorate logic in main.zig so `agave --color=never version`
/// and `agave --color=never --version` print the same line; values are
/// validated by the caller, never echoed here.
fn versionDecorateFromArgs(args: std.process.Args) ?bool {
    var iter = args.iterate();
    _ = iter.next();
    var decorate: ?bool = null;
    while (iter.next()) |arg| {
        if (std.mem.eql(u8, arg, "--")) break;
        if (std.mem.eql(u8, arg, "--no-color")) {
            decorate = false;
        } else if (std.mem.eql(u8, arg, "--color")) {
            const val = iter.next() orelse break;
            if (std.mem.eql(u8, val, "never")) decorate = false else if (std.mem.eql(u8, val, "always")) decorate = true;
        } else if (std.mem.startsWith(u8, arg, "--color=")) {
            const val = arg["--color=".len..];
            if (std.mem.eql(u8, val, "never")) decorate = false else if (std.mem.eql(u8, val, "always")) decorate = true;
        }
    }
    return decorate;
}

/// Prints the version as JSON or text, following the selected output mode.
/// The JSON form carries `build_mode` beside the version so a recorded
/// version line names its compile mode, matching the text form.
pub fn printVersionCommand(args: std.process.Args) void {
    if (wantsJson(args)) {
        var buf: [128]u8 = undefined;
        const line = std.mem.print(&buf, "{{\"version\":\"{s}\",\"build_mode\":\"{s}\"}}\n", .{ display.version, display.build_mode }) catch return;
        writeStdout(line);
        return;
    }
    if (versionDecorateFromArgs(args)) |decorate| {
        display.printVersionWith(decorate);
    } else {
        display.printVersion();
    }
}

/// Entry point for `agave version`: like the sibling subcommands, trailing
/// arguments are a usage error (exit 2), not silently ignored. Output flags
/// (`--json`, `-o`/`--output` with a valid mode) and `--help`/`-h` may
/// follow the command word; anything else is rejected. Returns 0 after
/// printing the version, 2 on a bad trailing argument.
pub fn versionMain(args: std.process.Args) u8 {
    var iter = args.iterate();
    _ = iter.next();
    var seen_word = false;
    while (iter.next()) |arg| {
        if (!seen_word) {
            if (std.mem.eql(u8, arg, "--json")) continue;
            if (std.mem.eql(u8, arg, "-o") or std.mem.eql(u8, arg, "--output")) {
                _ = iter.next();
                continue;
            }
            if (std.mem.startsWith(u8, arg, "--output=")) continue;
            if (arg.len > 2 and arg[0] == '-' and arg[1] == 'o') continue;
            if (std.mem.eql(u8, arg, "--")) break;
            seen_word = true;
            continue;
        }
        if (std.mem.eql(u8, arg, "--")) {
            if (iter.next()) |extra| {
                writeStderr("Error: unexpected argument '");
                writeStderr(extra);
                writeStderr("'\nRun 'agave help version' for more information.\n");
                return 2;
            }
            break;
        }
        if (std.mem.eql(u8, arg, "--help") or std.mem.eql(u8, arg, "-h") or std.mem.eql(u8, arg, "help")) {
            printVersionUsage();
            return 0;
        }
        if (std.mem.eql(u8, arg, "--json") or std.mem.eql(u8, arg, "-v") or std.mem.eql(u8, arg, "--version")) continue;
        if (std.mem.eql(u8, arg, "-o") or std.mem.eql(u8, arg, "--output")) {
            const got = iter.next() orelse {
                writeStderr(bad_output_msg ++ "\nRun 'agave --help' for more information.\n");
                return 2;
            };
            if (parseMode(got) == null) {
                writeStderr(bad_output_msg ++ "\nRun 'agave --help' for more information.\n");
                return 2;
            }
            continue;
        }
        if (std.mem.startsWith(u8, arg, "--output=")) {
            if (parseMode(arg["--output=".len..]) == null) {
                writeStderr(bad_output_msg ++ "\nRun 'agave --help' for more information.\n");
                return 2;
            }
            continue;
        }
        if (arg.len > 2 and arg[0] == '-' and arg[1] == 'o') {
            const rest = arg[2..];
            const got = if (rest.len > 0 and rest[0] == '=') rest[1..] else rest;
            if (parseMode(got) == null) {
                writeStderr(bad_output_msg ++ "\nRun 'agave --help' for more information.\n");
                return 2;
            }
            continue;
        }
        if (arg.len > 0 and arg[0] == '-') {
            writeStderr("Error: unknown option '");
            writeStderr(arg);
            writeStderr("'\nRun 'agave help version' for more information.\n");
            return 2;
        }
        writeStderr("Error: unexpected argument '");
        writeStderr(arg);
        writeStderr("'\nRun 'agave help version' for more information.\n");
        return 2;
    }
    printVersionCommand(args);
    return 0;
}

fn matches(name: []const u8, path: []const []const u8) bool {
    if (path.len == 0) return true;
    var rest = name;
    for (path, 0..) |seg, index| {
        if (!std.mem.startsWith(u8, rest, seg)) return false;
        rest = rest[seg.len..];
        if (index + 1 == path.len) return rest.len == 0 or rest[0] == ' ';
        if (rest.len == 0 or rest[0] != ' ') return false;
        rest = rest[1..];
    }
    return true;
}

fn append(buf: []u8, used: *usize, text: []const u8) !void {
    if (used.* + text.len > buf.len) return error.NoSpace;
    @memcpy(buf[used.*..][0..text.len], text);
    used.* += text.len;
}

/// Writes the CLI Spec 0.4 document into `buf`, limited to commands under `path` (all when empty). Errors with Unknown when no command matches and NoSpace when `buf` is too small.
pub fn renderSchema(buf: []u8, version: []const u8, path: []const []const u8) ![]const u8 {
    var matched: usize = 0;
    for (commands) |cmd| {
        if (matches(cmd.name, path)) matched += 1;
    }
    if (matched == 0) return error.Unknown;

    var used: usize = 0;
    try append(buf, &used, "{\"clispec\":\"0.4\",\"name\":\"agave\",\"version\":\"");
    try append(buf, &used, version);
    try append(buf, &used, "\",\"description\":\"Zig LLM inference engine.\",\"output\":{\"tty\":\"text\",\"piped\":\"text\"},\"global_args\":[{\"name\":\"--output\",\"short\":\"-o\",\"type\":\"string\",\"enum\":[\"auto\",\"text\",\"json\"],\"default\":\"auto\",\"description\":\"Before the command. auto stays text when piped.\"},{\"name\":\"--json\",\"type\":\"boolean\",\"description\":\"Same as --output json.\"}],\"commands\":[");
    var wrote: usize = 0;
    for (commands) |cmd| {
        if (!matches(cmd.name, path)) continue;
        if (wrote != 0) try append(buf, &used, ",");
        try append(buf, &used, "{\"name\":\"");
        try append(buf, &used, cmd.name);
        try append(buf, &used, "\",\"description\":\"");
        try append(buf, &used, cmd.description);
        try append(buf, &used, "\",\"effects\":\"");
        try append(buf, &used, cmd.effects);
        try append(buf, &used, "\",");
        try append(buf, &used, cmd.tail);
        try append(buf, &used, "}");
        wrote += 1;
    }
    try append(buf, &used, "],\"errors\":[{\"kind\":\"usage\",\"exit_code\":2,\"retryable\":false,\"description\":\"Unknown command, flag, or a rejected flag value.\"},{\"kind\":\"failure\",\"exit_code\":1,\"retryable\":false,\"description\":\"The command was valid and did not finish.\"}]}");
    try append(buf, &used, "\n");
    return buf[0..used];
}

fn schemaPath(args: std.process.Args, storage: [][]const u8) ![]const []const u8 {
    var iter = args.iterate();
    _ = iter.next();
    var seen_schema = false;
    var count: usize = 0;
    while (iter.next()) |arg| {
        if (!seen_schema) {
            if (std.mem.eql(u8, arg, "schema")) seen_schema = true;
            continue;
        }
        if (std.mem.eql(u8, arg, "--help") or std.mem.eql(u8, arg, "-h") or std.mem.eql(u8, arg, "help")) {
            // `schema --help extra` must not print help to stdout and exit
            // 0 with a trailing bad argument silently dropped, matching
            // `version --help extra` and `help pull extra` (exit 2).
            if (iter.next()) |_| return error.BadFlag;
            return error.Help;
        }
        if (std.mem.eql(u8, arg, "--json") or std.mem.eql(u8, arg, "--no-color") or std.mem.eql(u8, arg, "--color") or std.mem.startsWith(u8, arg, "--color=") or std.mem.eql(u8, arg, "-o") or std.mem.eql(u8, arg, "--output") or std.mem.startsWith(u8, arg, "--output=") or (arg.len > 2 and arg[0] == '-' and arg[1] == 'o')) {
            // Output flags after the schema word select the same format
            // as before it (`version -o json`), and the document is
            // always JSON either way. Consume and validate the value.
            if (std.mem.eql(u8, arg, "--color")) {
                const got = iter.next() orelse return error.BadFlag;
                if (!isColorValue(got)) return error.BadFlag;
            } else if (std.mem.startsWith(u8, arg, "--color=")) {
                if (!isColorValue(arg["--color=".len..])) return error.BadFlag;
            } else if (std.mem.eql(u8, arg, "-o") or std.mem.eql(u8, arg, "--output")) {
                const got = iter.next() orelse return error.BadFlag;
                if (parseMode(got) == null) return error.BadFlag;
            } else if (std.mem.startsWith(u8, arg, "--output=")) {
                if (parseMode(arg["--output=".len..]) == null) return error.BadFlag;
            } else if (arg.len > 2 and arg[0] == '-' and arg[1] == 'o') {
                const rest = arg[2..];
                const got = if (rest.len > 0 and rest[0] == '=') rest[1..] else rest;
                if (parseMode(got) == null) return error.BadFlag;
            }
            continue;
        }
        if (std.mem.eql(u8, arg, "--")) continue;
        if (arg.len > 0 and arg[0] == '-') return error.BadFlag;
        if (count >= storage.len) return error.BadFlag;
        storage[count] = arg;
        count += 1;
    }
    return storage[0..count];
}

/// Entry point for `agave schema [command]`. Prints the schema to stdout and returns the exit code: 0, 1 when it does not fit, 2 on a bad flag or unknown path.
pub fn schemaMain(args: std.process.Args) u8 {
    var storage: [8][]const u8 = undefined;
    const path = schemaPath(args, &storage) catch |err| switch (err) {
        error.Help => {
            printSchemaUsage();
            return 0;
        },
        error.BadFlag => {
            writeStderr("Error: unknown option for 'agave schema'\n");
            writeStderr("Usage: agave schema [command]\n");
            writeStderr("Run 'agave schema --help' for more information.\n");
            return 2;
        },
    };
    var buf: [8192]u8 = undefined;
    const doc = renderSchema(&buf, display.version, path) catch |err| switch (err) {
        error.Unknown => {
            writeStderr("Error: unknown command path '");
            for (path, 0..) |seg, idx| {
                if (idx > 0) writeStderr(" ");
                writeStderr(seg);
            }
            writeStderr("'\n");
            writeStderr("Run 'agave schema --help' for more information.\n");
            return 2;
        },
        error.NoSpace => {
            writeStderr("Error: schema document does not fit\n");
            return 1;
        },
    };
    writeStdout(doc);
    return 0;
}

/// Prints `agave help schema` / `agave schema --help` to stdout.
pub fn printSchemaUsage() void {
    writeStdout(
        \\Usage: agave schema [command]
        \\
        \\Print the CLI Spec 0.4 document as JSON. Needs no model, no config,
        \\and no network. With a command name, print only that command.
        \\
        \\EXAMPLES:
        \\  agave schema
        \\  agave schema pull
        \\
    );
}

/// Prints `agave help version` to stdout.
pub fn printVersionUsage() void {
    writeStdout(
        \\Usage: agave version
        \\
        \\Print the product version and exit. With --json or -o json before
        \\the command, print a JSON object instead.
        \\
        \\EXAMPLES:
        \\  agave version
        \\  agave --json version
        \\
    );
}

/// Skip argv[0] and every token up to and including `word`.
pub fn skipThrough(iter: *std.process.Args.Iterator, word: []const u8) void {
    _ = iter.skip();
    while (iter.next()) |arg| {
        if (std.mem.eql(u8, arg, word)) return;
    }
}

test "schema document is clispec 0.4" {
    var buf: [8192]u8 = undefined;
    const doc = try renderSchema(&buf, "0.13.0", &.{});
    try std.testing.expect(std.mem.startsWith(u8, doc, "{\"clispec\":\"0.4\""));
    try std.testing.expect(std.mem.find(u8, doc, "\"name\":\"agave\"") != null);
    try std.testing.expect(std.mem.find(u8, doc, "\"version\":\"0.13.0\"") != null);
    try std.testing.expect(std.mem.find(u8, doc, "\"piped\":\"text\"") != null);
    try std.testing.expect(std.mem.find(u8, doc, "\"name\":\"--output\"") != null);
    try std.testing.expect(std.mem.find(u8, doc, "\"kind\":\"usage\"") != null);
    try std.testing.expect(std.mem.find(u8, doc, "\"name\":\"version\"") != null);
    try std.testing.expect(std.mem.endsWith(u8, doc, "\n"));

    const filtered = try renderSchema(&buf, "0.13.0", &.{"pull"});
    try std.testing.expect(std.mem.find(u8, filtered, "\"name\":\"pull\"") != null);
    try std.testing.expect(std.mem.find(u8, filtered, "\"name\":\"version\"") == null);
    try std.testing.expectError(error.Unknown, renderSchema(&buf, "0.13.0", &.{"nope"}));
}

test "schemaPath validates --color values after the schema word" {
    // `--color bogus schema` and `version --color=bogus` are usage errors;
    // `schema --color bogus` / `--color=bogus` must match (exit 2 path),
    // not silently print the document with exit 0.
    var storage: [8][]const u8 = undefined;
    {
        const argv = [_][*:0]const u8{ "agave", "schema", "--color", "bogus" };
        try std.testing.expectError(error.BadFlag, schemaPath(.{ .vector = &argv }, &storage));
    }
    {
        const argv = [_][*:0]const u8{ "agave", "schema", "--color=bogus" };
        try std.testing.expectError(error.BadFlag, schemaPath(.{ .vector = &argv }, &storage));
    }
    {
        const argv = [_][*:0]const u8{ "agave", "schema", "--color=" };
        try std.testing.expectError(error.BadFlag, schemaPath(.{ .vector = &argv }, &storage));
    }
    {
        const argv = [_][*:0]const u8{ "agave", "schema", "--color", "never" };
        const path = try schemaPath(.{ .vector = &argv }, &storage);
        try std.testing.expectEqual(@as(usize, 0), path.len);
    }
    {
        const argv = [_][*:0]const u8{ "agave", "schema", "--color=never", "pull" };
        const path = try schemaPath(.{ .vector = &argv }, &storage);
        try std.testing.expectEqual(@as(usize, 1), path.len);
        try std.testing.expectEqualStrings("pull", path[0]);
    }
    {
        const argv = [_][*:0]const u8{ "agave", "schema", "--color", "always", "pull" };
        const path = try schemaPath(.{ .vector = &argv }, &storage);
        try std.testing.expectEqual(@as(usize, 1), path.len);
        try std.testing.expectEqualStrings("pull", path[0]);
    }
}

test "commandWord skips global flags before the subcommand" {
    // Global flags that main.zig accepts before a subcommand must not be
    // mistaken for the command word (or for a model path). `--color never`
    // carries a value that is itself a bare word; skipping only the flag
    // token would report "never" as the command.
    // Note: Args.Vector slices must be exact-length (no sentinel padding):
    // a trailing "" token is itself a word the scan returns.
    const cases = [_]struct { argv: []const [*:0]const u8, want: ?[]const u8 }{
        .{ .argv = &.{ "agave", "--color", "never", "version" }, .want = "version" },
        .{ .argv = &.{ "agave", "--color=never", "version" }, .want = "version" },
        .{ .argv = &.{ "agave", "--no-color", "schema" }, .want = "schema" },
        .{ .argv = &.{ "agave", "--quiet", "version" }, .want = "version" },
        .{ .argv = &.{ "agave", "-q", "version" }, .want = "version" },
        .{ .argv = &.{ "agave", "--color", "never", "--json", "version" }, .want = "version" },
        .{ .argv = &.{ "agave", "--json", "--color", "never", "schema" }, .want = "schema" },
        .{ .argv = &.{ "agave", "--quiet", "--no-color", "pull" }, .want = "pull" },
        .{ .argv = &.{ "agave", "--verbose", "version" }, .want = "version" },
        .{ .argv = &.{ "agave", "--debug", "version" }, .want = "version" },
    };
    for (cases) |c| {
        const args = std.process.Args{ .vector = c.argv };
        const got = commandWord(args);
        try std.testing.expect(got != null);
        try std.testing.expectEqualStrings(c.want.?, got.?);
    }
    // `--` still stops the scan: nothing after it is a command word.
    const after_dd = [_][*:0]const u8{ "agave", "--color", "never", "--", "version" };
    try std.testing.expect(commandWord(.{ .vector = &after_dd }) == null);
    // A missing --color value yields no later word to mistake for one.
    const missing = [_][*:0]const u8{ "agave", "--color" };
    try std.testing.expect(commandWord(.{ .vector = &missing }) == null);
}

test "fuzz: clispec output scan and schema path" {
    try std.testing.fuzz({}, struct {
        fn f(_: void, smith: *std.testing.Smith) !void {
            // Splice fuzzed bytes into a plausible argv so the output-mode
            // parser reaches value validation, not just the token boundary.
            const vocab = [_][]const u8{
                "agave",         "--output",       "--output=json", "--output=text",
                "--output=auto", "--output=bogus", "--json",        "-o",
                "json",          "text",           "auto",          "schema",
                "pull",          "calibrate",      "--",            "-ojson",
                "-o",            "--help",         "-h",            "help",
                "",
            };
            var arg_storage: [6][16:0]u8 = undefined;
            var argv: [6][*:0]const u8 = undefined;
            var storage: [6][]const u8 = undefined;
            const n_args = smith.indexWithHash(6, 0) + 1;
            for (0..n_args) |i| {
                // Half the slots are exact vocabulary tokens (structure-aware
                // seeds), half are raw fuzz bytes (hostile boundaries).
                switch (smith.boolWeightedWithHash(1, 1, 1)) {
                    true => {
                        const tok = vocab[smith.indexWithHash(vocab.len, @truncate(i + 1))];
                        storage[i] = tok;
                        // Copy into sentinel storage so argv entries are null-terminated.
                        const copy_len = @min(tok.len, arg_storage[i].len);
                        @memcpy(arg_storage[i][0..copy_len], tok[0..copy_len]);
                        arg_storage[i][copy_len] = 0;
                        argv[i] = &arg_storage[i];
                    },
                    false => {
                        var raw: [16]u8 = undefined;
                        smith.bytesWithHash(&raw, @truncate(i + 2));
                        const len = smith.indexWithHash(raw.len + 1, @truncate(i + 3));
                        storage[i] = raw[0..len];
                        const copy_len = @min(len, arg_storage[i].len);
                        @memcpy(arg_storage[i][0..copy_len], raw[0..copy_len]);
                        arg_storage[i][copy_len] = 0;
                        argv[i] = &arg_storage[i];
                    },
                }
            }
            const args = std.process.Args{ .vector = argv[0..n_args] };

            // scan-derived results must agree across the two readers: a bad
            // --output is bad for both, and wantsJson is false when badOutput
            // reports (scan stops at the first bad value).
            const bad = badOutput(args);
            const json = wantsJson(args);
            if (bad != null) {
                try std.testing.expect(!json);
                try std.testing.expectEqualStrings(bad_output_msg, bad.?);
            }
            // commandWord, when present, is an exact argv token.
            if (commandWord(args)) |word| {
                var found = false;
                for (storage[0..n_args]) |tok| {
                    if (std.mem.eql(u8, tok, word)) {
                        found = true;
                        break;
                    }
                }
                try std.testing.expect(found);
            }
            // schemaPath: any returned path element is a post-`schema` token
            // that is not a flag and not a help word.
            var path_storage: [8][]const u8 = undefined;
            if (schemaPath(args, &path_storage)) |path| {
                for (path) |seg| {
                    try std.testing.expect(seg.len == 0 or seg[0] != '-');
                    try std.testing.expect(!std.mem.eql(u8, seg, "--help"));
                    try std.testing.expect(!std.mem.eql(u8, seg, "-h"));
                    try std.testing.expect(!std.mem.eql(u8, seg, "help"));
                }
                // renderSchema over a fuzz-derived path: success implies the
                // path matched a real command, so the doc must carry it.
                var buf: [8192]u8 = undefined;
                if (renderSchema(&buf, "0.0.0", path)) |doc| {
                    try std.testing.expect(std.mem.startsWith(u8, doc, "{\"clispec\":\"0.4\""));
                    try std.testing.expect(std.mem.endsWith(u8, doc, "\n"));
                } else |_| {}
            } else |_| {}
        }
    }.f, .{});
}
