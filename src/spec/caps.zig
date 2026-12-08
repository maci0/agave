//! Speculative-mode provider requirements (spatial composability).
//!
//! Each `--spec-mode` declares the providers it needs. Activation is a table
//! lookup: a missing provider stays unsatisfied with a named wait instead of
//! crashing later in `forward_tree` / `mtpForward`.
//!
//! Self-draft modes (ddtree/standard/self/ngram/...) are always satisfiable.
//! Modes that need a separate GGUF or in-weight heads wait for that provider.

const std = @import("std");

/// Speculative decoding strategy. CLI aliases (`medusa` → `mtp`) normalize
/// at parse time so call sites never branch on synonym variants.
pub const SpecMode = enum {
    none,
    standard,
    ddtree,
    self_spec,
    ngram,
    suffix,
    mtp,
    eagle,
    eagle3,
    mlp,
    lookahead,
    pflash,
    dspark,
    dflash2,
};

/// A runtime capability a spec mode may require.
pub const Provider = enum {
    /// Separate `--draft-model` GGUF (not the target).
    draft,
    /// Separate `--pflash-scorer` model (scoring-only provider for pflash).
    scorer,
    /// Target model `getMtpDepth() > 0`.
    mtp,
};

/// What the process currently provides.
pub const Caps = struct {
    draft: bool = false,
    scorer: bool = false,
    mtp: bool = false,

    /// Whether the process currently provides `p`.
    pub fn has(self: Caps, p: Provider) bool {
        return switch (p) {
            .draft => self.draft,
            .scorer => self.scorer,
            .mtp => self.mtp,
        };
    }
};

/// Providers accepted to activate `mode`: any one satisfies the mode.
/// Empty slice: always active.
pub fn required(mode: SpecMode) []const Provider {
    return switch (mode) {
        .none, .standard, .ddtree, .self_spec, .ngram, .suffix, .lookahead, .dspark => &.{},
        .pflash => &.{ .draft, .scorer },
        .eagle, .eagle3, .mlp, .dflash2 => &.{.draft},
        .mtp => &.{.mtp},
    };
}

/// First missing provider for `mode`, or null if Caps satisfy it.
/// A mode listing several acceptable providers is satisfied by any one
/// of them; the first is reported when none is present.
pub fn unsatisfied(mode: SpecMode, have: Caps) ?Provider {
    const req = required(mode);
    if (req.len == 0) return null;
    for (req) |p| {
        if (have.has(p)) return null;
    }
    return req[0];
}

/// Short name used in "waiting for {s}" messages.
pub fn providerName(p: Provider) []const u8 {
    return switch (p) {
        .draft => "draft",
        .scorer => "draft or pflash-scorer",
        .mtp => "mtp",
    };
}

/// How to satisfy a missing provider (CLI hint).
pub fn howToProvide(p: Provider) []const u8 {
    return switch (p) {
        .draft => "provide --draft-model <path>",
        .scorer => "provide --draft-model <path> or --pflash-scorer <path>",
        .mtp => "model has no MTP heads (n_mtp_layers == 0)",
    };
}

test "self-draft modes need no providers" {
    const modes = [_]SpecMode{ .none, .standard, .ddtree, .self_spec, .ngram, .suffix, .lookahead, .dspark };
    const empty = Caps{};
    for (modes) |m| {
        try std.testing.expectEqual(@as(usize, 0), required(m).len);
        try std.testing.expect(unsatisfied(m, empty) == null);
    }
}

test "dflash2 waits for draft" {
    try std.testing.expectEqual(Provider.draft, unsatisfied(.dflash2, Caps{}).?);
    try std.testing.expect(unsatisfied(.dflash2, Caps{ .draft = true }) == null);
}

test "eagle waits for draft" {
    try std.testing.expectEqual(Provider.draft, unsatisfied(.eagle, Caps{}).?);
    try std.testing.expectEqual(Provider.draft, unsatisfied(.eagle3, Caps{}).?);
    try std.testing.expectEqual(Provider.draft, unsatisfied(.mlp, Caps{}).?);
    try std.testing.expect(unsatisfied(.eagle, Caps{ .draft = true }) == null);
}

test "pflash accepts a scorer-only provider" {
    // --pflash-scorer is documented as a separate scoring model (defaults to
    // --draft-model); a run carrying only the scorer must pass the gate.
    try std.testing.expectEqual(Provider.draft, unsatisfied(.pflash, Caps{}).?);
    try std.testing.expect(unsatisfied(.pflash, Caps{ .draft = true }) == null);
    try std.testing.expect(unsatisfied(.pflash, Caps{ .scorer = true }) == null);
}

test "mtp waits for mtp heads" {
    try std.testing.expectEqual(Provider.mtp, unsatisfied(.mtp, Caps{ .draft = true }).?);
    try std.testing.expect(unsatisfied(.mtp, Caps{ .mtp = true }) == null);
}

test "providerName matches wait token" {
    try std.testing.expectEqualStrings("draft", providerName(.draft));
    try std.testing.expectEqualStrings("mtp", providerName(.mtp));
}

test "fuzz: spec caps provider requirements" {
    try std.testing.fuzz({}, struct {
        fn f(_: void, smith: *std.testing.Smith) !void {
            const modes = comptime std.enums.values(SpecMode);
            const mode = modes[smith.indexWithHash(modes.len, 0)];
            const caps = Caps{
                .draft = smith.boolWeightedWithHash(1, 1, 1),
                .scorer = smith.boolWeightedWithHash(1, 3, 1),
                .mtp = smith.boolWeightedWithHash(1, 1, 2),
            };

            const req = required(mode);
            // Cross-check unsatisfied against required/has: null when any
            // listed provider is present, else the first listed provider.
            var expected: ?Provider = if (req.len == 0) null else req[0];
            for (req) |p| {
                if (caps.has(p)) {
                    expected = null;
                    break;
                }
            }
            try std.testing.expectEqual(expected, unsatisfied(mode, caps));

            // providerName/howToProvide are total and non-empty over Provider.
            const providers = [_]Provider{ .draft, .scorer, .mtp };
            for (providers) |p| {
                try std.testing.expect(providerName(p).len > 0);
                try std.testing.expect(howToProvide(p).len > 0);
                _ = caps.has(p);
            }
            // Every required provider is a real Provider.
            for (req) |p| {
                try std.testing.expect(p == .draft or p == .scorer or p == .mtp);
            }
        }
    }.f, .{});
}
