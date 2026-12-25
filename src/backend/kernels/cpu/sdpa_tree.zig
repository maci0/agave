//! CPU tree-masked scaled dot-product attention kernel.
//!
//! Processes B tree nodes in one call. Each node has its own query vector
//! and attends to: (1) all prefix KV entries (shared), (2) ancestor nodes
//! within the tree (determined by bitmask).
//!
//! Supports quantized prefix KV (f16, q8_0, turbo, etc.) via kvDot/kvMulAccum.
//! Tree K/V is always f32 (fresh from GEMM projections).

const std = @import("std");
const kv_quant = @import("../../../ops/kv_quant.zig");
const KvQuantType = kv_quant.KvQuantType;
const sdpa_kernel = @import("sdpa.zig");

const sparse_v_threshold = sdpa_kernel.sparse_v_threshold;
pub const max_sdpa_seq_len = sdpa_kernel.max_sdpa_seq_len;
pub const max_head_dim = sdpa_kernel.max_head_dim;

/// Tree nodes one `[8]u64` ancestor mask can address.
pub const max_tree_nodes: usize = 8 * 64;

/// Tree-masked SDPA for CPU.
///
/// Prefix K/V can be any quantized format (u8 byte array).
/// Tree K/V is always f32 (from GEMM projections).
pub fn sdpaTree(
    q_all: [*]const f32,
    prefix_keys: [*]const u8,
    prefix_values: [*]const u8,
    tree_keys: [*]const f32,
    tree_values: [*]const f32,
    output: [*]f32,
    ancestor_masks: [*]const [8]u64,
    nh: usize,
    nkv: usize,
    hd: usize,
    prefix_len: usize,
    n_nodes: u32,
    scale: f32,
    kv_type_k: KvQuantType,
    kv_type_v: KvQuantType,
) void {
    if (hd > max_head_dim) @panic("CPU tree SDPA: head dimension exceeds max_head_dim");
    if (n_nodes > max_tree_nodes) @panic("CPU tree SDPA: n_nodes exceeds the ancestor mask width");
    if (prefix_len + n_nodes > max_sdpa_seq_len) @panic("CPU tree SDPA: prefix_len + n_nodes exceeds max_sdpa_seq_len");
    for (0..n_nodes) |node_i| {
        for (0..nh) |h| {
            sdpaTreeNodeHead(
                q_all,
                prefix_keys,
                prefix_values,
                tree_keys,
                tree_values,
                output,
                ancestor_masks,
                node_i,
                h,
                nh,
                nkv,
                hd,
                prefix_len,
                n_nodes,
                scale,
                kv_type_k,
                kv_type_v,
            );
        }
    }
}

/// Process a single `(node_i, h)` pair for tree-masked SDPA.
/// Public so backend dispatchers can parallelize across `n_nodes * nh`.
pub fn sdpaTreeNodeHead(
    q_all: [*]const f32,
    prefix_keys: [*]const u8,
    prefix_values: [*]const u8,
    tree_keys: [*]const f32,
    tree_values: [*]const f32,
    output: [*]f32,
    ancestor_masks: [*]const [8]u64,
    node_i: usize,
    h: usize,
    nh: usize,
    nkv: usize,
    hd: usize,
    prefix_len: usize,
    n_nodes: u32,
    scale: f32,
    kv_type_k: KvQuantType,
    kv_type_v: KvQuantType,
) void {
    const kvd = nkv * hd;
    const hpg = nh / nkv;
    const kvh = h / hpg;
    const q_base = node_i * nh * hd + h * hd;

    var q_cached: [max_head_dim]f32 = undefined;
    @memcpy(q_cached[0..hd], q_all[q_base..][0..hd]);

    var scores: [max_sdpa_seq_len]f32 = undefined;
    var si: usize = 0;

    // Score against prefix KV (quantized, all attended)
    for (0..prefix_len) |t| {
        const k_off = kv_quant.kvByteOffset(kv_type_k, t * kvd + kvh * hd);
        scores[si] = kv_quant.kvDot(&q_cached, prefix_keys + k_off, hd, kv_type_k) * scale;
        si += 1;
    }

    // Score against tree nodes (f32, masked by ancestor bitmask via @ctz)
    const mask = ancestor_masks[node_i];
    const n_nodes_usize: usize = n_nodes;
    const full_words = n_nodes_usize / 64;
    const rem_bits = n_nodes_usize % 64;
    for (0..8) |wi| {
        if (wi > full_words) break;
        var w = mask[wi];
        if (wi == full_words) {
            if (rem_bits == 0) break;
            w &= (@as(u64, 1) << @intCast(rem_bits)) - 1;
        }
        const word_base = wi * 64;
        while (w != 0) {
            const bit = @ctz(w);
            w &= w - 1;
            const j = word_base + @as(usize, bit);
            scores[si] = sdpa_kernel.dotProductF32(&q_cached, tree_keys + j * kvd + kvh * hd, hd) * scale;
            si += 1;
        }
    }

    sdpa_kernel.softmax(scores[0..si]);

    // V accumulation
    const out_base = node_i * nh * hd + h * hd;
    @memset(output[out_base..][0..hd], 0);

    si = 0;
    // Prefix V (quantized)
    for (0..prefix_len) |t| {
        if (scores[si] < sparse_v_threshold) {
            si += 1;
            continue;
        }
        const v_off = kv_quant.kvByteOffset(kv_type_v, t * kvd + kvh * hd);
        kv_quant.kvMulAccum(output + out_base, scores[si], prefix_values + v_off, hd, kv_type_v);
        si += 1;
    }
    // Tree V (f32, masked via @ctz)
    for (0..8) |wi| {
        if (wi > full_words) break;
        var w = mask[wi];
        if (wi == full_words) {
            if (rem_bits == 0) break;
            w &= (@as(u64, 1) << @intCast(rem_bits)) - 1;
        }
        const word_base = wi * 64;
        while (w != 0) {
            const bit = @ctz(w);
            w &= w - 1;
            const j = word_base + @as(usize, bit);
            if (scores[si] >= sparse_v_threshold) {
                sdpa_kernel.mulAccumF32(output + out_base, scores[si], tree_values + j * kvd + kvh * hd, hd);
            }
            si += 1;
        }
    }
}

// ── Tests ────────────────────────────────────────────────────────────────────

test "sdpaTree linear chain f32" {
    const nh: usize = 1;
    const nkv: usize = 1;
    const hd: usize = 4;

    const q = [_]f32{ 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0 };
    const tree_k = [_]f32{ 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0 };
    const tree_v = [_]f32{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12 };

    var masks: [3][8]u64 = undefined;
    @memset(&masks[0], 0);
    @memset(&masks[1], 0);
    @memset(&masks[2], 0);
    masks[0][0] = 0b001;
    masks[1][0] = 0b011;
    masks[2][0] = 0b111;

    var output: [3 * hd]f32 = undefined;
    const empty: [0]u8 = .{};

    sdpaTree(&q, &empty, &empty, &tree_k, &tree_v, &output, &masks, nh, nkv, hd, 0, 3, 1.0, .f32, .f32);

    try std.testing.expectApproxEqAbs(@as(f32, 1.0), output[0], 0.01);
    try std.testing.expectApproxEqAbs(@as(f32, 2.0), output[1], 0.01);

    const expected_2_0 = 0.2119 * 1 + 0.2119 * 5 + 0.5761 * 9;
    try std.testing.expectApproxEqAbs(expected_2_0, output[2 * hd], 0.05);
}

test "sdpaTree with f32 prefix" {
    const nh: usize = 1;
    const nkv: usize = 1;
    const hd: usize = 4;

    const prefix_k_f32 = [_]f32{ 1, 0, 0, 0, 0, 1, 0, 0 };
    const prefix_v_f32 = [_]f32{ 1, 1, 1, 1, 2, 2, 2, 2 };
    const prefix_k = std.mem.sliceAsBytes(&prefix_k_f32);
    const prefix_v = std.mem.sliceAsBytes(&prefix_v_f32);
    const q = [_]f32{ 1, 0, 0, 0 };
    const tree_k = [_]f32{ 0, 0, 1, 0 };
    const tree_v = [_]f32{ 3, 3, 3, 3 };

    var masks: [1][8]u64 = undefined;
    @memset(&masks[0], 0);
    masks[0][0] = 0b1;

    var output: [hd]f32 = undefined;
    sdpaTree(&q, prefix_k.ptr, prefix_v.ptr, &tree_k, &tree_v, &output, &masks, nh, nkv, hd, 2, 1, 1.0, .f32, .f32);

    const expected = 0.5761 * 1.0 + 0.2119 * 2.0 + 0.2119 * 3.0;
    try std.testing.expectApproxEqAbs(expected, output[0], 0.05);
}

test "fuzz: all sdpa_tree functions" {
    try std.testing.fuzz({}, struct {
        fn f(_: void, smith: *std.testing.Smith) !void {
            _ = smith;
            // sdpaTree with 0 nodes is a safe no-op
            const q = [_]f32{ 1, 0, 0, 0 };
            var output: [4]f32 = undefined;
            const empty: [0]u8 = .{};
            var masks: [0][8]u64 = undefined;
            _ = &masks;
            sdpaTree(&q, &empty, &empty, &q, &q, &output, @as([*]const [8]u64, &.{@splat(0)}), 1, 1, 4, 0, 0, 1.0, .f32, .f32);
        }
    }.f, .{});
}

test "sdpaTree 2-node chain with GQA" {
    const nh: usize = 2;
    const nkv: usize = 1;
    const hd: usize = 4;

    const prefix_k_f32 = [_]f32{ 1, 0, 0, 0 };
    const prefix_v_f32 = [_]f32{ 10, 20, 30, 40 };
    const prefix_k = std.mem.sliceAsBytes(&prefix_k_f32);
    const prefix_v = std.mem.sliceAsBytes(&prefix_v_f32);

    const q = [_]f32{ 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 1, 1, 0, 0 };
    const tree_k = [_]f32{ 0, 0, 0, 1, 0, 1, 0, 0 };
    const tree_v = [_]f32{ 1, 1, 1, 1, 5, 5, 5, 5 };

    var masks: [2][8]u64 = undefined;
    @memset(&masks[0], 0);
    @memset(&masks[1], 0);
    masks[0][0] = 0b01;
    masks[1][0] = 0b11;

    var output: [2 * nh * hd]f32 = undefined;
    sdpaTree(&q, prefix_k.ptr, prefix_v.ptr, &tree_k, &tree_v, &output, &masks, nh, nkv, hd, 1, 2, 1.0, .f32, .f32);

    const exp_n0h0_0 = 0.731 * 10 + 0.269 * 1;
    try std.testing.expectApproxEqAbs(exp_n0h0_0, output[0], 0.01);

    const exp_n1h0_0 = (10.0 + 1.0 + 5.0) / 3.0;
    try std.testing.expectApproxEqAbs(exp_n1h0_0, output[1 * nh * hd + 0 * hd], 0.01);

    // Head 1 queries differ per node, so its row pins head indexing: a
    // kernel that reused head 0's q for every head would pass the above.
    // Node 0 head 1 (q=[0,1,0,0]): prefix and node 0 both score 0, uniform.
    try std.testing.expectApproxEqAbs(@as(f32, 5.5), output[0 * nh * hd + 1 * hd], 0.01);
    // Node 1 head 1 (q=[1,1,0,0]): prefix and node 1 score 1, node 0 scores 0;
    // softmax weights are e/(2e+1), e/(2e+1), 1/(2e+1) over v = 10, 1, 5.
    const e = @exp(@as(f32, 1.0));
    const exp_n1h1_0 = (e * 10 + 1 + e * 5) / (2 * e + 1);
    try std.testing.expectApproxEqAbs(exp_n1h1_0, output[1 * nh * hd + 1 * hd], 0.01);

    try std.testing.expect(output[0] != output[1 * nh * hd]);
}
