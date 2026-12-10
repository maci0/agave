# DS V4 Flash MTP Implementation Design

**Status**: implemented (shared-expert FFN only). Weights load from a caller-supplied safetensors file via `--mtp-model` (omitted from GGUF). CLI: `src/main.zig` (`--mtp-model`), loader: `src/models/ds4_mtp.zig`, forward: `Ds4Model.mtpForward` (`src/models/deepseek4.zig`).
**Last updated**: 2026-09-28 (checked per-call cost, depth count, and memory layout against `mtpForward`, `MtpWeights.load`, and `spec_decode.draftMtp`).

**Implementation note:** `mtpForward` runs MTP layers 0–2 on every call instead of selecting one layer via `depth`. It runs `main_proj` and `main_norm` once before the layer loop and always fills the middle 4096-wide input slot from `mtp_hidden_buf` rather than zeros at depth 0. The per-depth sketch below is the intended v1 design; do not treat the loop-all-layers path as a superseding decision. Consequences:
- Cost is per call, not per draft token: `draftMtp` (`src/spec/spec_decode.zig`) calls `mtpForward` once per chained draft token, and each call runs all three layers (a one-draft round costs the same three layers as a three-draft round).
- Checkpoints with fewer than three depths are accepted: `getMtpDepth` returns `n_mtp_layers`, set by `Model.setMtpWeights` from the loader's `n_depths` (one past the highest `mtp.N` prefix). Per-layer helpers return silently when tensors are absent (`mtp.get(...) orelse return`), so a file with only `mtp.0.*` runs layers 1 and 2 as no-ops and still emits a draft token.

## Architecture

DS V4 Flash has 3 MTP (Multi-Token Prediction) layers predicting the next 1-3 tokens in parallel with the target model. Each is a full DS V4 decoder layer (MLA attention + MoE FFN + hyper connections).

### MTP Forward Pass (per depth d=0,1,2)

```
Input construction:
  if d == 0:
    input = main_proj(concat(target_hidden[4096], zeros[4096], embed(token)[4096]))
  else:
    input = main_proj(concat(target_hidden[4096], prev_mtp_hidden[4096], embed(token)[4096]))
  # main_proj: [4096, 12288] FP8 → projects 3×4096=12288 → 4096

Layer computation (same as main model layer):
  1. main_norm(input) 
  2. hcPre(attn) → attention → hcPost(attn)
  3. hcPre(ffn) → shared expert FFN → hcPost(ffn)  [skip routed experts for v1]
  4. hidden → lm_head → argmax → draft token

Output:
  - draft_token (u32)
  - mtp_hidden (saved for next depth)
```

### Weight Loading

MTP weights live in a separate safetensors file (~595MB for Flash 0731), passed via `--mtp-model` and mmapped by the loader. GGUF checkpoints omit these tensors.

### Tensor Names

`MtpWeights.load` keys tensors verbatim by checkpoint (HF) name with no internal alias; `mtpForward` and helpers look them up directly. Each FP8 weight has a matching `.scale` (E8M0) tensor, also read by name.

| Name | Shape | Type | Read by `mtpForward` |
|------|-------|------|:--------------------:|
| mtp.{d}.main_proj.weight / .scale | [4096, 12288] | FP8 | yes (depth 0 only) |
| mtp.{d}.main_norm.weight | [4096] | BF16 | yes (depth 0 only) |
| mtp.{d}.attn_norm.weight | [4096] | BF16 | yes |
| mtp.{d}.attn.q_norm.weight | [4096] | BF16 | yes |
| mtp.{d}.attn.kv_norm.weight | [512] | BF16 | yes |
| mtp.{d}.attn.wq_a.weight / .scale | [1024, 4096] | FP8 | yes |
| mtp.{d}.attn.wq_b.weight / .scale | [32768, 1024] | FP8 | yes |
| mtp.{d}.attn.wkv.weight / .scale | [512, 4096] | FP8 | yes (depth 0 weights also fill the MTP KV cache) |
| mtp.{d}.attn.wo_a.weight / .scale | [8192, 4096] | FP8 | yes |
| mtp.{d}.attn.wo_b.weight / .scale | [4096, 8192] | FP8 | yes |
| mtp.{d}.ffn_norm.weight | [4096] | BF16 | yes |
| mtp.{d}.ffn.shared_experts.w1.weight / .scale | [2048, 4096] | FP8 | yes |
| mtp.{d}.ffn.shared_experts.w2.weight / .scale | [4096, 2048] | FP8 | yes |
| mtp.{d}.ffn.shared_experts.w3.weight / .scale | [2048, 4096] | FP8 | yes |
| mtp.{d}.hc_{attn,ffn}_{fn,base,scale} | various | F32 | yes (no `.weight` suffix) |
| mtp.2.norm.weight | [4096] | BF16 | yes |
| mtp.2.confidence_head.proj.weight | [1, 4352] | BF16 | no |
| mtp.2.markov_head.markov_w1.weight | [129280, 256] | BF16 | no |
| mtp.2.markov_head.markov_w2.weight | [129280, 256] | BF16 | no |
| mtp.2.hc_head_{fn,base,scale} | various | F32 | no |

The loader loads all `mtp.*` tensors, but nothing reads the last four rows; the output head uses `mtp.2.norm.weight` then the main model's shared `output.weight` LM head.

### Memory Layout

`MtpWeights.load` maps the safetensors file read-only shared (`posix.mmap`, `src/models/ds4_mtp.zig`); tensor pointers are offsets into that mapping with no copy or eager read. Demand paging keeps resident memory to touched pages rather than the 595MB file size, leaving markov/confidence/`hc_head` tensors on disk. No streaming path or separate MTP weight budget exists.

### Performance Estimate (unmeasured projection)

Pre-implementation estimate, not a measurement: MTP has never been benchmarked (`docs/BENCHMARKS.md` has no MTP entry). Treat throughput and acceptance figures as hypotheses.

Per MTP forward:
- main_proj GEMV: [4096, 12288] × [12288] → ~50M FLOPs
- Attention GEMVs: ~5 × [~4K, ~4K] → ~80M FLOPs
- Shared expert FFN: 3 × [2048, 4096] → ~50M FLOPs
- HC: negligible
- Total: ~180M FLOPs per depth; at 10 GFLOPS (14-thread CPU), ~18ms per depth

3 MTP depths: ~54ms per draft call (`draftMtp` makes one call per draft token); target token: ~770ms; MTP overhead: 54/770 = 7% for one draft, ~21% for three; assumed acceptance: ~60% (3 drafts → ~1.8 accepted); projected throughput: 2.8 tokens / 824ms = 3.4 tok/s.

As written, each call runs all three layers, so a three-draft round costs 3 × 54ms (~21% overhead, not 7%); 54ms per token holds only once the depth loop runs one layer per call. Both figures remain unmeasured.
