# Chapter 24: Advanced Features

**Prerequisites:** [Chapter 3: Feed-Forward Networks](03-feed-forward-networks.md) (MoE routing), [Chapter 5: Memory and Caching](05-memory-and-caching.md) (KV cache)

**Time:** ~20 min

> After this chapter you can explain directional steering (CLI), NLL quality scoring (library), expert profiling (CLI), mixed-quant splicing (tooling), SSD expert streaming (CLI), power throttling (CLI), frontier benchmarking (CLI), and distributed prefix hashing (library).

Nine capabilities follow. Five are wired to CLI flags (**directional steering**, **expert profiling**, **SSD expert streaming**, **power throttling**, and **frontier benchmarking**); the rest ship as library modules, Python tools, or unimplemented designs.

## 1. Directional Steering (CLI)

**Directional steering** edits activations at runtime without fine-tuning. A steering file holds one normalized direction vector per layer (`n_layers × n_embd` floats), projected out of or into each layer's activation:

```text
y = y - scale * direction[layer] * dot(direction[layer], y)
```

- **Positive scale**: removes the direction (suppresses concept/style)
- **Negative scale**: amplifies it
- **Zero scale**: no-op

FFN output is the recommended hook point (carries style, behavior, and topic signals); attention steering is available but more fragile.

```bash
# Suppress verbosity (FFN steering, scale 1.0 default)
agave model.gguf --dir-steering-file verbosity.f32 "Explain databases"

# Amplify verbosity (negative scale)
agave model.gguf --dir-steering-file verbosity.f32 --dir-steering-ffn -1 "Explain databases"

# Stronger suppression
agave model.gguf --dir-steering-file verbosity.f32 --dir-steering-ffn 2 "Explain databases"

# Also steer attention outputs
agave model.gguf --dir-steering-file verbosity.f32 --dir-steering-attn 0.5 "Explain databases"
```

### Building Direction Vectors

Compute from paired prompt sets as mean(target activations) - mean(contrast activations), normalized per layer, with target prompts (e.g. succinct answers) in `good-file` and contrast prompts (e.g. verbose answers) in `bad-file`:

```bash
python3 tools/dir-steering/build_direction.py \
    --agave ./zig-out/bin/agave \
    --model model.gguf \
    --good-file prompts_succinct.txt \
    --bad-file prompts_verbose.txt \
    --out verbosity.f32 \
    --component ffn_out \
    --n-layers 64 --n-embd 2048
```

**Implementation:** [`src/steering.zig`](../../src/steering.zig) (`DirectionalSteering`, zero-alloc `apply()` in hot path), [`src/models/qwen35.zig`](../../src/models/qwen35.zig) (hook points), [`tools/dir-steering/`](../../tools/dir-steering/) (extraction pipeline).

## 2. Quality Testing (NLL Scoring): library + tooling

**Token-by-token NLL** (negative log-likelihood) measures how much probability a local model assigns to each ground-truth token from a reference model (lower = closer match):

```text
NLL = -mean(log P(correct_token_i)) across all continuation tokens
```

This quantifies quantization loss without a full benchmark suite. There is **no `--eval` CLI flag** yet; collect continuations in Python, then call `eval.scoreCase` from Zig (tests or a thin harness):

```bash
# Collect greedy continuations from a reference API
python3 tools/quality-testing/collect_continuations.py \
    --endpoint https://api.deepseek.com/chat/completions \
    --model deepseek-v4-flash \
    --prompts prompts.txt \
    --out continuations.jsonl
```

```zig
// Library API in src/eval.zig
const result = eval.scoreCase(model, prompt_ids, continuation_ids) orelse return error.EvalFailed;
// result.mean_nll, result.n_correct_argmax / result.n_tokens
```

Also reports **argmax accuracy**: the fraction of positions where greedy prediction matches the reference token.

**Implementation:** [`src/eval.zig`](../../src/eval.zig) (`scoreCase()`, `EvalResult`), [`tools/quality-testing/`](../../tools/quality-testing/) (collection scripts).

## 3. Expert Hotlist Profiling: CLI

For MoE models, **expert profiling** counts routed expert activations to identify hot experts for fast memory, check load balance (a training quality signal), and choose experts to pre-pin in the SSD streaming cache (section 6):

```bash
# Step 1: profile a representative prompt
agave model.gguf --ssd-streaming --expert-profile-out profile.json "Your prompt here"

# Step 2: use the profile to pre-pin on future runs (avoids cold-start SSD reads)
agave model.gguf --ssd-streaming --expert-profile-in profile.json "Your prompt here"
```

The profile stores per-layer, per-expert counts; `topExperts()` extracts the top-K per layer for hotlist generation, and pre-pinning runs before the first token so hot experts start resident.

**Implementation:** [`src/expert_profile.zig`](../../src/expert_profile.zig) (`ExpertProfile`, zero-alloc `record()` in hot path).

## 4. KV Cache Disk Checkpointing: not built

Serializing KV state to disk to skip re-prefill after restarts is **not built** (no on-disk format, payload I/O, or CLI flag). Each per-layer cache (GQA, MLA, dual attention) has different K and V dimensions and quantized KV packing rates, so a single `kv_dim` per file cannot describe model state; a format needs per-layer dimensions plus per-tensor quantization tags.

The only existing KV export is the unversioned f32 interleaved wire blob behind `POST /v1/kv_cache` (`exportKvPrefix` / `importKvPrefix`), with no disk format or compatibility promise.

## 5. Mixed-Quant Expert Splicing: tooling

**Mixed-quant splicing** builds a GGUF keeping an aggressive quant (e.g. IQ2_XXS) for most routed experts while replacing selected layers' routed experts with a higher quant (e.g. Q4_K) from a donor file:

```bash
python3 tools/mixed-quant/splice_mixed_experts.py \
    --base model-iq2.gguf \
    --donor model-q4.gguf \
    --layers 37-42 \
    --out model-mixed.gguf \
    --dry-run  # preview first
```

This stays close to the aggressive quant's size while preserving quality in final layers where quantization loss hurts most. Shared experts, projections, and routing weights stay from the base file.

**Implementation:** [`tools/mixed-quant/`](../../tools/mixed-quant/) (GGUF splicer).

## 6. SSD Expert Streaming: CLI

**SSD streaming** keeps hot MoE experts resident in an LRU cache and streams cold ones from the mmap'd file via `madvise(WILLNEED)`: for each routed expert, a cache hit uses resident weights directly (zero cost), while a miss evicts the LRU slot, prefetches the new expert's byte range via `madvise(WILLNEED)`, and uses it once faulted in.

```bash
# Basic: 256 resident expert slots (default)
agave model.gguf --ssd-streaming "Your prompt here"

# Larger cache for fewer SSD reads (more RAM usage)
agave model.gguf --ssd-streaming --ssd-cache-slots 512 "Your prompt here"

# Combined with hotlist pre-pinning
agave model.gguf --ssd-streaming --expert-profile-in profile.json "Your prompt here"
```

Separate from `--kv-tiers vram+ram+ssd` (attention KV state); SSD streaming targets routed expert weights. Setting `--ssd-streaming` initializes the cache automatically for MoE models and prints hit/miss stats after inference.

**Implementation:** [`src/expert_cache.zig`](../../src/expert_cache.zig) (`ExpertCache`, LRU eviction, `madvise` prefetch).

## 7. Power Throttling: CLI

**Power throttling** caps GPU utilization for heat and fan control without changing output. `--power P` sleeps between decode calls so the GPU runs P% of each token period and idles (100-P)%:

```bash
# Target 60% GPU utilisation (quieter, cooler)
agave model.gguf --power 60 "Your long generation here"

# Target 30% for near-silent operation (e.g. overnight batch)
agave model.gguf --power 30 --max-tokens 2000 "Prompt"
```

Sleep duration adapts per token via `idle_ns = forward_ns × (100 - P) / P`; the first token is unthrottled (no measurement yet). Outputs are identical; only wall-clock rate changes.

**Implementation:** `generateAndPrintInner` in [`src/main.zig`](../../src/main.zig) (per-token sleep based on measured forward time).

## 8. Frontier Benchmarking: CLI

**Frontier benchmarking** (from [ds4](https://github.com/antirez/ds4)) measures prefill and decode throughput across context lengths by snapshotting KV state at each frontier and running a short greedy probe before continuing:

```bash
# Default frontiers: 512, 2048, 8192 tokens
agave model.gguf --frontier-bench

# Custom frontiers
agave model.gguf --frontier-bench --frontier-ctx 1024,4096,16384,65536

# JSON output for scripting
agave model.gguf --frontier-bench --frontier-ctx 512,2048,8192 --json
```

Output (text mode):
```
Frontier Benchmark (3 frontiers, 16 probe tokens each):
  ctx=   512: prefill 3200.1 t/s  decode 42.3 t/s  (prefill 512 tok)
  ctx=  2048: prefill 2100.4 t/s  decode 38.1 t/s  (prefill 1536 tok)
  ctx=  8192: prefill  890.2 t/s  decode 27.8 t/s  (prefill 6144 tok)
```

Each frontier prefills incrementally from the last, exporting KV state before the probe and restoring it after so probes do not pollute later frontiers. Only Gemma4 implements `exportKvPrefix`/`importKvPrefix` today; other architectures exit 1 at the first frontier rather than reporting polluted numbers.

**Implementation:** `runFrontierBench` in [`src/main.zig`](../../src/main.zig).

## 9. Distributed Prefix Hash: library

**Rolling prefix hash** (from [ds4](https://github.com/antirez/ds4)) is intended to detect transcript divergence in pipeline-parallel inference (e.g. coordinator restarting at position 0 while a worker is at N) so the coordinator can replay instead of producing corrupt activations.

**Not implemented.** `src/parallel/transport.zig` has no hash state (`advanceTokenHash`, `verifyTokenHash`, `resetTokenHash`) or wire hash field, so a coordinator restart still corrupts activations. The planned design accumulates an O(1) per-token Wyhash (`h = Wyhash(prev_h, token_id_bytes)`) carried beside `sendBuf`/`recvBuf`.

## Gotchas

- **Steering needs prompt diversity.** 5 prompt pairs yield noisy directions that cause repetition or nonsense at strong scales; use 50-100 pairs. Start with FFN scales in `-1` to `2` and lower if quality degrades.
- **NLL scoring requires greedy (temperature=0) references.** Reference continuations sampled at temperature > 0 turn NLL into sampling noise rather than model quality.
- **KV checkpointing needs per-layer dimensions and per-tensor quant tags.** Per-layer K and V widths vary across architectures, so a single `kv_dim` cannot describe model state; design the envelope before writing I/O.
- **SSD streaming adds latency variance.** Cache hits are free; misses incur SSD read latency. Profiling and pre-pinning reduce but do not eliminate variance.
- **Mixed-quant splicing requires compatible GGUFs.** Base and donor must match in architecture, layer count, expert count, and tensor names; mismatches cause silent corruption, not an error.

**In the code:** [`src/steering.zig`](../../src/steering.zig) (directional steering), [`src/eval.zig`](../../src/eval.zig) (NLL `scoreCase`), [`src/expert_profile.zig`](../../src/expert_profile.zig) (expert profiling + `loadJson`), [`src/expert_cache.zig`](../../src/expert_cache.zig) (SSD expert streaming + `admit_prepin`), [`src/parallel/transport.zig`](../../src/parallel/transport.zig) (rolling prefix hash), [`src/main.zig`](../../src/main.zig) (`runFrontierBench`, power throttling, expert cache init), [`tools/`](../../tools/) (Python tooling)

**Next:** [Appendix: Troubleshooting →](appendix-troubleshooting.md) | **Back:** [Chapter 23: Server / HTTP API ←](23-server-http-api.md)

---

## Glossary

**argmax accuracy**, Fraction of positions where greedy prediction matches the reference token.

**directional steering**, Runtime activation edit projecting a normalized direction vector out of or into layer activations without fine-tuning.

**expert cache**, Fixed-size LRU cache of MoE routed-expert weight slabs supporting SSD streaming.

**expert hotlist**, Most-frequently-routed experts per layer, identified by profiling and optionally pre-pinned in the expert cache.

**mixed-quant splicing**, Replacing selected layers' routed experts in an aggressively quantized base GGUF with higher-quant experts from a donor GGUF.

**NLL (negative log-likelihood)**, Mean negative log probability assigned to ground-truth continuation tokens; lower = closer match.

**SSD streaming**, Demand-paged routed-expert loading from a memory-mapped model via `madvise(WILLNEED)`.

**steering scale**, Coefficient controlling how strongly a direction vector is projected out of (positive) or into (negative) activations.
