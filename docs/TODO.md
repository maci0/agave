# Agave TODO & Roadmap

Bugs, performance issues, and future work. Detailed designs inline.

**Last updated**: 2026-12-08

---

## Bugs

| # | Issue | Severity | Status |
|---|-------|----------|--------|
| 1 | GLM-4.7 Flash, degenerate output (also broken in llama.cpp) | Low (upstream) | Won't fix |
| ~~6~~ | ~~ROCm HSACO: wrong ISA triple + LOCAL .kd symbols~~ | ~~Fixed~~ | ~~Zig 0.16 bugs: (1) amdhsa semver appended to ISA triple, (2) LOCAL .kd symbols. Worked around via fix_kd_isa.py (ET_REL patch + llvm-objcopy); hipModuleLoad returns hipSuccess on ROCm 7.2.4 / gfx1100.~~ |
| 4 | Vulkan push descriptor crashes on RADV gfx1100 | Medium | Suspected RADV driver issue; workaround disables push descriptors and uses deferred path |
| ~~11~~ | ~~`zig build test` never exits on an all-pass run~~ | ~~Fixed~~ | ~~Fuzz tests (`display`, `devices.discovery`, `calibrate`) wrote to fd 1, desynchronizing the server-mode test runner's protocol pipe (build.zig) and hanging; masked while the suite still failed. Fixed by redirecting fd 1 via `src/test_stdout.zig`.~~ |
| ~~14~~ | ~~Speculative decoding corrupts recurrent state on hybrid models~~ | ~~Fixed~~ | ~~Verify rewound via `setKvSeqLen(pre_draft_pos)` and replayed accepted prefixes: exact for attention, no-op for DeltaNet conv/recurrence states, causing double-consumption and drift on `qwen35` and `qwen4exp` in target-drafting modes (`self`, `ddtree`, `mtp`) and all tree modes' `commitTargetPrefix` replay. Fixed: `SpecState.beginRound` snapshots recurrent state at committed pos, `rewindTarget` restores it with KV length; added `qwen4exp` snapshots including PLE n-gram and conv histories.~~ |
| ~~15~~ | ~~Three Metal kernels wrong: `gemm_q8_0`, `gemm_q4_0`, `gemv_t`~~ | ~~Fixed~~ | ~~`zig build validate -Dvalidate-backend=metal` failed on `gemm_q8_0` and both `gemv_t` sizes. Both GEMM kernels truncated block count/row stride (`n_in / 32`), mis-striding non-32-multiple `n_in` rows into prior blocks and over-reading tail activations into the next token. `gemv_t` used `endEncode1D` (`out_dim` threads instead of `out_dim` threadgroups, at 1024-thread max against an 8-entry reduction scratch). Also fixed `gemv_t` bench feeding f32 bytes to Q8_0 (flat 1.0 error) to build real Q8_0 weights, and added `gemm_q4_0` bench + validate entries.~~ |
| ~~16~~ | ~~Three WebGPU kernels wrong, one crashing~~ | ~~Fixed~~ | ~~`zig build validate -Dvalidate-backend=webgpu` failed 7 checks. `rope.wgsl` (and `ropeBatched`) rotated adjacent pairs `(d, d+1)` instead of CPU/Metal/GGUF half-split `(i, i + rope_dim/2)`. `gemv_q4_1` truncated block count/row stride. `embLookup` uploaded `dim * 4 * emb_max_vocab` (1.05 GB at dim 1024, OOB for vocab < 256000, segfault on smaller tables); now reads one host row per dtype like Metal, removing `embedding.wgsl` and `emb_max_vocab`. Fixed `warn` log on successful library load that kept validate red.~~ |
| 10 | Qwen 3.5 GGUF decodes to garbage on ROCm and Vulkan (gfx1100) | High | Open. Repro 2026-08-26 on RX 7900 XTX before Qwen floor moved to 3.5 (`qwen2` removed 2026-10-06, so old reproducer no longer loads): `--backend cpu` outputs "The answer is 4."; `--backend rocm` and `--backend vulkan` emit `  1  (  (1)  (9`. Re-repro with Qwen3.5 GGUF before bisecting. `tests/test_backend_parity.zig` confirms per-op CPU parity on both backends for add, mul, silu, rmsNorm, softmax, l2Norm, rope, GEMV f32/q8_0/q4_k, and incremental 256-pos SDPA (GQA 4:1, hd=128). Fault is above single ops: `qwen35.zig` sequencing or **host-pointer-keyed** device caches (`act_cache`, `buf_cache`, `getOrAllocKvBuf` in `rocm.zig`/`cuda.zig`) returning stale memory on address reuse. Next: dump CPU vs Vulkan per-layer activations and bisect first diverging layer. |
| 17 | DS4 Flash 0731 on 2-node DGX Spark fails with `CUDA_ERROR_OUT_OF_MEMORY` (700) | High | Open, hardware-blocked. Fails on both GB10 nodes (sm_121, CUDA 13.0, NCCL 2.31.2) at first drain D2H post-reboot across all commits (same build ran at 272 tok/s on a tiny standin pre-reboot). A C harness on the same fresh nodes passes every engine op: 36-alloc `cuMemAlloc` sequence, sync/async H2D/D2H (stack, heap, anon mmap, mmapped shard), 4B-1KB D2H, engine PTX load, and `silu_kernel`/`gemv_f32_kernel`. Under `CUDA_LAUNCH_BLOCKING=1`, the engine launch returns 700 where the C harness passes, pointing to process state (suspects: post-reboot driver, UVA collision with Zig allocator buffers, context state). Next on-node: test vLLM on a fresh node, run engine with `CUDA_LAUNCH_BLOCKING=1 CUDA_VISIBLE_DEVICES=0` at console, check `journalctl -k` for NVMe/UMA faults. Launch/NCCL env: `scripts/test-tp-nccl.sh`. |
| 12 | Device buffer caches are keyed by host pointer address | Medium | Open. `getOrAllocKvBuf`, `act_cache`, and `buf_cache` in `rocm.zig` and `cuda.zig` map host address → device buffer without invalidation; reusing a freed host address returns stale device contents. Repro in `tests/test_backend_parity.zig`: multiple SDPA shapes in one process gave ~0.2 errors that vanished in separate processes. Also neither backend uploads existing host KV, so host-populated KV (prefix-cache restore, KV import, backend switch) reads uninitialised device memory. |
| ~~13~~ | ~~oxlint not yet enforced on the large web sources~~ | ~~Fixed~~ | Chat UI and browser shell split into component trees (`src/web/*.tsx`, `web/shell.tsx`; React, now Preact via `vendor/react`), all sources removed from `.oxlintrc.json` `ignorePatterns`, `scripts/check-web-lint-scope.sh` lists build outputs only, and `src/web/app.test.tsx` mounts the real entry against a stubbed server so broken bundles fail `bun test`. |
| ~~8~~ | ~~Gemma 4 26B-A4B MoE garbled output~~ | ~~Fixed~~ | ~~expertWeightStride used dims[0]*dims[1] instead of dims[1]*dims[2]~~ |
| ~~9~~ | ~~GPT-OSS MXFP4 garbled output~~ | ~~Fixed~~ | ~~Two bugs: mxfp4_group_size=32 (should be 16 per NVIDIA spec), scale decoded as E8M0 (should be FP8 E4M3). Fixed across CPU + all 6 GPU backends (Metal/CUDA/Vulkan/WebGPU/ROCm) + host buffer sizing~~ |

<details><summary>Fixed bugs</summary>

| # | Issue | Fix |
|---|-------|-----|
| 2 | ROCm GEMV Q8_0 wrong results | Replaced dword-packed with byte-by-byte (same as CUDA) |
| 3 | Vulkan segfault on RADV NAVI31 | Descriptor buffer overflow [4]→[16] |
| 5 | Vulkan 2.7 tok/s dispatch bottleneck | Deferred dispatch with per-op descriptor sets |
| 7 | CUDA K-quant PTX spilling on sm_121 | CPU fallback with thread pool |
</details>

---

## GPU Kernel Coverage

All quantized GEMV formats are native on all 6 backends (see [KERNELS.md](KERNELS.md)). "Complete" means all kernels exist, not that every model decodes correctly (Bug 10: Qwen 3.5 outputs garbage on ROCm/Vulkan gfx1100 despite full coverage).

| Backend | Status | Notes |
|---------|:------:|-------|
| Metal | Complete | 120 pipelines (`n_pipelines` in `metal.zig`), GPTQ, paged SDPA, 1 DS4 kernel |
| CUDA | Complete | 63 kernels, fused FFN, 3 megakernels |
| Vulkan | Complete | 49 shaders, deferred dispatch |
| WebGPU | Complete | 47 shaders, lazy readback |
| ROCm | Complete | 49 kernels, GPTQ, 1 megakernel |

---

## Tried and rejected

### Metal 4 tensor-API FlashAttention (2026-10-19)

llama.cpp #29570 added a tensor-API FlashAttention kernel for F16 KV. **F16 KV attention has shipped** (see Done) via in-kernel f16 dequant in FA2 kernels; only the tensor API vehicle is rejected due to language-version constraints.

`metal::tensor` requires MSL 4.0 (`MTLCompileOptions.languageVersion`) and macOS 26. Agave compiles all shaders in one `newLibraryWithSource:` call, so raising the version breaks macOS 15 (CI `test-macos` in `.github/workflows/ci.yml`, `runs-on: macos-15`, and all users below 26). Runtime selection over a second MSL 4.0 library doubles compile time and splits the kernel set.

Not worth the cost: SDPA kernels already use FlashAttention-2 with sparse-V skipping, and `agave-bench` varies ~2x run to run (see below), preventing a demonstrable win on this hardware. Revisit at macOS 26 floor as a single-library change.

### Output-row tiling in the Metal Q8_0 GEMM (2026-10-19)

`gemm_q8_0` uses one threadgroup per output row, streaming all of X per threadgroup (at `n_out = n_in = 4096`, 4 tokens: 268 MB X vs 18 MB W). Tiling 4 rows per threadgroup (like `gemv_q8_0`'s `q8_0_nr = 4`) should cut X traffic 4x.

On M4 Pro, NR=4 was **slower at every shape**: initial median-based numbers were -3% at 1024², -8% at n_out 4096 / n_in 1024, -11% at 2048², -19% at n_out 1024 / n_in 4096, and -44% at 4096². Tiling divides grid size by NR, and M-series GPUs need threadgroups more than bandwidth savings. Reverted.

Lessons to keep:
- Runtime row counts perform worse than any fixed NR: dynamically indexing `sums[r][ti]` under a non-constant bound spills registers in Metal (slower than both NR=1 and NR=4 everywhere). Future tiling needs one kernel per NR (like `gemv_tiled.metal`).
- Re-measured after `agave-bench` switched from median to minimum (interleaved binaries, best of 3 runs each; reliable unlike the original median numbers): NR=4 is slower everywhere and degrades with size (-8.3% at 1024², -12.7% at 2048², -6.8% at n_out 4096 / n_in 1024, -18.2% at n_out 1024 / n_in 4096, -22.9% at 4096², -26.4% at 8192x4096).
- Single runs are not valid measurements on Apple silicon: the GPU selects one of two power states ~2x apart per process (see [benchmarks/README.md](../benchmarks/README.md)).

---

## Performance

| # | Issue | Status |
|---|-------|--------|
| 1 | Q4_K Metal GEMV slower than llama.cpp | Optimized, needs benchmarking |
| 2 | WebGPU decode 0.7 tok/s | Fixed, deferred buffer lifecycle + lazy readback (0.6 tok/s) |
| 3 | Gemma 4 E4B CPU prefill ~60s | Partial, MoE batched via gemvMulti |
| 4 | NVFP4 accuracy lower than MLX-4bit | Open, may be community quant quality |

---

## Roadmap

### Done

| Feature | Source |
|---------|--------|
| `--ctx-size auto` (memory-safe context fitting) | vLLM |
| xxHash prefix cache (RadixTree fast path) | vLLM |
| N-gram speculative decoding (`--spec-mode ngram`) | vLLM |
| SSM state prefix caching | vLLM |
| Async scheduler + PP overlap | vLLM |
| Profile-guided speculative decoding (adaptive K) | llama.cpp |
| Mirostat sampling (target-entropy adaptive) | llama.cpp |
| XTC sampling (`xtc_probability`, `xtc_threshold`) | llama.cpp |
| DRY sampling (n-gram repetition penalty) | llama.cpp |
| Tool/function calling (OpenAI-compatible, streaming + non-streaming) | llama.cpp |
| Logit bias support | llama.cpp |
| Zero-config P2P discovery (UDP) | Mesh-LLM |
| Downstream-first stage startup (RTT handshake) | Mesh-LLM |
| Peer RTT measurement | Mesh-LLM |
| Pre-sharded weight files (design) | Mesh-LLM |
| `agave pull` (HF Hub model download with resume) | n/a |
| Deferred dispatch (Vulkan/WebGPU single-submit) | n/a |
| All quantized GEMV kernel gaps closed (32 new kernel files) | n/a |
| MTP speculative decoding (`--spec-mode mtp`, nextn heads) | llama.cpp |
| Llama 4 architecture (iRoPE, chunked attention, top-1 MoE, temperature scaling) | n/a |
| Jump decoding (skip forward pass for deterministic grammar tokens) | vLLM |
| API prompt prefix caching (KV reuse for shared conversation prefix) | vLLM |
| Batched KV swap (TransferCallback + batchPromoteToVram) | vLLM |
| TurboQuant in SDPA kernel (sdpa_fa2_turbo) | n/a |
| Spec decode thinking budget (adaptive cooldown) | n/a |
| WebGPU buffer lifecycle fix (defer params + cache destruction) | n/a |
| WebGPU backend enabled by default | n/a |
| Apple Accelerate.framework (AMX BLAS for F32 CPU GEMV/GEMM) | n/a |
| Word-level BPE cache (skip applyBpe for recurring pretokens) | gigatoken |
| MLX-4bit SafeTensors rope_theta + vocab_size fix | n/a |
| GGUF MoE expert stride fix (dims[1]*dims[2]) | n/a |
| LoRA adapter loading (`--lora <path>`, load-time merge, all quant formats) | llama.cpp |
| Sparse GEMV (skip near-zero FFN activations, ~40% sparsity measured; CPU +21%, Metal +12%) | PowerInfer/TurboSparse |
| DeepSeek V4 Flash 0731 full support (HC, MLA, CSA/HCA, LID, hash routing; 1 Metal kernel in `ds4.metal` (turbo SDPA hd=512); dedicated CpuBackend bypass gives bit-identical `--backend cpu` / `--backend metal` output at 10.7-21.2 tok/s with suffix speculation, see [DS4_METAL_DIVERGENCE.md](DS4_METAL_DIVERGENCE.md)) | n/a |
| AWQ column-major INT4 GEMV kernel (+ nibble order fix, all 6 backends) | n/a |
| TQ1_0 ternary GEMV kernel (BitNet 1.58-bit, {-1,0,1}, 5 trits/byte, all 6 backends) | n/a |
| TQ2_0 ternary GEMV kernel (2-bit ternary, faster on AVX2, all 6 backends) | n/a |
| HQQ half-quadratic quantization (Metal/Vulkan/WebGPU/CUDA/ROCm native + CPU) | n/a |
| Scattered-row prefetch for the Qwen4Exp PLE table (`Format.prefetchRows`) | llama.cpp |
| Throughput + greedy-determinism release gate (`zig build gate`) | Atlas |
| Qwen4-Exp QSA Q/K/V batched into one `gemvMulti` dispatch (Qwen 3.5 already had it) | vLLM |
| Prefix-cache LRU eviction (`RadixTree.evictLru`); evicts at cap instead of refusing | SGLang |
| Windowed SDPA on backend fused kernel (shifted cache base); sliding-window layers read window only | llama.cpp / ggml |
| Per-head softmax stats from GPU SDPA; mixed-tier attention merges per-tier partials instead of full-sequence CPU fallback | vLLM HiSparse |
| Per-request KV sequences on Gemma 4 + scheduler slot admission (`--max-batch-size` now binds) | LM Studio / vLLM |
| Sliding-window layers store only their window (`src/kvcache/window.zig`) | SGLang |
| F16 KV attention on Metal (in-kernel dequant, `bits_k == 16`; fixed unsupported-type panic on default `--kv-type f16`) | llama.cpp |
| `agave-bench` reports the minimum, not the median, with `--warmup-ms` for the GPU clock ramp | n/a |
| `/v1/systemone` decision endpoint (noul / choice / score by logit read) | llama.cpp / vLLM / SGLang |
| Tool-call and reasoning delimiters read from the chat template, not server literals | vLLM |
| KV prefix wire format carries a header (version, geometry, RoPE bases) | llama.cpp |

### Partial

| Feature | State |
|---------|-------|
| Topology-aware auto partitioning (device cap exchange) | Partial: device cap exchange incomplete |

### High Priority

(empty, all high priority items done)

### Medium Priority

| # | Feature | Impact | Source |
|---|---------|--------|--------|
| 14 | gRPC server (HTTP/2) | Lower overhead serving, use nginx/envoy for now | vLLM |
| 33 | SWA-aware *prefix-cache* retention | Storage half shipped (`src/kvcache/window.zig` stores window only). Remaining: cross-request early freeing of shared prefix sliding-layer blocks, requiring `RadixNode.block_ids` split by layer class and actual block sharing (radix tree in `src/server/scheduler.zig` is metrics-only today, so nothing is shared to free). SGLang measured hit rate 43.8% → 60.8%, mean TTFT 1.57s → 1.07s. | SGLang |
| 34 | Per-request KV on the remaining six architectures | Gemma 4 holds up to `max_kv_slots` sequences (1 request/sequence, so `--max-batch-size` binds). The other 6 architectures report 1 via `Model.kvSlotCount` and run serially; each needs per-slot layer caches like `Gemma4Model.allocKvSlot`. | LM Studio / vLLM |
| 35 | Batched attention across slots | Slots interleave tokens (latency fairness only, same per-token throughput) without batching forward passes. Batching attention across resident sequences requires wiring the paged view first. | vLLM |

### Low Priority

| # | Feature | Source |
|---|---------|--------|
| 15 | Conditional compilation (`-Denable-<quant>`) | vLLM |
| 16 | Flash Linear Attention kernels | vLLM |
| 17 | Fused GPU rejection sampling | vLLM |
| 18 | Cross-layer KV sharing | vLLM |
| 19 | Heterogeneous TP (mixed devices) | vLLM/Exo |
| 20 | Coordinator-only nodes (`--no-worker`) | Exo |
| 21 | Demand-aware model rebalancing | Mesh-LLM |
| 22 | QUIC transport | Mesh-LLM |
| 23 | Nostr-based discovery | Mesh-LLM |
| 24 | RDMA over Thunderbolt 5 | Exo |
| 25 | Inter-model collaboration (MoM) | Mesh-LLM |
| 31 | EXL2 mixed-precision codebook (NVIDIA only) | ExLlama |

Items 26, 27, 28, 29, 30 and 32 shipped and moved to Done above.

---

## Implemented Features

| Feature | Status |
|---------|--------|
| Tensor/Pipeline parallelism (2-rank TP or PP, TCP/shm/NCCL; RCCL declared) | Working |
| Grammar-constrained decoding (GBNF + JSON schema) | Working |
| TriAttention KV eviction (norm + frequency) | Phase 1+2 |
| Speculative decoding (CLI values: auto, none, standard, ddtree, self, ngram, suffix, lookahead, mtp, medusa, eagle, eagle3, mlp, pflash, dspark, dflash2, dflash) | Working |
| CUDA fused FFN megakernels | Done |
| GPTQ SafeTensors support | Working |
| Native FP4 on Blackwell SM121 | Working |
| WebGPU Phase 2 WASM | Blocked by Zig wasm32 codegen bug (hit on 0.16 + LLVM 21; 0.17 + LLVM 22 untested) |

---

## Model Abstraction (Deferred)

All 7 chat architectures plus the DFlash2 drafter share near-identical skeletons; a `ModelBuilder` could save ~600 lines at the cost of comptime complexity. Deferred: models rarely change once working, each has unique quirks (Gemma4 scaling, Qwen DeltaNet, DeepSeek4 MLA/hyper-connections), and self-contained files debug more easily.

---

## Direct-to-VRAM Loading

> Partial: tiered KV cache via `--kv-tiers`; weight loading via cuFile is future work.

UMA targets (Apple Silicon, GB10) already use zero-copy mmap. Discrete GPUs would benefit from GPUDirect Storage (`cuFileRead`) bypassing CPU RAM; low priority since most targets are UMA.

---

## Pre-Sharded Weights

Not built (current subcommands: `pull`, `calibrate`, `update`, `schema`, `version`, `help`; no `agave shard`). Planned: `agave shard` to split GGUF by TP degree → `model-tp0.gguf`, `model-tp1.gguf` (zero init-time sharding, peak memory = shard size, auto-detect via GGUF metadata).

---

## KV Cache Quantization Methods

| Method | Rotation | FMAs (d=128) | Storage | CLI |
|--------|----------|:------------:|---------|-----|
| TurboQuant | WHT-32 | ~640 | f16 norm + packed indices | `tq2/tq3/tq4` |
| PlanarQuant | Givens 2D | 256 | same | `pq2/pq3/pq4` |
| IsoQuant | Quaternion 4D | 512 | same | `iq2/iq3/iq4` |
| RotorQuant | Cl(3,0) rotor | ~2,400 | same | `rq2/rq3/rq4` |

PlanarQuant uses ~2.5x fewer FMAs than TurboQuant. All share Lloyd-Max codebook (2.5/3.5/4.5 bpe).

---

## Build / CI

| Issue | Status |
|-------|--------|
| Golden tests need model files | By design, manual trigger |
