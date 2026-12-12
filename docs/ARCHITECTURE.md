# Architecture

Project structure, module reference, and inference pipeline for Agave.

**Tutorial:** [Getting Started](tutorial/00-getting-started.md) | [Tutorial series](tutorial/README.md)

## Quick Start

```bash
zig build                                          # Build `agave` only (ReleaseFast, stripped)
./zig-out/bin/agave model.gguf                     # Interactive REPL
./zig-out/bin/agave model.gguf "What is 2+2?"      # Single prompt
./zig-out/bin/agave model.gguf --serve              # HTTP server (OpenAI + Anthropic API)
./zig-out/bin/agave model.gguf --quiet "Hello" > out.txt # Quiet mode (pipe-friendly)
./zig-out/bin/agave model.gguf --backend cpu        # Force CPU backend
./zig-out/bin/agave model.gguf --megakernel "Hi"    # Fused FFN megakernel (Metal/CUDA)
```

`zig build` produces one binary by default:
- `zig-out/bin/agave`: ReleaseFast, stripped (size varies with enabled models/backends)

Opt-in builds install the other binaries on demand:
- `zig build debug` (or `-Denable-debug=true`): `zig-out/bin/agave-debug`, ReleaseSafe (safety checks, leak detection)
- `zig build bench` (or `-Denable-bench=true`): `zig-out/bin/agave-bench`, ReleaseFast micro-benchmark tool (`src/micro_bench.zig`)

## Project Structure

```
agave/
├── build.zig              # Build config (ReleaseFast `agave` only; `zig build debug`/`bench` opt-in)
├── build.zig.zon          # Package metadata (zero external dependencies)
├── tsconfig.json          # Single TS program covering both web surfaces (src/web chat UI, web/ WASM shell)
├── src/
│   ├── main.zig           # CLI: arg parsing, format detection, model init, REPL, recipe application
│   ├── cli.zig            # Self-contained CLI argument parser (zero deps)
│   ├── clispec.zig        # CLI Spec 0.4 document (`agave schema`/`version`, no model loaded)
│   ├── arch.zig           # Architecture enum, detection, chat template mapping
│   ├── pull.zig           # Model download from HuggingFace Hub (agave pull <org/repo>)
│   ├── update.zig         # Release check + SHA-256-verified binary replacement (agave update)
│   ├── durable_file.zig   # Atomic tmp+fsync+rename for operator-facing artifacts
│   ├── server/
│   │   ├── server.zig     # HTTP server (OpenAI + Anthropic API + chat UI)
│   │   ├── conv_store.zig # Web-UI conversation JSON persist/restore
│   │   ├── http.zig      # HTTP/1.1 wire format: socket, request parsing, Host/Origin checks
│   │   ├── scheduler.zig  # Continuous batching request scheduler
│   │   ├── tools.zig      # Process-level tool registry (register / dispose)
│   │   ├── metrics.zig    # Prometheus metrics collector
│   │   ├── rate_limiter.zig # Token bucket rate limiter
│   │   ├── json.zig        # JSON field extraction, encoding, and form-parsing
│   │   ├── idempotency.zig # Bounded replay ledger for mutating chat routes (X-Request-Id)
│   │   └── systemone.zig  # `POST /v1/systemone`: single-logit decision reads (noul/choice/score)
│   ├── display.zig        # Rich CLI output (banner, stats, progress)
│   ├── chat_template.zig  # Data-driven chat prompt templates (ChatML, Gemma 4, Qwen35, DeepSeek V4, Llama 4)
│   ├── recipe.zig         # Optional preset configs per model/hardware/quant combo
│   ├── grammar.zig        # GBNF parser, JSON schema -> grammar converter, constrained decoding
│   ├── calibrate.zig      # TriAttention calibration subcommand (agave calibrate)
│   ├── steering.zig       # Directional steering (--dir-steering-file); activation projection
│   ├── eval.zig           # Token NLL scoring library (scoreCase; no --eval CLI yet)
│   ├── expert_profile.zig # MoE expert activation profiler (--expert-profile-out / --expert-profile-in)
│   ├── expert_cache.zig   # SSD expert LRU streaming cache (--ssd-streaming CLI)
│   ├── image_tokens.zig   # Multimodal image placeholder token IDs (shared by arch + chat_template)
│   ├── test_exports.zig   # Test bridge re-exporting backend types for out-of-tree tests
│   ├── test_stdout.zig    # Test-only fd-1 silencer for the server-mode test runner
│   ├── config.zig         # Environment variable access (AGAVE_*, HF_*, cache roots)
│   ├── dynlib.zig         # dlopen helper probing distro and Homebrew prefixes
│   ├── thread_pool.zig    # Futex-based work-stealing thread pool (one worker per physical core, pinned)
│   ├── sim_clock.zig      # Injectable wall/monotonic clock (tests, and --sim-clock-ms runs)
│   ├── perf.zig           # Performance timer utilities
│   ├── readline.zig       # Line editor for interactive REPL
│   ├── term.zig           # Terminal I/O: key parser, ANSI sequences, display width (pure Zig, no libc)
│   ├── image.zig          # PNG/PPM image decoder and resize for multimodal inference
│   ├── wasm_entry.zig     # Browser inference entry point, GGUF parsing from buffer
│   ├── micro_bench.zig    # Standalone micro-benchmark binary
│   ├── fuzz_tests.zig     # Fuzz tests (tokenizer, grammar, JSON parser, quantization)
│   ├── format/
│   │   ├── dtype.zig      # Element-type enum (DType), leaf module for ops/backend
│   │   ├── format.zig     # Format interface (getTensor, getMetaStr, ...)
│   │   ├── gguf.zig       # GGUF v2/v3 parser with mmap
│   │   ├── safetensors.zig# Multi-shard SafeTensors loader with config.json
│   │   └── json_string.zig# JSON/HTML escape and unescape codec (shared by server, SafeTensors header parser, CLI output)
│   ├── lora.zig           # LoRA adapter merge; Handle.dispose unmerges
│   ├── models/
│   │   ├── model.zig      # Model interface (forward, prefill, resetCache, cancel)
│   │   ├── gemma4.zig     # Gemma 4 (dual attention, MoE/dense variants, PLE)
│   │   ├── diffusion_gemma.zig # DiffusionGemma (block diffusion, bidirectional canvas)
│   │   ├── qwen35.zig     # Qwen 3.5 (hybrid DeltaNet SSM + attention)
│   │   ├── qwen4exp.zig   # Qwen 3.8 Flash-Next GGUF (HC, GDN sigmoid gate, QSA, n-gram PLE, 512-expert MoE)
│   │   ├── deepseek4.zig    # DeepSeek V4 Flash (HC, MLA, CSA/HCA, LID; Vulkan/WebGPU GEMV shaders; CpuBackend for rms/SDPA/HC)
│   │   ├── llama4.zig       # Llama 4 (iRoPE, chunked attention, top-1 MoE)
│   │   ├── dflash2.zig      # DFlash2 block-diffusion drafter (binds target embeddings/LM head)
│   │   ├── ds4_mtp.zig      # DeepSeek V4 MTP heads loaded from a separate safetensors file
│   │   ├── tp.zig          # CPU tensor parallelism coordinator (rank-0 only; GPU TP uses NCCL via parallel/transport.zig)
│   │   └── vision.zig       # Vision encoder (SigLIP-2, SigLIP, Qwen VL) for multimodal models
│   ├── ops/
│   │   ├── attention.zig  # Shared SDPA kernel (SIMD, sliding window, backend dispatch)
│   │   ├── sparse_attn.zig # Block sparse attention (PFlash scorer path)
│   │   ├── math.zig       # argmax, GELU, sampling (top-k/p, min-p, XTC, Mirostat, DRY)
│   │   ├── sampler_stack.zig # Per-request logit interceptor stack (LIFO dispose)
│   │   ├── ssm.zig        # SSM ops: causal conv1d, Mamba-2 recurrence, group norm+gate
│   │   ├── quant.zig      # Quantization helpers (bf16, mxfp4, fp8, iq4nl, nvfp4_st)
│   │   ├── kv_quant.zig   # KV cache quantization (f32/f16/q8_0/int8/fp8/nvfp4/nvfp4_ds_mla/turbo/planar/iso/rotor)
│   │   ├── mlx.zig        # MLX 4/6/8-bit dequant (mlxGemvRaw, mlxGemvRows, mlxEmbLookup)
│   │   ├── gptq.zig       # GPTQ INT4 GEMV kernel (row-major packed u32, per-group scales/qzeros)
│   │   ├── awq.zig        # AWQ INT4 GEMV kernel (column-major, GEMM-order nibble interleave)
│   │   ├── hqq.zig        # HQQ 4-bit GEMV kernel (uint8 2-nibble, float meta.scale/meta.zero)
│   │   ├── kv_evict.zig   # KV eviction: norm-based scoring, cache compaction
│   │   ├── paged_prefill.zig # Batched causal prefill attention over a paged KV cache (f32 KV, CPU)
│   │   └── split_attention.zig # Split-attention: CPU-GPU KV cache offloading
│   ├── backend/
│   │   ├── backend.zig    # Backend interface (gemv, rmsNorm, softmax, ...)
│   │   ├── cpu.zig        # CPU: V8 SIMD, 4-row GEMV, precomputed RoPE
│   │   ├── metal.zig      # Metal: MSL kernels, simd_sum reduction, buffer cache
│   │   ├── vulkan.zig     # Vulkan: SPIR-V shaders, subgroup reductions, buffer cache
│   │   ├── cuda.zig       # CUDA: PTX kernels from Zig, deferred execution, Driver API
│   │   ├── rocm.zig       # ROCm: HIP Runtime API, HSACO kernels, deferred execution
│   │   ├── webgpu.zig     # WebGPU: WGSL shaders, browser + native (wgpu/Dawn)
│   │   ├── weight_budget.zig # Byte-budgeted weight cache (--vram-budget; default MRU eviction)
│   │   ├── buffer_pool.zig # Exact-size free list recycling device buffers across evictions
│   │   ├── mega_compose.zig # Composable megakernel generator (ModelDesc → MSL at runtime)
│   │   ├── accelerate.zig # Apple Accelerate.framework BLAS bindings (AMX-accelerated SGEMM)
│   │   ├── objc.zig       # Objective-C runtime bridge for Metal API
│   │   └── kernels/       # Kernel source files
│   │       ├── cpu/       # CPU SIMD kernels (gemv_*.zig, sdpa.zig, softmax.zig, norm.zig, rope.zig, ...)
│   │       ├── metal/     # MSL compute shaders (incl. megakernel.metal, mega_common.metal, mega_*.metal)
│   │       ├── vulkan/    # GLSL compute shaders → compiled SPIR-V (.spv)
│   │       ├── cuda/      # Zig kernels compiled to PTX (incl. fused_ffn_q8_0.zig, mega_*.zig)
│   │       ├── rocm/      # Zig kernels compiled to HSACO via amdgcn-amdhsa target (incl. mega_*.zig)
│   │       └── webgpu/    # WGSL compute shaders
│   ├── parallel/
│   │   ├── transport.zig  # Distributed transport: TCP, POSIX shm, NCCL (RoCE RDMA)
│   │   ├── peer_link.zig  # --peers address syntax, TCP handshake, RTT probe, NCCL interop
│   │   ├── peer_discovery.zig # UDP peer discovery (LAN broadcast, auto-connect; not devices/discovery)
│   │   └── peer_auth.zig  # Shared-secret HMAC/nonce auth for TCP peer links (--peer-token)
│   ├── spec/
│   │   ├── spec_decode.zig # Speculative decoding orchestrator (draft, verify, accept)
│   │   ├── caps.zig       # Spec-mode provider table (named wait if unsatisfied)
│   │   ├── ddtree.zig     # DDTree tree construction (best-first heap, compile, walk)
│   │   ├── ngram.zig      # N-gram / suffix / lookahead (history-based, no draft model)
│   │   ├── pflash.zig     # PFlash speculative prefill (block scoring, alpha threshold)
│   │   └── dflash2.zig    # DFlash2 pure algorithm kernels (block draft + path selector)
│   ├── devices/
│   │   └── discovery.zig  # Local GPU/CPU enumeration (--list-devices, --device N; Metal via backend.listMetalDevices)
│   ├── kvcache/
│   │   ├── view.zig       # Leaf CacheBlock + PagedKvView + KvF32View + SeqBlockTable (SDPA kernels + tiered import this, not manager)
│   │   ├── manager.zig    # KV cache alloc/free, PagedKvCache, RadixTree (re-exports view types)
│   │   ├── block_allocator.zig # Block allocation for paged KV cache
│   │   ├── tiered.zig     # Tiered KV cache (VRAM + RAM + SSD)
│   │   ├── prefetch.zig   # Async block prefetching for tiered cache
│   │   ├── prefix_header.zig # Self-describing header on an exported KV prefix (geometry + RoPE, mismatch refused)
│   │   └── window.zig     # Slot placement for a sliding-window KV cache (contiguous compaction, no ring wrap)
│   ├── web/
│   │   ├── app.tsx        # Chat UI entry (Preact; SSE streaming, conversation management)
│   │   ├── app.test.tsx   # Chat UI tests (bun test)
│   │   ├── shell.test.tsx # WASM shell tests (bun test)
│   │   ├── chat/          # Chat UI state (hooks) and components
│   │   ├── ui/            # shadcn primitives, the shared Tailwind 4 theme, the icon set (icons.tsx) and the motifs both chat surfaces draw (empty state, hint chips); see docs/brand/README.md
│   │   ├── globals.d.ts   # Ambient declarations for the embedded script/style assets
│   │   ├── app.css        # Tailwind 4 entry for this surface
│   │   ├── app.js         # Generated classic script; embedded by server.zig
│   │   ├── style.css      # Generated stylesheet; embedded by server.zig
│   │   ├── body.html      # Chat UI HTML body
│   │   └── head.html      # Chat UI HTML head (meta, inlined stylesheet)
│   └── tokenizer/
│       ├── tokenizer.zig  # Tokenizer interface
│       └── bpe.zig        # BPE + SPM tokenizer with byte-level encoding
├── web/                   # Browser WASM shell (distinct from src/web server chat UI)
│   ├── index.html         # Standalone WASM demo page
│   ├── agave.ts           # Typed glue for agave.wasm (AgaveEngine)
│   ├── agave.js           # Generated classic script
│   ├── shell.tsx          # Demo page (Preact)
│   ├── use-model-loader.ts # Model fetch + parse lifecycle hook for the demo page
│   ├── load-errors.ts     # WASM error -> user-facing message mapping, shared by loader and generator
│   ├── shell.css          # Tailwind 4 entry for this surface
│   ├── shell.js           # Generated classic script
│   └── style.css          # Generated stylesheet
├── tools/                 # Offline model-prep utilities and vendored lint plugins (never linked into agave)
│   ├── gguf_io.py         # Shared GGUF header read/write for the scripts below
│   ├── dir-steering/      # Directional steering matrix builder (--dir-steering-file input)
│   ├── mixed-quant/       # Mixed-quantization expert splicer
│   ├── synth-moe/         # Dense-to-routed-MoE GGUF converter (MoE test path)
│   ├── quality-testing/   # Token NLL scoring against official outputs
│   └── oxlint/            # Vendored anti-slop oxlint plugin (see tools/README.md)
```

## Design Decisions

**Status**: accepted (current). Irreversible or high-cost choices; this table is the decision log (no `docs/adr/`). Supersede rows in place and link to the replacement.

| Decision | Choice | Why | Revisit when |
|----------|--------|-----|--------------|
| Dependencies | Zero external ML or CLI libs; pure Zig + OS GPU APIs | Hot-path control, cross-compile, no ABI churn | Platform requires a vendor SDK that cannot be `dlopen`'d |
| Backend dispatch | Tagged union + `inline else` (not vtable) | Zero indirect-call cost on every GEMV/SDPA | Dynamic plugin backends become required |
| Model dispatch | Comptime-generated vtable (`Model.from`) | Architectures differ too much for one tagged union; optional methods (EAGLE, MTP, SSM snapshot) need soft no-ops | VTable exceeds ~40 methods with half unused by most models |
| Quantization | Dequant inside kernels; no full f32 weight materialization on hot path | Bandwidth-bound decode; full dequant would dominate | A backend cannot express in-kernel dequant for a new format |
| Weight I/O | mmap GGUF (SafeTensors secondary); no full materialize at load | UMA zero-copy; peak RSS ≈ working set | Discrete-GPU direct-to-VRAM (`cuFile`) becomes common |
| KV memory model | Paged blocks + optional tiered VRAM/RAM/SSD | Prefix sharing, preemption, and demotion need non-contiguous layout | A target requires fully contiguous device-resident KV only |
| HTTP surface | OpenAI + Anthropic shapes on one server | Clients already speak both; one binary | A third incompatible protocol becomes first-class |
| Scheduling | Continuous batching scheduler; admission serialized to 1 request until per-request paged KV is wired | Model layer exposes one shared KV sequence (scalar `kv_seq_len`, one `seq_table` row); interleaving corrupts attention silently. Matches vLLM-class *interfaces* while staying correct | `Request.block_table` is plumbed through the model vtable as a per-request sequence row (raise `scheduler.max_running_requests_single_sequence`, currently 1) |
| Spec CLI aliases | Normalize at parse (`medusa` → `mtp`); no domain-enum synonyms | Call sites never re-branch on marketing names | An alias gains a divergent inference path |
| Wall clock | `sim_clock` for interval math (`monoMilli`/`monoNano`: scheduler, rate-limiter, tiered KV, peer-discovery, power-throttle, `--profile`, `agave pull` progress/retry, CLI benches) and REALTIME (`milliNow`/`nanoNow`: logs, seeds). `--sim-clock-ms <MS>` overrides at startup for one virtual timeline in CLI and `--serve` | Injectable clock isolates seed replay from host time; MONOTONIC avoids NTP skew | Multi-threaded tests need per-thread virtual clocks; `micro_bench` keeps raw MONOTONIC for real hardware |
| Device discovery `BackendKind` | `cpu/metal/cuda/rocm/vulkan` only (no `webgpu`) | `--list-devices` / TP-PP target discrete GPUs; WebGPU is one logical adapter (browser or wgpu), not multi-device topology | WebGPU multi-adapter or peer groups exist |
| Parallel transport topology | Fixed 2-rank pair (`rank 0 ↔ 1`); CLI rejects `--tp > 2` and `--pp > 2` | SHM names, `tcp_fds[0]`, and `sendBuf` peer encoding are pair-shaped; ring/tree unbuilt | Ring/tree all-reduce and multi-stage PP ship |
| Server sleep mode | Flag in `/health` only; weights stay resident | Orchestrators need an idle signal without cold-start latency | Memory pressure requires weight unload / sleep-to-disk |
| GPU missing kernels | `@panic` (fail closed), except documented cases (`embLookup`, small Metal softmax) | Silent CPU fallback hides broken builds and destroys latency | An op is proven faster on CPU on UMA (must comment why) |
| DS4 forward on every backend | `Ds4Model.computeBackend()` returns a dedicated `CpuBackend`; only `gemvBackend()` reaches GPU (Vulkan/WebGPU/CUDA) | Bypassing backend tagged union keeps DS4 bit-identical across backends; dispatch struct access shifts L1 state and ULP rounding diverges after 43 HC layers ([DS4_METAL_DIVERGENCE.md](DS4_METAL_DIVERGENCE.md)) | A backend verifies Metal/CUDA/ROCm GEMV bit-identical to CPU logits |
| `max_tokens` cap | Server: clamped to `gen_ids_buf_size` (4096) by `extractMaxGenTokens`. CLI: `--max-tokens` rejects only 0; stops when 4096-entry `gen_ids_buf` fills | Generation ID buffer caps at 4096; CLI reuses it, so unclamped values truncate instead of erroring | Bufferless streaming needs a higher cap; CLI should clamp like server rather than truncate silently |
| HTTP KV prefix blob | Unversioned f32 layout: `layer0_K\|layer0_V\|…` (not `checkpoint.KVC`) | Hot path for LMCache-style fleet transfer; uniform-dim checkpoint header cannot express dual-attn / MLA per-layer `kvd` | Wire format adds magic/version + token IDs for safe API prefix reuse |
| KV export implementors | Soft vtable stubs; Gemma4 only today | Avoids forcing every arch to stub; 501 when unsupported | A second architecture needs fleet KV transfer |
| KV import vs prefix cache | Import clears `cached_prompt_ids`, sets `kv_valid` | Blob carries no token IDs; keeping old IDs lies to `/info` and prefix matching | Blob (or sidecar) carries prompt token IDs so API `reset=true` skips re-prefill |
| Vision vs KV prefix cache | `prefixCacheApplies` gates reads; `Server.publishCachedPromptIds` gates writes. Requests with `n_visual > 0` neither read nor publish the memo | Memo keys on token IDs alone and image placeholders share IDs across images; publishing a vision prompt would leak its picture into a later text request's KV cache. Single write entry point prevents guard drift | Image embeddings become part of the memo key |

## The Inference Pipeline

Running `agave model.gguf "Hello"`:

```
1. LOAD        model.gguf → mmap → Format interface
2. DETECT      "general.architecture" = "gemma4" → Gemma4Model
3. BACKEND     macOS → Metal GPU (auto), --backend cpu → CPU fallback
4. RECIPE      Match arch + backend + quant → apply proven defaults
5. TEMPLATE    arch → ChatTemplate → format prompt with role markers
6. TOKENIZE    formatted prompt → [BOS, 15496, ...] (BPE/SPM encode)
7. PREFILL     model.prefill(prompt_tokens) → fills KV cache (batched)
8. GENERATE    Loop: next = model.forward(last) → sample/argmax → decode → print
9. STATS       "5 tok, 10.4 tok/s, prefill 200ms, gen 480ms"
```

## Module Reference

### Format (`src/format/`)

| Method | Description |
|--------|-------------|
| `getTensor(name)` | Look up tensor by name → `{data_ptr, dtype, dims}` |
| `getMetaStr(key)` | String metadata (architecture name, model name) |
| `getMetaU32(key)` | Integer metadata (num_layers, hidden_size) |
| `getMetaF32(key)` | Float metadata (rope_theta, rms_norm_eps) |
| `getVocab()` | Tokenizer vocabulary array |
| `getMerges()` | BPE merge rules array |
| `layerTensor(li, suffix)` | Shorthand for `getTensor("blk.{li}.{suffix}")` |

### Backend (`src/backend/`)

| Operation | Description | Hot path? |
|-----------|-------------|-----------|
| **Core** | | |
| `gemv(x, W, y, n, k)` | y = W @ x with dequantization | Yes (95% of time) |
| `gemm(x, W, y, n_tok, n_out, n_in)` | Batched matrix multiply (prefill, BF16 on Metal) | Prefill only |
| `rmsNorm(in, w, out, n, eps)` | RMS normalization | Yes |
| `sdpa(q, keys, vals, ...)` | Scaled dot-product attention | Yes |
| `softmax(data, n)` | In-place softmax | Yes |
| `rope(x, pos, nh, hd, rd, θ)` | Rotary position encoding | Yes |
| `silu(in, out, n)` | SiLU activation | Yes |
| `gelu(in, out, n)` | GELU activation | Yes |
| `add(a, b, out, n)` | Element-wise add | Yes |
| `mul(a, b, out, n)` | Element-wise multiply | Yes |
| `l2Norm(x, n, eps)` | L2 normalization (DeltaNet) | Yes |
| `embLookup(table, id, out, d)` | Embedding with dequant | Once per token |
| **Fused** | | |
| `addRmsNorm(a, b, w, out, n, eps)` | Fused add + RMS norm | Yes |
| `siluMul(a, b, out, n)` | Fused SiLU(a) × b (SwiGLU gate) | Yes |
| `geluMul(a, b, out, n)` | Fused GELU(a) × b (Gemma FFN) | Yes |
| `sigmoidMul(data, gate, n)` | In-place data × sigmoid(gate) | Yes |
| `addScaled(src, dst, scale, n)` | dst += src × scale (MoE accumulation) | Yes |
| **Batched (prefill)** | | |
| `rmsNormBatched(in, w, out, n_tok, dim, eps)` | Per-row RMS norm for n_tok rows | Prefill only |
| `ropeBatched(x, positions, n_tok, ...)` | RoPE for n_tok vectors | Prefill only |
| `sdpaPrefill(q, k, v, ...)` | Causal self-attention for n_tok tokens | Prefill only |
| `gemvMulti(x, ops, k)` | Batched GEMV dispatch (fused kernel launch) | Yes |
| **Specialized** | | |
| `gemvT(x, W, y, out_dim, in_dim)` | Transposed GEMV for Q8_0 3D weights (MLA) | Yes |
| `gemvNvfp4St(x, w, scale, y, n, k)` | NVFP4 SafeTensors GEMV (separate scale tensor) | Yes |
| `gemvMlxQ(x, w, scales, biases, y, n, k, bits, group_size)` | MLX affine quantized GEMV (2/4/6/8-bit, variable group_size) | Yes |
| `gemvMxfp4St(x, w, scale, y, n, k, gs, sf)` | MXFP4 SafeTensors GEMV | Yes |
| `rmsNormMulti(data, w, n_heads, hd, eps)` | Per-head RMS norm (QK norm) | Yes |
| `deinterleave(in, out_a, out_b, stride, n)` | Split interleaved Q/K pairs | Yes |
| `splitQGate(qg, q, g, hd, nh)` | Split concatenated Q+gate (Qwen3.5) | Yes |
| `deltaNet(...)` | DeltaNet SSM recurrence | Yes |
| `sdpaWithStats(q, keys, vals, ..., max, sum)` | SDPA returning softmax stats (split-attention) | Yes |
| `sdpaPaged(q, page_table, kv_pool, ...)` | Paged SDPA with block table indirection (256-token blocks) | Yes |
| **Infrastructure** | | |
| `sync()` | Flush GPU work | At sync points |
| `beginBatch()` / `endBatch()` | Suppress/restore GPU memory barriers | GPU only |
| `backendInfo()` | Device name, VRAM, library version | Init only |

### Chat Templates (`src/chat_template.zig`)

| Preset | Models | EOG Tokens | Notes |
|--------|--------|------------|-------|
| `chatml` | fallback for archs with no specific template | `<\|im_end\|>`, `<\|endoftext\|>` | Standard ChatML |
| `qwen35` | Qwen 3.5 | `<\|im_end\|>`, `<\|endoftext\|>` | ChatML + `<think>\n\n</think>\n\n` generation prefix (disables reasoning) |
| `gemma4` | Gemma 4 | `<turn\|>`, `<eos>`, `<channel\|>`, `<\|endoftext\|>`, `<\|end\|>` | `<\|channel>0\n<channel\|>` generation prefix |
| `llama4` | Llama 4 | `<\|eot\|>`, `<\|end_of_text\|>` | Default system prompt |
| `deepseek4` | DeepSeek V4 | `<｜end▁of▁sentence｜>`, `<｜User｜>` | BOS prefix, `</think>` generation prefix |

### Recipes (`src/recipe.zig`)

| Recipe | Arch | Backend | Key Defaults |
|--------|------|---------|--------------|
| Qwen3.5 Q4 Metal | qwen3* | Metal | temp=0.6, top_p=0.9, repeat=1.1 |
| Gemma Q4 Metal | gemma* | Metal | temp=0.7, top_p=0.95 |
| CPU generic | any | CPU | max_tokens=256, ctx=2048 |

User CLI flags always override recipe defaults.

### Server (`src/server/`)

Activated via `--serve` (default port 49453, override with `--port`); serves OpenAI- and Anthropic-compatible APIs, health, metrics, and a built-in chat UI (`src/web/`). `server.zig` owns routes, auth policy, and response bodies; `http.zig` owns stateless HTTP/1.1 wire format (socket, request parsing, header lookup, Host/Origin checks, response header constants). `scheduler.zig` provides continuous batching, `rate_limiter.zig` token-bucket rate limiting, and `metrics.zig` Prometheus telemetry.

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/v1/chat/completions` | POST | Chat completions (streaming SSE or batch) |
| `/v1/completions` | POST | Text completions |
| `/v1/responses` | POST | Responses API |
| `/v1/messages` | POST | Anthropic Messages API format |
| `/v1/models` | GET | List available models |
| `/v1/chat/regenerate` | POST | Regenerate last assistant response |
| `/v1/conversations` | GET/POST | List or create conversations (persisted to `--conv-store`) |
| `/v1/tokenize` | POST | Count tokens in text |
| `/v1/detokenize` | POST | Detokenize token IDs to text |
| `/v1/chat` | POST | Built-in chat web UI endpoint |
| `/v1/embeddings` | POST | Text embeddings (501 stub) |
| `/v1/kv_cache` | GET/POST | KV prefix export/import |
| `/v1/kv_cache/info` | GET | KV cache metadata |
| `/health` | GET | Health check |
| `/ready` | GET | Readiness check (model loaded) |
| `/metrics` | GET | Prometheus metrics (tokens/s, latency, queue depth, `agave_ready`) |

**Sampling parameters** (chat/completions request body):
- `temperature`: sampling temperature (0 = greedy)
- `top_k`: top-K filtering
- `top_p`: nucleus sampling threshold
- `min_p`: minimum probability cutoff
- `frequency_penalty`: penalize tokens by frequency in generated text
- `presence_penalty`: penalize tokens already in generated text
- `repetition_penalty`: multiplicative repetition penalty
- `seed`: deterministic sampling seed
- `stop`: stop sequences (string or array)
- `xtc_probability`: XTC sampling probability
- `xtc_threshold`: XTC sampling threshold
- `dry_multiplier`: DRY n-gram repetition penalty multiplier (0 = disabled)
- `dry_allowed_length`: DRY minimum n-gram length before penalty applies
- `mirostat`: Mirostat mode (0 = disabled, 2 = Mirostat 2.0)
- `mirostat_tau`: Mirostat target entropy
- `mirostat_eta`: Mirostat learning rate
- `logit_bias`: token ID to bias map (e.g. `{"123": 5.0}`)
- `logprobs`: return output token log probabilities
- `top_logprobs`: number of top log probabilities per token
- `grammar`: GBNF grammar string for constrained decoding
- `json_schema`: JSON Schema object for structured output (converted to GBNF)
- `tools`: OpenAI-compatible tool/function definitions array
- `tool_choice`: tool selection mode (`"auto"`, `"required"`, `"none"`)

**Tool/function calling**: OpenAI-compatible via system-prompt injection (`tools`) and `<tool_call>` output parsing (multiple tool calls per response supported); controlled by `tool_choice` (`"auto"`, `"required"`, `"none"`).

### Shared Ops (`src/ops/`)

| Function | File | Description |
|----------|------|-------------|
| `scaledDotProductAttention` | attention.zig | Full SDPA with KV cache, GQA, sliding window |
| `sampleToken` | math.zig | Temperature + top-k + top-p nucleus sampling |
| `Stack.apply` | sampler_stack.zig | Ordered logit interceptors; `dispose` clears LIFO |
| `causalConv1dSilu` | ssm.zig | Causal conv1d with ring buffer + SiLU |
| `mamba2Recurrence` | ssm.zig | Mamba-2 per-head state update + output |
| `groupRmsNormSiluGate` | ssm.zig | Group RMS norm followed by SiLU gate |
| `expertWeightStride` | model.zig | Byte stride between experts in packed weights |

### Grammar (`src/grammar.zig`)

Constrained decoding via `--grammar <file.gbnf>`, `--json-schema <schema>`, or server API `grammar` / `json_schema` parameters:

| Component | Description |
|-----------|-------------|
| GBNF Parser | Parses GBNF strings into rule sets (alternation, repetition, character classes) |
| JSON Schema Converter | Converts JSON Schema objects to GBNF grammars |
| Decoding State Machine | Tracks valid next-token sets and masks logits during generation |

### WASM (`src/wasm_entry.zig`)

WebAssembly browser entry point: parses GGUF from an in-memory buffer on CPU only (no GPU in wasm32 freestanding). JS glue (`web/agave.ts`) exposes `AgaveEngine`, typed `AgaveError` codes, state properties (`ready`, `hasModel`, `initMessage`), streaming `fetchModel()`, and `loadModel()`. `agave_free` owns the model buffer passed to `agave_init`. Forward-pass inference is blocked by a Zig wasm32 codegen bug (first hit on 0.16 + LLVM 21; 0.17 + LLVM 22 untested); init, parse, and tokenize work.

### Speculative Decoding (`src/spec/`)

CLI generation only. `--serve` routes requests through the continuous-batching scheduler (no draft/verify loop), so `--draft-model` and `--spec-mode` have no effect there; the server logs a startup warning when a draft model is loaded.

Modes via `--spec-mode` (including `auto`, `none`, and `medusa` alias for `mtp`):

| Module | Description |
|--------|-------------|
| `spec_decode.zig` | Orchestrator: all draft/verify modes, adaptive K, FR-Spec masking, EAGLE/MLP/Lookahead drafting, DSpark confidence trim, DFlash2 ingest |
| `caps.zig` | Per-mode provider requirements; missing provider is a named wait, not a crash in `forward_tree` |
| `ddtree.zig` | DDTree tree construction: best-first heap, compile, acceptance walk |
| `ngram.zig` | N-gram, SharedNgramPool (cross-request pool type; server slots only clear it, never speculate), SuffixState (10k per-request cache), LookaheadState (Jacobi) |
| `pflash.zig` | PFlash speculative prefill: block scoring, alpha-threshold selection, compressed prefill |
| `dflash2.zig` | DFlash2 block-diffusion draft kernels (parallel block + candidate path selector); model wrapper is `src/models/dflash2.zig` |

| Backend Kernel | Description |
|----------------|-------------|
| `sdpa_tree.zig` | Tree-masked SDPA: ancestor bitmask attention for tree verification |

**Mode summary:**

| `--spec-mode` | Draft source | Draft model required? |
|---|---|---|
| `auto` | DDTree with `--draft-model`, else n-gram | Conditional |
| `none` | No speculative decoding | No |
| `standard` | Separate draft model, greedy | Optional (self-draft) |
| `ddtree` | Separate draft model, tree-based | Optional (self-draft) |
| `self` | Target model with layer skip | No |
| `ngram` | Output history ring buffer | No |
| `suffix` | Per-request suffix cache (10k tokens) | No |
| `lookahead` | Jacobi parallel branch exploration | No |
| `mtp` | Built-in MTP prediction heads | MTP heads (`waiting for mtp` if missing) |
| `medusa` | Built-in Medusa MLP heads (MTP alias) | MTP heads |
| `eagle` | Hidden-state conditioned draft (chained) | Yes (`waiting for draft`) |
| `eagle3` | Pre-output-norm hidden-state conditioned draft | Yes (`waiting for draft`) |
| `mlp` | Hidden-state conditioned draft (frozen) | Yes (`waiting for draft`) |
| `pflash` | Block-scored speculative prefill | Yes: `--draft-model` or `--pflash-scorer` (`waiting for draft` if neither is set) |
| `dspark` | Confidence-scheduled verification (any drafter) | Optional |
| `dflash2` | Block-diffusion parallel drafter (`dflash` alias) | Yes (`waiting for draft`) |

EAGLE uses target vtable methods `get_hidden_state` + `eagle_forward` to pass the last residual hidden state to the draft model. FR-Spec (`--spec-token-map`) restricts draft logits to a frequency-ranked token subset. DSpark (Cheng et al., 2026) applies confidence-scheduled verification on any drafter: `dsparkTrimDraft()` in `spec_decode.zig` uses per-position acceptance history as a survival-probability proxy to trim verification blocks to tokens with positive expected return.

### Block Sparse Attention (`src/ops/sparse_attn.zig`)

BigBird-style block sparsity for long context, reducing attention from O(n²) to O(n) by computing QK dot products only for attended block pairs.

**Sparsity pattern:**

```
Blocks:   [0] [1] [2] [3] [4] [5] [6] [7]
Query 0:  G   G   W               W         G = global block (attends all)
Query 1:  G   G   W   W   W                 W = sliding window block
Query 2:  G   G   W   W   W   W             . = masked (not computed)
Query 3:  G   G       W   W   W   W
Query 4:  G   G           W   W   W   W
```

- **Global blocks**: first N blocks attend to and are attended by all blocks (BOS, task prefix, system prompt).
- **Sliding window**: each block attends to ±window neighboring blocks for local context.

The CPU SDPA kernel in `sparse_attn.zig` skips masked block pairs (~98% fewer dot products for 128K tokens, block size 64, window 2).

### PFlash: Speculative Prefill (`src/spec/pflash.zig`)

Accelerates long-prompt prefill (128K+ tokens): a cheap scorer model selects high-information KV blocks, and only those run through the full target model.

**Pipeline:**

```
Prompt (128K tokens)
    |
    v
Scorer model runs forward pass
(block-sparse attention, O(n) cost)
    |
    v
Score each KV block: [0.1, 0.9, 0.2, 0.8, 0.3, 0.7, 0.1, 0.85, ...]
    |
    v
Adaptive threshold: keep block if score > alpha * mean(scores)
[    ##       ##        ##  ##  ]  <- selected (~5-15% of blocks)
    |
    v
Target model prefills compressed prompt (~6-13K tokens)
    |
    v
DDTree speculative decode -> output tokens
```

- **Adaptive threshold**: keeps blocks above `alpha * mean(block_scores)` instead of fixed top-K, adapting to prompt density (more blocks for dense technical content, fewer for sparse narrative) without per-length K tuning.
- **Composability**: `--spec-mode pflash` fills the KV cache via PFlash prefill, then runs DDTree speculative decode.
- **Scorer model**: defaults to `--draft-model`; pass a smaller `--pflash-scorer` for higher throughput (only block ranking matters, not token quality).

**CLI parameters:**

| Flag | Default | Description |
|------|---------|-------------|
| `--spec-mode pflash` | n/a | Activate PFlash prefill (requires `--draft-model`) |
| `--pflash-alpha` | 0.85 | Block selection threshold multiplier |
| `--pflash-block-size` | 64 | Block size in tokens |
| `--pflash-scorer` | (draft model) | Separate model for block scoring |

### Distributed Inference (`src/parallel/`)

| Module | Description |
|--------|-------------|
| `transport.zig` | Transport layer: TCP (cross-node), POSIX shm (same-node zero-copy), NCCL (GPU-optimized RoCE RDMA) |

**Modes**: Tensor Parallelism (`--tp 2`) and Pipeline Parallelism (`--pp 2`) on a 2-rank pair; Disaggregated Prefill/Decode (`--disagg`). Hybrid TP+PP (`--tp 2 --pp 2`) does not launch (TP transport skipped when `pp_degree > 1`; see [PARALLELISM.md](PARALLELISM.md)). Auto-selects shm for localhost, tcp otherwise; NCCL via `--transport nccl` (runtime `dlopen("libnccl.so.2")`, no compile-time deps). Device-pointer allReduceAdd passes GPU activation cache pointers directly to NCCL when dirty on device.

### Quantization Types

| DType | Bits/val | Block | Models |
|-------|----------|-------|--------|
| `f32` | 32 | 1 | Reference |
| `f16` | 16 | 1 | Embeddings |
| `bf16` | 16 | 1 | SafeTensors weights, SSM layers |
| `q8_0` | 8.5 | 32 | General |
| `q6_k` | 6.6 | 256 | General |
| `q5_k` | 5.5 | 256 | General |
| `q4_k` | 4.8 | 256 | General |
| `q4_0` | 4.5 | 32 | General |
| `q4_1` | 5.0 | 32 | General |
| `q3_k` | 3.4 | 256 | Compact |
| `q2_k` | 2.6 | 256 | Ultra-compact |
| `iq4_nl` | 4.5 | 32 | CPU-optimized (lookup table) |
| `iq4_xs` | 4.3 | 256 | CPU-optimized (super-block) |
| `fp8_e4m3` | 8 | 1 | KV cache, weights |
| `fp8_e5m2` | 8 | 1 | Weights only |
| `nvfp4` | 4.25 | 16 | Blackwell+ (GGUF) |
| `mxfp4` | 4.25 | 32 | Microscaled FP4 |
| `tq1_0` | 1.7 | 256 | Ternary {-1,0,+1}, base-3 packed (5 trits/byte), all 6 backends |
| `tq2_0` | 2.0 | 256 | Ternary {-1,0,+1}, 2-bit packed (4 values/byte), all 6 backends |
| `mlx_q` | 4-8 | 64 | MLX models (affine: scale × uint + bias) |
| `gptq` | 4.25 | 32-128 | GPTQ INT4 (row-major packed u32, per-group scales/qzeros) |
| `awq` | 4.25 | 32-128 | AWQ INT4 (column-major packed u32, GEMM-order interleave [0,2,4,6,1,3,5,7]) |
| `hqq` | 4.0 | 64 | HQQ INT4 (uint8 2-nibble packed, float meta.scale/meta.zero), native on all 6 backends |

**KV Cache Quantization Types** (see `src/ops/kv_quant.zig`):

| KvQuantType | Bits/val | Notes |
|-------------|----------|-------|
| `f32` | 32 | Full precision |
| `f16` | 16 | Half precision |
| `q8_0` | 8.5 | Block-quantized |
| `int8` | 9 | Symmetric INT8 |
| `fp8_e4m3` | 8 | FP8 E4M3 |
| `nvfp4` | 4.5 | NVFP4 microscaled |
| `nvfp4_ds_mla` | 5.94 | DeepSeek MLA: NVFP4 on 448 NoPE dims, f16 on 64 RoPE dims (380 B/token) |
| `turbo2` | 2.5 | TurboQuant 2-bit (WHT-32 + Lloyd-Max codebook) |
| `turbo3` | 3.5 | TurboQuant 3-bit (WHT-32 + Lloyd-Max codebook) |
| `turbo4` | 4.5 | TurboQuant 4-bit (WHT-32 + Lloyd-Max codebook) |
| `pq2` | 2.5 | PlanarQuant 2-bit (Givens 2D rotation, 256 FMAs per block) |
| `pq3` | 3.5 | PlanarQuant 3-bit (Givens 2D rotation, 256 FMAs per block) |
| `pq4` | 4.5 | PlanarQuant 4-bit (Givens 2D rotation, 256 FMAs per block) |
| `iq2` | 2.5 | IsoQuant 2-bit (quaternion 4D rotation, 512 FMAs per block) |
| `iq3` | 3.5 | IsoQuant 3-bit (quaternion 4D rotation, 512 FMAs per block) |
| `iq4` | 4.5 | IsoQuant 4-bit (quaternion 4D rotation, 512 FMAs per block) |
| `rq2` | 2.5 | RotorQuant 2-bit (Cl(3,0) rotor 3D rotation, ~2400 FMAs per block) |
| `rq3` | 3.5 | RotorQuant 3-bit (Cl(3,0) rotor 3D rotation, ~2400 FMAs per block) |
| `rq4` | 4.5 | RotorQuant 4-bit (Cl(3,0) rotor 3D rotation, ~2400 FMAs per block) |

**TurboQuant+:**
- **`turbo` preset** (`--kv-type turbo`): asymmetric K=q8\_0, V=turbo4 (protects K attention routing; 3.8x V compression).
- **Boundary V protection**: keeps first and last 2 layers at f16 V automatically.
- **Sparse V dequantization**: SDPA kernels dequantize V blocks on the fly inside the attention loop.
- **Native GPU SDPA kernels**: fused TurboQuant dequantization on Metal, CUDA, Vulkan, and ROCm.

**Tiered KV cache and split-attention** (`src/ops/split_attention.zig`, `--kv-tiers vram+ram`): partitions KV blocks between GPU VRAM and CPU RAM.
- **Fast path**: all blocks on GPU dispatches one `be.sdpa()` with zero overhead.
- **Mixed path**: GPU SDPA with softmax stats runs concurrently with thread-pool CPU SDPA, merged exactly via [FlashAttention-2 (Dao, 2023)](https://arxiv.org/abs/2307.08691) online softmax correction.
- **CPU-only path**: runs CPU SDPA on the thread pool when all blocks are offloaded.

Split-attention SDPA is incomplete: every architecture tiers blocks but computes SDPA against the first block only, so `main.zig` warns at startup that long-sequence output may be wrong.

**Paged KV cache and paged SDPA** (`src/kvcache/view.zig`, `src/kvcache/manager.zig`, `src/backend/kernels/cpu/sdpa.zig`):
- 256-token blocks managed by `PagedKvCache`, `RadixTree` prefix sharing, and `BlockAllocator`.
- `PagedKvView` (`view.zig`) maps logical token positions to physical blocks; kernels and `backend.zig` import leaf types from `view.zig`, which `manager.zig` re-exports.
- `sdpaPagedHeads` parallelizes paged attention across heads on the thread pool. Every backend implements `sdpaPaged()` natively; GPU paths gather scattered host blocks (kept in CPU-visible memory for prefix sharing and tier demotion) into a flat staging buffer, then run a GPU paged SDPA kernel (no silent CPU compute fallback).

### KV Cache Eviction

Gemma 4 only (`gemma4.zig` holds `kv_eviction_budget`; `ModelStorage.initFromArch` drops the budget on other architectures, leaving flags inert). Compresses the cache in-place when context exceeds `--kv-budget`:

| Policy | Flag | Calibration | Description |
|--------|------|:-----------:|-------------|
| **Norm** | `--kv-eviction norm` | No | Evicts entries with smallest K vector L2 norm |
| **Tri** | `--kv-eviction tri` | Yes (`.cal` file) | Trigonometric frequency-domain scoring ([TriAttention (Mao et al., 2025)](https://arxiv.org/abs/2604.04921)) |

- **Shared rules**: never evicts the first 4 attention-sink positions; always retains the most recent window; runs every 128 tokens past `--kv-budget`.
- **Calibration (`agave calibrate`)**: `tri` requires per-head Q/K frequency stats in a `.cal` file alongside the model (`agave calibrate model.gguf`). Projects pseudo-random vectors (fixed seed, `--tokens N` per layer) through each layer's Q weights to record center norm, center phase, expected norm, and concentration (no prompt tokenization).
- **Stacking with TurboQuant**: eviction reduces entry count while TurboQuant reduces bits per entry (~40x combined KV memory reduction vs f16 baseline).

## Vision / Multimodal

Implemented in `src/models/vision.zig` with three encoder variants auto-detected at init from mmproj GGUF tensor names.

### Encoder Architectures

**Gemma 4 [SigLIP-2 (Tschannen et al., 2025)](https://arxiv.org/abs/2502.14786)** (`gemma4_siglip2`):
- 768x768 input, 16x16 patches -> 2304 patches, 3x3 average pooling -> 256 output tokens.
- Conv2D patch embedding (no bias), learned 2D position encoding `[embd_dim, max_pos, 2]`.
- ViT blocks: per-head QK RMSNorm, post-attention/FFN RMSNorm, SwiGLU FFN.
- Input standardization (`scale * x + bias`, replacing CLIP mean/std); single linear projection (`mm.input_projection.weight`) to LLM hidden dim.

- 896x896 input, 14x14 patches -> 4096 patches, no spatial merge.
- Conv2D patch embedding (with bias), learned 1D position embedding `[embd_dim, n_patches]`.
- ViT blocks: LayerNorm (with bias), GELU FFN (up+down, no gate), no QK norms.
- Post-encoder LayerNorm (`v.post_ln`), then `mm.soft_emb_norm` + `mm.input_projection`.

**Qwen VL** (`qwen_vl`):
- Dual Conv2D patch embedding (with bias), learned 1D position embedding.
- ViT blocks: fused QKV projection, LayerNorm (with bias), GELU FFN, no QK norms.
- Post-encoder LayerNorm (`v.post_ln`), then 4x MLP merge projector (`mm.0` + GELU + `mm.2`) -> n\_patches/4 output tokens.
- ViT RoPE: 2D `rotate_half` (height then width), not llama.cpp 4-section M-RoPE, theta=10000.

### Vision Pipeline

```
1. PREPROCESS    decode image -> resize to encoder input size -> normalize pixels
2. PATCH EMBED   Conv2D: [H, W, 3] -> [n_patches, embd_dim]
3. POS EMBED     add learned position embeddings (1D or 2D depending on variant)
4. VIT BLOCKS    N transformer blocks: LayerNorm/RMSNorm -> SDPA -> FFN -> residuals
5. POOL          spatial merge (Gemma 4: 3x3 avg pool, Qwen VL: 4x MLP)
6. STANDARDIZE   input standardization (Gemma 4 only: scale * x + bias)
7. PROJECT       linear projection to LLM hidden dimension
8. NORMALIZE     RMSNorm / soft_emb_norm on projected tokens
```

### LLM Integration

Gemma 4 injects vision tokens via `forwardImageBatch`: image embeddings replace placeholder tokens, then a dedicated forward pass runs with **non-causal (bidirectional) attention** (image tokens attend to all other image tokens without a causal mask). Subsequent text tokens attend to the populated image KV cache causally.
