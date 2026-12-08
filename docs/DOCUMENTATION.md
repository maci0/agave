# Agave Documentation

Agave's docs: a tutorial that builds an inference engine up from tokens, and
reference pages for the product.

## Tutorial: LLM Inference From Scratch

A progressive tutorial series that builds understanding layer by layer:

0. [Getting Started](tutorial/00-getting-started.md): pipeline from model file to sampled text
1. [Tokens and Text](tutorial/01-tokens-and-text.md): tokenization, BPE, embedding
2. [The Transformer](tutorial/02-the-transformer.md): attention, GQA, RoPE, normalization
3. [Feed-Forward Networks](tutorial/03-feed-forward-networks.md): activations, SwiGLU, MoE
4. [Quantization](tutorial/04-quantization.md): block quant, GEMV, format selection
5. [Memory and Caching](tutorial/05-memory-and-caching.md): KV cache, PagedAttention, RadixAttention
6. [State Space Models](tutorial/06-state-space-models.md): DeltaNet, Mamba-2, hybrids
7. [Sampling](tutorial/07-sampling.md): temperature, top-k, top-p, min-p, XTC, DRY, Mirostat, logit bias, grammar
8. [Backends](tutorial/08-backends.md): CPU, CUDA, Metal, Vulkan, ROCm, WebGPU, dispatch
9. [CPU SIMD Optimization](tutorial/09-cpu-simd-optimization.md): @Vector, multi-row batching, quantized GEMV
10. [Memory Safety](tutorial/10-memory-safety.md): defer, errdefer, leak detection
11. [Metal Backend Internals](tutorial/11-metal-backend-internals.md): UMA, buffer caching, command buffers
12. [CPU Parallelism](tutorial/12-cpu-parallelism.md): futex thread pool, work-stealing, atomics
13. [Batched Dispatch and Fusion](tutorial/13-batched-dispatch-and-fusion.md): gemvMulti, fused ops, batch mode
14. [Format Conventions](tutorial/14-format-conventions.md): GGUF vs SafeTensors, tensor layout
15. [Chat Templates](tutorial/15-chat-templates.md): data-driven role markers, EOG tokens
16. [Recipe System](tutorial/16-recipe-system.md): per-model/hardware defaults, user overrides
17. [Speculative Decoding & DDTree](tutorial/17-speculative-decoding.md): `--spec-mode` values auto, none, standard, ddtree, self, ngram, suffix, lookahead, mtp (alias medusa), eagle, eagle3, mlp, pflash, dspark, dflash2 (alias dflash); `SpecMode` in `src/spec/caps.zig` has no `auto` or `medusa` variant, both normalize at parse time in `src/main.zig`
18. [Multi-Token Prediction](tutorial/18-multi-token-prediction.md): MTP heads, +1 offset norm, draft/verify loop
19. [PFlash and Block Sparse Attention](tutorial/19-pflash-and-block-sparse.md): block sparsity, speculative prefill, alpha tuning, scoring models, PFlash+DDTree composition
20. [Diffusion Language Models](tutorial/20-diffusion-lm.md): DiffusionGemma, block diffusion, uniform state diffusion, bidirectional canvas attention, confidence-based acceptance, block autoregressive chaining
21. [LoRA Adapters](tutorial/21-lora.md): load-time F32 merge of low-rank adapter weights
22. [Distributed Inference](tutorial/22-distributed-inference.md): tensor/pipeline parallelism, transport selection, device sharding
23. [Server / HTTP API](tutorial/23-server-http-api.md): HTTP request pipeline, sessions, streaming, structured output
24. [Advanced Features](tutorial/24-advanced-features.md): directional steering (CLI); SSD expert streaming (CLI); expert profiling (CLI); NLL scoring and KV checkpoint headers (library); mixed-quant splicing (tooling)

**Appendices:**
- [Troubleshooting](tutorial/appendix-troubleshooting.md): symptom → cause → fix for common inference failures
- [Mathematical Operations Reference](tutorial/appendix-math.md): dot product, softmax, GEMV, convolution
- [Compile-Time Optimization](tutorial/appendix-compile-time.md): comptime, @embedFile, lookup tables
- [Profiling and Debugging](tutorial/appendix-profiling.md): --profile flag, dispatch counters
- [Atomic Operations](tutorial/appendix-atomics.md): std.atomic.Value, memory ordering, lock-free patterns

Start here: **[Chapter 0: Getting Started](tutorial/00-getting-started.md)** (or the full [tutorial index](tutorial/README.md))

## Product Documentation

- **[HTTP API](API.md)**: server endpoints, sampling parameters, structured output, streaming
- **[Threat model](THREAT_MODEL.md)**: attack surface, trust boundaries, mitigations vs gaps
- **[Durability and recovery](DURABILITY.md)**: on-disk state inventory, RPO/RTO, conversation-store backup and restore
- **[Privacy and data handling](PRIVACY.md)**: what personal data exists, where it is stored, retention, and how to delete it
- **[Observability](OBSERVABILITY.md)**: `--serve` metrics, health endpoints, log correlation IDs, debugging path
- **[Security](../SECURITY.md)**: supported versions and vulnerability reporting
- **[Architecture](ARCHITECTURE.md)**: project structure, Design Decisions table, module reference, inference pipeline
- **[Models](MODELS.md)**: 7 supported architectures plus the DFlash2 drafter (incl. Qwen4-Exp, DeepSeek V4, DiffusionGemma), parameters, per-model details, benchmarks
- **[Kernel Status](KERNELS.md)**: per-backend kernel implementation status
- **[Megakernel System](MEGAKERNEL.md)**: three-tier megakernel architecture (fused FFN, true megakernels, composed megakernels)
- **[Benchmarks](BENCHMARKS.md)**: performance data across models, backends, and quantization types
- **[Brand](brand/README.md)**: the mark, palette, type, icon set, component variants and wording rules
- **[Contributing](CONTRIBUTING.md)**: how to add backends, models, quantization, megakernels, chat templates; [versioning & releases](CONTRIBUTING.md#versioning--releases) (0.x SemVer, changelog, deprecation, support/lifecycle)
- **[Test Matrix](TEST_MATRIX.md)**: model × backend test status and known issues
- **[DeepSeek V4 MTP Design](MTP_DESIGN.md)**: DS V4 Flash multi-token prediction design, weight names, unmeasured cost estimate
- **[DeepSeek V4 Metal Divergence](DS4_METAL_DIVERGENCE.md)**: why DS4 uses a dedicated CpuBackend for bit-identical Metal output
- **[DeepSeek V4 Benchmark](DS4_BENCHMARK.md)**: cross-engine DeepSeek V4 Flash measurements and methodology
- **[Research Ideas](RESEARCH_IDEAS.md)**: unbuilt optimization proposals with expected gains
- **[Parallelism](PARALLELISM.md)**: distributed inference: TP, PP, NCCL, transports
- **[TODO & Roadmap](TODO.md)**: bugs, roadmap, design notes
- **[Changelog](../CHANGELOG.md)**: user-facing release history (product version 0.16.1)
