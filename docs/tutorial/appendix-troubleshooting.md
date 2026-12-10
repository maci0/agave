# Appendix: Troubleshooting

**Time:** ~10 min

> After this appendix you can diagnose common inference failures from symptoms to likely causes.

Inference failures usually take four forms: OOM exit, wrong or degenerate text, unexpected hardware path, or hung multi-process runs (distributed ranks, HTTP clients). Each entry maps an observed symptom to the responsible subsystem and the chapter or doc covering it. Several severe bugs (missing GPU sync, format mismatches) are **silent** (Chapter 0): no error or crash, only wrong or slow output.

## Symptom → Likely Cause → What to Check

### 1. Out of memory / context too large

**Symptom:** Process is killed or exits with an allocation failure at load time or mid-generation.

**Likely cause:** Combined memory from quantized weights (fixed), **KV cache** (grows with context length; shrinks only via eviction, Chapter 5), and CLI scratch buffers (larger batch sizes, higher `--tp`/`--pp` degree) exceeds RAM or VRAM.

**What to check:** Chapter 5 (KV cache sizing and eviction) and `--ctx-size auto` in product docs (fits context window to available memory instead of failing at a fixed size).

### 2. Garbage output

**Symptom:** Model loads and generates without error, producing nonsensical, repetitive, or unrelated text.

**Likely cause:** Usually a **silent correctness failure**: missing GPU **sync** before CPU reads logits (Chapter 0), GGUF/SafeTensors convention mismatch (Chapter 14), RoPE (rotary position embedding) parameter read from the wrong metadata key, or quantization block misinterpretation (e.g., reading Q4_K as Q4_0).

**What to check:** Chapter 0 (sync-before-argmax gotcha), Chapter 14 (format differences, checklist, and `rope_theta` metadata nesting note), and Chapter 4 (block quantization layout).

### 3. Backend selection confusion

**Symptom:** `--backend` appears ignored, or Agave silently runs on a slower backend (e.g., CPU despite a GPU).

**Likely cause:** Without `--backend`, Agave auto-selects by platform priority (Metal on Apple Silicon, CUDA then Vulkan on Linux+NVIDIA, etc.) and falls back silently if init fails.

**What to check:** Chapter 8 (backend dispatcher and platform fallback table). Verify the active backend in the startup banner (`Backend: ...`) or JSON `backend` field, not the end-of-run stats line (token counts and timing only).

### 4. Quantization quality artifacts

**Symptom:** Quantized output differs slightly from full precision, or two quant types disagree.

**Likely cause:** Expected bit-width accuracy loss vs. an actual bug (wrong block size or scale/zero-point math).

**What to check:** Chapter 4 (block quantization and expected accuracy) and `docs/TEST_MATRIX.md` (KV quantization and cross-converter baseline tables).

### 5. GGUF vs SafeTensors mismatch

**Symptom:** Same model loaded as GGUF vs. SafeTensors differs in output quality (one coherent, one garbage or subtly wrong).

**Likely cause:** Formats disagree on tensor split order, GQA (grouped-query attention) head mapping, dimension order, and init-time tensor conversion; applying one format's convention to the other silently corrupts output.

**What to check:** Chapter 14 (format checklist and GGUF-vs-SafeTensors equivalence test pattern).

### 6. GLM-4 degenerate output

**Symptom:** GLM-4.7 Flash produces repetitive or incoherent tokens on any backend.

**Likely cause:** Known broken GGUF conversion, not an Agave bug; the same GGUF reproduces the failure in llama.cpp.

**What to check:** `docs/TEST_MATRIX.md` (Known Issues section) for status and workarounds before debugging Agave.

### 7. Distributed hang

**Symptom:** `--pp` or `--disagg` starts but never produces a token; all ranks block indefinitely. (`--tp > 1` fails fast at startup with an explicit error per Chapter 22 because tensor-parallel all-reduce is not wired up yet.)

**Likely cause:** Collectives (KV transfer for `--pp`, prefill/decode handoff for `--disagg`) wait for all participating ranks, so rank/world-size mismatches, unreachable peers, or mismatched transports (TCP vs. shared memory vs. NCCL) hang silently.

**What to check:** Chapter 22 (pipeline parallelism, disaggregated prefill/decode, and CLI-reachable paths) and `docs/PARALLELISM.md` (transport selection and peer addresses).

### 8. Server errors

**Symptom:** `--serve` HTTP requests return errors or hang.

**Likely cause:** Malformed JSON rejected by the hand-rolled parser, missing/wrong bearer token when `--api-key` is set, or exhausted connection/scheduler batch slots (new connections past the limit return `503` instead of queuing, Chapter 23).

**What to check:** Chapter 23 (request lifecycle: parsing, continuous batching, admission) and `docs/API.md` (per-endpoint request schema).

### Code Flow

```mermaid
flowchart TD
  classDef setup fill:#e2e5e8,stroke:#5f7480,color:#25333a
  classDef sync fill:#d0dac9,stroke:#7d9b6a,color:#2f3f26
  classDef success fill:#a9ba9e,stroke:#5f7f4c,color:#1e2b18

  Symptom["observe symptom"]:::setup --> Classify["classify failure domain"]:::sync
  Classify --> Trace["trace to subsystem"]:::sync
  Trace --> Link["link chapter or product doc"]:::sync
  Link --> Fix["apply fix or workaround"]:::success
```

## Gotchas

- **Successful backend fallback is silent.** If the preferred backend fails to initialize, Agave tries the next fallback (Chapter 8) without error. Check the startup banner or JSON `backend` field; the end-of-run stats line reports only token counts and timing.
- **Metal pipeline creation fails silently past 32 KB threadgroup memory.** Kernels whose combined threadgroup memory (`q_local + kv_block + out_acc + scores + shared`) exceeds 32 KB fail to build; without `makePipeline` error logging, this looks like a hang or downstream crash.
- **Reproduce before debugging.** For symptom 6 (GLM-4), verify whether llama.cpp fails on the same GGUF before debugging Agave.

All eight symptoms map to existing subsystems covered in Chapters 4, 5, 8, 14, 22, and 23: KV sizing/eviction (`src/kvcache/manager.zig`), `forward()` sync-before-argmax, backend fallback dispatch, format convention branching, distributed transport, and HTTP parsing/scheduling.

**In the code:** [`main` load/generate path](../../src/main.zig), [`backend` dispatcher](../../src/backend/backend.zig), [`server` request handling](../../src/server/server.zig)

```text
observe symptom → classify (OOM / garbage / backend / format / distributed / server)
→ trace to subsystem (KV, sync, dispatcher, quant, transport, HTTP parse)
→ link to tutorial chapter or product doc → verify fix
```

**Next:** [Appendix: Mathematical Operations Reference →](appendix-math.md) | **Back:** [Chapter 24: Advanced Features ←](24-advanced-features.md)

---

## Glossary

**bearer token**: Credential in the `Authorization` header when `--api-key` is set; missing or mismatched tokens return an auth error, not a hang.

**degenerate output**: Repetitive or incoherent text without a crash, indicating a correctness bug or broken model.

**dispatcher fallback chain**: Per-platform priority order (e.g., Metal then CPU on Apple Silicon) walked when no `--backend` is forced and preferred init fails.

**rank/world mismatch**: Distributed config error where ranks disagree on participant count, transport, or peer addresses, causing collectives (all-reduce, KV transfer) to block indefinitely.

**silent correctness failure**: Run completing without error but producing wrong output because the cause (missing sync, wrong format convention, misread metadata) raises no exception (Chapter 14).
