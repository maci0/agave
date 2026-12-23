# Contributing to Agave

Templates and guides for extending the inference engine.

## Development setup

Install **Zig 0.17.1** from https://ziglang.org/download/ (pin: [`.zigversion`](../.zigversion), `build.zig.zon` `.minimum_zig_version`); `zig build` exits on mismatch. GPU backends `dlopen` drivers at runtime, so compiling needs no GPU SDK.

Additional toolchains for local gates:
- `zig build check`: **Python 3.11+** (`scripts/check-docs.py`) and **uv 0.13.15** (`check-pins` runs `uv lock --check` and fails closed if missing or mismatched; matches CI `setup-uv`).
- `zig build lint-web`: **bun 1.5.0** (`package.json` `packageManager`, enforced exactly by `scripts/lint-web.sh`), `bun install --frozen-lockfile`, **Java 11+** (vnu via `scripts/check-w3c.sh`; shipped on CI runners, may be missing locally), and **Node 22+** (vendored oxlint plugin tests in `tools/oxlint/anti-slop/`; RuleTester refuses bun; floor in `package.json` `engines.node` and `.nvmrc`, reconciled against `scripts/lint-web.sh` by `zig build check-pins`).
- `zig build lint-shell`: **shellcheck 0.10.0** (pin in `scripts/lint-shell.sh`, enforced exactly).
- `zig build lint-python`: **ruff** (`scripts/lint-python.sh` uses `ruff` on PATH if it matches `ruff.toml`, else runs the pinned version via `uvx` like CI; fails naming both install options if neither is available).

```bash
zig build doctor     # what this machine is missing for `zig build ci`, before the gate finds it
zig version          # must print 0.17.1
bun install --frozen-lockfile  # JS deps for `zig build lint-web` (skip if doctor reports it ok)
zig build            # agave (ReleaseFast) only; agave-debug and agave-bench are opt-in (see below)
zig build test       # unit tests (ReleaseSafe, so asserts fire)
zig build test-fast  # main suite in ReleaseFast (shipped mode; asserts are no-ops there)
zig build debug      # agave-debug (ReleaseSafe) on demand
zig build --help     # all steps
```

`zig build doctor` checks those pins (`.zigversion`, `package.json`, `ruff.toml`) and JS dependencies, printing one line per tool plus optional CI-only tools. It is a probe, not a gate (exits 0).

Before a PR, run `zig build ci` (local half of blocking `ci-pass`):
- `check`: fmt-check, docs hygiene, pin consistency, third-party notices, SBOM check, test-collection, build-modes, Zig unit tests, Python unit tests (`zig build test-python`), and conversation store backup self-test; needs Python 3.11+ and uv.
- `lint-web`: oxlint, bun check, web artifact freshness, and the oxlint `ignorePatterns` ratchet (blocking TypeScript job; needs bun 1.5.0, Java 11+, Node 22+).
- `lint-shell`: shellcheck (blocking shell job).
- `lint-python`: `ruff check` and `ruff format --check` (blocking Python job).

Run sub-gates separately if only part of the toolchain is installed. CI-only jobs (Docker, cross-compile, wasm, PTX freshness) and surface-specific checks:

| You changed | Also run |
|---|---|
| CUDA kernel sources under `src/backend/kernels/cuda/` | `scripts/check-shader-artifacts.sh --ptx-only` (regenerate with `zig build ptx -Dcuda-sm=sm_120` on drift) |
| WASM / `src/wasm_entry.zig` / `web/` | `zig build wasm` |
| Docs, changelog, version pins | `python3 scripts/check-docs.py` (in `zig build check`) |
| `Dockerfile`, `.zigversion`, `ruff.toml`, or `package.json` (pin bumps) | `zig build check-pins` (in `zig build check`; verifies Zig version, Dockerfile Zig checksums, Debian snapshot day, `SOURCE_DATE_EPOCH`, apt source isolation, listen port, ruff/bun versions, committed `uv.lock` files, vendored anti-slop source vs `tools/oxlint/anti-slop/VENDORED.sha256`, and exact third-party versions in `package.json`, `pyproject.toml` files, and `bun add -g` headers) |
| `tools/oxlint/anti-slop/**` (re-vendoring) | Regenerate `tools/oxlint/anti-slop/VENDORED.sha256`, record upstream commit in its `README.md`, copy upstream LICENSE there, then run `zig build check-pins` |
| Built-in chat UI and browser shell (Preact + Tailwind 4) | `zig build build-web` (needs bun 1.5.0 and `bun install --frozen-lockfile`) |
| JavaScript dependency in `dependencies` (bundled in web artifacts) | `zig build check-third-party`: add `name@version`, upstream license, and URL to `THIRD_PARTY_NOTICES.md` |
| `src/web/` / `web/` TypeScript | `zig build lint-web` and `scripts/check-web-artifacts.sh` (both in blocking CI job `lint-web`) |
| Weight of committed web bundles | `scripts/check-web-artifacts.sh` enforces `gzip -9` ceilings (`src/web/app.js` is inlined into the server's single HTML document, directly affecting first paint) |
| `.oxlintrc.json` | `bash scripts/check-web-lint-scope.sh` (rejects unknown `ignorePatterns` entries; entries may only be removed) |
| `scripts/*.sh` | `zig build lint-shell` (blocking CI job `lint-shell`) |
| `build.zig` or anything embedding a path, timestamp, or hostname | `zig build check-reproducible` (blocking CI job `reproducible-build`; builds twice from different paths and byte-compares) |
| `scripts/`, `tests/`, `tools/`, `research/` Python | `zig build lint-python` and `zig build test-python` (blocking CI jobs `lint-python`, `python-tests`; `ruff check` + `ruff format --check`) |
| `Dockerfile`, `docker-compose.yml` | `AGAVE_API_KEY=local docker compose config --quiet`; build with `docker-build`'s `build-args` from `.github/workflows/ci.yml` plus `--build-arg AGAVE_VERSION=$(bash scripts/product-version.sh)` (avoids `dev` label) tagged `agave:ci`; run `bash scripts/check-docker-image.sh agave:ci`. Copy all build-args (neither has a `zig build` step); `zig build check-pins` fails on drift from `docker-compose.yml` |
| New model or backend `-Denable-*` flag | Update all four lists: `docker-compose.yml`, `docker-build` `build-args`, `Dockerfile` `ARG`s, and `scripts/check-reproducible.sh` `BUILD_FLAGS`. `zig build check-pins` flags drift or any `build.zig` flag omitted from `Dockerfile` |

Dependency bumps come from two bots:
- Dependabot (`.github/dependabot.yml`): weekly bumps for GitHub Actions, Docker, and Python (`uv` under `tests/` and `research/kernels/` relocks `uv.lock`; `check-pins` rejects manifest moves without lock updates).
- Renovate (`renovate.json`): JavaScript bumps via `bun.lock` (unsupported by Dependabot's npm manager), pinned (`rangeStrategy: pin`), 1-day release delay, oxlint updates grouped.

Two Dependabot bumps require manual follow-up before `zig build check-pins` passes:
- `debian:bookworm-YYYYMMDD-slim`: update `DEBIAN_SNAPSHOT` and `SOURCE_DATE_EPOCH` (both stages) to the same day.
- `bun` in `package.json`: update `engines.bun` and `lint-web`'s `bun-version` to match (checked by `scripts/check-pins.sh` and `scripts/check-docs.py`).

Place golden/e2e weights in local `./models` (gitignored; do not commit a symlink).

## Golden Tests (manual, weights required)

`golden_tests.yml` is `workflow_dispatch` only: GitHub-hosted runners lack weights, so CPU, Metal, and Vulkan entries fail on hosted runners by design. Dispatch with `runner` set to a self-hosted label whose checkout has `./models` (and a working Vulkan loader for Vulkan; the LunarG SDK install step is skipped on self-hosted):

```bash
gh workflow run golden_tests.yml -f runner=self-hosted
```

Leaving `runner` empty targets hosted runners and always fails at `Require local GGUF models`.

`ci-pass` also requires `sanitize`, `fuzz-smoke`, `docker-build`, `cross-compile-check`, `wasm-build`, `kernel-artifacts`, and `reproducible-build` (outside `zig build ci`). `fuzz-smoke` (`zig build test --fuzz=1000 --summary all`) and `sanitize` (`zig build test -Dsanitize-c=full`) run anywhere; the rest need Docker, cross toolchains, or `glslangValidator` (SPIR-V freshness, `scripts/check-shader-artifacts.sh`).

Put shell logic for `.github/workflows/ci.yml` in `scripts/` (linted by `zig build lint-shell`), not inline YAML `run:` blocks: `scripts/check-ci-pass.sh` (`NEEDS_JSON=${{ toJSON(needs) }}`), `scripts/check-docker-image.sh`, `scripts/build-cross-target.sh`, `scripts/build-wasm.sh`, and `scripts/product-version.sh`. `golden_tests.yml` follows the same rule (`scripts/check-golden-models.sh`, `scripts/run-golden-tests.sh`; local run: `bash scripts/run-golden-tests.sh <backend>`).

`check-ci-pass.sh` verifies job results and checks that `ci-pass`'s `needs:` includes every job defined in `.github/workflows/ci.yml`, catching accidentally unrequired jobs.

`docker-build` runs `docker compose config --quiet` before the 60-minute image build to fail fast on compose errors. It passes `AGAVE_VERSION` from `fmt-check`'s `agave-version` output (because `LABEL` cannot read files; omitting it stamps `org.opencontainers.image.version="dev"`). `scripts/check-docker-image.sh` asserts the label and `/usr/share/agave/version` match `build.zig.zon` `.version`; `zig build check-pins` fails if that wiring is removed or hardcoded.

`reproducible-build` (`scripts/check-reproducible.sh`, local `zig build check-reproducible`) builds twice from different directories, install prefixes, cache dirs, `SOURCE_DATE_EPOCH`, timezone, and locale, requiring byte-identical `agave` binaries. On mismatch it prints differing SHA256s (and `diffoscope` output if installed). Run after changing `build.zig`, release options, or anything that may embed paths, timestamps, or hostnames.

## Where New Code Goes

| Kind of change | Put it in |
|---|---|
| Compute backend / kernels | `src/backend/` (+ `kernels/<backend>/`) |
| Model architecture | `src/models/` |
| Shared math / quant / attention ops | `src/ops/` |
| Weight file formats | `src/format/` |
| KV cache policy | `src/kvcache/` |
| Speculative decoding | `src/spec/` |
| HTTP API / scheduler / metrics | `src/server/` |
| Built-in `--serve` chat UI | `src/web/` (Preact in `app.tsx`, state in `chat/`, shadcn primitives in `ui/`; `scripts/build-web.sh` rebuilds `app.js`/`style.css`, needs `bun`) |
| Browser WASM shell | `web/` (not `src/web/`; `agave.ts`, Preact `shell.tsx`, same build script) |
| Tokenizer | `src/tokenizer/` |
| Distributed TP/PP transport | `src/parallel/` |
| Local GPU enumeration | `src/devices/` |
| CLI flags / REPL wiring | `src/cli.zig`, `src/main.zig` |
| Architecture enum / chat templates | `src/arch.zig`, `src/chat_template.zig` |
| Directional steering | `src/steering.zig` (CLI via `main.zig`) |
| NLL eval / MoE expert profile+cache | `src/eval.zig`, `src/expert_profile.zig`, `src/expert_cache.zig` (library; wire CLI in `main.zig` when ready) |
| Image placeholder token IDs | `src/image_tokens.zig` (shared by `arch.zig` / `chat_template.zig`) |

Import through package dispatchers (`backend/backend.zig`, `models/model.zig`, `format/format.zig`, `tokenizer/tokenizer.zig`); never import concrete backend or model files from outside their package.

## How to Add a New Backend

Existing backends: CPU (`cpu.zig`), Metal (`metal.zig`), Vulkan (`vulkan.zig`), CUDA (`cuda.zig`), ROCm (`rocm.zig`), WebGPU (`webgpu.zig`).

1. Create `src/backend/yourbackend.zig`.
2. Implement the dispatch interface in `src/backend/backend.zig`: core ops (`gemv`, `rmsNorm`, `rope`, `sdpa`, `sync`, etc.) plus fused ops (`siluMul`, `addRmsNorm`, `sdpaPrefill`, `gemvMulti`, and others). Every function must be implemented or `@panic` if unsupported.
3. Add the variant to `Backend` in `src/backend/backend.zig`.
4. Add backend tests in `src/backend/yourbackend.zig`.
5. Add target-specific compilation flags in `build.zig`.
6. Document it in `docs/KERNELS.md`.
7. Add GPU kernels in `src/backend/kernels/yourbackend/` (MSL for Metal, SPIR-V for Vulkan, PTX for CUDA, HSACO for ROCm, WGSL for WebGPU).

**Template:**
```zig
// src/backend/yourbackend.zig
const std = @import("std");
const backend_mod = @import("backend.zig");
const TensorData = backend_mod.TensorData;

pub const YourBackend = struct {
    pub fn init(allocator: std.mem.Allocator) !YourBackend { }
    pub fn deinit(self: *YourBackend) void { }

    pub fn gemv(self: *YourBackend, x: [*]const f32, w: TensorData, y: [*]f32, n: usize, k: usize) void { }
    pub fn rmsNorm(self: *YourBackend, input: [*]const f32, weight: [*]const f32, output: [*]f32, n: usize, eps: f32) void { }
    pub fn rope(self: *YourBackend, x: [*]f32, pos: usize, n_heads: usize, head_dim: usize, rope_dim: usize, theta: f32) void { }
    pub fn sdpa(self: *YourBackend, q: [*]const f32, keys: []u8, values: []u8, k_new: [*]const f32, v_new: [*]const f32, output: [*]f32, nh: usize, nkv: usize, hd: usize, seq_len: usize, scale: f32, kv_type_k: KvQuantType, kv_type_v: KvQuantType) void { }
    pub fn sync(self: *YourBackend) void { }
    // ... see cpu.zig for remaining functions
};
```

## How to Add a New Model Architecture

1. Create `src/models/yourmodel.zig` and implement `init`, `forward`, `prefill`, `deinit`.
2. Add a conditional import gated by `build_options.enable_yourmodel` in `src/models/model.zig`.
3. Add `enable-yourmodel` in `build.zig` (`b.option()` and `backend_options.addOption()`).
4. Add the variant to `Arch` in `src/arch.zig` (`detect`, `displayName`, `chatTemplate`, `isEnabled`, `buildFlag`).
5. Wire it into `initAndRun` in `src/main.zig`.
6. Load weights in `init()` via `Format` (`getTensor`, `layerTensor`, `getMetaU32`, etc.).
7. Add a golden test against a reference implementation.
8. Add `ARG ENABLE_YOURMODEL=true` to `Dockerfile` and pass `-Denable-yourmodel` to its `zig build` (flags default on; omitting this prevents disabling it).
9. Disable it in the Gemma4-only minimal image: `docker-compose.yml`, CI `docker-build` (`ENABLE_YOURMODEL=false`), and the README "Minimal build" `--build-arg` list (enforced by `scripts/check-docs.py`).

**Required interface** (see `src/models/model.zig` for the vtable contract):
```zig
pub const YourModel = struct {
    // Required fields (read by model.zig vtable):
    eos_token_id: u32,
    vocab_size: u32,
    n_layers: u32,
    n_embd: u32,
    n_head: u32,
    n_head_kv: u32,
    logits_buf: []f32,
    kv_seq_len: usize = 0,

    // Implementation fields:
    fmt: Format,
    be: Backend,
    allocator: Allocator,

    // Optional fields (vtable detects via @hasField/@hasDecl):
    // image_embeddings: ?[]const f32 = null,   // multimodal vision
    // n_visual_tokens: u32 = 0,
    // image_pad_token_id: u32 = 0,
    // visual_token_idx: u32 = 0,
    // n_mtp_layers: u32 = 0,                   // MTP speculation
    // mtp_logits_buf: []f32 = &.{},
    // layer_skip_start: u32 = 0,               // self-speculative
    // layer_skip_end: u32 = 0,
    // megakernel_enabled: bool = false,         // fused FFN dispatch

    pub fn init(allocator: Allocator, fmt: Format, be: Backend, ctx_size: u32, kv_type_k: KvQuantType, kv_type_v: KvQuantType, tiered_cache: ?*TieredKvCache) !YourModel { }
    pub fn deinit(self: *YourModel) void { }
    pub fn forward(self: *YourModel, token_id: u32) ForwardError!u32 { }
    pub fn prefill(self: *YourModel, token_ids: []const u32) ForwardError!u32 { }
    pub fn resetCache(self: *YourModel) void { }
    pub fn cancel(self: *YourModel) void { }
    pub fn getBlockTable(self: *YourModel) []const u32 { }
};
```

## How to Add Megakernel Support for a New Model

`src/backend/mega_compose.zig` generates model-specific Metal megakernels from a `ModelDesc` without writing MSL.

1. Populate a `ModelDesc` in `init()`:
   ```zig
   const mega_compose = @import("backend/mega_compose.zig");
   const desc = mega_compose.ModelDesc{
       .name = "yourmodel",
       .n_layers = fmt.getMetaU32("num_hidden_layers"),
       .n_embd = fmt.getMetaU32("hidden_size"),
       .n_ff = fmt.getMetaU32("intermediate_size"),
       .n_head = fmt.getMetaU32("num_attention_heads"),
       .n_kv = fmt.getMetaU32("num_key_value_heads"),
       .head_dim = n_embd / n_head,
       .rope_dim = head_dim,
       .rope_theta = fmt.getMetaF32("rope_theta"),
       .rms_eps = fmt.getMetaF32("rms_norm_eps"),
       .max_seq_len = ctx_size,
       .activation = .silu,    // or .gelu, .relu_squared
       .quant = .q4_k,         // detected from weight tensors
       .layer_types = mega_compose.ModelDesc.uniform(n_layers, .attention),
   };
   ```
2. Generate MSL and compile:
   ```zig
   var buf: [32768]u8 = undefined;
   const msl = mega_compose.composeMSL(&buf, desc);
   try metal_be.compileComposedMegakernel(msl);
   ```
3. Dispatch in `forward()`:
   ```zig
   metal_be.dispatchMegakernelAuto(params);
   ```

**Layer type helpers:**
- `ModelDesc.uniform(n, .attention)`: all attention layers (dense models)
- `ModelDesc.qwenHybrid(n, interval)`: DeltaNet + attention hybrid (Qwen 3.5)
- Custom: populate `layer_types` directly for mixed architectures (e.g., DeepSeek V4 with MLA, hyper connections, and MoE)

**Model-specific Metal kernels:** Add dedicated MSL kernels (e.g., `ds4.metal` for DeepSeek V4) and dispatch via `comptime @hasDecl`, falling back to CPU on non-Metal backends.

**Dedicated CpuBackend bypass:** DeepSeek V4 Flash keeps a model-owned `CpuBackend` for host-f32 ops (CSA/HCA, LID, HC mixing, rmsNorm, q8_0 SDPA). Vulkan and WebGPU run native shaders for MLX-Q attention GEMV and MXFP4 expert GEMV, then download activations for CPU ops; Metal/CUDA/ROCm still route the full hot path through the dedicated `CpuBackend` (see `deepseek4.zig` `computeBackend()` / `gemvBackend()`).

**Optional flags:** `has_gate`, `has_qk_norm`, `has_post_attn_norm`, `fuse_residual` configure structural variations.

The composer selects GEMV, activation, residual, and SDPA blocks automatically; see [MEGAKERNEL.md](MEGAKERNEL.md) for the three-tier architecture.

## How to Add a New Quantization Scheme

1. Add the variant to `DType` in `src/format/format.zig` and its byte size in `src/backend/backend.zig` (`weightBytes()`).
2. Implement in-kernel-dequantizing GEMV kernels (never pre-dequant to f32): CPU SIMD in `src/backend/kernels/cpu/` and native GPU kernels per backend (no CPU fallback in GPU backends).
3. Add conversion helpers in `src/ops/quant.zig` if needed (e.g., `fp8e4m3ToF32`).
4. Wire the GEMV variant into `src/backend/backend.zig`.
5. Add batched prefill GEMM: Metal in `gemm.metal` (reusing `<format>_block_dot` from `gemv.metal`), pipeline in `metal.zig`, dispatch in `gemm()` (one threadgroup per output row, looping over `n_tok` tokens).
6. For compressed-tensors formats (NVFP4, etc.), fuse per-expert `weight_packed`/`weight_scale`/`weight_global_scale` into GGUF-named entries in `safetensors.zig` (`fuseNvfp4Experts()`).
7. Benchmark against existing formats, update Quantization Types in `docs/ARCHITECTURE.md`, and add golden tests against a reference implementation.

## How to Add CLI Arguments

`src/cli.zig` parses CLI arguments with zero dependencies:

1. Add an `ArgSpec` to `cli_specs` in `src/main.zig`: `.{ .long = "my-flag", .short = 'f', .kind = .flag }` (bool) or `.{ .long = "my-option", .kind = .option }` (string).
2. Read it in `parseCli()` via `res.flag("my-flag")`, `res.option("my-option")`, or `res.optionU32("my-option")`.
3. Update `printUsage()` **and** the CLI Options block in `README.md` (plus README Features for major user-facing capabilities).

## Docs update checklist (after CHANGELOG entries)

Update in the same PR when shipping user-visible changes:

1. `CHANGELOG.md` entry
2. `README.md` Features and/or CLI Options if the surface changed
3. `printUsage()` in `src/main.zig` (sync with `cli_specs`)
4. `docs/KERNELS.md` pipeline counts from `n_pipelines` / `n_kernels` if kernels changed
5. `docs/MODELS.md` / `docs/ARCHITECTURE.md` for new architectures or modules
6. `docs/TEST_MATRIX.md` date and cells if correctness coverage changed
7. `docs/BENCHMARKS.md` only for measured numbers (no parallel tok/s tables elsewhere)
8. Tutorial nav (Next/Back) if a chapter was added

Run `python3 scripts/check-docs.py` for link and count hygiene.

## Diagram Palette

Mermaid diagrams and rendered SVGs share one palette derived from `src/web/ui/theme.css` and [docs/brand/README.md](brand/README.md). Copy these `classDef` lines into new diagrams instead of picking colors:

```text
classDef setup     fill:#e2e5e8,stroke:#5f7480,color:#25333a
classDef sync      fill:#d0dac9,stroke:#7d9b6a,color:#2f3f26
classDef success   fill:#a9ba9e,stroke:#5f7f4c,color:#1e2b18
classDef migration fill:#f9f3ea,stroke:#c4823a,color:#4a3116
classDef danger    fill:#e8c3c3,stroke:#c05c5c,color:#4a1c1c
classDef optional  fill:#d2bcb6,stroke:#a97f75,color:#3d2520
```

Roles: `setup` (prerequisite), `sync` (incremental update), `success` (finished state), `migration` (in flight), `danger` (failure), `optional` (shared); unstyled nodes use the neutral ink ramp.

Palette invariants:
- Fills follow a geometric luminance ladder (>= 1.15 separation between neighboring roles, readable without color). `sync` and `success` share the agave green hue and differ by lightness alone.
- Contrast clears 4.5:1 for text on fill and 3:1 for stroke on white canvas (WCAG 1.4.3 and 1.4.11).

`docs/diagrams/` holds offline PNG/SVG copies of Mermaid blocks (docs embed Mermaid source directly for GitHub). Re-render with `bun docs/render-diagrams.mjs --png --svg`, requiring `bun add -g beautiful-mermaid@1.1.3 @resvg/resvg-js@2.6.2` (pinned in the script header; intentionally not root dependencies since no build or test reads the output) and the Adwaita Sans font. Zero-size collapsed nested subgraph frames and their titles are dropped to avoid overlapping labels.

## How to Add a New Chat Template

1. Add a `pub const` in `src/chat_template.zig` with role prefixes/suffixes and EOG token names.
2. Map arch -> template in `src/arch.zig` (`Arch.chatTemplate()`).
3. Set `tool_call_open` / `tool_call_close` and `reasoning_open` / `reasoning_close` if not using ChatML's `<tool_call>` and `<think>`. The server emits these in the tool-use system prompt and parses them out, so wrong delimiters break tool parsing and leak reasoning tags into content; no per-model parser is needed.
4. Add a format test verifying prompt assembly.

## How to Add a New Recipe

1. Add a `Preset` to `presets` in `src/recipe.zig` with `arch_prefix`, `backend`, `quant` (`""` = any).
2. Set only fields differing from CLI defaults (`null` = do not override). User CLI flags always override recipe defaults.
3. Verify with `scripts/test-file.sh src/recipe.zig`.

### How to Add Vision Support

1. Add a variant to `VisionVariant` in `src/models/vision.zig`.
2. Implement `patchEmbed`, `projectToLlm`, and variant-specific steps (pooling, learned positional embeddings, etc.).
3. Add image token IDs (`image_pad_token_id`, `image_start_token_id`, etc.) in `src/arch.zig`.
4. Wire `setImageEmbeddings` in `src/models/model.zig` (detected via `@hasField`).
5. Add `forwardImageBatch` for bidirectional (non-causal) vision attention.
6. Replace image pad tokens with vision embeddings in `forward`/`prefill` before the transformer pass.

**Template fields** (add to your model struct):
```zig
// Optional vision fields, vtable detects these via @hasField
image_embeddings: ?[]const f32 = null,
n_visual_tokens: u32 = 0,
image_pad_token_id: u32 = 0,
visual_token_idx: u32 = 0,
```

## How to Add a KV Cache Quantization Type

Rotation-based schemes (PlanarQuant, IsoQuant, RotorQuant) follow `normalize → rotate → quantize → pack` and share one storage layout (f16 norm + packed indices) and Lloyd-Max codebook:

1. Add the variant to `KvQuantType` in `src/ops/kv_quant.zig` and update `name()`, `bitsPerElement()`, `turboBits()`, `fromString()`, `kvSliceBytes()`, `kvByteOffset()`.
2. Implement `myStore()` (normalize → forward rotation → Lloyd-Max quantize → pack), `myDot()` (forward rotation on query → codebook dot, K path), and `myMulAccum()` (unpack → codebook → **inverse rotation** → accumulate, V path; inverse rotation is required for correctness).
3. Wire into `kvStore()`, `kvDot()`, `kvMulAccum()`.

Hybrid layouts (non-rotational): `nvfp4_ds_mla` stores DeepSeek MLA caches as NVFP4 (448 NoPE elems) + f16 (64 RoPE elems) in 512-d records (`store`/`dot`/`mulAccum`, `kvSliceBytes`/`kvByteOffset`). No GPU SDPA kernel exists; backends route `cpuSdpaOnly()` types to CPU `kvDot`/`kvMulAccum`.

Examples: `turboStore/turboDot/turboMulAccum` (WHT), `planarStore/planarDot/planarMulAccum` (Givens 2D), `isoStore/isoDot/isoMulAccum` (quaternion 4D), `rotorStore/rotorDot/rotorMulAccum` (Clifford rotor).

## How to Add a Grammar/Structured Output Format

1. GBNF features: extend `Parser` and `ElementType` in `src/grammar.zig`.
2. Schema types: extend `SchemaConverter.emitRule()` in `src/grammar.zig`.
3. CLI: add flag to `cli_specs` in `main.zig` and wire grammar init.
4. Server API: parse in `SamplingParams` (`src/server/json.zig`) and apply in both streaming and non-streaming loops in `src/server/server.zig`.

## How to Add Speculative Decoding Support to a New Model

Every model requires `layer_skip_start`/`layer_skip_end` and the skip check in `forward()` for self-speculative mode:

```zig
// In model struct:
layer_skip_start: u32 = 0,
layer_skip_end: u32 = 0,

// In forward() layer loop:
for (0..self.n_layers) |li| {
    const l: u32 = @intCast(li);
    if (l >= self.layer_skip_start and l < self.layer_skip_end) continue;
    // ... layer computation
}
```

`Model` vtable detects these via `@hasField` and exposes `setLayerSkip(start, end)` automatically.

For tree attention (`forwardTree`), implement a batch forward that runs `B` queries with explicit position IDs, calls `be.sdpaTree()` (ancestor-masked) instead of `be.sdpa()`, and writes `B` logit vectors to a tree logits buffer. See `src/spec/ddtree.zig` and `src/backend/kernels/cpu/sdpa_tree.zig`.

## How to Debug Performance Regressions

1. **Per-op profiling**: `./zig-out/bin/agave model.gguf "prompt" --profile` (boolean flag; prompt is positional; adds GPU syncs costing ~50% throughput).
2. **Micro-benchmarks**: `zig build bench && ./zig-out/bin/agave-bench gemv_f32 --n=4096 --k=4096 --backend=metal`
3. **Research kernels**: `cd research/kernels && uv run run.py bench sdpa --backend cpu`
4. **Allocation checks**: use `std.testing.allocator` in tests (auto leak detection).
5. **Comptime dispatch**: verify `inline else` remains in `backend.zig`.

### Gating a regression

`zig build gate` measures `--benchmark` decode throughput against `benchmarks/baselines.json` and fails on >5% regressions. It also runs each entry twice with a fixed seed and virtual clock, requiring byte-identical greedy output (catching uninitialised memory and stale caches).

Excluded from `zig build check`/`zig build ci` because it needs model files. Baselines ship empty (hardware-specific); record locally via `python3 scripts/perf-gate.py --update-baselines` and re-record after hardware, Zig, or build-flag changes ([benchmarks/README.md](../benchmarks/README.md)). Missing models report as skipped (never pass), and all-skipped runs report that explicitly.

## Kernel Artifact Regeneration

GPU kernel binaries under `src/backend/kernels/` are committed artifacts embedded via `@embedFile`. `zig build` never rebuilds them; editing sources without regenerating ships stale GPU code.

| Backend | Source | Regenerate | Verify |
|---|---|---|---|
| CUDA | `src/backend/kernels/cuda/*.zig` | `zig build ptx -Dcuda-sm=sm_120`, then copy `zig-out/ptx/*.ptx` to `src/backend/kernels/cuda/` | `scripts/check-shader-artifacts.sh --ptx-only` |
| Vulkan | `src/backend/kernels/vulkan/*.comp` | `glslangValidator -V --target-env vulkan1.1 foo.comp -o foo.spv` (per shader) | `scripts/check-shader-artifacts.sh` |
| ROCm | `src/backend/kernels/rocm/all.zig` | `zig build amdgcn` on Linux with ROCm + `ld.lld`; copy `zig-out/rocm/kernels.hsaco` to `src/backend/kernels/rocm/kernels.hsaco` | manual (needs HIP runtime) |
| Metal | `src/backend/kernels/metal/*.metal` | none, MSL is compiled from source at runtime | n/a |
| WebGPU | `src/backend/kernels/webgpu/*.wgsl` | none, WGSL is the source of truth | n/a |

Notes:
- Committed PTX targets `sm_120` (docs/KERNELS.md); `zig build ptx` defaults to `sm_120`, matching blocking CI job `kernel-artifacts` (`scripts/check-shader-artifacts.sh --ptx-only`).
- SPIR-V byte-compares match only for the same glslang release; treat cross-version diffs as suspect.

## How to Run Tests

```bash
# Everything CI runs on a workstation, in one command. Needs Python 3.11+ and
# bun 1.5.0 with `bun install --frozen-lockfile`.
zig build ci

# Local CI gate (format + docs hygiene + pin consistency + third-party notices +
# SBOM check + test-collection + build-modes + unit tests + Python unit tests +
# conversation store backup self-test). Needs Python 3.11+ and uv
# (check-pins lock freshness); run this before pushing.
zig build check

# Web TypeScript (blocking CI job lint-web). Needs bun 1.5.0 + `bun install --frozen-lockfile` + Java 11+ (vnu) + Node 22+ (oxlint plugin tests).
zig build lint-web
# equivalent: bash scripts/lint-web.sh (bun pin check, oxlint ignorePatterns ratchet, oxlint, bun check)

# Shell scripts (blocking CI job lint-shell). Needs shellcheck.
zig build lint-shell
# equivalent: bash scripts/lint-shell.sh

# Python unit tests (blocking CI job python-tests). Needs Python 3.11+; stdlib
# only, no network and no model weights.
zig build test-python
# equivalent: bash scripts/test-python.sh

# Format check only (same paths as .github/workflows/ci.yml fmt-check)
zig build fmt-check
# Apply formatting
zig build fmt

# Run all tests (includes leak detection via std.testing.allocator)
zig build test

# Full build (needed after changing backend/model interfaces: the test
# target compiles the suite, not the shipped binary; agave-debug and
# agave-bench are opt-in via `zig build debug` / `zig build bench`)
zig build

# Run only tests whose name contains a substring (repeatable flag to AND filters)
zig build test -Dtest-filter=wht32
# A filter matching no `test "..."` name under src/ or tests/ aborts the build
# before compiling: the test runner would otherwise report "All 0 tests
# passed." and exit 0, so a typo would read as a green run that tested nothing.
# Candidates: rg -n '^test "' src/ tests/

# Run every test in ONE file: the edit-test loop, much narrower than the suite.
# Needs `zig build` to have run once, so the build_options module exists under
# .zig-cache.
zig build test-file -- src/ops/kv_quant.zig
# Trailing substrings are an assertion, not a filter: the run fails if no test
# in that file matches, because `zig test --test-filter` cannot see an imported
# file's tests and would report "All 0 tests passed." and exit 0.
zig build test-file -- src/ops/kv_quant.zig wht32
# It writes a throwaway bridge root into src/ (Zig 0.17 modules reach only files
# under their root's directory, so `zig test src/ops/kv_quant.zig` alone dies
# with "import of file outside module path") and removes it on every exit.
# Files outside src/ are already their own root: see the golden tests below.

# Run with a specific backend (tests that need GPU use target guards)
zig build test -Denable-webgpu=false    # skip WebGPU tests

# Fuzz smoke (CI fuzz-smoke job)
zig build test --fuzz=1000 --summary all

# AddressSanitizer + UndefinedBehaviorSanitizer (CI sanitize job).
# ReleaseSafe bounds and overflow checks do not see a wild pointer into a
# mapped region, a use-after-free, an unaligned load or an out-of-range
# shift, and the engine reads all four out of a downloaded GGUF. Costs about
# 3x the wall clock, so CI filters it to the untrusted-input parsers and the
# durable-write paths; drop the filters to sanitize everything.
zig build test -Dsanitize-c=full
# The two commands CI's sanitize job runs, verbatim, so a local run covers
# exactly what the blocking job covers. build.zig rejects a filter that matches
# no test name, so a renamed test turns both the job and these red.
zig build test -Dsanitize-c=full --summary all \
  -Dtest-filter=gguf -Dtest-filter=tokenizer -Dtest-filter=dequant \
  -Dtest-filter=json -Dtest-filter=grammar -Dtest-filter=chat
zig build test -Dsanitize-c=full --summary all \
  -Dtest-filter=injected -Dtest-filter=torn -Dtest-filter=quarantin \
  -Dtest-filter=store
# -Dsanitize-c=trap is UBSan with a trap instead of a report, for a target
# whose sanitizer runtime is unavailable. Off by default, so the release
# binaries are unchanged.

# Golden tests (need ./zig-out/bin/agave and weights under ./models; skipped if missing)
zig build
zig test -OReleaseSafe tests/models/test_gemma4.zig --test-filter CPU
# One backend over every model: zig test takes a single root file, so loop.
for f in tests/models/test_*.zig; do zig test -OReleaseSafe "$f" --test-filter CPU; done
```

`zig test` takes one root file (`zig test tests/models/test_*.zig` fails with `found another zig file ... after root source file`), so loop over models.

**Test categories:**
- **Unit tests**: bottom-of-file `test` blocks (`zig build test`; single file via `scripts/test-file.sh`), all using `std.testing.allocator` for leak detection.
- **Golden tests**: looped `zig test` over `tests/models/test_*.zig`; skipped without `./models` weights.
- **Model × Backend matrix**: [TEST_MATRIX.md](TEST_MATRIX.md).

### End-to-End Test Harness

`tests/harness.py` runs golden reference comparison, architecture detection, multi-backend validation, and regression checks against real models. Needs Python 3.11+ and [`rich`](https://github.com/Textualize/rich) `15.0.0` (pinned with its three transitive packages and hashes in committed `tests/uv.lock`):

```bash
uv sync --frozen --directory tests
tests/.venv/bin/python tests/harness.py --model-dir ./models
python3 tests/harness.py --dry-run --model-dir ./models  # no venv needed: lists commands only
```

---

## Code Examples

### Proper Resource Management
```zig
// GOOD: Both defer and errdefer used correctly
pub fn processRequest(allocator: Allocator, config: Config) !Result {
    var buffer = try allocator.alloc(u8, 1024);
    defer allocator.free(buffer);

    var cache = try KVCache.init(allocator, config.max_tokens);
    errdefer cache.deinit(); // Only cleanup on error path

    try populateCache(cache, buffer);
    return Result{ .cache = cache }; // ownership transferred to caller
}
```

### Dispatcher Pattern
```zig
// src/backend/backend.zig, tagged union with inline else dispatch
pub const Backend = union(enum) {
    cpu: *CpuBackend,
    metal: *MetalBackend,
    // ...

    pub inline fn gemv(self: Backend, x: [*]const f32, w: TensorData, y: [*]f32, n: usize, k: usize) void {
        switch (self) {
            inline else => |be| be.gemv(x, w, y, n, k),
        }
    }
};
```

```zig
// main.zig, GOOD: use dispatcher
be.gemv(x, weight, output, n, k);

// BAD: never import implementations directly
// const cuda = @import("backend/cuda.zig"); // WRONG
```

### Memory-Safe Test
```zig
test "KVCache allocation and cleanup" {
    const allocator = std.testing.allocator;
    var cache = try KVCache.init(allocator, 2048);
    defer cache.deinit(); // Will detect leaks automatically
    try cache.insert(0, test_key, test_value);
    try std.testing.expectEqual(1, cache.num_entries);
}
```

## How to Add a New Transport

Existing transports (`src/parallel/transport.zig`): TCP, POSIX shared memory (`shm`), NCCL (RoCE RDMA). Each must implement `allReduceAdd(buf, n)` (TP sum across ranks), `sendBuf(buf, n)` (PP send), and `recvBuf(buf, n)` (PP receive).

### Transport Selection

Selected via `--transport auto|tcp|shm|nccl`: `auto` picks `shm` on localhost and `tcp` remotely; `nccl` uses RoCE RDMA (needs `libnccl2`, ConnectX NICs). `TransportKind.rccl` (AMD) is declared in `src/parallel/transport.zig`; `--transport rccl` resolves to it and is rejected as unimplemented alongside `rdma`/`udp`/`grpc`.

UDP peer discovery (`src/parallel/peer_discovery.zig`) is separate: rank 0 broadcasts a beacon on the same subnet using the parallel group's TCP data-port base (no dedicated port: UDP 49454/49455 for TP, 49455/49456 for PP).

### NCCL Architecture

NCCL uses the CUDA primary context (`cuDevicePrimaryCtxRetain`), NOT `cuCtxCreate`, so its runtime API calls share the driver API kernel context.

```
setupNccl():
  1. dlopen("libnccl.so.2")
  2. Resolve: ncclGetUniqueId, ncclCommInitRank, ncclAllReduce, ncclSend, ncclRecv
  3. Exchange unique ID over TCP (rank 0 generates, sends to rank 1)
  4. Defer ncclCommInitRank to first allReduceAdd call (lazy init)

allReduceAdd(buf, n):
  1. Lazy init ncclCommInitRank if first call
  2. Get device pointer via getDevicePtr(buf)
  3. If dirty (GPU data current): ncclAllReduce directly on device pointer
  4. If stale (CPU fallback): upload to staging → ncclAllReduce → download
```

### Adding a New Transport

1. Add the variant to `TransportKind` and `--transport yourname` to `TransportChoice` in `main.zig`.
2. Implement setup (e.g., `setupYourTransport`), add cases to `allReduceAdd`, `sendBuf`, `recvBuf`, and wire `resolveTransportKind` / `setupTransport` in `main.zig`.

## How to Add a New Sampler

1. **Implement** in `src/ops/math.zig`: `pub fn applyYourSampler(logits, params)` or `pub fn sampleYourMethod(logits, params, rng)`, operating in-place on pre-softmax logits.
2. **API params**: add fields to `SamplingParams` and parsing in `parseSampling()` (`src/server/json.zig`).
3. **Server wiring** (`src/server/server.zig`): apply in both non-streaming (`generateEscapedN()`) and streaming (`generateStream()`) paths (search `applyRepeatPenalty`). Order: `repeat_penalty → DRY → grammar mask → mirostat OR (min_p → XTC → sampleToken)`.
4. **CLI flags**: add to `cli_specs`, CLI struct, and init block in `main.zig`; wire into the standard decode loop (`applyRepeatPenalty`), first-token sampling (`sampleToken` near `first_target`), and spec-decode fallback paths (cooldown + ngram no-match).
5. **Tests & docs**: unit tests in `src/ops/math.zig`, fuzz test in `src/fuzz_tests.zig`; update `docs/API.md` (parameter table), `docs/tutorial/07-sampling.md`, `--help`, and `README.md`.

## Versioning & Releases

Agave is a CLI + HTTP server; the consumer contract is binary behavior, CLI flags, and `docs/API.md`, not a Zig package API.

### SemVer (0.x)

- Product version: **0.19.0** (reported by `agave --version`, `/health` `version`, Prometheus `agave_build_info`, and OpenAI `system_fingerprint` `agave-v0.19.0`).
- On **0.x**, breaking changes do not require a major bump, but must be documented in `CHANGELOG.md` under **Breaking** (or **Changed** with an explicit compatibility note) before merge.
- At **1.0.0**, removed/renamed CLI flags, HTTP fields, result-altering defaults, and on-disk format changes are major bumps; new features are minor; fixes are patch.
- Git tag `v1.0` (2026-03-22) is a **milestone name only**, not product SemVer `1.0.0`. Use tags matching the product version (e.g., `v0.19.0`) for releases.

### Single sources of truth

| Field | Location |
|-------|----------|
| Product SemVer string | `build.zig.zon` `.version` only (injected as `build_options.version`; re-exported by `display.version`) |
| Minimum Zig | `build.zig.zon` `.minimum_zig_version` and `.zigversion` |
| Docker Zig download | `Dockerfile` `ZIG_CHECKSUMS_FOR`, must equal `.zigversion` (`zig build check-pins`) |
| User-facing history | `CHANGELOG.md` (Keep a Changelog sections; dated historical entries) |

Bump `.version` in `build.zig.zon` in the release commit; never publish a mismatched tag.

Restated/stamped product versions checked by `python3 scripts/check-docs.py` (tested by `python3 scripts/test_check_docs.py`): `CHANGELOG.md`, `docs/API.md`, `docs/CONTRIBUTING.md`, `README.md`, `SECURITY.md`, `docs/DOCUMENTATION.md`, plus generated `man/agave.1` (`.TH` header) and `sbom.cdx.json` (product component). Update all in the release commit (regenerate man page and SBOM; never hand-edit them).

### Changelog requirements

Add user-facing entries under `## [Unreleased]` before merge, written for operators and API clients (what breaks, what to do; not bare commit hashes):

- **Breaking**: removed/renamed flag or API field, result-altering default, fail-closed change, wire/format change
- **Added**: new flags, endpoints, models, backends, quant types
- **Fixed**: consumer-visible correctness or crash fixes
- **Changed**: non-breaking behavior or docs affecting upgrades

### Release checklist

1. Move `## [Unreleased]` items into a dated `[X.Y.Z]` section, bump `build.zig.zon` `.version`, add the `[X.Y.Z]:` link definition, and repoint `[unreleased]` to `compare/vX.Y.Z...HEAD`.
2. Regenerate and commit `man/agave.1` (`bash scripts/gen-manpage.sh`) and `sbom.cdx.json` (`zig build build-sbom`). Both stamp the product SemVer (checked by `src/main.zig` drift test, `python3 scripts/check-docs.py`, and `zig build check-sbom`).
3. Confirm `CHANGELOG.md` and `build.zig.zon` `.version` match (`agave --version`).
4. Tag `vX.Y.Z` matching `.version` (never reuse or mutate tags).
5. Smoke test: `agave --version`, a short CPU inference, and `GET /health` if serving.
6. Note any `.zigversion` bump in release notes (breaking for builders).
7. Run `python3 scripts/check-docs.py`, which enforces:
   - SemVer alignment across `build.zig.zon` and all 8 restated/stamped files above;
   - Every `[X.Y.Z]` section has a link definition, `[unreleased]` compares against `v<version>`, `.version` has a dated section, and no section is dated above `.version`;
   - `### Breaking` cannot ride a patch bump (cut as minor); a `### Breaking` note still under `[Unreleased]` at a tagged HEAD (`v<version>`) is reported, so move it into the dated section at or above the next minor before tagging;
   - Any HEAD tag matching `v[0-9]+.[0-9]+.[0-9]+` equals `.version` (milestone tags like `v1.0` are exempt);
   - Every `cli_specs` flag is in the README CLI Options block; every model `-Denable-*` is in README, `Dockerfile`, and the Gemma4-only Compose override.

### Deprecation

Deprecate before removing CLI flags and HTTP fields: warn for at least one release (or publish a removal date), name the replacement, update docs/examples, then remove.

### Support and lifecycle (0.x)

Before **1.0.0**, there is no multi-version support matrix or LTS:

- **Fixes and security**: `main` and the latest tag matching `build.zig.zon` `.version` only; older tags are unmaintained.
- **Backports**: none by default (case-by-case cherry-picks only).
- **Minimum Zig**: `.zigversion` / `build.zig.zon` `.minimum_zig_version`; raising it is a **Breaking** changelog entry.
- **Supported (opt-in)**: `--rate-limit-rpm` / `--rate-limit-tpm` token-bucket limits (default off); removals or default changes are **Breaking**.
- **Experimental / incomplete**: `501 Not Implemented` endpoints in `docs/API.md` (e.g., `/v1/embeddings`), unversioned `/v1/kv_cache` HTTP blob, and `--kv-tiers` (unified-memory backends only). Still changelog user-visible breaks; do not assume wire stability.
