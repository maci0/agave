# Agave Engineering Standards

Zig LLM inference engine. No C/C++ ML libraries. Kernels, quants, and models are written here.

`CLAUDE.md` is a symlink to this file. Do not fork a second copy.

## Commands

```bash
zig build                          # agave (ReleaseFast, stripped) only; agave-debug/agave-bench opt-in (`zig build debug`/`bench`, or -Denable-debug=true/-Denable-bench=true)
zig build doctor                   # can this machine run `zig build ci`? names what is missing
zig build test                     # unit tests at ReleaseSafe so asserts fire
zig build test-fast                # main src/ suite at ReleaseFast (asserts no-op there). CI runs it as its own job, not in `check`; run before a release. -Dtest-filter applies.
zig build test -Dsanitize-c=full   # ASan+UBSan (`trap` = UBSan only). Off by default.
zig build ci                        # full local CI gate: check + lint-web (incl. check-web) + lint-shell + lint-python
zig build check                    # fmt-check + docs hygiene + pin consistency + third-party notices + SBOM + test-collection + build-modes + unit tests + Python unit tests + conv-store backup self-test (local CI gate; in `ci`)
zig build check-pins               # Zig/Debian/SOURCE_DATE_EPOCH pins + uv.lock freshness (CI fmt-check job; in `check`)
zig build check-reproducible       # build twice from different paths, byte-compare (CI reproducible-build job)
zig build docs-check               # docs link and count hygiene (scripts/check-docs.py)
zig build check-third-party        # THIRD_PARTY_NOTICES.md covers every package bundled into the committed web artifacts (CI fmt-check job)
zig build check-sbom               # sbom.cdx.json matches bun.lock, uv.lock trees and pinned Actions (CI fmt-check job)
zig build build-sbom               # regenerate committed sbom.cdx.json from lockfiles
zig build check-test-collection    # every test-bearing file under src/ is reachable from a test root (scripts/check-test-collection.py; in `check`)
zig build check-build-modes        # every zig test names its mode; no timing command uses agave-debug (scripts/check-build-modes.py; in `check`)
zig build conv-store-backup-test   # conversation store backup + restore self-test (docs/DURABILITY.md)
zig build lint-web                 # oxlint + bun check + UI smoke test + oxlint plugin tests + W3C (vnu) + ignorePatterns ratchet (needs pinned bun, Node 22+, Java)
zig build lint-shell               # shellcheck on scripts/*.sh
zig build lint-python              # ruff check + format --check (ruff.toml; scripts/, tests/, tools/, research/)
zig build check-web                # committed bundles/stylesheets match a fresh bun + Tailwind build (in `lint-web`)
zig build build-web                  # regenerate committed browser bundles (scripts/build-web.sh)
zig build test-python              # Python unit tests under scripts/ and tools/ (stdlib only)
zig build fmt                      # apply zig fmt to the paths CI checks
zig build fmt-check                # check formatting without writing
bun run lint                       # oxlint (web TypeScript; blocking in CI)
bun run typecheck                  # bun check for src/web and web
zig build test-webgpu-mlx          # WebGPU MLX-Q4 GEMV chunking test (tests/, needs WebGPU hardware; not in `check`)
zig build bench                    # agave-bench micro-benchmarks
zig build gate                     # decode tok/s + greedy determinism vs benchmarks/baselines.json (ships empty; needs models and the recording machine). Record: `python3 scripts/perf-gate.py --update-baselines` (benchmarks/README.md)
zig build run -- model.gguf "hi"   # run the ReleaseFast binary without installing
./zig-out/bin/agave model.gguf "prompt"
./zig-out/bin/agave model.gguf --serve
./zig-out/bin/agave model.gguf --backend cpu|webgpu|vulkan|cuda|rocm|metal
zig build -Denable-<model>=false   # one per model; the flag slugs are not the display names, see Build
zig build -Denable-<backend>=false # cpu cuda metal rocm vulkan webgpu (each is `-Denable-<name>=false`). -Denable-debug/-Denable-bench=true also install agave-debug/agave-bench on the default target (off by default; `zig build debug`/`bench` build on demand)
zig build test -Dtest-filter=<str> # substring filter, repeat to AND. Matches nothing: aborts (see build.zig `rejectEmptyTestFilters`).
zig build test-file -- src/<file>.zig # every test in ONE file: the edit-test loop (scripts/test-file.sh). `zig test <src file>` dies with "import of file outside module path", so this bridges into src/ and cleans up after itself. Trailing args assert a test name exists; they do not filter.
zig build wasm                     # browser WASM module into zig-out/web/ (agave.wasm + page assets the shell loads), not src/web/. Compile only; Gemma4 only, see Gotchas.
zig build validate                 # every GPU kernel against the CPU backend. Needs the GPU; -Dvalidate-backend= picks it (default rocm).
zig build ptx [-Dcuda-sm=sm_120] # CUDA kernels to zig-out/ptx/*.ptx (see Build: commit them)
zig build amdgcn -Drocm-arch=gfx1100  # ROCm kernels to zig-out/rocm/kernels.hsaco (see Build). The gfx1100 default matches the committed HSACO; no CI job checks ROCm freshness.
```

Flags (including `--spec-mode`): `agave --help` or `cli_specs` in `src/main.zig` (spec subcommand in `src/clispec.zig`). `agave schema` prints CLI Spec 0.4 without loading a model. `-o` / `--output` (`auto`, `text`, `json`) precedes the command; `auto` stays text on a pipe. `--json` equals `--output json`. `agave calibrate --output` still sets the `.cal` path.

After backend or model interface changes, run `zig build`, not only `zig build test`.

`zig build ci` is the local CI gate. CI additionally runs: macOS tests, Docker build, cross-compile matrix, WASM (`scripts/build-wasm.sh`), PTX freshness (`scripts/check-shader-artifacts.sh --ptx-only`), fuzz (`zig build test --fuzz=1000`), ASan+UBSan, reproducible-build, and `test-fast`. Matrix and index: [docs/CONTRIBUTING.md](docs/CONTRIBUTING.md), [docs/DOCUMENTATION.md](docs/DOCUMENTATION.md).

Dispatchers: `src/backend/backend.zig`, `src/models/model.zig`, `src/format/format.zig`, `src/tokenizer/tokenizer.zig`. `--serve` UI lives in `src/web/` (Preact in `app.tsx`, Tailwind 4 in `app.css`, shadcn primitives in `ui/`; `scripts/build-web.sh` outputs committed `src/web/app.js`, `src/web/style.css`, `src/web/app.html.br`). Browser WASM shell lives in `web/` (`shell.tsx`, `shell.css`), not `src/web/`. Both use Preact via `vendor/react` shims, not React.

## Invariants

Every change must uphold these invariants.

### Hot path (token generation)
- Zero allocations, syscalls, or locks. No exceptions.
- `inline` small math helpers in tight loops (`silu`, `bf16ToF32`, `sigmoid`), never large or init-only functions.
- Data-parallel CPU compute uses `ThreadPool.parallelFor()`, never `std.Thread.spawn` (allowed only for server and KV-prefetch workers; test-only spawns excepted).
- Pool signaling uses atomics (`std.atomic.Value(T)`), not mutexes.

### Comptime
- Compile-time-known types and hardware features use `comptime` parameters.
- Backend dispatch uses a tagged union with `inline else`; no vtables on the hot path.
- Prefer Zig `@` builtins: `@Vector`/`@reduce`/`@splat`, `@exp`/`@sqrt`/`@mulAdd`, `@memcpy`/`@memset`, `@bitCast`/`@intCast`.

### Memory
- Allocating functions take `std.mem.Allocator`; no global allocators.
- Pair acquire immediately with `defer obj.deinit()`; use `errdefer` for error-path cleanup; no manual cleanup in `catch`.
- `std.heap.page_allocator` is restricted to one-time init, page-aligned weight buffers, and GPU zero-copy prefill buffers in model init; forbidden on the hot path.
- Tests use `std.testing.allocator`.

### Dispatcher
- High-level code and models import `backend/backend.zig`, never `cuda.zig` / `metal.zig` / other implementations (except test-only `_ = @import` in `main.zig`).
- Backend-specific types (`CUcontext` in `cuda.zig`, `hip*` function-pointer typedefs in `rocm.zig`) stay private to their backend file; Metal's `objc` types live in sibling `src/backend/objc.zig`, not `metal.zig`.
- Same pattern for `models/model.zig`, `tokenizer/tokenizer.zig`, `format/format.zig`.

### GPU backends
- A kernel that exists for the backend but is missing at load `@panic`s. Fail closed; never `@panic` into a CPU path on load failure.
- Per op, a backend either implements the kernel or deliberately routes to CPU with a comment; silent, unjustified routing is a defect. Current CPU-routed ops (non-exhaustive; match neighbors): `embLookup` on CUDA/ROCm/Metal (Vulkan GPU for f32/bf16/f16, CPU otherwise; WebGPU CPU-dequantizes one row for f32/q8_0/bf16/f16, CPU otherwise), Metal `softmax` below `softmax_cpu_threshold` (128) and `rmsNorm` <= `rms_norm_cpu_max_elems` (8192), `clampedSiluMul` on CUDA/ROCm/Vulkan/WebGPU (CPU; verified in each backend's `clampedSiluMul`; Metal: GPU above `clamped_silu_mul_cpu_max_elems` 16384, CPU at or below), CPU SDPA for KV layouts without a GPU kernel (`KvQuantType.cpuSdpaOnly` / `discreteGpuUsesCpuSdpa` in `src/ops/kv_quant.zig`), `gemm` as loop-of-GEMV where no batched kernel exists (ROCm/Vulkan/WebGPU always; CUDA except Q8_0; Metal also F16 and n_tok <= 3), CUDA `deltaNet` when `fn_deltanet_recurrence` is null. Fail-closed instead: WebGPU/Vulkan/CUDA/ROCm/Metal IQ2/IQ3/IQ1 GEMV (Metal keeps native IQ2_XXS), CPU IQ1.
- Gate routing in one place per op via a `KvQuantType` predicate or function-pointer null check, not backend name.
- `--allow-cpu-fallback` is a stub (warns, no-op). Do not add fallbacks behind it.

### Quantization
- Dequantize inside kernels via comptime-unrolled paths; no full f32 conversion on the hot path.
- Use explicit precision (`f32`, `f16`, `bf16`, `i8`) and tagged unions or `comptime` type parameters for mixed precision.

### Naming
- `camelCase` functions, `snake_case` variables/fields/params/files, `PascalCase` types.
- No magic numbers; thresholds are named module-level `const`s.

### Build
- Build system is `build.zig` + `build.zig.zon` only; no Makefile or C/C++ inference libraries. `scripts/` holds profiling, lint, pin, web-bundle, and CI helpers (`build.zig` shells out to checks, keeping the build graph Zig-only). `tools/` holds offline model-prep utilities (`tools/README.md`), never linked into `agave`; build/CI scripts belong in `scripts/`.
- `build.zig.zon` must keep zero Zig package dependencies. CLI is `src/cli.zig`; terminal I/O is `src/term.zig` (posix + `std.unicode`, no libc, `wcwidth`, or terminal frameworks).
- Preserve cross-compile targets matching `.github/workflows/ci.yml`: `x86_64-linux-gnu`, `aarch64-linux-gnu`, `aarch64-macos` (Metal off), `x86_64-linux-musl`, `aarch64-linux-musl` (static, CPU-only), plus `wasm32-freestanding`. Bare musl panics unless `-Denable-cuda=false -Denable-rocm=false -Denable-vulkan=false -Denable-webgpu=false`.
- Production is ReleaseFast and stripped (unstripped embeds host paths). `agave-debug` and tests use ReleaseSafe (Debug breaks GCC 16 `.sframe` linking). Do not switch tests to ReleaseFast: it no-ops `std.debug.assert`.
- One `-Denable-*` flag per architecture (7 archs + DFlash2 drafter; slugs differ from display names): `gemma4` (Gemma4), `diffusion-gemma` (DiffusionGemma), `qwen35` (Qwen3.5), `qwen4exp` (Qwen 3.8 Flash-Next and Qwen4 GGUF), `qwen4-exp` (Qwen4-Exp SafeTensors; requires `-Denable-qwen35`: it runs on the Qwen3.5 implementation, `src/models/model.zig`), `deepseek4` (DeepSeek V4), `llama4` (Llama 4), `dflash2` (DFlash2 drafter).
- Committed GPU kernel artifacts (`src/backend/kernels/**/*.ptx`, `.spv`, `.hsaco`, `.metal`, `.wgsl`) are `@embedFile`d and not rebuilt by `zig build`. Regenerate and commit after source edits or stale GPU code ships. CI checks PTX freshness only (`scripts/check-shader-artifacts.sh --ptx-only`, job `kernel-artifacts`); SPIR-V, ROCm, Metal, and WGSL are checked locally (full `scripts/check-shader-artifacts.sh` for SPIR-V):
  - PTX: `zig build ptx -Dcuda-sm=sm_120`, copy `zig-out/ptx/*.ptx` to `src/backend/kernels/cuda/`. `cuda.zig` embeds `all.ptx` only, while freshness checks every committed `.ptx`; `fused_ffn_q8_0_sm120.ptx` is the sole allowlisted orphan (no `.zig` source or `kernel_files` entry), leave unless hand-regenerated.
  - SPIR-V: `glslangValidator -V --target-env vulkan1.1 foo.comp -o foo.spv` per `.comp` in `src/backend/kernels/vulkan/` (pinned major 11; see `scripts/check-shader-artifacts.sh`).
  - ROCm: `zig build amdgcn`, copy `zig-out/rocm/kernels.hsaco` to `src/backend/kernels/rocm/kernels.hsaco` (`zig-out/rocm/kernels.o` is a relocatable ELF for manual linking, not the HSACO).
  - Metal and WGSL are hand-written; no compile step.
- Committed web bundles (`src/web/app.js`, `src/web/style.css`, `src/web/app.html.br`, `web/shell.js`, `web/style.css`, `web/agave.js`) are bun + Tailwind outputs (`src/server/server.zig` `@embedFile`s the `src/web/` files) and are not rebuilt by `zig build`. After editing `.tsx`/`.css` under `src/web/` or `web/`, run `bash scripts/build-web.sh` (or `zig build build-web`); `zig build check-web` (via `lint-web`) byte-compares and fails on drift.

### Errors, docs, tests
- Use explicit error sets and `try`/`catch`. Never `catch undefined`. Allow `catch {}` only when failure provably cannot affect state (advisory syscalls like `madvise`, thread affinity, best-effort cleanup, best-effort UI updates where OOM drops one action) or test cleanup; never swallow errors that lose data or hide failed operations.
- `std.debug.assert` for internal invariants; `pub` only for intended API.
- Public functions/structs get `///` (purpose, ownership, returns, errors); files get `//!`.
- `test` blocks go at the bottom of the relevant file, with target guards for backend tests.
- Changes under `src/backend/`, `src/models/`, `src/kvcache/` must include before/after metrics (throughput, TTFT, VRAM, bandwidth) via `agave model.gguf "prompt" --profile` (boolean flag) and `zig build bench` (see docs/CONTRIBUTING.md, "How to Debug Performance Regressions"). Regressions >5% require written justification; `zig build gate` enforces 5% against `benchmarks/baselines.json` on hosts with models.
- Keep kernel research and reference implementations in `research/kernels/` (Python/torch, `tilelang/`); port to native Zig + target IR before merging into `src/`.

### Prose
Applies to committed markdown, code comments, commit messages, and PR bodies. Whenever documentation is touched, evaluate it against these rules.
- **No em dashes.** Use a comma, period, colon, or parentheses; rewrite if none fit. Never substitute `--` or `...`. `zig build docs-check` fails on em dashes in markdown outside code spans/fences (skipping `vendor/`, `node_modules/`, `zig-out/`, `.zig-cache/`, `.git/`, `.scratch/`).
- **Maximize density.** Minimize wording while preserving exact meaning, precision, and intent; prefer concise, unambiguous language and compact structure. Cut redundancy, unnecessary qualifiers, throat-clearing, significance inflation, false agency, weasel words, and recaps that add no fact. Consolidate overlapping rules without changing meaning, scope, or precedence.
- **Preserve load-bearing content.** Keep all constraints, invariants, requirements, prohibitions, exceptions, verification steps, commands, flags, paths, references, numbers, units, symbol names, statuses, decisions, and meaningful hedges ("never store secrets", "not yet wired"). Leave machine-readable directives and functional code unchanged. Do not introduce assumptions, alter behavior, weaken requirements, or omit actionable details.
- **Cite specifically.** Name the file, line, commit, or measurement, or drop the claim.

### Models
- New models need a `megakernel_enabled` field (for `setMegakernel()` vtable dispatch) and a `ModelDesc` in `src/backend/mega_compose.zig` ([docs/MEGAKERNEL.md](docs/MEGAKERNEL.md) Tier 3).
- Fused FFN: `inline else => |be|` plus `comptime @hasDecl(@TypeOf(be.*), "fusedFfnGateUpSiluQ5K")` (matching the dispatched quant) so Metal methods do not compile on Linux `NullBackend` (pattern: `qwen35.zig` `mlpLayer`).
- Format prompts via chat templates; never hardcode role markers.

## Gotchas

**GPU sync before argmax.** GPU writes logits; CPU argmax must call `be.sync()` first or UMA platforms read stale data.

**Metal threadgroup memory <= 32KB.** Sum `q_local + kv_block + out_acc + scores + shared`. `makePipeline` fails silently without its error logging.

**WASM runs init, parse, and tokenize only.** A wasm32 SIMD codegen bug (invalid cast in vector lowering, first seen on Zig 0.16 + LLVM 21) blocks the forward pass: `agave_generate` tokenizes and reports token count instead of generating text. Status on Zig 0.17 + LLVM 22 is untested; the module builds. `zig build wasm` enables Gemma4 only.

**Kernel targets.** NVIDIA `nvptx64-cuda`, AMD `amdgcn-amdhsa`, Vulkan GLSL -> embedded SPIR-V, WebGPU WGSL. No OpenCL or PAL.

**macOS Vulkan** uses KosmicKrisp ICD:
`VK_ICD_FILENAMES=$(brew --prefix)/share/android-commandlinetools/emulator/lib64/vulkan/libkosmickrisp_icd.json`

## Zig 0.17

Pin is `.zigversion`; `build.zig` panics on mismatch. Keep only rules the compiler does not state plainly (silent capability loss, deprecated spellings that still compile, cache poisoning).

- `main()` takes `std.process.Init` (`init.io`, `init.gpa`, `init.minimal.args`); thread `io` through all I/O. Files: `Io.Dir.cwd().openFile(io, path, .{})`, `file.close(io)`, `file.readPositionalAll(io, buf, offset)`. Stdout/stderr: `Io.File.stdout()` / `Io.File.stderr()`, write with `posix.system.write(file.handle, ...)`.
- Durations: `sim_clock.monoMilli` / `monoNano` (MONOTONIC; `--sim-clock-ms` drives the run). `sim_clock.milliNow` is REALTIME (logs, seeds, epoch only). Raw `clock_gettime` stays in `src/sim_clock.zig` and micro-benchmarks only.
- Futex via `io`: `io.futexWaitUncancelable(u32, &atomic.raw, expected)`, `io.futexWake(u32, &atomic.raw, count)`.
- Mutating code without an `Io` in scope (tokenizer, tiered KV cache, one-time init) uses a `std.atomic.Value` spinlock, not `Io.Mutex` (tiered.zig `tier_lock`, bpe.zig `word_cache_lock`). `src/kvcache/prefetch.zig` holds `Io` and uses `Io.Mutex`.
- Allocators: `init.gpa`.
- No `errdefer |err|` capture: record needed state as it is raised (`replaceWithMode` in `src/durable_file.zig`).
- **`@hasDecl` sees only `pub` decls.** Optional model methods probed by `Model.from` (including test mocks) must be `pub fn` or the capability silently disables. Probes live in `src/models/model.zig`.
- Array repeat: `@splat(v)` against a known result type (`var x: [N]T = @splat(0)`); repeated multi-byte string: splat unit and flatten (`const u: [N][3]u8 = @splat("─".*); std.mem.sliceAsBytes(&u)`).
- Do not reintroduce deprecated aliases removed after 0.18 (still compile on 0.17.1; compiler does not warn): `std.fmt.bufPrint` -> `std.mem.print`; `std.fmt.allocPrint(a, ...)` -> `a.print(...)`; `std.mem.indexOf(u8, haystack, needle)` -> `std.mem.find(u8, haystack, needle)`, scalar search -> `std.mem.findScalar` (do not rename `indexOfScalar`/`indexOfPos` call sites: `indexOf` is the deprecated generic, `indexOfScalar` is current); `std.mem.lastIndexOf(u8, haystack, needle)` -> `std.mem.findLast`; `std.fs.max_path_bytes`/`std.fs.path` -> `std.Io.Dir.max_path_bytes`/`std.Io.Dir.path`; `@import("builtin").os` -> `builtin.target.os`; `std.debug.runtime_safety` -> `builtin.mode.runtimeSafety()`; `std.unicode.utf8Decode` -> `utf8ValidateSlice` (validate) / `Utf8View` (decode); `allocator.dupeZ(T, m)` -> `allocator.dupeSentinel(T, m, 0)`; `std.ascii.indexOfIgnoreCase` -> `findIgnoreCase`.
- Ceil division: `@divCeil(a, b)` in host code; `src/backend/kernels/` keeps the manual form (changing it regenerates committed artifacts and requires perf numbers).
- `@bitCast` is logical-bit: int to `[N]u8` puts LSB first on every target and rejects extern structs; use `std.mem.toBytes` / `@ptrCast` for memory bytes.
- Optimize modes are lowercase (`.debug`/`.safe`/`.fast`/`.small`); `.Debug`/`.ReleaseFast` aliases are removed after 0.18.
- Build: use `b.findProgramLazy` (`b.findProgram` poisons the configure cache, rerunning `build.zig` on every `zig build`); `addOutputFileArg` -> `addOutputFileArg2(path, .{})`; `b.build_root` -> `b.root`; `run.addPassthruArgs()` replaces direct `b.args` reads; tests use the default runner (`b.graph.zig_lib_directory` is gone).
