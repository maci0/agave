# Agave Engineering Standards

Zig LLM inference engine. No C/C++ ML libraries. Kernels, quants, and models are written here.

`CLAUDE.md` is a symlink to this file. Do not fork a second copy.

## Commands

```bash
zig build                          # agave (ReleaseFast, stripped) only; agave-debug (ReleaseSafe) and agave-bench are opt-in (`zig build debug` / `zig build bench`, or -Denable-debug=true / -Denable-bench=true)
zig build doctor                   # report whether this machine can run `zig build ci`, and name what is missing
zig build test                     # unit tests at ReleaseSafe so asserts fire
zig build test-fast                # the main src/ suite again at ReleaseFast (shipped mode: asserts are no-ops there, so it catches release-only breakage `test` cannot see). Not in `check`; run before a release. -Dtest-filter applies.
zig build test -Dsanitize-c=full   # the same unit tests under ASan+UBSan (CI sanitize job). `trap` = UBSan only. Off by default, so release binaries are unchanged.
zig build ci                        # full local CI gate: check + lint-web (incl. check-web) + lint-shell + lint-python
zig build check                    # fmt-check + docs hygiene + pin consistency + third-party notices + test-collection check + unit tests + Python unit tests + conv-store backup self-test (local CI gate)
zig build check-pins               # Zig/Docker reproducibility pins, uv.lock freshness, and exact third-party version pins agree (CI fmt-check job)
zig build check-reproducible       # build twice from different paths and byte-compare the binaries (CI reproducible-build job; compiles the engine twice)
zig build docs-check               # docs link and count hygiene (scripts/check-docs.py)
zig build check-third-party        # THIRD_PARTY_NOTICES.md covers every package bundled into the committed web artifacts (CI fmt-check job)
zig build check-test-collection    # every test-bearing file under src/ is reachable from a test root (scripts/check-test-collection.py; part of `zig build check`)
zig build conv-store-backup-test   # conversation store backup + restore self-test (docs/DURABILITY.md)
zig build lint-web                 # oxlint + tsc + UI smoke test + W3C (vnu) + ignorePatterns ratchet (CI lint-web; needs bun 1.4.2, Java)
zig build lint-shell               # shellcheck on scripts/*.sh (CI lint-shell)
zig build lint-python              # ruff check + ruff format --check on scripts/, tests/, tools/, research/ Python (CI lint-python)
zig build check-web                # committed bundles and stylesheets match a fresh bun + Tailwind build (CI lint-web)
zig build build-web                  # regenerate committed browser bundles (scripts/build-web.sh)
zig build test-python              # Python unit tests under scripts/ and tools/ (CI python-tests; stdlib only, no network)
zig build fmt                      # apply zig fmt to the paths CI checks
zig build fmt-check                # check formatting without writing
bun run lint                       # oxlint (web TypeScript; blocking in CI)
bun run typecheck                  # tsc --noEmit for src/web and web
zig build bench                    # agave-bench micro-benchmarks
zig build gate                     # decode tok/s and greedy determinism vs benchmarks/baselines.json. Needs models and the machine that recorded them, so it is not in `check` or `ci`. Baselines ship empty; record with `python3 scripts/perf-gate.py --update-baselines` (benchmarks/README.md)
zig build run -- model.gguf "hi"   # run the ReleaseFast binary without installing
./zig-out/bin/agave model.gguf "prompt"
./zig-out/bin/agave model.gguf --serve
./zig-out/bin/agave model.gguf --backend cpu|webgpu|vulkan|cuda|rocm|metal
zig build -Denable-<model>=false   # one per model; the flag slugs are not the display names, see Build
zig build -Denable-<backend>=false # cpu cuda metal rocm vulkan webgpu
zig build -Denable-debug=true      # also install agave-debug (off by default; `zig build debug` builds it on demand)
zig build -Denable-bench=true      # also install agave-bench (off by default; `zig build bench` builds it on demand)
zig build test -Dtest-filter=<str> # only tests whose name contains <str>. Repeat to AND filters. A filter matching no `test "..."` name aborts the build (an empty match would otherwise exit 0).
zig build test-file -- src/<file>.zig # every test in ONE file: the edit-test loop (scripts/test-file.sh). `zig test <src file>` dies with "import of file outside module path", so this bridges into src/ and cleans up after itself. Trailing args assert a test name exists; they do not filter.
zig build wasm                     # browser WASM module into zig-out/web/ (agave.wasm + the index.html, style.css, agave.js, shell.js the page loads), not src/web/. Compile only, see Gotchas.
zig build validate                 # every GPU kernel against the CPU backend. Needs the GPU; -Dvalidate-backend= picks it (default rocm).
zig build ptx [-Dcuda-sm=sm_120] # CUDA kernels to zig-out/ptx/*.ptx (see Build: commit them)
zig build amdgcn -Drocm-arch=gfx1100  # ROCm kernels to zig-out/rocm/kernels.hsaco (see Build). Both sm/arch defaults must match the committed artifacts or CI's PTX freshness job fails.
```

Every flag, including `--spec-mode`: `agave --help`, or the `cli_specs` table in `src/main.zig`. `agave schema` prints the CLI Spec 0.4 document and loads no model. `-o` / `--output` is `auto`, `text`, or `json` and goes before the command; `auto` stays text on a pipe. `--json` is `--output json`. `agave calibrate --output` is still the `.cal` path.

After backend or model interface changes run `zig build`, not only `zig build test`.

`zig build ci` is what a workstation reproduces. CI also runs, not covered by `zig build ci`: the macOS test job, Docker build, cross-compile matrix, `scripts/build-wasm.sh` (the `zig build wasm` step plus a servability check), PTX freshness (`scripts/check-shader-artifacts.sh --ptx-only`), a bounded fuzz pass (`zig build test --fuzz=1000`), an ASan+UBSan pass (`zig build test -Dsanitize-c=full`), and the reproducible-build byte-compare (`zig build check-reproducible`). Full matrix: [docs/CONTRIBUTING.md](docs/CONTRIBUTING.md); doc index: [docs/DOCUMENTATION.md](docs/DOCUMENTATION.md).

Dispatchers: `src/backend/backend.zig`, `src/models/model.zig`, `src/format/format.zig`, `src/tokenizer/tokenizer.zig`. `--serve` UI is `src/web/` (Preact in `app.tsx`, Tailwind 4 in `app.css`, shadcn primitives in `ui/`; `scripts/build-web.sh` bundles them into the committed `src/web/app.js` and `src/web/style.css`). Browser WASM shell is `web/` (Preact in `shell.tsx`, `shell.css`), not `src/web/`. Both surfaces reach Preact through the `vendor/react` shims, not through React.

## Invariants

Non-negotiable. Every change must respect all of them.

### Hot path (token generation)
- Zero allocations, zero syscalls, zero locks. No exceptions.
- `inline` small math helpers in tight loops (`silu`, `bf16ToF32`, `sigmoid`). Not large or init-only functions.
- Data-parallel CPU work uses `ThreadPool.parallelFor()`. Do not `std.Thread.spawn` for compute. Server and KV-prefetch workers may spawn.
- Pool signaling: atomics (`std.atomic.Value(T)`), not mutexes.

### Comptime
- If a type or hardware feature is known at compile time, it is a `comptime` parameter.
- Backend dispatch is a tagged union with `inline else`. No vtable in the hot path.
- Prefer Zig `@` builtins: `@Vector`/`@reduce`/`@splat`, `@exp`/`@sqrt`/`@mulAdd`, `@memcpy`/`@memset`, `@bitCast`/`@intCast`.

### Memory
- Functions that allocate take `std.mem.Allocator`. No global allocators.
- `defer obj.deinit()` immediately after acquire. `errdefer` for error-path-only cleanup. No manual cleanup in `catch`.
- `std.heap.page_allocator` only in one-time init (and page-aligned weight buffers). Forbidden in the hot path.
- Tests use `std.testing.allocator`.

### Dispatcher
- High-level code and models import `backend/backend.zig`, never `cuda.zig` / `metal.zig` / other implementations. Test-only `_ = @import` in `main.zig` is the exception.
- Backend-specific types (`CUcontext` in `cuda.zig`, the `hip*` function-pointer typedefs in `rocm.zig`) stay private to their backend file. Metal's `objc` types live in `src/backend/objc.zig`, its sibling, not in `metal.zig`.
- Same pattern: `models/model.zig`, `tokenizer/tokenizer.zig`, `format/format.zig`.

### GPU backends
- A kernel that exists for that backend but is missing at load `@panic`s. Fail closed; never `@panic` into a CPU path on load failure.
- Per op, a backend either implements the kernel or deliberately routes to CPU, and that choice is commented. Both are fine; a silent, unjustified third option is the defect. CPU-routed today (match the neighbours; this list is not exhaustive): `embLookup` on CUDA/ROCm/Metal, Metal `softmax` below `softmax_cpu_threshold` (128), `clampedSiluMul` on CUDA/ROCm/Vulkan/WebGPU (Metal: GPU kernel above 16384 elements, CPU at or below), CPU SDPA for KV layouts with no GPU kernel (`KvQuantType.cpuSdpaOnly` / `discreteGpuUsesCpuSdpa` in `src/ops/kv_quant.zig`), `gemm` as loop-of-GEMV where no batched kernel exists (ROCm/Vulkan/WebGPU always; CUDA except Q8_0; Metal also F16), CUDA `deltaNet` when `fn_deltanet_recurrence` is null. Fail-closed instead: WebGPU/Vulkan IQ2/IQ3/IQ1 GEMV, CPU IQ1.
- Keep the decision in one place per op: gate on a `KvQuantType` predicate or a function-pointer null check, not on backend name.
- `--allow-cpu-fallback` is a stub (warns, does nothing). Do not add CPU fallbacks behind it.

### Quantization
- Dequant happens inside the kernel via comptime-unrolled paths. No full f32 conversion on the hot path.
- Explicit precision: `f32`, `f16`, `bf16`, `i8`. Mixed precision: tagged union or `comptime` type parameter.

### Naming
- `camelCase` functions, `snake_case` variables/fields/params, `PascalCase` types, `snake_case` files.
- No magic numbers. Thresholds are named module-level `const`s.

### Build
- Build system is `build.zig` + `build.zig.zon` only. Do not add a Makefile or C/C++ inference libraries. `scripts/` holds the profiling, lint, pin, web-bundle, and CI job helpers; `build.zig` shells out to its lint, pin, docs, and artifact checks, but the build graph itself is Zig-only. `tools/` is offline model-prep utilities (`tools/README.md`), never linked into `agave`; anything the build or CI must run goes in `scripts/`.
- `build.zig.zon` has zero Zig package dependencies. Keep it that way. CLI is `src/cli.zig`. Terminal I/O is `src/term.zig` (posix + `std.unicode`, no libc, no `wcwidth`, no terminal frameworks).
- Cross-compile must keep working, matching `.github/workflows/ci.yml`: `x86_64-linux-gnu`, `aarch64-linux-gnu`, `aarch64-macos` (Metal off), `x86_64-linux-musl`, `aarch64-linux-musl` (static, CPU-only), plus the separate `wasm32-freestanding` build.
- Production is ReleaseFast and stripped (unstripped binaries embed host paths). `agave-debug` and tests are ReleaseSafe: Debug optimize mode breaks linking with GCC 16 `.sframe`. Do not switch tests to ReleaseFast: that no-ops `std.debug.assert`.
- One `-Denable-*` model flag per architecture: 7 architectures, plus the DFlash2 block-diffusion drafter. The slug is not the display name: `gemma4` (Gemma4), `diffusion-gemma` (DiffusionGemma), `qwen35` (Qwen3.5), `qwen4exp` (Qwen 3.8 Flash-Next GGUF), `qwen4-exp` (Qwen4-Exp SafeTensors), `deepseek4` (DeepSeek V4), `llama4` (Llama 4), `dflash2` (DFlash2 drafter).
- Committed GPU kernel artifacts (`src/backend/kernels/**/*.ptx`, `.spv`, `.hsaco`, `.metal`, `.wgsl`) are `@embedFile`d and are *not* rebuilt by `zig build`. Editing a kernel source without regenerating its artifact ships stale GPU code, and CI's kernel-freshness job (`scripts/check-shader-artifacts.sh --ptx-only`) fails on PTX drift. Regenerate and commit:
  - PTX: `zig build ptx -Dcuda-sm=sm_120`, copy `zig-out/ptx/*.ptx` into `src/backend/kernels/cuda/`. `cuda.zig` embeds `all.ptx` only, but every committed `.ptx` must be regenerated together. One committed file, `fused_ffn_q8_0_sm120.ptx`, is not produced by the step (no matching `.zig` source or `kernel_files` entry); leave it unless you regenerate it by hand.
  - SPIR-V: `glslangValidator -V --target-env vulkan1.1` per `.comp` in `src/backend/kernels/vulkan/`.
  - ROCm: `zig build amdgcn`, copy `zig-out/rocm/kernels.hsaco` to `src/backend/kernels/rocm/kernels.hsaco`. The step also installs `zig-out/rocm/kernels.o` (relocatable ELF, for manual linking only); it is not the HSACO.
  - Metal and WGSL are hand-written; no compile step.
- The committed web bundles are the same class of artifact: `src/web/app.js`, `src/web/style.css`, `web/shell.js`, `web/style.css`, and `web/agave.js` are bun + Tailwind outputs, `@embedFile`d by `server.zig` or shipped as-is, and not rebuilt by `zig build`. Edit a `.tsx` or `.css` under `src/web/` or `web/` without `bash scripts/build-web.sh` and you ship the old bundle; `zig build check-web` (via `lint-web`) byte-compares and fails.

### Errors, docs, tests
- Explicit error sets and `try`/`catch`. Never `catch undefined`. `catch {}` only where the failure provably cannot affect state (advisory syscalls like `madvise`, thread affinity, best-effort cleanup, best-effort UI updates where OOM drops one action) or in test cleanup; never to swallow an error that loses data or hides a failed operation.
- `std.debug.assert` for internal invariants. `pub` only for intended API.
- Public functions and structs get `///` (purpose, ownership, returns, errors). Files get `//!`.
- `test` blocks at the bottom of the relevant file. Backend tests use target guards.
- Changes under `src/backend/`, `src/models/`, `src/kvcache/` ship before/after numbers (throughput, TTFT, VRAM, bandwidth) for the touched op. Measure with `agave model.gguf "prompt" --profile` (`--profile` is a boolean flag) and `zig build bench` (see docs/CONTRIBUTING.md, "How to Debug Performance Regressions"). A >5% regression needs a written justification in the change. `zig build gate` enforces that 5% against `benchmarks/baselines.json` on a machine that has the models.
- Kernel research and reference implementations stay in `research/kernels/` (Python/torch tooling plus `tilelang/` experiments). Port to native Zig + target IR before merging into `src/`.

### Prose
Applies to committed markdown, code comments, commit messages and PR bodies.
- **No em dashes.** Use a comma, period, colon, or parentheses; rewrite the sentence if none fit. Not `--` or `...` either. `zig build docs-check` fails on one in markdown outside code spans and fences.
- Cut what carries no meaning. No throat-clearing, significance inflation, false agency, or closing recaps that add no fact.
- No vague attribution. Name the file, line, commit, or measurement, or drop the claim.
- Facts are load-bearing: numbers, units, flags, symbol names and hedges that carry meaning ("never store secrets", "not yet wired") survive any rewrite.

### Models
- New models: `megakernel_enabled` field so `setMegakernel()` vtable dispatch works; `ModelDesc` in `src/backend/mega_compose.zig` ([docs/MEGAKERNEL.md](docs/MEGAKERNEL.md) Tier 3).
- Fused FFN: `inline else => |be|` plus `comptime @hasDecl(@TypeOf(be.*), "fusedFfnGateUpSiluQ5K")` (exact decl for the quant dispatched on) so Metal methods do not compile on Linux `NullBackend`. Pattern: `qwen35.zig` `mlpLayer`.
- Chat templates for prompt formatting. No hardcoded role markers.

## Gotchas

**GPU sync before argmax.** GPU writes logits. CPU argmax must `be.sync()` first or UMA platforms read stale data.

**Metal threadgroup memory ≤ 32KB.** Sum `q_local + kv_block + out_acc + scores + shared`. `makePipeline` fails silently without its error logging.

**WASM runs init, parse, and tokenize only.** A wasm32 codegen bug (invalid cast in SIMD vector lowering), first hit on Zig 0.16 + LLVM 21, blocks the forward pass: `agave_generate` is exported and tokenizes, then reports the token count instead of generating text. Whether Zig 0.17 + LLVM 22 still miscompiles it is untested; the module builds. `zig build wasm` compiles with Gemma4 only; every other arch is off there.

**Kernel targets.** NVIDIA `nvptx64-cuda`, AMD `amdgcn-amdhsa`. Vulkan = GLSL compute → embedded SPIR-V. WebGPU = WGSL. No OpenCL or PAL.

**macOS Vulkan** uses the KosmicKrisp ICD:
`VK_ICD_FILENAMES=$(brew --prefix)/share/android-commandlinetools/emulator/lib64/vulkan/libkosmickrisp_icd.json`

## Zig 0.17

The `.zigversion` pin is 0.17.1; `build.zig` panics on any other version. Rules below that restate the compiler error are worth keeping only where the error misleads (silent capability loss, removed syntax, cache poisoning).

- `main()` takes `std.process.Init`: `init.io`, `init.gpa`, `init.minimal.args`. Thread `io` through all I/O.
- Files: `Io.Dir.cwd().openFile(io, path, .{})`, `file.close(io)`, `file.readPositionalAll(io, buf, offset)`.
- Stdout/stderr: `Io.File.stdout()` / `Io.File.stderr()`, write with `posix.system.write(file.handle, ...)`.
- Durations: `sim_clock.monoMilli` / `sim_clock.monoNano` (CLOCK_MONOTONIC; override drives tests, and `--sim-clock-ms` drives a whole run). `sim_clock.milliNow` is REALTIME: logs, seeds, epoch only. Raw `clock_gettime` stays in `src/sim_clock.zig` and micro-benchmarks only.
- Futex: `io.futexWaitUncancelable(u32, &atomic.raw, expected)`, `io.futexWake(u32, &atomic.raw, count)`.
- Mutex: `Io.Mutex`, `lockUncancelable(io)` / `unlock(io)`, where an `Io` is in scope. Code without one (tokenizer, tiered KV cache, one-time init) locks with a `std.atomic.Value` spinlock.
- Allocators: `init.gpa`. `std.heap.DebugAllocator` is deprecated; its replacement `SafeAllocator` never reuses memory, so it does not belong in benchmarks or long runs.
- Build: `mod.link_libc = true`, `mod.linkFramework("Metal", .{})` on Module, not Step.Compile.
- `@Type()` is gone: `@Int()`, `@Enum()`, `@Struct()`, `@Union()`.
- ArrayList: `.empty`, pass allocator to every method (`list.append(allocator, val)`).
- **No `**` operator.** Array repeat is `@splat(v)` against a known result type (`var x: [N]T = @splat(0)`). A repeated multi-byte string has no direct form: splat the unit and flatten, `const u: [N][3]u8 = @splat("─".*); std.mem.sliceAsBytes(&u)`.
- **No `errdefer |err|` capture.** Record what the handler needs as it is raised (see `replaceWithMode` in `src/durable_file.zig`).
- **`@hasDecl` sees only `pub` decls.** Every optional model method probed by the `Model.from` vtable must be `pub fn` or the capability silently turns off. Test mocks included. Probes live in `src/models/model.zig`.
- `@typeInfo` is struct-of-arrays: `.@"struct".field_names` / `.field_types`, `.@"enum".field_names` / `.field_values`, `.@"fn".param_types`. No `.fields`, no `field.name` / `field.type`.
- `allocator.dupeZ(T, m)` is `allocator.dupeSentinel(T, m, 0)`. `std.ascii.indexOfIgnoreCase` is `findIgnoreCase`.
- Deprecated aliases (removed after 0.18), do not reintroduce: `std.fmt.bufPrint` is `std.mem.print`; `std.fmt.allocPrint(a, ...)` is `a.print(...)`; `std.mem.indexOf*` / `lastIndexOf*` are `find*` (`findScalar`, `findScalarLast`, `findLast`, ...); `std.fs.max_path_bytes` / `std.fs.path` are `std.Io.Dir.max_path_bytes` / `std.Io.Dir.path`; `@import("builtin").os` / `.cpu` / `.abi` are `builtin.target.os` / ...; `std.debug.runtime_safety` is `builtin.mode.runtimeSafety()`; `std.unicode.utf8Decode` is `utf8ValidateSlice` (validate only) or `Utf8View` (decode).
- `std.mem.copyForwards` is `@memmove`, which needs equal lengths: slice the destination (`@memmove(dst[0..src.len], src)`).
- Ceil division is `@divCeil(a, b)`, not `(a + b - 1) / b`. Host code uses it; GPU/CPU kernel sources under `src/backend/kernels/` keep the manual form, because changing them regenerates committed artifacts and needs perf numbers.
- `@bitCast` is logical-bit: int to `[N]u8` puts the least significant byte first on every target, and extern structs are rejected. For memory bytes use `std.mem.toBytes` / `@ptrCast`.
- Optimize modes are lowercase: `.debug` / `.safe` / `.fast` / `.small`. The `.Debug` / `.ReleaseFast` spellings are aliases removed after 0.18. `std.builtin` is an alias of `std.lang`.
- Build: `b.findProgram` poisons the configure cache (build.zig reruns on every `zig build`); use `b.findProgramLazy`, which returns a `LazyPath` and fails the step that needs it. `addOutputFileArg` is `addOutputFileArg2(path, .{})`. `b.build_root` is `b.root` (a `Cache.Path`, so `b.root.openDir(io, sub, .{})`); `if (b.args)` is `run.addPassthruArgs()`; `b.graph.zig_lib_directory` is gone, so a `Step.Compile.TestRunner` cannot name the stock runner and tests use the default.
