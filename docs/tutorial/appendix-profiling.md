# Appendix: Profiling and Debugging

**Prerequisites:** [Chapter 11: Metal Backend Internals](11-metal-backend-internals.md#profiling-counters), [Chapter 13: Batched Dispatch and Fusion](13-batched-dispatch-and-fusion.md)

> After this appendix you can use `--profile` to identify bottleneck ops, read dispatch counters, and diagnose regressions.

Performance regressions are silent: the model still runs, just slower. Agave includes built-in instrumentation for per-operation timing and dispatch, barrier, and sync counters.

## --profile Flag

`--profile` instruments the inference pipeline and prints per-operation durations and backend counters after each token.

```mermaid
flowchart LR
    classDef setup     fill:#e2e5e8,stroke:#5f7480,color:#25333a
    classDef sync      fill:#d0dac9,stroke:#7d9b6a,color:#2f3f26
    classDef migration fill:#f9f3ea,stroke:#c4823a,color:#4a3116
    classDef success   fill:#a9ba9e,stroke:#5f7f4c,color:#1e2b18
    classDef danger    fill:#e8c3c3,stroke:#c05c5c,color:#4a1c1c
    classDef optional  fill:#d2bcb6,stroke:#a97f75,color:#3d2520

    CLI["--profile flag"]:::setup
    Enable["PerfCounters.enabled = true\nMetalBackend.profile_counters = true"]:::setup
    Forward["Model forward()"]:::sync
    OpWrap["Per-op start()/end() wraps\n(with GPU sync between)"]:::sync
    Accumulate["Accumulate times_us[]\ncounts[] per Op enum"]:::migration
    TokenEnd["End of token"]:::migration
    Reset["resetCounters()\n(dispatch/barrier/sync → 0, profile_counters = true)"]:::setup
    Report["perf.report()\nPrint table + Metal counters"]:::success

    CLI --> Enable
    Enable --> Forward
    Forward --> OpWrap
    OpWrap --> Accumulate
    Accumulate --> TokenEnd
    TokenEnd --> Reset
    TokenEnd --> Report
    Reset --> Forward

    subgraph Hot["Per-token loop"]
        Forward
        OpWrap
        Accumulate
        TokenEnd
        Reset
    end
```

Add `--profile` to any inference command:

```bash
./zig-out/bin/agave model.gguf --profile "Test prompt"
```

**Output per token:**

```
Token 15: "world" (151ms)
  embedLookup: 0.2ms
  layer 0: 8.1ms (rmsNorm: 0.3ms, gemv×3: 6.2ms, rope: 0.1ms, sdpa: 1.3ms, ...)
  layer 1: 8.0ms
  ...
  layer 31: 8.1ms
  final_norm: 0.3ms
  lm_head_gemv: 12.1ms

Metal counters:
  Dispatches: 994
  Barriers: 690
  Syncs: 1
```

**Output includes:** per-operation timings (gemv, rmsNorm, sdpa, etc.), per-layer totals, and backend dispatch/barrier/sync counts (Metal, CUDA, ROCm).

**Cost:** ~50% throughput loss from extra GPU syncs required to flush command buffers before timing.

**Use for:** debugging regressions, finding slow ops, and verifying optimizations (e.g., gemvMulti dispatch reduction). Do not use in production.

## Profiling Implementation

### Timing Individual Operations

```text
Op: enum { emb_lookup, rms_norm, gemv_qkv, gemv_out, gemv_ffn,
           deinterleave, rope, sdpa, sigmoid_mul, silu_mul,
           gelu_mul, add, deltanet, total_layer }

PerfCounters:
    counts: [n_ops]u64 = 0
    times_us: [n_ops]u64 = 0
    n_tokens: u64 = 0
    enabled: bool = false

    start():
        if not enabled: return 0
        # reads CLOCK_MONOTONIC directly via the private nanoTimestamp() helper,
        # avoiding Io virtual dispatch overhead in the hot path
        return nanoTimestamp()

    end(op, t0):
        if not enabled: return
        elapsed = (nanoTimestamp() - t0) / 1000
        times_us[op] += elapsed
        counts[op] += 1
```

**Implementation:** [`src/perf.zig`](../../src/perf.zig) (`Op`, `PerfCounters.start`/`end`)

### Instrumented Operation

GPU work is deferred; without `sync()` between dispatch and timing, you measure only CPU queue time (~5 µs) instead of GPU execution.

```mermaid
sequenceDiagram
    participant CPU as CPU (model forward)
    participant GPU as GPU (Metal/CUDA)
    participant Perf as PerfCounters

    CPU->>Perf: t = perf.start() → nanoTimestamp()
    CPU->>GPU: be.gemv(x, w, y, n, k)  [queued, not yet run]
    CPU->>GPU: be.sync()  [block until GPU finishes]
    GPU-->>CPU: done
    CPU->>Perf: perf.end(.gemv_qkv, t)
    Note over Perf: elapsed = now - t<br/>times_us[gemv_qkv] += elapsed<br/>counts[gemv_qkv] += 1
```

```text
t = perf.start()

be.gemv(x, w, y, n, k)
be.sync()                    # flush GPU work so timing reflects real execution

perf.end(gemv_qkv, t)
```

**Implementation:** [`src/models/qwen35.zig`](../../src/models/qwen35.zig) (`perf.start`/`sync`/`perf.end` wrapping around `gemv`)

**Trade-off:** Per-op `sync()` serializes execution (~50% throughput loss), so timing stays behind `--profile`.

### Per-Layer Usage

Each forward-pass op is wrapped in `start()`/`end()`:

```text
# attention layer
t = perf.start()
be.rmsNorm(x, w, eps)
perf.end(rms_norm, t)

t = perf.start()
be.gemvMulti(qkv_ops)
perf.end(gemv_qkv, t)

t = perf.start()
be.rope(q, k, freqs, pos)
perf.end(rope, t)

t = perf.start()
be.sdpa(q, k, v, out, ...)
perf.end(sdpa, t)
```

**Implementation:** [`src/models/qwen35.zig`](../../src/models/qwen35.zig) (attention layer, per-op `start`/`end` wraps)

At generation end, `perf.report()` prints per-op call counts, total and average time, and percentage breakdown.

## Backend Dispatch Counters

### Metal Counters

Metal tracks three granularities: dispatches (kernel invocations), barriers (serializing consecutive dispatches), and syncs (flushing the GPU queue to the CPU). Deviating from the expected range signals a specific bottleneck or bug:

```mermaid
graph TD
    classDef setup     fill:#e2e5e8,stroke:#5f7480,color:#25333a
    classDef sync      fill:#d0dac9,stroke:#7d9b6a,color:#2f3f26
    classDef migration fill:#f9f3ea,stroke:#c4823a,color:#4a3116
    classDef success   fill:#a9ba9e,stroke:#5f7f4c,color:#1e2b18
    classDef danger    fill:#e8c3c3,stroke:#c05c5c,color:#4a1c1c
    classDef optional  fill:#d2bcb6,stroke:#a97f75,color:#3d2520

    Dispatch["Dispatch\n(one kernel invocation)\nOptimal: 300-600"]:::setup
    Barrier["Barrier\n(serializes two dispatches)\nOptimal: 300-700"]:::setup
    Sync["Sync / Flush\n(CPU waits for GPU)\nOptimal: 1-3"]:::setup
    HighDisp["Fuse ops or use megakernel"]:::migration
    LowDisp["Audit batching (gemvMulti, etc.)"]:::migration
    HighBarr["Check batch_mode flag\nGroup ops before barrier"]:::migration
    LowBarr["Risk: GPU reads stale data"]:::danger
    HighSync["Move CPU work to GPU kernel\n(e.g. Q/gate split)"]:::danger
    ZeroSync["CPU may read stale GPU output"]:::danger

    Dispatch -->|"too high >1000\n→ dispatch overhead dominates"| HighDisp
    Dispatch -->|"too low <100\n→ missing parallelism"| LowDisp
    Barrier -->|"too high >1000\n→ serialized execution"| HighBarr
    Barrier -->|"too low <100\n→ missing sync"| LowBarr
    Sync -->|"high >10\n→ CPU/GPU round-trips"| HighSync
    Sync -->|"zero\n→ suspicious"| ZeroSync
```

```text
MetalBackend:
    dispatch_count: u32 = 0
    barrier_count: u32 = 0
    sync_count: u32 = 0
    profile_counters: bool = false

    encode(...):
        ... dispatch kernel ...
        if profile_counters: dispatch_count += 1

        ... insert barrier ...
        if not batch_mode:
            ... barrier ...
            if profile_counters: barrier_count += 1

    flush():
        ... commit command buffer ...
        if profile_counters: sync_count += 1
```

**Implementation:** [`src/backend/metal.zig`](../../src/backend/metal.zig) (`dispatch_count`, `barrier_count`, `sync_count`, gated by `profile_counters`)

**Reset per token:**

```text
resetCounters():
    dispatch_count = 0
    barrier_count = 0
    sync_count = 0
    profile_counters = true
```

**Implementation:** [`src/backend/metal.zig`](../../src/backend/metal.zig) (`resetCounters`)

**Print at first decode token:**

```text
# only when --profile is on, first decode token
if perf.enabled and kv_seq_len == 1:
    if comptime(os == macos):
        switch be:
            metal -> |be| log.warn("Metal stats: {dispatch_count} dispatches, "
                                    "{barrier_count} barriers, {sync_count} syncs")
            else -> ()
```

**Implementation:** [`src/models/qwen35.zig`](../../src/models/qwen35.zig) (Metal stats print, gated on `perf.enabled` and `kv_seq_len == 1`)

Counters live on the `.metal` union variant (not a `g_profile` global) and print once on the first decode step (`perf.enabled` and `kv_seq_len == 1`).

### Interpreting Counts

- **Dispatches:** >1000 means dispatch overhead from many small kernels; 300-600 is optimal for batched/fused ops; <100 suggests missing parallelism.
- **Barriers:** >1000 indicates serialized execution blocking GPU overlap; 300-700 reflects batching where possible; <100 risks missing synchronization.
- **Syncs:** >10 means excessive CPU/GPU round-trips; 1-3 is optimal (argmax, embedding lookup); 0 is suspicious (CPU may read stale GPU data).

**Example:** Qwen3.5 optimization reduced syncs from 18 → 1 per token (+15% throughput).

## Missing Kernel Policy

GPU backends must **never silently fall back to CPU**; missing kernels must `@panic` with an actionable error.

### Enforcement

```text
gemvMlxQ(x, weight, scales, biases, y, n, k, bits, group_size):
    pipeline = switch bits:
        4 -> pipe_gemv_mlx_q4
        6 -> pipe_gemv_mlx_q6
        8 -> pipe_gemv_mlx_q8
        else -> panic("Metal MLX GEMV: unsupported bit width")
    ... dispatch ...
```

**Implementation:** [`src/backend/metal.zig`](../../src/backend/metal.zig) (`gemvMlxQ`, 4/6/8-bit pipelines, `@panic` on anything else)

Panic messages must name the unsupported configuration and suggest a workaround (`--backend cpu` or a supported quant). Metal supports 4-, 6-, and 8-bit MLX GEMV; any other width (e.g., bits=3) panics with "Metal MLX GEMV: unsupported bit width".

### Why @panic?

**Alternative (silent fallback):**

```text
# ANTI-PATTERN: silent fallback, do not do this
gemvMlxQ(...):
    if bits == 6:
        be.sync()             # flush GPU
        cpuGemvMlxQ(...)      # silently run on CPU instead
        return
    ... GPU path ...
```

Silent fallback hides CPU-speed execution until someone profiles. With `@panic`, the failure and next step are immediate:

```
$ ./agave model-3bit-mlx.gguf "Hello"
thread 1 panic: Metal MLX GEMV: unsupported bit width
```

### CPU Fallback Exceptions

```mermaid
flowchart TD
    classDef setup     fill:#e2e5e8,stroke:#5f7480,color:#25333a
    classDef sync      fill:#d0dac9,stroke:#7d9b6a,color:#2f3f26
    classDef migration fill:#f9f3ea,stroke:#c4823a,color:#4a3116
    classDef success   fill:#a9ba9e,stroke:#5f7f4c,color:#1e2b18
    classDef danger    fill:#e8c3c3,stroke:#c05c5c,color:#4a1c1c
    classDef optional  fill:#d2bcb6,stroke:#a97f75,color:#3d2520

    Op["GPU backend op called"]:::setup
    IsEmb{"op == embLookup?"}
    IsSoftmax{"op == softmax?"}
    BelowThresh{"n < 128\n(softmax_cpu_threshold)?"}
    IsImpl{"kernel\nimplemented?"}
    CpuEmb["CPU path\ncpuFallback().embLookup()\nSingle-row dequant: ~2us\nGPU dispatch overhead: ~10us\nCPU always wins here"]:::success
    CpuSoftmax["CPU path\ncpuFallback().softmax()\nCPU SIMD: ~2us for n=128\nvs GPU dispatch: ~10us base"]:::success
    GpuSoftmax["GPU path\ndispatch softmax kernel\nWorth it for n>=128\n(CPU: ~15us, GPU: ~3us)"]:::sync
    GpuKernel["GPU path\ndispatch kernel\nnormal execution"]:::sync
    Panic["@panic\n'Metal X not implemented\nuse --backend cpu or\nconvert to supported format'\nuser sees error immediately"]:::danger

    Op --> IsEmb
    IsEmb -->|"yes"| CpuEmb
    IsEmb -->|"no"| IsSoftmax
    IsSoftmax -->|"yes"| BelowThresh
    IsSoftmax -->|"no"| IsImpl
    BelowThresh -->|"yes: tiny n\ndispatch overhead dominates"| CpuSoftmax
    BelowThresh -->|"no: large n\nGPU wins"| GpuSoftmax
    IsImpl -->|"yes"| GpuKernel
    IsImpl -->|"no"| Panic

    subgraph Allowed["Allowed CPU fallbacks (performance-justified)"]
        CpuEmb
        CpuSoftmax
    end

    subgraph GPU["GPU execution"]
        GpuKernel
        GpuSoftmax
    end
```

Only two exceptions are allowed, both documented with performance justification:

#### 1. embLookup (Single-Row Read)

```text
embLookup(table, token_id, output, dim):
    # single-row lookup is faster on CPU than GPU dispatch overhead.
    # cpuFallback() flushes first, so any pending GPU writes (e.g. a preceding
    # rmsNorm output) are visible before the CPU reads the embedding table.
    cpu = cpuFallback()
    cpu.embLookup(table, token_id, output, dim)
```

**Implementation:** [`src/backend/metal.zig`](../../src/backend/metal.zig) (`embLookup`, permitted CPU fallback)

Single-row CPU SIMD dequant (~2 µs) beats GPU dispatch overhead (~10 µs). GPU only wins for batched embedding lookup, not single-token decode.

#### 2. Tiny Softmax (Below Threshold)

```text
softmax_cpu_threshold: usize = 128

softmax(data, n):
    if n < softmax_cpu_threshold:
        # dispatch overhead dominates for tiny softmax.
        # cpuFallback() flushes pending GPU work so the CPU reads current data.
        cpu = cpuFallback()
        cpu.softmax(data, n)
        return
    ... GPU path ...
```

**Implementation:** [`src/backend/metal.zig`](../../src/backend/metal.zig) (`softmax_cpu_threshold`, `softmax`, permitted CPU fallback)

Base GPU dispatch costs ~10 µs: softmax(128) takes ~2 µs on CPU SIMD, whereas softmax(1024) takes ~15 µs on CPU vs ~3 µs on GPU.

## Debugging Performance Regressions

### Workflow

```mermaid
flowchart TD
    classDef setup     fill:#e2e5e8,stroke:#5f7480,color:#25333a
    classDef sync      fill:#d0dac9,stroke:#7d9b6a,color:#2f3f26
    classDef migration fill:#f9f3ea,stroke:#c4823a,color:#4a3116
    classDef success   fill:#a9ba9e,stroke:#5f7f4c,color:#1e2b18
    classDef danger    fill:#e8c3c3,stroke:#c05c5c,color:#4a1c1c
    classDef optional  fill:#d2bcb6,stroke:#a97f75,color:#3d2520

    Step1["1. Establish baseline\ngit checkout main\n--profile > baseline.txt"]:::setup
    Step2["2. Test change\ngit checkout feature\n--profile > feature.txt"]:::setup
    Step3["3. Diff profiles\ndiff baseline.txt feature.txt\ncheck dispatch/barrier/sync deltas"]:::sync
    Step4{"4. Isolate\nregression found?"}
    Step5["5. Fix\nmove CPU work to GPU kernel\nrestore batching\neliminate extra syncs"]:::migration
    Step6["6. Verify\nre-run --profile\nconfirm counters match baseline"]:::sync
    Regression["regression identified\n(e.g. +16 syncs = DeltaNet layers\nmoved split to CPU)"]:::danger
    NoReg["no regression\ncheck for silent\ncorrectness issues"]:::optional
    Done["done: merge"]:::success

    Step1 -->|"record expected\ndispatch/barrier/sync counts"| Step2
    Step2 -->|"capture feature\nbranch numbers"| Step3
    Step3 --> Step4
    Step4 -->|"yes"| Regression
    Step4 -->|"no obvious delta"| NoReg
    Regression -->|"comment out\nchanges one by one"| Step5
    Step5 -->|"regression fixed"| Step6
    Step6 -->|"counters match\nbaseline"| Done
    Step6 -->|"still regressed"| Step5

    subgraph Measure["Measure"]
        Step1
        Step2
        Step3
    end

    subgraph Diagnose["Diagnose"]
        Step4
        Regression
        NoReg
    end

    subgraph Remediate["Remediate"]
        Step5
        Step6
        Done
    end
```

1. **Baseline on `main`:**

   ```bash
   git checkout main
   ./zig-out/bin/agave model.gguf --profile "Test" > baseline.txt
   ```

2. **Profile the branch:**

   ```bash
   git checkout feature
   ./zig-out/bin/agave model.gguf --profile "Test" > feature.txt
   ```

3. **Compare outputs** for higher dispatch/barrier/sync counts, slower ops, or unexpected CPU fallbacks:

   ```bash
   diff baseline.txt feature.txt
   ```

4. **Isolate, fix, and verify:** Disable changes incrementally to find the cause, fix it, then re-run `--profile` to confirm counters match baseline.

### Example: Identifying a Regression

Illustrative `--profile` diff (not a `BENCHMARKS.md` row):

**Before (baseline):**

```
Metal stats: low dispatches, barriers matched to batch groups, 1 sync
Token time: lower
```

**After (regression):**

```
Metal stats: more dispatches, many more barriers, many syncs
Token time: higher
```

**Analysis:** Extra dispatches mean new kernel launches; extra barriers mean broken batching; extra syncs flag added CPU/GPU round-trips. A sync delta matching the DeltaNet layer count typically means the Q/gate split fell back to CPU memcpy:

```text
# REGRESSION: CPU memcpy requires a sync before and after
be.sync()                       # sync 1 (GPU -> CPU)
for h in 0..nh:
    memcpy(...)                 # CPU memcpy
# next GPU op needs the data -> sync 2 (CPU -> GPU)
```

**Fix:** Move split to GPU kernel (eliminates 16 syncs/token).

## Tracy Integration

Agave does not integrate Tracy today; adding it looks like:

### Build with Tracy

```text
# build.zig (hypothetical: Agave has zero external dependencies today)
tracy = b.dependency("tracy")
exe.linkLibrary(tracy.artifact("tracy"))
exe.addCSourceFile(tracy.path("public/TracyClient.cpp"), flags = ["-DTRACY_ENABLE"])
```

### Instrument Code

```text
gemv(...):
    zone = tracy.ZoneScoped()
    defer tracy.ZoneEnd(zone)

    ... operation ...
```

### View Results

```bash
./tracy-profiler  # GUI shows flamegraph, GPU timelines, memory allocations
```

**Benefits:** Visual parallelism/gap timeline, GPU queue view, and allocation tracking.

**Cost:** ~5-10% overhead (lower than `--profile` because no forced syncs).

## Common Profiling Patterns

### Bottleneck Identification

```bash
./agave model.gguf --profile "Test" 2>&1 | grep "ms" | sort -rn -k2
```

Output (sorted by time):

```
  lm_head_gemv: 12.1ms
  layer 15: 8.2ms
  layer 0: 8.1ms
  gemv×3: 6.2ms
  sdpa: 1.3ms
  rmsNorm: 0.3ms
```

**Interpretation:** `lm_head_gemv` is the bottleneck (vocab projection, large matrix).

### Regression Detection (CI)

```bash
# In CI pipeline
./agave model.gguf --profile "Test" > current.txt
./agave-baseline model.gguf --profile "Test" > baseline.txt

# Extract sync count
current_syncs=$(grep "syncs" current.txt | awk '{print $NF}')
baseline_syncs=$(grep "syncs" baseline.txt | awk '{print $NF}')

if [ "$current_syncs" -gt "$baseline_syncs" ]; then
    echo "Regression: sync count increased from $baseline_syncs to $current_syncs"
    exit 1
fi
```

Blocks silent sync regressions in CI.

### Megakernel Profiling

```mermaid
graph LR
    classDef setup     fill:#e2e5e8,stroke:#5f7480,color:#25333a
    classDef sync      fill:#d0dac9,stroke:#7d9b6a,color:#2f3f26
    classDef migration fill:#f9f3ea,stroke:#c4823a,color:#4a3116
    classDef success   fill:#a9ba9e,stroke:#5f7f4c,color:#1e2b18
    classDef danger    fill:#e8c3c3,stroke:#c05c5c,color:#4a1c1c
    classDef optional  fill:#d2bcb6,stroke:#a97f75,color:#3d2520

    subgraph Standard["Standard dispatch\n(no megakernel)"]
        S1["rmsNorm\n1 dispatch"]:::sync
        S2["gemv Q\n1 dispatch"]:::sync
        S3["gemv K\n1 dispatch"]:::sync
        S4["gemv V\n1 dispatch"]:::sync
        S5["rope\n1 dispatch"]:::sync
        S6["sdpa\n1 dispatch"]:::sync
        S7["gemv out\n1 dispatch"]:::sync
        S8["rmsNorm FFN\n1 dispatch"]:::sync
        S9["gemv gate\n1 dispatch"]:::sync
        S10["gemv up\n1 dispatch"]:::sync
        S11["siluMul\n1 dispatch"]:::sync
        S12["gemv down\n1 dispatch"]:::sync
        STotal["Total per layer: ~12 dispatches\n32 layers = ~994 dispatches/token\n690 barriers, 1 sync"]:::migration
        S1 --> S2 --> S3 --> S4 --> S5 --> S6 --> S7 --> S8 --> S9 --> S10 --> S11 --> S12 --> STotal
    end

    subgraph FusedFFN["Fused FFN megakernel (Tier 1)\n--megakernel flag"]
        F1["attention ops\n(unchanged)"]:::sync
        F2["fusedFfnGateUp\ngate+up+siluMul\nfused into 1 dispatch"]:::sync
        F3["gemv down\n1 dispatch"]:::sync
        FTotal["Total per layer: ~10 dispatches\n32 layers = ~946 dispatches/token\n642 barriers, 1 sync\n(-48 dispatches vs standard)"]:::success
        F1 --> F2 --> F3 --> FTotal
    end

    subgraph TrueMega["True megakernel (Tier 2)\nmodel+quant must support"]
        T1["entire layer\nattn + FFN + norms\nfused into 1 dispatch\n(mega_grid_sync atomic barriers\nreplace Metal memory barriers)"]:::setup
        TTotal["Total: ~35 dispatches/token\n~35 barriers (atomic, not Metal)\n1 sync\n(n_layers + small overhead)"]:::success
        T1 --> TTotal
    end

    Standard -->|"--megakernel\nfuses gate+up+siluMul"| FusedFFN
    FusedFFN -->|"full ModelDesc\ncomptime kernel gen"| TrueMega
```

Combine `--profile` with `--megakernel` to measure fusion's effect on dispatches and barriers:

```bash
# Standard dispatch
./agave model.gguf --profile "Test"
# Metal: 994 dispatches, 690 barriers, 1 sync

# With fused FFN megakernel (Tier 1)
./agave model.gguf --profile --megakernel "Test"
# Metal: 946 dispatches, 642 barriers, 1 sync
# (48 fewer dispatches vs standard; not exactly 2 per layer because
#  totals include fixed per-token overhead outside the 32 FFN layers)

# With true megakernel (Tier 2, when available for model+quant)
# Metal: ~35 dispatches, ~35 barriers, 1 sync
# (entire layer runs as single dispatch; n_layers + small overhead)
```

True megakernels cut dispatches from hundreds to roughly `n_layers + overhead`, running each layer as one dispatch with internal `mega_grid_sync` atomic barriers instead of Metal memory barriers.

### Comparative Profiling

```bash
# Compare two quantization formats
./agave model-q4.gguf --profile "Test" | grep "Token time"
./agave model-mlx.gguf --profile "Test" | grep "Token time"

# Compare two backends
./agave model.gguf --backend metal --profile "Test" | grep "dispatches"
./agave model.gguf --backend cpu --profile "Test" | grep "layer 0"
```

## Performance Debugging Checklist

- [ ] Capture baseline numbers with `--profile`
- [ ] Verify sync count (≤3 per token) and dispatch count (300-600 for a typical model)
- [ ] Sort profiling output to find the slowest op
- [ ] Compare against other quant formats and backends
- [ ] Check for unexpected CPU fallbacks in GPU-expected ops
- [ ] Verify batching (gemvMulti, rmsNormMulti, etc.) and look for unfused sequential ops

## Best Practices

### Development

1. Profile before optimizing.
2. Change one thing at a time to isolate regressions or gains.
3. Record baseline numbers per model+backend combo.

### CI/CD

1. Benchmark on every PR merge.
2. Fail CI on >5% throughput regression.
3. Track trends over time to catch gradual degradation.

### Production

1. Never run `--profile` in production (50% throughput loss).
2. Log tokens/sec, TTFT, and latency percentiles instead.
3. A/B test optimizations on a traffic subset first.

## Gotchas

- **Never compare profiled and unprofiled tok/s.** The 50% overhead from forced GPU syncs skews small ops more than large ones. Relative op percentages within a profiled run are valid, but absolute tok/s is only comparable profiled-vs-profiled or unprofiled-vs-unprofiled.

---

**In the code:** [src/perf.zig](../../src/perf.zig) (profiling infrastructure), [src/backend/metal.zig](../../src/backend/metal.zig) (dispatch counters), [src/main.zig](../../src/main.zig) (`--profile` flag handling)

**Related:** [Chapter 11: Metal Backend Internals](11-metal-backend-internals.md#profiling-counters), [Chapter 13: Batched Dispatch and Fusion](13-batched-dispatch-and-fusion.md#real-world-example-qwen35-optimization-journey)

**Next:** [Appendix: Atomic Operations →](appendix-atomics.md) | **Back:** [Appendix: Compile-Time Optimization ←](appendix-compile-time.md)

---

## Glossary

**`--profile` flag**: CLI flag enabling per-op timing; incurs ~50% throughput loss from forced GPU syncs.

**barrier count**: GPU memory barriers per token; high counts indicate serialized execution.

**batch_mode**: Metal flag suppressing per-dispatch memory barriers for throughput.

**cpuFallback()**: Metal method that flushes GPU work and returns a CPU backend reference for permitted fallbacks.

**dispatch count**: GPU kernel invocations per token; optimal range 300-600.

**megakernel**: Fused GPU kernel combining multiple ops into one dispatch to cut dispatch and barrier overhead.

**missing kernel policy**: Rule that GPU backends must `@panic` on unimplemented kernels rather than silently falling back to CPU.

**Op enum**: Profiled operation enum (emb_lookup, rms_norm, gemv_qkv, sdpa, etc.) indexing counter arrays.

**PerfCounters**: Struct accumulating per-op call counts and microsecond durations.

**performance regression**: Silent slowdown where the model runs correctly at lower throughput.

**resetCounters()**: Zeroes dispatch/barrier/sync counters at the start of each token's profiling window.

**softmax_cpu_threshold**: Minimum vector size (128) below which CPU SIMD softmax beats GPU dispatch overhead.

**sync count**: CPU/GPU round-trip flushes per token; should be ≤3.
