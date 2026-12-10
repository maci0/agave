# Agave Kernel Research

Python tooling for testing, benchmarking, and tuning Agave compute kernels. Excluded from the main build; nothing here ships in the binary (see [AGENTS.md](../../AGENTS.md)). Background docs: [DOCUMENTATION.md](../../docs/DOCUMENTATION.md).

## Setup

```bash
cd research/kernels
uv sync --frozen                    # torch + numpy + gguf (CUDA wheels on Linux x86_64; CPU on macOS)
uv sync --frozen --extra bayesian   # Optuna for Bayesian parameter search
```

---

## CLI Overview

All commands go through `run.py`:

```bash
uv run run.py <command> [args...]
```

| Command    | Description                                              |
|------------|----------------------------------------------------------|
| `list`     | List all kernels grouped by category                     |
| `info`     | Show kernel details (source files, test data, etc.)      |
| `diff`     | Show which kernels have changed source files (git)       |
| `golden`   | Generate golden test data (known-correct reference outputs) |
| `bench`    | Run benchmarks (per-kernel by default, `--e2e` for full model) |
| `tune`     | Single optimization cycle (build, benchmark, log result) |
| `grid`     | Try every value in a list for a parameter, pick the best |
| `auto`     | Automated optimization loop over a search space          |
| `staged`   | Manage staged improvements (list/apply/diff/drop)        |
| `coverage` | Report which kernels have reference impls, golden data, Zig tests |
| `status`   | Show optimization history                                |

---

## Kernel Registry

The registry (`registry.py`) maps kernel names to their source files across
backends. Each entry tracks:

- **Source files** per backend (which `.zig`, `.metal`, `.comp` files implement it)
- **Golden prefix**: filename prefix for known-correct test data in `golden/`
- **Bench quants**: which weight formats to use when benchmarking
- **Reference function**: the PyTorch equivalent in `reference.py`

```bash
uv run run.py list          # See all kernels
uv run run.py info sdpa     # Details for one kernel
uv run run.py info gemv     # Details for a whole group
```

### Kernel Groups

| Group       | Kernels |
|-------------|---------|
| elementwise | silu, gelu, add, mul |
| norm        | rms_norm, softmax, l2_norm |
| rope        | rope |
| sdpa        | sdpa, paged_sdpa |
| gemv        | gemv_f32, gemv_q8_0, gemv_q4_0, gemv_q4_k, and other quantized variants |
| fused       | swiglu |
| math        | argmax, sigmoid, softplus |
| embedding   | embedding |
| ssm         | conv1d, deltanet |
| routing     | moe_routing_topk, moe_routing_sigmoid |

---

## Workflows

### 1. Add a new kernel

Write a Python reference, generate test data, port to Zig, benchmark.

```bash
# 1. Add reference implementation to reference.py (pure Python/PyTorch)
# 2. Add golden data generator to generate_golden.py
uv run run.py golden sdpa          # Generate test data for one kernel
uv run run.py golden               # Generate all

# 3. Port to Zig: your Zig tests load the golden data to verify correctness:
#    const expected = @embedFile("../../research/kernels/golden/rms_norm_n1152_out.bin");

# 4. Benchmark your implementation
uv run run.py bench sdpa --save-baseline  # Save initial performance
# ... optimize the Zig code ...
uv run run.py bench sdpa --compare        # Compare against saved baseline
```

### 2. Optimize an existing kernel

```bash
# See what you're working with
uv run run.py info gemv_q4_0

# Edit the source, then measure the effect
uv run run.py tune gemv_q4_0 -b metal -d "vectorized inner loop"

# Or let the tool auto-detect what you changed
uv run run.py diff                    # Which kernels have changed files?
uv run run.py bench --changed         # Benchmark just those

# Grid search: try every value and pick the fastest
#   --pattern: the exact line in the source file to replace
#   --template: what to replace it with ({value} gets substituted)
uv run run.py grid gemv_q4_0 \
    --param BLOCK_SIZE -b metal \
    --values "32,64,128,256" \
    --pattern "const block_size: usize = 64;" \
    --template "const block_size: usize = {value};"

# Automated search: cycles through parameters from search_spaces.toml
uv run run.py auto softmax --backend cpu --patience 3 --max-iters 10
```

### 3. Automated optimization loop

For scripted or agent-driven tuning:

```
1. Read kernel details:     uv run run.py info <kernel>
2. Edit the source file
3. Measure the change:      uv run run.py tune <kernel> -b <backend> -d "<change>" --auto-revert
4. If faster → keep. If slower → auto-reverted. Try next idea.
5. Or let it search:        uv run run.py auto <kernel> --backend <backend>
```

---

## Tool Details

### Benchmarks

Two modes:

- **Micro-benchmark** (default): isolated kernel timing in nanoseconds; no models needed.
- **End-to-end** (`--e2e`): full-model inference in tok/s; requires `.gguf` files in `models/`.

```bash
# Micro-benchmark (default)
uv run run.py bench softmax                      # Single kernel
uv run run.py bench gemv -b metal                # All gemv_* on Metal GPU
uv run run.py bench gemv_f32 --dim=2048 --k=2048 # Custom matrix dimensions
uv run run.py bench silu --iters=500             # More iterations for stability

# End-to-end (needs model files in models/)
uv run run.py bench --e2e                        # All weight formats
uv run run.py bench gemv_q4_0 --e2e              # Just the relevant format

# Change detection
uv run run.py bench --changed                    # Benchmark only changed kernels

# Baseline comparison
uv run run.py bench softmax --save-baseline      # Save current numbers
# ... make changes ...
uv run run.py bench softmax --compare            # Show delta vs baseline
```

### Optimization Commands

**`tune`**: build, benchmark, and log after manual edits.

```bash
uv run run.py tune gemv_q4_0 -b metal -d "description of change"
uv run run.py tune gemv_q4_0 -b cpu -d "V8 SIMD" --auto-revert  # revert on failure
```

**`grid`**: sweep parameter values, temporarily modifying and restoring the source file.

```bash
uv run run.py grid sdpa -b metal \
    --param SDPA_BLOCK --values "32,64,128,256" \
    --pattern "const sdpa_block: usize = 64;" \
    --template "const sdpa_block: usize = {value};"
```

**`auto`**: automated search over `search_spaces.toml`. Strategies:
- **hill-climb** (default): keeps improvements; stops after `--patience` non-improving steps.
- **bayesian**: Optuna search (`uv sync --frozen --extra bayesian`).

```bash
uv run run.py auto softmax --backend cpu --patience 3
uv run run.py auto softmax --strategy bayesian --max-iters 20
```

**`status`**: inspect tune/grid/auto run history.

```bash
uv run run.py status
uv run run.py status gemv   # Filter by kernel name
```

### Staging Area

`grid` and `auto` write winners to `staging/` for review before patching `src/`.

```bash
uv run run.py staged                     # List staged improvements
uv run run.py staged diff <name>         # Show what would change
uv run run.py staged apply <name>        # Apply to source tree
uv run run.py staged drop <name>         # Discard one entry
uv run run.py staged clean               # Discard all entries
```

### Golden Test Data

Reference outputs from `reference.py` loaded by Zig tests to verify correctness.

```bash
uv run run.py golden              # Generate all
uv run run.py golden sdpa rope    # Generate specific kernels
uv run run.py golden --list       # See available generators
```

Using golden data in a Zig test:
```zig
test "RMSNorm matches reference" {
    const x = std.mem.bytesAsSlice(f32,
        @embedFile("../../research/kernels/golden/rms_norm_n1152_x.bin"));
    const w = std.mem.bytesAsSlice(f32,
        @embedFile("../../research/kernels/golden/rms_norm_n1152_w.bin"));
    const expected = std.mem.bytesAsSlice(f32,
        @embedFile("../../research/kernels/golden/rms_norm_n1152_out.bin"));

    var out: [1152]f32 = undefined;
    rmsNormImpl(x, w, &out, 1152, 1e-5);

    for (out, expected) |got, exp| {
        try std.testing.expectApproxEqAbs(exp, got, 1e-5);
    }
}
```

### Reference Implementations (`reference.py`)

PyTorch ground-truth implementations used to generate golden data:

| Function | Group | Zig equivalent |
|----------|-------|----------------|
| `rms_norm(x, w, eps)` | norm | `kernels/cpu/norm.zig:rmsNorm` |
| `softmax(x)` | norm | `kernels/cpu/softmax.zig:softmaxSimd` |
| `l2_norm(x)` | norm | `kernels/cpu/norm.zig:l2Norm` |
| `silu(x)` | elementwise | `kernels/cpu/activation.zig:silu` |
| `gelu(x)` | elementwise | `kernels/cpu/activation.zig:gelu` |
| `add(a, b)` | elementwise | `kernels/cpu/elementwise.zig:add` |
| `mul(a, b)` | elementwise | `kernels/cpu/elementwise.zig:mul` |
| `sigmoid(x)` | math | `math.zig:sigmoid` |
| `softplus(x)` | math | `math.zig:softplus` |
| `argmax(x)` | math | `math.zig:argmax` |
| `rope(q, k, pos, hd, rd, theta)` | rope | model `rope()` methods |
| `sdpa(q, keys, values, nh, nkv, hd)` | sdpa | `attention.zig:sdpa` |
| `paged_sdpa(...)` | sdpa | `attention.zig:pagedSdpa` |
| `embedding_lookup(table, id)` | embedding | `cpu.zig:embLookup` |
| `gemv_f32(W, x)` | gemv | `cpu.zig:gemv` |
| `conv1d_causal(...)` | ssm | `ssm.zig:conv1d` |
| `deltanet_recurrence(...)` | ssm | `qwen35.zig:deltaNet` |
| `moe_routing_topk(logits, k)` | routing | `gpt_oss.zig:moeRouting` |
| `moe_routing_sigmoid(logits)` | routing | `glm4.zig:moeRouting` |
| `swiglu_fused(x, w_gate, w_up)` | fused | `backend.zig:siluMul` (silu+mul), GEMV done separately |

---

## Current Baselines

End-to-end inference speed on the 1B parameter Gemma3 model:

| Model | Backend | tok/s |
|-------|---------|-------|
| Gemma3 1B Q4_0 | CPU | 5.6 |
| Gemma3 1B Q4_0 | Metal | 21.7 |
| Gemma3 1B Q8_0 | CPU | 4.4 |
| Gemma3 1B Q8_0 | Metal | 34.1 |
| Gemma3 1B BF16 | CPU | 16.8 |
| Gemma3 1B BF16 | Metal | 34.5 |

---

## File Organization

```
research/kernels/
├── README.md                 This file
├── pyproject.toml            Python dependencies (uv)
├── uv.lock                   Locked dependency versions
├── run.py                    CLI entry point, routes to other modules
├── registry.py               Kernel → source files, golden data, bench config
├── reference.py              PyTorch reference implementations (ground truth)
├── generate_golden.py        Generates golden .bin test data per kernel
├── autotune.py               Bench/tune/grid/auto/staged orchestrator
├── search_spaces.toml        Parameter search spaces for auto mode
├── golden/                   Generated .bin files (loaded by Zig tests via @embedFile)
├── staging/                  Staged improvements from grid/auto (not committed)
├── results.tsv               Benchmark history (appended by bench)
├── baseline.json             Saved baseline for --compare
└── optimization_log.tsv      Optimization experiment log (appended by tune/grid/auto)
```

## Permitted Prototyping Tools

Allowed **only in this directory**:
- **PyTorch**: reference implementations, golden data
- **Triton**: GPU prototyping (Linux + NVIDIA only)
- **CUDA C++** / **HIP**: GPU kernel development
- **CUTLASS / TVM / MLIR / TileLang**: kernel frameworks

### Mandatory Porting Rule

Re-implement every prototype in native Zig before merging into `src/` (see [AGENTS.md](../../AGENTS.md)). Python/PyTorch code never ships.
