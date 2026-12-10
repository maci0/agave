# Performance baselines

`baselines.json` holds the decode throughput and greedy-determinism entries enforced by `zig build gate`. It ships empty because baselines are machine-specific; copying figures from `docs/BENCHMARKS.md` would compare different hardware and build flags.

## Recording baselines

Build the release binary, place models at the configured paths, and record:

```bash
zig build
python3 scripts/perf-gate.py --update-baselines
```

## Adding an entry

Each entry names a model, a backend, and optionally extra CLI arguments. Add
it with no `decode_tps`, then run `--update-baselines` to fill it in:

```json
{
  "name": "qwen3.5-0.8b-q8_0-metal",
  "model": "models/Qwen3.5-0.8B-Q8_0.gguf",
  "backend": "metal",
  "determinism": true
}
```

| Field | Meaning |
|-------|---------|
| `name` | Identifier in gate output. Convention: `model-quant-backend`. |
| `model` | Path to the model, absolute or relative to the repo root. |
| `backend` | `--backend` value: `cpu`, `metal`, `vulkan`, `cuda`, `rocm`, `webgpu`. |
| `args` | Extra CLI arguments, e.g. `["--kv-type", "turbo4"]`. |
| `decode_tps` | Baseline decode throughput. Written by `--update-baselines`. |
| `determinism` | Check two greedy runs at one seed match byte for byte. Default true. |

## Running the gate

```bash
zig build gate                            # 5% tolerance
python3 scripts/perf-gate.py --tolerance 10
```

Exit codes: `0` all runnable entries passed, `1` regression or determinism mismatch, `2` gate failed to run (missing binary or malformed baselines).

Missing model files report as skipped, never pass. If every entry skips, the gate prints that nothing was verified and exits `0` so machines without models do not fail builds. Check the skip list before trusting a green run.

## Measuring at all

Record **minimums**, never medians or means.

Identical kernel work makes sample spread pure contention, which only adds time. Minimums resist machine load while medians track it: Metal Q8_0 GEMM median varied from 156 to 332 GFLOP/s minutes apart, while the minimum stayed at 161.5-161.9. `agave-bench` prints `ns_min` alongside `ns_median` and `spread_pct`; wide spread indicates host contention.

On Apple Silicon, GPUs can settle into two per-process power states roughly 2x apart regardless of in-process warmup (six consecutive GEMM runs measured 835, 827, 339, 833, 831, and 831 microseconds).

**A single run is not a measurement.** Interleave multiple runs of both sides and compare the best (`scripts/perf-gate.py` uses `BENCHMARK_REPEATS`). `--warmup-ms` covers clock ramp (default 200 ms; `zig build validate` passes 0).

## Comparing fairly

Baseline and test runs must match in workload, build flags, backend, quantization, and host. Re-record after hardware, Zig, or build-flag changes and note it in the commit; running `--update-baselines` on a slower host silently lowers the floor.
