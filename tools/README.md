# tools/

Offline utilities for model files and repo tasks. Never compiled or linked into `agave`; `zig build` ignores this tree. Build, test, or release helpers belong in `scripts/` (`scripts/` is wired into `build.zig` and CI; `tools/` is run manually).

| Path | What it does |
|------|--------------|
| `gguf_io.py` | Shared GGUF header parser/writer (metadata, tensor table, byte lengths; payloads copied verbatim). Imported by other scripts here. |
| `dir-steering/` | Builds the flat `f32` steering matrix for `agave --dir-steering-file` (one normalized vector per layer). |
| `mixed-quant/` | Splices higher-precision routed experts into selected layers of a GGUF. |
| `synth-moe/` | `moeify_gguf.py` converts a dense GGUF to routed-MoE for testing without multi-GB checkpoints. |
| `quality-testing/` | Token-by-token NLL scoring of a local GGUF against reference outputs. |
| `oxlint/` | Vendored third-party oxlint plugin (`anti-slop`). Update via its upstream path, not by hand. |

## Conventions

Python here uses `uv`, type annotations on all parameters, and passes `ruff` (`zig build lint-python` covers `tools/`).
