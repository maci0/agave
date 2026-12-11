# Directional Steering

Runtime activation editing via a flat `f32` file containing one normalized direction vector per layer (`n_layers × n_embd` floats). At inference, Agave projects out (positive scale) or amplifies (negative scale) the direction:

```text
y = y - scale * direction[layer] * dot(direction[layer], y)
```

Positive scale removes; negative scale amplifies.

## Runtime Flags

```bash
agave model.gguf --dir-steering-file direction.f32 "prompt"                    # FFN steering (default scale 1.0)
agave model.gguf --dir-steering-file direction.f32 --dir-steering-ffn -1 "..."  # amplify direction
agave model.gguf --dir-steering-file direction.f32 --dir-steering-ffn 2 "..."   # stronger suppression
agave model.gguf --dir-steering-file direction.f32 --dir-steering-attn 0.5 "..."  # also steer attention
```

| Flag | Default | Description |
|------|---------|-------------|
| `--dir-steering-file` | | Path to flat f32 direction file |
| `--dir-steering-ffn` | `1.0` (when file provided) | Scale for FFN output steering |
| `--dir-steering-attn` | `0` | Scale for attention output steering |

## Building Direction Vectors

```bash
python3 tools/dir-steering/build_direction.py \
    --agave ./zig-out/bin/agave \
    --model model.gguf \
    --good-file prompts_succinct.txt \
    --bad-file prompts_verbose.txt \
    --out direction.f32 \
    --component ffn_out \
    --n-layers 64 --n-embd 2048
```

One prompt per line; pairs match by line number.

**Note:** Requires `--export-activations` in agave, which does not exist yet. `build_direction.py` exits with an error rather than writing a placeholder-zero direction file; supply precomputed activations until the export flag lands.

## How It Works

1. Collect per-layer activations for target prompts (e.g. succinct) and contrast prompts (e.g. verbose).
2. Compute `mean(target) - mean(contrast)`, normalized per layer.
3. Apply `y -= scale * dot(direction, y) * direction` per layer.

FFN output carries style/behavior signals best; attention steering is more fragile.

## Implementation

- `src/steering.zig`: `DirectionalSteering` struct, zero-alloc `apply()` in hot path
- `src/models/qwen35.zig`: Hook points after attention and FFN outputs
- `src/models/model.zig`: `setSteering()` dispatcher (field-presence comptime check)
- `src/main.zig`: CLI flags, file loading, model attachment

Based on the technique from [antirez/ds4](https://github.com/antirez/ds4).
