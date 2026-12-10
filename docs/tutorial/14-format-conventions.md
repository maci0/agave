# Chapter 14: Format Conventions

**Prerequisites:** [Chapter 4: Quantization](04-quantization.md) (MLX affine format details reused here)

**Time:** ~20 min

> After this chapter you can explain GGUF vs SafeTensors differences, tensor naming, dimension order, and why mismatches cause silent failures.

A model can ship as **GGUF** (llama.cpp's single-file binary format for mmap and quantized inference) or **SafeTensors** (HuggingFace's multi-file PyTorch format). Both hold identical weights but differ in tensor layout, metadata keys, and weight transforms.

**Critical insight:** Mixing conventions causes **silent correctness failures**: the model runs but emits garbage. Adding Qwen3.5 SafeTensors support surfaced **6 separate bugs**.

## Why Formats Have Different Conventions

**GGUF** targets llama.cpp: mmap-friendly file order, quantization-first blocks, and C++ names. **SafeTensors** keeps HuggingFace/PyTorch tensor names, paper layouts, and JSON metadata. Converting HuggingFace weights to GGUF transforms them to llama.cpp conventions, so Agave detects the format and applies matching conventions.

## Format Detection

At startup, a directory signals SafeTensors (`.safetensors` shards + `config.json`) and a single file signals GGUF. The unified `Format` interface carries `is_safetensors` to decouple format detection from convention selection so downstream code branches without re-checking the path.

```mermaid
flowchart LR
    classDef setup     fill:#e2e5e8,stroke:#5f7480,color:#25333a
    classDef sync      fill:#d0dac9,stroke:#7d9b6a,color:#2f3f26
    classDef migration fill:#f9f3ea,stroke:#c4823a,color:#4a3116
    classDef success   fill:#a9ba9e,stroke:#5f7f4c,color:#1e2b18
    classDef danger    fill:#e8c3c3,stroke:#c05c5c,color:#4a1c1c
    classDef optional  fill:#d2bcb6,stroke:#a97f75,color:#3d2520

    Path["Model Path\n(CLI argument)"]:::setup
    ST["SafeTensors\nLoader"]:::setup
    GG["GGUF\nLoader"]:::setup
    FmtST["Format interface\nis_safetensors = true"]:::migration
    FmtGG["Format interface\nis_safetensors = false"]:::migration
    Conv["Convention\nSelector"]:::sync
    HFConv["HF conventions\n• KQV order: K,Q,V\n• GQA: interleaved\n• A_log: raw → convert"]:::success
    LLConv["llama.cpp conventions\n• KQV order: Q,K,V\n• GQA: tiling\n• A_log: pre-converted"]:::success

    Path --> Check{"Is directory?"}
    Check -->|"Yes"| ST
    Check -->|"No"| GG
    ST --> FmtST
    GG --> FmtGG
    FmtST --> Conv
    FmtGG --> Conv
    Conv -->|"true"| HFConv
    Conv -->|"false"| LLConv
```

```text
Format (vtable-based polymorphism):
  ptr: pointer to concrete loader (SafeTensorsDir or GGUFFile)
  vtable: pointer to VTable
  is_safetensors: bool = false   # true = SafeTensors/HF conventions, false = GGUF/llama.cpp conventions

  VTable:
    get_tensor(ptr, name) -> TensorInfo?
    get_meta_str / get_meta_u32 / get_meta_f32 / get_meta_u32_array(ptr, key) -> value?
    get_vocab(ptr) -> string list?
    get_merges(ptr) -> string list?

  getTensor(self, name):
    return self.vtable.get_tensor(self.ptr, name)

Format detection by path type (directory -> SafeTensors, single file -> GGUF):
  if is_dir:
      st_dir = SafeTensorsDir.open(model_path)
      fmt = st_dir.format()      # is_safetensors = true
  else:
      gguf_file = GGUFFile.open(model_path)
      fmt = gguf_file.format()   # is_safetensors = false
```

**Implementation:** [`src/format/format.zig`](../../src/format/format.zig) (`Format`, `Format.VTable`, `Format.getTensor`)

## Convention Differences

### 1. DeltaNet Conv Output Split Order

Causal conv1d output splits into Q, K, and V. GGUF and SafeTensors pack these slices in opposite orders inside the flat buffer, so the wrong offset silently scrambles projections.

```mermaid
flowchart TD
    classDef setup     fill:#e2e5e8,stroke:#5f7480,color:#25333a
    classDef sync      fill:#d0dac9,stroke:#7d9b6a,color:#2f3f26
    classDef migration fill:#f9f3ea,stroke:#c4823a,color:#4a3116
    classDef success   fill:#a9ba9e,stroke:#5f7f4c,color:#1e2b18
    classDef danger    fill:#e8c3c3,stroke:#c05c5c,color:#4a1c1c
    classDef optional  fill:#d2bcb6,stroke:#a97f75,color:#3d2520

    Conv["conv1d output\n[key_dim + key_dim + v_dim floats]"]:::setup
    G0["offset 0\n→ Q  (key_dim floats)"]:::migration
    G1["offset key_dim\n→ K  (key_dim floats)"]:::migration
    G2["offset 2×key_dim\n→ V  (v_dim floats)"]:::migration
    H0["offset 0\n→ K  (key_dim floats)"]:::migration
    H1["offset key_dim\n→ Q  (key_dim floats)"]:::migration
    H2["offset 2×key_dim\n→ V  (v_dim floats)"]:::migration
    QProj["Q projection"]:::success
    KProj["K projection"]:::success
    VProj["V projection"]:::success

    Conv --> GGUF_Layout
    Conv --> HF_Layout

    subgraph GGUF_Layout["GGUF layout  (Q, K, V)"]
        G0
        G1
        G2
    end

    subgraph HF_Layout["SafeTensors layout  (K, Q, V)"]
        H0
        H1
        H2
    end

    G0 --> QProj
    G1 --> KProj
    G2 --> VProj
    H1 --> QProj
    H0 --> KProj
    H2 --> VProj
```

**GGUF (llama.cpp):** split order Q, K, V (matches llama.cpp `ggml_repeat` semantics)

```text
q_start = 0
k_start = key_dim
v_start = key_dim + key_dim

q_buf[0..key_dim] = conv_out[q_start..][0..key_dim]
k_buf[0..key_dim] = conv_out[k_start..][0..key_dim]
v_buf[0..v_dim]   = conv_out[v_start..][0..v_dim]
```

**SafeTensors (HuggingFace):** split order K, Q, V (matches original DeltaNet paper)

```text
k_start = 0
q_start = key_dim
v_start = key_dim + key_dim

k_buf[0..key_dim] = conv_out[k_start..][0..key_dim]
q_buf[0..key_dim] = conv_out[q_start..][0..key_dim]
v_buf[0..v_dim]   = conv_out[v_start..][0..v_dim]
```

**Implementation:** [`src/backend/kernels/cpu/deltanet.zig`](../../src/backend/kernels/cpu/deltanet.zig) (conv1d output split)

**Controlled by:** `DeltaNetParams.kqv_order`. The field supports per-format branching, though Qwen3.5 sets it to `false` for both GGUF and HF SafeTensors:

```text
DeltaNetParams:
  ...
  kqv_order: bool = false
  # true  -> conv_out split order is K,Q,V (HuggingFace/SafeTensors)
  # false -> conv_out split order is Q,K,V (GGUF/llama.cpp convention), the default

Model code (qwen35.zig):
  p = DeltaNetParams{ ..., kqv_order = false }  # Q,K,V order for both GGUF and HF SafeTensors
```

**Implementation:** [`src/backend/kernels/cpu/deltanet.zig`](../../src/backend/kernels/cpu/deltanet.zig) (`DeltaNetParams`), [`src/models/qwen35.zig`](../../src/models/qwen35.zig) (`kqv_order` construction)

### 2. DeltaNet GQA Head Mapping

GQA maps query/V-heads to K-heads under two valid conventions that yield different attention patterns (shown for 8 V-heads, 2 K-heads):

```mermaid
flowchart LR
    classDef setup     fill:#e2e5e8,stroke:#5f7480,color:#25333a
    classDef sync      fill:#d0dac9,stroke:#7d9b6a,color:#2f3f26
    classDef migration fill:#f9f3ea,stroke:#c4823a,color:#4a3116
    classDef success   fill:#a9ba9e,stroke:#5f7f4c,color:#1e2b18
    classDef danger    fill:#e8c3c3,stroke:#c05c5c,color:#4a1c1c
    classDef optional  fill:#d2bcb6,stroke:#a97f75,color:#3d2520

    V0["V0"]:::setup
    V1["V1"]:::setup
    V2["V2"]:::setup
    V3["V3"]:::setup
    V4["V4"]:::setup
    V5["V5"]:::setup
    V6["V6"]:::setup
    V7["V7"]:::setup
    K0["K0"]:::success
    K1["K1"]:::success

    subgraph VHeads["8 V-heads (query heads)"]
        V0 & V1 & V2 & V3
        V4 & V5 & V6 & V7
    end

    subgraph KHeads["2 K-heads (key/value heads)"]
        K0
        K1
    end

    V0 -->|"GGUF: h%2=0"| K0
    V1 -->|"GGUF: h%2=1"| K1
    V2 -->|"GGUF: h%2=0"| K0
    V3 -->|"GGUF: h%2=1"| K1
    V4 -->|"GGUF: h%2=0"| K0
    V5 -->|"GGUF: h%2=1"| K1
    V6 -->|"GGUF: h%2=0"| K0
    V7 -->|"GGUF: h%2=1"| K1

    V0 & V1 & V2 & V3 -->|"HF: h*2/8=0"| K0
    V4 & V5 & V6 & V7 -->|"HF: h*2/8=1"| K1
```

**GGUF (llama.cpp tiling):** modulo wrap, yielding `0,1,0,1,0,1,0,1` for 8 V-heads and 2 K-heads:

```text
kh = h % num_k_heads
```

**SafeTensors (interleaved groups):** contiguous blocks, yielding `0,0,0,0,1,1,1,1` (V-heads 0-3 → K-head 0, V-heads 4-7 → K-head 1):

```text
kh = h * num_k_heads / num_v_heads
```

**Controlled by:** `kqv_order` (same flag as split order). Because Qwen3.5 sets `kqv_order = false` for both formats, it always takes the tiling path:

```text
kh = if p.kqv_order:
         h * p.num_k_heads / p.num_v_heads   # interleaved groups
     else:
         h % p.num_k_heads                   # tiling (used by both formats)
```

**Implementation:** [`src/backend/kernels/cpu/deltanet.zig`](../../src/backend/kernels/cpu/deltanet.zig) (GQA head mapping)

### 3. SSM A_log Pre-Conversion

DeltaNet state decay uses `exp(A_log * dt)`.

**GGUF:** llama.cpp pre-stores `-exp(A_log)` to avoid per-token `exp()`:

```text
decay = ssm_a[h] * dt   # ssm_a already contains -exp(A_log)
```

**SafeTensors:** PyTorch stores raw `A_log` for flexibility; convert once at init:

```text
for a in ssm_a:
    a = -exp(a)          # convert once at model load

# then use the same code as GGUF
decay = ssm_a[h] * dt
```

**Detection** (`init()`):

```text
if self.fmt.is_safetensors:
    for layer in 0..n_layers:
        ssm_a = self.getLayerTensor(layer, "ssm_a")
        for a in ssm_a:
            a = -exp(a)
```

**Implementation:** [`src/models/qwen35.zig`](../../src/models/qwen35.zig) (`init`, A_log conversion)

```mermaid
flowchart TD
    classDef setup     fill:#e2e5e8,stroke:#5f7480,color:#25333a
    classDef sync      fill:#d0dac9,stroke:#7d9b6a,color:#2f3f26
    classDef migration fill:#f9f3ea,stroke:#c4823a,color:#4a3116
    classDef success   fill:#a9ba9e,stroke:#5f7f4c,color:#1e2b18
    classDef danger    fill:#e8c3c3,stroke:#c05c5c,color:#4a1c1c
    classDef optional  fill:#d2bcb6,stroke:#a97f75,color:#3d2520

    ST_Raw["A_log tensor\nraw log value\n(e.g. -3.2)"]:::setup
    ST_Conv["init() conversion\n-exp(A_log)\nonce at model load"]:::migration
    ST_Use["ssm_a[h]\nalready -exp(A_log)\nused directly in decay"]:::sync
    GG_Pre["A_log tensor\npre-converted by llama.cpp\n-exp(A_log) on disk"]:::setup
    GG_Use["ssm_a[h]\nalready -exp(A_log)\nused directly in decay"]:::sync
    Decay["decay = ssm_a[h] * dt\nsame kernel code\nboth formats"]:::success

    subgraph ST["SafeTensors path"]
        ST_Raw -->|"is_safetensors = true"| ST_Conv --> ST_Use
    end

    subgraph GG["GGUF path"]
        GG_Pre -->|"no conversion needed"| GG_Use
    end

    ST_Use --> Decay
    GG_Use --> Decay
```

### 4. Q/Gate Split Layout

DeltaNet projects Q and gate together, then splits them. Mixing the two layouts swaps half of Q with half of gate and breaks attention.

**GGUF (interleaved per head):**
```
[Q0, G0, Q1, G1, Q2, G2, ..., Q_{hd-1}, G_{hd-1}] × nh heads
```

**SafeTensors (concatenated per head):**
```
[Q0..Q_{hd-1}, G0..G_{hd-1}] × nh heads
```

**Split code:**

```text
if self.fmt.is_safetensors:
    # Concatenated: first half = Q, second half = gate
    for h in 0..nh:
        src = h * hd * 2
        q_src = src
        g_src = src + hd
        q_buf[h*hd..][0..hd] = qg[q_src..][0..hd]
        g_buf[h*hd..][0..hd] = qg[g_src..][0..hd]
else:
    # Interleaved: alternating Q and gate
    for h in 0..nh:
        for i in 0..hd:
            src = h * hd * 2 + i * 2
            q_buf[h*hd + i] = qg[src]
            g_buf[h*hd + i] = qg[src + 1]
```

**Implementation:** [`src/models/qwen35.zig`](../../src/models/qwen35.zig) (Q/gate split)

```mermaid
flowchart LR
    classDef setup     fill:#e2e5e8,stroke:#5f7480,color:#25333a
    classDef sync      fill:#d0dac9,stroke:#7d9b6a,color:#2f3f26
    classDef migration fill:#f9f3ea,stroke:#c4823a,color:#4a3116
    classDef success   fill:#a9ba9e,stroke:#5f7f4c,color:#1e2b18
    classDef danger    fill:#e8c3c3,stroke:#c05c5c,color:#4a1c1c
    classDef optional  fill:#d2bcb6,stroke:#a97f75,color:#3d2520

    GH0["head 0\n[Q0, G0, Q1, G1,\n..., Q_hd-1, G_hd-1]"]:::setup
    GH1["head 1\n[Q0, G0, Q1, G1,\n..., Q_hd-1, G_hd-1]"]:::setup
    GHN["head nh-1\n[Q0, G0, Q1, G1,\n..., Q_hd-1, G_hd-1]"]:::setup
    SH0["head 0\n[Q0, Q1, ..., Q_hd-1,\n G0, G1, ..., G_hd-1]"]:::setup
    SH1["head 1\n[Q0, Q1, ..., Q_hd-1,\n G0, G1, ..., G_hd-1]"]:::setup
    SHN["head nh-1\n[Q0, Q1, ..., Q_hd-1,\n G0, G1, ..., G_hd-1]"]:::setup
    SplitG["q_buf / g_buf\nsplit correctly"]:::success

    subgraph GGUFMem["GGUF memory layout, interleaved per element"]
        direction TB
        GH0 ~~~ GH1 ~~~ GHN
    end

    subgraph STMem["SafeTensors memory layout, concatenated halves"]
        direction TB
        SH0 ~~~ SH1 ~~~ SHN
    end

    GGUFMem -->|"stride = i*2\nstride+1 = gate"| SplitG
    STMem -->|"first half = Q\nsecond half = gate"| SplitG
```

### 5. Gate Detection via Tensor Dimensions

**Problem:** Gated Q in Qwen3.5 has output dim `n_head * head_dim * 2`, but calling `numElements()` on MLX SafeTensors returns the U32 packed word count rather than logical elements, causing silent mis-detection.

**Fix:** Read `dims[0]` (output rows) for both formats (`Qwen35Model` init in `src/models/qwen35.zig`):

```text
q_out_dim = qw.dims[0]
expected_gate = n_head * head_dim * 2
has_gate = (q_out_dim == expected_gate)
# unless attn_output_gate and q_out_dim == n_head * head_dim
# (Nex-N2-Pro: gate is a separate tensor, not embedded in Q)
```

### 6. Norm Weight Caching (Affects Both Formats)

**Problem:** Metal `getBufRef()` caches `MTLBuffer` wrappers by host pointer. Overwriting a reused scratch buffer leaves the GPU reading stale weights.

**Bad pattern:**

```text
dequantToF32(bf16_norm, scratch, n_embd)     # write to scratch
buf = be.getBufRef(scratch)                  # caches scratch pointer -> MTLBuffer
# ... use for this layer ...

# next layer: reuse scratch
dequantToF32(bf16_norm_layer2, scratch, n_embd)  # modify scratch
buf2 = be.getBufRef(scratch)   # returns CACHED buffer (stale!)
# GPU reads layer 1's norm weights, not layer 2's
```

**Fix:** Cache a permanent f32 buffer per tensor in a fixed-size array (no HashMap allocation, linear scan over ~200 entries) so each norm weight keeps a stable pointer:

```text
norm_cache: [max_norm_entries]NormCacheEntry
norm_cache_len: usize = 0

normAsF32(self, t, n):
    if t.dtype == f32: return t.data_ptr

    # linear scan: at most ~200 entries, first-token only on miss
    key = address_of(t.data_ptr)
    for entry in self.norm_cache[0..self.norm_cache_len]:
        if entry.key == key: return entry.data

    # cache miss: allocate, convert, store permanently
    if self.norm_cache_len >= max_norm_entries:
        @panic("norm cache overflow, increase max_norm_entries")

    buf = allocate f32[n]  # falls back to dequant_buf on allocation failure
    dequantToF32(buf, t.data_ptr, t.dtype, n)
    self.norm_cache[self.norm_cache_len] = { key: key, data: buf }
    self.norm_cache_len += 1
    return buf
```

**Implementation:** [`src/models/qwen35.zig`](../../src/models/qwen35.zig) (`normAsF32`, `norm_cache`)

```mermaid
flowchart TD
    classDef setup     fill:#e2e5e8,stroke:#5f7480,color:#25333a
    classDef sync      fill:#d0dac9,stroke:#7d9b6a,color:#2f3f26
    classDef migration fill:#f9f3ea,stroke:#c4823a,color:#4a3116
    classDef success   fill:#a9ba9e,stroke:#5f7f4c,color:#1e2b18
    classDef danger    fill:#e8c3c3,stroke:#c05c5c,color:#4a1c1c
    classDef optional  fill:#d2bcb6,stroke:#a97f75,color:#3d2520

    B1["dequant(norm_layer1, scratch)"]:::setup
    B2["getBufRef(scratch)\ncaches ptr → MTLBuffer A"]:::migration
    B3["dequant(norm_layer2, scratch)\noverwrites scratch memory"]:::danger
    B4["getBufRef(scratch)\nreturns CACHED MTLBuffer A\n(stale, still points to layer1 data)"]:::danger
    B5["GPU reads layer1 norm weights\nfor layer2 forward pass\nSILENT CORRUPTION"]:::danger
    G1["normAsF32(tensor)\ncheck norm_cache by data_ptr key"]:::setup
    G3["return cached f32 buf\npermanent allocation\ncorrect MTLBuffer always"]:::success
    G4["allocate new f32 buf\ndequant once\nstore in norm_cache\nreturn stable ptr"]:::success

    subgraph Bad["Bad pattern, scratch buffer reuse"]
        B1 --> B2 --> B3 --> B4 --> B5
    end

    subgraph Good["Fixed pattern, per-tensor cache"]
        G1 --> G2{"cache hit?"}
        G2 -->|"yes"| G3
        G2 -->|"no"| G4
    end
```

## Metadata Key Mapping

GGUF and HuggingFace use different metadata key names.

### SSM Dimension Mappings

```text
gguf_hf_meta_map = [
    ("full_attention_interval", "full_attention_interval"),
    ("ssm.conv_kernel",         "linear_conv_kernel_dim"),
    ("ssm.state_size",          "linear_key_head_dim"),
    ("ssm.group_count",         "linear_num_key_heads"),
    ("ssm.time_step_rank",      "linear_num_value_heads"),
    ("partial_rotary_factor",   "partial_rotary_factor"),
]
```

**Implementation:** [`src/format/safetensors.zig`](../../src/format/safetensors.zig) (`gguf_hf_meta_map`)

`SafeTensorsDir` looks up GGUF-style keys in `config.json` via `lookupMetaAllTranslations()`, iterating `gguf_hf_meta_map` to return the first matching HF value:

```text
lookupMetaAllTranslations(config_meta, key):
    # primary translation: strip arch prefix, look up GGUF suffix in map -> HF key
    if hf_key = ggufKeyToHf(key):
        if v = config_meta.get(hf_key): return v
    # alias pass: some GGUF suffixes map to multiple valid HF keys
    ...
    return null
```

**Implementation:** [`src/format/safetensors.zig`](../../src/format/safetensors.zig) (`lookupMetaAllTranslations`, `SafeTensorsDir`)

For GGUF, `gguf.zig`'s `fmtGetMetaU32` reverses this via `hfKeyToGgufSuffix()` and looks up the arch-prefixed key. Qwen3.5 reads `ssm.conv_kernel` (GGUF) or `linear_conv_kernel_dim` (HF) transparently.

## Tensor Name Mapping

Model code always requests GGUF short names (e.g., `attn_qkv`, `ssm_a`). For SafeTensors, lookup translates them to HuggingFace paths so model logic stays format-agnostic.

```mermaid
flowchart LR
    classDef setup     fill:#e2e5e8,stroke:#5f7480,color:#25333a
    classDef sync      fill:#d0dac9,stroke:#7d9b6a,color:#2f3f26
    classDef migration fill:#f9f3ea,stroke:#c4823a,color:#4a3116
    classDef success   fill:#a9ba9e,stroke:#5f7f4c,color:#1e2b18
    classDef danger    fill:#e8c3c3,stroke:#c05c5c,color:#4a1c1c
    classDef optional  fill:#d2bcb6,stroke:#a97f75,color:#3d2520

    Model["Model code\nreads 'ssm_a'"]:::setup
    Lookup["Format.getTensor(name)"]:::sync
    GGUFLookup["Look up\n'blk.N.ssm_a.weight'\ndirectly"]:::sync
    Translate["ggufToHfName()\n(+ ggufToHfNameIter)"]:::migration
    HFName["'model.layers.N.\nlinear_attn.A_log'\n(no .weight suffix)"]:::migration
    HFNameW["'model.layers.N.\nlinear_attn.in_proj_qkv.weight'"]:::migration
    PassThru["Pass through as-is"]:::optional
    TensorInfo["TensorInfo\n(dtype, dims, offset)"]:::success

    Model --> Lookup
    Lookup --> Branch{"is_safetensors?"}
    Branch -->|"No (GGUF)"| GGUFLookup
    Branch -->|"Yes (SafeTensors)"| Translate
    Translate --> Map{"In gguf_hf_layer_map?"}
    Map -->|"Yes, no attr suffix"| HFName
    Map -->|"Yes, keep .weight/.bias"| HFNameW
    Map -->|"No mapping"| PassThru
    GGUFLookup --> TensorInfo
    HFName --> TensorInfo
    HFNameW --> TensorInfo
    PassThru --> TensorInfo
```

### DeltaNet Tensor Names

`gguf_hf_layer_map` (`src/format/safetensors.zig`) is a plain array scanned linearly by `ggufToHfName` / `ggufToHfNameIter` (not a `StaticStringMap`); HF targets include the `linear_attn.` prefix:

```text
attn_qkv   → linear_attn.in_proj_qkv
attn_gate  → linear_attn.in_proj_z
ssm_alpha  → linear_attn.in_proj_a
ssm_beta   → linear_attn.in_proj_b
ssm_out    → linear_attn.out_proj
ssm_a      → linear_attn.A_log
ssm_conv1d → linear_attn.conv1d
ssm_norm   → linear_attn.norm
```

`ssm_dt.bias` is not a map entry. `ggufToHfName` hardcodes it to `linear_attn.dt_bias`.

### Attribute-less Tensor Names

**GGUF:** Most tensors have a `.weight` / `.bias` suffix
```
blk.0.attn_qkv.weight
blk.0.ssm_a            ← no attribute suffix (A_log)
```

**SafeTensors:** Some tensors have no trailing `.weight`
```
model.layers.0.linear_attn.in_proj_qkv.weight  ← has .weight
model.layers.0.linear_attn.A_log                ← NO .weight
```

**Translation:** private `ggufToHfName(name, buf, prefix)` writes a full layer-indexed HF path into `buf` (e.g., `model.layers.0.linear_attn.A_log`, `model.layers.0.linear_attn.dt_bias`), never a bare component name.

## Dimension Order Normalization

GGUF stores dims inner-first (reversed), while SafeTensors uses PyTorch outer-first order. Agave reverses GGUF dims at parse time so `dims[0]` always means output rows across all formats:

```text
# dims reversed at parse time
raw_dims = [0, 0, 0, 0]
for d in 0..n_dims:
    raw_dims[d] = readU64(off)
    off += 8

dims = [0, 0, 0, 0]
for d in 0..n_dims:
    dims[d] = raw_dims[n_dims - 1 - d]
```

**Implementation:** [`src/format/gguf.zig`](../../src/format/gguf.zig) (tensor dims reversal at parse time)

Model code then reads `dims[0]` uniformly:

```text
out_dim = tensor.dims[0]   # always the outer dimension, in model code for all formats
```

```mermaid
flowchart LR
    classDef setup     fill:#e2e5e8,stroke:#5f7480,color:#25333a
    classDef sync      fill:#d0dac9,stroke:#7d9b6a,color:#2f3f26
    classDef migration fill:#f9f3ea,stroke:#c4823a,color:#4a3116
    classDef success   fill:#a9ba9e,stroke:#5f7f4c,color:#1e2b18
    classDef danger    fill:#e8c3c3,stroke:#c05c5c,color:#4a1c1c
    classDef optional  fill:#d2bcb6,stroke:#a97f75,color:#3d2520

    GGDisk["GGUF binary\ndims stored reversed\n[cols, rows]\n(inner dimension first)"]:::setup
    STDisk["SafeTensors JSON header\ndims in PyTorch order\n[rows, cols]\n(outer dimension first)"]:::setup
    GGParse["gguf.zig readTensor()\nreverses dims array:\ndims[d] = raw[n-1-d]"]:::migration
    STParse["safetensors.zig readTensor()\nno reversal needed\ndims taken as-is"]:::sync
    Result["dims[0] = rows (output dim)\ndims[1] = cols (input dim)\ndims[2] = depth (3D tensors)\n\nModel code reads dims[0] uniformly"]:::success

    subgraph OnDisk["On-disk representation"]
        GGDisk
        STDisk
    end

    subgraph Parse["Parsing step"]
        GGParse
        STParse
    end

    subgraph Normalized["Normalized TensorInfo (both formats)"]
        Result
    end

    GGDisk --> GGParse --> Result
    STDisk --> STParse --> Result
```

## Testing Across Formats

Load the same model in both formats and compare logits token-by-token:

```text
test "qwen35 GGUF vs SafeTensors equivalence":
    gguf_model = loadModel("model.gguf")
    st_model = loadModel("model_safetensors/")

    tokens = tokenize("Hello, world!")

    for token in tokens:
        gguf_logits = gguf_model.forward(token)
        st_logits = st_model.forward(token)

        # logits should be identical within FP precision
        for g, s in zip(gguf_logits, st_logits):
            assert approxEqual(g, s, tolerance = 1e-4)
```

**Implementation:** equivalence tests in [`src/models/qwen35.zig`](../../src/models/qwen35.zig)

**Catches:** wrong split order (scrambled Q/K/V), wrong GQA mapping (wrong KV lookup), and missing `A_log` conversion (divergent state decay).

## Common Pitfalls

### Pitfall 1: Assuming Single Convention

```text
# BAD: hardcoded GGUF convention
kh = h % num_k_heads   # wrong for SafeTensors
```

**Fix:** Detect format, apply correct convention.

### Pitfall 2: Format Detection via Quantization

```text
# BAD: conflates format (GGUF vs SafeTensors) with quantization (MLX vs GGUF-Q)
is_mlx = (tensor.dtype == mlx_q)
if is_mlx:
    # apply SafeTensors conventions  <- WRONG: BF16 SafeTensors exists
```

**Fix:** Use `is_safetensors` flag, not dtype.

### Pitfall 3: Cached Buffer Corruption

```text
# BAD: reuse scratch buffer for different norms
dequant(norm1, scratch)
gpu_buffer = getBufRef(scratch)   # caches scratch -> GPU buffer mapping
dequant(norm2, scratch)           # overwrites scratch
# GPU buffer still points to old norm1 data
```

**Fix:** Per-tensor cache or disable caching for scratch buffers.

### Pitfall 4: Forgetting Metadata Mapping

```text
# BAD: only check GGUF key
d_conv = fmt.getMetaU32("ssm.conv_kernel") orelse error MissingMeta
# fails on SafeTensors (uses "linear_conv_kernel_dim")
```

**Fix:** Use bidirectional mapping (`gguf_hf_meta_map`).

## GGUF 3D Expert Tensors

GGUF 3D expert tensors have shape `[n_experts, rows, cols]`. Per-expert byte stride is `weightBytes(dtype, dims[1] * dims[2])`, not `dims[0] * dims[1]` (which mixes expert count into the stride).

## SafeTensors `rope_parameters` Nesting

SafeTensors `config.json` may nest `rope_theta` under `text_config.rope_parameters.rope_theta`; check there before falling back to the top-level key.

## mmproj GGUF: Vision Encoder Weights

Multimodal models store vision encoder weights in a separate "mmproj" GGUF file so the text model stays self-contained and vision remains optional.

```mermaid
flowchart TD
    classDef setup     fill:#e2e5e8,stroke:#5f7480,color:#25333a
    classDef sync      fill:#d0dac9,stroke:#7d9b6a,color:#2f3f26
    classDef migration fill:#f9f3ea,stroke:#c4823a,color:#4a3116
    classDef success   fill:#a9ba9e,stroke:#5f7f4c,color:#1e2b18
    classDef danger    fill:#e8c3c3,stroke:#c05c5c,color:#4a1c1c
    classDef optional  fill:#d2bcb6,stroke:#a97f75,color:#3d2520

    MainGGUF["main model.gguf\ntensor prefix: blk.N.*\nvocab, metadata, LLM weights"]:::setup
    MmprojGGUF["mmproj-*.gguf\ntensor prefix: v.blk.N.* / mm.*\nvision encoder + projector"]:::setup
    Patch["v.patch_embd.weight\nPatch extraction conv\nimage → patch tokens"]:::sync
    PosEmb["v.position_embd.weight\nPositional embeddings"]:::sync
    ViT["v.blk.0..N\nattn_q/k/v, ffn_up/down\nSigLIP-2 transformer blocks"]:::sync
    Proj["mm.input_projection.weight\nLinear: vision_dim → llm_embd"]:::migration
    Norm["mm.soft_emb_norm.weight\nOptional norm (Gemma 3/4)"]:::optional
    MLP["mm.0.weight / mm.2.weight\nMLP projector (Qwen VL)"]:::optional
    TokEmb["Token embeddings\n(text tokens)"]:::setup
    VizSlot["Visual token slots\nreplace text embeddings\nat image positions"]:::migration
    Layers["blk.0..N transformer layers\nnormal autoregressive forward"]:::success

    subgraph Files["Two-file model loading"]
        MainGGUF
        MmprojGGUF
    end

    subgraph VisionEncoder["Vision encoder (v.blk.* tensors)"]
        Patch --> PosEmb --> ViT
    end

    subgraph Projector["Multimodal projector (mm.* tensors)"]
        Proj
        Norm
        MLP
    end

    subgraph LLM["LLM forward pass"]
        TokEmb --> VizSlot --> Layers
    end

    MmprojGGUF --> VisionEncoder
    VisionEncoder --> Projector
    MainGGUF --> LLM
    Projector -->|"projection_dim\nmust match n_embd"| VizSlot
```

### Tensor Naming

Vision tensors use `v.` for encoder layers and `mm.` for the multimodal projector into LLM embedding space:

```
v.blk.0.attn_q.weight     , Vision transformer block 0, Q projection
v.blk.0.attn_k.weight     , K projection
v.blk.0.ffn_up.weight     , FFN up projection
v.patch_embd.weight        , Patch embedding convolution
v.position_embd.weight     , Positional embedding
mm.input_projection.weight , Final projection into LLM embedding space
mm.soft_emb_norm.weight    , Soft embedding norm (Gemma 3)
mm.0.weight, mm.2.weight   , MLP projector layers (Qwen VL)
```

### Auto-Detection

Agave scans the model directory for `mmproj*.gguf` (or accepts `--mmproj path/to/mmproj.gguf`):

```text
if mmproj_path == null and (cli.image != null or cli.serve):
    # scan model directory for mmproj*.gguf
    for entry in dir:
        if entry.name.startsWith("mmproj") and entry.name.endsWith(".gguf"):
            mmproj_path = entry.name
```

**Implementation:** [`src/main.zig`](../../src/main.zig) (mmproj auto-detection)

### Key Metadata

Metadata lives under the `clip.vision` namespace:

| Metadata Key | Description | Example |
|---|---|---|
| `clip.vision.image_size` | Input image resolution (pixels) | 768 (Gemma 4), 896 (Gemma 3) |
| `clip.vision.patch_size` | Patch extraction stride (pixels) | 16 |
| `clip.vision.projection_dim` | Output embedding dimension (must match LLM) | 2816 |
| `clip.vision.embedding_length` | Internal ViT hidden dimension | 1152 |
| `clip.vision.block_count` | Number of ViT transformer blocks | 27 |
| `clip.vision.attention.head_count` | Number of attention heads | 16 |

`projection_dim` must match the LLM's `n_embd` so visual embeddings replace token embeddings in the forward pass. The vision encoder detects its architecture variant (Gemma 4 SigLIP-2, Gemma 3 SigLIP, Qwen VL) from the tensors present in mmproj.

## Summary: Format Checklist

When adding a new model architecture:

- [ ] Detect format via `is_safetensors`
- [ ] Verify tensor split order (Q/K/V, Q/gate, etc.)
- [ ] Verify GQA head mapping
- [ ] Check init-time conversions (`A_log`, etc.)
- [ ] Map tensor names and metadata keys
- [ ] Normalize dimension order
- [ ] Use a per-tensor norm cache (not reusable scratch)
- [ ] Add a GGUF vs SafeTensors equivalence test

**Golden rule:** Same model, different format → **identical outputs**; any divergence is a bug.

LoRA merging ([Chapter 21: LoRA Adapters](21-lora.md)) uses this same name mapping: each `.lora_a`/`.lora_b` pair resolves to the base tensor by bare name, then with `.weight` appended.

## Gotchas

**SafeTensors `"U32"` means packed MLX-quantized data, not 32-bit unsigned integers.** `parseDType()` in [src/format/safetensors.zig](../../src/format/safetensors.zig) maps `"U32"` to `DType.mlx_q`, and `dims` records the packed word shape (rows x groups-per-row) rather than unpacked elements. Unlike GGUF, `numElements()` returns the packed word count (smaller by the packing factor) with no error. As in Section 5, checking `numElements()` against an element-count threshold silently misdetects gated Q on MLX SafeTensors models; key off `dims[0]` (output rows) instead.

---

**In the code:** [src/format/gguf.zig](../../src/format/gguf.zig) (GGUF loader with HF mapping), [src/format/safetensors.zig](../../src/format/safetensors.zig) (SafeTensors loader), [src/models/qwen35.zig](../../src/models/qwen35.zig) (format-aware model), [src/backend/kernels/cpu/deltanet.zig](../../src/backend/kernels/cpu/deltanet.zig) (convention-aware kernels)

**Related:** [Chapter 4: Quantization](04-quantization.md#mlx-affine-quantization) (MLX format details)

**Next:** [Chapter 15: Chat Templates →](15-chat-templates.md) | **Back:** [Chapter 13: Batched Dispatch and Fusion ←](13-batched-dispatch-and-fusion.md) | **Product docs:** [Models](../MODELS.md)

---

## Glossary

**A_log pre-conversion**, The convention where GGUF stores SSM decay as pre-computed `-exp(A_log)` while SafeTensors stores raw `A_log` requiring init-time conversion.

**dimension order normalization**, Reversing GGUF's inner-first dimension order so `dims[0]` always means the output (row) dimension, matching PyTorch convention.

**Format VTable**, A struct of function pointers implementing format polymorphism (`getTensor`, `getMetaU32`, etc.).

**GGUF (GPT-Generated Unified Format)**, A single-file binary model format with mmap-friendly layout, quantization metadata embedded in weight blocks.

**is_safetensors flag**, A boolean on the Format interface decoupling format detection from convention selection.

**metadata key mapping**, A bidirectional table translating between GGUF metadata keys and HuggingFace config.json keys.

**mmproj**, A separate GGUF file containing vision encoder and multimodal projector weights, loaded alongside the main language model.

**norm weight caching**, Using a per-tensor fixed-size cache for dequantized norm weights, avoiding stale GPU buffer reads.

**Q/Gate split layout**, The memory layout difference for interleaved Q and gate values: element-interleaved per head (GGUF) vs. concatenated halves (SafeTensors).

**SafeTensors**, A multi-file model format from HuggingFace storing tensors with JSON metadata headers.

**silent correctness failure**, A bug where the model runs without errors but produces garbage output due to mismatched format conventions.

**tensor name mapping**, Translation between GGUF short names (e.g., `attn_qkv`) and HuggingFace full paths (e.g., `linear_attn.in_proj_qkv.weight`).
