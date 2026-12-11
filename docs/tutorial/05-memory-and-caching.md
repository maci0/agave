# Chapter 5: Memory and Caching

**Prerequisites:** [Chapter 2: The Transformer](02-the-transformer.md)

**Time:** ~20 min

> After this chapter you can explain the KV cache, PagedAttention, RadixAttention, KV quantization, and cache eviction.

During **autoregressive generation** (one token at a time, each attending to all prior tokens), recomputing K and V for every previous position wastes compute. The **KV cache** stores them.

## The KV Cache

Each generated token appends its K/V pair; every subsequent token attends to all stored pairs.

### Code Flow

```text
append K/V → attend over cache
```

```mermaid
flowchart LR
    classDef setup     fill:#e2e5e8,stroke:#5f7480,color:#25333a
    classDef sync      fill:#d0dac9,stroke:#7d9b6a,color:#2f3f26
    classDef migration fill:#f9f3ea,stroke:#c4823a,color:#4a3116
    classDef success   fill:#a9ba9e,stroke:#5f7f4c,color:#1e2b18
    classDef danger    fill:#e8c3c3,stroke:#c05c5c,color:#4a1c1c
    classDef optional  fill:#d2bcb6,stroke:#a97f75,color:#3d2520

    T1["Token 1\n(compute K₁, V₁)"]:::setup
    T2["Token 2\n(compute K₂, V₂)"]:::setup
    T3["Token 3\n(compute K₃, V₃)"]:::setup
    C1["Cache\n[K₁, V₁]"]:::migration
    C2["Cache\n[K₁, V₁]\n[K₂, V₂]"]:::migration
    C3["Cache\n[K₁, V₁]\n[K₂, V₂]\n[K₃, V₃]"]:::success

    T1 --> C1
    T2 --> C2
    T3 --> C3

    C1 -->|"attend to 1 position"| T2
    C2 -->|"attend to 2 positions"| T3

    subgraph Growth["Cache grows every token, never shrinks"]
        C1
        C2
        C3
    end
```

The cache grows linearly with sequence length, adding one K and one V vector per layer per KV head:

```
Token 1: compute K₁, V₁, store in cache
Token 2: compute K₂, V₂, store in cache, attend to [K₁,K₂], [V₁,V₂]
Token 3: compute K₃, V₃, store in cache, attend to [K₁,K₂,K₃], [V₁,V₂,V₃]
```

Per-token memory cost:

```
Per-token KV cost = n_layers × n_kv_heads × head_dim × 2 (K+V) × bytes_per_element

Example: Qwen3.5 9B at f16 precision
  = 32 layers × 4 KV heads × 256 dim × 2 × 2 bytes = 128 KB per token

How this scales:
  128 tokens:   16 MB    (fits in GPU cache)
  2K tokens:   256 MB    (fits in VRAM easily)
  32K tokens:    4 GB    (starts competing with model weights for VRAM)
  128K tokens:  16 GB    (larger than the model weights themselves)
```

Long-context inference is memory-bound: generating token 100,001 scans 100,000 cached K vectors per head per layer, and the KV cache often exceeds model weights in memory. Quantizing the KV cache (e.g., to f16 or fp8) halves or quarters this cost with minimal quality loss.

### KV Cache Quantization

Supported KV cache quantization formats:

```
Format     Bits/elem  Memory for 30L × 5KV × 128d × 4096 tokens  Rotation
f32        32         600 MB                                     none
f16        16         300 MB                                     none
q8_0       8.5        159 MB                                     none
turbo4     4.5         84 MB  (3.6x vs f16)                       WHT-32
planar4    4.5         84 MB  (3.6x vs f16)                       Givens 2D
iso4       4.5         84 MB  (3.6x vs f16)                       Quaternion 4D
turbo3     3.5         66 MB  (4.6x vs f16)                       WHT-32
planar3    3.5         66 MB  (4.6x vs f16)                       Givens 2D
iso3       3.5         66 MB  (4.6x vs f16)                       Quaternion 4D
turbo2     2.5         47 MB  (6.4x vs f16)                       WHT-32
```

```mermaid
flowchart TB
    classDef setup     fill:#e2e5e8,stroke:#5f7480,color:#25333a
    classDef sync      fill:#d0dac9,stroke:#7d9b6a,color:#2f3f26
    classDef migration fill:#f9f3ea,stroke:#c4823a,color:#4a3116
    classDef success   fill:#a9ba9e,stroke:#5f7f4c,color:#1e2b18
    classDef danger    fill:#e8c3c3,stroke:#c05c5c,color:#4a1c1c
    classDef optional  fill:#d2bcb6,stroke:#a97f75,color:#3d2520

    F32["f32\n32 bits/elem\n600 MB baseline"]:::setup
    F16["f16\n16 bits/elem\n300 MB  (2× vs f32)"]:::setup
    Q8["q8_0\n8.5 bits/elem\n159 MB  (1.9× vs f16)"]:::migration
    TQ4["TurboQuant turbo4\nWalsh-Hadamard WHT-32\n~160 add/sub, no multiplies"]:::sync
    PQ4["PlanarQuant planar4\nGivens 2D rotation\n256 FMAs"]:::sync
    IQ4["IsoQuant iso4\nQuaternion 4D rotation\n512 FMAs"]:::sync
    RQ4["RotorQuant rotor4\nClifford Cl(3,0) rotor\n~2400 FMAs"]:::optional
    TQ3["TurboQuant turbo3\nWHT-32 decorrelation"]:::sync
    PQ3["PlanarQuant planar3\nGivens 2D rotation"]:::sync
    IQ3["IsoQuant iso3\nQuaternion 4D rotation"]:::sync
    TQ2["TurboQuant turbo2\nWHT-32 decorrelation\nmaximum compression"]:::success

    subgraph Formats["KV Cache Quantization Formats, bits/element and memory reduction"]
        direction TB

        subgraph Full["Full Precision"]
            F32
            F16
            Q8
        end

        subgraph Turbo4Grp["4-bit tier  (3.6× vs f16, 84 MB)"]
            TQ4
            PQ4
            IQ4
            RQ4
        end

        subgraph Turbo3Grp["3-bit tier  (4.6× vs f16, 66 MB)"]
            TQ3
            PQ3
            IQ3
        end

        subgraph Turbo2Grp["2-bit tier  (6.4× vs f16, 47 MB)"]
            TQ2
        end
    end

    F32 -->|"halve precision"| F16
    F16 -->|"scalar quantize"| Q8
    Q8 -->|"rotate + pack\nLloyd-Max codebook"| TQ4
    Q8 -->|"rotate + pack"| PQ4
    Q8 -->|"rotate + pack"| IQ4
    Q8 -->|"rotate + pack"| RQ4
    TQ4 -->|"reduce bits"| TQ3
    PQ4 -->|"reduce bits"| PQ3
    IQ4 -->|"reduce bits"| IQ3
    TQ3 -->|"reduce bits"| TQ2
```

Four rotation-based quantizers share the same storage format (f16 norm + Lloyd-Max packed indices) and codebook, differing only in their decorrelation transform (math in [Chapter 4: Quantization](04-quantization.md#geometric-kv-cache-quantization)):
- **TurboQuant** (`tq2/3/4`): Walsh-Hadamard butterfly network, ~160 add/sub ops (32-element blocks, no multiplies)
- **PlanarQuant** (`pq2/3/4`): Givens 2D rotation, 256 FMAs (2× fewer than IsoQuant)
- **IsoQuant** (`iq2/3/4`): Quaternion 4D rotation, 512 FMAs
- **RotorQuant** (`rq2/3/4`): Clifford Cl(3,0) rotor, ~2,400 FMAs

**Asymmetric K/V:** Per [KIVI (Liu et al., 2024)](https://arxiv.org/abs/2402.02750), value compression is nearly free while key compression drives quality loss. Set them independently via `--kv-type-k` and `--kv-type-v`:

```bash
# q8_0 keys (high quality) + turbo4 values (3.6x compressed) = best of both worlds
./agave model.gguf --kv-type-k q8_0 --kv-type-v turbo4 "prompt"
```

**The `turbo` preset:** Activates the recommended asymmetric config plus boundary V protection and sparse V dequantization:

```bash
./agave model.gguf --kv-type turbo "prompt"
# Sets: K=q8_0, V=turbo4, boundary V protection (first/last 2 layers at f16)
```

**Boundary V protection** keeps V at f16 in the first and last 2 transformer layers regardless of configured V type (early layers establish representations; final layers shape the output distribution), while middle layers use turbo4 V.

**Sparse V dequantization** (`src/ops/attention.zig`) skips V dequantization and multiply-accumulate for post-softmax weights below 1e-6. At long context most softmax mass concentrates on a few positions, improving decode speed with zero measured perplexity impact (details in [Chapter 4: Quantization](04-quantization.md#turboquant--the-turbo-preset)).

**DeepSeek MLA (`nvfp4_ds_mla`):** `--kv-type nvfp4_ds_mla` packs each 512-d compressed latent as NVFP4 on the 448 NoPE dims and unquantized f16 on the 64 RoPE dims (380 bytes/token). Decode uses CPU `kvDot`/`kvMulAccum` on every backend.

## PagedAttention

PagedAttention maps logical sequence positions to non-contiguous physical memory blocks, like OS virtual memory pages.

```mermaid
flowchart LR
    classDef setup     fill:#e2e5e8,stroke:#5f7480,color:#25333a
    classDef sync      fill:#d0dac9,stroke:#7d9b6a,color:#2f3f26
    classDef migration fill:#f9f3ea,stroke:#c4823a,color:#4a3116
    classDef success   fill:#a9ba9e,stroke:#5f7f4c,color:#1e2b18
    classDef danger    fill:#e8c3c3,stroke:#c05c5c,color:#4a1c1c
    classDef optional  fill:#d2bcb6,stroke:#a97f75,color:#3d2520

    L0["Positions 0-255"]:::setup
    L1["Positions 256-511"]:::setup
    L2["Positions 512-767"]:::setup
    BT0["slot 0 → block 4"]:::migration
    BT1["slot 1 → block 1"]:::migration
    BT2["slot 2 → block 7"]:::migration
    B1["Block 1\n(shared, was used by Request B)"]:::optional
    B4["Block 4\n(active)"]:::sync
    B7["Block 7\n(active)"]:::sync
    BX["Block 2, 3, 5, 6…\n(free, available)"]:::success

    subgraph Logical["Logical sequence (Request A, 768 tokens)"]
        L0
        L1
        L2
    end

    subgraph BT["Block Table (per-request mapping)"]
        BT0
        BT1
        BT2
    end

    subgraph Physical["Physical KV block pool (shared across all requests)"]
        B1
        B4
        B7
        BX
    end

    L0 --> BT0 --> B4
    L1 --> BT1 --> B1
    L2 --> BT2 --> B7
```

**Contiguous allocation waste:** Without paging, each sequence pre-allocates max_ctx. A 50-token response with max_ctx=4096 wastes 99% of its buffer, and 10 concurrent requests reserve 10 × 4096 × 128 KB/token = 5 GB for 50 MB of actual use because contiguous caches cannot reclaim unused space.

[PagedAttention (Kwon et al., 2023)](https://arxiv.org/abs/2309.06180) splits the cache into fixed-size **blocks** allocated on demand. Agave models pass `paged_block_size = 256` (`gemma4.zig`, `qwen35.zig`, `diffusion_gemma.zig`, `llama4.zig`); the paper's 16-position default is not used here:

```
physical_block = block_table[position / block_size]
offset = position % block_size
K[position] = blocks[physical_block].keys[offset * kv_dim ...]
```

Benefits:
- **No internal fragmentation**: blocks allocate on demand.
- **Memory sharing**: **reference counting** enables **copy-on-write** (share read-only blocks, duplicate only on write) across requests.
- **Continuous batching**: sequences grow and shrink independently.

Each `CacheBlock` tracks `keys`, `values`, `used` count, `ref_count` (sharing), and `access_count` (eviction).

**Paged SDPA:** The CPU SDPA kernel reads non-contiguous blocks (256 tokens per block in the models above) through `PagedKvView`, iterating the block table to gather K/V, score attention, and accumulate weighted values so memory scales with actual sequence length rather than max context.

## RadixAttention

RadixAttention builds a **radix tree** (**prefix trie**, storing shared prefixes once) over token sequences to share common prefixes such as system prompts across requests.

```mermaid
graph LR
    classDef setup     fill:#e2e5e8,stroke:#5f7480,color:#25333a
    classDef sync      fill:#d0dac9,stroke:#7d9b6a,color:#2f3f26
    classDef migration fill:#f9f3ea,stroke:#c4823a,color:#4a3116
    classDef success   fill:#a9ba9e,stroke:#5f7f4c,color:#1e2b18
    classDef danger    fill:#e8c3c3,stroke:#c05c5c,color:#4a1c1c
    classDef optional  fill:#d2bcb6,stroke:#a97f75,color:#3d2520

    Root(["root"]):::setup
    Shared["You are helpful.\n(shared prefix, ref_count=2)"]:::sync
    BranchA["What is 2+2?\nblock 3"]:::migration
    BranchB["Tell me a joke.\nblock 3'"]:::migration
    AnsA["4\nblock 4"]:::success
    AnsB["Why did the...\nblock 4'"]:::success

    Root -->|"computed once\nblocks 0,1,2"| Shared
    Shared -->|"Request A only"| BranchA
    Shared -->|"Request B only"| BranchB
    BranchA -->|"answer"| AnsA
    BranchB -->|"answer"| AnsB
```

```text
Request A: "You are helpful. What is 2+2?"     → compute KV for "You are helpful." once
Request B: "You are helpful. Tell me a joke."   → reuse KV, only compute " Tell me a joke."
```

**RadixAttention Tree Visualization:**

```
                           root
                             │
                      "You are helpful."
                     [blocks 0,1,2] (shared)
                             │
                    ┌────────┴────────┐
                    │                 │
              " What is"        " Tell me a"
              [block 3]          [block 3']
                    │                 │
                 " 2+2?"            " joke."
                [block 4]          [block 4']
                    │                 │
              Answer: "4"       Answer: "Why..."
              [block 5]          [block 5']

Request A path: root → "You are helpful." → " What is" → " 2+2?" → "4"
Request B path: root → "You are helpful." → " Tell me a" → " joke." → "Why..."
                         └─────┬─────┘
                        shared prefix (blocks 0,1,2)
                        computed once, reused by both requests

Eviction (planned): Shared blocks (ref_count > 1) will be weighted 100× against eviction to preserve reuse, tracking infrastructure is in place but policy dispatch is not yet deployed.
Benefit: 3 shared blocks = 768 positions × 2 requests = 1536 positions saved
```

Scheduler-layer operations (never on the token-generation hot path):
- **Insert**: cache a completed sequence's block IDs.
- **Lookup**: find the longest cached prefix for a new prompt.
- **Eviction**: **LRU** (Least Recently Used) by access timestamps; shared prefixes (ref_count > 1) will get 100× eviction cost to preserve reuse (`ref_count` and `last_access` tracking exist, but eviction policy dispatch is not yet deployed).

RadixAttention is the preferred strategy for production serving.

## Chunked Prefill and Bulk KV Population

During **batched prefill**, prompt tokens run through each layer together via GEMM instead of GEMV, and each layer's `sdpaPrefill` appends all N key/value vectors in bulk. **Chunked prefill** bounds memory by splitting long prompts into fixed-size chunks (default 512 tokens), each a batched pass through all layers.

```mermaid
sequenceDiagram
    participant P as Prompt (2048 tokens)
    participant G as GPU (GEMM + FA2)
    participant K as KV Cache

    P->>G: Chunk 0, tokens[0..512]
    G->>K: store K/V for positions 0-511
    Note over G: causal attention within chunk (prev_len=0)

    P->>G: Chunk 1, tokens[512..1024]
    G->>K: store K/V for positions 512-1023
    K-->>G: read cached positions 0-511
    Note over G: causal attention + attend to chunk 0 (prev_len=512)

    P->>G: Chunk 2, tokens[1024..1536]
    G->>K: store K/V for positions 1024-1535
    K-->>G: read cached positions 0-1023
    Note over G: attend to chunks 0+1 (prev_len=1024)

    P->>G: Chunk 3, tokens[1536..2048]
    G->>K: store K/V for positions 1536-2047
    K-->>G: read all prior positions
    Note over G: attend to chunks 0+1+2 (prev_len=1536)


```

```text
prefill([2048 tokens], chunk_size=512):
  chunk 0: tokens[0..512]    → GEMM + causal FA2 (prev_len=0)
  chunk 1: tokens[512..1024] → GEMM + causal FA2 (prev_len=512)
  chunk 2: tokens[1024..1536]→ GEMM + causal FA2 (prev_len=1024)
  chunk 3: tokens[1536..2048]→ GEMM + causal FA2 (prev_len=1536)
```

Each chunk runs **causal attention within the chunk and attends to all prior cached chunks** (`prev_len` specifies how many cached positions precede it). Prefill buffers (`chunk_size × dim`) allocate once at model init, separate from single-token decode buffers to avoid decode regression.

## Automatic Context Sizing

`--ctx-size auto` probes available memory and picks the largest safe context window (avoiding startup OOM without manual sizing):

```bash
./agave model.gguf --ctx-size auto "long prompt..."
# info: ctx-size: auto → 16384 (48000 MB available, 128 B/token KV)
```

Formula: `max_ctx = (available_memory - 2 × model_size) × 0.8 / per_token_kv_bytes` (reserving 2× model size for weight overhead), with per-token bytes `n_layers × n_kv_heads × head_dim × 2 (K+V) × kv_type_bits / 8`. Example (28 layers, 4 KV heads, 128-dim, f16): `28 × 4 × 128 × 2 × 2 = 56 KB per token`; with 40 GB available and a 15 GB model, `(40G - 2×15G) × 0.8 / 56K ≈ 143K tokens`, clamped to the model's max context.

## KV Cache Eviction

When context exceeds a fixed budget, **KV cache eviction** drops low-value entries instead of failing or truncating, allowing generation past `--ctx-size`.

### Eviction Policies

**Norm-based** (`--kv-eviction norm`): scores cached positions by K-vector L2 norm and evicts the smallest first (smaller K norms yield smaller attention dot products). Needs no calibration and works with any model.

```bash
./agave model.gguf --kv-eviction norm --kv-budget 2048 "long prompt..."
```

**Trigonometric frequency-domain** (`--kv-eviction tri`): scores positions in the frequency domain using per-head Q/K statistics from [TriAttention (Mao et al., 2025)](https://arxiv.org/abs/2604.04921). Requires a `.cal` file from `agave calibrate`:

```bash
# Step 1: Generate calibration data (one-time)
./agave calibrate model.gguf

# Step 2: Use tri eviction (reads model.cal automatically)
./agave model.gguf --kv-eviction tri --kv-budget 2048 "long prompt..."
```

### Shared Behavior

Both policies share:
- **Attention sink preservation**: the first 4 positions are never evicted; they absorb disproportionate attention mass in causal models, and removing them severely degrades quality.
- **Recent window**: the most recent positions stay regardless of score to keep immediate context intact.
- **Periodic compression**: runs every 128 tokens once the cache exceeds `--kv-budget`, amortizing scoring cost.

```mermaid
flowchart TD
    classDef setup     fill:#e2e5e8,stroke:#5f7480,color:#25333a
    classDef sync      fill:#d0dac9,stroke:#7d9b6a,color:#2f3f26
    classDef migration fill:#f9f3ea,stroke:#c4823a,color:#4a3116
    classDef success   fill:#a9ba9e,stroke:#5f7f4c,color:#1e2b18
    classDef danger    fill:#e8c3c3,stroke:#c05c5c,color:#4a1c1c
    classDef optional  fill:#d2bcb6,stroke:#a97f75,color:#3d2520

    NewTok["New token generated\n(cache length checked)"]:::setup
    Generate["Continue generation\n(no eviction needed)"]:::success
    Skip["Skip eviction\nthis token"]:::migration
    Sink["Attention sinks\npositions 0-3\n(disproportionate attention mass)"]:::optional
    Recent["Recent window\nlast N positions\n(immediate context)"]:::optional
    NormScore["norm policy\nL2 norm of K vector\nsmall norm → low attention impact"]:::sync
    TriScore["tri policy\nQ/K frequency-domain stats\nfrom .cal calibration file"]:::sync
    Evict["Evict lowest-scoring positions\nfree blocks returned to pool"]:::danger
    Resume["Resume generation\nwith compressed cache"]:::success

    Check{"Cache exceeds\n--kv-budget?"}
    Modulo{"Every 128 tokens?\n(amortized trigger)"}

    subgraph Protected["Always Protected, never evicted"]
        Sink
        Recent
    end

    subgraph Scoring["Score remaining positions"]
        NormScore
        TriScore
    end

    NewTok --> Check
    Check -->|"within budget"| Generate
    Check -->|"over budget"| Modulo
    Modulo -->|"not yet"| Skip
    Modulo -->|"yes, compress now"| Protected
    Protected --> Scoring
    NormScore --> Evict
    TriScore --> Evict
    Evict --> Resume
```

### Stacking with TurboQuant

TurboQuant and KV eviction are complementary: one cuts *bits per entry*, the other cuts the *number of entries*:

```
f16 baseline:         16 bits × N entries
TurboQuant turbo4:   4.5 bits × N entries    (3.6× reduction)
Eviction alone:       16 bits × N/10 entries  (10× reduction)
Combined:            4.5 bits × N/10 entries  (~36× reduction)
```

## Async Split-Attention (APEX)

When the KV cache outgrows VRAM and older entries demote to CPU RAM, Agave avoids stalling the GPU with **split-attention** (inspired by [APEX](https://arxiv.org/abs/2506.03296)): GPU and CPU SDPA run concurrently and merge partials.

```
Token generation with split KV cache:

1. Linear ops (Q/K/V projections) run on GPU, full batch, full speed
2. At attention time, scan block tiers:
   ├─ GPU blocks (recent tokens, VRAM)  → GPU SDPA kernel
   └─ CPU blocks (cold prefix, RAM)     → CPU SDPA on thread pool
3. Both run concurrently (async overlap)
4. Merge partial outputs via online softmax correction
5. Continue to FFN on GPU
```

```mermaid
flowchart TB
    classDef setup     fill:#e2e5e8,stroke:#5f7480,color:#25333a
    classDef sync      fill:#d0dac9,stroke:#7d9b6a,color:#2f3f26
    classDef migration fill:#f9f3ea,stroke:#c4823a,color:#4a3116
    classDef success   fill:#a9ba9e,stroke:#5f7f4c,color:#1e2b18
    classDef danger    fill:#e8c3c3,stroke:#c05c5c,color:#4a1c1c
    classDef optional  fill:#d2bcb6,stroke:#a97f75,color:#3d2520

    Proj["Q/K/V projections\n(GPU, full speed)"]:::setup
    GBlocks["Recent KV blocks\n(hot, VRAM resident)"]:::setup
    GSDPA["GPU SDPA kernel\nFlashAttention-2\ncausal masking"]:::sync
    GOut["Partial output Oᵍ\nlocal max mᵍ\nlocal sum lᵍ"]:::migration
    CBlocks["Cold KV blocks\n(evicted, RAM resident)"]:::optional
    CSDPA["CPU SDPA\nthread pool\nonline softmax"]:::sync
    COut["Partial output Oᶜ\nlocal max mᶜ\nlocal sum lᶜ"]:::migration
    MaxMerge["m = max(mᵍ, mᶜ)\n(global max for rescaling)"]:::migration
    Rescale["Rescale each partial:\nOᵍ ← Oᵍ × exp(mᵍ - m)\nOᶜ ← Oᶜ × exp(mᶜ - m)"]:::migration
    Combine["O = (Oᵍ·lᵍ + Oᶜ·lᶜ) / (lᵍ + lᶜ)\n(weighted sum normalized by combined denominators)"]:::sync
    FFN["FFN layer\n(GPU, continues normally)"]:::success

    subgraph Split["Concurrent split-attention, GPU and CPU overlap"]
        direction LR
        subgraph GPU["GPU SDPA (VRAM)"]
            GBlocks
            GSDPA
            GOut
        end

        subgraph CPU["CPU SDPA (RAM)"]
            CBlocks
            CSDPA
            COut
        end
    end

    subgraph Merge["Online softmax merge (exact, no approximation)"]
        MaxMerge
        Rescale
        Combine
    end

    Proj -->|"dispatch query"| GPU
    Proj -->|"dispatch query"| CPU
    GBlocks --> GSDPA --> GOut
    CBlocks --> CSDPA --> COut
    GOut --> MaxMerge
    COut --> MaxMerge
    MaxMerge --> Rescale --> Combine --> FFN
```

**Online softmax merge:** Each split runs local softmax and exports per-head `max` and `sum`, merged via [FlashAttention-2 (Dao, 2023)](https://arxiv.org/abs/2307.08691) online rescaling. Exact, with no approximation.

**Activation:** Automatic with `--kv-tiers vram+ram` once blocks demote to RAM; if all blocks stay in VRAM, the fast path adds zero overhead.

**UMA:** On Apple Silicon and NVIDIA GB10, GPU and CPU read the same physical memory concurrently without transfers.

**Model support:** `src/ops/split_attention.zig` merges CPU and GPU partials with online-softmax correction (falling back to full-sequence CPU for interleaved tiers). Exact for architectures routing attention through it; none is limited to the first KV block.

---

### Per-Head KV Quantization

Unlike per-block quantization (one scale per 16–32 elements), **per-head** quantization tracks one dynamic running-absmax scale per KV head:

```
PerHeadKvScales { scales: [n_kv_heads]f32 }
  kvStorePerHead(dst, src, n, head_idx, scales)  → FP8 + update scale
  kvDotPerHead(q, kv, n, head_idx, scales)       → scaled dot product
```

Matches vLLM's per-head FP8 KV format (`--kv-type fp8`): less metadata than per-block and compatible with FlashAttention-style GPU kernels applying one scale per attention call.

### Cross-Instance KV Cache Sharing

Multiple agave instances serving the same model can share prefix KV caches (LMCache-style), computing shared system prompts once and distributing them across a fleet:

```bash
# Instance A: compute system-prompt KV and export
curl http://A:49453/v1/kv_cache?n_tokens=512 --output prefix.bin

# Instance B: import prefix (sets kv_seq_len = N; clears prefix-cache token IDs)
curl http://B:49453/v1/kv_cache?n_tokens=512 --data-binary @prefix.bin -X POST
```

- **GET `/v1/kv_cache?n_tokens=N`**: exports KV[0..N] as unversioned f32 binary (layer₀_K, layer₀_V, layer₁_K, continuing through all layers).
- **POST `/v1/kv_cache?n_tokens=N`** (binary body): imports and sets `kv_seq_len = N`.

Because the blob omits prompt token IDs, subsequent OpenAI-style requests still re-prefill unless the server already holds matching prefix-cache IDs from local generation. Useful for external prefill orchestrators or chat continuation via `kv_valid` (see [API.md](../API.md) and the Design Decisions table in [ARCHITECTURE.md](../ARCHITECTURE.md)).

> **Note:** Non-loopback KV cache transfer requires `--api-key` (or `AGAVE_API_KEY`).

## Gotchas

**Cached K bakes in absolute position (inverse RoPE)**: RoPE rotates K by its *absolute* position before caching ([Chapter 2](02-the-transformer.md#rope-rotary-position-encoding)). Reusing a cached K at another position requires recomputing it or inverse-rotating and re-rotating, neither of which Agave's paged cache does. RadixAttention prefix sharing works because every shared prefix starts at position 0, so the baked-in rotation already matches.

**Paged block-index math assumes a fixed block size**: `PagedKvView` (`src/kvcache/view.zig`) maps logical positions via `position >> block_shift` / `position & block_mask` for power-of-two `block_size`, or division/modulo otherwise. `block_size` must stay constant for a cache's lifetime; changing it after allocating blocks (as opposed to adding more blocks) silently misaligns subsequent lookups.

**In the code:** [src/kvcache/view.zig](../../src/kvcache/view.zig) (CacheBlock, PagedKvView), [src/kvcache/manager.zig](../../src/kvcache/manager.zig) (KvCache, PagedKvCache, RadixTree, KV eviction), [src/kvcache/block_allocator.zig](../../src/kvcache/block_allocator.zig) (block allocation), [src/kvcache/tiered.zig](../../src/kvcache/tiered.zig) (VRAM + RAM + SSD tiers), [src/ops/kv_quant.zig](../../src/ops/kv_quant.zig) (KV cache quantization, f16, q8_0, fp8, nvfp4, nvfp4_ds_mla, TurboQuant, PerHeadKvScales), [src/backend/cpu.zig](../../src/backend/cpu.zig) (CPU prefill attention), [src/backend/kernels/metal/sdpa.metal](../../src/backend/kernels/metal/sdpa.metal) (GPU prefill FA2, 64K seq limit)

```text
block = blockTable[position / block_size]              # src/kvcache/view.zig
append K, V to blocks[block] at (position % block_size)
...
scores = Q @ Kcache^T * scale                            # gather across block table
attn   = softmax(scores) @ Vcache
```

**Next:** [Chapter 6: State Space Models →](06-state-space-models.md) | **Back:** [Chapter 4: Quantization ←](04-quantization.md) | **Product docs:** [Architecture](../ARCHITECTURE.md)

---

## Glossary

- **attention sinks**: First few token positions that absorb disproportionate attention mass and are never evicted.
- **block (KV cache)**: Fixed-size unit of KV storage (default 16 positions) allocated on demand.
- **block table**: Per-request map from logical sequence positions to physical blocks.
- **chunked prefill**: Splitting long prompts into fixed-size chunks (e.g., 512 tokens) to bound prefill memory.
- **continuous batching**: Serving multiple requests concurrently as each grows or shrinks independently.
- **cross-instance KV sharing**: Exporting and importing prefix KV data across server instances to skip redundant prefill.
- **KV cache**: Storage for prior Key and Value vectors to avoid recomputing them each token.
- **KV cache eviction**: Dropping low-value KV entries past budget so generation can continue.
- **norm-based eviction**: Scoring cached positions by K-vector L2 norm and evicting low-norm entries first.
- **OOM (Out Of Memory)**: Allocation failure when available memory is insufficient.
- **PagedAttention**: Mapping logical sequence positions to non-contiguous physical memory blocks, like OS virtual memory.
- **per-head KV quantization**: One dynamic running-absmax scale per KV head instead of per-block scales.
- **RadixAttention**: Using a radix tree (prefix trie) to share common prompt prefixes across requests.
- **radix tree / prefix trie**: Tree storing shared prefixes once and branching where sequences diverge.
- **split-attention**: Concurrent GPU and CPU SDPA across KV tiers, merged via online softmax correction.
- **tiered KV cache**: Placing KV blocks across VRAM, RAM, and SSD by access recency.
