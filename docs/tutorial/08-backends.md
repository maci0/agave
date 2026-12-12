# Chapter 8: Backends

**Prerequisites:** [Chapter 0: Getting Started](00-getting-started.md), [Chapter 1: Tokens and Text](01-tokens-and-text.md), [Chapter 2: The Transformer](02-the-transformer.md), [Chapter 3: Feed-Forward Networks](03-feed-forward-networks.md) (all helpful, not required)

**Time:** ~20 min

> After this chapter you can explain the tagged-union dispatch pattern, backend selection, and the no-CPU-fallback rule.

Inference runs on **CPUs** (universal), **GPUs** (thousands of cores grouped into 32-64-thread **warps/wavefronts** executing **SIMT**, Single Instruction Multiple Thread, in lockstep), or specialized **accelerators** (TPUs, NPUs, FPGAs). Each backend exposes a **compute API** to dispatch **kernels** (small device programs).

**SIMD vs SIMT:** CPUs use **SIMD** (one instruction over packed vector lanes, e.g., 8 f32s in AVX2, [Chapter 9](09-cpu-simd-optimization.md)) with no branch divergence. GPUs use **SIMT** (many threads running one instruction, each with its own registers and program counter), where threads can branch independently but divergent paths serialize.

## The GPU Landscape

Each hardware **vendor** (NVIDIA, Apple, AMD) provides its own API. Backends compile kernel source to an **IR** (Intermediate Representation) bytecode that the GPU driver translates to native machine code at runtime.

```mermaid
flowchart LR
    classDef setup     fill:#e2e5e8,stroke:#5f7480,color:#25333a
    classDef sync      fill:#d0dac9,stroke:#7d9b6a,color:#2f3f26
    classDef migration fill:#f9f3ea,stroke:#c4823a,color:#4a3116
    classDef success   fill:#a9ba9e,stroke:#5f7f4c,color:#1e2b18
    classDef danger    fill:#e8c3c3,stroke:#c05c5c,color:#4a1c1c
    classDef optional  fill:#d2bcb6,stroke:#a97f75,color:#3d2520

    Zig["Zig kernel source"]:::setup

    PTX["PTX bytecode"]:::migration
    AMDGCN["AMDGCN bytecode"]:::migration
    NEON["NEON / AVX2\n(native binary)"]:::migration
    MSL["MSL shader"]:::setup
    GLSL["GLSL compute shader"]:::setup
    WGSL["WGSL shader"]:::setup
    MetalIR["Metal IR"]:::migration
    SPIRV["SPIR-V bytecode"]:::migration
    WGSL2["WGSL (interpreted)"]:::migration
    NVIDIA["NVIDIA GPU"]:::success
    AMD["AMD GPU"]:::success
    CPU["CPU"]:::success
    Apple["Apple Silicon GPU"]:::success
    AnyGPU["Any GPU\n(Vulkan driver)"]:::success
    Browser["Browser / native\n(wgpu)"]:::success

    Zig --> PTX
    Zig --> AMDGCN
    Zig --> NEON

    PTX --> NVIDIA
    AMDGCN --> AMD
    NEON --> CPU

    MSL --> MetalIR
    GLSL --> SPIRV
    WGSL --> WGSL2

    MetalIR --> Apple
    SPIRV --> AnyGPU
    WGSL2 --> Browser

    subgraph Vendor-specific
        PTX
        AMDGCN
        MetalIR
    end

    subgraph Cross-platform
        SPIRV
        WGSL2
    end
```

| Platform | Vendor | Language | Compiled Format | Scope |
|----------|--------|----------|-----------------|-------|
| **CPU** | All | Zig + SIMD | Native (NEON/AVX2) | All platforms |
| **CUDA** | NVIDIA | Zig → PTX | PTX | NVIDIA GPUs only |
| **Metal** | Apple | MSL | Metal IR | Apple Silicon only |
| **ROCm/HIP** | AMD | Zig → HSACO | AMDGCN | AMD GPUs only |
| **Vulkan** | Khronos | GLSL | SPIR-V | All vendors (cross-platform) |
| **WebGPU** | W3C | WGSL | WGSL source | All vendors (browser + native) |

"Compiled Format" lists each backend's IR (driver-translated at runtime, except CPU native binaries).

**Agave's strategy**: Vendor-specific APIs for peak speed, Vulkan and WebGPU for cross-platform coverage, all behind one `Backend` dispatcher.

| Platform | Primary | Fallback |
|----------|---------|----------|
| macOS (Apple Silicon) | Metal | CPU |
| Linux + NVIDIA | CUDA | Vulkan → CPU |
| Linux + AMD | ROCm | Vulkan → CPU |
| Linux + Intel | Vulkan | CPU |
| Browser (any GPU) | WebGPU | N/A |

## Kernels

A **kernel** is one compute function dispatched to the device. Agave has separate kernels per op and data type (e.g., CPU `gemvQ4_0`, `gemvQ8_0`, `gemvBF16`, `gemvF32`) because each quant has a distinct bit layout.

**Kernel fusion** merges sequential ops into one kernel so intermediates stay in on-chip registers (~100× faster than RAM/VRAM) instead of round-tripping through slow memory:

```
// Without fusion: 3 memory round-trips (SLOW)
gemv(gate) → write to VRAM → read from VRAM → gelu → write to VRAM → read from VRAM → gemv(down)
            ↑ bottleneck      ↑ bottleneck            ↑ bottleneck      ↑ bottleneck

// With fusion: 1 memory round-trip (FAST)
fused_mlp: load from VRAM → compute gate+up → gelu in-register → multiply in-register → write to VRAM
           ↑ once                              ↑ stays in registers ~100× faster        ↑ once
```

**Why it matters**: GPUs are compute-rich (300+ **TFLOPS**, trillion ops/s) but memory-bandwidth-starved (~900 **GB/s** VRAM). Small ops like GELU spend 95% of their time waiting on memory; fusion keeps data on-chip.

**Example**: Gemma3's FFN `down_proj(GELU(gate_proj(x)) * up_proj(x))` takes 8 memory passes unfused vs. 2 fused (4× speedup from memory reduction alone).

```mermaid
flowchart LR
    classDef setup     fill:#e2e5e8,stroke:#5f7480,color:#25333a
    classDef sync      fill:#d0dac9,stroke:#7d9b6a,color:#2f3f26
    classDef migration fill:#f9f3ea,stroke:#c4823a,color:#4a3116
    classDef success   fill:#a9ba9e,stroke:#5f7f4c,color:#1e2b18
    classDef danger    fill:#e8c3c3,stroke:#c05c5c,color:#4a1c1c
    classDef optional  fill:#d2bcb6,stroke:#a97f75,color:#3d2520

    Input["x\n(hidden state)"]:::setup

    subgraph Unfused["Unfused: 8 VRAM reads/writes"]
        direction LR
        G1["gate_proj\nGEMV"]:::sync
        VRAM1["VRAM"]:::danger
        Gelu["GELU\nactivation"]:::sync
        U1["up_proj\nGEMV"]:::sync
        VRAM2["VRAM"]:::danger
        Mul["Element-wise\nmultiply"]:::sync
        VRAM3["VRAM"]:::danger
        D1["down_proj\nGEMV"]:::sync

        G1 -->|"write gate\nto VRAM"| VRAM1
        VRAM1 -->|"read gate\nfrom VRAM"| Gelu
        U1 -->|"write up\nto VRAM"| VRAM2
        VRAM2 -->|"read up\nfrom VRAM"| Mul
        Gelu --> Mul
        Mul -->|"write mid\nto VRAM"| VRAM3
        VRAM3 -->|"read mid\nfrom VRAM"| D1
    end

    subgraph Fused["Fused megakernel: 2 VRAM reads/writes"]
        direction LR
        FG["gate_proj\n+ GELU\n+ up_proj\n+ multiply\n(all in registers)"]:::sync
        FV["VRAM"]:::migration
        FD["down_proj\nGEMV"]:::sync

        FG -->|"write once\nto VRAM"| FV
        FV -->|"read once\nfrom VRAM"| FD
    end

    Input --> G1
    Input --> U1
    Input -->|"load once"| FG
```

## The Dispatcher Pattern

Models never import backend implementations directly. The `Backend` tagged union dispatches via `inline else` **at compile time** (zero runtime overhead), so every model calls `be.gemv()` regardless of hardware:

```text
Backend = union { cpu, metal, vulkan, cuda, rocm, webgpu }
gemv(args):
  match backend: each variant.gemv(args)   # inline else at compile time
```

```mermaid
flowchart LR
    classDef setup     fill:#e2e5e8,stroke:#5f7480,color:#25333a
    classDef sync      fill:#d0dac9,stroke:#7d9b6a,color:#2f3f26
    classDef migration fill:#f9f3ea,stroke:#c4823a,color:#4a3116
    classDef success   fill:#a9ba9e,stroke:#5f7f4c,color:#1e2b18
    classDef danger    fill:#e8c3c3,stroke:#c05c5c,color:#4a1c1c
    classDef optional  fill:#d2bcb6,stroke:#a97f75,color:#3d2520

    Model["Model code\nllama4.zig / gemma4.zig"]:::setup
    Dispatcher["Backend dispatcher\nbackend.zig"]:::migration
    CPU["CpuBackend\ngemvQ4_0 / gemvBF16"]:::sync
    Metal["MetalBackend\nMSL compute shader"]:::sync
    CUDA["CudaBackend\nPTX kernel"]:::sync
    Vulkan["VulkanBackend\nSPIR-V shader"]:::sync
    ROCm["RocmBackend\nAMDGCN kernel"]:::sync
    WebGPU["WebGpuBackend\nWGSL shader"]:::sync

    Model -->|"be.gemv(...)"| Dispatcher

    Dispatcher -->|"inline else\n(compile-time)"| CPU
    Dispatcher --> Metal
    Dispatcher --> CUDA
    Dispatcher --> Vulkan
    Dispatcher --> ROCm
    Dispatcher --> WebGPU

    subgraph "Never imported by models"
        CPU
        Metal
        CUDA
        Vulkan
        ROCm
        WebGPU
    end
```

```text
type Backend = union(enum):
    cpu:    *CpuBackend
    metal:  *MetalBackend
    vulkan: *VulkanBackend
    cuda:   *CudaBackend
    rocm:   *RocmBackend
    webgpu: *WebGpuBackend

fn gemv(self, args):
    switch (self):
        inline else => |be| be.gemv(args)   # resolved at compile time
```

**Implementation:** [`src/backend/backend.zig`](../../src/backend/backend.zig) (`Backend`, `Backend.gemv`)

Eliminates **vtables** (virtual function tables) and function pointers while keeping models hardware-agnostic.

## UMA (Unified Memory Architecture)

On **UMA** platforms (Apple Silicon, NVIDIA Grace), CPU and GPU share physical memory, so GPU backends wrap CPU allocations zero-copy instead of copying weights over PCIe into discrete VRAM.

```mermaid
flowchart TD
    classDef setup     fill:#e2e5e8,stroke:#5f7480,color:#25333a
    classDef sync      fill:#d0dac9,stroke:#7d9b6a,color:#2f3f26
    classDef migration fill:#f9f3ea,stroke:#c4823a,color:#4a3116
    classDef success   fill:#a9ba9e,stroke:#5f7f4c,color:#1e2b18
    classDef danger    fill:#e8c3c3,stroke:#c05c5c,color:#4a1c1c
    classDef optional  fill:#d2bcb6,stroke:#a97f75,color:#3d2520

    subgraph Discrete["Discrete GPU (NVIDIA RTX, AMD RX)"]
        direction LR
        SysRAM["System RAM\n(weights loaded here)"]:::setup
        PCIe["PCIe Bus\n~64 GB/s"]:::danger
        VRAM["VRAM\n(GPU-only memory)"]:::migration
        dGPU["GPU Compute"]:::success

        SysRAM -->|"cudaMemcpy\n(explicit copy)"| PCIe --> VRAM --> dGPU
    end

    subgraph UMA["UMA (Apple Silicon, NVIDIA Grace)"]
        direction LR
        SharedMem["Shared Physical Memory\n(weights live here once)"]:::setup
        uGPU["GPU Compute"]:::success
        uCPU["CPU Compute"]:::success

        SharedMem -->|"zero-copy pointer\nnewBufferWithBytesNoCopy"| uGPU
        SharedMem -->|"normal pointer"| uCPU
    end
```

- **Metal**: `newBufferWithBytesNoCopy` wraps mmap'd weights directly
- **CUDA**: `cudaMallocManaged` for transparent access
- **Vulkan**: `HOST_VISIBLE | HOST_COHERENT | DEVICE_LOCAL` memory type

All GPU backends use **deferred dispatch**, encoding ops into **command buffers** without blocking; models call `be.sync()` only before CPU reads of GPU outputs.

### sdpaWithStats

Extended SDPA returning per-head softmax stats (`head_max`, `head_sum`) for split-attention:

```text
sdpaWithStats(q, keys, values, k_new, v_new, output,
              head_max, head_sum,  # per-head max and sum(exp)
              nh, nkv, hd, seq_len, scale, kv_type_k, kv_type_v)
```

**Implementation:** [`src/backend/backend.zig`](../../src/backend/backend.zig) (`Backend.sdpaWithStats`)

Used when KV spans GPU and CPU tiers to merge partial outputs via online softmax. `sdpaWithStats` wraps native SDPA on every backend with no CPU delegation.

### sdpaPaged

Handles non-contiguous KV blocks via `PagedKvView` (logical-to-physical block table):

```text
sdpaPaged(q, kv_view, k_new, v_new, output, nh, nkv, hd, scale, kv_type_k, kv_type_v)
```

**Implementation:** [`src/backend/backend.zig`](../../src/backend/backend.zig) (`Backend.sdpaPaged`)

Replaces flat `keys[t * kvd]` indexing with `block_table[t / block_size]` → physical block → `keys[pos_in_block * kvd]` over on-demand blocks (256 tokens per block in Agave models; `block_size` is a `PagedKvView` parameter, not a constant), scaling memory with sequence length rather than max context. Implemented natively on all six backends (CPU thread-pool across query heads; GPU compute shaders on Metal, CUDA, Vulkan, ROCm, WebGPU) with no CPU fallback.

```mermaid
flowchart TD
    classDef setup     fill:#e2e5e8,stroke:#5f7480,color:#25333a
    classDef sync      fill:#d0dac9,stroke:#7d9b6a,color:#2f3f26
    classDef migration fill:#f9f3ea,stroke:#c4823a,color:#4a3116
    classDef success   fill:#a9ba9e,stroke:#5f7f4c,color:#1e2b18
    classDef danger    fill:#e8c3c3,stroke:#c05c5c,color:#4a1c1c
    classDef optional  fill:#d2bcb6,stroke:#a97f75,color:#3d2520

    Token["Logical token position t"]:::setup
    BlockIdx["Block table index\nblock_table[t / block_size]"]:::migration
    PhysBlock["Physical block ID\n(256-token block, on-demand alloc)"]:::migration
    KVSlot["KV slot within block\nkeys[pos_in_block * kvd]"]:::migration
    SDPA["SDPA kernel\nattention output"]:::success

    Token -->|"t / block_size"| BlockIdx
    BlockIdx -->|"dereference"| PhysBlock
    PhysBlock -->|"t % block_size"| KVSlot

    subgraph BlockTable["PagedKvView, block table indirection"]
        direction LR
        BT0["block_table[0] = phys#4"]:::setup
        BT1["block_table[1] = phys#11"]:::setup
        BT2["block_table[2] = phys#2"]:::setup
        BT3["block_table[3] = phys#7"]:::setup
    end

    subgraph PhysPool["Physical KV pool (non-contiguous blocks)"]
        direction LR
        P2["Block #2\ntokens 512-767"]:::sync
        P4["Block #4\ntokens 0-255"]:::sync
        P7["Block #7\ntokens 768-1023"]:::sync
        P11["Block #11\ntokens 256-511"]:::sync
    end

    BlockIdx --> BlockTable
    BlockTable -->|"physical block ID"| PhysPool
    PhysPool --> KVSlot

    KVSlot -->|"all heads in parallel\n(thread pool)"| SDPA
```

## Batched Prefill Dispatch

Prefill dispatches **batched** ops: GEMM (instead of GEMV), batched RMSNorm, batched RoPE, and fused causal SDPA:

```mermaid
flowchart TD
    classDef setup     fill:#e2e5e8,stroke:#5f7480,color:#25333a
    classDef sync      fill:#d0dac9,stroke:#7d9b6a,color:#2f3f26
    classDef migration fill:#f9f3ea,stroke:#c4823a,color:#4a3116
    classDef success   fill:#a9ba9e,stroke:#5f7f4c,color:#1e2b18
    classDef danger    fill:#e8c3c3,stroke:#c05c5c,color:#4a1c1c
    classDef optional  fill:#d2bcb6,stroke:#a97f75,color:#3d2520

    Tokens["Input tokens\n[seq_len, hidden_dim]"]:::setup
    NextLayer["Layer N+1 ..."]:::success

    subgraph Attention["Attention block"]
        direction TB
        RN1["rmsNormBatched\nnormalize hidden states"]:::sync
        QKV["GEMM(Q, K, V)\none-shot projection\n[seq_len, head_dim * n_heads]"]:::sync
        RN2["rmsNormMulti\nnorm Q and K (Gemma3-style)"]:::sync
        RoPE["ropeBatched\nrotary position embeddings"]:::sync
        SDPA["sdpaPrefill (FA2)\ncausal self-attention\ndual-source K/V from GEMM"]:::sync
        ProjO["GEMM(O)\noutput projection\n[seq_len, hidden_dim]"]:::sync
        Add1["residual add"]:::migration

        RN1 --> QKV --> RN2 --> RoPE --> SDPA --> ProjO --> Add1
    end

    subgraph FFN["Feed-forward block"]
        direction TB
        RN3["rmsNormBatched\nnormalize after attention"]:::sync
        GateUp["GEMM(gate, up)\ndual projection\n[seq_len, ffn_dim]"]:::sync
        Gelu["GELU activation\n(in-register for megakernel)"]:::sync
        Mul["element-wise multiply\ngate * up"]:::sync
        Down["GEMM(down)\nproject back to hidden\n[seq_len, hidden_dim]"]:::sync
        Add2["residual add"]:::migration

        RN3 --> GateUp --> Gelu --> Mul --> Down --> Add2
    end

    Tokens --> Attention
    Attention --> FFN
    FFN -->|"next layer"| NextLayer
```

**Metal**: Native GPU kernels for all batched ops. GEMM assigns one threadgroup per output row to reuse weights across tokens. `sdpa_prefill_fa2` reads cached K/V and fresh GEMM K/V (dual-source), then `copy_f32` populates the cache, all in one command buffer with zero CPU-GPU flush.

**CUDA**: Native PTX GEMM (Q8_0), batched RMSNorm, batched RoPE, and f32 sdpa_prefill. Turbo KV runs sequential single-token GPU sdpa calls.

**CPU**: Thread-pool GEMV-based GEMM and parallel-head SDPA with bulk KV append. On macOS, F32 GEMV/GEMM call Accelerate.framework (`cblas_sgemm`) on AMX for ~4x speedup over NEON SIMD.

## Backend-Specific Notes

**Metal** (`metal.zig`): MSL shaders with **threadgroup** (threads sharing fast on-chip memory) `simd_sum` reduction; buffer caching eliminates ~800 ObjC alloc/release calls/token. [FlashAttention-2 (Dao, 2023)](https://arxiv.org/abs/2307.08691) with block_size=16 (fits 32KB threadgroup memory). Prefill: native GEMM (f32/Q8_0/Q4_0), batched RoPE, dual-source FA2, zero per-layer flush. **Megakernel**: 120 pipelines (13 fused FFN, 1 DS4, 4 true megakernels with atomic grid sync). Sparse V threshold in SDPA.

**CUDA** (`cuda.zig`): Zig-to-PTX kernels via `nvptx64-cuda` (no CUDA C++); Driver API loaded via `dlopen`. Deferred execution with activation caching for zero-sync SDPA. Prefill: native GEMM (Q8_0), batched RMSNorm/RoPE. **Megakernel**: 63 kernels (5 fused FFN: SiLU × Q8_0/Q4_K/Q5_K/Q6_K and GELU × Q8_0; 3 true megakernels). Sparse V threshold in SDPA.

**WebGPU** (`webgpu.zig`): 47 WGSL shaders (all core ops and quantized GEMV formats) via `dlopen`-loaded wgpu-native C API, enabled by default. **Lazy readback cache**: activations stay on GPU (`cacheGpuResult` records outputs in `buf_cache`, `getOrUpload` hits them), downloading only on `sync()` and cutting ~200 CPU↔GPU round-trips/token. Params and evicted buffers defer destruction to `sync()` while command buffers may reference them.

**Browser / WASM** (`wasm_entry.zig`): Exports `agave_init`, `agave_generate`, `agave_get_output`, `agave_last_error`, `agave_free`, `agave_alloc`, and `agave_dealloc` for JS (`AgaveEngine` / `AgaveError` in `web/agave.ts`). JS passes model bytes (no file I/O); `agave_free` owns the buffer. CPU backend only (no GPU in wasm32 freestanding). Full forward-pass inference is blocked by a Zig wasm32 codegen bug (first hit on 0.16 + LLVM 21; untested on 0.17 + LLVM 22); init, GGUF parsing, and tokenization work.

**Vulkan** (`vulkan.zig`): Pre-compiled SPIR-V shaders with subgroup reductions and fused single-dispatch norm/softmax across all vendors, including Apple (via KosmicKrisp through `libvulkan.1.dylib`, not MoltenVK directly). `sdpa_turbo` (TurboQuant KV) needs `GroupNonUniform` subgroup ops and is skipped on drivers lacking it (e.g., lavapipe/KosmicKrisp). **Disk-backed VkPipelineCache** at `<cache>/agave/vk_pipeline_cache.bin` (`$XDG_CACHE_HOME`, else `~/Library/Caches` on macOS, `~/.cache` elsewhere; 1.2 MB for 49 shaders) speeds re-init where honoured. No megakernel support.

**ROCm** (`rocm.zig`): Dynamically loaded HIP Runtime API, Zig-compiled AMDGCN kernels via `amdgcn-amdhsa`, same deferred execution as CUDA. **Megakernel**: 49 kernels (1 true megakernel, Qwen Q8). Sparse V threshold in SDPA.

---

## Distributed Inference

Full walkthrough in [Chapter 22: Distributed Inference](22-distributed-inference.md) and [Parallelism docs](../PARALLELISM.md); here is how transport layers over the single-device dispatcher.

All GPU backends support distributed inference via `src/parallel/transport.zig` over **TCP** (cross-node), **POSIX shm** (same-node zero-copy), or `dlopen`-loaded **NCCL** (RoCE RDMA). Modes: tensor (`--tp 2`, splits weights), pipeline (`--pp 2`, splits layers), hybrid TP+PP, and disaggregated prefill/decode (`--disagg`), with `--device N` selection.

NCCL requires `cuDevicePrimaryCtxRetain` (not `cuCtxCreate`) because it shares the CUDA primary context and corrupts a separate driver API context. `allReduceAdd` passes cached GPU pointers directly to NCCL when device data is dirty, or uploads host-written data to a device staging buffer when GPU data is stale.

```mermaid
flowchart TD
    classDef setup     fill:#e2e5e8,stroke:#5f7480,color:#25333a
    classDef sync      fill:#d0dac9,stroke:#7d9b6a,color:#2f3f26
    classDef migration fill:#f9f3ea,stroke:#c4823a,color:#4a3116
    classDef success   fill:#a9ba9e,stroke:#5f7f4c,color:#1e2b18
    classDef danger    fill:#e8c3c3,stroke:#c05c5c,color:#4a1c1c
    classDef optional  fill:#d2bcb6,stroke:#a97f75,color:#3d2520

    subgraph Transports["Transport Layer (transport.zig)"]
        direction LR
        TCP["TCP\ncross-node\n(any network)"]:::setup
        SHM["POSIX shm\nsame-node\nzero-copy"]:::setup
        NCCL["NCCL\nRoCE RDMA\nGPU-optimized"]:::optional
    end

    subgraph Modes["Parallelism Modes"]
        direction TB

        subgraph TP["Tensor Parallelism (--tp N)"]
            TP0["GPU 0\nweight shard 0\nallReduceAdd after each layer"]:::sync
            TP1["GPU 1\nweight shard 1\nallReduceAdd after each layer"]:::sync
            TP0 <-->|"allReduce\n(shm or NCCL)"| TP1
        end

        subgraph PP["Pipeline Parallelism (--pp N)"]
            PP0["GPU 0\nlayers 0..L/2\nprefill + decode"]:::sync
            PP1["GPU 1\nlayers L/2..L\nprefill + decode"]:::sync
            PP0 -->|"activation\ntransfer"| PP1
        end

        subgraph Hybrid["Hybrid TP+PP"]
            H0["GPU 0\nlayer shard A"]:::sync
            H1["GPU 1\nlayer shard A"]:::sync
            H2["GPU 2\nlayer shard B"]:::sync
            H3["GPU 3\nlayer shard B"]:::sync
            H0 <-->|"TP allReduce"| H1
            H2 <-->|"TP allReduce"| H3
            H1 -->|"PP activation"| H2
        end

        subgraph Disagg["Disaggregated (--disagg)"]
            PNode["Prefill node\nfull context ingestion"]:::setup
            DNode["Decode node\ntoken-by-token generation"]:::success
            PNode -->|"KV cache transfer\n(TCP or NCCL)"| DNode
        end
    end

    Transports --> Modes
```

---

## Gotchas

**Never import backend implementations directly**: Import `@import("backend/backend.zig")`, never `@import("backend/cuda.zig")`; keep backend types (`CUcontext`, `MTLDevice`) private to their backend file.

**Missing `be.sync()` before CPU reads**: GPU ops are async, so call `be.sync()` before CPU reads (e.g., logits argmax; no-op on CPU backend). On UMA, shared pointers silently return stale data instead of crashing.

**Metal threadgroup memory limit**: Keep `q_local + kv_block + out_acc + scores + shared` under 32KB; pipeline creation fails silently without error logging in `makePipeline`.

**WebGPU buffer cache generation**: Each `sync()` increments `upload_generation`, invalidating cached activation buffers. Weight buffer objects survive across sync() cycles, but their data re-uploads from CPU on the next access after each sync() (known overhead for stable data).

**In the code:** [src/backend/backend.zig](../../src/backend/backend.zig) (dispatcher), [src/backend/](../../src/backend/) (cpu, metal, cuda, vulkan, rocm implementations), [src/backend/kernels/](../../src/backend/kernels/) (GPU kernel sources)

**Next:** [Chapter 9: CPU SIMD Optimization →](09-cpu-simd-optimization.md) | **Back:** [Chapter 7: Sampling ←](07-sampling.md) | **Product docs:** [Architecture](../ARCHITECTURE.md) · [Models](../MODELS.md)

---

## Glossary

- **AMX (Apple Matrix coprocessor)**: Matrix multiplication hardware on Apple Silicon via Accelerate.framework.
- **backend**: Abstraction routing compute ops to CPU, Metal, CUDA, Vulkan, ROCm, or WebGPU.
- **command buffer**: Queue of GPU operations submitted together.
- **compute API**: Vendor programming interface for device dispatch (Metal, CUDA, Vulkan).
- **CUDA (Compute Unified Device Architecture)**: NVIDIA's GPU compute platform.
- **deferred dispatch**: Encoding GPU ops into command buffers without blocking until commit.
- **disaggregated inference**: Splitting prefill and decode onto separate nodes.
- **dispatcher pattern**: Compile-time Zig tagged-union dispatch (`inline else`) with zero runtime overhead.
- **dlopen**: POSIX runtime shared-library loader avoiding compile-time vendor SDK dependencies.
- **GLSL (OpenGL Shading Language)**: Vulkan compute shader language compiled to SPIR-V.
- **HIP (Heterogeneous-compute Interface for Portability)**: AMD's CUDA-compatible GPU compute API.
- **HSACO (HSA Code Object)**: Compiled binary format for AMD GPU kernels.
- **IR (Intermediate Representation)**: Compiled bytecode (PTX, SPIR-V, Metal IR) translated by the GPU driver at runtime.
- **kernel fusion**: Merging sequential ops into one kernel to eliminate intermediate memory traffic.
- **mmap (memory-mapped I/O)**: Mapping a file into virtual memory for OS-managed paging without read calls.
- **MSL (Metal Shading Language)**: Apple's GPU compute shader language.
- **NCCL (NVIDIA Collective Communications Library)**: Multi-GPU collectives (all-reduce, broadcast) over PCIe or network.
- **PCIe (Peripheral Component Interconnect Express)**: Bus linking discrete GPUs to the CPU.
- **pipeline parallelism**: Splitting transformer layers across GPUs with sequential activation transfer.
- **PTX (Parallel Thread Execution)**: NVIDIA intermediate assembly JIT-compiled to native GPU code.
- **RDMA (Remote Direct Memory Access)**: Hardware network transfer bypassing CPU and OS for low-latency GPU comms.
- **RoCE (RDMA over Converged Ethernet)**: RDMA over standard Ethernet.
- **ROCm (Radeon Open Compute)**: AMD's open GPU compute platform.
- **SPIR-V (Standard Portable Intermediate Representation)**: Vulkan binary shader format.
- **tensor parallelism**: Splitting weight shards across GPUs and combining partial results via all-reduce.
- **WGSL (WebGPU Shading Language)**: WebGPU compute shader language.
