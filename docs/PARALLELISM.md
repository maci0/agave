# Agave: Distributed Inference

**Status**: PP implemented; TP FFN/expert-parallel all-reduce implemented for 2-rank pairs (`--tp 2`, `--pp 2`). Hybrid TP+PP does not launch (TP transport is skipped when `--pp > 1`). RCCL is declared, not implemented.  
**Last verified**: 2026-09-27 (transport kinds, CLI flags, shm names and sizes, sharding entry points, and the key-file table checked against source; the benchmark table is the run recorded on it).  
**Scope**: Tensor Parallelism (TP), Pipeline Parallelism (PP), Hybrid TP+PP, Disaggregated Prefill/Decode  
**Transports**: TCP, POSIX Shared Memory, NCCL (RoCE RDMA), RCCL (declared, not implemented)  
**Backends**: All GPU backends (Metal, CUDA, Vulkan, ROCm, WebGPU) + CPU

**Tutorial:** [Distributed Inference](tutorial/22-distributed-inference.md)

---

## Quick Start

```bash
# Same-node TP (auto-selects POSIX shm)
agave model.gguf --tp 2 --rank 0 --peers localhost "prompt"    # terminal 1
agave model.gguf --tp 2 --rank 1 --peers localhost "prompt"    # terminal 2

# Cross-node PP over TCP
agave model.gguf --pp 2 --rank 0 --peers 10.0.1.2 "prompt"    # node A
agave model.gguf --pp 2 --rank 1 --peers 10.0.1.1 "prompt"    # node B

# Cross-node TP over NCCL RoCE RDMA (CUDA)
agave model.gguf --backend cuda --tp 2 --rank 0 --peers 10.0.1.2 --transport nccl "prompt"
agave model.gguf --backend cuda --tp 2 --rank 1 --peers 10.0.1.1 --transport nccl "prompt"

# DeepSeek V4 Flash 0731: PP (layer split) + DSpark, or expert-parallel TP + DSpark
agave ds4-flash.gguf --backend cuda --pp 2 --rank 0 --peers 10.0.1.2 --transport nccl --spec-mode dspark "prompt"
agave ds4-flash.gguf --backend cuda --tp 2 --rank 0 --peers 10.0.1.2 --transport nccl --spec-mode dspark "prompt"

# Quick two-node TP smoke test (rank 1 first, then rank 0):
#   Node A: scripts/test-tp-nccl.sh 0 10.0.1.2 ~/DeepSeek-V4-Flash-0731-MLX-Q4/
#   Node B: scripts/test-tp-nccl.sh 1 10.0.1.1 ~/DeepSeek-V4-Flash-0731-MLX-Q4/

# Hybrid TP+PP needs 4 ranks (2 TP groups × 2 PP stages). Transport is a 2-rank
# pair, so this does not launch today; use --tp 2 or --pp 2, not both.

# Disaggregated prefill/decode
agave model.gguf --disagg --rank 0 --peers 10.0.1.2 "prompt"  # prefill node
agave model.gguf --disagg --rank 1 --peers 10.0.1.1 "prompt"  # decode node

# GPU selection
agave model.gguf --list-devices            # enumerate GPUs
agave model.gguf --backend vulkan --device 1   # select GPU by index
```

---

## Architecture

### Transport Layer

All distributed communication goes through `src/parallel/transport.zig`. Four transport backends:

| Transport | Mechanism | Best For | Bandwidth |
| :--- | :--- | :--- | :--- |
| **TCP** | BSD sockets, full send/recv loops | Cross-node, no RDMA | ~10 Gbps |
| **POSIX shm** | `shm_open` + `mmap`, atomic spin-wait | Same-node, zero-copy | Memory bandwidth |
| **NCCL** | `dlopen("libnccl.so.2")`, GPU-direct | CUDA multi-GPU, RoCE RDMA | Up to 400 Gbps |
| **RCCL** (declared only) | AMD's NCCL equivalent | ROCm multi-GPU | n/a |

RCCL (`rccl`) is declared in `TransportKind`; `--transport rccl` resolves to it and the CLI rejects it as not implemented (like `rdma`/`udp`/`grpc`). `Transport.init` returns `error.NotImplemented` for any kind other than tcp, shm, and nccl (`src/parallel/transport.zig:235`). The row above records the intended mechanism, not a shipped transport. An implementation would mirror NCCL's API and `dlopen("librccl.so")`.

Auto-selection (`--transport auto`): same-node peers (`localhost`/`127.0.0.1`) → shm, otherwise → tcp.

### Transport API

```
Transport.init(allocator, kind, rank, world_size)
Transport.allReduceAdd(buf, n)    , TP: sum partial results across ranks
Transport.sendBuf(buf, n)         , PP: send activation to next stage
Transport.recvBuf(buf, n)         , PP: receive activation from previous stage
```

All three operations dispatch to the active transport (TCP, shm, or NCCL) internally.

### NCCL Integration

NCCL is loaded at runtime via `std.DynLib`, no compile-time linking, no vendored C code. Function pointers resolved: `ncclGetUniqueId`, `ncclCommInitRank`, `ncclAllReduce`, `ncclSend`, `ncclRecv`, `ncclGroupStart`, `ncclGroupEnd`, `ncclCommDestroy`.

**Initialization sequence:**
1. TCP connection established between ranks (standard `connect`/`accept`)
2. Rank 0 calls `ncclGetUniqueId`, sends 128-byte ID over TCP to rank 1
3. Both ranks call `ncclCommInitRank`, **deferred** to the first NCCL operation (`allReduceAdd`, `sendBuf`, or `recvBuf`) (after CUDA kernels have initialized the primary context)
4. After `ncclCommInitRank`, restore CUDA context via `cuCtxSetCurrent` (NCCL may change active context)

**Critical requirement**: CUDA backend must use `cuDevicePrimaryCtxRetain` (not `cuCtxCreate`). NCCL's runtime API uses the primary context; a separate driver API context causes context corruption and wrong results.

**Device pointer optimization**: When the CUDA activation cache has data dirty on GPU (written by a kernel, not yet downloaded), `allReduceAdd` passes the device pointer directly to NCCL, no host↔device copy. When data is stale (CPU fallback wrote to host), uploads to a device staging buffer first, then calls `ncclAllReduce`, then downloads result.

### POSIX Shared Memory

Two shared memory regions per rank pair:
- Rank 0 creates `/agave_0to1` (send), opens `/agave_1to0` (recv)
- Rank 1 creates `/agave_1to0` (send), opens `/agave_0to1` (recv)

Each region: 16 MB data + 64-byte header (`ShmHeader` with atomic `ready` flag + `size`). Spin-wait with `std.atomic.spinLoopHint()` for synchronization. Zero-copy: data written directly to shared mapping, read directly from peer's mapping.

`shm_open` allocates out of the platform's POSIX shared-memory filesystem,
`/dev/shm`, so that filesystem must hold `16 MiB x 2 x (world_size - 1)`: 32 MB
for TP=2, 64 MB for TP=4. Docker mounts `/dev/shm` at 64 MB by default and
`--read-only` does not raise it, so a containerized TP=4 run runs that
filesystem out and `shm_open` returns `ENOSPC`. Size it explicitly:

```yaml
services:
  agave:
    tmpfs:
      - /dev/shm:size=512m   # docker-compose.yml ships this
```

Outside a container, `/dev/shm` is sized by the initramfs (`--shm-size=` on
systemd's `tmpfs.mount`) and defaults to half of RAM, which is ample.

---

## Tensor Parallelism (TP)

### Weight Sharding

Follows the Megatron-LM pattern, 2 all-reduces per transformer layer:

**Attention block:**
- Q, K, V projections → **column-parallel** (each rank gets `n_heads/tp_degree` heads)
- Output projection (W_o) → **row-parallel** (each rank holds rows, results summed)
- One `allReduceAdd` after W_o

**FFN block (SwiGLU/GELU):**
- W_gate, W_up → **column-parallel** (each rank gets `n_ff/tp_degree` columns)
- W_down → **row-parallel**
- One `allReduceAdd` after W_down

**Implementation in model code** (e.g., `src/models/qwen35.zig`):
- `shardColumnWeight(tensor, n_rows, k)`: returns pointer offset for this rank's column shard
- `shardRowWeight(tensor, n, k_total, shard_buf)`: copies this rank's row shard into contiguous buffer, calls `be.invalidateWeight()` to evict stale GPU cache entry

TP degree must divide both `n_heads` and `n_kv_heads` for dense FFN sharding. Embedding table is replicated. Final logits computed on each rank independently.

**DeepSeek V4 Flash 0731** (`src/models/deepseek4.zig`) does not shard MLA heads. `--tp 2` is **expert parallel**: routed expert `eid` runs on rank `eid % tp_degree`. Shared experts run on every rank. After the weighted expert sum, `Transport.allReduceAdd` combines routed contributions; the duplicated shared-expert term is subtracted locally. Attention and hyper-connection mixing stay replicated. Requires `--peers` (or UDP discovery) so `tp_transport` is set; without a transport the rank still runs every expert.

### DSpark on a pair

`--spec-mode dspark` runs on every rank. Each `forward()` is a TP all-reduce or a PP round-trip, so both ranks stay in lockstep. Rank 0 prints tokens; rank 1 stays silent. Use the same prompt, `--spec-mode`, and `--spec-tokens` on both processes.

---

### Norms

RMS norm operates on the full hidden state. Current implementation: each rank computes norm on its local shard. This works because norm is applied **before** the sharded GEMV, when the hidden state is still full (after the previous layer's all-reduce).

---

## Pipeline Parallelism (PP)

Layers split into `pp_degree` contiguous stages. Stage assignment: `layer * pp_degree / n_layers`.

**Stage 0** (first): embedding lookup + first `n_layers/pp` layers  
**Stage N-1** (last): remaining layers + lm_head + argmax

**Activation transfer**: hidden state vector (`n_embd × f32` = 4-32 KB) sent via `sendBuf`/`recvBuf` between stages. Tiny relative to interconnect bandwidth. DeepSeek V4 sends the 4-stream hyper-connection state (`4 × n_embd`) instead of `hidden`/`hidden2`.

**Decode loop:**
- Stage 0: forward through its layers → `sendBuf(hidden)` to stage 1 → `recvBuf(token)` from stage 1
- Stage 1: `recvBuf(hidden)` from stage 0 → forward through its layers → argmax → `sendBuf(token)` to stage 0

**Bubble**: During single-token decode, pipeline utilization is `1/pp_degree`. The primary benefit of PP is fitting larger models in memory, not throughput improvement.

**Setup is fatal on failure**: if the peer transport cannot be brought up, or no `--peers` was given and UDP discovery found no peer, the rank logs the reason and exits non-zero. It does not fall back to running every layer locally, which would silently duplicate the whole model on each rank. A bind failure names the port and errno (`could not bind the rank 0 listener to port N: ADDRINUSE`); most often the port is already taken by the peer rank's own discovery socket.

---

## Disaggregated Prefill/Decode

`--disagg` mode splits the workload:
- **Rank 0 (prefill node)**: processes the prompt, builds KV cache, sends KV blocks to rank 1
- **Rank 1 (decode node)**: receives KV cache, runs autoregressive decode

KV cache transfer: sends metadata (n_blocks, block_size, n_layers) followed by per-block key/value f32 data via `sendBuf`/`recvBuf`.

---

## Benchmarks

Tested on dual NVIDIA GB10 (Blackwell sm_121) nodes with 4× ConnectX NICs each, RoCE RDMA.

| Model | Config | Transport | tok/s | vs Single GPU |
| :--- | :--- | :--- | :--- | :--- |
| Qwen3.5 0.8B Q8_0 | Single | n/a | 9.2 | 100% |
| Qwen3.5 0.8B Q8_0 | PP=2 | NCCL RoCE | **40.2** | 112% |
| Qwen3.5 0.8B Q8_0 | TP=2 | NCCL RoCE | 5.1 | 56% |
| Qwen3.5 9B Q4_K_M | Single | n/a | 2.2 | 100% |
| Qwen3.5 9B Q4_K_M | PP=2 | NCCL RoCE | 2.2 | 100% |
| Qwen3.5 9B Q4_K_M | TP=2 | NCCL RoCE | 1.7 | 77% |

PP=2 with NCCL RoCE RDMA achieves superlinear throughput on the 0.8B model (40.2 tok/s vs 9.2 single-GPU) due to doubled memory bandwidth. TP=2 has higher overhead due to 2 all-reduces per layer.

---

## UDP Peer Discovery

Automatic peer discovery via UDP broadcast on LAN. Rank 0 broadcasts a beacon and other ranks respond with join messages. Discovery reuses the parallel group's TCP data-port base: rank 0 binds UDP `port` and broadcasts to UDP `port + 1`, where the workers bind, so tensor parallelism uses UDP 49454/49455 and pipeline parallelism UDP 49455/49456. Eliminates manual `--peers` configuration for same-subnet deployments.

```bash
# Rank 0 broadcasts, rank 1 auto-discovers
agave model.gguf --tp 2 --rank 0 "prompt"     # broadcasts beacon
agave model.gguf --tp 2 --rank 1 "prompt"     # discovers rank 0
```

Implemented in `src/parallel/peer_discovery.zig`.

---

## CLI Reference

| Flag | Description |
| :--- | :--- |
| `--tp N` | Tensor parallelism degree (split weights across N ranks) |
| `--pp N` | Pipeline parallelism degree (split layers across N stages) |
| `--rank N` | This node's rank (0-indexed) |
| `--peers HOST[:PORT]` | Peer address for distributed inference |
| `--transport TYPE` | Transport: `auto`, `tcp`, `shm`, `nccl` |
| `--disagg` | Disaggregated prefill/decode mode |
| `--list-devices` | Show available GPUs |
| `--device N` | Select GPU by index |

`--transport auto` selects shm for localhost peers, tcp otherwise. NCCL must be explicitly requested.

---

## Key Files

| File | Purpose |
| :--- | :--- |
| `src/parallel/transport.zig` | Transport layer: TCP, shm, NCCL |
| `src/models/tp.zig` | CPU multi-rank coordinator (builds one sharded `ModelStorage` per rank, executes rank 0 only; all-reduce not implemented, no model imports it. Live sharding lives in the model files, e.g. `qwen35.zig` `shardColumnWeight`/`shardRowWeight`) |
| `src/parallel/peer_discovery.zig` | UDP peer discovery (LAN broadcast/join) |
| `src/main.zig` | CLI parsing, transport setup, NCCL wiring |
| `src/models/qwen35.zig` | TP/PP model integration (sharding, all-reduce, send/recv) |
| `src/models/deepseek4.zig` | DS4 PP (HC state send/recv) and expert-parallel TP (`allReduceAdd`) |
| `src/backend/cuda.zig` | CUDA primary context, device pointer lookup for NCCL |
| `src/backend/backend.zig` | Backend dispatcher with `invalidateWeight()`, `getDevicePtr()` |
| `src/devices/discovery.zig` | GPU device enumeration (`--list-devices`) |

---

## Known Limitations

- **TP degree**: must divide `n_heads` and `n_kv_heads`
- **NCCL**: requires `libnccl.so.2` at runtime (not bundled)
- **RCCL**: declared in `TransportKind` but not yet implemented, ROCm multi-GPU requires future work
- **NCCL primary context**: CUDA must use `cuDevicePrimaryCtxRetain`, `cuCtxCreate` will cause context corruption after `ncclCommInitRank`
- **K-quant CPU fallback on UMA**: Q4_K/Q5_K/Q6_K delegate to CPU on GB10 sm_121 (PTX register spilling). CPU allReduceAdd uploads to device staging buffer for NCCL
- **PP bubble**: single-token decode has `1/pp_degree` utilization; only worthwhile for fitting larger models
- **2 ranks only**: current transport supports rank 0 ↔ rank 1 pair. Multi-rank ring/tree not yet implemented
- **DSpark + TP/PP**: `--spec-mode dspark` on a 2-rank pair is lockstep (`forward()` per verify). `--temperature` is ignored (greedy) so draft tokens cannot desync the pair. Tree verify (`forwardTree`) does not transfer HC activations.
- **Attention TP**: MLA/KV stay full-replica. DS4 `--tp 2` shards routed experts only.

---

## Future Work

- Multi-rank ring all-reduce (>2 GPUs)
- Hybrid TP+PP (4 ranks: 2 TP groups × 2 PP stages)
- Attention TP with per-rank KV caches
- Quantized communication (bf16/fp8 all-reduce)
- KV cache sharing over RDMA for disaggregated serving
- RCCL implementation for ROCm multi-GPU (transport kind declared, needs runtime integration)
