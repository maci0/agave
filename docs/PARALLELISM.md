# Agave: Distributed Inference

**Status**: PP and 2-rank TP FFN/expert-parallel all-reduce implemented (`--tp 2`, `--pp 2`). Hybrid TP+PP does not launch (TP transport skipped when `--pp > 1`).  
**Last verified**: 2026-09-27 (transports, CLI flags, shm names/sizes, sharding entry points, and key files checked against source; benchmarks from the recorded run).  
**Scope**: Tensor Parallelism (TP), Pipeline Parallelism (PP), Hybrid TP+PP, Disaggregated Prefill/Decode  
**Transports**: TCP, POSIX Shared Memory, NCCL (RoCE RDMA); RCCL declared, not implemented  
**Backends**: CPU, Metal, CUDA, Vulkan, ROCm, WebGPU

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

All distributed communication routes through `src/parallel/transport.zig`:

| Transport | Mechanism | Best For | Bandwidth |
| :--- | :--- | :--- | :--- |
| **TCP** | BSD sockets, full send/recv loops | Cross-node, no RDMA | ~10 Gbps |
| **POSIX shm** | `shm_open` + `mmap`, atomic spin-wait | Same-node, zero-copy | Memory bandwidth |
| **NCCL** | `dlopen("libnccl.so.2")`, GPU-direct | CUDA multi-GPU, RoCE RDMA | Up to 400 Gbps |

No RCCL transport exists: `TransportKind` has only `tcp`, `shm`, and `nccl`, and `--transport rccl` is rejected as unknown (an implementation would mirror NCCL via `dlopen("librccl.so")`). `--transport auto` selects shm for `localhost`/`127.0.0.1`, tcp otherwise.

### Transport API

```
Transport.init(allocator, kind, rank, world_size)
Transport.allReduceAdd(buf, n)    , TP: sum partial results across ranks
Transport.sendBuf(buf, n)         , PP: send activation to next stage
Transport.recvBuf(buf, n)         , PP: receive activation from previous stage
```

Dispatches internally to TCP, shm, or NCCL.

### NCCL Integration

Loaded at runtime via `std.DynLib` (no compile-time linking or vendored C). Resolved symbols: `ncclGetUniqueId`, `ncclCommInitRank`, `ncclAllReduce`, `ncclSend`, `ncclRecv`, `ncclGroupStart`, `ncclGroupEnd`, `ncclCommDestroy`.

**Init sequence:**
1. Establish TCP connection (`connect`/`accept`).
2. Rank 0 calls `ncclGetUniqueId` and sends the 128-byte ID to rank 1 over TCP.
3. Both ranks call `ncclCommInitRank`, **deferred** until the first NCCL op (`allReduceAdd`, `sendBuf`, or `recvBuf`) so CUDA kernels initialize the primary context first.
4. Restore CUDA context via `cuCtxSetCurrent` (NCCL may switch active context).

**Critical requirement**: CUDA must use `cuDevicePrimaryCtxRetain` (not `cuCtxCreate`); NCCL uses the primary context, and a separate driver API context causes corruption and wrong results.

**Device pointer optimization**: when the CUDA activation cache is dirty on GPU, `allReduceAdd` passes the device pointer directly to NCCL (no host↔device copy). When stale (CPU fallback wrote host memory), it uploads to a device staging buffer, calls `ncclAllReduce`, and downloads the result.

### POSIX Shared Memory

Two regions per rank pair:
- Rank 0 creates `/agave_0to1` (send), opens `/agave_1to0` (recv)
- Rank 1 creates `/agave_1to0` (send), opens `/agave_0to1` (recv)

Each region holds 16 MB data + 64-byte header (`ShmHeader`: atomic `ready` flag + `size`), synced via spin-wait (`std.atomic.spinLoopHint()`) with zero-copy reads/writes.

`shm_open` allocates from `/dev/shm`, requiring `16 MiB x 2 x (world_size - 1)` (32 MB for TP=2, 64 MB for TP=4). Docker defaults `/dev/shm` to 64 MB (`--read-only` does not raise it), causing `ENOSPC` at TP=4; size it explicitly:

```yaml
services:
  agave:
    tmpfs:
      - /dev/shm:size=512m   # docker-compose.yml ships this
```

Outside containers, `/dev/shm` defaults to half of RAM (`--shm-size=` on systemd `tmpfs.mount`).

---

## Tensor Parallelism (TP)

### Weight Sharding

Megatron-LM pattern (2 all-reduces per transformer layer):
- **Attention**: Q/K/V column-parallel (`n_heads/tp_degree` heads/rank); W_o row-parallel + `allReduceAdd`.
- **FFN (SwiGLU/GELU)**: W_gate, W_up column-parallel (`n_ff/tp_degree` columns/rank); W_down row-parallel + `allReduceAdd`.

Model helpers (e.g., `src/models/qwen35.zig`):
- `shardColumnWeight(tensor, n_rows, k)`: pointer offset for this rank's column shard.
- `shardRowWeight(tensor, n, k_total, shard_buf)`: copies row shard into contiguous buffer and calls `be.invalidateWeight()` to evict stale GPU cache entries.

TP degree must divide `n_heads` and `n_kv_heads` for dense FFN sharding. Embeddings are replicated; final logits compute independently per rank.

**DeepSeek V4 Flash 0731** (`src/models/deepseek4.zig`) does not shard MLA heads. `--tp 2` is **expert parallel**: routed expert `eid` runs on rank `eid % tp_degree`, shared experts run on every rank, `Transport.allReduceAdd` combines routed outputs, and the duplicated shared-expert term is subtracted locally. Attention and HC mixing stay replicated. Requires `--peers` (or UDP discovery) to set `tp_transport`; otherwise the rank runs all experts.

### DSpark on a pair

`--spec-mode dspark` runs on every rank in lockstep (each `forward()` is a TP all-reduce or PP round-trip). Rank 0 prints; rank 1 stays silent. Match prompt, `--spec-mode`, and `--spec-tokens` on both processes.

---

### Norms

RMS norm runs on the full hidden state on each rank **before** sharded GEMV (state is already full after the previous layer's all-reduce).

---

## Pipeline Parallelism (PP)

Layers split into `pp_degree` contiguous stages (`layer * pp_degree / n_layers`):
- **Stage 0**: embedding lookup + first `n_layers/pp` layers
- **Stage N-1**: remaining layers + lm_head + argmax

**Activation transfer**: sends hidden state (`n_embd × f32`, 4-32 KB) via `sendBuf`/`recvBuf` (DeepSeek V4 sends the 4-stream HC state, `4 × n_embd`, instead of `hidden`/`hidden2`).

**Decode loop:**
- Stage 0: local layers → `sendBuf(hidden)` to stage 1 → `recvBuf(token)` from stage 1
- Stage 1: `recvBuf(hidden)` from stage 0 → local layers → argmax → `sendBuf(token)` to stage 0

**Bubble**: single-token decode utilization is `1/pp_degree`; PP fits larger models in memory rather than improving throughput.

**Setup is fatal on failure**: if peer transport fails, or `--peers` is omitted and UDP discovery finds no peer, the rank logs the reason and exits non-zero rather than silently duplicating the whole model locally. Bind failures name the port and errno (`could not bind the rank 0 listener to port N: ADDRINUSE`), usually because the peer rank's discovery socket holds that port.

---

## Disaggregated Prefill/Decode

`--disagg` splits prefill and decode:
- **Rank 0 (prefill)**: processes prompt, builds KV cache, sends metadata (n_blocks, block_size, n_layers) then per-block K/V f32 data via `sendBuf`/`recvBuf`.
- **Rank 1 (decode)**: receives KV cache and runs autoregressive decode.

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

PP=2 over NCCL RoCE RDMA reaches 40.2 tok/s vs 9.2 single-GPU on 0.8B from doubled memory bandwidth; TP=2 pays 2 all-reduces per layer.

---

## UDP Peer Discovery

LAN UDP broadcast discovery (`src/parallel/peer_discovery.zig`) removes manual `--peers` on the same subnet. Rank 0 binds UDP `port` and broadcasts to UDP `port + 1` (workers bind there), reusing the parallel TCP base port: TP uses UDP 49454/49455, PP uses UDP 49455/49456. Discovery and TCP links require the shared peer token (`--peer-token`/`AGAVE_PEER_TOKEN`, at least 16 chars, on every rank); beacons/joins carry HMAC tags and the TCP link runs a nonce challenge-response before payload (`src/parallel/peer_auth.zig`, `src/parallel/transport.zig` `authenticateTcpLink`). Payload stays cleartext f32 with no per-frame MAC, so keep peer ports on a trusted network.

```bash
# Rank 0 broadcasts, rank 1 auto-discovers (same AGAVE_PEER_TOKEN on both)
AGAVE_PEER_TOKEN=... agave model.gguf --tp 2 --rank 0 "prompt"     # broadcasts beacon
AGAVE_PEER_TOKEN=... agave model.gguf --tp 2 --rank 1 "prompt"     # discovers rank 0
```

---

## CLI Reference

| Flag | Description |
| :--- | :--- |
| `--tp N` | Tensor parallelism degree (split weights across N ranks) |
| `--pp N` | Pipeline parallelism degree (split layers across N stages) |
| `--rank N` | This node's rank (0-indexed) |
| `--peers HOST[:PORT]` | Peer address for distributed inference |
| `--peer-token KEY` | Shared secret authenticating TP/PP/disagg peers over TCP (prefer `AGAVE_PEER_TOKEN`; at least 16 chars; same on every rank) |
| `--transport TYPE` | Transport: `auto`, `tcp`, `shm`, `nccl` |
| `--disagg` | Disaggregated prefill/decode mode |
| `--list-devices` | Show available GPUs |
| `--device N` | Select GPU by index |

`--transport auto` selects shm for localhost, tcp otherwise; NCCL requires explicit request.

---

## Key Files

| File | Purpose |
| :--- | :--- |
| `src/parallel/transport.zig` | Transport layer: TCP, shm, NCCL |
| `src/models/tp.zig` | CPU multi-rank coordinator (sharded `ModelStorage` per rank, runs rank 0 only; no all-reduce, unused by models. Live sharding lives in model files, e.g. `qwen35.zig` `shardColumnWeight`/`shardRowWeight`) |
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
- **NCCL**: requires runtime `libnccl.so.2` (not bundled); CUDA must use `cuDevicePrimaryCtxRetain` (`cuCtxCreate` corrupts context after `ncclCommInitRank`)
- **RCCL**: declared in `TransportKind` but not yet implemented; ROCm multi-GPU requires future work
- **K-quant CPU fallback on UMA**: Q4_K/Q5_K/Q6_K delegate to CPU on GB10 sm_121 (PTX register spilling); CPU allReduceAdd uploads to device staging buffer for NCCL
- **PP bubble**: single-token decode has `1/pp_degree` utilization (memory-capacity trade-off)
- **2 ranks only**: rank 0 ↔ rank 1 pair; multi-rank ring/tree not yet implemented
- **DSpark + TP/PP**: lockstep `forward()` per verify on 2-rank pair; `--temperature` ignored (greedy) to prevent desync; `forwardTree` does not transfer HC activations
- **Attention TP**: MLA/KV stay full-replica; DS4 `--tp 2` shards routed experts only

---

## Future Work

- Multi-rank ring all-reduce (>2 GPUs)
- Hybrid TP+PP (4 ranks: 2 TP groups × 2 PP stages)
- Attention TP with per-rank KV caches
- Quantized communication (bf16/fp8 all-reduce)
- KV cache sharing over RDMA for disaggregated serving
- RCCL runtime integration for ROCm multi-GPU
