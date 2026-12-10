# Chapter 22: Distributed Inference

**Prerequisites:** [Chapter 8: Backends](08-backends.md), [Chapter 12: CPU Parallelism](12-cpu-parallelism.md)

**Time:** ~20 min

> After this chapter you can explain how tensor and pipeline parallelism shard work across devices.

## 1. When One Device Is Not Enough

Single-device inference hits two limits: capacity (a Q4 70B model still takes tens of gigabytes, exceeding a consumer GPU) and memory bandwidth (decode is bandwidth-bound per Chapter 0, so splitting weights across two GPUs helps). Agave splits work across multiple **ranks** (distributed participants, unrelated to `argmax` ranking) in three ways: **tensor parallelism** (TP, split weights within each layer), **pipeline parallelism** (PP, split layers across ranks), and **disaggregated prefill/decode** (split generation phases across ranks). TP and PP compose into hybrid TP+PP.

Wiring is generic: `ModelStorage.initFromArch()` (`src/models/model.zig`) sets `tp_rank`/`tp_degree` when `@hasField(M, "tp_rank")` holds at comptime, and `setPpConfig()` does the same for `pp_rank`/`pp_degree`/`pp_transport`. Supporting architectures today: Qwen 3.5 (`src/models/qwen35.zig`, dense FFN columns) and DeepSeek V4 Flash (`src/models/deepseek4.zig`, routed MoE experts). Because transport is a 2-rank pair, the CLI accepts `--tp 2` and `--pp 2` and exits with code 2 for `--tp > 2` or `--pp > 2`.

## 2. Tensor Parallelism: Splitting a Layer

TP shards weight matrices inside each layer across `tp_degree` ranks, then combines partial results before the next layer. Today's active case is the FFN block:

```text
# each rank, same layer
gate_local, up_local = local_gemv(x, W_gate_shard, W_up_shard)   # column-parallel
ffn_partial = local_gemv(activation(gate_local, up_local), W_down_shard)  # row-parallel
all_reduce_sum(ffn_partial)   # Transport.allReduceAdd: every rank ends up with the same full sum
```

Following Megatron-LM, `W_gate`/`W_up` are **column-parallel** (each rank computes `n_ff / tp_degree` columns independently) and `W_down` is **row-parallel** (each rank produces a partial sum over the hidden dimension). One `allReduceAdd` per layer after `W_down` sums those partials. In `Qwen35Model.shardColumnWeight()` / `shardRowWeight()` (`src/models/qwen35.zig`), column-sharding is a zero-copy pointer offset (`tp_rank * n_local * row_bytes`), while row-sharding copies strided columns from the row-major tensor into a contiguous scratch buffer (`tp_row_shard_buf`) for linear GEMV reads.

**Attention is not sharded today.** As `model.zig` notes, "attention TP needs per-rank KV caches (not yet implemented)." Every layer runs full attention at `tp_degree = 1`, so TP only saves FFN compute and memory, which explains why [PARALLELISM.md](../PARALLELISM.md) reports less TP speedup than PP speedup on the same hardware.

Dual-rank TP has two paths based on whether a `Transport` is configured:

- **No transport (in-process simulation):** one `Qwen35Model` flips `tp_rank` between `0` and `1`, runs `ffnCompute()` twice inside `forward()`, and sums the two scratch buffers (`self.hidden2[i] += self.attn_out[i]`). Single process, no speedup; useful for correctness testing.
- **With transport:** one rank per process, real `Transport.allReduceAdd` communication (TCP, shm, or `--transport nccl` on CUDA), and parallel speedup across two processes or machines. Both Qwen 3.5 FFN TP and DeepSeek V4 expert-parallel TP use this path; `--pp` and `--disagg` share the same 2-rank pair.

A separate coordinator, `TpGroup` (`src/models/tp.zig`), allocates `degree` full `ModelStorage` instances but "only executes rank 0" because it lacks all-reduce. It is an unused scaffold not called by `main.zig`.

## 3. Pipeline Parallelism: Splitting the Layers

PP assigns contiguous layer ranges to ranks: rank 0 (stage 0) runs embedding lookup plus the first `n_layers / pp_degree` layers; the last stage runs the remaining layers, output projection, and sampling. Each decode step relays activations across stages:

```text
# pipeline parallel step, non-last stage
activation = forward_local_layers(x)      # only this stage's layer range
send(activation, next_stage)              # Transport.sendBuf
sampled_token = recv(next_stage)          # Transport.recvBuf: the last stage relays the sampled token back

# last stage
activation = recv(prev_stage)             # Transport.recvBuf
activation = forward_local_layers(activation)
sampled_token = project_and_sample(activation)
send(sampled_token, prev_stage)           # Transport.sendBuf: relayed back for the next decode step
```

`Qwen35Model.forward()` skips out-of-range layers (`if (li < pp_layer_start or li >= pp_layer_end) continue;`) and brackets the loop with batched `sendBufs`/`recvBufs` calls transferring one `n_embd` f32 vector per hop (a few KB to a few dozen KB, vs. multi-GB weights). Because single-token decode runs only one stage at a time while others idle (the **pipeline bubble**), PP improves memory capacity (`n_layers / pp_degree` layers per rank) rather than single-token latency.

## 4. Hybrid and Disaggregated Modes

TP and PP compose orthogonally: hybrid TP+PP partitions ranks into `pp_degree` stages of `tp_degree` tensor-parallel ranks each, using the same `allReduceAdd` and `sendBuf`/`recvBuf` primitives.

**Disaggregated prefill/decode** (`--disagg`) splits generation phases (Chapter 0) instead of weights: rank 0 runs compute-bound prefill and transfers the resulting KV cache to rank 1, which runs memory-bandwidth-bound decode, allowing differently provisioned hardware for each phase.

## 5. Transport: How Ranks Actually Talk

`Transport` (`src/parallel/transport.zig`) implements `allReduceAdd`, `sendBuf`, and `recvBuf`, dispatching on `self.kind` (`TransportKind`), which has three values:

- **`tcp`**: plain BSD sockets with blocking `send`/`recv` loops for cross-node IP networks. `allReduceAdd` exchanges buffers via a scratch allocation and sums them with 8-wide `@Vector` SIMD (`simdAddF32`).
- **`shm`**: POSIX shared memory (`shm_open` + `mmap`) for same-node ranks. Two directional segments (`/agave_0to1`, `/agave_1to0`) synchronize via bounded spin-loops on an atomic header flag (`ShmHeader.ready`), zero-copy once mapped.
- **`nccl`**: NVIDIA collective library loaded at runtime via `std.DynLib.open("libnccl.so.2")` (no compile-time dependency). On GPU, `allReduceAdd` passes device pointers directly with no host round-trip.
- **`rccl`**: not implemented. `TransportKind` has no `rccl` variant, `--transport rccl` is rejected as unknown, and AMD ROCm has no multi-GPU distributed path yet.

Transport follows topology: same-node peers use `shm`; cross-node peers use `tcp`, or `nccl` with NVIDIA GPUs and RDMA NICs. Auto-detection (same-node to `shm`, otherwise `tcp`) is documented in [PARALLELISM.md](../PARALLELISM.md).

## 6. Device Discovery: What's Actually Available

`src/devices/discovery.zig` probes local hardware with zero allocation or network I/O. `enumerate()` queries each compiled-in backend (behind comptime `build_options` flags): `MTLCopyAllDevices` (Metal), `cuDeviceGetCount`/`cuDeviceGetName` (CUDA), `hipGetDeviceCount` (ROCm), and `vkEnumeratePhysicalDevices` (Vulkan), appending CPU last as an always-available fallback.

Each device produces a `DeviceInfo` with backend tag, index, name, total/available memory, UMA flag (Chapters 8 and 11), and compute capability where exposed (`sm_121` for CUDA, `Metal` placeholder for Apple GPUs). Discovery is strictly local and selects a local GPU index; mapping ranks to devices is configured manually at launch (see [PARALLELISM.md](../PARALLELISM.md)).

### Code Flow

```mermaid
flowchart TD
  classDef setup fill:#e2e5e8,stroke:#5f7480,color:#25333a
  classDef sync fill:#d0dac9,stroke:#7d9b6a,color:#2f3f26
  classDef danger fill:#e8c3c3,stroke:#c05c5c,color:#4a1c1c
  classDef success fill:#a9ba9e,stroke:#5f7f4c,color:#1e2b18

  Enum["enumerate() local devices\nper-backend probe"]:::setup --> Init["Transport.init(kind, rank, world_size)"]:::setup
  Init --> Setup{{"same-node peers?"}}
  Setup -->|"yes"| Shm["setupShm()\nmmap shared regions"]:::setup
  Setup -->|"no"| TcpNccl["connectPeer / setupNccl"]:::setup

  Shm --> Shard["shard weights (TP)\nor layer range (PP)"]:::sync
  TcpNccl --> Shard

  Shard --> Fwd["forward local slice"]:::sync
  Fwd --> Collect{{"TP or PP?"}}
  Collect -->|"TP"| AllReduce["allReduceAdd\nsum partials across ranks"]:::sync
  Collect -->|"PP"| SendRecv["sendBuf / recvBuf\nactivation to next stage"]:::sync
  AllReduce --> Next["next layer"]:::sync
  SendRecv --> Output["assembled output\n(last stage samples token)"]:::success
```

## CLI Invocation

Distributed inference flags from [`src/main.zig`](../../src/main.zig):

| Flag | Short | Default | Description |
|------|-------|---------|-------------|
| `--tp N` | | `1` | Tensor parallelism degree (1-2; needs `--peers` to do anything) |
| `--pp N` | | `1` | Pipeline parallelism stages |
| `--rank N` | | `0` | This node's rank for TP/PP/disagg |
| `--peers ADDR` | | | Peer address (e.g. `192.168.0.2` or `192.168.0.2:9999`) |
| `--transport TYPE` | | `auto` | IPC transport: `auto`, `tcp`, `shm`, `nccl` |
| `--disagg` | | off | Disaggregated prefill/decode (rank 0 prefills, rank 1 decodes) |
| `--list-devices` | | | List available compute devices and exit |
| `--device N` | | `0` | GPU device index for CUDA/ROCm/Vulkan |

```bash
# List available GPUs
agave model.gguf --list-devices

# Select a specific GPU by index
agave model.gguf --backend vulkan --device 1

# Same-node pipeline parallelism (shared memory transport)
agave model.gguf --pp 2 --rank 0 --peers localhost "prompt"

# Cross-node pipeline parallelism (TCP)
agave model.gguf --pp 2 --rank 0 --peers 192.168.0.2 "prompt"

# Pipeline parallelism over NCCL RoCE RDMA
agave model.gguf --pp 2 --rank 0 --peers 10.0.1.2 --transport nccl

# Disaggregated prefill/decode
agave model.gguf --disagg --rank 0 --peers 192.168.0.2

# Hybrid TP+PP (when TP is enabled)
agave model.gguf --tp 2 --pp 2 --rank 0 --peers 192.168.0.2
```

## Gotchas

- **Two ranks maximum.** The CLI accepts `--tp 2` / `--pp 2` and exits with code 2 above 2 (`transport is a 2-rank pair only`). In `transport.zig`, SHM names (`/agave_0to1`, `/agave_1to0`) and TCP (`self.tcp_fds[0]`) assume one peer; `max_peers` is a size-8 bound with no ring/tree all-reduce wired above two ranks. See [PARALLELISM.md](../PARALLELISM.md).
- **Rank/world-size mismatch fails silently or times out.** `Transport.init()` takes `rank` and `world_size` without a cross-process handshake. Duplicate ranks or mismatched `world_size` miswire TCP `connect`/`accept` or make `shmSend`/`shmRecv` spin until `shm_spin_max` (a few seconds at GHz rates), log a timeout, and return zeros, producing silently wrong output instead of a startup error.
- **Transport must match topology.** `shm` requires same-node processes sharing local `shm_open`/`mmap` namespaces and fails across nodes. Using `tcp` on one node works but pays socket overhead instead of `shm`'s memory-bandwidth zero-copy path.
- **Only the FFN block is tensor-parallel today.** Attention always runs at `tp_degree = 1` (no per-rank KV cache splitting), so TP speedup and memory savings scale only with the FFN share of each layer.
- **No RCCL support.** There is no `TransportKind.rccl` variant and no ROCm collective fallback.

**In the code:** [`parallel` transport and sharding](../../src/parallel/transport.zig), [`Qwen35Model.forward()` TP/PP wiring](../../src/models/qwen35.zig), [`Ds4Model.forward()` PP + expert-parallel TP](../../src/models/deepseek4.zig), [`TpGroup`, rank-0-only, unused](../../src/models/tp.zig), [`device discovery`](../../src/devices/discovery.zig)

```text
enumerate local devices
init transport (tcp / shm / nccl) for this rank
shard weights (TP) or assign layer range (PP)
forward local slice
TP: all-reduce partial sums across ranks
PP: send/recv activation to/from the next stage
last stage samples the token, relays it back if PP
```

**Next:** [Chapter 23: Server / HTTP API →](23-server-http-api.md) | **Back:** [Chapter 21: LoRA Adapters ←](21-lora.md) | **Product docs:** [Parallelism](../PARALLELISM.md)

---

## Glossary

**all-reduce**: Collective operation summing (or combining) every rank's partial result so all ranks receive the full output; used after row-parallel matmuls.

**column-parallel**: Weight sharding where each rank holds a slice of *output* columns/rows and computes independently until the next sharding boundary.

**disaggregated prefill/decode**: Running prefill and decode (Chapter 0) on separate ranks so each phase can use differently provisioned hardware.

**pipeline bubble**: Idle time a PP stage waits during single-token decode while another stage runs; why PP improves memory fit more than latency.

**rank**: One participant process in a distributed job, numbered `0` to `world_size - 1`.

**row-parallel**: Weight sharding where each rank holds a slice of *input* rows/columns, producing a partial sum that must be all-reduced across ranks.

**TP (tensor parallelism)**: Sharding weight matrices inside each layer across ranks and combining partials via all-reduce.

**PP (pipeline parallelism)**: Assigning contiguous layer ranges to ranks, relaying activations forward and sampled tokens backward each step.

**Transport**: `src/parallel/transport.zig` abstraction dispatching all-reduce and send/recv over `tcp`, `shm`, or `nccl`.

**world_size**: Total number of ranks in a distributed job.
