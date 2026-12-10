# Chapter 12: CPU Parallelism

**Prerequisites:** [Chapter 9: CPU SIMD Optimization](09-cpu-simd-optimization.md) (single-threaded GEMV loop)

**Time:** ~15 min

> After this chapter you can explain the futex-based thread pool, `parallelFor`, and why the main thread participates in work.

Modern CPUs have 4-64 cores, yet single-threaded GEMV saturates only one core's memory bandwidth (~10-20 GB/s) out of total system bandwidth (~100-400 GB/s). Agave uses a **futex-based thread pool** that wakes persistent workers on demand, distributes work through an atomic counter, and lets the main thread participate instead of waiting.

## Code Flow

```mermaid
flowchart LR
    classDef setup     fill:#e2e5e8,stroke:#5f7480,color:#25333a
    classDef sync      fill:#d0dac9,stroke:#7d9b6a,color:#2f3f26
    classDef migration fill:#f9f3ea,stroke:#c4823a,color:#4a3116
    classDef success   fill:#a9ba9e,stroke:#5f7f4c,color:#1e2b18
    classDef danger    fill:#e8c3c3,stroke:#c05c5c,color:#4a1c1c

    Call["parallelFor(total, grain,\nctx, func)"]:::setup
    Small{"total <= grain\nor no workers?"}
    Inline["run func() inline\non caller's thread"]:::danger
    Post["post task descriptor\ncounter = 0"]:::migration
    Wake["generation++\nfutexWake(all workers)"]:::sync
    Race["main + workers\nrace on task_counter\n(fetchAdd per chunk)"]:::sync
    Spin["main spin-waits\nwhile active != 0"]:::migration
    Done["parallelFor() returns"]:::success

    Call --> Small
    Small -- "yes" --> Inline
    Small -- "no" --> Post --> Wake --> Race --> Spin --> Done
```

Each `parallelFor` call posts the work descriptor, bumps the generation counter to wake sleeping workers, and joins the same atomic-counter race on the main thread. Workers spawn once at pool startup and sleep between calls.

## Why Not Just Spawn Threads?

```text
BAD: spawn a thread per operation
for row in 0..n_rows:
    thread = Thread.spawn(gemvRow, row)
    thread.join()
```

**Implementation:** [src/thread_pool.zig](../../src/thread_pool.zig) uses a persistent pool with no per-call spawns.

Spawning per call fails on three counts: creation costs 10-50 µs against 1-5 µs per GEMV row, fixed assignment balances load poorly, and waiting idles the main core. A **persistent pool** keeps workers asleep until needed.

## Futex-Based Sleep/Wake

A **futex** (fast userspace mutex) sleeps and wakes threads in ~1-2 µs (vs 50+ µs to spawn):

- **`futexWait(addr, expected)`**: sleep until `*addr != expected`.
- **`futexWake(addr, n)`**: wake up to `n` waiters on `addr`.

```mermaid
sequenceDiagram
    participant M as Main Thread
    participant K as Kernel (futex)
    participant W1 as Worker 1
    participant W2 as Worker 2

    Note over W1,W2: Idle, sleeping on generation=0
    W1->>K: futexWait(&generation, 0)
    W2->>K: futexWait(&generation, 0)

    M->>M: generation.fetchAdd(1) → generation=1
    M->>K: futexWake(&generation, 2)
    K-->>W1: wake (generation changed)
    K-->>W2: wake (generation changed)

    W1->>W1: local_gen = generation.load() → 1
    W2->>W2: local_gen = generation.load() → 1

    par Workers process chunks
        W1->>W1: doWork()
        W2->>W2: doWork()
    end

    W1->>M: active.fetchSub(1)
    W2->>M: active.fetchSub(1)
    Note over W1,W2: Back to sleep, futexWait(&generation, 1)
```

In Zig 0.17, futex operations go through `Io` (from `main(Init)` via `init.io`), replacing `std.Thread.Futex`. The pool stores `io` at spawn time and calls `io.futexWaitUncancelable(u32, &generation.raw, expected)` / `io.futexWake(u32, &generation.raw, n)`, passing `u32` and `.raw` because the atomic wraps the futex word.

### Generation Counter Pattern

```text
ThreadPool fields:
  generation: atomic u32 = 0
  io: Io                       # stored at spawn() time

Post work (main thread):
  generation.fetchAdd(1, release)       # bump generation
  io.futexWake(u32, &generation.raw, n_workers)  # wake all workers

Worker loop:
  local_gen = 0
  loop:
    io.futexWaitUncancelable(u32, &generation.raw, local_gen)
    new_gen = generation.load(acquire)
    if new_gen == local_gen: continue   # spurious wakeup
    local_gen = new_gen
    ... do work ...
```

**Implementation:** [src/thread_pool.zig](../../src/thread_pool.zig) (`ThreadPool.generation`, `workerLoop`).

Workers sleep on `generation`; bumping it and waking all workers starts the next batch. Starting `local_gen` at 0 ensures late-starting workers (since thread creation is async) see a non-zero `generation` immediately and never miss the wake.

## Work Distribution: Atomic Counter

Instead of pre-assigning rows, threads atomically increment a shared counter to grab the next chunk without a coordinator.

```mermaid
flowchart LR
    classDef setup     fill:#e2e5e8,stroke:#5f7480,color:#25333a
    classDef sync      fill:#d0dac9,stroke:#7d9b6a,color:#2f3f26
    classDef migration fill:#f9f3ea,stroke:#c4823a,color:#4a3116
    classDef success   fill:#a9ba9e,stroke:#5f7f4c,color:#1e2b18
    classDef danger    fill:#e8c3c3,stroke:#c05c5c,color:#4a1c1c
    classDef optional  fill:#d2bcb6,stroke:#a97f75,color:#3d2520

    Counter["task_counter\n(atomic usize)\nstarts at 0"]:::setup
    M["Main Thread\nrows 0–3"]:::sync
    W1["Worker 1\nrows 4–7"]:::sync
    W2["Worker 2\nrows 8–11"]:::sync
    W1b["Worker 1\nrows 12–15"]:::sync
    W3["Worker 3\nrows 16–19"]:::sync
    W2b["Worker 2\nrows 20–23"]:::sync
    Out["Output rows\n(y vector)"]:::success

    Counter -->|"fetchAdd(4)"| M
    Counter -->|"fetchAdd(4)"| W1
    Counter -->|"fetchAdd(4)"| W2
    Counter -->|"fetchAdd(4)"| W1b
    Counter -->|"fetchAdd(4)"| W3
    Counter -->|"fetchAdd(4)"| W2b

    M --> Out
    W1 --> Out
    W2 --> Out
    W1b --> Out
    W3 --> Out
    W2b --> Out

    subgraph "n=24 rows, grain=4 → 6 chunks"
        Counter
    end
```

```text
ThreadPool fields:
  task_counter: atomic usize = 0
  task_total: usize = n_rows
  task_grain: usize = 4          # rows per chunk

doWork(pool):
  loop:
    start = task_counter.fetchAdd(task_grain, monotonic)
    if start >= task_total: break         # no more work
    end = min(start + task_grain, task_total)
    for row in start..end:
      gemvRow(row)
```

**Implementation:** [src/thread_pool.zig](../../src/thread_pool.zig) (`doWork`).

Dynamic claiming balances load automatically (faster threads take more chunks), avoids a coordinator barrier, and keeps consecutive rows cache-local. **Grain size** trades `task_counter` contention (too small) against load imbalance (too large); 4-16 rows is the sweet spot for GEMV.

## Main Thread Participation

Rather than sitting idle while workers run (wasting 1/8 of an 8-core CPU with 7 workers), the main thread joins the counter race and then spin-waits for stragglers.

```mermaid
flowchart TD
    classDef setup     fill:#e2e5e8,stroke:#5f7480,color:#25333a
    classDef sync      fill:#d0dac9,stroke:#7d9b6a,color:#2f3f26
    classDef migration fill:#f9f3ea,stroke:#c4823a,color:#4a3116
    classDef success   fill:#a9ba9e,stroke:#5f7f4c,color:#1e2b18
    classDef danger    fill:#e8c3c3,stroke:#c05c5c,color:#4a1c1c
    classDef optional  fill:#d2bcb6,stroke:#a97f75,color:#3d2520

    Start["parallelFor() called"]:::setup
    Post["Post task descriptor\n(func, ctx, total, grain)"]:::migration
    Reset["task_counter = 0"]:::setup
    Wake["generation++\nfutexWake(all workers)"]:::sync
    Inline["run func() inline\n(return immediately)"]:::danger
    Split["Main thread + Workers\nall racing on task_counter"]:::sync
    Main["Main Thread\ndoWork() loop\n(fetchAdd chunks)"]:::sync
    W1["Worker 1\ndoWork() loop"]:::sync
    W2["Worker 2\ndoWork() loop"]:::sync
    Wn["Worker N\ndoWork() loop"]:::sync
    Spin["Main spins:\nwhile active != 0\n spinLoopHint()"]:::migration
    Dec1["active.fetchSub(1)"]:::migration
    Dec2["active.fetchSub(1)"]:::migration
    DecN["active.fetchSub(1)"]:::migration
    Done["active == 0\nparallelFor returns"]:::success

    Start --> Post
    Post --> Reset
    Reset --> CAS{"cmpxchgStrong\n(active, 0→n_workers)"}
    CAS -->|CAS succeeds| Wake
    CAS -->|CAS fails: pool busy| Inline
    Wake --> Split

    Split --> Main
    Split --> W1
    Split --> W2
    Split --> Wn

    Main --> Spin
    W1 --> Dec1
    W2 --> Dec2
    Wn --> DecN

    Dec1 --> Done
    Dec2 --> Done
    DecN --> Done
    Spin --> Done
```

```text
parallelFor(pool, total, grain, ctx, func):
  task_counter.store(0, release)
  if active.cmpxchgStrong(0, n_workers, seq_cst, monotonic) is Some(still_active):
    log.err("concurrent parallelFor detected, running inline")
    func(ctx, 0, total)
    return

  generation.fetchAdd(1, release)
  io.futexWake(u32, &generation.raw, n_workers)

  pool.doWork()                          # main thread participates

  while active.load(acquire) != 0:
    spinLoopHint()                       # hint CPU to save power during spin
```

**Implementation:** [src/thread_pool.zig](../../src/thread_pool.zig) (`parallelFor`).

Spin-waiting beats futex wait/wake here because GEMV chunks take microseconds, where 1-2 µs of futex overhead rivals the work itself.

## Thread Pool Lifecycle

```mermaid
stateDiagram-v2
    [*] --> Uninit

    Uninit --> Ready : init(n_workers)\npool fields zeroed\nno threads exist

    state Ready {
        [*] --> Idle
        Idle --> Spawning : spawn(io)\nstores Io context
        Spawning --> Sleeping : std.Thread.spawn()\nfor each worker\nworkers enter futexWait
        Sleeping --> Working : parallelFor()\ngeneration++\nfutexWake(all)
        Working --> Sleeping : all workers complete\nactive decrements to 0\nmain returns from spin
        Sleeping --> Sleeping : spurious wakeup\nlocal_gen == generation\nworker loops back
    }

    Ready --> ShuttingDown : deinit()\nshutdown = true\ngeneration++\nfutexWake(all)
    ShuttingDown --> [*] : all workers join()\npool memory released

    note right of Uninit
        ThreadPool.init() only sets
        n_workers, no threads yet
    end note

    note right of Working
        Main thread participates
        (doWork loop) while workers
        also race on task_counter
    end note
```

## Full Thread Pool Implementation

The full struct combines the task descriptor, generation counter, active-worker count, and shutdown flag:

```text
ThreadPool struct (fields):
  workers: [max_workers]Worker
  n_workers: usize
  io: Io                                    # stored at spawn() for futex ops

  task_func, task_ctx, task_total, task_grain
  task_counter: atomic usize                # hottest field, cache-line padded
                                             # so generation/active don't share
                                             # its line and cause cross-core
                                             # invalidation

  generation: atomic u32
  active: atomic u32
  shutdown: atomic bool

init(n): n_workers = min(n, max_workers)

spawn(io):
  self.io = io
  for i in 0..n_workers:
    workers[i] = Thread.spawn(workerLoop, self)
    # on spawn failure: shrink n_workers to i, stop

deinit():
  shutdown.store(true, seq_cst)  # see thread_pool.zig: seq_cst claim avoids deadlock
  generation.fetchAdd(1, release)
  io.futexWake(u32, &generation.raw, n_workers)
  for each worker: thread.join()

parallelFor(total, grain, ctx, func):
  if total == 0: return
  effective_grain = max(grain, min_grain)
  if n_workers == 0 or total <= effective_grain:
    func(ctx, 0, total)                     # too small, run inline
    return
  task_counter.store(0, release)
  if active.cmpxchgStrong(0, n_workers, seq_cst, monotonic) is Some(still_active):
    log.err("concurrent parallelFor detected, running inline")
    func(ctx, 0, total)
    return
  task_func, task_ctx = func, ctx
  task_total, task_grain = total, effective_grain
  generation.fetchAdd(1, release)
  io.futexWake(u32, &generation.raw, n_workers)
  doWork()                                  # main thread participates
  while active.load(acquire) != 0: spinLoopHint()

doWork():
  loop:
    start = task_counter.fetchAdd(task_grain, monotonic)
    if start >= task_total: break
    end = min(start + task_grain, task_total)
    task_func(task_ctx, start, end)

workerLoop(pool):
  local_gen = 0
  loop:
    io.futexWaitUncancelable(u32, &generation.raw, local_gen)
    new_gen = generation.load(acquire)
    if new_gen != local_gen:
      local_gen = new_gen
      # Drain a posted batch even if deinit() already set shutdown;
      # parallelFor claimed active for each worker and waits for fetchSub.
      if active.load(acquire) != 0:
        pool.doWork()
        active.fetchSub(1, release)
    if shutdown.load(seq_cst) and active.load(seq_cst) == 0: return
```

**Implementation:** [src/thread_pool.zig](../../src/thread_pool.zig) (full `ThreadPool` struct: `init`, `spawn`, `deinit`, `parallelFor`, `doWork`, `workerLoop`).

## Usage Example: Parallel GEMV

```text
GemvCtx: { x, w, y (pointers), k }

gemvRows(ctx, start, end):
  for row in start..end:
    acc = 0.0
    roff = row * ctx.k
    for j in 0..ctx.k:
      acc += ctx.w[roff + j] * ctx.x[j]
    ctx.y[row] = acc

gemvParallel(pool, x, w, y, n, k):
  ctx = GemvCtx{x, w, y, k}
  pool.parallelFor(n, grain=4, &ctx, gemvRows)
```

**Implementation:** [src/backend/cpu.zig](../../src/backend/cpu.zig) (parallel GEMV dispatch through `ThreadPool.parallelFor`). On an 8-core CPU, speedup reaches ~6-7× (below 8× due to memory bandwidth saturation and atomic contention).

## Memory Ordering

**Memory ordering** controls when writes made by one thread become visible to another thread reading through an atomic operation.

```mermaid
sequenceDiagram
    participant M as Main Thread
    participant W as Worker Thread

    Note over M: Write task descriptor fields
    M->>M: task_total = 1024 (plain write)
    M->>M: task_grain = 4 (plain write)
    M->>M: generation.fetchAdd(1, .release)
    Note over M: .release: all prior writes<br/>are visible before this store

    Note over M,W: futexWake / futexWait handoff

    W->>W: local_gen = generation.load(.acquire)
    Note over W: .acquire: all writes that<br/>happened before the .release<br/>are now visible here
    W->>W: read task_total → sees 1024 ✓
    W->>W: read task_grain → sees 4 ✓
```

### .monotonic

Atomicity without memory synchronization. Used for work-assignment counters like `task_counter.fetchAdd(grain, .monotonic)` where workers do not need to synchronize other threads' writes.

### .acquire / .release

Used for thread **handoff**: a **release** store makes all prior writes visible before the store, and an **acquire** load lets subsequent reads see writes before the matching release.

```text
Main thread (release):
  task_total = total
  task_grain = grain
  generation.fetchAdd(1, release)      # all prior writes now visible

Worker thread (acquire):
  local_gen = generation.load(acquire) # sees all writes before the release
  # now safe to read task_total, task_grain
```

**Implementation:** [src/thread_pool.zig](../../src/thread_pool.zig) (`parallelFor` release side, `workerLoop` acquire side).

### .seq_cst (Sequential Consistency)

Strongest and slowest ordering: all threads observe the same global order. Agave doesn't use `.seq_cst`; acquire/release is sufficient for thread pool handoff.

## Tuning Parameters

### Number of Workers

`n_workers = Thread.getCpuCount() - 1` ([src/backend/backend.zig](../../src/backend/backend.zig), `BackendState.init`), leaving one core for the participating main thread (`n_workers + 1` total).

### Grain Size

`min_grain = 4` rows per chunk ([src/thread_pool.zig](../../src/thread_pool.zig)), with heuristic `grain = max(min_grain, n_rows / (n_threads * 4))`: 4× oversubscription balances load without excessive atomic contention.

```mermaid
flowchart LR
    classDef setup     fill:#e2e5e8,stroke:#5f7480,color:#25333a
    classDef sync      fill:#d0dac9,stroke:#7d9b6a,color:#2f3f26
    classDef migration fill:#f9f3ea,stroke:#c4823a,color:#4a3116
    classDef success   fill:#a9ba9e,stroke:#5f7f4c,color:#1e2b18
    classDef danger    fill:#e8c3c3,stroke:#c05c5c,color:#4a1c1c
    classDef optional  fill:#d2bcb6,stroke:#a97f75,color:#3d2520

    Slow1["Slow"]:::danger
    Slow2["Slow"]:::danger
    Fast["Optimal:\nlow contention +\ngood balance"]:::success

    subgraph small ["grain = 1  (too small)"]
        direction TB
        S_chunks["256 chunks\nfor 256 rows"]:::migration
        S_atomic["256 fetchAdd\noperations\n(high contention)"]:::danger
        S_load["Perfect load\nbalance"]:::sync
        S_chunks --> S_atomic
        S_chunks --> S_load
    end

    subgraph sweet ["grain = 4-16  (sweet spot)"]
        direction TB
        M_chunks["16-64 chunks\nfor 256 rows"]:::setup
        M_atomic["16-64 fetchAdd\noperations\n(low contention)"]:::sync
        M_load["Good load\nbalance\n(4x oversubscription)"]:::success
        M_chunks --> M_atomic
        M_chunks --> M_load
    end

    subgraph large ["grain = 128  (too large)"]
        direction TB
        L_chunks["2 chunks\nfor 256 rows"]:::migration
        L_atomic["2 fetchAdd\noperations\n(no contention)"]:::sync
        L_load["Poor load balance:\none fast core done,\none slow core stalls all"]:::danger
        L_chunks --> L_atomic
        L_chunks --> L_load
    end

    small -->|"increase grain"| sweet
    sweet -->|"increase grain"| large

    small -. "fetchAdd cost\ndominates" .-> Slow1
    large -. "stragglers\nhurt latency" .-> Slow2
    sweet --> Fast
```

### Inline Threshold

```text
if total <= effective_grain:
    func(ctx, 0, total)   # run inline, skip threading overhead
    return
```

**Implementation:** [src/thread_pool.zig](../../src/thread_pool.zig) (`parallelFor` early-return branch). Tiny jobs (< 4 rows) run inline because threading overhead dominates.

## Gotchas

### Pitfall 1: Shared Mutable State

```text
BAD: race condition
sum: f32 = 0
pool.parallelFor(n, grain, &sum, func)

func(ctx, start, end):
  for i in start..end:
    sum.* += data[i]     # WRONG: multiple threads writing the same memory
```

**Fix:** Use thread-local accumulators, then reduce:

```text
GOOD: thread-local accumulators
SumCtx: { data, partial_sums, grain }

func(ctx, start, end):
  thread_id = start / ctx.grain
  local_sum = 0.0
  for i in start..end:
    local_sum += ctx.data[i]
  ctx.partial_sums[thread_id] = local_sum

# Then reduce on main thread
total = 0.0
for ps in partial_sums: total += ps
```

### Pitfall 2: False Sharing

BAD: `partial_sums: [8]f32` packs all 8 values (32 bytes) into half of one 64-byte cache line, so concurrent writes **ping-pong** the line between cores.

**Fix:** pad each entry to a 64-byte cache line with `CacheLinePadded = struct { value: f32 align(64) }` and `partial_sums: [8]CacheLinePadded`.

```mermaid
flowchart TB
    classDef setup     fill:#e2e5e8,stroke:#5f7480,color:#25333a
    classDef sync      fill:#d0dac9,stroke:#7d9b6a,color:#2f3f26
    classDef migration fill:#f9f3ea,stroke:#c4823a,color:#4a3116
    classDef success   fill:#a9ba9e,stroke:#5f7f4c,color:#1e2b18
    classDef danger    fill:#e8c3c3,stroke:#c05c5c,color:#4a1c1c
    classDef optional  fill:#d2bcb6,stroke:#a97f75,color:#3d2520

    Ping["Cache line\nping-pong\n(5-30x slowdown)"]:::danger
    Solo["Each write\nindependent\nno cross-core traffic"]:::success

    subgraph bad ["BAD: [8]f32, 32 bytes, fits in one 64-byte cache line"]
        direction LR
        CL1["Cache line (64 bytes)"]:::danger
        PS0["ps[0]\n4B\nCore 0"]:::migration
        PS1["ps[1]\n4B\nCore 1"]:::migration
        PS2["ps[2]\n4B\nCore 2"]:::migration
        PS3["ps[3]\n4B\nCore 3"]:::migration
        PS4["ps[4]\n4B\nCore 4"]:::migration
        PS5["ps[5]\n4B\nCore 5"]:::migration
        PS6["ps[6]\n4B\nCore 6"]:::migration
        PS7["ps[7]\n4B\nCore 7"]:::migration
        CL1 --- PS0
        CL1 --- PS1
        CL1 --- PS2
        CL1 --- PS3
        CL1 --- PS4
        CL1 --- PS5
        CL1 --- PS6
        CL1 --- PS7
    end

    subgraph good ["GOOD: [8]CacheLinePadded, each value owns a full 64-byte cache line"]
        direction LR
        CL_A["Cache line A\n(64 bytes)"]:::setup
        CL_B["Cache line B\n(64 bytes)"]:::setup
        CL_C["..."]:::setup
        CL_H["Cache line H\n(64 bytes)"]:::setup
        PA0["ps[0].value\n4B + 60B pad\nCore 0 only"]:::success
        PA1["ps[1].value\n4B + 60B pad\nCore 1 only"]:::success
        PA7["ps[7].value\n4B + 60B pad\nCore 7 only"]:::success
        CL_A --- PA0
        CL_B --- PA1
        CL_H --- PA7
    end

    bad -->|"Core 1 writes ps[1]\ninvalidates entire line\nCore 0 must reload ps[0]"| Ping
    good -->|"Core 1 writes pa[1]\nonly its own line\nis invalidated"| Solo
```

Agave avoids false sharing by reducing per chunk inside the worker function with no shared array.

### Pitfall 3: Forgetting to Call spawn()

BAD: `pool = ThreadPool.init(7)` only sets `n_workers`; calling `pool.parallelFor(...)` without spawning runs inline on the main thread.

**Fix:** once `pool` is at its final memory address, call `pool.spawn(io)` (`io` from `main(Init)` for Zig 0.17 futex calls) and `defer pool.deinit()`. Separate spawning is required because workers capture a pointer to `pool`, which would dangle if `pool` moved afterward (e.g., from a stack local).

## Performance Characteristics

**Scaling shape** (illustrative on Apple M4 Pro, 14 cores / 13 workers + main; not a `BENCHMARKS.md` table):

| Operation | Single-threaded | Parallel (13 workers + main) | Typical speedup band |
| --------- | --------------- | ---------------------------- | -------------------- |
| F32 GEMV (large square) | baseline | much lower latency | ~5–7× |
| Q4_0 GEMV (large square) | baseline | much lower latency | ~5–7× |
| RMSNorm (hidden dim) | baseline | lower latency | ~4–6× |

**Why not 14× speedup?** Memory bandwidth saturates well before 14 cores, so extra threads add little and speedup plateaus in the mid single-digit range.

**Overhead:** ~20 µs per worker one-time creation, ~1-2 µs wake latency per parallelFor call, negligible atomic contention at grain=4.

**When not to parallelize:** `n_rows < 4` (inline is faster), work already on GPU, or overhead dominates (e.g., softmax with n=128).

[Chapter 22: Distributed Inference](22-distributed-inference.md) scales this pattern across machines: tensor parallelism shards layer weights across GPUs like `parallelFor` shards rows across CPU cores, replacing local reduction with network `allReduceAdd`.

---

**In the code:** [src/thread_pool.zig](../../src/thread_pool.zig) (full implementation), [src/backend/cpu.zig](../../src/backend/cpu.zig) (uses pool for GEMV, GEMM, SDPA)

**Related:** [std.Thread](https://ziglang.org/documentation/master/std/#std.Thread), [std.atomic](https://ziglang.org/documentation/master/std/#std.atomic), [Futex](https://man7.org/linux/man-pages/man2/futex.2.html)

**Next:** [Chapter 13: Batched Dispatch and Fusion →](13-batched-dispatch-and-fusion.md) | **Back:** [Chapter 11: Metal Backend Internals ←](11-metal-backend-internals.md) | **Product docs:** [Architecture](../ARCHITECTURE.md)

---

## Glossary

**cache line**, Smallest unit of transfer between CPU cache levels; typically 64 bytes.

**cache-line padding**, Unused bytes separating frequently written fields into distinct cache lines to prevent false sharing.

**CAS (Compare-And-Swap)**, Atomic operation that updates a value only if it matches an expected value; basis for lock-free structures.

**cmpxchgStrong**, CAS variant that may spuriously fail; faster on ARM, best used in retry loops.

**false sharing**, Slowdown when threads write distinct variables in the same cache line, triggering cross-core invalidation.

**fetchAdd**, Atomic operation that reads, adds, and returns the prior value in one step.

**futex (fast userspace mutex)**, Kernel primitive for sleeping and waking threads without busy-waiting.

**generation counter**, Atomic variable workers sleep on; incrementing it signals new work.

**grain size**, Work units claimed per atomic fetch-add; trades contention against load balance.

**main thread participation**, Running useful work on the main thread alongside workers instead of idling.

**spin-wait**, Busy-looping on a condition instead of sleeping; suited to microsecond waits.

**spinLoopHint**, CPU hint (`pause` on x86, `yield` on ARM) that cuts power in spin-wait loops.

**thread pool**, Persistent workers that sleep when idle and wake on demand, avoiding per-call thread creation.
