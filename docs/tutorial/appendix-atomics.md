# Appendix: Atomic Operations and Memory Ordering

**Prerequisites:** [Chapter 12: CPU Parallelism](12-cpu-parallelism.md#memory-ordering) (thread pool, futex wake/wait)

> After this appendix you can explain `std.atomic.Value`, memory ordering levels, and lock-free patterns in Agave.

Multi-threaded code coordinates shared state with **atomic operations**: indivisible CPU read-modify-write instructions that prevent race conditions.

## The Problem: Race Conditions

Without coordination, two threads reading and writing the same memory can interleave and corrupt data: both read a stale value, and the last write wins.

```mermaid
sequenceDiagram
    participant A as Thread A
    participant M as Memory (counter=0)
    participant B as Thread B

    A->>M: Read counter → 0
    B->>M: Read counter → 0
    Note over A,B: Both see 0 before either writes
    A->>M: Write counter = 0+1 = 1
    B->>M: Write counter = 0+1 = 1
    Note over M: Final value: 1 (expected: 2)
```

```text
# WRONG: race condition
counter: usize = 0

workerThread():
    counter += 1     # read counter, add 1, write back: 3 separate operations

# if 2 threads run workerThread() concurrently:
#   Thread A reads counter=0
#   Thread B reads counter=0   <- both read 0 before either writes
#   Thread A writes counter=1
#   Thread B writes counter=1  <- overwrites A's update
#   final value: 1 (expected: 2)
```

`counter += 1` is not atomic; it compiles to three instructions:

```asm
mov  r0, [counter]   ; Read
add  r0, 1           ; Modify
mov  [counter], r0   ; Write
```

Another thread can interleave between any two instructions and see inconsistent state.

## Atomic Operations

`std.atomic.Value(T)` provides hardware-atomic read-modify-write operations:

```text
counter = atomic.Value(usize).init(0)

workerThread():
    counter.fetchAdd(1, .monotonic)    # atomic increment

# guaranteed: 2 threads -> counter = 2
```

**Implementation:** [`src/thread_pool.zig`](../../src/thread_pool.zig) (`task_counter.fetchAdd(grain, .monotonic)`)

`fetchAdd` compiles to one hardware-atomic instruction (x86 `lock add`, ARM `ldadd`).

### Common Operations

```text
val = atomic.Value(u32).init(10)

old  = val.fetchAdd(5, .monotonic)     # returns old value, adds delta: old=10, val=15
old2 = val.fetchSub(3, .monotonic)     # returns old value, subtracts delta: old2=15, val=12

swapped = val.cmpxchgStrong(12, 20, .monotonic, .monotonic)
if swapped == null:
    ...   # swap succeeded: val=20
else:
    ...   # swap failed: val still 12, someone else changed it

current = val.load(.monotonic)         # atomic read
val.store(50, .monotonic)              # atomic write
```

## Memory Ordering

**Memory ordering** controls when writes become visible across threads. Stronger orders give stricter guarantees at higher CPU cost.

```mermaid
flowchart LR
    classDef setup     fill:#e2e5e8,stroke:#5f7480,color:#25333a
    classDef sync      fill:#d0dac9,stroke:#7d9b6a,color:#2f3f26
    classDef migration fill:#f9f3ea,stroke:#c4823a,color:#4a3116
    classDef success   fill:#a9ba9e,stroke:#5f7f4c,color:#1e2b18
    classDef danger    fill:#e8c3c3,stroke:#c05c5c,color:#4a1c1c
    classDef optional  fill:#d2bcb6,stroke:#a97f75,color:#3d2520

    Mon[".monotonic\nAtomic op only\nno ordering"]:::sync
    Acq[".acquire\nSee all writes\nbefore paired release"]:::setup
    Rel[".release\nPublish writes\nbefore this store"]:::setup
    AcqRel[".acq_rel\nBoth acquire\nand release"]:::optional
    Seq[".seq_cst\nGlobal total order\nall threads agree"]:::danger

    Mon -->|"+ load ordering"| Acq
    Mon -->|"+ store ordering"| Rel
    Acq -->|"+ store ordering"| AcqRel
    Rel -->|"+ load ordering"| AcqRel
    AcqRel -->|"+ global order"| Seq
```

### The Four Orders (Weakest to Strongest)

#### .monotonic: No Synchronization

Guarantees atomicity (no torn reads or writes) with **no** ordering relative to other operations. Use for independent counters where ordering does not matter.

```text
counter = atomic.Value(usize).init(0)

# Thread A
counter.fetchAdd(1, .monotonic)

# Thread B
val = counter.load(.monotonic)
# val could be 0 or 1: no guarantee when the write becomes visible
```

Thread-pool work assignment uses `.monotonic` because each thread claims an independent chunk with no ordering dependency:

```text
start = task_counter.fetchAdd(grain, .monotonic)
```

**Implementation:** [`src/thread_pool.zig`](../../src/thread_pool.zig) (`task_counter.fetchAdd`)

#### .acquire (Load) / .release (Store): Publish/Subscribe

Use `.release` (store) and `.acquire` (load) to hand off data between threads:

- **Release (store):** All writes before this store become visible before the store itself.
- **Acquire (load):** All writes before a paired release store are visible after this load.

```mermaid
sequenceDiagram
    participant P as Producer thread
    participant F as ready flag (atomic bool)
    participant C as Consumer thread

    P->>P: data[0..99] = compute(...)
    P->>F: store(true, .release)
    Note over P,F: Release fence: data writes<br/>guaranteed visible before flag flip
    C->>F: load(.acquire) → false, spin...
    C->>F: load(.acquire) → true
    Note over F,C: Acquire fence: consumer now<br/>sees all pre-release writes
    C->>C: process(data[0..99])  ✓ safe
```

```text
ready = atomic.Value(bool).init(false)
data: [100]u8

# producer thread
for i in 0..100:
    data[i] = compute(i)              # fill data
ready.store(true, .release)           # publish: data writes happen-before this store

# consumer thread
while not ready.load(.acquire): ()    # wait until ready
# now safe to read data: all writes are visible
for d in data:
    process(d)
```

If the consumer loads `ready=true` with `.acquire`, it is guaranteed to see the fully populated `data` array. In the thread pool, the main thread publishes task fields before bumping `generation`, and workers acquire them on wake:

```text
# main thread: publish work (simplified: real code also CASes `active`
# before writing task fields, and sets task_grain)
task_func = func
task_ctx = ctx
task_total = total
task_grain = effective_grain
task_counter.store(0, .release)
generation.fetchAdd(1, .release)      # all writes happen-before this
io.futexWake(u32, &generation.raw, n_workers)

# worker thread: subscribe
new_gen = generation.load(.acquire)   # see all writes before the release
if new_gen == local_gen: continue     # spurious wakeup
local_gen = new_gen
# safe to read task_func, task_ctx, task_total, task_grain
```

**Implementation:** [`src/thread_pool.zig`](../../src/thread_pool.zig) (dispatch and `workerLoop`)

#### .seq_cst: Sequential Consistency

All threads observe all `.seq_cst` operations in the **same global order**. It is the slowest order (requiring a full memory fence on most architectures) and is rarely needed; `.acquire`/`.release` suffices for most handoffs.

### Choosing Memory Ordering

| Use Case | Load | Store | Rationale |
| -------- | ---- | ----- | --------- |
| Simple counter | `.monotonic` | `.monotonic` | Atomicity only, no ordering |
| Work-stealing queue | `.acquire` | `.release` | Hand off work between threads |
| Shutdown flag | `.acquire` | `.release` | Cleanup happens-before shutdown is visible |
| Lock-free data structure | `.acquire` | `.release` | Synchronize structure updates |
| Total order (rare) | `.seq_cst` | `.seq_cst` | All threads agree on operation order |

Agave uses `.monotonic` for counters, `.acquire`/`.release` for handoff, and reserves `.seq_cst` for shutdown rendezvous and CAS claims.

## Real-World Examples from Agave

### Thread Pool Work Counter

```text
task_counter: atomic.Value(usize) = 0

doWork():
    func  = task_func or return
    ctx   = task_ctx or return
    total = task_total
    grain = task_grain

    loop:
        start = task_counter.fetchAdd(grain, .monotonic)
        if start >= total: break
        end = min(start + grain, total)
        func(ctx, start, end)
```

**Implementation:** [`src/thread_pool.zig`](../../src/thread_pool.zig) (`task_counter`, `doWork`)

`.monotonic` suffices because each thread claims an independent chunk with no cross-chunk data dependency or synchronization requirement.

### Generation Counter (Thread Wake-Up)

A futex (fast userspace mutex) lets sleeping threads block cheaply and wake on demand. Workers sleep while `generation` matches their local copy and wake when the main thread increments it.

```mermaid
sequenceDiagram
    participant Main as Main thread
    participant Gen as generation (atomic u32)
    participant W1 as Worker 1
    participant W2 as Worker 2

    Main->>Gen: write task_func, task_ctx, task_total
    Main->>Gen: fetchAdd(1, .release) → gen=1
    Main->>W1: futexWake (wake all workers)
    Main->>W2: futexWake

    Note over W1,W2: Workers were sleeping in<br/>futexWaitUncancelable(gen, expected=0)

    W1->>Gen: futexWait returns (gen changed)
    W1->>Gen: load(.acquire) → see all task fields
    W1->>W1: doWork() → chunk A

    W2->>Gen: futexWait returns
    W2->>Gen: load(.acquire) → see all task fields
    W2->>W2: doWork() → chunk B

    W1->>Main: active.fetchSub(1, .release)
    W2->>Main: active.fetchSub(1, .release)
    Note over Main: active==0 → all done, safe to read results
```

```text
generation: atomic.Value(u32) = 0

# main thread: post work
# CAS claims the pool atomically (0 -> n_workers); a concurrent parallelFor
# call falls back to running inline. active is set *before* task fields so
# workers can never start with stale state.
if active.cmpxchgStrong(0, n_workers, .seq_cst, .monotonic) is still_active:
    func(ctx, 0, total)          # concurrent call: run inline instead
    return

# post task fields (published to workers by the generation.fetchAdd release below)
task_func = func
task_ctx = ctx
task_total = total
task_grain = effective_grain
task_counter.store(0, .release)      # reset counter
generation.fetchAdd(1, .release)     # publish: all task fields valid
io.futexWake(u32, &generation.raw, n_workers)
```

**Implementation:** [`src/thread_pool.zig`](../../src/thread_pool.zig) (`active` CAS claim, dispatch)

`.release` publishes `task_func`, `task_ctx`, and `task_total` before workers see the generation bump; without it, workers could read stale task fields (undefined behavior).

```text
# worker thread: consume work
workerLoop(pool):
    local_gen: u32 = 0
    loop:
        pool.io.futexWaitUncancelable(u32, &pool.generation.raw, local_gen)
        new_gen = pool.generation.load(.acquire)   # see all task fields
        if new_gen != local_gen:
            local_gen = new_gen
            # Drain a posted batch even if deinit() already set shutdown;
            # parallelFor claimed active for each worker and waits for fetchSub.
            if pool.active.load(.acquire) != 0:
                pool.doWork()
                pool.active.fetchSub(1, .release)  # signal completion
        if pool.shutdown.load(.seq_cst) and pool.active.load(.seq_cst) == 0:
            return
```

**Implementation:** [`src/thread_pool.zig`](../../src/thread_pool.zig) (`workerLoop`)

`.acquire` ensures the worker sees all task-field writes that happened-before the main thread's `.release` store rather than partial state.

### Active Thread Counter

```mermaid
flowchart TD
    classDef setup     fill:#e2e5e8,stroke:#5f7480,color:#25333a
    classDef sync      fill:#d0dac9,stroke:#7d9b6a,color:#2f3f26
    classDef migration fill:#f9f3ea,stroke:#c4823a,color:#4a3116
    classDef success   fill:#a9ba9e,stroke:#5f7f4c,color:#1e2b18
    classDef danger    fill:#e8c3c3,stroke:#c05c5c,color:#4a1c1c
    classDef optional  fill:#d2bcb6,stroke:#a97f75,color:#3d2520

    subgraph Main["Main thread"]
        Dispatch["Dispatch work\nactive = n_workers\n(.acq_rel CAS)"]:::setup
        Spin{"active.load(.acquire)\n== 0?"}
        Hint["spinLoopHint()\nCPU pause / yield"]:::optional
        Done(["All worker output\nvisible, safe to read results"]):::success
    end

    subgraph Workers["Worker threads (run concurrently)"]
        W1["Worker 1\ndoWork() → chunk A\nwrites output buffer"]:::sync
        W2["Worker 2\ndoWork() → chunk B\nwrites output buffer"]:::sync
        WN["Worker N\ndoWork() → chunk N\nwrites output buffer"]:::sync
        Sub1["fetchSub(1, .release)\npublishes output writes"]:::migration
        Sub2["fetchSub(1, .release)\npublishes output writes"]:::migration
        SubN["fetchSub(1, .release)\npublishes output writes"]:::migration
    end

    Dispatch --> W1
    Dispatch --> W2
    Dispatch --> WN
    W1 --> Sub1
    W2 --> Sub2
    WN --> SubN
    Sub1 -->|"active decrements"| Spin
    Sub2 -->|"active decrements"| Spin
    SubN -->|"last decrement\nactive → 0"| Spin
    Spin -->|"no, still workers running"| Hint
    Hint --> Spin
    Spin -->|"yes, acquire fence\nsees all release writes"| Done
```

```text
active: atomic.Value(u32) = 0

# worker: signal completion
pool.active.fetchSub(1, .release)

# main thread: wait for completion
while pool.active.load(.acquire) != 0:
    atomic.spinLoopHint()
```

**Implementation:** [`src/thread_pool.zig`](../../src/thread_pool.zig) (`active`, spin-wait for completion)

`.release` on `fetchSub` publishes each worker's output-buffer writes; `.acquire` on `load` ensures the main thread sees them all once `active` reaches 0.

### Shutdown Flag

```text
shutdown: atomic.Value(bool) = false

# main thread: signal shutdown
shutdown.store(true, .release)
generation.fetchAdd(1, .release)
io.futexWake(u32, &generation.raw, n_workers)

# worker: check shutdown
if pool.shutdown.load(.acquire): return
```

**Implementation:** [`src/thread_pool.zig`](../../src/thread_pool.zig) (`shutdown`), [`src/server/scheduler.zig`](../../src/server/scheduler.zig) (`is_cancelled`, same store-release/load-acquire pattern for request cancellation)

`.release`/`.acquire` ensures cleanup (closing files, flushing buffers) happens-before shutdown becomes visible, giving workers a consistent view of state.

## Compare-and-Swap (CAS)

CAS updates a value only if it still matches what you last read (e.g., lock-free stack push):

```mermaid
flowchart TD
    classDef setup     fill:#e2e5e8,stroke:#5f7480,color:#25333a
    classDef sync      fill:#d0dac9,stroke:#7d9b6a,color:#2f3f26
    classDef migration fill:#f9f3ea,stroke:#c4823a,color:#4a3116
    classDef success   fill:#a9ba9e,stroke:#5f7f4c,color:#1e2b18
    classDef danger    fill:#e8c3c3,stroke:#c05c5c,color:#4a1c1c
    classDef optional  fill:#d2bcb6,stroke:#a97f75,color:#3d2520

    Start(["push: item to insert"]):::setup

    subgraph RetryLoop["CAS retry loop"]
        Read["Read head\n(.acquire)\ncurrent_head = self.head.load()"]:::sync
        Link["Link item into list\nitem.next = current_head"]:::migration
        CAS{"cmpxchgWeak\nhead == current_head?"}
        Success(["Return\nhead now points to item"]):::success
        Retry["Retry\nanother thread\nchanged head"]:::danger
    end

    Start --> Read
    Read --> Link
    Link --> CAS
    CAS -->|"yes, swap succeeds\n(.release publishes item.next)"| Success
    CAS -->|"no, spurious fail\nor concurrent push"| Retry
    Retry --> Read
```

```text
push(item):
    loop:
        current_head = head.load(.acquire)
        item.next = current_head

        # try to swap: if head still equals current_head, set it to item
        result = head.cmpxchgWeak(current_head, item,
                                   success_order = .release,   # publishes item.next
                                   failure_order = .acquire)    # see why it failed

        if result == null:
            return               # success: head was current_head, now it's item
        # failure: head changed, retry with the new head value
```

- **`cmpxchgWeak`**: May fail spuriously even when values match, but is faster on architectures like ARM. Use in retry loops.
- **`cmpxchgStrong`**: Fails only on mismatch, at slightly higher cost. Use for one-shot CAS.

## Spin Loop Hint

Hint the CPU during busy-wait loops so it does not burn 100% power at max frequency:

```text
while pool.active.load(.acquire) != 0:
    atomic.spinLoopHint()    # maps to `pause` (x86) or `yield` (ARM)
```

**Implementation:** [`src/thread_pool.zig`](../../src/thread_pool.zig) (spin-wait with `spinLoopHint`)

On x86, `pause` cuts power and yields execution resources to the sibling hyperthread; on ARM, `yield` hints the scheduler to switch threads. Cost is ~5-10 cycles per hint.

## Fence

An explicit memory barrier synchronizes non-atomic writes with atomic operations:

```text
atomic.fence(.release)     # all writes before this are visible
... some non-atomic write ...
atomic.fence(.acquire)     # all writes after this see prior writes
```

Rare example pairing a `.release` fence with a `.monotonic` store:

```text
# non-atomic writes
data[0] = 42
data[1] = 43

atomic.fence(.release)             # publish data writes

ready.store(true, .monotonic)      # signal ready (no need for release here, the fence did it)
```

Agave does not use fences; `.acquire`/`.release` on atomic operations is clearer and sufficient.

## Common Pitfalls

### Pitfall 1: Using Non-Atomic for Synchronization

```text
# WRONG: data race
flag: bool = false     # not atomic

# Thread A
data.fill()
flag = true             # write

# Thread B
if flag:                 # read
    data.process()       # may see partially-filled data
```

**Fix:** Use `std.atomic.Value(bool)` with proper ordering.

### Pitfall 2: Missing Acquire/Release

```text
# WRONG: missing release
counter = atomic.Value(usize).init(0)

# producer
data[0] = compute()
counter.store(1, .monotonic)      # should be .release

# consumer
if counter.load(.monotonic) == 1:  # should be .acquire
    process(data[0])                # may see stale data
```

**Fix:** Use `.release` on store and `.acquire` on load.

### Pitfall 3: Assuming Atomicity Without Explicit Atomic Type

```text
# WRONG: not atomic on all platforms
x: u64 = 0

# Thread A
x = 123        # may be two 32-bit stores on 32-bit platforms

# Thread B
val = x         # may read a torn value (high/low half from different writes)
```

**Fix:** Use `std.atomic.Value(u64)` for guaranteed atomicity.

### Pitfall 4: Overusing .seq_cst

```text
# WRONG: unnecessarily slow
counter = atomic.Value(usize).init(0)
counter.fetchAdd(1, .seq_cst)    # should be .monotonic
```

**Fix:** Use the weakest ordering that provides the required guarantees.

## Performance Characteristics

**Atomic operation cost** (Apple M4, approximate):

| Operation | Ordering | Latency | Throughput |
| --------- | -------- | ------- | ---------- |
| `load` | `.monotonic` | ~1 cycle | ~1 per cycle |
| `load` | `.acquire` | ~1-2 cycles | ~1 per cycle |
| `store` | `.monotonic` | ~1 cycle | ~1 per cycle |
| `store` | `.release` | ~1-3 cycles | ~0.5 per cycle |
| `fetchAdd` | `.monotonic` | ~5 cycles | ~1 per 3 cycles |
| `fetchAdd` | `.acquire`/`.release` | ~10 cycles | ~1 per 5 cycles |
| `cmpxchgWeak` | `.monotonic` | ~10 cycles | ~1 per 10 cycles |
| `cmpxchgWeak` | `.release` | ~15 cycles | ~1 per 15 cycles |
| Non-atomic load/store | N/A | ~1 cycle | ~2 per cycle |

Atomics are 1-10× slower than non-atomic ops (and slower still under stronger orderings), though still single-digit nanoseconds. Use them for thread synchronization and infrequent counters; avoid them on hot-path per-element work (use SIMD instead).

## Best Practices

1. Start with `.monotonic`; upgrade to `.acquire`/`.release` only when ordering is needed.
2. Avoid `.seq_cst` unless you can justify total global ordering.
3. Pair `.release` stores with `.acquire` loads for data handoff.
4. Keep thread-local data non-atomic.
5. Profile before optimizing; atomics are rarely the bottleneck.

## Testing for Race Conditions

**ThreadSanitizer (TSan)** detects runtime data races (run it in CI once `-Dsanitize-thread` is added to `build.zig`):

```bash
# Note: -Dsanitize-thread is not currently in build.zig: it would need to be
# added as a build option before TSan can be used. The standard way to run
# tests is `zig build test`, which produces zig-out/bin/agave-unit-test.
zig build test

# If TSan support is added to build.zig in the future:
# zig build test -Dsanitize-thread
# ./zig-out/bin/agave-unit-test

# Output if race detected:
# WARNING: ThreadSanitizer: data race
#   Write of size 8 at 0x7b0400000000 by thread T2:
#     #0 workerThread thread_pool.zig:123
#   Previous read of size 8 at 0x7b0400000000 by thread T1:
#     #0 doWork thread_pool.zig:115
```

---

**In the code:** [src/thread_pool.zig](../../src/thread_pool.zig) (thread-pool synchronization), [src/server/scheduler.zig](../../src/server/scheduler.zig) (atomic cancellation flag)

**Related:** [Chapter 12: CPU Parallelism](12-cpu-parallelism.md#memory-ordering), [Zig std.atomic documentation](https://ziglang.org/documentation/master/std/#std.atomic)

**Back:** [Appendix: Profiling and Debugging ←](appendix-profiling.md)

---

## Glossary

- **`.acquire`**: Load ordering ensuring all writes before a paired `.release` store are visible after the load.
- **`.monotonic`**: Weakest atomic ordering; guarantees atomicity without cross-thread ordering of surrounding memory.
- **`.release`**: Store ordering ensuring all prior writes become visible before this store.
- **`.seq_cst` (sequential consistency)**: Strongest ordering; all threads observe all operations in one global order (slowest, rarely needed).
- **atomic operation**: Indivisible CPU read-modify-write instruction preventing race conditions.
- **CAS (Compare-And-Swap)**: Atomic update that writes a new value only if the current value matches an expected one.
- **`cmpxchgStrong`**: CAS variant that fails only on value mismatch; used for one-shot CAS.
- **`cmpxchgWeak`**: CAS variant that may fail spuriously; faster on ARM, suited to retry loops.
- **fence**: Explicit memory barrier ordering non-atomic writes relative to atomic operations.
- **futex (fast userspace mutex)**: Kernel primitive letting threads sleep cheaply until a memory word changes.
- **hyperthreading**: Intel simultaneous multithreading sharing one physical core's execution units across two logical cores.
- **race condition**: Data corruption from uncoordinated concurrent reads and writes to the same memory.
- **`spinLoopHint`**: CPU hint (`pause` on x86, `yield` on ARM) reducing power in busy-wait loops.
- **`std.atomic.Value(T)`**: Zig wrapper providing load, store, `fetchAdd`, and CAS with explicit ordering.
- **torn read/write**: Partially updated value observed when a multi-byte access splits across multiple CPU operations.
