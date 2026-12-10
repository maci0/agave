# Appendix: Compile-Time Optimization

**Prerequisites:** [Chapter 4: Quantization](04-quantization.md) (dequantization LUTs), [Chapter 9: CPU SIMD Optimization](09-cpu-simd-optimization.md#real-world-example-rmsnorm) (comptime-specialized kernels)

> After this appendix you can explain `comptime` dispatch, `@embedFile`, lookup tables, and `inline else` tagged-union expansion.

Zig's `comptime` executes code at compile time, emitting specialized runtime code with zero overhead. Agave uses it for lookup tables, feature detection, and type-specialized dispatch.

## comptime Basics

`comptime` evaluates an expression during compilation and bakes the resulting constant into the binary.

```mermaid
flowchart LR
    classDef setup     fill:#e2e5e8,stroke:#5f7480,color:#25333a
    classDef sync      fill:#d0dac9,stroke:#7d9b6a,color:#2f3f26
    classDef migration fill:#f9f3ea,stroke:#c4823a,color:#4a3116
    classDef success   fill:#a9ba9e,stroke:#5f7f4c,color:#1e2b18
    classDef danger    fill:#e8c3c3,stroke:#c05c5c,color:#4a1c1c
    classDef optional  fill:#d2bcb6,stroke:#a97f75,color:#3d2520

    Source["Source Code\n(comptime expression)"]:::setup
    Compiler["Zig Compiler\n(compile time)"]:::sync
    Value["Constant Value\nbaked into binary"]:::migration
    Binary["Executable Binary\n(.rodata section)"]:::success
    Runtime["Runtime\n(user runs program)"]:::setup
    Result["Instant result\n(no computation)"]:::success

    Source --> Compiler
    Compiler --> Value
    Value --> Binary
    Runtime --> Binary
    Binary --> Result

    subgraph CompilePhase["Compile Phase (your machine, once)"]
        Source
        Compiler
        Value
    end

    subgraph RunPhase["Run Phase (user's machine, many times)"]
        Runtime
        Binary
        Result
    end

```

```text
table_size = 256                    # regular constant
doubled = comptime(table_size * 2)  # computed at compile time -> 512

# the binary contains the value 512, not the multiplication
```

**Use cases:** lookup tables, target feature detection, type-level computation, and format-string validation.

## Lookup Tables

Pre-computing tables at compile time eliminates runtime arithmetic.

```mermaid
flowchart TD
    classDef setup     fill:#e2e5e8,stroke:#5f7480,color:#25333a
    classDef sync      fill:#d0dac9,stroke:#7d9b6a,color:#2f3f26
    classDef migration fill:#f9f3ea,stroke:#c4823a,color:#4a3116
    classDef success   fill:#a9ba9e,stroke:#5f7f4c,color:#1e2b18
    classDef danger    fill:#e8c3c3,stroke:#c05c5c,color:#4a1c1c
    classDef optional  fill:#d2bcb6,stroke:#a97f75,color:#3d2520

    NaiveInput["8-bit FP8 value\n(e.g. 0xA7)"]:::setup
    NaiveOps["Runtime: extract bits,\nbranch, pow(), multiply\n~30 instructions"]:::danger
    NaiveOut["f32 result"]:::migration

    ComptimeLoop["Compiler: loop 0..256\nfp8e4m3Compute(i)"]:::sync
    LUT["[256]f32 table\nin .rodata\n(1 KB)"]:::migration
    FastInput["8-bit FP8 value\n(e.g. 0xA7)"]:::setup
    LUTLookup["Runtime: array[val]\n1 instruction"]:::sync
    FastOut["f32 result"]:::success

    NaiveInput --> NaiveOps
    NaiveOps --> NaiveOut

    ComptimeLoop --> LUT
    LUT --> LUTLookup
    FastInput --> LUTLookup
    LUTLookup --> FastOut

    subgraph Naive["Naive (runtime per call)"]
        NaiveInput
        NaiveOps
        NaiveOut
    end

    subgraph LUTPath["LUT (comptime table, runtime lookup)"]
        ComptimeLoop
        LUT
        FastInput
        LUTLookup
        FastOut
    end

```

### FP8 E4M3 Dequantization Table

Runtime conversion costs ~20-30 instructions per call (bit shifts, branches, float arithmetic, `pow()`):

```text
fp8e4m3ToF32(val):                    # naive, runtime conversion
    sign = (val >> 7) & 1
    exp  = (val >> 3) & 0xF
    mant = val & 0x7

    bias = 7
    sign_mult = sign == 1 ? -1.0 : 1.0

    if exp == 0:                      # subnormal
        return sign_mult * (mant / 8.0) * 2^(1 - bias)
    else:                             # normal
        frac = 1.0 + (mant / 8.0)
        return sign_mult * frac * 2^(exp - bias)
```

A comptime lookup table cuts this to 1 instruction (a `.rodata` load), speeding up dequantization 20-30× and saving ~5-10% total GEMV time:

```text
# build the 256-entry lookup table at compile time
fp8e4m3_lut: [256]f32 = comptime {
    for i in 0..256:
        table[i] = fp8e4m3Compute(i)     # computed once, at compile time
    return table
}

# runtime dequantization is a single array lookup
fp8e4m3ToF32(val):
    return fp8e4m3_lut[val]
```

**Implementation:** [`src/ops/quant.zig`](../../src/ops/quant.zig) (`fp8e4m3_lut`, `fp8e4m3ToF32`)

### comptime Block Syntax

```text
table: [N]T = comptime {
    ... compute result ...
    return result           # returns from the comptime block
}
```

In Zig, a labeled block (`blk:`) returns a value with `break :blk value`; the entire block runs at compile time, making `result` a compile-time constant.

### IQ4_NL Dequantization Table

**IQ4_NL** uses non-linear quantization (fine steps near zero, coarse steps for large magnitudes) for better accuracy than linear Q4, stored as a fixed table rather than computed at runtime:

```text
iq4nl_table: [16]i8 = [
    -127, -104, -83, -65, -49, -35, -22, -10,
    1, 13, 25, 38, 53, 69, 89, 113,
]

# usage (callers index the table directly):
# val = iq4nl_table[nibble] * scale
```

**Implementation:** [`src/ops/quant.zig`](../../src/ops/quant.zig) (`iq4nl_table`, `test "iq4nl_table"`)

Length and strict monotonicity are verified by a unit test (`zig build test`), not a `comptime` assert, so a normal `zig build` will not catch a malformed table:

```text
test "iq4nl_table":
    expect(iq4nl_table.len == 16)
    for i in 1..16:
        expect(iq4nl_table[i] > iq4nl_table[i - 1])   # strictly monotonic
```

## Feature Detection

Zig's `builtin` module exposes target platform details at comptime.

```mermaid
flowchart LR
    classDef setup     fill:#e2e5e8,stroke:#5f7480,color:#25333a
    classDef sync      fill:#d0dac9,stroke:#7d9b6a,color:#2f3f26
    classDef migration fill:#f9f3ea,stroke:#c4823a,color:#4a3116
    classDef success   fill:#a9ba9e,stroke:#5f7f4c,color:#1e2b18
    classDef danger    fill:#e8c3c3,stroke:#c05c5c,color:#4a1c1c
    classDef optional  fill:#d2bcb6,stroke:#a97f75,color:#3d2520

    BuildCmd["zig build\n-Dtarget=aarch64-macos"]:::setup
    Builtin["builtin.os.tag\nbuiltin.cpu.arch\nbuild_options.*"]:::migration
    MetalBranch["MetalBackend\ncompiled in"]:::sync
    VulkanBranch["VulkanBackend\ncompiled in"]:::sync
    CPUBranch["CpuBackend\ncompiled in"]:::sync
    Binary["macOS Binary\n(Metal only,\nLinux code absent)"]:::success
    LinuxBin["Linux Binary\n(Vulkan only,\nMetal code absent)"]:::success
    CPUBin["Other Binary\n(CPU fallback)"]:::success

    BuildCmd --> Builtin
    Builtin --> MacOS{{"os == .macos?"}}
    MacOS -- yes --> MetalBranch
    MacOS -- no --> Linux{{"os == .linux?"}}
    Linux -- yes --> VulkanBranch
    Linux -- no --> CPUBranch

    MetalBranch --> Binary
    VulkanBranch --> LinuxBin
    CPUBranch --> CPUBin

    subgraph CompileTime["Compile Time: dead code eliminated"]
        MacOS
        Linux
        MetalBranch
        VulkanBranch
        CPUBranch
    end

```

### Target OS Detection

```text
initBackend():
    if comptime(os == macos):
        return Backend.metal(MetalBackend.init())
    else if comptime(os == linux):
        return Backend.vulkan(VulkanBackend.init())
    else:
        return Backend.cpu(CpuBackend.init())
```

**Implementation:** [`src/backend/backend.zig`](../../src/backend/backend.zig) (backend selection dispatcher)

Dead code elimination emits only the active target branch; a macOS build omits the Linux and CPU branches entirely.

### CPU Feature Detection

```text
has_avx2 = comptime(cpu.features.isEnabled(x86.Feature.avx2))

gemv(...):
    if comptime(has_avx2):
        gemvAVX2(...)      # 256-bit SIMD
    else:
        gemvSSE2(...)      # 128-bit SIMD fallback
```

**Implementation:** [`src/ops/math.zig`](../../src/ops/math.zig) (comptime SIMD width dispatch)

The compiler resolves CPU features from `-mcpu` or the target triple at build time, avoiding runtime detection overhead.

### Build Options

```text
# build.zig
backend_options.addOption(bool, "enable_metal", true)
backend_options.addOption(bool, "enable_cuda", false)

# backend.zig
MetalBackend = build_options.enable_metal
    ? import("metal.zig").MetalBackend
    : NullBackend
```

**Implementation:** [`build.zig`](../../build.zig) (`-Denable-<model>` / backend toggles), [`src/backend/backend.zig`](../../src/backend/backend.zig) (`build_options` gated imports)

When `enable_metal=false`, `@import("metal.zig")` is never evaluated, cutting compile time and binary size.

## @embedFile for Kernel Source

`@embedFile` embeds shader source or bytecode directly into the binary at compile time.

```mermaid
flowchart LR
    classDef setup     fill:#e2e5e8,stroke:#5f7480,color:#25333a
    classDef sync      fill:#d0dac9,stroke:#7d9b6a,color:#2f3f26
    classDef migration fill:#f9f3ea,stroke:#c4823a,color:#4a3116
    classDef success   fill:#a9ba9e,stroke:#5f7f4c,color:#1e2b18
    classDef danger    fill:#e8c3c3,stroke:#c05c5c,color:#4a1c1c
    classDef optional  fill:#d2bcb6,stroke:#a97f75,color:#3d2520

    MSL1["common.metal\n(MSL source)"]:::setup
    MSL2["elementwise.metal\n(MSL source)"]:::setup
    MSL3["gemv.metal\n(MSL source)"]:::setup
    MSLN["... (14 more .metal files)"]:::setup
    SPV["gemv.spv\n(SPIR-V binary)"]:::setup
    EF["@embedFile\n(compile step)"]:::sync
    EF2["@embedFile\n(compile step)"]:::sync
    Concat["++ concatenation\n(zero-cost, compile time)"]:::sync
    ROData[".rodata section\nin binary\n([]const u8 pointer)"]:::migration
    ROData2[".rodata section\nin binary\n([]const u8 pointer)"]:::migration
    Init["MetalBackend.init()\nnewLibraryWithSource(src)\n(driver compiles to GPU bytecode)"]:::success
    Init2["VulkanBackend.init()\ncreateShaderModule(code)\n(SPIR-V loaded directly)"]:::success

    MSL1 --> EF
    MSL2 --> EF
    MSL3 --> EF
    MSLN --> EF
    SPV  --> EF2

    EF  --> Concat
    Concat --> ROData
    EF2 --> ROData2

    ROData  --> Init
    ROData2 --> Init2

    subgraph SourceFiles["Source Files (on disk, compile time only)"]
        MSL1
        MSL2
        MSL3
        MSLN
        SPV
    end

    subgraph CompileStep["Zig Compiler"]
        EF
        EF2
        Concat
    end

    subgraph Binary["Agave Binary (.rodata, no external files needed)"]
        ROData
        ROData2
    end

    subgraph Runtime["Runtime (zero file I/O)"]
        Init
        Init2
    end
```

### Metal Shader Embedding

```text
# concatenate all MSL files at compile time (17 files total: common, elementwise,
# norm, rope, gemv, gemm, sdpa, sdpa_tree, deltanet, gemv_tiled, megakernel,
# mega_common, and 5 per-model megakernel variants)
msl_source = embedFile("common.metal")
    ++ embedFile("elementwise.metal")
    ++ embedFile("norm.metal")
    ++ ... (14 more .metal files)

init():
    # compile MSL source at runtime (driver compiles to GPU bytecode)
    library = device.newLibraryWithSource(msl_source)
    ...
```

**Implementation:** [`src/backend/metal.zig`](../../src/backend/metal.zig) (`msl_source` concatenation of all 17 embedded `.metal` files)

Compile-time `++` merges all 17 files into one constant string at zero runtime cost, shipping a single binary with no runtime `std.fs.cwd().openFile()`. By contrast, runtime loading requires distributing shader files alongside the binary, resolving working-directory paths, allocating and reading at startup, and handling missing-file or permission errors:

```text
# BAD: runtime file I/O
file = open("shaders/gemv.metal")
defer close(file)
source = readAll(file)
defer free(source)
```

### SPIR-V Binary Embedding

Vulkan embeds pre-compiled SPIR-V bytecode (`@embedFile` handles arbitrary binary data, not just text):

```text
gemv_spirv = embedFile("gemv.spv")

init():
    shader_module = vk.createShaderModule(device, code = gemv_spirv)
    ...
```

**Implementation:** [`src/backend/vulkan.zig`](../../src/backend/vulkan.zig) (`@embedFile` for pre-compiled SPIR-V)

## Type-Specialized Functions

Comptime parameters specialize functions per type during compilation.

### Generic Dequantization

```text
dequantize(comptime T, quant, output):
    switch T:
        Q4_0 -> dequantizeQ4_0(quant, output)
        Q8_0 -> dequantizeQ8_0(quant, output)
        BF16 -> dequantizeBF16(quant, output)
        else -> compileError("unsupported quantization type")

# usage: dequantize(Q4_0, quant_data, f32_output)
# compiles down to a direct call to dequantizeQ4_0, no switch at runtime
```

**Implementation:** [`src/ops/quant.zig`](../../src/ops/quant.zig) (comptime-dispatched dequantization per format)

The `switch` resolves at compile time with no runtime dispatch; only the matched function is called.

```mermaid
flowchart TD
    classDef setup     fill:#e2e5e8,stroke:#5f7480,color:#25333a
    classDef sync      fill:#d0dac9,stroke:#7d9b6a,color:#2f3f26
    classDef migration fill:#f9f3ea,stroke:#c4823a,color:#4a3116
    classDef success   fill:#a9ba9e,stroke:#5f7f4c,color:#1e2b18
    classDef danger    fill:#e8c3c3,stroke:#c05c5c,color:#4a1c1c
    classDef optional  fill:#d2bcb6,stroke:#a97f75,color:#3d2520

    Generic["dequantize(comptime T: type, ...)\ngeneric call site"]:::setup
    Q4["T == Q4_0\n→ dequantizeQ4_0()\nmonomorphized copy"]:::sync
    Q8["T == Q8_0\n→ dequantizeQ8_0()\nmonomorphized copy"]:::sync
    BF["T == BF16\n→ dequantizeBF16()\nmonomorphized copy"]:::sync
    ERR["T == other\n→ @compileError()\nhalts compilation"]:::danger
    BQ4["dequantizeQ4_0\n(direct call, inlined)"]:::success
    BQ8["dequantizeQ8_0\n(direct call, inlined)"]:::success
    BBF["dequantizeBF16\n(direct call, inlined)"]:::success

    subgraph CompileTime["Compiler, resolved at compile time (T is known)"]
        direction LR
        SW{"switch T"}
        Q4
        Q8
        BF
        ERR
        SW --> Q4 & Q8 & BF & ERR
    end

    subgraph Binary["Binary, only called variant present"]
        BQ4
        BQ8
        BBF
    end

    Generic --> SW
    Q4 --> BQ4
    Q8 --> BQ8
    BF --> BBF
```

### Tagged Union Dispatch (inline else)

```text
Backend: union(cpu, metal, vulkan, cuda, rocm, webgpu)

    gemv(self, ...):
        switch self:
            inline else -> |be| be.gemv(...)     # expands to one case per variant
```

This expands at compile time to one branch per union variant:

```text
# expands to:
switch self:
    cpu    -> |be| be.gemv(...)
    metal  -> |be| be.gemv(...)
    vulkan -> |be| be.gemv(...)
    cuda   -> |be| be.gemv(...)
    rocm   -> |be| be.gemv(...)
    webgpu -> |be| be.gemv(...)
```

**Implementation:** [`src/backend/backend.zig`](../../src/backend/backend.zig) (`inline else` tagged-union dispatch)

Because every call target is statically known, the compiler can inline them without function-pointer indirection.

```mermaid
flowchart TD
    classDef setup     fill:#e2e5e8,stroke:#5f7480,color:#25333a
    classDef sync      fill:#d0dac9,stroke:#7d9b6a,color:#2f3f26
    classDef migration fill:#f9f3ea,stroke:#c4823a,color:#4a3116
    classDef success   fill:#a9ba9e,stroke:#5f7f4c,color:#1e2b18
    classDef danger    fill:#e8c3c3,stroke:#c05c5c,color:#4a1c1c
    classDef optional  fill:#d2bcb6,stroke:#a97f75,color:#3d2520

    Call["backend.gemv(args)\n(call site in model code)"]:::setup
    IE_Tag["read union tag\n(cheap branch)"]:::migration
    IE_CPU["tag == .cpu\nCpuBackend.gemv(args)\n(inlined by compiler)"]:::sync
    IE_Metal["tag == .metal\nMetalBackend.gemv(args)\n(inlined by compiler)"]:::sync
    IE_Vulkan["tag == .vulkan\nVulkanBackend.gemv(args)\n(inlined by compiler)"]:::sync
    VT_Ptr["load vtable pointer\nfrom object header"]:::danger
    VT_Offset["add method offset\n(e.g. +8 bytes for gemv)"]:::danger
    VT_Load["load function pointer\nfrom vtable memory"]:::danger
    VT_Call["indirect call\nvia register\n(branch predictor miss risk)"]:::danger
    Res1["direct kernel code\n(zero indirection)"]:::success
    Res2["kernel code\n(1 indirect branch)"]:::migration

    subgraph InlineElse["inline else dispatch (Zig)"]
        direction TB
        IE_Tag
        IE_CPU
        IE_Metal
        IE_Vulkan
        IE_Tag --> IE_CPU & IE_Metal & IE_Vulkan
    end

    subgraph VTable["vtable dispatch (C++ / runtime)"]
        direction TB
        VT_Ptr
        VT_Offset
        VT_Load
        VT_Call
        VT_Ptr --> VT_Offset --> VT_Load --> VT_Call
    end

    Call --> IE_Tag
    Call --> VT_Ptr

    IE_CPU --> Res1
    IE_Metal --> Res1
    IE_Vulkan --> Res1
    VT_Call --> Res2
```

## Format String Validation

Zig validates format strings and argument types at compile time:

```text
# GOOD: format string validated at compile time
log.info("Temperature: {d}, Tokens: {d}", [temp, n_tokens])

# BAD: wrong number of arguments -> compile error
log.info("Temperature: {d}, Tokens: {d}", [temp])
# error: expected 2 format arguments, found 1

# BAD: wrong type specifier -> compile error
log.info("Temperature: {d}", ["0.5"])
# error: cannot format string with 'd' (expected number)
```

In C, mismatched arguments fail only at runtime with a crash or garbage output:

```c
printf("Temperature: %d, Tokens: %d\n", temp);  // Runtime crash or garbage
```

## Comptime Assertions

Validate layout and type invariants at compile time so violations halt the build.

```mermaid
flowchart TD
    classDef setup     fill:#e2e5e8,stroke:#5f7480,color:#25333a
    classDef sync      fill:#d0dac9,stroke:#7d9b6a,color:#2f3f26
    classDef migration fill:#f9f3ea,stroke:#c4823a,color:#4a3116
    classDef success   fill:#a9ba9e,stroke:#5f7f4c,color:#1e2b18
    classDef danger    fill:#e8c3c3,stroke:#c05c5c,color:#4a1c1c
    classDef optional  fill:#d2bcb6,stroke:#a97f75,color:#3d2520

    CA_Eval["evaluate condition\nat compile time"]:::sync
    CA_Silent["(nothing emitted)\nbinary produced normally"]:::success
    CA_Fail["compile error\n'assertion failed'\nbuild stops immediately\nno binary produced"]:::danger
    RA_Eval["evaluate condition\nat runtime"]:::sync
    RA_Silent["execution continues"]:::success
    RA_Fail["@panic / illegal instruction\nprocess crashes\n(only in Debug/ReleaseSafe)"]:::danger
    note1["user never sees bad binary"]:::success
    note2["may ship silently in ReleaseFast"]:::optional

    subgraph ComptimeAssert["comptime { std.debug.assert(cond) }"]
        direction TB
        CA_Eval
        CA_Pass{"condition\ntrue?"}
        CA_Silent
        CA_Fail
        CA_Eval --> CA_Pass
        CA_Pass -- yes --> CA_Silent
        CA_Pass -- no --> CA_Fail
    end

    subgraph RuntimeAssert["std.debug.assert(cond) at runtime"]
        direction TB
        RA_Eval
        RA_Pass{"condition\ntrue?"}
        RA_Silent
        RA_Fail
        RA_Eval --> RA_Pass
        RA_Pass -- yes --> RA_Silent
        RA_Pass -- no --> RA_Fail
    end

    CA_Fail -. "catches bug before\nshipping any binary" .-> note1
    RA_Fail -. "caught only if\ntest covers that path" .-> note2
```

### Array Size Validation

```text
quant_block_elems = 32
Q4_0_Block: extern struct { scale: f16, quants: [16]u8 }   # 16 bytes = 32 nibbles

comptime:
    assert(sizeOf(Q4_0_Block) == 18)      # 2 + 16 = 18 bytes
    assert(16 * 2 == quant_block_elems)   # 16 bytes x 2 nibbles/byte
```

**Implementation:** [`src/ops/quant.zig`](../../src/ops/quant.zig) (`q4_0_block_bytes = 18`: 2-byte scale + 16 bytes of nibbles)

Changing `quants` to `[15]u8` fails compilation immediately.

### Alignment Validation

```text
comptime:
    assert(alignOf(KVCache) == 64)   # must be cache-line aligned
```

### Type Size Checks

```text
comptime:
    assert(sizeOf(f32) == 4)
    assert(sizeOf(bf16) == 2)
    assert(sizeOf(V8) == 32)   # 8 x f32
```

**Implementation:** [`src/ops/math.zig`](../../src/ops/math.zig) (`V8` vector type and comptime size checks)

If a target platform has unexpected primitive sizes, compilation fails instead of silently corrupting data at runtime.

## Practical Examples

### MXFP4 Lookup Table

```text
# MXFP4 uses E2M1 format (2-bit exponent, 1-bit mantissa)
# 4-bit nibble -> 16 possible values, stored as a literal constant table
mxfp4Lookup(nibble):
    table = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
             -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0]
    return table[nibble & 0xF]

# for the scaled variant (nibble value x block scale), see nvfp4Dequant.
# the mantissa term for E2M1 is 0.5 * mant (not 1.0 * mant):
#   mant=0 -> 0.0 addend, mant=1 -> 0.5 addend, giving 1.0 and 1.5 for normal values
```

**Implementation:** [`src/ops/quant.zig`](../../src/ops/quant.zig) (`mxfp4Lookup`, `nvfp4Dequant`)

`mxfp4Lookup` maps a nibble to its base value through a local literal table (no module-level symbol); `nvfp4Dequant` multiplies that result by a block scale.

### Quantization Block Sizes

Named module-level constants in `backend.zig` expose block byte sizes at comptime with no call overhead:

```text
q4_0_block_bytes: usize = 18    # 2-byte scale + 16 bytes of nibbles
q8_0_block_bytes: usize = 34    # 2-byte scale + 32 bytes of i8 values
q4_k_block_bytes: usize = 144
q6_k_block_bytes: usize = 210
...
```

Callers reference them directly:

```text
bytes_per_block = backend.q4_0_block_bytes    # 18
num_blocks = ceilDiv(total_bytes, backend.q4_0_block_bytes)
```

**Implementation:** [`src/backend/backend.zig`](../../src/backend/backend.zig) (`q4_0_block_bytes` and per-format block-byte constants)

## Performance Impact

**FP8 dequantization** (measured on Apple M4):

| Method | Cycles/call | Speedup |
| ------ | ----------- | ------- |
| Runtime computation | ~30 cycles | 1× |
| Comptime LUT | ~1 cycle | 30× |

**Binary size impact:**

| Feature | Binary size increase |
| ------- | -------------------- |
| FP8 E4M3 LUT (256 × 4 bytes) | +1 KB |
| MXFP4 LUT (16 × 4 bytes) | +64 bytes |
| IQ4_NL LUT (16 × 1 byte) | +16 bytes |
| Embedded Metal shaders (~278 KB source) | +278 KB |

These trade a small binary-size increase for faster runtime execution.

## Common Patterns

### Conditional Compilation

```text
use_simd = comptime(cpu.arch == x86_64 or cpu.arch == aarch64)

dotProduct(a, b):
    if comptime(use_simd):
        return dotProductSIMD(a, b)
    else:
        return dotProductScalar(a, b)
```

**Implementation:** [`src/backend/kernels/cpu/gemv*.zig`](../../src/backend/kernels/cpu/) (SIMD-vectorized accumulation patterns)

### Type-Generic Containers

```text
RingBuffer(comptime T, comptime size):
    return struct:
        data: [size]T
        head: usize = 0

        push(item):
            data[head] = item
            head = (head + 1) % size

# usage:
conv_state = RingBuffer(f32, 4).init()   # 4-element f32 ring buffer
```

**Implementation:** `causalConv1dSilu` in [`src/ops/ssm.zig`](../../src/ops/ssm.zig)

Each instantiation (`RingBuffer(f32, 4)`, `RingBuffer(u32, 8)`) generates separate specialized code.

### Compile-Time String Manipulation

```text
kernel_name = "gemv_" ++ dtype_name    # comptime string concat

loadKernel(comptime dtype):
    name = comptime(kernelName(dtype))   # e.g. "gemv_q4_0"
    return library.newFunctionWithName(name)

kernelName(comptime dtype):
    return "gemv_" ++ tagName(dtype)     # "gemv_" + "q4_0" -> "gemv_q4_0"
```

**Implementation:** [`src/backend/metal.zig`](../../src/backend/metal.zig) (comptime kernel name construction for pipeline lookup)

## Anti-Patterns

### Don't Overuse comptime

Avoid redundant `comptime` on plain literals:

```text
temperature = comptime 0.7    # pointless, it's already a constant
```

Use `const` instead:

```text
temperature: f32 = 0.7
```

### Don't Compute Heavy Things at Comptime

Large comptime loops can turn second-long builds into minutes:

```text
huge_table = comptime {
    for i in 0..1_000_000:
        table[i] = expensiveComputation(i)   # runs at compile time
    return table
}
```

Generate large tables offline with a script checked into the repo, or load them at runtime.

### Don't Use comptime for Mutable State

`comptime` produces constants, not mutable runtime state:

```text
comptime_counter: usize = 0   # error: comptime variables can't be var

getNextId():
    comptime:
        comptime_counter += 1   # error: comptime mutation not allowed
        return comptime_counter
```

## Best Practices

1. Use `comptime` for small (<10 KB), frequently accessed lookup tables.
2. Use `comptime` feature detection to eliminate dead code.
3. Embed shipped resources with `@embedFile`.
4. Validate invariants with `comptime` assertions.
5. Use `const` or runtime parameters for runtime configuration.

## Gotchas

- **Verification only protects what you attach it to.** `iq4nl_table` is checked by a unit test and `Q4_0_Block` by a `comptime` assert. New lookup tables and packed structs receive neither check automatically; add an explicit test or `comptime { std.debug.assert(...) }` for each one.

---

**In the code:** [src/ops/quant.zig](../../src/ops/quant.zig) (fp8e4m3_lut, iq4nl_table), [src/backend/metal.zig](../../src/backend/metal.zig) (@embedFile for MSL shaders), [src/backend/backend.zig](../../src/backend/backend.zig) (inline else dispatch), [build.zig](../../build.zig) (build_options)

**Related:** [Zig Language Reference, comptime](https://ziglang.org/documentation/master/#comptime), [Chapter 9: CPU SIMD Optimization](09-cpu-simd-optimization.md#real-world-example-rmsnorm) (uses comptime LUTs)

**Next:** [Appendix: Profiling and Debugging →](appendix-profiling.md) | **Back:** [Appendix: Mathematical Operations ←](appendix-math.md)

---

## Glossary

- **`@compileError`**: Zig builtin that halts compilation with a custom error message.
- **`@embedFile`**: Zig builtin that reads a file at compile time and embeds its bytes as a constant in `.rodata`.
- **`build_options`**: Compile-time configuration values defined in `build.zig` and imported via `@import("build_options")`.
- **`comptime`**: Zig's compile-time execution model; evaluated results are baked into the binary.
- **comptime assertion**: A `std.debug.assert()` evaluated at compile time whose failure halts the build.
- **conditional compilation**: Selecting code paths via comptime OS, CPU, or build checks so only active paths compile.
- **dead code elimination**: Compiler removal of unreachable branches, reducing binary size.
- **`inline else`**: Switch pattern that expands at compile time into one branch per tagged-union variant, allowing inlining without vtable dispatch.
- **`IQ4_NL`**: 4-bit non-linear quantization format using 16 non-uniformly spaced dequantization values.
- **lookup table (LUT)**: Pre-computed array indexed by a runtime value to replace arithmetic.
- **monomorphized**: Generic function duplicated per instantiated type into separate specialized copies.
- **`.rodata`**: Read-only data section of an executable holding compile-time constants and embedded files.
