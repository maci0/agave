//! Build configuration for Agave, LLM inference engine.
//! Targets: ReleaseFast (agave), ReleaseSafe (agave-debug), WASM (agave.wasm),
//! CUDA PTX kernels (zig build ptx), ROCm AMDGCN kernels (zig build amdgcn),
//! micro-benchmarks (zig build bench).

const std = @import("std");
const builtin = @import("builtin");
/// Product SemVer from build.zig.zon; injected into binaries via build_options.version.
const package_version: []const u8 = @import("build.zig.zon").version;

pub fn build(b: *std.Build) void {
    // Exact pin (.zigversion), not only build.zig.zon minimum_zig_version.
    // A newer compiler passes the minimum and then fails later with a parse error.
    const pinned_zig = std.mem.trim(u8, @embedFile(".zigversion"), " \t\r\n");
    const pinned_semver = std.SemanticVersion.parse(pinned_zig) catch std.debug.panic(
        ".zigversion ({s}) is not a semantic version",
        .{pinned_zig},
    );
    if (builtin.zig_version.order(pinned_semver) != .eq) {
        std.debug.panic(
            "Zig {s} does not match .zigversion pin {s}. Install {s} from https://ziglang.org/download/",
            .{ builtin.zig_version_string, pinned_zig, pinned_zig },
        );
    }

    const target = b.standardTargetOptions(.{});

    // ── Backend enable/disable flags (all default to true) ────────
    const enable_cpu = b.option(bool, "enable-cpu", "Enable CPU backend (default: true)") orelse true;
    const enable_metal = b.option(bool, "enable-metal", "Enable Metal backend (default: true)") orelse true;
    const enable_cuda = b.option(bool, "enable-cuda", "Enable CUDA backend (default: true)") orelse true;
    const enable_rocm = b.option(bool, "enable-rocm", "Enable ROCm backend (default: true)") orelse true;
    // Off by default: neither binary is on the install path every plain
    // `zig build` pays for. agave-debug is a profiling/REPL aid and
    // agave-bench a measurement tool; both still compile on demand through
    // their named steps below, so moving them off the default install
    // cannot let them rot unseen (the `bench`/`debug` steps install them).
    const enable_debug_binary = b.option(bool, "enable-debug", "Install agave-debug binary on the default target (default: false; `zig build debug` always builds it)") orelse false;
    const enable_bench = b.option(bool, "enable-bench", "Install agave-bench binary on the default target (default: false; `zig build bench` always builds it)") orelse false;

    const enable_vulkan = b.option(bool, "enable-vulkan", "Enable Vulkan backend (default: true)") orelse true;
    const enable_webgpu = b.option(bool, "enable-webgpu", "Enable WebGPU backend via wgpu-native (default: true)") orelse true;

    // ── Model enable/disable flags (all default to true) ─────────
    const enable_qwen35 = b.option(bool, "enable-qwen35", "Enable Qwen3.5 model support (default: true)") orelse true;
    const enable_qwen4exp = b.option(bool, "enable-qwen4exp", "Enable Qwen3.8-Flash-Next GGUF (qwen4exp) model support (default: true)") orelse true;
    const enable_qwen4_exp = b.option(bool, "enable-qwen4-exp", "Enable Qwen4-Exp SafeTensors (qwen4_exp) model support (default: true)") orelse true;
    const enable_gemma4 = b.option(bool, "enable-gemma4", "Enable Gemma4 model support (default: true)") orelse true;
    const enable_diffusion_gemma = b.option(bool, "enable-diffusion-gemma", "Enable DiffusionGemma model support (default: true)") orelse true;
    const enable_deepseek4 = b.option(bool, "enable-deepseek4", "Enable DeepSeek V4 model support (default: true)") orelse true;
    const enable_llama4 = b.option(bool, "enable-llama4", "Enable Llama 4 model support (default: true)") orelse true;
    const enable_dflash2 = b.option(bool, "enable-dflash2", "Enable DFlash2 block-diffusion drafter support (default: true)") orelse true;

    // Fail closed when every model is disabled: the binary then carries only
    // `void` model types and initFromArch hits `unreachable` on any load,
    // instead of naming the misconfiguration at configure time.
    if (!enable_gemma4 and !enable_diffusion_gemma and !enable_qwen35 and !enable_qwen4exp and !enable_qwen4_exp and !enable_deepseek4 and !enable_llama4 and !enable_dflash2) {
        std.debug.panic("at least one -Denable-<model> must be true; disabling every model ships a binary that loads no model", .{});
    }

    const link_metal = enable_metal and target.result.os.tag == .macos;

    // Dlopen backends load glibc-linked .so files at runtime; a musl binary
    // cannot load them (README "Static musl builds"). scripts/
    // build-cross-target.sh and the Dockerfile already disable them for
    // musl, but a bare `zig build -Dtarget=x86_64-linux-musl` with defaults
    // built all four and shipped a binary that segfaults on first dlopen.
    // Fail at configure time here, where every entry point passes.
    if (target.result.abi == .musl and (enable_cuda or enable_rocm or enable_vulkan or enable_webgpu)) {
        std.debug.panic("musl targets are CPU-only: the CUDA/ROCm/Vulkan/WebGPU backends dlopen glibc-linked libraries and segfault under musl. Retry with -Denable-cuda=false -Denable-rocm=false -Denable-vulkan=false -Denable-webgpu=false (see README \"Static musl builds\")", .{});
    }

    // A bare `python3` in addSystemCommand surfaces as an exec failure with no
    // name in the message. A FindProgram step resolves it at make time, so a
    // missing interpreter fails the step that wanted it with "program not
    // found", and configure stays cacheable (`findProgram` poisons the
    // configure cache, rerunning build.zig on every `zig build`).
    const python3 = b.findProgramLazy(.{ .names = &.{"python3"} });
    // Every external Run/system step inherits the caller's locale, timezone
    // and hash seed unless pinned here. The shell scripts re-export LC_ALL/TZ
    // themselves, but `zig fmt` and the python3 steps reached through
    // addSystemCommand do not, so a host running en_US/Asia/Tokyo could sort,
    // format dates, or iterate dicts differently from CI. Pin once, apply to
    // every step below, so local and CI `zig build check` cannot diverge on
    // ambient environment.
    const pinEnv = struct {
        fn pin(cmd: *std.Build.Step.Run) void {
            cmd.setEnvironmentVariable("LC_ALL", "C");
            cmd.setEnvironmentVariable("TZ", "UTC");
            cmd.setEnvironmentVariable("PYTHONHASHSEED", "0");
            cmd.setEnvironmentVariable("PYTHONIOENCODING", "utf-8");
            // A build step's stdout is piped, not a terminal, so it must never
            // carry ANSI escapes from an ambient FORCE_COLOR/TTY. NO_COLOR alone
            // does not pin that: FORCE_COLOR overrides NO_COLOR in most tools
            // (ruff, oxlint), so clear it too, or a host exporting
            // FORCE_COLOR=1 diverges byte-wise from CI. Local and CI output
            // stay byte-identical.
            cmd.setEnvironmentVariable("NO_COLOR", "1");
            cmd.removeEnvironmentVariable("FORCE_COLOR");
        }
    }.pin;
    const pythonCmd = struct {
        /// Run step with python3 as argv[0] and a pinned locale, timezone and hash seed.
        fn create(owner: *std.Build, py: std.Build.LazyPath, name: []const u8) *std.Build.Step.Run {
            const cmd = std.Build.Step.Run.create(owner, name);
            cmd.addFileArg2(py, .{});
            pinEnv(cmd);
            return cmd;
        }
    }.create;

    // A Run step inherits the process working directory unless told otherwise,
    // so `zig build --build-file <path>/build.zig` from anywhere else ran
    // `bash scripts/lint-shell.sh` out of the caller's cwd and failed on a
    // file that is right there in the build root. The script argument is
    // cwd-relative; pin the child's cwd to the build root so every entry point
    // finds the tree it was configured from.
    const repo_cwd: std.Build.LazyPath = b.path(".");

    // ── CUDA PTX kernels (cross-compiled via nvptx64-cuda) ─────────
    // Compiles Zig CUDA kernels to PTX assembly. The resulting .s file
    // is placed in zig-out/ and can be embedded into cuda.zig via @embedFile.
    // Build with: zig build ptx [-Dcuda-sm=sm_120]
    // Default matches committed PTX and CI (`scripts/check-shader-artifacts.sh --ptx-only`).
    const CudaSm = enum { sm_50, sm_60, sm_70, sm_75, sm_80, sm_86, sm_89, sm_90, sm_100, sm_120, sm_121 };
    const cuda_sm = b.option(CudaSm, "cuda-sm", "CUDA SM target (default: sm_120)") orelse .sm_120;
    const sm_model: *const std.Target.Cpu.Model = switch (cuda_sm) {
        .sm_50 => &std.Target.nvptx.cpu.sm_50,
        .sm_60 => &std.Target.nvptx.cpu.sm_60,
        .sm_70 => &std.Target.nvptx.cpu.sm_70,
        .sm_75 => &std.Target.nvptx.cpu.sm_75,
        .sm_80 => &std.Target.nvptx.cpu.sm_80,
        .sm_86 => &std.Target.nvptx.cpu.sm_86,
        .sm_89 => &std.Target.nvptx.cpu.sm_89,
        .sm_90 => &std.Target.nvptx.cpu.sm_90,
        .sm_100 => &std.Target.nvptx.cpu.sm_100,
        .sm_120 => &std.Target.nvptx.cpu.sm_120,
        // GB10 (NVIDIA DGX Spark), Blackwell Ultra. PTX for sm_121 is
        // forward-compatible with the sm_120 model; JITs at load time.
        .sm_121 => &std.Target.nvptx.cpu.sm_121,
    };

    // ── ROCm AMDGCN kernels ─────────────────────────────────────────
    const RocmArch = enum { gfx90a, gfx942, gfx1100, gfx1101, gfx1102, gfx1150, gfx1151 };
    const rocm_arch = b.option(RocmArch, "rocm-arch", "ROCm GFX target (default: gfx1100)") orelse .gfx1100;
    const gfx_model: *const std.Target.Cpu.Model = switch (rocm_arch) {
        .gfx90a => &std.Target.amdgcn.cpu.gfx90a,
        .gfx942 => &std.Target.amdgcn.cpu.gfx942,
        .gfx1100 => &std.Target.amdgcn.cpu.gfx1100,
        .gfx1101 => &std.Target.amdgcn.cpu.gfx1101,
        .gfx1102 => &std.Target.amdgcn.cpu.gfx1102,
        .gfx1150 => &std.Target.amdgcn.cpu.gfx1150,
        .gfx1151 => &std.Target.amdgcn.cpu.gfx1151,
    };

    const ptx_step = b.step("ptx", "Compile CUDA kernels to PTX (nvptx64)");
    {
        const kernel_files = [_][]const u8{
            // Core ops
            "all",             "silu",           "gelu",          "add",            "mul",
            "rms_norm",        "softmax",        "l2_norm",       "rope",           "add_scaled",
            "silu_mul",        "gelu_mul",       "add_rms_norm",  "rms_norm_add",   "rms_norm_batched",
            "rope_batched",    "sigmoid_mul",    "deinterleave",  "split_qgate",    "deltanet_recurrence",
            // SDPA
            "sdpa",            "sdpa_turbo",     "sdpa_prefill",  "sdpa_tree",
            // Dense GEMV
                 "gemv_f32",
            "gemv_bf16",       "gemv_f16",       "gemv_t_q8_0",
            // Quantized GEMV, standard GGUF formats
              "gemv_q8_0",      "gemv_q4_0",
            "gemv_q4_0_batch", "gemv_q4_1",      "gemv_q5_0",     "gemv_q4_k",      "gemv_q5_k",
            "gemv_q6_k",       "gemv_q2_k",      "gemv_q3_k",     "gemv_iq4_nl",    "gemv_iq4_xs",
            // FP8/FP4
            "gemv_fp8_e4m3",   "gemv_fp8_e5m2",  "gemv_nvfp4_st", "gemv_mxfp4_st",  "gemv_mxfp4_st_batched",
            "gemv_fp4_tc",
            // MLX / TQ
                "gemv_mlx_q4",    "gemv_mlx_q6",   "gemv_mlx_q8",    "gemv_tq1_0",
            "gemv_tq2_0",
            // Specialist formats
                 "gemv_gptq",      "gemv_awq",      "gemv_hqq",
            // GEMM
                  "gemm_q8_0",
            // Megakernels
            "mega_qwen35_q8",  "mega_gemma_q4k", "mega_gemma_q8",
            // Fused FFN
            "fused_ffn_q8_0", "fused_ffn_q4_k",
            "fused_ffn_q5_k",  "fused_ffn_q6_k",
        };

        for (kernel_files) |name| {
            const path = b.fmt("src/backend/kernels/cuda/{s}.zig", .{name});
            const ptx = b.addObject(.{
                .name = b.fmt("cuda_{s}", .{name}),
                .root_module = b.createModule(.{
                    .root_source_file = b.path(path),
                    .target = b.resolveTargetQuery(.{
                        .cpu_arch = .nvptx64,
                        .os_tag = .cuda,
                        .cpu_model = .{ .explicit = sm_model },
                    }),
                    .optimize = .fast,
                }),
            });
            ptx.root_module.strip = true;

            // Post-process PTX: work around Zig 0.16 + LLVM aliasee bug.
            // callconv(.kernel) causes LLVM NVPTX to reject aliases to kernel functions.
            // Kernels use callconv(.nvptx_device) which generates .func (device function).
            // Post-processing: find .alias directives, promote .func → .entry, remove aliases.
            // Pass the fixup script via addFileArg2 so the build graph tracks it as an
            // input (rebuilds when the script changes) and avoids configure-time getPath
            // absolute host paths (same pattern as the ROCm fixup below).
            const fixup = pythonCmd(b, python3, b.fmt("fix_kernel_alias {s}", .{name}));
            fixup.addFileArg2(b.path("src/backend/kernels/cuda/fix_kernel_alias.py"), .{});
            fixup.addFileArg2(ptx.getEmittedAsm(), .{});
            const fixed_ptx = fixup.captureStdOut(.{});
            const install = b.addInstallFile(fixed_ptx, b.fmt("ptx/{s}.ptx", .{name}));
            ptx_step.dependOn(&install.step);
        }
    }

    // ── ROCm AMDGCN kernels (cross-compiled via amdgcn-amdhsa) ───────
    // Compiles Zig ROCm kernels to AMDGCN ISA, producing an ELF object.
    // Build with: zig build amdgcn [-Drocm-arch=gfx1100]
    // After building, copy zig-out/rocm/kernels.hsaco to
    // src/backend/kernels/rocm/kernels.hsaco and commit. The step also installs
    // zig-out/rocm/kernels.o, a relocatable ELF for manual linking, not the HSACO.
    const amdgcn_step = b.step("amdgcn", "Compile ROCm kernels to AMDGCN ISA");
    // The HSACO link needs lld (ROCm ships it at /opt/rocm/lib/llvm/bin/ld.lld).
    // If it is not found, add ROCm's llvm bin dir to PATH.
    const ld_lld = b.findProgramLazy(.{ .names = &.{"ld.lld"} });
    {
        const obj = b.addObject(.{
            .name = "rocm_kernels",
            .root_module = b.createModule(.{
                .root_source_file = b.path("src/backend/kernels/rocm/all.zig"),
                .target = b.resolveTargetQuery(.{
                    .cpu_arch = .amdgcn,
                    .os_tag = .amdhsa,
                    .cpu_model = .{ .explicit = gfx_model },
                }),
                .optimize = .fast,
            }),
        });
        obj.root_module.strip = true;

        // Install the relocatable .o (for debugging / manual linking)
        const install_obj = b.addInstallFile(obj.getEmittedBin(), "rocm/kernels.o");
        amdgcn_step.dependOn(&install_obj.step);

        // Workaround: two Zig 0.16 bugs for AMDGCN targets (upstream Zig AMDGCN issues):
        //
        // Bug 1, Wrong ISA string in metadata:
        //   Zig emits amdhsa.target = "amdgcn-amd-amdhsa5.0.0-unknown-gfx1100"
        //   (OS semver from Target.zig appended to triple).
        //   HIP does exact-string matching; expects "amdgcn-amd-amdhsa--gfx1100".
        //   Workaround: patch the NT_AMDGPU_METADATA note section in the .o
        //   before linking (ET_REL has no VirtAddr constraints, safe to shrink).
        //
        // Bug 2, .kd symbols emitted as LOCAL:
        //   Kernel descriptor symbols (foo.kd) need GLOBAL binding so the linker
        //   exports them to .dynsym. Zig emits them as LOCAL → HIP can't find them.
        //   Workaround: llvm-objcopy --globalize-symbol for every .kd symbol.
        //
        // Run this build step on a Linux machine with ROCm installed and llvm-objcopy
        // (from /opt/rocm/lib/llvm/bin) in PATH. The resulting HSACO is committed.
        // Pass the fixup script via addFileArg2 so the build graph tracks it as an
        // input (rebuilds when the script changes) and avoids configure-time getPath
        // absolute host paths.
        const fix_obj = pythonCmd(b, python3, "fix_kd_isa");
        fix_obj.addFileArg2(b.path("src/backend/kernels/rocm/fix_kd_isa.py"), .{});
        fix_obj.addFileArg2(obj.getEmittedBin(), .{});
        const fixed_obj = fix_obj.addOutputFileArg2("kernels_fixed.o", .{});

        const link = std.Build.Step.Run.create(b, "link kernels.hsaco");
        // Same pin as every other Run step: ld.lld inherits the caller's
        // locale/timezone/color otherwise, and its cwd is the caller's, not
        // the build root. A HSACO linked under Asia/Tokyo or FORCE_COLOR
        // diverges from the committed one for no source reason.
        pinEnv(link);
        link.setCwd(repo_cwd);
        link.addFileArg2(ld_lld, .{});
        link.addArgs(&.{ "-shared", "-o" });
        const hsaco_out = link.addOutputFileArg2("kernels.hsaco", .{});
        link.addFileArg2(fixed_obj, .{});

        const install_hsaco = b.addInstallFile(hsaco_out, "rocm/kernels.hsaco");
        amdgcn_step.dependOn(&install_hsaco.step);
    }

    // ── ReleaseFast executable (default) ──────────────────────────
    const backend_options = b.addOptions();
    backend_options.addOption([]const u8, "version", package_version);
    backend_options.addOption(bool, "enable_cpu", enable_cpu);
    backend_options.addOption(bool, "enable_metal", enable_metal);
    backend_options.addOption(bool, "enable_vulkan", enable_vulkan);
    backend_options.addOption(bool, "enable_cuda", enable_cuda);
    backend_options.addOption(bool, "enable_rocm", enable_rocm);
    backend_options.addOption(bool, "enable_webgpu", enable_webgpu);
    backend_options.addOption(bool, "enable_qwen35", enable_qwen35);
    backend_options.addOption(bool, "enable_qwen4exp", enable_qwen4exp);
    backend_options.addOption(bool, "enable_qwen4_exp", enable_qwen4_exp);
    backend_options.addOption(bool, "enable_gemma4", enable_gemma4);
    backend_options.addOption(bool, "enable_diffusion_gemma", enable_diffusion_gemma);
    backend_options.addOption(bool, "enable_deepseek4", enable_deepseek4);
    backend_options.addOption(bool, "enable_llama4", enable_llama4);
    backend_options.addOption(bool, "enable_dflash2", enable_dflash2);

    // Strip ReleaseFast: unstripped ELF/Mach-O embeds host absolute paths
    // (project root, zig lib, global cache) and breaks path-independent rebuilds.
    const mod_rel = b.createModule(.{
        .root_source_file = b.path("src/main.zig"),
        .target = target,
        .optimize = .fast,
        .strip = true,
    });
    mod_rel.addImport("build_options", backend_options.createModule());

    const exe_rel = b.addExecutable(.{ .name = "agave", .root_module = mod_rel });
    linkPlatform(mod_rel, exe_rel, target, link_metal, .off);
    b.installArtifact(exe_rel);

    // A binary with no man page documents itself only through --help, which
    // nothing finds on its own. The page is generated from usage_text
    // (scripts/gen-manpage.sh), so it cannot contradict `agave --help`.
    b.installFile("man/agave.1", "share/man/man1/agave.1");

    // The GPL notice and the notices for the third-party code bundled into
    // the embedded web UI must accompany the binary in every install tree.
    // The man page names share/doc/agave/copyright, and the Docker image
    // already ships both files there; a prefix install without them left
    // that path dangling and shipped the UI bundles headerless.
    b.installFile("LICENSE", "share/doc/agave/copyright");
    b.installFile("THIRD_PARTY_NOTICES.md", "share/doc/agave/third-party-notices.md");
    // `<prefix>/share/agave/version`: the Docker image ships the same file at
    // /usr/share/agave/version, parsed from build.zig.zon there. A prefix
    // install landing at a non-default prefix previously had no version file
    // at all, so the two install formats disagreed on what ships.
    const version_file = b.addWriteFiles();
    b.getInstallStep().dependOn(&b.addInstallFile(
        version_file.add("version", package_version ++ "\n"),
        "share/agave/version",
    ).step);

    // The systemd backup unit names /usr/local/bin/conv-store-backup.sh,
    // which only the container image put there: a prefix install left the
    // documented host schedule failing 203/EXEC. Ship the script in bin/
    // (source mode 0755 carries through the copy), so
    // `zig build --prefix /usr/local` lands it where the unit looks.
    b.installBinFile("scripts/conv-store-backup.sh", "conv-store-backup.sh");

    // The units themselves shipped nowhere a prefix install could find them:
    // the documented host schedule (docs/DURABILITY.md) copied them by hand
    // from a source checkout, and the `--serve` daemon had no unit at all,
    // so a host running the server under systemd wrote a conversation
    // store the backup timer could not cover. Ship all four under
    // lib/systemd/system/ (the directory systemd searches for vendor units;
    // share/systemd/system/ is not searched) next to the man page; the
    // operator copies them into /etc/systemd/system/ (install -Dm0644)
    // and enables them there.
    b.installFile("scripts/systemd/agave.service", "lib/systemd/system/agave.service");
    b.installFile("scripts/systemd/agave-conv-store-backup.service", "lib/systemd/system/agave-conv-store-backup.service");
    b.installFile("scripts/systemd/agave-conv-store-backup.timer", "lib/systemd/system/agave-conv-store-backup.timer");
    // OnFailure= target of the backup service: without it a stopped backup only journals.
    b.installFile("scripts/systemd/agave-backup-alert@.service", "lib/systemd/system/agave-backup-alert@.service");

    // ── Debug executable (opt-in install; `zig build debug` step) ───
    // ReleaseSafe keeps every safety check a Debug build has while linking
    // against modern system crt1.o (GCC 16 emits .sframe sections that
    // break Debug-mode linking).
    const mod_dbg = b.createModule(.{
        .root_source_file = b.path("src/main.zig"),
        .target = target,
        .optimize = .safe,
    });
    mod_dbg.addImport("build_options", backend_options.createModule());

    const exe_dbg = b.addExecutable(.{ .name = "agave-debug", .root_module = mod_dbg });
    linkPlatform(mod_dbg, exe_dbg, target, link_metal, .off);
    if (enable_debug_binary) b.installArtifact(exe_dbg);
    // Named step: builds and installs agave-debug on demand (profiling
    // symbols, checked REPL) without paying for it on every plain build.
    // Installs through its own InstallArtifact step, disjoint from the
    // phony install step, so `zig build debug` never drags the whole
    // default install (man page, notices) with it.
    const install_dbg = b.addInstallArtifact(exe_dbg, .{});
    b.step("debug", "Build agave-debug (ReleaseSafe)").dependOn(&install_dbg.step);

    // ── Run step (uses the optimized binary) ─────────────────────
    const run_cmd = b.addRunArtifact(exe_rel);
    run_cmd.step.dependOn(b.getInstallStep());
    run_cmd.addPassthruArgs();
    b.step("run", "Run agave (ReleaseFast)").dependOn(&run_cmd.step);

    // ── Test step ────────────────────────────────────────────────
    const test_step = b.step("test", "Run unit tests");

    // Substring filter applied to every test artifact:
    //   zig build test -Dtest-filter=wht32
    // Repeat the flag to AND multiple filters.
    const test_filters = b.option(
        []const []const u8,
        "test-filter",
        "Only run tests whose name contains this substring (repeatable)",
    ) orelse &.{};
    if (test_filters.len != 0) rejectEmptyTestFilters(b, test_filters);

    // Test modules use ReleaseSafe so std.debug.assert / unreachable fire.
    // Reusing mod_rel (ReleaseFast) silently no-ops ~400 assert-based checks
    // in fuzz and unit tests (see std.debug.assert docs).
    const test_optimize: std.lang.Optimize = .safe;

    // AddressSanitizer + UndefinedBehaviorSanitizer for the test build. The
    // engine parses attacker-controlled GGUF headers, mmap-backed weight
    // blobs and tokenizer tables out of a downloaded file, so the memory
    // errors that matter here are exactly the ones ReleaseSafe's bounds and
    // overflow checks do not see: a wild pointer into a mapped region, a
    // use-after-free of a weight buffer, an unaligned load, a shift past the
    // width of its type. `zig build test` cannot find those; ASan/UBSan find
    // them and abort the run, which is the only thing that turns one into a
    // build failure rather than a corrupt inference result.
    //
    // `full` is ASan+UBSan; `trap` is UBSan with a trap instead of a report,
    // for a target whose sanitizer runtime is unavailable. `off` is the
    // default, so the ordinary `zig build test` and the release binaries are
    // untouched: sanitizer runtimes slow a run down and add nothing to
    // shipped code. ReleaseSafe (not Debug) is required, for the GCC 16
    // .sframe linking failure the rest of the test build already avoids.
    //
    // Usage: zig build test -Dsanitize-c=full
    const sanitize_c: std.zig.SanitizeC = b.option(
        std.zig.SanitizeC,
        "sanitize-c",
        "Sanitize the test build: off (default), trap (UBSan), full (ASan+UBSan)",
    ) orelse .off;

    // Main test suite (inline tests from src/)
    {
        const mod_test = b.createModule(.{
            .root_source_file = b.path("src/main.zig"),
            .target = target,
            .optimize = test_optimize,
        });
        mod_test.addImport("build_options", backend_options.createModule());
        // No name filters: run the full inline suite from src/ (ReleaseSafe so asserts fire).
        const t = b.addTest(.{ .root_module = mod_test, .filters = test_filters });
        linkPlatform(mod_test, t, target, link_metal, sanitize_c);
        test_step.dependOn(&b.addRunArtifact(t).step);
    }

    // Shipped-mode suite: the main src/ root again at ReleaseFast, the mode
    // `agave` ships in. `zig build test` never runs there, because
    // ReleaseFast no-ops std.debug.assert, overflow checks and unreachable
    // guards, so a bug that only exists without safety checks (a release-
    // only panic, a miscompile, a limit only the optimized build meets)
    // was tested nowhere. This step is deliberately NOT part of `test` or
    // `check`: asserts that the ReleaseSafe suite relies on are no-ops
    // here by design, and folding it in would pay a second full compile
    // on every local gate. CI's linux test job runs it (see ci.yml), so
    // the shipped mode is covered on every push; locally run it before a
    // release:
    //     zig build test-fast
    // -Dtest-filter applies here too, so one test can be re-run in the
    // shipped mode from the edit loop.
    {
        const test_fast_step = b.step("test-fast", "Run main suite in ReleaseFast (shipped mode; asserts are no-ops there)");
        const mod_test_fast = b.createModule(.{
            .root_source_file = b.path("src/main.zig"),
            .target = target,
            .optimize = .fast,
        });
        mod_test_fast.addImport("build_options", backend_options.createModule());
        const t = b.addTest(.{ .root_module = mod_test_fast, .filters = test_filters });
        linkPlatform(mod_test_fast, t, target, link_metal, .off);
        test_fast_step.dependOn(&b.addRunArtifact(t).step);
    }

    // SDPA oracle self-tests (validates ground-truth reference for GPU tests)
    const sdpa_oracle_test_mod = b.createModule(.{
        .root_source_file = b.path("tests/sdpa_oracle.zig"),
        .target = target,
        .optimize = test_optimize,
    });
    sdpa_oracle_test_mod.sanitize_c = sanitize_c;
    test_step.dependOn(&b.addRunArtifact(b.addTest(.{
        .root_module = sdpa_oracle_test_mod,
        .filters = test_filters,
    })).step);

    // Golden harness unit tests (degenerate output detection)
    const golden_harness_test_mod = b.createModule(.{
        .root_source_file = b.path("tests/models/golden_harness.zig"),
        .target = target,
        .optimize = test_optimize,
    });
    golden_harness_test_mod.sanitize_c = sanitize_c;
    test_step.dependOn(&b.addRunArtifact(b.addTest(.{
        .root_module = golden_harness_test_mod,
        .filters = test_filters,
    })).step);

    // Shared backend module for SDPA hardware tests (provides named "backend" import).
    // Rooted at src/test_exports.zig so transitive imports resolve within src/.
    const backend_test_mod = b.createModule(.{
        .root_source_file = b.path("src/test_exports.zig"),
        .target = target,
        .optimize = test_optimize,
    });
    backend_test_mod.addImport("build_options", backend_options.createModule());
    backend_test_mod.sanitize_c = sanitize_c;

    // Shared oracle module for SDPA hardware tests
    const oracle_mod = b.createModule(.{
        .root_source_file = b.path("tests/sdpa_oracle.zig"),
        .target = target,
        .optimize = test_optimize,
    });

    // Shared dual-delta test harness for GPU SDPA correctness tests
    const sdpa_harness_mod = b.createModule(.{
        .root_source_file = b.path("tests/sdpa_harness.zig"),
        .target = target,
        .optimize = test_optimize,
    });
    sdpa_harness_mod.addImport("backend", backend_test_mod);
    sdpa_harness_mod.addImport("sdpa_oracle", oracle_mod);

    const backend_tests: BackendTest = .{
        .b = b,
        .test_step = test_step,
        .backend_mod = backend_test_mod,
        .target = target,
        .optimize = test_optimize,
        .filters = test_filters,
        .link_metal = link_metal,
        .sanitize_c = sanitize_c,
    };

    // CUDA SDPA correctness tests (skips at runtime if no CUDA hardware).
    // Skip compile when CUDA is NullBackend: init() is a compileError.
    if (enable_cuda) {
        _ = backend_tests.add("tests/test_cuda_sdpa.zig", "sdpa_harness", sdpa_harness_mod);
    }

    // Metal SDPA correctness tests (skips at runtime if not macOS).
    // Skip compile when Metal is NullBackend: init() arity does not match.
    if (enable_metal) {
        _ = backend_tests.add("tests/test_metal_sdpa.zig", "sdpa_harness", sdpa_harness_mod);
    }

    // WebGPU MLX GEMV row-chunking (vocab > 65535). Skips if wgpu-native missing.
    // Skip compile when WebGPU is NullBackend: init(allocator) vs init(allocator, device).
    if (enable_webgpu) {
        const run = backend_tests.add("tests/test_webgpu_mlx_gemv.zig", null, null);
        b.step("test-webgpu-mlx", "WebGPU MLX-Q4 GEMV chunking test").dependOn(&run.step);
    }

    // Cross-backend op parity against CPU (skips at runtime with no device).
    // Compiled only when both GPU backends are real: NullBackend.init is a
    // compileError, and this test instantiates each backend by union tag.
    if (enable_vulkan and enable_rocm) {
        _ = backend_tests.add("tests/test_backend_parity.zig", null, null);
    }

    // micro_bench pure-function tests (parseKeyValue, parseKernelName, etc.)
    {
        const mod_bench_test = b.createModule(.{
            .root_source_file = b.path("src/micro_bench.zig"),
            .target = target,
            .optimize = test_optimize,
        });
        mod_bench_test.addImport("build_options", backend_options.createModule());
        const t = b.addTest(.{ .root_module = mod_bench_test, .filters = test_filters });
        linkPlatform(mod_bench_test, t, target, link_metal, sanitize_c);
        test_step.dependOn(&b.addRunArtifact(t).step);
    }

    // wasm_entry pure-function tests (agave_alloc, agave_dealloc, wasmLogFn)
    {
        const mod_wasm_test = b.createModule(.{
            .root_source_file = b.path("src/wasm_entry.zig"),
            .target = target,
            .optimize = test_optimize,
        });
        mod_wasm_test.addImport("build_options", backend_options.createModule());
        const t = b.addTest(.{ .root_module = mod_wasm_test, .filters = test_filters });
        linkPlatform(mod_wasm_test, t, target, link_metal, sanitize_c);
        test_step.dependOn(&b.addRunArtifact(t).step);
    }

    // ── Benchmark binary (standalone micro-benchmark) ──────────────
    const mod_bench = b.createModule(.{
        .root_source_file = b.path("src/micro_bench.zig"),
        .target = target,
        .optimize = .fast,
        .strip = true,
    });
    mod_bench.addImport("build_options", backend_options.createModule());

    const exe_bench = b.addExecutable(.{ .name = "agave-bench", .root_module = mod_bench });
    linkPlatform(mod_bench, exe_bench, target, link_metal, .off);
    if (enable_bench) b.installArtifact(exe_bench);

    // `zig build bench` installs agave-bench through a step disjoint from
    // the phony install step, then runs it, so the bench loop never pays
    // for the default install (agave, man page, notices) and the binary
    // still lands in zig-out/bin for the documented direct invocations.
    // `validate` below also compiles exe_bench via addRunArtifact, so the
    // binary cannot rot off the default target.
    const install_bench = b.addInstallArtifact(exe_bench, .{});
    const bench_run = b.addRunArtifact(exe_bench);
    bench_run.step.dependOn(&install_bench.step);
    bench_run.addPassthruArgs();
    b.step("bench", "Run micro-benchmarks (ReleaseFast)").dependOn(&bench_run.step);

    // ── GPU kernel correctness sweep ────────────────────────────
    // Every kernel the harness can build, run on the chosen backend and again on
    // the CPU with byte-identical inputs; agave-bench exits non-zero past its
    // relative tolerance, so this fails the build on a wrong kernel.
    //
    // Not part of `zig build test`: it needs a working GPU, which a CI runner or
    // a cross-compile host does not have. Run it where the hardware is:
    //     zig build validate -Dvalidate-backend=rocm
    //
    // Two values of k, one a multiple of the 32- and 256-element block sizes and
    // one a multiple of neither, because a truncated block count is only visible
    // at the second (it is what made Q4_K produce garbage at k=896).
    const validate_backend = b.option([]const u8, "validate-backend", "Backend for `zig build validate` (default: rocm)") orelse "rocm";
    const validate_step = b.step("validate", "Validate every GPU kernel against the CPU backend");
    {
        const kernels = [_][]const u8{
            "gemv_f32",         "gemv_f16",      "gemv_bf16",      "gemv_q8_0",
            "gemv_q4_0",        "gemv_q4_1",     "gemv_q5_0",      "gemv_q2_k",
            "gemv_q3_k",        "gemv_q4_k",     "gemv_q5_k",      "gemv_q6_k",
            "gemv_iq4_nl",      "gemv_iq4_xs",   "gemv_tq1_0",     "gemv_tq2_0",
            "gemv_fp8_e4m3",    "gemv_fp8_e5m2", "gemm_q8_0",      "gemm_q4_0",
            "gemm_q4_k",        "gemm_q5_k",     "gemm_q6_k",      "rms_norm_batched",
            "rope_batched",     "sdpa_prefill",  "rms_norm_multi", "rms_norm",
            "silu",             "gelu",          "softmax",        "l2_norm",
            "add",              "mul",           "rope",           "add_aliased",
            "silu_mul_aliased", "deinterleave",  "split_q_gate",   "add_rms_norm",
            "rms_norm_add",     "sigmoid_mul",   "gelu_mul",       "clamped_silu_mul",
            "add_scaled",       "gemv_multi",    "gemv_t",         "emb_lookup",
        };
        // Deliberately absent:
        //   rope_mrope     - CPU and Metal only; it panics on ROCm and Vulkan by
        //                    design, which is the documented contract for a
        //                    missing GPU kernel rather than something to gate on.
        //   all_reduce_add - no backend but CPU implements it and the dispatcher
        //                    skips it silently, so a comparison would only measure
        //                    that skip. Nothing calls Backend.allReduceAdd today;
        //                    the models reduce through transport.allReduceAdd.
        const k_values = [_][]const u8{ "896", "900" };
        for (k_values) |kv| {
            for (kernels) |kern| {
                const run = b.addRunArtifact(exe_bench);
                run.addArgs(&.{ kern, "--backend", validate_backend, "--n", "1024", "--k", kv, "--iters", "3", "--warmup-ms", "0", "--validate" });
                run.expectExitCode(0);
                validate_step.dependOn(&run.step);
            }
        }
        // Codebook kernels need k divisible by 256 (Metal panics otherwise), so
        // they run once at a whole number of super-blocks. Backends without a
        // codebook GEMV kernel route it to CPU and compare CPU with itself.
        const codebook_kernels = [_][]const u8{
            "gemv_iq2_xxs", "gemv_iq2_xs", "gemv_iq2_s", "gemv_iq3_xxs",
            "gemv_iq3_s",   "gemv_iq1_s",  "gemv_iq1_m",
        };
        for (codebook_kernels) |kern| {
            const run = b.addRunArtifact(exe_bench);
            run.addArgs(&.{ kern, "--backend", validate_backend, "--n", "1024", "--k", "1024", "--iters", "3", "--warmup-ms", "0", "--validate" });
            run.expectExitCode(0);
            validate_step.dependOn(&run.step);
        }
        // Single-token SDPA is the decode attention path; sdpa_prefill above
        // covers only the batched form. Its `--n`/`--k` are heads/head_dim,
        // not GEMV dimensions, so it cannot share the sweep's 1024x896.
        // sdpa_f16 stays out: f16 layout routes to CPU SDPA on discrete
        // GPUs (KvQuantType.discreteGpuUsesCpuSdpa), so a discrete-backend
        // sweep would compare CPU with itself; validate it on Metal.
        const sdpa_kernels = [_][]const u8{ "sdpa", "sdpa_turbo4", "sdpa_turbo3", "sdpa_turbo2" };
        for (sdpa_kernels) |kern| {
            const run = b.addRunArtifact(exe_bench);
            run.addArgs(&.{ kern, "--backend", validate_backend, "--n", "32", "--k", "128", "--iters", "3", "--warmup-ms", "0", "--validate" });
            run.expectExitCode(0);
            validate_step.dependOn(&run.step);
        }
    }

    // ── WASM build (browser inference) ──────────────────────────
    const wasm_step = b.step("wasm", "Build WebAssembly module for browser inference");
    const wasm_options = b.addOptions();
    wasm_options.addOption([]const u8, "version", package_version);
    wasm_options.addOption(bool, "enable_cpu", true);
    wasm_options.addOption(bool, "enable_metal", false);
    wasm_options.addOption(bool, "enable_vulkan", false);
    wasm_options.addOption(bool, "enable_cuda", false);
    wasm_options.addOption(bool, "enable_rocm", false);
    wasm_options.addOption(bool, "enable_webgpu", false);
    wasm_options.addOption(bool, "enable_qwen35", false); // disabled: Zig+LLVM wasm32 codegen bug in DeltaNet SSM
    wasm_options.addOption(bool, "enable_qwen4exp", false);
    wasm_options.addOption(bool, "enable_qwen4_exp", false);
    wasm_options.addOption(bool, "enable_gemma4", true); // the one arch the browser module carries
    wasm_options.addOption(bool, "enable_diffusion_gemma", false);
    wasm_options.addOption(bool, "enable_deepseek4", false);
    wasm_options.addOption(bool, "enable_llama4", false);
    wasm_options.addOption(bool, "enable_dflash2", false); // draft-only arch; not used in browser inference

    const wasm_target = b.resolveTargetQuery(.{
        .cpu_arch = .wasm32,
        .os_tag = .freestanding,
    });
    const wasm_mod = b.createModule(.{
        .root_source_file = b.path("src/wasm_entry.zig"),
        .target = wasm_target,
        .optimize = .small,
        .strip = true,
    });
    wasm_mod.addImport("build_options", wasm_options.createModule());
    const wasm_lib = b.addExecutable(.{
        .name = "agave",
        .root_module = wasm_mod,
    });
    wasm_lib.entry = .disabled;
    wasm_lib.rdynamic = true;
    const install_wasm = b.addInstallArtifact(wasm_lib, .{
        .dest_dir = .{ .override = .{ .custom = "web" } },
    });
    wasm_step.dependOn(&install_wasm.step);

    // index.html loads style.css, agave.js and shell.js by relative URL, so
    // agave.wasm alone is not a servable directory. Ship the committed shell
    // next to it: zig-out/web is what README tells a developer to serve.
    for ([_][]const u8{ "index.html", "style.css", "agave.js", "shell.js" }) |shell_file| {
        const path = b.fmt("web/{s}", .{shell_file});
        const install_shell = b.addInstallFile(b.path(path), path);
        wasm_step.dependOn(&install_shell.step);
    }

    // Contributor gates. Paths must stay in lockstep with
    // `.github/workflows/ci.yml` fmt-check (`zig fmt --check src/ tests/ build.zig build.zig.zon`).
    const fmt_paths = [_][]const u8{ "src/", "tests/", "build.zig", "build.zig.zon" };
    {
        const fmt_lazy_paths = b.pathList(&fmt_paths);
        b.step("fmt", "Apply zig fmt to the paths CI checks").dependOn(&b.addFmt(.{
            .paths = fmt_lazy_paths,
        }).step);

        const fmt_check_step = b.step("fmt-check", "Check formatting (same paths as CI)");
        fmt_check_step.dependOn(&b.addFmt(.{
            .paths = fmt_lazy_paths,
            .check = true,
        }).step);

        const docs_check_step = b.step("docs-check", "Docs hygiene (scripts/check-docs.py + its SemVer guard tests)");
        const docs_check_cmd = pythonCmd(b, python3, "check-docs");
        docs_check_cmd.addArg("scripts/check-docs.py");
        docs_check_cmd.setCwd(repo_cwd);
        docs_check_cmd.has_side_effects = true;
        docs_check_step.dependOn(&docs_check_cmd.step);
        // CI's docs-check job runs the guard's own tests; keeping them in
        // `check` means a broken guard fails locally, not after a push.
        const docs_check_test_cmd = pythonCmd(b, python3, "test_check_docs");
        docs_check_test_cmd.addArg("scripts/test_check_docs.py");
        docs_check_test_cmd.setCwd(repo_cwd);
        docs_check_test_cmd.has_side_effects = true;
        docs_check_step.dependOn(&docs_check_test_cmd.step);

        // Decode throughput and greedy determinism against committed
        // baselines. Not in `check` or `ci`: it needs model files and the
        // machine that recorded the baselines, so it stays a deliberate run.
        const gate_step = b.step("gate", "Decode throughput and determinism vs benchmarks/baselines.json (needs models; see benchmarks/README.md)");
        const gate_cmd = pythonCmd(b, python3, "perf-gate");
        gate_cmd.addArg("scripts/perf-gate.py");
        gate_cmd.setCwd(repo_cwd);
        gate_cmd.has_side_effects = true;
        gate_cmd.addPassthruArgs();
        gate_step.dependOn(&gate_cmd.step);

        // The committed web bundles are minified, so the notices of the Preact
        // and Radix code inside them exist nowhere in the release. The
        // GPL-3.0-or-later grant requires them to travel with it, and a notices
        // file nobody re-checks goes stale on the first dependency bump.
        const third_party_step = b.step("check-third-party", "THIRD_PARTY_NOTICES.md covers every package bundled into the committed web artifacts (CI fmt-check job)");
        const third_party_cmd = pythonCmd(b, python3, "check-third-party-notices");
        third_party_cmd.addArg("scripts/check-third-party-notices.py");
        third_party_cmd.setCwd(repo_cwd);
        third_party_cmd.has_side_effects = true;
        third_party_step.dependOn(&third_party_cmd.step);

        // The SBOM is the machine-readable form of the same inventory:
        // CycloneDX from bun.lock, the uv.lock trees, and the SHA-pinned
        // Actions, regenerated offline by scripts/generate-sbom.py. A bump
        // that changes a lockfile without regenerating it fails here.
        const sbom_check_cmd = pythonCmd(b, python3, "generate-sbom");
        sbom_check_cmd.addArg("scripts/generate-sbom.py");
        sbom_check_cmd.addArg("--check");
        sbom_check_cmd.setCwd(repo_cwd);
        sbom_check_cmd.has_side_effects = true;
        const sbom_check_step = b.step("check-sbom", "sbom.cdx.json matches bun.lock, uv.lock trees and pinned Actions (CI fmt-check job)");
        sbom_check_step.dependOn(&sbom_check_cmd.step);
        const sbom_build_cmd = pythonCmd(b, python3, "generate-sbom");
        sbom_build_cmd.addArg("scripts/generate-sbom.py");
        sbom_build_cmd.addArg("sbom.cdx.json");
        sbom_build_cmd.setCwd(repo_cwd);
        sbom_build_cmd.has_side_effects = true;
        b.step("build-sbom", "Regenerate committed sbom.cdx.json from lockfiles").dependOn(&sbom_build_cmd.step);

        // Zig collects tests by import, so a test-bearing file nobody
        // imports runs nowhere and passes silently. This walks the import
        // graph from every test root build.zig declares and fails on any
        // such file, so a dropped import (or a new file added without one)
        // cannot quietly retire a suite module's tests.
        const test_collection_cmd = pythonCmd(b, python3, "check-test-collection");
        test_collection_cmd.addArg("scripts/check-test-collection.py");
        test_collection_cmd.setCwd(repo_cwd);
        test_collection_cmd.has_side_effects = true;
        const test_collection_step = b.step("check-test-collection", "Every test-bearing file under src/ is collected by a test root");
        test_collection_step.dependOn(&test_collection_cmd.step);

        // A timing figure from a non-shipped mode predicts nothing, and a
        // bare `zig test` defaults to Debug. This scans the call sites CI
        // and scripts run, so a new one cannot quietly mix modes.
        const build_modes_cmd = pythonCmd(b, python3, "check-build-modes");
        build_modes_cmd.addArg("scripts/check-build-modes.py");
        build_modes_cmd.setCwd(repo_cwd);
        build_modes_cmd.has_side_effects = true;
        const build_modes_step = b.step("check-build-modes", "Every zig test names its mode; no timing command uses agave-debug");
        build_modes_step.dependOn(&build_modes_cmd.step);

        const lint_web_cmd = b.addSystemCommand(&.{ "bash", "scripts/lint-web.sh" });
        pinEnv(lint_web_cmd);
        lint_web_cmd.setCwd(repo_cwd);
        lint_web_cmd.has_side_effects = true;
        const lint_web_step = b.step("lint-web", "oxlint + bun check (CI lint-web job)");
        lint_web_step.dependOn(&lint_web_cmd.step);

        const lint_shell_cmd = b.addSystemCommand(&.{ "bash", "scripts/lint-shell.sh" });
        pinEnv(lint_shell_cmd);
        lint_shell_cmd.setCwd(repo_cwd);
        lint_shell_cmd.has_side_effects = true;
        const lint_shell_step = b.step("lint-shell", "shellcheck (CI lint-shell job)");
        lint_shell_step.dependOn(&lint_shell_cmd.step);

        // The toolchains `ci` needs are each enforced by the half that uses
        // them, so a missing one surfaces as a failure partway through a long
        // gate. This reports the whole list in one short run first.
        const doctor_cmd = b.addSystemCommand(&.{ "bash", "scripts/doctor.sh" });
        pinEnv(doctor_cmd);
        doctor_cmd.setCwd(repo_cwd);
        doctor_cmd.has_side_effects = true;
        b.step("doctor", "Report whether this machine can run `zig build ci`, and what is missing").dependOn(&doctor_cmd.step);

        // The edit-test loop: every test in one source file, without paying
        // for the whole suite. scripts/test-file.sh is the implementation;
        // exposing it as a build step puts it in `zig build --help` where a
        // contributor looking for a single-file loop finds it. Args pass
        // through: `zig build test-file -- src/ops/kv_quant.zig [substring]`.
        const test_file_cmd = b.addSystemCommand(&.{ "bash", "scripts/test-file.sh" });
        pinEnv(test_file_cmd);
        test_file_cmd.setCwd(repo_cwd);
        test_file_cmd.has_side_effects = true;
        test_file_cmd.addPassthruArgs();
        b.step("test-file", "Run every test in one source file (scripts/test-file.sh)").dependOn(&test_file_cmd.step);

        // Regenerate the committed browser bundles after editing src/web or
        // web TypeScript. check-web only byte-compares against a fresh build,
        // so without this step the regeneration command lives only in docs.
        const build_web_cmd = b.addSystemCommand(&.{ "bash", "scripts/build-web.sh" });
        pinEnv(build_web_cmd);
        build_web_cmd.setCwd(repo_cwd);
        build_web_cmd.has_side_effects = true;
        b.step("build-web", "Regenerate committed browser bundles (scripts/build-web.sh)").dependOn(&build_web_cmd.step);

        const lint_python_cmd = b.addSystemCommand(&.{ "bash", "scripts/lint-python.sh" });
        pinEnv(lint_python_cmd);
        lint_python_cmd.setCwd(repo_cwd);
        lint_python_cmd.has_side_effects = true;
        const lint_python_step = b.step("lint-python", "ruff (CI lint-python job)");
        lint_python_step.dependOn(&lint_python_cmd.step);

        // The Python suites under scripts/ and tools/ are stdlib-only and
        // network-free, and a suite nothing runs cannot catch a regression.
        const test_python_cmd = b.addSystemCommand(&.{ "bash", "scripts/test-python.sh" });
        pinEnv(test_python_cmd);
        test_python_cmd.setCwd(repo_cwd);
        test_python_cmd.has_side_effects = true;
        const test_python_step = b.step("test-python", "Python unit tests under scripts/ and tools/ (CI python-tests job)");
        test_python_step.dependOn(&test_python_cmd.step);

        // A backup nobody has restored is a hypothesis. This runs the
        // conversation-store backup, verify, and restore path end to end
        // against a scratch store, so the runbook in docs/DURABILITY.md is
        // exercised rather than described.
        const conv_backup_cmd = b.addSystemCommand(&.{ "bash", "scripts/conv-store-backup.sh", "--self-test" });
        pinEnv(conv_backup_cmd);
        conv_backup_cmd.setCwd(repo_cwd);
        conv_backup_cmd.has_side_effects = true;
        const conv_backup_step = b.step("conv-store-backup-test", "Conversation store backup + restore self-test (docs/DURABILITY.md)");
        conv_backup_step.dependOn(&conv_backup_cmd.step);

        // src/web/app.js, the two style.css files and web/*.js are committed
        // bun + Tailwind outputs, @embedFile'd or shipped as-is. CI's lint-web
        // job regenerates and byte-compares them.
        const web_artifacts_cmd = b.addSystemCommand(&.{ "bash", "scripts/check-web-artifacts.sh" });
        pinEnv(web_artifacts_cmd);
        web_artifacts_cmd.setCwd(repo_cwd);
        web_artifacts_cmd.has_side_effects = true;
        const web_artifacts_step = b.step("check-web", "Committed browser bundles and stylesheets match a fresh build (CI lint-web job)");
        web_artifacts_step.dependOn(&web_artifacts_cmd.step);
        lint_web_step.dependOn(web_artifacts_step);

        // CI's fmt-check job runs the same script, so the pins that make a
        // Docker build reproducible fail locally too, not only after a push.
        const check_pins_cmd = b.addSystemCommand(&.{ "bash", "scripts/check-pins.sh" });
        pinEnv(check_pins_cmd);
        check_pins_cmd.setCwd(repo_cwd);
        check_pins_cmd.has_side_effects = true;
        const check_pins_step = b.step("check-pins", "Zig / Debian / SOURCE_DATE_EPOCH pins agree (CI fmt-check job)");
        check_pins_step.dependOn(&check_pins_cmd.step);

        // Two builds of the same source, byte-compared. Not in `check`: it
        // compiles the engine twice and needs its own CI job, not every
        // contributor's gate.
        const reproducible_cmd = b.addSystemCommand(&.{ "bash", "scripts/check-reproducible.sh" });
        pinEnv(reproducible_cmd);
        reproducible_cmd.setCwd(repo_cwd);
        reproducible_cmd.has_side_effects = true;
        const reproducible_step = b.step("check-reproducible", "Build twice from different paths and byte-compare (CI reproducible-build job)");
        reproducible_step.dependOn(&reproducible_cmd.step);

        const check_step = b.step("check", "Local CI gate: format check + docs hygiene + pin consistency + third-party notices + unit tests + Python unit tests + conversation store backup self-test (needs Python 3.11+)");
        check_step.dependOn(fmt_check_step);
        check_step.dependOn(docs_check_step);
        check_step.dependOn(check_pins_step);
        check_step.dependOn(third_party_step);
        check_step.dependOn(sbom_check_step);
        check_step.dependOn(test_collection_step);
        check_step.dependOn(build_modes_step);
        check_step.dependOn(test_step);
        check_step.dependOn(test_python_step);
        check_step.dependOn(conv_backup_step);

        // The blocking ci-pass jobs a workstation can reproduce. Docker,
        // cross-compile, wasm, fuzz and PTX freshness stay in CI (or the
        // CONTRIBUTING table): they need Docker, cross toolchains, or a
        // long fuzz budget.
        const ci_step = b.step("ci", "Full local CI gate: check + lint-web + lint-shell + lint-python (needs Python 3.11+, bun + `bun install --frozen-lockfile`, shellcheck, ruff)");
        ci_step.dependOn(check_step);
        ci_step.dependOn(lint_web_step);
        ci_step.dependOn(lint_shell_step);
        ci_step.dependOn(lint_python_step);
    }
}

/// Wiring shared by the GPU correctness tests under `tests/`: each imports the
/// same `backend` module, compiles at the test optimize mode, and runs under the
/// platform link settings.
const BackendTest = struct {
    b: *std.Build,
    test_step: *std.Build.Step,
    backend_mod: *std.Build.Module,
    target: std.Build.ResolvedTarget,
    optimize: std.lang.Optimize,
    filters: []const []const u8,
    link_metal: bool,
    /// Mirrors the -Dsanitize-c option, so the GPU-gated hardware tests get
    /// the same instrumentation as the rest of `zig build test`.
    sanitize_c: std.zig.SanitizeC,

    /// Compiles `root` with a named `backend` import, adds it to `test_step`, and
    /// returns the run step. `extra_name`/`extra_mod` add a second named import
    /// for the SDPA tests, which need the shared harness on top of `backend`.
    fn add(
        self: BackendTest,
        root: []const u8,
        extra_name: ?[]const u8,
        extra_mod: ?*std.Build.Module,
    ) *std.Build.Step.Run {
        const mod = self.b.createModule(.{
            .root_source_file = self.b.path(root),
            .target = self.target,
            .optimize = self.optimize,
        });
        mod.addImport("backend", self.backend_mod);
        if (extra_name) |name| mod.addImport(name, extra_mod.?);
        const t = self.b.addTest(.{ .root_module = mod, .filters = self.filters });
        linkPlatform(mod, t, self.target, self.link_metal, self.sanitize_c);
        const run = self.b.addRunArtifact(t);
        self.test_step.dependOn(&run.step);
        return run;
    }
};

/// Applies the platform link settings every artifact in this build shares: libc
/// linkage, PIE and stack-protector-canary on the ELF/Mach-O targets, and, when
/// `link_metal` is set, the three macOS frameworks the Metal backend calls into.
/// Vulkan (libvulkan.so / libvulkan.1.dylib via the KosmicKrisp ICD) is loaded at
/// runtime through std.DynLib and needs no link-time dependency.
///
/// `sanitize_c` is threaded through here rather than set per module because
/// every artifact that needs it already calls this: the sanitizer has to cover
/// the whole test binary, including libc and the compiler_rt builtins, not
/// just the module this function was handed. `.off` leaves the flag off, so
/// the release binaries are byte-identical to a build without the option.
fn linkPlatform(
    mod: *std.Build.Module,
    compile: *std.Build.Step.Compile,
    resolved: std.Build.ResolvedTarget,
    link_metal: bool,
    sanitize_c: std.zig.SanitizeC,
) void {
    mod.link_libc = true;
    // Canaries on every function with a local array. Off by default, and the
    // engine parses attacker-controlled GGUF headers and weights, so the one
    // overflow worth guarding is the one in a decode loop.
    mod.stack_protector = true;
    // FORTIFY_SOURCE=2 needs optimization (`-O1` or above) to take effect;
    // every module this function serves is ReleaseSafe or ReleaseFast.
    // WASM/musl have no hardened lib calls to redirect, but the macro is
    // inert there, so it stays one line on every target.
    mod.addCMacro("_FORTIFY_SOURCE", "2");
    if (sanitize_c != .off) mod.sanitize_c = sanitize_c;
    // zig 0.16 ReleaseFast defaults to a non-PIE ET_EXEC on Linux.
    switch (resolved.result.os.tag) {
        .linux, .macos => compile.pie = true,
        else => {},
    }
    if (link_metal) {
        mod.linkFramework("Metal", .{});
        mod.linkFramework("Foundation", .{});
        mod.linkFramework("Accelerate", .{});
    }
}

/// A `-Dtest-filter` that matches nothing still compiles every test artifact,
/// runs zero of them, and exits 0: a green run that tested nothing. Report it
/// as a build failure instead, before the compile cost is paid.
///
/// Scans `test "..."` declaration names under `src/` and `tests/`. A filter
/// that matches a name the build does not compile (an unreferenced file, a
/// GPU-guarded test on a CPU-only host) still passes the check; the failure
/// this catches is the typo, which matches nothing at all.
///
/// Returns when every filter matched, and otherwise prints why and aborts
/// the configure before any test artifact is compiled.
fn rejectEmptyTestFilters(b: *std.Build, filters: []const []const u8) void {
    // The scan reads src/ and tests/ recursively at configure time, which
    // dependOnDirectoryContents cannot express (it is not recursive); without
    // this, a cached configuration would skip the check after a test rename.
    b.graph.poisonCache();
    const io = b.graph.io;
    const arena = b.graph.arena;
    const max_source_bytes: std.Io.Limit = .limited(16 << 20);

    const matched = arena.alloc(bool, filters.len) catch @panic("out of memory");
    @memset(matched, false);

    for ([_][]const u8{ "src", "tests" }) |root| {
        var dir = b.root.openDir(io, root, .{ .iterate = true }) catch continue;
        defer dir.close(io);
        var walker = dir.walk(arena) catch @panic("out of memory");
        defer walker.deinit();
        while (walker.next(io) catch |err| std.debug.panic("scanning {s}/ for test names: {t}", .{ root, err })) |entry| {
            if (entry.kind != .file or !std.mem.endsWith(u8, entry.basename, ".zig")) continue;
            const source = dir.readFileAlloc(io, entry.path, arena, max_source_bytes) catch continue;
            var lines = std.mem.splitScalar(u8, source, '\n');
            while (lines.next()) |line| {
                const name = testDeclName(line) orelse continue;
                for (filters, 0..) |filter, i| {
                    if (!matched[i] and std.mem.find(u8, name, filter) != null) matched[i] = true;
                }
            }
        }
    }

    for (filters, 0..) |filter, i| {
        if (matched[i]) continue;
        std.debug.print(
            "error: -Dtest-filter={s} matches no test name under src/ or tests/.\n" ++
                "A filter that matches nothing reports \"All 0 tests passed.\" and exits 0, so the\n" ++
                "run would be green without testing anything. Drop the flag to run everything, or\n" ++
                "list the candidates with: rg -n '^test \"' src/ tests/\n",
            .{filter},
        );
        std.process.exit(1);
    }
}

/// Name of a `test "name" {` declaration, or null for any other line.
fn testDeclName(line: []const u8) ?[]const u8 {
    const prefix = "test \"";
    if (!std.mem.startsWith(u8, line, prefix)) return null;
    const rest = line[prefix.len..];
    const end = std.mem.findScalar(u8, rest, '"') orelse return null;
    return rest[0..end];
}
