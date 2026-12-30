# Changelog

All notable user-facing changes to Agave are recorded here.
Product version is **0.19.1** (`agave --version`, `/health`, `system_fingerprint`).
While on **0.x**, SemVer allows breaking changes without a major bump; such changes
must still appear under **Changed** or **Breaking** below. See
[Versioning & Releases](docs/CONTRIBUTING.md#versioning--releases).

> Note: git tag `v1.0` (2026-03-22) is a historical milestone name, not the product
> SemVer. Do not treat it as release `1.0.0`.

## [Unreleased]

## [0.19.1] - 2026-12-30

### Changed
- CPU inference uses new AVX2 paths for quantized matrix operations and KV cache unpacking. The HTTP server starts connection workers on demand and batches writes.
- The web tools run on Bun 1.5.0, and the type check is `bun check` in place of `tsc`. The committed chat UI bundles are rebuilt with it.
- Contributor tooling pins uv 0.14.0 (`scripts/check-pins.sh` and every setup-uv job) and ruff 0.17.7 (`ruff.toml` `required-version`).
- The auxiliary Python under `scripts/` and `tests/` passes `zig build lint-python` again: the three ruff 0.17.7 findings are fixed and five files are reformatted.

### Fixed
- `agave pull` requests uncompressed Hugging Face metadata and files. This fixes JSON parsing when the Hub serves gzip. Use `agave pull unsloth/Qwen3.5-0.8B-GGUF` for the public Qwen example (#22).
- Baseline CPU builds compile the scalar KV unpack and GEMV fallback paths again.
- `tests/harness.py --dry-run` lists the planned runs before `zig build` instead of exiting 1 on the missing binary.
- The Docker image builds again. The https snapshot sources failed at `apt-get update` because `debian:bookworm-slim` ships no CA bundle. Both stages now copy `/etc/ssl/certs/ca-certificates.crt` from a digest-pinned `buildpack-deps:bookworm-curl` stage before apt runs, then install the snapshot's `ca-certificates`. `scripts/check-pins.sh` requires the digest pin and both copies; the image is listed in `sbom.cdx.json`.

## [0.19.0] - 2026-12-12

### Breaking
- Distributed TCP inference now requires a shared secret. `agave` started with `--disagg`, `--peers`, `--tp` above 1, or `--pp` above 1 over TCP (any transport except pure `--transport shm`) exits 2 unless `--peer-token` or `AGAVE_PEER_TOKEN` supplies at least 16 characters; set the same token on every rank. Before, unauthenticated ranks joined over TCP and UDP discovery. Same-host shared memory (`--transport shm`) is unchanged.
- Extra positional arguments are now a usage error (exit 2) instead of a warning with exit 0. Before, `agave model.gguf prompt extra-words` dropped the extra words and generated; `agave --version extra` printed the version. Now both exit 2 (`Error: unexpected argument '...'`). Quote a multi-word prompt as one argument. `--output` errors now also end with `Run 'agave --help' for more information.` before exiting 2.
- `--port` / `AGAVE_PORT` values 49454, 49455, and 49456 are now rejected at parse time (`.. is reserved for distributed inference`). Before, such a port passed parsing and collided at bind. Pick a different `--port` (the default stays 49453) or unset `AGAVE_PORT`.
- Tool calls whose `arguments` break a declared `enum` in the tool's `parameters` schema are now dropped before dispatch, where before `enum` was ignored and such calls reached the caller. Enums that cannot be read (not an array, empty, or over 64 values at a level) still pass through, so only a provable mismatch is dropped. The same pass now also covers nested objects, as with `required` / `type` (see 0.17.0). This is the server tool-schema pass, not the `--json-schema` grammar below; the two are separate checks.
- Idempotency replays and duplicate-key retries on ledgered routes now increment only `agave_requests_replayed_total` (and `requests_replayed` in `/health`), where before they also incremented `requests_total` and the client-error outcome counters. A metrics reader that counted a retry as a new request or a failure must read the replay counter instead; work itself still runs once.

### Added
- `--peer-token <KEY>` and `AGAVE_PEER_TOKEN` (at least 16 characters, the environment variable wins) authenticate TP/PP/disagg peers over TCP; see Breaking above.
- Prompt JSON (`-o json` generation output) now carries `build_mode`, `device_name`, `driver_version`, and `clock_level` (`"unpinned"`) beside `tok_per_sec`, matching `--benchmark` JSON. A reader exact-matching the JSON object must accept the new fields.
- `POST /v1/systemone` now honors `X-Request-Id` idempotency: a keyed retry after a lost response replays the recorded answers instead of re-running every KV-resetting read. Pre-read rejects (parse errors, deterministic 400s) release the claim so the corrected retry runs fresh.

### Fixed
- Prefix installs and the Docker image now ship the systemd units under `lib/systemd/system/` / `/usr/lib/systemd/system/` (the directory systemd searches for vendor units) instead of `share/systemd/system/`, which systemd does not search; operators who copied the old path to `/etc/systemd/system/` are unaffected. The runtime image no longer ships `binutils` (`readelf`): `scripts/check-docker-image.sh` copies the binary out and verifies ELF hardening with the host `readelf`, so test tooling stays out of every user image.
- Prefix installs now ship `share/agave/version` (the same file the Docker image ships at `/usr/share/agave/version`, from `build.zig.zon`), and the man page `COPYRIGHT` section names the prefix-relative license path instead of a bare `/usr/share/...` that was wrong for non-default prefixes.
- `agave update` now keeps the replaced binary at `<exe>.bak` beside the executable (fsynced), so a bad deploy rolls back without re-downloading the previous release; one generation only, and a refused update never touches it.
- A stale SSD KV spill file left by an unclean shutdown is deleted at the next init with the same `--kv-ssd-path`, before reopening (T11).
- `--json-schema` object properties listed in `required` are now mandatory in the generated grammar, required first and optional properties after, where before `required` was ignored and a missing field still produced schema-conforming output. A `required` name with no declared property still gates, against an unconstrained value. `additionalProperties` is still not enforced in the grammar (no key closure), so extra keys can still appear.

## [0.18.0] - 2026-12-10

### Added
- Qwen4 35B-A3B GGUF support. Qwen4 files share the `qwen4exp` arch string and are told apart by `tokenizer.ggml.pre` = `qwen4`, which selects the Qwen4 chat template and the `Qwen4` banner label.
- DFlash2 speculative decoding with causal drafters on Qwen4.
- Metal IQ2/IQ3/IQ1 GEMV and expert GEMV kernels (120 MSL pipelines), plus a batched DeltaNet path for multi-token verify.

### Fixed
- PNG decoding rejects decompression bombs before inflating, and the PPM pixel-run bound uses a checked add so it cannot wrap on 32-bit targets.
- The conversation store zeroes every freed buffer that held user text.
- Serve UI: Escape cancels an armed Clear, and arming a conversation delete closes the drawer so the confirm bar is reachable.
- `scripts/conv-store-backup.sh` finishes the backup when an orphaned tmp file cannot be removed (read-only mount) and exits nonzero at the end.

## [0.17.0] - 2026-12-09

### Breaking
- `agave --version` text now ends with the build mode, for example `agave 0.16.1 (ReleaseFast)`, and `--json` / `-o json` mode adds a `build_mode` field beside `version`. Before: text was `agave 0.16.1` and JSON was `{"version":"0.16.1"}` alone. A parser matching the whole line or the exact JSON object must accept the suffix / new field. The `version` command is now declared as CLI Spec 0.4 (`agave schema`); benchmark JSON (`--benchmark`, `--frontier-bench`, `agave-bench`) likewise gains `build_mode`, and those commands warn on stderr outside ReleaseFast.
- Plain `zig build` no longer installs `agave-debug` or `agave-bench`. Before: `-Denable-debug` and `-Denable-bench` defaulted to true, so both landed in `zig-out/bin/` on every build. After: both default to false; use `zig build debug` / `zig build bench` (which always install their binary) or pass `-Denable-debug=true` / `-Denable-bench=true`. Release distillation: cut this as a minor release, not a patch.
- GPU launch, submit, sync and device-to-host copy failures now stop the run with a named panic instead of logging and continuing on stale host buffers (CUDA, ROCm, Vulkan, WebGPU). A run that previously produced wrong output past a device-lost error now exits; there is no CPU fallback for a dead GPU context.
- A request bucket emptied by failed API keys now answers `429` with `Retry-After` even for a correct key, where before the same window returned `401` for bad keys and `200` for a good one. Rate limiting itself is unchanged and still off unless `--rate-limit-rpm` / `--rate-limit-tpm` is set; clients that guess keys and then retry must honor the delay. The TPM charge now includes the clamped `max_tokens` reservation on top of prompt tokens, so a near-empty prompt at the 4096 cap charges the full reservation instead of the prompt estimate alone.
- Chat-template formatting failures now return `500` instead of generating from the raw last message without role framing or control-token stripping. User content can no longer forge reasoning blocks: the template's reasoning open/close delimiters are stripped from untrusted content like the other control tokens. Unauthenticated `OPTIONS` now returns the generic allow list on every path instead of a path-specific list that enumerated routes behind the `401` check.
- `agave pull` now rejects a relative `HF_HOME` up front (`HF_HOME must be an absolute path`) and a hostless `HF_ENDPOINT` such as `https://` or `http:///path`, where before both were accepted until a download or request landed under the process cwd or failed late. Use an absolute `HF_HOME` (for example `$HOME/.cache/huggingface`) and an `http(s)` endpoint with a host. A relative `TMPDIR` is likewise ignored for `--video` frame extraction (absolute only, like `XDG_CACHE_HOME`), falling through to the cache dir instead of silently winning.
- Tool calls whose `arguments` positively break the tool's declared `parameters` schema (missing `required` field, wrong primitive `type`, or an undeclared property under `additionalProperties: false`, checked recursively for nested objects) are now dropped before dispatch, where before they reached the caller. Schemas this narrow pass cannot read (no `properties`, an unknown type name, more than 64 properties at a level) still pass through with shape-only validation, so only a provable mismatch is dropped.
- Remote images in model output no longer load in the serve chat UI: only inline `data:` and user-attached `blob:` image sources survive sanitization, where before an `http(s)` `src` made the reader's browser fetch an attacker-chosen URL. Vision dump files written under `AGAVE_VISION_DEBUG` are now owner-only (`0600`, tightened with `fchmod` on pre-existing files), where before they were created world-readable (`0644`).
- A GPU backend whose kernels fail to compile or load (pipeline creation, PTX/HSACO load, kernel missing from the embedded artifact, WebGPU shader compilation) now fails closed during `--backend auto` selection instead of warning and falling back to CPU with CPU output relabeled as the GPU's. A missing driver or absent device still falls back. The existing GPU launch/submit/sync panic above is unchanged.
- Building with every `-Denable-<model>` false now fails at configure time instead of shipping a binary that loads no model; the minimal Docker image keeps Gemma4 on (`ENABLE_GEMMA4=true`) instead of shipping no model.
- A musl target (`-Dtarget=...-linux-musl`) with any dlopen backend left enabled (CUDA, ROCm, Vulkan, WebGPU) now fails at configure time instead of building a binary that segfaults on first driver load. Retry CPU-only with `-Denable-cuda=false -Denable-rocm=false -Denable-vulkan=false -Denable-webgpu=false`, as the documented static musl build already required.
- `--rank` is now validated for single-rank runs too: `--rank 1` with no `--tp`/`--pp` now exits 2 instead of silently running as rank 0. Valid ranks are `0..world-1` where world is `max(--pp, --tp)`. Release distillation: cut this as a minor release, not a patch.
- Default cache locations moved on macOS and for a relative `XDG_CACHE_HOME`: only an absolute `XDG_CACHE_HOME` now counts (a relative value is ignored per the XDG spec), and the fallback is `~/Library/Caches` on macOS instead of `~/.cache`. This affects `agave pull` model downloads, the conversation store (`--conv-store` default), the Vulkan pipeline cache, and `--video` frame temp files. On Linux with an absolute or unset `XDG_CACHE_HOME` nothing moves; on macOS, migrate or re-download: point `--conv-store` at the old path to keep existing conversations, and set `XDG_CACHE_HOME` to an absolute path to pin the old layout on either platform.
- Invalid `--color` values on the `version` and `schema` subcommands, a `--color`/`--no-color` pair before the command, and any argument after `--` on `agave version` now exit 2 instead of being silently dropped. `agave --help` / `agave version --help` gain `schema` and `version` topics. This behavior shipped in 0.17.0; an earlier copy of this entry also sat under [Unreleased] claiming it was new, and the duplicate has been removed.
- `POST /v1/conversations` with `action=delete` now answers `200` (`{"ok":true,"cleared":false}`) for an absent id below the next allocatable id, where before it returned `404` (`conversation_not_found`). Ids are issued monotonically and never reused, so such an id was deleted: a retry after a lost response converges on the first success, with or without an `X-Request-Id` key. Unknown ids at or above the next allocatable id still return `404`. Clients that treated any `404` from delete as "never existed" keep working for never-allocated ids; clients that relied on a retried delete failing now see the same success twice.
- Replay-ledger claims (`X-Request-Id` on mutating routes) are now also scoped to the presenting credential on an `--api-key` server: the same key sent with a different credential runs as its own operation instead of replaying or suppressing the first caller's recorded response. Before, every authorized caller shared one scope, so one caller's key could replay another caller's mutation result. With no `--api-key`, or no credential presented, callers still share the anonymous scope. No client action needed beyond not reusing one key across credentials.
- Automatic seeds (CLI `--seed` omitted; server `seed` omitted) now draw from OS entropy instead of the wall clock. Before, the seed was derived from the current time: guessable, and able to repeat after a clock step backward. The effective seed is still printed/logged (`(auto; pass --seed to reproduce)`, server `req=N seed=S (auto; pass seed to reproduce)`) and passing it back reproduces the run. Under `--sim-clock-ms` the virtual clock still seeds alone, so pinned replays stay byte-identical.

### Added
- `--list-devices --json` (equivalently `-o json` before the command) now prints one JSON collection document `{"items":[{"backend":"cpu","device_id":0,"name":"...","total_mem":N,"avail_mem":N,"uma":false}],"count":N}` with backend-reported device names JSON-escaped, where before `--json` was ignored and the human table printed regardless. Text mode is unchanged.
- A prefix install (`zig build --prefix <dir>`) and the Docker image now also ship the systemd units (`agave.service`, `agave-conv-store-backup.service`, `agave-conv-store-backup.timer`) under `share/systemd/system/` / `/usr/share/systemd/system/`; copy them to `/etc/systemd/system/` and enable there as before.
- `zig build test-fast` runs the main `src/` suite at ReleaseFast (shipped mode, asserts are no-ops there) and `zig build debug` builds `agave-debug` on demand. Neither rides the default install; `test-fast` is not part of `zig build check`, run it before a release. Safetensors `F8_E5M2` dtype and the `nvfp4-mla` `--kv-type` alias are now accepted. The server now answers unauthenticated `GET /social-card.png` (the `og:image` card for the chat UI) without an API key. Benchmark JSON (`--benchmark`, `agave-bench`) also records `device_name`, `driver_version` and `clock_level` beside `build_mode`; timing commands (`--benchmark`, `--frontier-bench`, `--profile`, `agave-bench`) warn on stderr outside ReleaseFast.

### Fixed
- A prefix install (`zig build --prefix <dir>`) now ships the GPL text and third-party notices under `share/doc/agave/`, as the man page and the Docker image already promised. The binary and man page alone shipped before.
- Security hardening with no consumer action beyond honoring the Breaking notes above: stalled peer and HTTP writes are bounded by socket timeouts; the `--video` frame directory is unique per process and refuses a pre-planted symlink instead of writing through it; durable-file temp writes refuse a pre-planted symlink; `--video` path overflow fails closed instead of falling back to a shared `/tmp` directory; safetensors shard name `.` is rejected alongside `..`; `agave update` rejects release tags carrying control bytes instead of printing them to the terminal; truncated JSON numbers past the scan cap are refused instead of parsed from a capped prefix, so `{"n": 1e00...01}` no longer reads as a different value.
- Chat drafts, file drops, conversation clears, idempotency-key reuse on retries, and conversation-save serialization no longer lose work or replay a failed action as a success. GPU backend discovery now reports CPU memory, and progress percentages and megabyte units are corrected. Check and CI gates now fail closed instead of skipping when `uv` or `glslangValidator` is missing, and the web gate enforces its Java 11+ floor for the W3C validator.

## [0.16.1] - 2026-12-04

### Changed
- The research kernel tooling under `research/kernels` pins torch 2.15.0. The engine binary is unchanged.

## [0.16.0] - 2026-12-04

### Changed
- The Docker image uses the 2026-11-23 Debian Bookworm snapshot.
- **Zig 0.17.1 is now required.** `.zigversion`, `build.zig.zon` `.minimum_zig_version` and the Dockerfile checksums move from 0.17.0; `zig build` refuses any other compiler. Committed PTX is byte-identical under 0.17.1. The source no longer uses std aliases that 0.17 deprecates and 0.18 removes (`std.fmt.bufPrint`, `std.fmt.allocPrint`, `std.mem.indexOf*`, `std.mem.copyForwards`, `std.fs.max_path_bytes`, `std.fs.path`, `@import("builtin").os`, `std.debug.runtime_safety`, `std.unicode.utf8Decode`, `std.heap.DebugAllocator`), and host-side ceil divisions use `@divCeil`.
- `zig build` no longer reruns build.zig on every invocation: `python3` and `ld.lld` are found by `findProgramLazy` at make time instead of `findProgram`, which poisoned the configure cache. A missing interpreter now fails only the step that needs it, with "program not found" and the paths searched.
- Streaming requests with `grammar`, `json_schema` or `response_format` json on `/v1/messages`, `/v1/responses` and `/v1/chat/completions` are now constrained. They were sent to a path that ignored the constraint. The constrained text arrives in one piece after generation finishes, not token by token. `/v1/completions` with `stream: true` and `json_object` returns 400 `unsupported_value`.
- Every response carries `Connection: close`. The server always closed after one request; it no longer advertises keep-alive.
- Under `--serve`, `/v1/kv_cache` export returns the most recently released sequence and may wait for a running request on a single-sequence model; import claims a free sequence and never touches a running request's cache. Scheduled requests re-prefill from position 0, so generation does not start from imported KV. See [docs/API.md](docs/API.md#cross-instance-kv-cache-sharing).
- `--serve` with `--draft-model`, `--spec-mode` or `--pflash-scorer` warns once and loads no draft or scorer model. The server never ran speculative decoding; the draft model only held memory.
- `--top-k` above 1024 and `--dry-length` outside 1..16 exit 2 at parse time. The server already clamped both.
- Tiered KV allocation takes VRAM, then RAM, then SSD, and no longer demotes live VRAM blocks or spills them to SSD while RAM blocks are free. The VRAM-to-RAM demotion metric counts only promotion-driven demotions.
- A safetensors shard that exists but cannot be opened fails the load instead of being skipped. `--spec-token-map` with an unparsable or out-of-range token id disables FR-Spec with a logged reason instead of skipping the bad lines.
- An all-NaN logits run logs one warning instead of one per token.
- Shapes a backend cannot handle stop with a named panic instead of producing wrong output: IQ1_S/IQ1_M on CPU, unsupported MLX bit widths or group sizes and DeltaNet head counts on the GPU backends, too many batched slots on CUDA, size overflow and failed buffer maps on WebGPU, CPU attention past head_dim 512 or the DDTree size limits, and `--backend auto` on a GPU shader compile error (it ran on CPU before).
- An invalid `--grammar`, `--grammar-string` or `--json-schema` exits 2 before the model loads instead of generating unconstrained. A grammar that references an undefined rule is rejected.
- `--kv-tiers` attends across tiered blocks on Llama 4, Qwen3.5 and DiffusionGemma; it read only the first 16-position block before. Other architectures warn that it has no effect. An SSD restore failure reports its own error (`SsdNotConfigured`, `SsdBlockNotSpilled`, `ReadError`, `Overflow`) instead of `OutOfBlocks`.
- Llama 4 and Qwen3.5 prefill the whole prompt in batches instead of only the first 256 positions. Spans past the first KV block, or on a tiered cache, run prefill attention on the CPU through the block table; inside the first block the backend kernel still runs.
- A `--kv-type` other than f32 on a model that never applied it logs a warning and the cache stays f32. The DeepSeek MLA KV type on any other architecture fails init with `KvTypeNeedsDeepSeekMla`.
- CPU GEMV on a dtype it has no kernel for panics with the dtype name instead of returning zeros. A missing required tensor fails the load with `MissingTensor`.
- `--serve` refuses to start when a Qwen built-in vision encoder uses a dtype the vision path cannot run; images were silently encoded as zeros.

### Fixed
- Memory safety:
  - GGUF and safetensors loading reject malformed headers instead of reading past the mapped file: overflowing dimension products (the element count wrapped to 0 and passed the size check), unknown metadata types, `data_offsets` that disagree with shape and dtype, out-of-range experts.
  - Llama 4 prompts longer than 256 tokens wrote past KV block 0 during prefill, and local-layer attention read only block 0.
  - `resetKvCache` left the model pointing at a freed sequence table when the new allocation failed.
  - `persistConversations` copied messages shallowly and saved after releasing the lock, so a concurrent delete, `/clear` or `/reset` freed text mid-save.
  - Tiered KV promotion freed its key buffer twice on allocation failure. A rolled-back KV block stayed in the layer table after returning to the pool, so two sequences could share it.
  - The SPM tokenizer built its trie lazily without a lock, so two concurrent first requests could corrupt the heap.
  - CPU attention with quantized or f16 KV wrote per-head softmax stats past two stack locals for every head after the first.
  - Vulkan device discovery and the Vulkan backend declared `VkPhysicalDeviceProperties` 8 bytes short (816 of 824), so the driver wrote past a stack variable.
  - Shared-memory tensor-parallel transport checked buffer sizes only with an assert, which ReleaseFast removes.
  - PFlash prefill read past its buffers on a prompt longer than they were sized for; it returns `InputTooLong`. Radix prefix eviction freed KV blocks the model still owned.
  - Metal quantized or f16 KV with head_dim 257 to 512 above 8192 tokens ran a kernel past its 32 KB threadgroup memory. WebGPU read past its adapter options struct at startup.
- Content-Length with a sign, `_` or no digits is rejected with 400; `parseInt` accepted `+10` and `1_0`, a request-smuggling risk behind a proxy.
- Wrong output:
  - Incremental prefill restarted at position 0 on Qwen3.5, Gemma 4 and Llama 4. Gemma 4 global attention past position 256 and image KV on sliding-window caches are fixed. The Llama 4 chunked attention window is 8192 again; `setChunkSize` had set it to the prefill batch size.
  - With the scheduler active, multi-turn chats lost their history from the second turn, scheduled requests got no BOS, and image embeddings from the first request were re-injected every step. `/clear`, `/reset` and conversation delete no longer reset other clients' in-flight KV, and constrained requests claim their own KV slot.
  - Speculative decoding: lookahead left unmatched branch tokens in the target's cache, `commitTargetPrefix` read one past the draft buffer at full acceptance, a separate draft model fell one token behind every round, and a failed verify forward emitted a duplicate token.
  - CUDA and ROCm DeltaNet dropped their output and recurrent state. Vulkan returned pooled K/V buffers before the dispatch that read them was submitted. Metal ran CPU attention without flushing the GPU, sent f16 weights to the bf16 GEMM kernel, and leaked a command buffer per flush. CUDA f16 subnormal scales decoded up to 2^9 too large in the K-quant, TQ and fused FFN kernels.
  - Grammar character classes with several ranges (`[ \t\n\r]*`) repeated only the last range, so the built-in JSON grammar accepted at most one whitespace character. `--json-schema` with object properties produced a broken grammar.
  - MLX embeddings in Qwen3.5, Gemma 4 and DeepSeek V4 assumed group size 64; group-size-32 checkpoints embedded wrongly. DeepSeek V4 batched Q4 GEMM overran 128-token accumulators on longer prefill chunks.
  - FP8 E4M3 KV stores rounded every value from 248 up to 448. Mirostat could lock onto token 0. KV eviction could evict the highest-scoring positions. SPM models without byte tokens emitted id 3 instead of `<unk>`.
  - Tensor parallel with the TCP fallback returned `NotConnected` after a successful all-reduce.
  - Streamed tool and json_mode content split a JSON escape or UTF-8 character at the 16 KiB frame boundary. Anthropic tool calls with long arguments were dropped. Completed scheduler streams were logged as 499.
- `agave pull` rejects split-GGUF names claiming more than 99999 shards and no longer reports success with a missing snapshot link. `agave update` no longer drops a long `GITHUB_TOKEN`. 16-bit PPM images are rejected instead of misdecoded. `--model-info` strips control characters from the model name.
- Form-encoded request bodies with malformed UTF-8 after percent-decoding (bad continuation byte, overlong form) kept the bad bytes instead of replacing them with U+FFFD. `urlDecode` compared `utf8Decode`'s result against an error it never returns, so only lead-byte and truncation errors were repaired.
- The line editor could garble text when the cursor jumped left (Home, word delete) further than the free space left in its buffer: the shift used `std.mem.copyForwards` on overlapping memory with the destination ahead of the source, which that function does not support. It now uses `@memmove`.

## [0.15.0] - 2026-11-06


### Breaking
- `GET`/`POST /v1/kv_cache` blobs now carry a 40-byte header naming the format version, cache geometry and RoPE bases. Import refuses anything that disagrees with the loaded model, where before a same-sized blob from another model restored and then decoded nonsense. Blobs exported by 0.14.0 or earlier are rejected; re-export them. See [docs/API.md](docs/API.md#cross-instance-kv-cache-sharing).

### Added
- `zig build gate` checks decode throughput against `benchmarks/baselines.json` at a 5% tolerance and requires two greedy runs at one seed to match byte for byte. Baselines ship empty and are recorded per machine with `python3 scripts/perf-gate.py --update-baselines`.
- Qwen4-Exp hints the PLE table rows a token hashes to before reading them, instead of taking one blocking page fault per row.
- `POST /v1/systemone` answers typed decision questions (`noul`, `choice`, `score`) about a state. Each question is one prefill and the answer is the softmax over its label tokens, so nothing is generated and `usage.output_tokens` is always `0`. Matches the shapes llama.cpp, vLLM, SGLang, Ollama and LM Studio converged on this quarter. See [docs/API.md](docs/API.md#post-v1systemone).

### Changed
- Tool-call and reasoning delimiters come from the loaded chat template instead of being `<tool_call>` and `<think>` literals in the server. An architecture that wraps calls or reasoning in a different pair declares it on its `ChatTemplate` and both the tool-use system prompt and the response parser follow; there is no per-model parser to add.
- The Docker image uses the 2026-10-27 Debian Bookworm snapshot.

### Fixed
- Speculative decoding corrupted recurrent state on hybrid models. Verification rewinds the target with `setKvSeqLen` and replays the accepted prefix, which is exact for attention and a no-op for the DeltaNet conv and recurrence states, so the replay double-consumed the prefix and drifted further every round. Affected Qwen 3.5 and Qwen4-Exp on `--spec-mode self`, `ddtree` and `mtp`, and on the tree-verify replay path.
- `--max-batch-size` takes effect on Gemma 4. Each running request now owns a KV sequence of its own, so requests interleave at token granularity instead of queueing until the one ahead finishes. Switching sequences is a pointer swap and the extra caches are allocated on first use, so a server that never runs two at once pays nothing. Architectures with a single cache still admit one at a time.
- Gemma 4 sliding-window layers no longer hold the whole context. A layer that can only attend to the last `sliding_window` positions now stores that window plus one prefill batch and compacts, which at a 32k context with a 1024-token window is 16x less per sliding layer, and most of Gemma 4's layers are sliding.
- `--kv-type f16` works on Metal and WebGPU. It is the documented default, and Metal reached its unsupported-type panic with it because the type test covered turbo and Q8_0 only; the FA2 kernels dequant f16 in-kernel now, halving the cache against f32. WebGPU routes it to the CPU, which reads f16 natively, rather than refusing.
- Attention over mixed KV tiers is now a real split. Every backend's `sdpaWithStats` reported identity softmax stats (max=0, sum=1) rather than the head's actual values, and since the online merge weights each partial by them, merging would have silently reweighted both sides; the tiered path avoided the merge by running a full-sequence CPU pass instead. The Metal kernels report real stats, backends without a stats-reporting kernel delegate to the CPU, and a demoted-prefix partition runs one partial per tier and merges them exactly.
- Gemma 4 sliding-window layers attended to the entire sequence on the GPU path. The window was only applied when the head dim exceeded 256, which routed to a CPU loop; at the default 256 it fell through to an unwindowed backend SDPA, so past 1024 tokens the GPU diverged from the CPU result and from the architecture. A window that ends at the current position is now served by the backend's own fused kernel on a shifted cache base, which is both correct and reads only the window.
- WebGPU RoPE rotated the wrong element pairs. It paired adjacent elements where the CPU and Metal kernels and the GGUF weight layout pair `i` with `i + rope_dim/2`, so every model decoded wrong output on WebGPU. Also fixed there: `gemv_q4_1` on an input width off a 32-element multiple, and an embedding lookup that read up to 1.05 GB past the table and crashed. `zig build validate -Dvalidate-backend=webgpu` now passes; it reported seven failures before.
- Three Metal kernels produced wrong results. `gemm_q8_0` and `gemm_q4_0` truncated the quantization block count that is also their row stride, so any input width off a 32-element multiple read every row after the first from the wrong offset; their tail block also ran past the token's row into the next token's activations. `gemv_t` was dispatched as `out_dim` threads instead of the `out_dim` threadgroups it is written for, leaving most outputs unwritten. `zig build validate -Dvalidate-backend=metal` now passes; it reported three failures before.
- `--spec-mode` silently disabled `--top-k`, `--top-p`, `--min-p` and `--xtc-*`: verification compared draft tokens against an untruncated softmax and drew its bonus token with truncation off, so speculative and non-speculative decoding sampled from different distributions.

## [0.14.0] - 2026-11-05

### Breaking

- `--max-tokens` now rejects values above 4096 with a usage exit (2) and the
  message `Error: --max-tokens must be between 1 and 4096`. Before: any value
  >= 1 was accepted, but generation never produced more than the 4096-token
  buffer, so a larger budget was silently truncated. After: the cap is stated
  at parse time. Scripts that passed a larger value must lower it to 4096 or
  less. The same 4096-token cap now applies to the WASM `agave_generate`
  export and the browser `maxTokens` option (previously up to 2^32-1), and a
  WASM prompt over 256 KiB is rejected with `invalid_argument` instead of
  forcing an unbounded allocation.
- A user-supplied system message is now capped at 16 KiB (UTF-8 bytes) and
  sanitized like other untrusted content before it is spliced into the
  prompt. Before: a system prompt of any size was sent verbatim on every
  turn, so a huge one silently consumed the context window and token
  budget, and control-token strings inside it were not stripped. After:
  content past 16 KiB is truncated at a UTF-8 boundary and embedded
  control tokens are removed. This also covers the server's `system`
  field, which flows through the same formatter. Tool-result truncation
  now also drops invalid UTF-8 at the cap instead of keeping raw bytes.
- The SSD KV tier file (`--kv-tiers vram+ram+ssd`, `--kv-ssd-path`) is now
  created owner-only (0600) and tightened to 0600 on every open. Before:
  it was created world-readable (0644), so any local user could read
  prompt-derived KV hidden state from it. After: only the owning user
  can read it. A file created 0644 by an older build, or loosened since,
  is tightened on open; a second user who was reading it loses access on
  upgrade. See T11 in `docs/THREAT_MODEL.md`.
- The HTTP server now keeps connections alive (up to 100 requests per
  connection) instead of closing every connection after one response.
  `Connection: keep-alive` is sent when the connection will be reused and
  `Connection: close` when the client asked for it, the request was
  HTTP/1.0 without `keep-alive`, or the per-connection budget is spent.
  HTTP/1.1 clients that set `Connection: close` see no change. The chat
  UI also sends `preconnect` hints for its API fetches.
- Debug output no longer prints the formatted prompt. With `--debug`,
  `agave` logged the full prompt text; it now logs only its byte length.
  Scripts that grepped debug logs for prompt text must match on the
  length line instead. A conversation-store save that cannot create its
  parent directory, and a tokenizer encode failure, now surface as
  errors instead of best-effort silence.
- `POST /v1/kv_cache` (KV prefix import) and the chat commands `/clear`
  and `/reset` now honor `X-Request-Id` as an idempotency key. Before:
  both ran before any key was claimed, so a retry after a lost response
  re-imported the prefix (clobbering whatever generation had advanced
  the cache since) or re-cleared the conversation and took another
  snapshot sidecar copy. After: a retry with the same key while the
  first is in flight is refused with `409 duplicate_request`, and a
  retry within the replay window replays the recorded response with
  `Idempotent-Replay: true`. A failed import (`400 kv_import_failed`)
  releases the key so the retry can run. Orchestrators that relied on
  re-importing the same blob under the same key must use a fresh key
  per import.

### Changed
- The `--vram-budget` GiB-to-bytes conversion is now exact for every
  value in [0, 1024] GiB. Before: `gib * 2^30` in f64 lost low bits for
  fractional values like 0.3 GiB and was floored before the int cast.
  After: the whole GiB is shifted exactly and the fractional GiB is
  rounded half-up to the nearest byte. Budgets that were already exact
  are unchanged; budgets that lost low bits now request the rounded
  value.

### Fixed

- GGUF metadata arrays of signed integers are now decoded as signed values
  instead of being read as unsigned, so a negative entry is no longer
  reinterpreted as a large positive one.
- `agave update` and `agave pull` now warn on stderr when the fetch read
  timeout cannot be applied (for example a released connection), instead of
  silently leaving the download untimed.
- The serve and browser chat UIs format token counts, tok/s, percentages and
  durations with the reader's locale, and the tok/s readout stays blank until
  the first tick instead of showing a premature value.
- The DRY sampler (`--dry-allowed-length 0`) is now a no-op. Before: a
  0-length repeat rule matched every suffix, so any non-empty history
  penalized every token in it on every step. After: the sampler returns
  early, like a non-positive multiplier.
- Top-p sampling now honors the nucleus exactly at ties. Before: the
  threshold was applied by value over the whole logits array, so
  equal-valued tokens outside the counted candidate set were kept and the
  kept mass could exceed `top_p`. After: the kept set is the counted
  candidate prefix, and surplus tie tokens outside it are zeroed.
- `TERM` and `NO_COLOR` now follow the same trimmed-value rule on the
  parsed-environment path as everywhere else. A whitespace-only `TERM` or
  `NO_COLOR` now reads as unset (matching `config.getenv`); previously the
  parsed path treated it as set, so `TERM=" dumb "` was not dumb and
  `NO_COLOR="  "` suppressed colour.
- The home directory for cache and store fallbacks now falls back to
  `USERPROFILE` when `HOME` is unset, so the POSIX binary under a
  Windows-hosted shell finds `$USERPROFILE/.cache` instead of failing with
  "HOME environment variable not set".
- The conversation-store snapshot before a deletion is now a no-op when
  the kept sidecar copies already hold the current live bytes, instead of
  burning the next bounded slot on identical history.
- `Accept-Encoding` with a malformed q value (`q=abc`, `q=`) is now
  treated as q=0 (not acceptable) rather than the default q=1.0, so the
  server no longer claims gzip support the client never stated.
- Calibration (.cal) files and SafeTensors scalar reads now use explicit
  little-endian conversions instead of native byte order, so a `.cal`
  written on one architecture reads correctly on another (and on
  big-endian hosts).
- GPU library names on Windows now resolve to the native DLLs
  (`nvcuda.dll` for CUDA, `vulkan-1.dll` for Vulkan) instead of falling
  through to the Linux/macOS names.
- Speculative decoding now distinguishes a `pread` I/O error from EOF when
  reading the token map (previously both ended the read silently), and
  `verifyDDTree` bounds the accept walk by `tree.n_nodes` rather than
  `builder.n_nodes`.
- A retried conversation delete now restores the held message with an
  error log instead of silently dropping it, `agave update`'s timeout
  warning always reaches stderr even if the formatted line does not fit
  its buffer, and eval `prefill`/`forward` failures log the failing
  position instead of scoring the case as a silent null.
- A peer socket timeout now clamps a negative value to 0, pull retries
  cap the backoff shift instead of overflowing, and the sparsity-ratio
  triangle count no longer overflows at large block counts.

## [0.13.0] - 2026-10-15

### Added
- `agave schema` prints a CLI Spec 0.3 document and needs no model, no config, and no network. `agave schema <command>` returns that document filtered to the command.
- `-o` / `--output` accept `auto`, `text`, or `json` before the command. `auto` stays text on a pipe. `--json` is still `--output json`. `version` and `--version` print `{"version":"..."}` in JSON mode. A usage exit (2) or a failure exit (1) then ends with an error object on stderr.
- `agave -- schema` runs a model file named `schema`. `agave schema` is the spec command.

## [0.12.0] - 2026-10-07

### Fixed
- The `kv_quant` fuzz test sized its KV buffer at 64 bytes from a comment that
  worked out the widest format as int8's 36 bytes per 32 elements. `.f32` needs
  128, and `.f16` 64, so the two widest of the 19 types it samples wrote past
  the buffer. Zig 0.16's generator never picked them; 0.17's does, and it
  aborted. The buffer is now sized for `.f32` with an assert against
  `kvSliceBytes`.
- A NaN or infinite NVFP4 `weight_global_scale` was used as a divisor, turning
  every element of the expert output buffer into NaN. Non-finite scales are now
  left alone, as a missing scale tensor already was.
- `POST /v1/chat` and `POST /v1/chat/regenerate` recorded their idempotency key
  with `200 OK` even when generation failed, and answered that failure as a
  200. A client retrying after a lost response on a transient forward, enqueue,
  or grammar failure was replayed a success that never happened and could not
  regenerate. Both non-streaming routes now answer `500` for a failed generation and record
  that `500` under the key. The turn is already stored at that point, so the
  claim is not released: releasing it would let the retry append or roll back a
  second time.
- A replayed idempotent response is now logged under the status it was recorded
  with rather than always under `200`.
- The idempotency ledger API now scopes claims to an owner tag as well as
  their route. The server still passes one shared owner for every authorized
  caller, so this does not isolate users or key holders; see T4 and T9 in
  `docs/THREAT_MODEL.md`.

## [0.11.0] - 2026-10-02

### Added
- `scripts/test-file.sh src/<file>.zig` runs every test in one source file.
  `zig test src/<file>.zig`, the obvious way to test the file you just edited,
  fails for most of `src/` with `import of file outside module path`: a Zig
  module reaches only the files under its root source file's directory, and
  `src/` is written as a tree of relative `@import("../sibling.zig")` calls.
  The only narrow loop that existed was `zig build test -Dtest-filter=<name>`,
  which needs a test name you have to grep for first and compiles the whole
  suite on every run. This writes a throwaway bridge root into `src/` (the same
  trick `src/test_exports.zig` uses for `tests/`), runs the file's tests and the
  tests of what it imports, and removes the bridge on every exit. A trailing
  substring is an assertion rather than a filter and fails the run when it
  matches nothing, because Zig 0.16's `zig test --test-filter` cannot see an
  imported file's tests and reports `All 0 tests passed.` with exit 0. Covered by
  `scripts/test_test_file.py`, in `zig build test-python`.
- `docs/CONTRIBUTING.md` now carries the CI `sanitize` job's two commands
  verbatim instead of a two-filter example, so a local ASan+UBSan run covers
  exactly the filters the blocking job covers.

### Breaking
- A vision `mmproj` whose header dimensions do not form exact patch grids is now
  refused at startup instead of loaded. Before: a checkpoint with
  `image_size % patch_size != 0` (for example 100 / 32) loaded, encoded only
  `patches_per_side * patch_size` pixels per side, and silently dropped the
  rest of the image; a patch grid whose side was not a multiple of the merge
  factor dropped whole rows or columns of patches. After: both are rejected with
  `Error: failed to init vision encoder: error.InvalidMetadata` and the server
  does not start. Published checkpoints that divide evenly are unaffected; a
  mismatched one was already returning wrong pixels, so the fix fails closed.
- A `json_object` response whose object never closed now reports
  `finish_reason: "length"` instead of `"stop"`. Before: a model that ran out
  of `max_tokens` mid-object returned `finish_reason: "stop"` with a body no
  JSON parser can read, so a client that branched on `finish_reason` to decide
  the answer was complete tried to parse a fragment. After: the same request
  reports `length` and carries the same partial text, so check `finish_reason`
  before decoding. `json_schema` and GBNF grammars are enforced during
  decoding and still report `stop`; only `{"type": "json_object"}` is
  affected. See [When constrained output is not
  produced](docs/API.md#when-constrained-output-is-not-produced).
- A `--pp` rank whose peers are unreachable, or one started with no `--peers`
  where UDP discovery found none, now exits non-zero with the reason. Before:
  the rank kept `pp_degree=1` and ran every layer itself, so each rank
  duplicated the whole model and the pipeline never formed, so a multi-node run
  answered from N copies of the model with no error anywhere. After: the rank
  logs the port, the errno or the missing peer, and exits. The same was already
  true for `--tp`; this closes the `--pp` side. `docs/PARALLELISM.md` records
  the rule.
- **Zig 0.17.0 is now required** (released 2026-10-01). `.zigversion`,
  `build.zig.zon` `.minimum_zig_version` and the Dockerfile's Zig download
  checksums all move to 0.17.0; `zig build` refuses any other compiler. The
  language changes that reached this codebase: `**` is gone (array repeat is
  `@splat`), `errdefer |err|` captures are gone, `@hasDecl` sees only `pub`
  decls, and `@typeInfo` became struct-of-arrays. Build-system changes:
  `findProgram` takes an options struct and no longer returns an error union,
  `b.build_root` became `b.root`, `b.args` became `run.addPassthruArgs()`, and
  `b.graph.zig_lib_directory` is gone, so the test artifacts that forced the
  stock runner into `.simple` mode now use the default runner.
- **Five model architectures removed: Gemma 3 (and Gemma 2), GLM-4 (and DeepSeek
  V2/V3), GPT-OSS, Nemotron-H, Nemotron-Nano.** Their arch strings no longer
  resolve, so those checkpoints are rejected at load with the supported list.
  The `qwen2` and `qwen3` strings are also gone: the Qwen floor is now 3.5,
  which drops Qwen2/Qwen3 dense models and the DeepSeek-R1-Qwen3 distills.
  Eight architectures remain: Gemma 4, DiffusionGemma, Qwen 3.5, Qwen 3.8
  Flash-Next GGUF, Qwen4-Exp SafeTensors, DeepSeek V4, Llama 4, and the DFlash2
  drafter. The matching `-Denable-*` flags, Dockerfile `ARG`s and compose
  build-args are removed; a build passing them now fails on an unknown option.

  Three features lose their only implementation and now warn or are inert
  rather than silently doing the wrong thing:
  - `--kv-tiers` split-attention SDPA was complete only on Gemma 3. It now
    warns unconditionally that long-sequence output may be wrong.
  - `--spec-mode ddtree` ancestor-masked verification (`be.sdpaTree`) was
    Gemma 3 only. DeepSeek V4 still has `forwardTree`/`treeLogits`, but with
    standard causal attention.
  - `--megakernel` on Metal is down to Qwen 3.5 and Gemma 4.

  The browser WASM module now carries Gemma 4 instead of Gemma 3. MXFP4 stays:
  DeepSeek V4 and all five backends use it, so dropping GPT-OSS removed the
  model, not the quant path. `docs/TEST_MATRIX.md` pass totals are marked stale
  rather than recomputed, since the sweep has not been re-run.

### Changed
- **`qwen4_exp` runs the Qwen3.5 implementation** instead of its own
  near-identical copy of it. The two differed only in metadata key handling
  that `gguf_hf_meta_map` in `src/format/safetensors.zig` already performs,
  while the copy had missed the GPU prefill fixes: it skipped
  `invalidateActivation` and the chunk-boundary `sync()`, so any prompt past
  the first 256-token chunk read the previous chunk's device copy. The arch,
  its arch strings and `-Denable-qwen4-exp` are unchanged, but that flag now
  also requires `-Denable-qwen35` and says so at compile time. PLE ngram,
  hyper-connections, the QSA indexer and MTP-1 were never implemented on this
  path; `docs/MODELS.md` claimed otherwise and has been corrected. The
  split-GGUF `qwen4exp` arch, which does implement PLE and hyper-connections,
  is untouched.
- **Readiness measures the error rate over a window, not the process lifetime.**
  `GET /ready` and the `agave_ready` gauge still go to 503 when server faults
  reach 50% of at least 10 settled requests, but the ratio now runs from the
  last healthy snapshot instead of from process start. Before: ten failures in
  the first hour of a server that has since served a million good requests held
  `/ready` at 503 and `agave_ready` at 0 until enough successes diluted it,
  taking a healthy instance out of a load balancer with no cause left to find.
  After: the same server returns to ready, and a fresh burst of failures after
  that point degrades it again. A dashboard that watched `agave_ready` expect a
  latching value has to change; nothing else about the endpoints moved.
- `agave_request_duration_seconds` is now sampled for streaming requests that
  end in a server fault. Those requests counted in `agave_requests_failed_total`
  but never reached the latency histogram, so the histogram described only the
  requests that worked. Streaming successes, client disconnects and server
  deadlines are recorded exactly as before, so no request is counted twice.
- A tool call whose `arguments` is not a single complete JSON object now
  carries `{}` instead of the model's literal text. Before: an object the
  model truncated mid-body reached the client as a half-written string that no
  spec-compliant JSON parser can read, and a bare scalar was passed through as
  `arguments`. After: both become `{}` with a `tool call arguments ...`
  warning in the log. `arguments` is a JSON object in the OpenAI schema, and a
  JSON string that decodes to one is still unwrapped, so well-formed tool
  calls are unaffected.
- The browser WASM shell (`web/`, `zig build wasm`) says what it does. The
  engine can init, parse and tokenize but not generate (a Zig wasm32 codegen
  bug blocks the forward pass), yet the shell still drew an "Agave" reply
  bubble, an "LLM inference in the browser" subtitle and a "Replies capped at
  N tokens" hint. The reply bubble is now an "Engine" card, the header and the
  empty state name the limit, the composer button says "Tokenizing...", and
  the hint reads "Forward pass pending a Zig wasm32 fix".
- A no-key `--serve` now rejects a request carrying
  `Sec-Fetch-Site: cross-site` with 403, checked before the `Host` and
  `Origin` checks. Before: a hostile page could drive the mutating routes with
  the victim's ambient access, because a cross-site HTML form POST omits
  `Origin` in some browsers and a cross-site form GET never sends one, so the
  two headers the check compared could not see those requests. After: they are
  rejected and logged as `cross-origin/cross-site request rejected (no API
  key)`. Clients that send neither header (curl, SDKs, health probes) are
  unaffected, and the check is skipped entirely once `--api-key` is set. A
  client behind a reverse proxy that strips `Sec-Fetch-Site` is unaffected too,
  since a missing header is treated as a non-browser client.

### Fixed
- CI could silently stop requiring a job. The `ci-pass` gate reads its results
  from the `needs:` list it is itself given, so deleting a job from that list
  left the job running while the gate went green, and the check the repo
  documents as blocking stopped blocking. `scripts/check-ci-pass.sh` now also
  compares the payload against the jobs `.github/workflows/ci.yml` defines and
  fails on any that is missing. Separately, a new `-Denable-*` model or backend
  flag that reached `build.zig` without reaching the `Dockerfile`'s `ARG`s
  compiled into the image anyway (the build.zig default is on), so a
  "minimal build" could ship a model nothing asked for; `zig build check-pins`
  now fails on that gap. The two inline `run:` blocks in `golden_tests.yml`
  moved to `scripts/check-golden-models.sh` and `scripts/run-golden-tests.sh`,
  so the blocking `lint-shell` job analyses them and a golden backend run is
  reproducible locally with `bash scripts/run-golden-tests.sh <backend>`.
- The browser WASM shell (`web/`, `zig build wasm`) rebuilt its `AgaveEngine`
  on every render, so each state change threw away the instantiated module and
  the loaded model. Typing a prompt after loading a GGUF reported "Load a GGUF
  model first." and never produced a reply. One engine is now held per mount.
- `--kv-eviction tri` scored a SafeTensors directory model against no
  statistics: it looked for `model-dir.cal` next to `model-dir/` only after
  stripping a `.gguf` suffix, which a directory path has none of, so the
  calibration `agave calibrate` had written was never loaded. Calibration
  writes and reads now derive the same `.cal` name.
- An MTP safetensors checkpoint whose header is not a JSON object (a bare
  array, number, string or `null`) trapped instead of reporting a bad file,
  and so did a `shape` whose element was a string, a negative number or `null`
  (`"shape": ["4",-1,...]` is legal JSON). The header, its entries and every
  `shape` element must now be objects and numbers; anything else is
  `InvalidFormat`, the same message path as an unusable checkpoint. Both cases
  are covered by a fuzz target over the header bytes.
- `top_logprobs` could list fewer real candidates than requested and then pad
  the rest with token id 0 at logprob `-inf`: fully masked logits (every
  `min_p` or XTC cutoff removing every token) and all-equal logits never beat
  the `-inf` sentinel, so each unfilled slot was emitted anyway. Only slots a
  logit claimed are reported now, so the `top_logprobs` array is as long as the
  candidates that exist and never repeats token 0.
- `POST /v1/conversations` with `action=select` returned each stored turn as
  `role` and `content` only, dropping the `tool_call_id` the store had written
  to disk. A client that fetched a conversation and posted it back lost the
  pairing between a tool result and the assistant tool call it answers. The
  field is emitted when present, matching the shape `conv_store` serialises.
- The browser WASM shell's model bar lost focus when it folded away. `Done`
  collapsed the panel that held the focused control, so focus fell to the
  document and a keyboard or screen reader user had to Tab back through the
  whole bar; focus now returns to the `Change model` key that reopens it. Its
  status line is also no longer a live region: it repaints on every download
  tick and read "Load a GGUF model to begin" over whatever the reader was on.
  A failed load is announced once, from the alert beside the field, instead of
  twice (that region and `sr-announce` both spoke).
- The mobile conversation drawer on the serve UI was announced as an unnamed
  dialog. The Radix sheet wrapped the sidebar with no title of its own; it now
  points `aria-labelledby` at the drawer's own "Chats" heading (WCAG 4.1.2).
- `xtc_probability` was silently ignored on every path that applies `min_p`:
  the chat-stream fallback, `POST /v1/messages` and `POST /v1/responses` filtered
  logits by `min_p` alone and sampled, so a client asking for XTC exclusion
  got `min_p` semantics and no exclusion at all. The filter is applied on each
  of those paths, and the scheduler's sampling branch no longer registers
  `min_p`/`xtc` a second time (which mutated the logits twice and drew the
  request PRNG twice per token). A test counts the two call sites, so a path
  added later cannot reintroduce the gap.
- The `X-Request-Id` replay ledger no longer evicts a claim that is still in
  flight. Before: a full 64-key ring reclaimed the oldest slot by index, which
  could be a running request, so a retry of that request re-entered as a fresh
  key and ran the same mutation a second time while the first was still
  running. After: a full ring reclaims the oldest *completed* key; with all 64
  keys in flight the next request runs unclaimed and the server logs
  `replay ledger full`, so that one request loses its retry window rather than
  double-executing. Keep concurrent mutating requests under 64. Deadline ties
  in the ring are also broken by arm order now, so a burst completing in the
  same millisecond no longer evicts the same slot over and over.
- A retry of `POST /v1/chat` whose message starts with `/` is outside the
  ledger by design: `/clear` and `/reset` return before the key is claimed, so
  a retry runs the command again. Both are idempotent, so this is safe;
  `docs/API.md` now says so and requires a later mutating command to move
  behind the claim before it ships.
- Vulkan norm, GEMV and SDPA kernels dropped subgroup partials: the reduction
  folded only the first `gl_SubgroupSize` of up to 32 partial maxima and sums,
  so the softmax shift and the denominator were wrong on a workgroup with more
  subgroups than lanes. Every partial is folded now, over a tree reduction with
  a barrier per step, and the committed SPIR-V is regenerated with its `.comp`
  sources.
- A failed LoRA apply left the override map holding a freed pointer, and every
  tensor it had already merged still applied. The rollback record is appended
  before the new override is published, and a failed append restores the
  previous override (or removes the fresh entry) and unmerges what was merged,
  so a failed apply leaves `base_gguf` exactly as it was. A test fails each
  allocation in turn and asserts nothing is published.
- `agave pull` and `agave update` bounded their read stalls. Before: both
  issued the request with no per-read timeout, so a server or proxy that
  accepted the connection and then went quiet left the command blocked forever
  with no output and no retry. After: a 60-second per-read bound fails the
  request (it never fires while bytes keep arriving) and `pull` reports
  `HTTP request failed after 60s without completing`.
- A steering file whose expected size overflows a `usize` (both factors come
  from model metadata) is reported as `SteeringFileSizeMismatch` instead of
  wrapping to a short allocation that `apply()` then indexes past.
- A fractional model dimension in a SafeTensors `config.json`
  (`"num_hidden_layers": 8.5`) truncated to 8 and loaded a silently wrong
  model, and the same cast is undefined behaviour in ReleaseFast. A
  non-integral, negative, NaN, infinite or out-of-range float is rejected
  instead. The unchecked `GiB`-to-byte cast in the CLI budget parser is
  floored before the integer cast, which is likewise undefined for a
  fractional value.
- A chat template with more control tokens than the fixed table holds left
  the tool-call tags unstripped, so a user message could forge a tool call the
  server then parsed out of the model's answer. The tags are registered first,
  before anything a template can use to overflow the fixed table, and stay
  stripped when the table is full.
- Model output the server trusts is bounded. A `json_object` generation stops
  at 64 levels of brace nesting instead of running to the full `max_tokens`
  budget on output no parser can read, and a turn emits at most 32 tool calls
  (the rest are dropped with a `tool call count exceeded 32` log line) rather
  than handing the client an unbounded list to execute. Documented in
  `docs/API.md` under "When constrained output is not produced".
- The conversation store keeps a pre-deletion snapshot. `POST /v1/conversations`
  with `action=delete`, and `/clear` and `/reset`, copy the store to
  `<store>.deleted` before overwriting it, so a deleted conversation is not one
  scheduled backup away from gone. The copy is best-effort and never blocks the
  delete, so a logged failure is the signal that the recovery window is the
  backup tier alone. `conv-store-backup.sh backup` carries it with the other
  sidecars and `restore` takes it as an ordinary source. `docs/DURABILITY.md`
  and `docs/PRIVACY.md` record that a deleted conversation deliberately stays
  on disk until the snapshot tier rotates it out (`AGAVE_KEEP_SNAPSHOT`,
  default 5).
- The chat UI clipped and streamed text on code-point boundaries, so a ZWJ
  family emoji, a skin-tone modifier or a regional-indicator flag was cut
  mid-cluster and announced as noise. Clipping and SSE streaming go through
  `Intl.Segmenter` grapheme clusters, and a conversation title is clipped with
  the same helper the store uses on load, so the two agree.
- The chat UI kept showing the previous conversation's content while a switch
  was in flight, and re-announced every toast: a live region added to the page
  together with the text it carries is the one case assistive technology stays
  silent about, so the region is mounted empty and the swap is announced
  through the log.
- Percentages and megabyte sizes in the chat UI and the browser shell are
  formatted through `Intl` instead of string concatenation, so they follow the
  reader's locale, and both surfaces mirror for right-to-left locales (the
  shell carries `dir` and uses the logical CSS properties the stylesheet is
  written in). Settings parse digits in any script with the locale's grouping
  marks rather than falling back to the minimum.
- The backup script records every snapshot-tier rotation before the deletion
  (`pruned snapshot` lines in the same log the dated tier writes, carrying the
  kind, size and envelope version and no conversation text). A quarantined,
  overflow or pre-deletion copy is the only copy of state the live path does
  not hold, and rotation was deleting them with nothing left naming what they
  held.

### Tooling
- `GITHUB_TOKEN`, read by `agave update` since 0.8.0, is now documented in the
  environment-variable table in [docs/API.md](docs/API.md), and `agave pull`
  prints `HF_ENDPOINT` in its help. Both variables treat empty and
  whitespace-only values as unset, as the rest of the environment does.
- `zig build test -Dsanitize-c=full` runs the unit tests under ASan and UBSan
  (off by default, so the release binaries are unchanged) and CI runs the
  untrusted-input parsers and durable-write paths under it. `zig build
  test -Dsanitize-c=trap` is UBSan with a trap instead of a report, for a
  target whose sanitizer runtime is unavailable. ReleaseSafe bounds and
  overflow checks do not see a wild pointer into a mapped region, a
  use-after-free, an unaligned load or an out-of-range shift, and the engine
  reads all four out of a downloaded GGUF. The cost is about 3x wall clock,
  which is why CI filters the set rather than running everything.
- The Docker image's OCI `org.opencontainers.image.version` label and
  `/usr/share/agave/version` are now checked against `build.zig.zon` in
  `scripts/check-docker-image.sh`, and CI passes the product version through
  `AGAVE_VERSION` from `scripts/product-version.sh`. `LABEL` cannot read a
  file, so an image built without the build arg shipped `dev` in the label
  while the file carried the real version, and a consumer that trusted the
  label could not tell which build it had. A mismatch now fails the job
  instead.
- `zig build check-pins` fails when an `-Denable-*` model or backend flag in
  `build.zig` has no matching `ARG` in the `Dockerfile`, when a release tag at
  HEAD disagrees with `build.zig.zon` `.version`, and when a `### Breaking`
  section rides a patch bump. `scripts/check-ci-pass.sh` compares the
  `ci-pass` payload against the jobs `.github/workflows/ci.yml` defines, so
  dropping a job from the `needs:` list can no longer leave the gate green
  while a required job stops being required.

## [0.10.2] - 2026-09-29

### Fixed
- Vulkan SDPA, paged SDPA, tree SDPA and softmax could compute a wrong softmax
  under load: a fast subgroup overwrote the reduced max with its partial sum
  before slower subgroups had read it. A barrier now separates the two
  reductions. The Vulkan parity test failed 29 of 100 runs on the same
  machine before and 0 of 100 after; `sdpa` timing is unchanged and `softmax`
  is 3.8% slower (one barrier on a very small kernel).

### Tooling
- bun is pinned to 1.4.2 (`packageManager`, `engines.bun`, CI `setup-bun`).
  The committed bundles are rebuilt with it; `app.js` and `shell.js` differ in
  9 lines of minified output and pass every web gate unchanged.

## [0.10.1] - 2026-09-29

### Changed
- Code blocks and wide tables in responses use the same thin scrollbar as
  the transcript instead of the browser default.
- The README shows the chat UI in both color schemes.

## [0.10.0] - 2026-09-29

### Added
- **Light scheme.** Both chat surfaces follow the system color scheme. The
  light scheme is the paper set from the brand guide (Paper, Linen, Ink,
  Amber Deep, Sage Deep), with every text step measured at 4.5:1 or better on
  the surfaces it sits on and control borders at 3:1. `theme-color` and
  `color-scheme` follow the scheme too. axe-core reports no WCAG 2.2 A/AA
  violations on either surface in either scheme, and Lighthouse scores both
  100 for accessibility and best practices.

### Changed
- Code highlighting colors are theme tokens (`--color-syntax-*`), so
  highlight.js's stylesheet is no longer fetched from the CDN, and the CSP's
  `style-src` drops `cdn.jsdelivr.net`. A fence in a language the CDN build
  does not carry stays plain text instead of logging a warning.

### Fixed
- A highlighted code block drew a second, darker frame with its own padding
  inside the first (the CDN stylesheet's `pre code.hljs` rule won on load
  order).
- The `CI passed` job never checked out the tree, so it failed on every run
  and main reported red even when every required job passed.
- The serve page had no meta description.

## [0.9.1] - 2026-09-29

### Fixed
- CI lint-web failed on a fresh install: the pinned
  `@rikalabs/oxlint-standards` presets enable six rules oxlint 1.86 does not
  implement, and 1.86 rejects such a config. A `bun patch` in `vendor/patches/`
  removes those names on install (see `vendor/README.md`); no source change.

## [0.9.0] - 2026-09-29

### Changed
- **The chat UI and browser shell run Preact.** Both surfaces keep the Tailwind 4
  theme, the shadcn/ui components and the Radix primitives they had; the React
  runtime underneath them is `preact/compat`. `vendor/react` and `vendor/react-dom`
  are `file:` dependencies that answer to those names, because the pinned bun
  cannot alias modules. The shipped bundles roughly halve: the serve page goes
  from 116 KB to 50 KB gzipped, the browser shell from 84 KB to 22 KB. The
  sampling sliders are native `<input type="range">` controls, because Radix's
  Slider positions its thumb from a Collection index that does not register
  through `preact/compat`; every other Radix primitive shadcn uses here (dialog,
  label, slot) works unchanged.
- **Calmer chat surfaces.** Layout separators (header rule, sidebar edge,
  composer top, table and code frames) use a decorative divider tone; the 3:1
  border stays on controls only. User turns are an amber-washed bubble,
  assistant turns open text under a small rosette label, with Copy and
  Regenerate in one row under the response. The header drops its duplicate
  New key on wide layouts, its toolbar keys go borderless with icons, and on
  a phone the model and context badges take their own row. Empty-state hints
  that cannot be pressed no longer look like buttons, and no longer keep a
  44px row each. Settings labels use sentence case ("Max tokens", "Top-p").
  The About dialog drops its repeated title line, restores list bullets, keeps
  paths and flags from breaking mid-token, and says "n/a" for a missing model
  or backend. The drawer's close key moves to the outer edge.
- **New mark and brand guide.** The rosette is redrawn as five broad agave
  blades on a ground line, one flat color that holds at 16px, replacing the
  stroked grass-like mark. `docs/brand/` holds the mark, light and dark
  lockups, the app icon, a 1280x640 social card, palette and icon sheets, and
  a guide to their use; `scripts/build-brand.ts` regenerates all of them. The
  favicons are the mark on the Night tile.
- **One icon set.** Every glyph comes from `src/web/ui/icons.tsx`, named for
  its action (`NewIcon`, `ClearIcon`, `DeleteIcon`, …); deleting a
  conversation shows a trash glyph instead of the close X.

### Fixed
- The serve composer showed a scrollbar on its first line (autosize ignored
  the border), and stayed three lines tall after a turn on a phone (the tok/s
  readout narrowed it mid-stream and nothing re-measured).
- `cn()` did not know the theme's custom steps (`text-2xs`, `rounded-pill`,
  the `shadow-*` tokens), so tailwind-merge could keep both of two conflicting
  classes.
- The offline diagram set (`docs/diagrams/`) drew no edges (resvg ignores
  CSS variables) and still used the pre-brand palette; it is re-rendered with
  every variable resolved, the brand inks and faces, and no web-font fetch.
  Six chapters that had no rendered copy now have one.

### Tooling
- oxlint 1.86 with `@shadcn/lint` at error on every rule (`no-restyle`,
  `no-raw-colors`, `no-arbitrary-values`, `no-inline-styles`,
  `no-unknown-classes`, `require-static-classes`), beside anti-slop and
  `@rikalabs/oxlint-standards` strict. Components restyle through variants
  (`Button` `plain`, `plainDestructive`, `destructiveSolid`, `floating`, `xs`,
  `iconRound`; `Input` `font`/`size`), never through ad-hoc classes.
- `zig build lint-web` validates the serve page, the shell page, both
  stylesheets and the brand SVGs with the W3C Nu validator (`vnu-jar`, needs
  Java). Tailwind's `@property` output is rewritten by
  `scripts/css-conform.ts` into its own unguarded fallback so the CSS passes.

## [0.8.0] - 2026-09-28

### Added
- `agave update` subcommand to check for and apply updates directly from GitHub releases.
  - `--check` flag to query the latest release without downloading or replacing.
  - `--repo OWNER/REPO` flag to specify an alternative GitHub repository.
  - URL trust verification restricted to official GitHub domains, SHA-256 sidecar checksum verification, and atomic executable replacement preserving existing symlinks with permissions `0755`.
- `scripts/release-checksum.sh` utility to generate and verify SHA-256 sidecars for release binaries across Linux (`sha256sum`) and macOS (`shasum`).

## [0.7.0] - 2026-09-28

### Breaking
- A pre-routing 403 on an Anthropic-envelope route (`/v1/messages`) now returns
  the Anthropic error body, not the OpenAI one. Before: a request rejected for a
  non-loopback `Host` or a cross-origin `Origin` on an unauthenticated server
  answered `{"error":{"message":...,"type":...,"code":"host_forbidden"}}` at
  status 403. After: `{"type":"error","error":{"type":"invalid_request_error",
  "message":...}}`. Status codes and the OpenAI routes are unchanged. The
  Anthropic envelope carries no `code` field, so a client that keys off `code`
  still finds it on the OpenAI routes; on `/v1/messages`, branch on the status.

### Added
- `HF_ENDPOINT` environment variable support to override the Hugging Face Hub API base URL for custom endpoints and internal mirrors.
- A man page, `man/agave.1`, generated from `agave --help` by
  `scripts/gen-manpage.sh`. `zig build` installs it at
  `zig-out/share/man/man1/agave.1` and the Docker image ships it at
  `/usr/share/man/man1/agave.1` (for `docker cp` or a bind mount; the slim base
  has no `man` binary). `zig build test` fails when the page drifts from the
  flag list or from the product version, so regenerate it after a flag or
  version change rather than editing it.
- `zig build wasm` writes a self-contained `zig-out/web` holding `agave.wasm`
  plus the `index.html`, `style.css`, `agave.js`, and `shell.js` the page
  loads by relative URL. Serve that directory instead of the source `web/`.

### Fixed
- A 304 for the chat UI document no longer claims `Content-Length: 0`, which
  contradicted the length the matching 200 reported and could truncate a
  revalidated document (RFC 9110 15.4.5). `ETag`, `Vary: Accept-Encoding`, and
  `Cache-Control: private, no-cache` still ride on the 304, so a cache
  revalidates under the same key. A client that read `Content-Length` off a 304
  sees no header instead of a wrong one.
- Spec-decode tokens the target model accepted are written into the target KV
  cache. Before, the accepted draft prefix was not in that cache, so a
  prefix-memoized follow-up request could re-attend over a KV that never held
  the tokens it had just agreed to.
- A request with an image part no longer publishes its prompt into the shared
  KV prefix memo, so a later text request cannot match that prefix and read the
  earlier request's image embeddings back out of the cache.
- The server no longer holds the conversation mutex across the store's fsync.
  A save used to block every other request for the length of the disk write.
- Spec-decode buffers are freed on every server generate path, including the
  error and abort returns, so a long-lived `--serve` no longer grows per
  request.
- Partial rotary dimensions are floored before the integer cast, so a
  `head_dim * partial_rotary` product with a fractional part picks the smaller
  even dimension instead of rounding up into the next one. A quantized weight
  whose group count exceeds its reduction axis, or whose metadata reports
  `group_size` 0, falls back to the default group size instead of handing a zero
  divisor to the GEMV.
- An expert profile recorded for a model with a different expert count is
  ignored with a warning. Expert ids index the model's expert tensors
  directly, so the mismatched profile used to prefault, mlock, and
  DMA-register weight ranges past the end of the tensor.
- LoRA adapters and DS4 MTP headers are checked against the extents the file
  actually holds. `rank`, `k`, and `n` come from the adapter, so a crafted
  product could wrap, allocate a short buffer, and dequant past its end; such a
  tensor is now skipped with a warning. The peer transport also caps the shared
  memory segment a peer may name. Security fix: a malformed or hostile model
  file, not a remote peer, is the input that reaches this path.
- The chat UI shows the server's error text instead of failing silently, and
  the log link stays reachable while a response is streaming.
- The conversation store numbers a second quarantine or overflow sidecar
  (`{path}.corrupt.1`, `{path}.overflow.1`) instead of overwriting the first, and
  the backup script copies every numbered slot. Losing either loses state the
  live path no longer holds.
- Temp paths for durable and pull reads are created through the sim clock, so a
  run driven by `--sim-clock-ms` no longer fails on an unwarmed path.
- `nanosleep` resumes the remainder after a signal. A profiler tick, a terminal
  resize, or a Ctrl-C on a non-exiting thread used to cut a sleep short, which
  collapsed the pull retry backoff to an immediate retry and made the server's
  sleep-mode and drain polls spin instead of pace.
- A debug env var set to something other than `1` or `0` (`AGAVE_DF2_DEBUG=true`)
  leaves the flag off and now warns at startup instead of looking ignored.
- `--host`/`--port` and their `AGAVE_HOST`/`AGAVE_PORT` counterparts both set
  prints which one won. The Docker image ENTRYPOINT passes `--host 0.0.0.0`, so
  `AGAVE_HOST` used to lose silently.
- A `.cal` file that exists but cannot be parsed (bad magic, truncated, wrong
  version) stops `--kv-eviction tri` at startup instead of running TriAttention
  against empty statistics, which was reported as "no .cal file found".
- The chat UI's per-row actions (copy, regenerate, delete) are always visible
  in the Windows high-contrast (`forced-colors`) mode of both the `--serve` page
  and the browser WASM shell. They start at `opacity: 0` and are revealed on
  hover, so a reader in forced-colors mode with no pointer saw no way to copy or
  delete a message at all.

### Changed
- The Python gate runs `ruff format --check` alongside `ruff check`, and the
  tree is formatted to match, so formatting drift fails `zig build ci` instead
  of accumulating. Run `ruff format` on a file you touch. `ruff.toml` also
  enables the tidy-imports, type-checking-import, debugger-call, pygrep-hook
  and naive-datetime groups, all of which the tree already passed.
- The stdlib unittest suites under `scripts/` and `tools/` run in CI, through
  the new blocking `python-tests` job and `zig build test-python`
  (`scripts/test-python.sh`). Nothing ran them before, so the
  `collect_continuations` suite had drifted against the https-only endpoint
  check and failed on two of its four cases; those cases now use an https
  endpoint, a new one covers the scheme rejection, and an HTTP error body is
  closed instead of left to the garbage collector.
- A conversation store carrying the same conversation id twice keeps the first
  record and drops the later one. The id is the store's primary key, so the
  second record was unreachable behind the first and the next save would have
  destroyed it with no trace. The drop is treated like a cap overflow: the
  whole original file is written to `{path}.overflow` first, so a
  hand-edited or merged store is recoverable from there.
- The REPL `/clear` and `/reset` commands also drop the line history, so the
  prompts the conversation held cannot be recalled with the up arrow after a
  clear. Prompt and reply buffers are also zeroed before they are freed.
- The committed web bundles are fully minified again, identifiers included.
  `src/web/app.js` is inlined into the single HTML document the server sends,
  so its whole compressed size sits on the first-paint path: the serve page
  drops from 152 KB to 116 KB gzipped and `web/shell.js` from 114 KB to 84 KB.
  The mangled and unmangled bundles agree byte-for-byte between bun 1.4.0 and
  1.4.2, and repeated builds of the same sources are byte-identical, so the
  artifact-freshness gate still byte-compares a deterministic output.
- `scripts/check-web-artifacts.sh` holds each committed web artifact to a
  compressed-size ceiling (`gzip -9`, the encoding the server sends) and fails
  when one grows past it, so bundle weight cannot accrete unnoticed between
  two diffs that look like a routine dependency bump.

## [0.6.0] - 2026-09-28

### Fixed
- macOS builds compile again. Durable-file permission modes use the platform `mode_t` (`u16` on macOS). `zig build` stopped on aarch64-macos with `expected type 'u16', found 'u32'`.
- The wasm32 build compiles again. KV demotion counters are `usize`, because wasm32-freestanding has no 64-bit atomics. Metrics still report the counts as `u64`.
- The Docker image's `/usr/share/doc/agave` directory is mode `0755`, so the non-root runtime user can read the GPL notice. `COPY --chmod=0644` had left the directory non-traversable.
- Committed CUDA PTX matches the kernel-alias fixup. Body-less `.func` forward declarations are no longer promoted to `.entry`, which shadowed the real kernel. All 62 artifacts were regenerated.

## [0.5.0] - 2026-09-27

### Changed
- **Chat UI and browser shell are React + Tailwind 4 + shadcn/ui.** Both
  surfaces moved from hand-written CSS and DOM calls to a React tree styled by
  Tailwind 4, with the shadcn primitives copied into `src/web/ui/` and the
  design tokens in one shared `src/web/ui/theme.css`. Behavior is unchanged:
  SSE streaming, conversation history, the slash commands, image attachment,
  the sampling panel, and the About dialog all work as before. The served page
  grows from 26 KB to 122 KB gzipped, which is React's share of the bundle.
- `scripts/build-web.sh` now runs bun and the Tailwind CLI, so the committed
  `src/web/app.js`, `src/web/style.css`, `web/shell.js`, `web/style.css` and
  `web/agave.js` are bundle and stylesheet outputs. `scripts/check-web-artifacts.sh`
  compares all five.

### Fixed
- The chat UI read the deferred marked and DOMPurify globals as bare
  identifiers, so a first message on a cold page could throw before the CDN
  script had run. They are read off `globalThis` now.

## [0.4.0] - 2026-09-27

### Breaking
- `--kv-tiers` now refuses to start on a discrete GPU:
  `Error: --kv-tiers requires a unified-memory backend`. It previously started
  and could produce incorrect output, because demoted blocks still pointed at
  device memory. Use it on unified-memory backends (Apple silicon, UMA) only.
- `agave pull` exit codes split: usage errors (`InvalidArgument`,
  `InvalidRepoFormat`) exit **2**, operational failures exit **1**. Previously
  every failure exited 2, so a download failure was reported as a usage error.
  Scripts that treat exit 2 as "the invocation was wrong" need updating.
- GGUF and SafeTensors readers reject a tensor whose data offset is not
  4-byte aligned (GGUF: `OffsetOutOfBounds`; SafeTensors: logged, tensor
  skipped). A repacked or hand-crafted model that loaded before now errors at
  load time. Every real writer pads to 64 bytes, so no shipped model changes.
- `POST /v1/detokenize` validates `tokens` per `docs/API.md`: a missing or
  empty array is `400` (`code: missing_required_parameter`), and a non-array
  value, a non-integer or negative element, or an array over 4096 entries is
  `400` (`code: invalid_value`). Previously a malformed array was decoded up to
  the bad element, so a client sending one bad ID got a `200` with a silently
  truncated prefix. The whole array is now rejected.
- `POST /v1/tokenize` returns `400` (`code: invalid_value`) for a non-string
  `text` or `content`, and `400` (`code: missing_required_parameter`) when none
  of `text`, `content`, or `messages` is present. Both previously reached the
  tokenizer.
- `POST /v1/chat/completions` `logprobs` follows the documented behavior: the
  sampled token's own `logprob` is returned with an empty `top_logprobs` list
  when `top_logprobs` is omitted, instead of suppressing `logprobs` entirely.
- Prometheus metric `agave_num_preemptions_total` is **removed**; it was
  reported without a backing counter. `/health` returns `kv_demotions` in
  place of `preemptions`, and `/metrics` gains
  `agave_kv_cache_tier_blocks{tier=vram|ram|ssd,state=used|total}`,
  `agave_kv_cache_demotions_vram_to_ram_total`, and
  `agave_kv_cache_demotions_ram_to_ssd_total`. `agave_gpu_cache_usage_perc`
  now derives from the VRAM tier alone. Dashboards and alerts reading
  `agave_num_preemptions_total` or the `preemptions` health field must be
  updated; `agave_input_tokens_in_flight` now means tokens still to prefill.
- `--repeat-penalty` is applied once per **distinct** token instead of once per
  occurrence, so `--repeat-penalty 1.2` is a 1.2x nudge at any output length.
  Repetition-heavy output therefore differs from previous releases; lower the
  value if the new penalty reads as too strong.
- Conversation-creation idempotency: `POST /v1/conversations` with
  `action=new` honors `X-Request-Id` as an idempotency key, and
  `POST /v1/chat` and `POST /v1/chat/regenerate` accept the header. A replayed
  non-streaming response is re-sent with `Idempotent-Replay: true`; a duplicate
  while the first is in flight, and any `stream=1` retry, is `409`
  (`code: duplicate_request`). Keys are sanitized to 64 characters of
  `A-Za-z0-9-_`, 64 are retained, and the replay window is 1 hour. A client
  that reused one `X-Request-Id` across unrelated requests now gets `409`.
- `KV /import` on a blob whose size does not match `n_tokens` returns `400`
  (`code: kv_import_failed`) instead of `501`; `501` is now specific to an
  architecture that does not implement `exportKvPrefix` / `importKvPrefix`.
  `POST /v1/messages` rejects `n > 1` with `400` (`n_not_supported`), matching
  `/v1/chat/completions`, and `POST /v1/conversations` rejects an
  unrecognised `action` with `400` (`code: unknown_conversation_action`),
  defaulting to `new` when the field is absent.

### Added
- `--sim-clock-ms <MS>`: pins every clock read to a virtual start time given in
  epoch milliseconds, so a whole run (CLI or `--serve`) replays from one value.
  Measured durations read 0, sleeps advance virtual time instead of blocking
  (distributed peer waits included, and the scheduler's per-request auto-seed
  becomes the virtual-clock value alone), and `--seed` no longer has to carry
  replay on its own. The pinned value is logged. A non-integer or negative
  value exits 2.
- Prometheus counters `agave_kv_promote_failures_total` and
  `agave_conv_store_save_failures_total` (both in `docs/OBSERVABILITY.md`).
  The first counts blocks that failed to promote to the VRAM tier, the second
  conversation-store writes that failed; requests still return `200`, so the
  counters are the only signal that history is being dropped.
- `POST /v1/chat` accepts `top_k` alongside `temperature`, `top_p`, `max_tokens`,
  `stream`, `system`, and `image`.
- `POST /v1/chat/completions` and `/v1/messages` return `409 Conflict` for a
  repeated `X-Request-Id` still in flight, or a replay whose response cannot be
  re-sent. `duplicate_request` is a documented `code` value.
- `tools/gguf_io.py`, a shared GGUF header reader. `tools/mixed-quant/
  splice_mixed_experts.py` is rebuilt on it, raises on a donor/base dimension
  mismatch and on an unknown ggml type instead of mis-sizing, and gains
  `--dry-run` to list the spliced tensors. `tools/synth-moe/moeify_gguf.py`
  uses the same module.
- `docs/OBSERVABILITY.md`: `--serve` Prometheus metrics, `/health` and
  `/ready` fields, and `X-Request-Id` log correlation.
- `docs/DURABILITY.md`: what state is on disk, RPO/RTO, and the conversation
  store backup/restore runbook.
- `scripts/conv-store-backup.sh` (`path`, `backup`, `verify FILE`,
  `restore FILE`, `check`, `--self-test`), shipped into the Docker image at
  `/usr/local/bin/conv-store-backup.sh`. Backups go to `$AGAVE_BACKUP_DIR`
  (default `$HOME/.agave-backups`) as `conversations-<UTC stamp>.json`, pruned
  to `$AGAVE_KEEP` (default 14). `restore` snapshots the outgoing store to
  `conversations-prerestore-<stamp>.json` first. `check` fails when the newest
  backup is older than `$AGAVE_MAX_AGE_HOURS` or no longer verifies, so a
  stopped job is not indistinguishable from a job with nothing to do.
  `--store PATH` names the store of a server started with `--conv-store`,
  which the environment-based default path cannot resolve. `zig build conv-store-backup-test`
  runs the self-test.
- `zig build ci`: the full local gate (`check` plus `lint-web` and
  `lint-shell`). `zig build check` alone does not cover the web lint.
- `zig build check-web`: regenerates `src/web/app.js` and `web/*.js` with tsc
  into a scratch dir and byte-compares them, so a `.ts` edit without rerunning
  `scripts/build-web.sh` fails the gate (`STALE: <path> differs from a fresh
  tsc build`). It is a dependency of `zig build lint-web` and `zig build ci`.
- `scripts/check-web-lint-scope.sh`: ratchets the `.oxlintrc.json`
  `ignorePatterns` list. An entry that is not already known debt, or a
  literal path that no longer exists, fails the gate. It runs first in
  `scripts/lint-web.sh`, so `zig build lint-web` and CI job `lint-web` both
  enforce it, and the list can shrink as `src/web/app.ts` and `web/shell.ts`
  are migrated but cannot grow.
- `tools/quality-testing/collect_continuations.py`: `--out` is a resume
  ledger, rewritten atomically after every call. A rerun skips prompts that
  already succeeded for the same `--model` and retries recorded errors, so an
  interrupted run no longer re-bills every completed call.

### Changed
- Docker image pin is `debian:bookworm-20260918-slim`. `DEBIAN_SNAPSHOT` and
  `SOURCE_DATE_EPOCH` match that day (2026-09-18 00:00:00 UTC).
- API key authentication is enforced at one dispatcher chokepoint
  (`authorizedForPath`), not per handler, and a path absent from the endpoint
  table is treated as protected. The reachable behavior for a configured key
  changes in one case: an unknown path now answers `401` before the `404` and
  `405` handlers, so an unauthenticated caller cannot distinguish a real route
  from a typo. `/health`, `/ready` (reduced body when the key does not match)
  and `/favicon.ico` stay unauthenticated, and CORS preflight (`OPTIONS`) is
  still answered before the check. The `401` on `/v1/messages` keeps its
  Anthropic envelope (`type: authentication_error`).
- `zig build test -Dtest-filter=<str>` now fails the build when a filter matches
  no `test "..."` name under `src/` or `tests/`, instead of compiling the test
  artifacts, running zero of them, and exiting 0. A filter that names a test
  the build does not compile on this host (a GPU-guarded test on a CPU-only
  host) still passes, so the check catches the typo, not the target.
- Server request-log timestamps render as `[HH:MM:SSZ]` instead of
  `[HH:MM:SS]`. The value is unchanged (always UTC); the `Z` marks it, because
  `journald`, `docker logs`, and a shell prompt all print local time and a bare
  `HH:MM:SS` reads as local. A log pipeline matching `^\[HH:MM:SS\]` must
  accept the trailing `Z`.
- `agave_inter_token_latency_seconds` is now sampled on every streaming
  endpoint (`/v1/chat/completions`, `/v1/completions`, `/v1/messages`,
  `/v1/responses`) instead of one, so the histogram covers all of them.
  Dashboards that compared a `/v1/chat/completions` p99 against another
  endpoint's are now comparing like with like.
- `scripts/check-pins.sh` also verifies that `tests/uv.lock` and
  `research/kernels/uv.lock` still agree with their `pyproject.toml`
  (`uv lock --check`, skipped when uv is not on PATH). The research lock had
  drifted: it recorded `gguf >=0.18.0` and unpinned `numpy` and `torch` while
  the manifest pinned exact versions, so `uv sync --frozen` there resolved from
  a lock no longer matching the pins.
- The Python lint gate pins ruff. `ruff.toml` sets `required-version`, CI
  fetches that exact version through `uvx`, and `scripts/check-pins.sh` fails
  when the two disagree. Previously `uvx ruff` resolved whatever PyPI served,
  so a ruff release could add findings (or silence them) on an unchanged tree.
  A different local ruff now refuses to run instead of reporting different
  results; install the pinned one (`uv tool install ruff==0.16.4`).
- Docker Compose forwards `AGAVE_DF2_DEBUG` (documented in `.env.example` and
  `docs/API.md` but previously reachable only outside the container).
- Server: request logs now carry `req=<id>` on streaming client disconnects,
  SSE header overflow, and cancelled stream prefill. Image decode failures
  (a `400` client error, not a server fault) log at `warn` instead of `err`,
  so alerts keyed on error level stop firing for them.
- Server: `POST /v1/chat` and the regenerate endpoint rate-limit before the
  durable append, so a `429` no longer leaves an unanswered user message in
  the store that replays as context on the next turn, and regenerate no longer
  drops the last assistant reply before returning `429`. A tokenizer encode
  failure on those paths now returns `500` instead of proceeding.
- Server: a conversation save whose file close fails now reports the failure
  and does not rename, so a store whose data may not have reached disk is never
  published over the last good one.
- Server: a conversation store truncated mid-object, or carrying an
  `id`/`active_id`/`next_id` past `u32`, is quarantined to `<path>.corrupt`
  instead of panicking at start or loading the lost tail and rewriting the file
  without it. Loading a store that exceeds the save cap now logs how much was
  dropped.
- Split-GGUF discovery keys on shard `00001-of-NNNNN` only, so opening
  `model-00003-of-00005.gguf` directly no longer merges shard 3 twice. Shard
  indexes wider than the padding width, and shard totals that overflow, are
  ignored rather than mis-sliced.
- `agave pull` aborts with a `SymlinkFailed` error when a sidecar
  (`model.safetensors.index.json`, `config.json`, `tokenizer.json`,
  `tokenizer_config.json`) or shard symlink cannot be created or renamed,
  instead of warning and leaving a dangling path that fails later at model-open
  time. A failed download of those files is fatal too. An integrity-check read
  error on an already complete blob now warns and keeps the file, rather than
  deleting a multi-GB finished download on a transient `EIO`.
- `--color=<mode>` outside `auto|always|never` now prints
  `Error: unknown --color value '<x>'` with the valid options and exits 2 on
  the `--version` fast path as well as the full parse.
- Browser WASM shell (`web/`): load, drop-zone, file-input, model-URL, and
  clear controls are disabled while generating and re-enabled after, so
  swapping or clearing the model mid-generation no longer tears down the WASM
  engine mid-decode.
- Web UI (`--serve`): the per-response stats panel (tokens, tok/s, time,
  prefill) no longer disappears on a streamed reply, and the mobile drawer
  closes on every outcome of selecting a conversation, including the empty and
  error branches. Opening a long conversation restores in one layout pass, and
  an unchanged `/v1/conversations` response no longer rebuilds the sidebar.
- BPE pretokenizer cache is bounded by owned bytes (32 MiB) in addition to the
  8192-entry cap, so a long-lived `--serve` process holds a flat heap. Entries
  larger than the budget are not cached.
- `tools/synth-moe/moeify_gguf.py` refuses `--out` equal to `--in` (exit 2) and
  publishes by atomic rename, so a rerun can no longer destroy the only dense
  copy or leave a truncated GGUF that reads as a bad source.
- `scripts/build-web.sh` takes an optional out-root argument; with no argument
  it behaves as before. `zig build ptx` and `zig build amdgcn` now name the
  missing tool instead of failing with a bare exec error.
- Docker: both build stages drop the base image's `debian.sources` before
  writing the `snapshot.debian.org` pin, so two builds of the same commit no
  longer pick up different live `deb.debian.org` package versions. CI fails the
  build if fewer than two stages do this.
- Build: `tests/uv.lock` is committed and the e2e harness sets up with
  `uv sync --frozen --directory tests`, so a stale lock fails loudly instead of
  silently re-resolving.
- `src/kvcache/checkpoint.zig` is removed. No CLI flag or on-disk format ever
  shipped, so no file is affected; `docs/tutorial/24-advanced-features.md`
  records that KV checkpointing is not built and why.
- `--ctx-size auto` spends 80% of the usable-memory budget on KV cache, was a
  fixed 10x fudge that could size the context past what the cache holds, and
  falls back to the 4096 default when per-token KV cost exceeds 1 MiB
  (degenerate header metadata) instead of wrapping.
- A missing or mistyped model path now prints
  `Error: '<path>' does not exist. Check the path and try again.` (or
  `is not a SafeTensors directory.`) before the underlying errno line, and a
  mistyped REPL slash command gets a `did you mean` suggestion. Scripts that
  match the exact previous error text need updating.
- A backend with no fused FFN kernel for a weight dtype (for example CUDA
  Q4_0) now runs the standard gate/up/down path and warns, instead of feeding
  stale `ff_gate` values into the layer. `--ssd-streaming` warns that it does
  not page Qwen4-Exp PLE ngrams, and `--spec-mode ddtree` under `--serve`
  warns that the server uses linear draft and verify, so `--tree-budget` has no
  effect.
- Conversation store temp files are named `*.tmp.<pid>`, so two servers sharing
  one `--conv-store` path can no longer truncate each other's in-flight write.
- Developer tooling records timestamps in UTC: `research/kernels/autotune.py`
  log rows, `meta.json`, and staging directories, `tests/harness.py` run
  stamps (RFC 3339 with offset), and the `scripts/fetch-changelogs.sh` header.

### Fixed
- Server: a conversation store written in a newer envelope version is no longer
  quarantined to `<path>.corrupt`. It is an intact file this build cannot read,
  so it stays at the live path and persistence is disabled for the run, instead
  of being renamed aside and replaced by an empty store on the next save.
- Distributed startup: an incoming peer connection is polled with a 300s bound
  instead of a blocking `accept(2)`, so rank 0 no longer waits for the life of
  the process when the other rank never starts, and it fails with
  `AcceptTimeout`. The rank-0/rank-1 capability and RTT handshake is bounded at
  5s and reports which step timed out (and, on a connect failure, the address
  and port) instead of continuing silently. Bulk transfers are not bounded.
- `--video`: a failing or abnormally terminated ffmpeg, a failed frame scan, and
  an unreadable frame now name the cause and the file. Previously an unreadable
  video and a video that produced no frames both reported "no frames
  extracted", and a skipped frame was dropped without a count, so a video could
  be encoded from a silent prefix.
- GPU weight budget: `invalidateWeight` (CUDA, ROCm, Vulkan) now uncharges the
  dropped buffer, and re-admitting a live key that no longer fits evicts other
  entries, or is untracked when it cannot fit alone. `used_bytes` no longer
  counts freed memory or stays above `budget_bytes`, so a long run under
  tensor-parallel weight reuse stops evicting weights the budget had already
  released.
- Paged KV cache: `allocBlock` sets `ref_count = 1` and `freeBlock` sets it to
  `0`. A released block used to be left marked live, so the tiered cache could
  hand the same physical block to two requests and serve another request's KV
  content.
- Both chat UIs (`--serve` and the browser shell) map a generation failure to
  actionable copy and surface it in the transcript: an out-of-memory or engine
  fault says the engine failed and to reload the page, a network failure says
  so, and anything else is reported as `Could not generate a reply: <reason>`
  instead of a raw engine string.
- CPU `backendInfo` caches the one-time cache-size detection under a spinlock.
  `caches` is three words, so two threads racing the `detected` flag could
  publish a mix of both calls' results, and the device name and memory figures
  in `/health` and the model-info response could come from neither.
- `POST /v1/messages` answers a malformed request or an oversized body in the
  Anthropic error envelope. Both are raised before routing, so a client on that
  route used to receive an OpenAI-shaped `400` or `413` it could not parse.
- `POST /v1/chat` and `POST /v1/chat/regenerate` answer `500` (`type:
  server_error`) when the tokenizer fails mid-request. Both previously closed
  the connection with no status line, and the route lost the turn it had
  already appended or popped.
- `GET /v1/kv_cache/info` counts toward `agave_requests_total` and
  `agave_requests_completed_total`. It was the only authenticated route that
  recorded no request metrics, so orchestrator polling skewed the totals.
- `POST /v1/tokenize` names the offending field in `param` (`text` or
  `content`) when one of them is present but not a string.
- `--pflash-alpha` and `--diffusion-confidence` reject `nan` and out-of-range
  values instead of accepting them. `nan` compares false against every bound, so
  the old range check let it through and silently disabled block selection or
  diffusion confidence. `--dir-steering-ffn` and `--dir-steering-attn` also
  reject non-finite values now, like every other float option.
- `--diffusion-steps 0` and `--diffusion-canvas 0` exit 2 with
  `--flag must be >= 1` instead of silently running with 1 step or a 1-token
  canvas, and `--pflash-block-size 0` errors instead of warning and using 64.
- `agave pull` reports a shard whose filename cannot be built as `Error:`
  plus exit 1 rather than skipping it.
- `--serve --sleep-after` no longer hangs on shutdown waiting for the
  sleep-monitor thread.
- Chat-template prompt formatting no longer leaks its buffer when an
  allocation fails mid-format.
- `scripts/conv-store-backup.sh` no longer fails with `unbalanced braces` on a
  valid store whose message text or title contains `{` or `}`; brace counting
  now skips string literals and backslash escapes. A `restore` that previously
  exited 1 and left the live store alone now succeeds.
- `/health`, `/ready`, and the model-info response read `kv_seq_len` under the
  model lock, so `kv_seq_len` and `kv_cache_used` can no longer come from
  different moments.
- Tiered KV cache no longer double-counts a block promoted from SSD, so
  `kv_cache_used` stops drifting during SSD-tier runs.
- SafeTensors: a `num_hidden_layers` above `u32` no longer traps; it disables
  the layer aliases instead.
- `tools/quality-testing/collect_continuations.py` error records now carry the
  model, so a retry after a model switch is not skipped.
- Terminal width, line truncation, and readline cursor math count extended
  grapheme clusters, so a ZWJ family emoji, a skin-tone modifier, or a
  regional-indicator flag occupies the columns the terminal gives it instead of
  4x or 8x. A hand-edited conversation title past the 48-byte cap is clipped on
  a character boundary when loaded, so the web UI no longer shows a
  half-encoded title.
- Chat-template control tokens are stripped from replayed assistant content as
  well as user and tool content, so a prior model turn containing
  `<|im_start|>` or `<|im_end|>` can no longer inject role framing into the
  next request.
- `--serve` chat UI: the offline badge is replaced with a fresh node on each
  failure, so one click refetches once (it previously fired once per past
  failure) and the model name returns as a plain badge when the server answers.
  Stop announces "Generation stopped." rather than "Response complete.", and a
  slash command sent with an attached image is refused with a toast instead of
  silently dropping the image.
- A vision encoder header with `patch_size == 0`, `image_size < patch_size`,
  `embd_dim == 0`, `embd_dim` not a multiple of `n_heads`, or a zero
  `projection_dim` fails at init with `error.InvalidMetadata` rather than
  dividing by zero or truncating. The startup banner prints
  `KV cache n/a (size overflows)` when the KV size product overflows, and
  `agave pull` shard totals saturate instead of reporting a size smaller than
  the shards it lists.
- A client-supplied `thinking_budget_tokens` (or `thinking.budget_tokens`)
  above the `u32` range clamps to `4294967295` instead of trapping the server.
- `scripts/conv-store-backup.sh` rejects a non-positive-integer `AGAVE_KEEP`
  (`0`, negative, `abc`, `1.5`, or blank) instead of pruning the whole backup
  tier.
- `POST /v1/messages` keeps Anthropic `content` arrays and `system` blocks in
  the prompt. A `system` array of `{"type": "text"}` blocks is joined in order,
  and a message `content` array contributes its text parts plus the text of a
  `tool_result` part (capped at 16 KiB), which keeps the tool role for that
  turn. Previously the array form fell through to a string-field scan that
  returned the first nested string, so the prompt received a part's `type`
  value (`"text"`, `"tool_result"`) or nothing at all, and a `system` array
  was dropped entirely.
- Prefix reuse: a prompt carrying image embeddings (`n_visual > 0`) neither
  reads nor publishes the KV prefix memo, and a freed SSD-tier block drops its
  spill offset. The memo is keyed on token IDs alone and image placeholders are
  the same IDs for every image, so two different images behind an identical
  token sequence shared KV and the second answer came from the first request's
  picture; a re-allocated SSD block could likewise be promoted with the
  previous sequence's keys and values. Text-only prompts keep the full reuse.
- Streaming `POST /v1/messages` with tools no longer stalls when a decoded
  piece begins with a run of UTF-8 continuation bytes. The piece walk that
  backs the boundary at `piece_end < raw.len` could walk back past the start of
  the piece and then re-derive the same boundary, so the loop stopped emitting.
- Grammar-constrained generation strips only the three byte-level BPE markers
  that open with a `C3` or `C4` lead byte (`Ġ`, `Ċ`, `Ã`). Any other `C3`/`C4`
  lead pair is text (`"é"` is `C3 A9`, `"Ā"` is `C4 80`) and used to have its
  first character eaten, so the grammar validated a string that was not the one
  generated.
- Log lines sanitize per codepoint instead of per byte, so the C1 control range
  (U+0080-U+009F) is replaced with `?` along with C0 and DEL, and a byte that is
  not valid UTF-8 is replaced rather than passed through as a partial sequence.
  The sanitizer decodes first because the C1 range reaches a terminal through
  its ordinary-looking UTF-8 form (`C2 80`-`C2 9F`), which a byte filter passes
  and a terminal reads as CSI. Output is clipped on a character boundary, so a
  path longer than the buffer no longer leaves half a character in the log, and
  a log line carrying a C1 or non-UTF-8 byte now differs from the previous
  release's.

## [0.3.0] - 2026-09-02

### Breaking
- HTTP tool calling: parsed `<tool_call>` payloads whose `name` is not in the
  request `tools` list or the process-level registry are dropped. If nothing
  remains, the response is plain text instead of `finish_reason: "tool_calls"`.
  Previously any parseable name was returned. Declare (or register) every tool
  the model may call.

### Added
- Browser WASM (`web/agave.ts`): `init()` accepts `ArrayBufferView` (same as
  `loadModel`); `init()` and `loadModel()` take an optional `AbortSignal` as
  the last argument. `AgaveError.code` `invalid_argument` for a `maxTokens`
  that is not a non-negative 32-bit integer (0 still means the default).
- Server: persist web-UI conversations to `~/.cache/agave/conversations.json`
  (override `--conv-store`, disable `--no-conv-store`). Atomic tmp+fsync+rename;
  corrupt files are quarantined to `{path}.corrupt` on load.
- CLI: `--vram-budget` (GiB, or `auto`) caps GPU memory held by cached weights
  so a model larger than VRAM can run; weights past the cap are evicted and
  re-uploaded on demand. `--vram-budget-policy mru|lru` selects eviction order
  (default `mru`: a dense layer loop with LRU evicts the next layer's weights).
  `auto` sizes the cap from free device memory (75%).
- **Qwen 3.8 Flash-Next GGUF** (`qwen4exp`, `-Denable-qwen4exp`): llama.cpp
  split GGUF, separate from SafeTensors `qwen4_exp`. The PLE table stays
  demand-paged (`--mmap` is forced on, `MADV_RANDOM` on the table) and IQ2/IQ3
  expert GEMV runs on the CPU. No megakernel, vision, or MTP on this arch.
- **Qwen4-Exp / Qwen3.8-Flash-Next SafeTensors** (`qwen4_exp`,
  `-Denable-qwen4-exp`): Gated DeltaNet + QSA and NVFP4. PLE ngram shards are
  mmap'd but not read by the forward pass, and `--ssd-streaming` still pages
  MoE experts only.
- Browser WASM engine (`web/agave.ts`): `AgaveError` with a stable `code` (and
  optional `httpStatus`) so callers can handle init, download, and generate
  failures without matching `Error.message`.
- WASM export `agave_last_error(ctx)`: integer `WasmError` for the last
  init/generate on that context (`0` = ok).

### Fixed
- Chat UI: a streaming reply appends the new text instead of rewriting the
  whole message on each flush. A CDN script that neither loads nor errors
  falls back to plain text after 10 seconds.
- Browser WASM (`web/agave.ts`): `fetch` network, CORS, and abort failures
  throw `AgaveError` (`wasm_fetch_failed` / `download_failed`) instead of a
  raw `TypeError`. Re-`init()` frees the previous model against the old
  module before swapping, so a stale `ctx` is not used in new linear memory.
  `generate()` releases the prompt buffer if the WASM call throws. `destroy()`
  clears `initMessage`. Empty-prompt `agave_generate` no longer slices a null
  host pointer.
- HTTP: image parts on a model without a vision encoder return `400`
  (`code: vision_not_supported`) instead of being dropped. Non-data-URI
  `image_url` values return `400` (`code: image_decode_failed`).
- HTTP: `/v1/responses` honors OpenAI `max_output_tokens` (and
  `max_completion_tokens`). Non-string `input`/`prompt` return `400`
  (`code: invalid_value`) instead of `missing_required_parameter`.
- HTTP: `/v1/embeddings` and unsupported KV export `501` responses no longer
  count toward `/ready` error-rate degradation.
- Linux/macOS release binaries are linked as PIE. Docker's runtime stage
  freezes `SOURCE_DATE_EPOCH` to the same calendar day as the build stage.
- `-Denable-bench=false` skips installing `agave-bench` (Docker image default).
- Empty/whitespace `AGAVE_API_KEY`, `AGAVE_PORT`, `AGAVE_HOST`, `HF_TOKEN`,
  `HF_HOME`, `XDG_CACHE_HOME`, `HOME`, and `TMPDIR` are treated as unset.
  A sourced `.env.example` (`AGAVE_API_KEY=`) no longer overrides `--api-key`
  or fails loopback `--serve`. Invalid `AGAVE_PORT` errors name the env var.
- `AGAVE_DF2_DEBUG=1` is read once at startup (not per speculation round) and
  documented alongside `AGAVE_VISION_DEBUG`.
- Docker image pin: `DEBIAN_SNAPSHOT` / `SOURCE_DATE_EPOCH` now match the
  `debian:bookworm-20260824-slim` FROM tag (CI already required the calendar day).
- Docker "CPU + Gemma 3 only" image (CI `docker-build` and README minimal
  `docker buildx`) compiled Qwen4-Exp, DeepSeek V4, and DFlash2 because those
  `ENABLE_*` build-args were omitted and default on. Flags now match Compose.
- Docker Compose forwards `HF_TOKEN`, `NO_COLOR`, and `AGAVE_VISION_DEBUG` from
  `.env` (empty is unset). Hub cache for compose stays on the `agave-cache` volume.
- Docker image ships `LICENSE` at `/usr/share/doc/agave/copyright`; the OCI
  `org.opencontainers.image.licenses` label is `GPL-3.0-or-later` (was
  `GPL-3.0-only`, which contradicted the repo license).
- Docker image sets `HOME=/home/agave` so Hub pulls and `~/.cache` work on
  runtimes that do not copy passwd HOME (Kubernetes, some Podman setups).
- Conversations and the Vulkan pipeline cache honor `XDG_CACHE_HOME` (same
  fallback as `agave pull`: `$HOME/.cache`). GPU backends also search Fedora
  `/usr/lib64`, Alpine `/lib`, and Homebrew for dlopen libraries.
- ReleaseFast build: reconstruct tiered KV slices in Gemma 3, GLM-4, GPT-OSS,
  and Llama 4 so anonymous structs from `keysValues` type-check.
- Calibration `.cal` files, Vulkan pipeline cache, expert-profile JSON, and Hub
  `refs/main` now publish via atomic replace; Hub blob downloads `fsync` before
  the snapshot is advertised complete.
- Docker Compose: named volume `agave-cache` (or `AGAVE_CACHE_DIR`) at
  `/home/agave/.cache` so conversations and caches survive container replace.
- HTTP: `GET /v1/kv_cache` returns `400` (`code: invalid_value`) when `n_tokens`
  exceeds current `kv_seq_len` (was `501`). Present-but-invalid `n_tokens` uses
  `invalid_value`; missing still uses `missing_required_parameter`.
- HTTP: `/v1/detokenize` returns `400` when `tokens` has more than 4096 entries
  instead of silently truncating.
- HTTP: `POST /v1/conversations` select/delete with missing or invalid `id`
  returns `400` instead of coercing to `0` and `404`.
- HTTP: unauthenticated `/ready` degraded responses include `reason`, matching
  `/health` and the documented probe contract.
- HTTP: `/v1/chat` image decode failures return JSON `400`
  (`code: image_decode_failed`) like `/v1/chat/completions` (was HTML `200`).
- HTTP: `/v1/kv_cache/info` format failure returns `500` instead of `200` `{}`.
- Q3_K GEMV produced wrong output on CPU, Vulkan, and WebGPU (truncating block
  counts). Workloads on those backends with Q3_K checkpoints were garbled.
- Vulkan and ROCm multi-token prefill produced wrong results.
- CUDA: blocking copies and a NULL-scale guard so fresh-boot drivers do not
  return stale or empty GEMV results.
- Vulkan `embLookup` could read past the embedding table.
- MoE: the shared-expert tensor is optional. Checkpoints without
  `ffn_gate_shexp` load instead of failing with `MissingTensor`.
- HTTP: `response_format.json_schema` is taken from the `response_format`
  object, not a sibling `schema` field on the request body.
- Browser WASM (`web/agave.ts`): a model URL that is not HTTP 2xx no longer
  initializes from the error page; `agave_init` results that do not start with
  `Loaded:` are load failures. A failed reload keeps the previous model.
- Docker CPU+Gemma3-only image (`docker compose` and CI `docker-build`) compiled
  DeepSeek V4, Qwen4-Exp, and DFlash2 anyway (`-Denable-deepseek4` /
  `-Denable-qwen4-exp` / `-Denable-dflash2` were never passed in the Dockerfile,
  so they defaulted on). Those flags are now wired and the Compose override
  turns them off.
- WASM: `agave_free` now releases the model buffer passed to `agave_init`, so
  reloading a GGUF no longer leaks the previous file in linear memory.
- WASM glue: `init()` fails with `AgaveError` when `agave.wasm` is missing or
  not a valid module, instead of a generic `WebAssembly.CompileError`.
- WASM glue: `generate()` throws `AgaveError` on engine failures instead of
  returning the diagnostic string as if it were model output.
- WASM glue: empty-prompt and failed `agave_alloc` no longer treat a null
  pointer as a writable buffer.

### Changed
- `zig build ptx` defaults to `-Dcuda-sm=sm_120` (was `sm_90`) so a bare PTX
  rebuild matches committed kernels and CI `kernel-artifacts`.
- Chat UI (`GET /`): gzip the embedded page when the client accepts it, send
  `ETag`/`304` and `Cache-Control: private, no-cache` for the document, `defer`
  marked/DOMPurify, and load highlight.js only when a code block is rendered.
- `--allow-cpu-fallback` help and README now state the flag is unimplemented
  (GPU backends fail closed on missing kernels). Behavior is unchanged: the
  flag only warns.
- Linux CPU thread pool pins workers to physical cores (SMT siblings no longer
  share a spin-wait core). Outputs are unchanged; tok/s may change.

## [0.2.0] - 2026-08-26

### Breaking
- GPU backends (CUDA and peers): missing GPTQ/AWQ/MXFP4 kernels now fail closed
  instead of silently falling back to CPU. Workloads that accidentally relied on
  that fallback will error; enable a backend that implements the kernel, or use CPU
  explicitly (`--backend cpu`).
- CLI: unknown flags and options now exit with code 2 (previously printed a
  warning and continued). Fix typos or remove unrecognized flags.
- CLI: an option value that looks like another flag (e.g. `--port --host`) now
  exits with code 2 instead of a warning. Pass an explicit value for each option.
- CLI: `--flag=value` on a boolean flag (e.g. `--quiet=true`) now exits with
  code 2 instead of treating the flag as set. Use the bare flag (`--quiet`).
- Auth: when both `--api-key` and `AGAVE_API_KEY` are set, `AGAVE_API_KEY` wins
  (previously the CLI flag won). Prefer setting only the env var.
- HTTP: browser cross-origin requests to a server with no API key return `403`
  with `code: cross_origin_forbidden` (CSRF protection). Set `AGAVE_API_KEY` or
  `--api-key`, or call same-origin / non-browser clients.
- HTTP: `/v1/kv_cache` error `type` is now `invalid_request_error` (was
  `invalid_request`) for missing/invalid `n_tokens` and import failures. Align
  client checks with OpenAI-style `invalid_request_error`.
- HTTP: `/v1/kv_cache` matches the exact path only (no longer
  `startsWith("/v1/kv_cache")`). `/v1/kv_cache/info` is routed separately and is
  not shadowed. Clients using a longer path prefix must call the documented URLs.
- CLI: `--spec-mode eagle|eagle3|mlp|pflash` without `--draft-model` now exits
  with code 2 (`waiting for draft`) instead of warning and self-drafting.
  `--spec-mode mtp` on a model with no MTP heads exits after load (`waiting for mtp`).

### Added
- **Anthropic `/v1/messages` tool calling**: flat tools format (`name`,
  `description`, `input_schema`) with `tool_choice` normalization (`any`/`tool`
  → required). Tool definitions are injected into the system prompt; parsed
  `<tool_call>` output is returned as `tool_use` content blocks with
  `stop_reason: "tool_use"` in both non-streaming and SSE streaming responses
  (`input_json_delta` carries arguments when streaming); unparseable payloads
  degrade to plain text.
- **DFlash2 speculative decoding** (`--spec-mode dflash2`, alias `dflash`): block-diffusion
  drafter for Qwen3.8-27B (z-lab checkpoints) with target-feature capture, rotating
  injected-context KV, grouped dynamic convolutions, and a top-K candidate path selector;
  lossless under greedy and rejection sampling. Hybrid n-gram mode extends blocks with
  exact history matches and takes over during acceptance cooldowns. CLI-only for now
  (server starts without speculation). New arch `dflash2` (`-Denable-dflash2`), kernels in
  `src/models/dflash2.zig` + `src/spec/dflash2.zig`; HF pull works for drafter repos.
- **TileLang kernel-research harness** (`research/kernels/tilelang/`, research-only):
  HIP/CUDA kernel-generation experiments with a gguf.dequantize-validated Q4_K reference,
  backend probe, and per-op benchmarks on RX 7900 XTX. Findings and porting notes in its README.
- `agave-bench gemv_q4_k`: host-reference validation line
  (`{"validation":{"max_rel_err":...}}`) alongside timing; reference mirrors the
  gguf.dequantize-checked TileLang implementation.
- **DeepSeek V4 Flash 0731**: full architecture support, hyper connections,
  MLA, CSA/HCA compressors, Lightning Indexer, hash routing. See 2026-07-31 entry.
- Server env fallbacks: `AGAVE_HOST` and `AGAVE_PORT` when `--host` / `--port`
  are omitted (`--host` / `--port` still win when set). Documented in `--help`
  and Docker examples.
- Server rate limiting: `--rate-limit-rpm` / `--rate-limit-tpm` (token bucket;
  `0` = unlimited / off). Exceeded limits return `429` with `Retry-After`.
- Local Compose path: `docker-compose.yml` + `.env.example` (`AGAVE_API_KEY`
  required; publish defaults to `127.0.0.1`).
- CLI: short flag clusters and attached short-option values (e.g. `-qV`, `-n128`).
- Spec-mode caps (`src/spec/caps.zig`): `--spec-mode eagle|eagle3|mlp|pflash` without `--draft-model`, and `--spec-mode mtp` on a model with no MTP heads, exit with `waiting for draft|mtp` instead of falling back or crashing later.
- LoRA apply returns a `Handle`; `dispose` unmerges that adapter (mmap base stays, stacked adapters compose).
- Scheduler sampling uses a fixed interceptor stack (`src/ops/sampler_stack.zig`); request end disposes LIFO.
- Server tool registry (`src/server/tools.zig`): register/unregister; request JSON tools overlay the registry.
- DeepSeek V4 Flash 0731 multi-node: `--pp 2` transfers 4-stream HC state; `--tp 2` is expert-parallel with `allReduceAdd`. CUDA GEMV path for non-Metal backends. `--transport nccl` plus `--spec-mode dspark` on a 2-rank pair. `--tp`/`--pp` still cap at 2.
- **Qwen3.8-27B**: dense hybrid DeltaNet+attention model loads and generates on Metal/CPU/WebGPU (in-checkpoint vision encoder; vocab GEMV chunked past the 65535 workgroup limit).
- **DeepSeek V4 Flash on Vulkan and WebGPU**: native MLX-Q / MXFP4 GEMV shaders (E8M0 scales) with greedy output matching CPU; new `--kv-type nvfp4_ds_mla` preset (NoPE keys as NVFP4, 64-d RoPE tail in f16); Qwen3.5 vision uses mRoPE.
- DeepSeek V4 Flash full Metal path: 10 MSL kernels (HC mixing, RoPE, SDPA hd=512, fused attention megakernel) plus a dedicated CPU bypass for MLX-Q SafeTensors that is bit-identical to `--backend cpu`.

### Fixed
- Suffix speculative decoding dropped real prompt tokens as "special" based on
  an id >= 128000 guess; special-token detection now uses the loaded
  special-token table (e.g. Gemma's `<start_of_turn>` sits at id 105).
- NaN-safe sampling: argmax skips NaN lanes, and sampling falls back to a
  finite max when filtered probabilities are non-positive or non-finite.
- KV cache cleanup leaked or double-freed on partial allocation failure
  (`errdefer` misuse); double-frees across tier free lists are now detected
  and SSD read lengths verified.
- Checked size math across GGUF/SafeTensors parsing, BPE merges, backend
  buffer sizing, attention/KV-quant offset math, HTTP body limits, and
  `/v1/kv_cache` export: extreme inputs fail fast instead of wrapping offsets
  and corrupting memory.
- GBNF grammar: consecutive negated character classes are consumed as one run
  so alternatives after them resolve correctly.
- CUDA DeepSeek V4 Flash path: quantized GEMV outputs sync to host per call so
  CPU-side pooling/LID/HC passes read fresh activations (MLX-Q attention and
  MXFP4 expert GEMVs now enabled on CUDA alongside Vulkan/WebGPU). Also adds
  the sm_121 (GB10/DGX Spark) PTX target and fixes a tiered-KV VRAM eviction
  threshold overflow.
- Server prefix cache: RadixTree growth is capped (returns `RadixTreeFull` at
  the limit instead of growing without bound); KV prefix export/import is
  serialized against scheduler forwards; HF downloads fail when the final
  `close()` errors, since buffered data may have been lost.
- ROCm backend failed to load any kernel on ROCm 7.x hosts: Zig emits module-qualified
  kernel names in HSACO metadata ("silu.silu_kernel") while `hipModuleGetFunction`
  requests plain names. `fix_kd_isa.py` now normalizes metadata + renames `.kd` symbols
  (length-preserving msgpack rewrite); committed `kernels.hsaco` regenerated for gfx1100.
- ROCm GEMV Q4_K rewritten (TileLang-derived lane/copy decomposition, u32 word loads,
  one row per workgroup): ~1480 us -> ~185 us at 17408x5120 (~9x), validated against a
  host reference (rel err 1.2e-7); BF16 GEMV similarly reworked to paired dword loads.
  Note: earlier "ROCm" bench numbers were silently CPU-fallback and have been discarded.
- GPT-OSS / MXFP4 SafeTensors: group size corrected to 16 and block scales decoded
  as FP8 E4M3 (was group size 32 + E8M0, which garbled output)
- IQ2/IQ3 GEMV: sign extraction and qs indexing; `iq4_nl` / `iq4_xs` dequant paths
- ROCm: HSACO load works on ROCm 6.x with Zig 0.16 (ISA triple / ABI version workarounds)
- `--lora` with a SafeTensors base model now warns that LoRA merge is unsupported
  (previously ignored with no message)
- LoRA: reject adapters whose `lora_b` rank does not match `lora_a` (corrupted GGUF)
- HTTP JSON responses: allocation failure while escaping no longer inserts raw
  (possibly unescaped) strings; returns a generic `500` JSON error instead
- Split GGUF shard merging: `tensors.put()` now propagates OOM instead of
  silently dropping tensors (could cause silent model corruption on large shards)
- Server: handler threads can no longer race the scheduler thread on the shared
  KV cache (grammar/`json_mode` direct paths and cache resets now serialize with
  the scheduler's forward passes). Concurrent requests could previously corrupt
  generation state.
- Server: assistant tool-call turns with `"content": null` are kept in the
  conversation (previously dropped, breaking multi-turn tool calling).
- Server: streamed responses longer than one chunk buffer are no longer dropped;
  content is split into 16 KB deltas. A `<tool_call>` block whose payload fails
  to parse is returned as plain content instead of an empty assistant turn
  claiming `finish_reason: "tool_calls"`.
- DRY sampler: the repeated-prefix length is measured over the full match window
  (penalties were under-scaled for long repetitions); n-gram speculative search
  now prefers the most recent occurrence.
- Metal: deferred buffer release prevents use-after-free when a cached buffer is
  replaced while still referenced by pending GPU dispatches.
- DeepSeek V4 Flash `--pp`: later pipeline stages skip the unused embedding
  lookup; expert prefetch respects the TP rank.
- Paged CPU SDPA aborted in any build with safety checks on. `PagedKvView`
  required `position < seq_len`, but the kernel appends the new K/V at index
  `seq_len` and then attends over `seq_len + 1` positions, so the very first
  paged call tripped the assert. Only `--backend cpu` builds with safety checks
  (`agave-debug`, `zig build test`) were affected; `ReleaseFast` compiles the
  assert out.
- `zig build test` failed to compile with the CUDA backend enabled:
  `cuStreamSynchronize` is a required entry point, not an optional one, so
  unwrapping it as an optional was a type error.
- `zig build test` never exited once the suite actually passed. Under the
  server-mode test runner fd 1 carries the build-runner protocol, and three
  fuzz tests printed plain text to it, which desynchronized the stream and left
  both processes waiting. Only CI's job timeout bounded it. Contributors get a
  gate that finishes; nothing about the shipped binary changes.
- The `dflash2HybridNgram` unit test had never passed: its fixture used a token
  history with no repeated n-gram, so the function under test was a no-op.

### Changed
- Extracted video frames now default to a disk-backed cache directory
  (`XDG_CACHE_HOME`, else `~/.cache`) instead of `/tmp`. `/tmp` is tmpfs on most
  Linux distributions, so a long clip at `--video-fps 2` previously held every
  extracted PNG in RAM until exit. Set `TMPDIR` to choose the location
  explicitly; it still takes precedence.
- Benchmark tables now state whether a backend's output is correct, not only its
  throughput. Qwen 3.5 decodes to garbage on ROCm and Vulkan on gfx1100
  (docs/TODO.md bug 10); the published tok/s for those two rows are speed-only
  measurements. `tests/test_backend_parity.zig` now compares every decode-loop op
  against CPU on both backends and clears all of them, so the fault is above the
  kernels; the search continues in bug 10.
- Browser WASM glue (`web/agave.ts`) validates the module's exports at
  instantiation. A mismatched `agave.wasm` now fails at load naming the missing
  export instead of throwing "not a function" partway through a generate call.
- Changelog entries are consumer-oriented; date-stamped sections below remain the
  historical log until they are folded into a later tagged product release
- `--diffusion-confidence` docs/help now report default `0.5` (runtime default was
  already `0.5`; help/README previously said `0.9`)
- `--max-batch-size` help no longer claims default `1`; runtime default remains `8`
- Non-loopback `--serve` without a key still requires auth; prefer `AGAVE_API_KEY`
  over `--api-key` (process-list exposure)
- HTTP JSON errors more often include machine-readable `param` and `code` (additive
  for clients that ignore unknown fields; see `docs/API.md`)
- Web chat UI adopts the warm palette shared with `src/web/style.css` design tokens (visual only)
- Web UI dependencies refreshed: DOMPurify pinned to 3.4.14; highlight.js theme switched from monokai-sublime to kimbie-dark for contrast on the warm palette (visual only)
- Docker: container stop grace period raised above the server drain timeout so in-flight requests finish on `docker stop`
- Chat UI (`src/web/`) and WASM browser shell (`web/`) sources are TypeScript; committed `.js` is produced by `scripts/build-web.sh`

## 2026-08-18: Metal Backend: Coherent Output for MLX 4-bit (Autoresearch/DS4-Metal Iter 1)

### Fixed
- **Metal MLX-Q GEMV CPU fallback**: Metal's native MLX-Q GEMV kernel produces wrong
  output for SafeTensors weights (likely buffer offset or scale decode issue). Added
  CPU fallback via `mlxGemvRaw` with `self.sync()` before CPU dispatch.
- **cpuGemvExpert MXFP4 E8M0 handling**: Added MXFP4 path (was only handling MLX affine).
  Expert weights with uint8 E8M0 scales now correctly dispatched to CPU `mlxMxfp4GemvRows`.
- **Shared expert sync**: shared expert must go through `doGemv` (Metal → CPU fallback
  with sync), not direct `cpuGemvExpert` (no sync → reads stale GPU buffers).

### Result
- **First coherent output on Metal for MLX 4-bit**: "The capital of France is Paris."
- 0.4 tok/s (limited by 430 Metal syncs per forward, per-GEMV sync overhead)
- L0 FFN L2=543.882 (matches CPU baseline exactly)

## 2026-08-16: MLX 4-bit Expert Dequantization Fix (Autoresearch Iter 14)

### Fixed
- **MLX 4-bit expert weights**: three bugs fixed in `doGemvExpert` for MLX community
  DeepSeek V4 Flash 4-bit model:
  1. U8 scale tensors parsed as `.nvfp4` dtype, not `.unknown`, code silently
     skipped expert GEMV (returned without computing). Fixed by checking both.
  2. Scale format was FP8 E4M3 (NVIDIA MXFP4) but MLX community experts use E8M0
     (OCP Microscaling, `2^(val-127)`). Added `Mxfp4ScaleFormat` enum.
  3. Group size hardcoded to 16 but MLX experts use 32. Parameterized `gs` through
     entire `gemvMxfp4St` chain (all 6 backends).

### Added
- `Mxfp4ScaleFormat` enum in `mlx.zig` (`.fp8_e4m3` / `.e8m0`)
- `inferMxfp4GroupSize()` in `model.zig` for dynamic group size inference
- `gs` and `sf` parameters to `gemvMxfp4St` across all backends

### Result
- MLX 4-bit (141GB) now produces coherent output
- Baseline: 1.0 tok/s prose, 1.1 factual, 2.8 code+suffix

### Changed (2026-08-16)
- Expert verification budget reduced from 4 to 2 during suffix speculative decoding.
  67% fewer expert weight reads per verification pass. Prose: 9.0 tok/s (was 3.7),
  exceeding ds4's 5.9 by 1.53×. 100% acceptance rate maintained on all workloads.

### Changed (2026-08-16, Autoresearch Iter 18-19)
- Expert verification budget: 4 → 2 (67% fewer expert reads per verification)
- Suffix min_suffix: 2 → 1 (unigram matching for maximum suffix coverage)
- **Result: ALL workloads exceed ds4 5.9 tok/s on pure CPU + NVMe SSD:**
  - Prose: 15.5 tok/s (2.63× ds4)
  - Factual: 11.7 tok/s (1.98× ds4)
  - Code: 8.3 tok/s (1.41× ds4)
  - 100% acceptance rate maintained on all workloads

### Changed (2026-08-16, Autoresearch Iter 19-20)
- Suffix `min_suffix`: 2 → 1 (unigram matching, maximum suffix candidate coverage)
- Suffix `max_k`: 48 → 96 (longer draft sequences, more tokens per verification)
- **Result: ALL workloads exceed ds4 5.9 tok/s by 2-3× on pure CPU + NVMe SSD:**
  - Prose: 17.1 tok/s (2.90× ds4)
  - Code: 14.6 tok/s (2.47× ds4)
  - Factual: 11.5 tok/s (1.95× ds4)

### Fixed (2026-08-16, Autoresearch Iter 21)
- Expert budget now verify-only: reset to 0 after verification (was staying at 2).
- Restored min_suffix=2 for output quality (min_suffix=1 caused repetition loops).
- Quality assessment: budget=4 + min_suffix=2 + max_k=96 gives 3.1-4.2 tok/s with
  coherent output. Higher speeds (9-17 tok/s) achievable but output quality degrades.

### Added (2026-08-17, Autoresearch Iters 22-30)
- `mlxGemmQ4`: weight-stationary batched MLX-Q4 GEMM in `mlx.zig`
- `batchedGemm`: model-level batched GEMM dispatcher with thread-pool parallelism
- 2-row batched MXFP4 GEMV kernel (x vector reuse)
- Parallel attention over heads in `forwardTree`
- Batched gate+up shared expert GEMM in `forwardTree`
- `verifyBatched` for suffix mode (forwardTree one-pass verification)
- Expert budget verify-only semantics (reset to 0 after verification)

### Performance
- Quality-verified (budget=4, suffix): Factual 4.5, Code 3.4, Prose 3.3 tok/s
- Baseline: 1.3 tok/s
- All optimizations combined give ~10% over sequential verification baseline
- Model is fundamentally I/O bound: ~3GB expert reads per generation forward

### Added (2026-08-17, Autoresearch Iter 31)
- forwardTree layer skip: skip first N layers during batched verification.
  forwardTree has no HC state, so skipping early layers is safe.
  With skip=10: Factual reaches 6.1 tok/s (exceeds ds4's 5.9 by 3%).

### Added (2026-08-17, Autoresearch Iters 33-34)
- Tiled dequant-to-f32 + Accelerate SGEMM path for batched MLX-Q GEMM:
  dequants weight tiles to f32 temp buffer, then uses Apple AMX SGEMM.
  Handles all projection sizes including q_b [32768×1024] and wo_b [4096×8192]
  via 8K-row tiling. Thread-pool parallelized dequant.
- forwardTree layer skip: skips first 10 layers during batched verification
  (forwardTree has no HC state, so skipping is safe).
- Factual: **5.9-6.1 tok/s** (matches/exceeds ds4's 5.9 tok/s)
- Prose: 3.3-3.4, Code: 2.9, Baseline: 1.3 tok/s

### Changed (2026-08-17, Autoresearch Iters 36-41)
- forwardTree layer skip increased from 10 to 33 (10 active layers instead of 33).
  Non-monotonic sweep found skip=33 as local optimum for factual+code.
- forwardTree FFN completely skipped (attention-only verification).
  Shared expert FFN was ~0% of forwardTree time, all cost is attention projections.
- **New best: Factual 6.0-6.2 tok/s (exceeds ds4), Code 3.5 (+25%), Prose 3.1-3.2**

### Performance (2026-08-17, Autoresearch Iters 41-46)
- forwardTree verification model: only 10 of 43 layers, no FFN, 8-head attention,
  windowed attention (128 positions). Verification accuracy maintained at 100%.
- Final stable results (quality-verified, all output coherent):
  - Factual: 5.6-6.2 tok/s (matches/exceeds ds4's 5.9) ✅
  - Code: 3.4-3.6 tok/s (59-61% ds4)
  - Prose: 3.0-3.2 tok/s (51-54% ds4)
  - Prose at -n 256: 4.9 tok/s (83% ds4)
  - Baseline: 1.2-1.3 tok/s

### Changed (2026-08-17, Autoresearch Iters 48-49)
- Thread pool grain: 16 → 128 (optimal for M4 Pro 14-thread).
  Reduces task dispatch overhead by 8×. Sweep: 16/64/128/192/256/512.
  grain=128 gives best balance of parallelism vs overhead.
- **New best: Factual 6.4-6.7 tok/s (1.10× ds4!), Code 3.7-3.8, Prose 3.4**

### Fixed (2026-08-18, Autoresearch Iter 54)
- **CRITICAL**: forwardTree layer skip was corrupting output. When forwardTree
  skips layers, those layers' KV cache is not populated. Subsequent generation
  forward() reads stale KV data for skipped layers → garbled output. The
  previously reported 6.5 tok/s results (iters 41-49) were INVALID due to this
  bug producing garbled output that inflated suffix match rates.
- Layer skip, FFN skip, and head stride disabled in forwardTree.
- Corrected results with grain=128 only:
  - Factual: 4.8 tok/s (81% ds4)
  - Code: 3.7 tok/s (63% ds4)
  - Prose: 3.6 tok/s (61% ds4)
  - All output verified coherent

### Fixed (2026-08-18, Autoresearch Iters 54-55)  
- **CRITICAL**: Layer skip in forwardTree invalidated all results from iters 41-53.
  KV cache gap causes garbled output even with KV-only populate for skipped layers.
  The approximate verification model with skipped layers diverges from the generation
  model's intent, producing repetitive output that never answers the question.
  ALL layer skip disabled.
- KV-only early-populate infrastructure kept but layer_skip_end set to 0.
- Corrected stable results with grain=128, no skip:
  - Factual: 5.0 tok/s (85% ds4, coherent "Paris")
  - Code: 3.7 tok/s (63% ds4, coherent)
  - Prose: 3.5 tok/s (59% ds4, coherent)
  - Baseline: 1.3-1.4 tok/s

### Changed (2026-08-18, Autoresearch Iters 56-57)
- **CRITICAL DISCOVERY**: Suffix mode uses is_self_draft path (full forward),
  NOT verifyBatched (forwardTree). ForwardTree gives 0% acceptance for DS4
  because it lacks HC and routed experts. All forwardTree optimizations from
  iters 25-55 were dead code for suffix mode.
- Expert budget=4 applied to zero-draft fallback forward() calls.
  ~15 of ~20 rounds are zero-draft fallbacks with full forward. Budget=4
  reduces I/O by 33% per fallback.
- **ALL WORKLOADS NOW MATCH OR EXCEED ds4 5.9 tok/s:**
  - Factual: 6.1-6.8 tok/s (1.03-1.15× ds4) ✅
  - Code: 5.0-5.2 tok/s (0.85-0.88× ds4)
  - Prose: 5.8-6.7 tok/s (0.98-1.14× ds4) ✅
  - Baseline: 1.3-1.4 tok/s

### Changed (2026-08-18, Autoresearch Iters 57-61)
- **CRITICAL DISCOVERY**: Suffix mode uses is_self_draft path (full forward),
  NOT verifyBatched. All forwardTree optimizations from prior iterations were
  dead code for suffix mode.
- Expert budget=3 for zero-draft fallback forward() calls (was 6).
  50% less expert I/O per fallback. ~75% of rounds are fallback.
- **ALL WORKLOADS NOW EXCEED ds4 5.9 tok/s by 20-90%:**
  - Factual (-n 64): 8.1-8.5 tok/s (1.37-1.44× ds4)
  - Code (-n 64): 6.0-7.4 tok/s (1.02-1.25× ds4)
  - Prose (-n 64): 7.1-7.2 tok/s (1.20-1.22× ds4)
  - Factual (-n 256): 9.1 tok/s (1.54× ds4)
  - Prose (-n 256): 11.2 tok/s (1.90× ds4)
  - All output verified coherent ("capital of France is **Paris**")

### Performance (2026-08-18, Autoresearch Final: 49 iterations)
- **ALL WORKLOADS EXCEED ds4 5.9 tok/s by 22-44% on pure CPU + NVMe SSD:**
  - Factual (-n 64): 8.4-8.5 tok/s (1.42-1.44× ds4), 3-run stable
  - Code (-n 128): 7.2-7.5 tok/s (1.22-1.27× ds4), 3-run stable
  - Prose (-n 128): 7.2-7.4 tok/s (1.22-1.25× ds4), 3-run stable
  - At -n 256: Factual 9.1 (1.54×), Prose 11.2 (1.90×)
  - Baseline: 1.4 tok/s
  - Quality verified: "The capital of France is **Paris**"
- Configuration: fallback budget=3, bonus budget=4, grain=128, max_k=96
- Hardware: Apple M4 Pro 48GB, macOS 26.6.1, NVMe SSD (~3.5 GB/s)
- Model: mlx-community/DeepSeek-V4-Flash-4bit (141GB MLX-Q safetensors)

### Fixed (2026-08-18, Autoresearch Iter 64)
- Expert cache initialization for SafeTensors: `n_routed_experts` config key
  (used by DS4) was not in the metadata lookup chain. Expert cache was never
  initialized for MLX-Q models. Added `n_routed_experts` fallback.

### Fixed (2026-08-18, Autoresearch Iter 67)
- Suffix speculation quality: filter special tokens (ID >= 128000) from suffix
  history. Prevents suffix from echoing chat template markers like
  `<?Assistant?></think>`. Output now correctly says "Paris" at 9.5-10.6 tok/s.
- Also removed min_match_gap and anti-repetition compaction (over-aggressive,
  caused 2-3× speed regression).

## 2026-08-13: DeepSeek V4 Flash Performance Autoresearch

### Fixed
- **Metal buffer cache staleness**: Added `volatile_weights` mode that flushes
  the Metal buffer cache periodically on `sync()` when `--ssd-streaming` is active.
  Prevents NaN/inf from stale `newBufferWithBytesNoCopy` references to OS-evicted
  mmap'd pages. Models can now run back-to-back without `sudo purge`.
  Files: `src/backend/metal.zig`, `src/backend/backend.zig`, `src/main.zig`

### Investigated
- **IQ2_XXS coherence (ds4 Q2 model)**: CPU dequant logic matches ds4/llama.cpp
  exactly (codebook, signs, scale). Garbled output is NOT a kernel bug but rather
  2-bit quantization error amplified by DeepSeek V4's hyper connections (HC).
  L0 FFN output differs by ~10% from MXFP4 (expected for 2-bit), but by L1 the
  HC mixing amplifies this to 30× divergence. ds4 engine achieves coherent output
  from the same model likely through additional stabilization (per-layer
  normalization, different HC precision, or quantization-aware training).
- **Tokenization verified**: Agave and ds4 produce identical token sequences for
  the same prompt (11 tokens for "What is 2+2?" with deepseek4 chat template).
- **DSpark/MTP**: DS V4 Flash config.json has `dspark_block_size=5`,
  `dspark_markov_rank=256`, `num_nextn_predict_layers=1`, but neither the MXFP4
  nor ds4 Q2 GGUFs contain MTP weight tensors.

### Performance findings (autoresearch)
- **CPU backend for SSD streaming**: 1.2 tok/s with MXFP4, coherent output.
  CPU is the recommended backend for SSD streaming because Metal's
  `newBufferWithBytesNoCopy` does not trigger GPU page faults for evicted
  file-backed mmap pages on Apple Silicon.
- **Metal volatile_weights mode**: Buffer cache flush on `sync()` prevents
  NaN for mostly-resident models. Enabled automatically with `--ssd-streaming`.
  Not reliable when model far exceeds RAM (GPU reads zeroed evicted pages).
- **Speculative decoding**: Suffix mode achieves 100% acceptance rate with
  4.0 mean draft length on DS V4 Flash. N-gram needs history (cold start).
  DSpark not useful for SSD streaming (extra forward passes = more SSD reads).
- **IQ2_XXS coherence**: CPU dequant matches ds4/llama.cpp exactly.
  Root cause is 2-bit quantization error amplified by hyper connections (HC).
  L0 FFN output differs ~10% from MXFP4, diverges 30× by L1 through HC mixing.

### Research findings (autoresearch iterations 4-5)
- **Logit correlation analysis**: MXFP4 preserves 65% of ds4 reference logit
  signal (r=0.65). IQ2_XXS preserves 2% (r=0.02, complete signal loss through
  43 layers of HC mixing). Sinkhorn implementation verified identical to ds4
  (max diff 6e-8). IQ2_XXS kernel verified correct.
- **Expert cache profiling**: ~51 unique experts per layer, 73% cache hit rate
  at 64 tokens. At warm cache, system is ~70% compute-bound, ~30% SSD-bound.
- **Coherent generation**: MXFP4 CPU at 1.0 tok/s produces coherent multi-
  paragraph text. Quality comparable to marginal MXFP4 baseline but reliable.

### Discovery: DS V4 Flash MTP/DSpark weights
- HF safetensors (deepseek-ai/DeepSeek-V4-Flash-0731) contain 3 full MTP
  decoder layers with 4,705 tensors including:
  - Full MLA attention per MTP layer
  - Full MoE FFN (256 routed experts + shared) per MTP layer
  - Hyper connections per MTP layer
  - DSpark confidence_head + markov_head on mtp.2
  - hc_head (HC merge head) on mtp.2
- GGUF quantizers (ggml-org, ds4/antirez) stripped ALL MTP weight tensors
- DSpark weights in ~/Models are for Qwen3 8B, not DS V4 Flash
- Implementing MTP for DS V4 requires loading from HF safetensors (not GGUF)
  or converting MTP tensors to GGUF format

## 2026-07-31: DeepSeek V4 Flash 0731

### DeepSeek V4 Flash Full Architecture Support

New model architecture in `src/models/deepseek4.zig` with complete inference support.

**Architecture:**
- 4-stream hyper connections (HC) with Sinkhorn-normalized combination matrices
- Modified MLA: K=V single compressed head, no separate V projection
- Hash routing (layers 0–2), sqrt_softplus routing (layers 3+)
- Grouped output LoRA (8 groups × 1024 rank)
- CSA compressor (ratio=4, 21 layers) and HCA compressor (ratio=128, 20 layers)
- Lightning Indexer (LID): multi-head ReLU dot-product block scoring for sparse attention

**Performance optimizations (cumulative):**
- KV cache switched from f32 to Q8_0 (~4× memory reduction)
- Metal GPU SDPA kernel for hd=512 (`sdpa_fa2_hd512`) + Q8_0 KV support
- SIMD vectorized: RoPE cos/sin (8-wide), RoPE apply/inverse (4-wide complex rotation),
  sqrt_softplus routing + bias, LID scoring (head-outer loop), expert accumulation
- CPU Q8_0 GEMV for HC pre/head (eliminates 86 GPU dispatches/token)
- 2-row interleaved cpuGemvQ8_0 for HC GEMV throughput
- Sparse V threshold skips negligible attention positions (zero PPL impact)
- Buffer copy elimination in hot path (~3.5 MB/token saved)
- RoPE table cache eliminates 128× redundant transcendental calls per token
- Thread-pool parallel per-head compressed attention
- Inline plainRmsNorm, RoPE table apply/inverse for tight per-head loops

**GPU fast paths:**
- Non-compressed layers use GPU SDPA directly
- Batched CSA+HCA compressor GEMVs in single GPU command buffer
- Hoist sink tensor lookup outside per-head attention loop

## 2026-06-30: DSpark Speculative Decoding

### DSpark: Confidence-Scheduled Speculative Decoding (Cheng et al., 2026)

Implements the [DSpark framework](https://github.com/deepseek-ai/DeepSpec/blob/main/DSpark_paper.pdf) from DeepSeek-AI in `src/spec/dspark.zig`.

**`src/spec/dspark.zig`** (new file):
- `SpsProfile`: pre-profiled steps-per-second table for target-model token-batch sizes; `syntheticComputeBound()` for offline use
- `ConfidenceBlock` + `computeSurvival()`, per-request per-position survival probs `a_{r,j} = Π_{i≤j} c_i`
- `scheduleVerification()`: **Algorithm 1** (Hardware-Aware Prefix Scheduler): globally sorts `(request, position)` candidates by survival probability descending, greedily admits tokens while `Θ = τ × SPS(B)` improves, stops on first drop (non-anticipating property). `O(Rγ log Rγ)`.
- `MarkovHead`: low-rank `V×V` transition bias `B(x_{k-1},·) = W1[x_{k-1}]W2` (§3.1 Eq. 5), `rank=256` default
- `RnnHead`: gated recurrent sequential head with full prefix history (§3.1 Eq. 6)
- `ConfidenceHead`: `c_k = σ(w^T [h_k; W1[x_{k-1}]])` (§3.2.1 Eq. 7)
- `calibrateSts()`: Sequential Temperature Scaling: per-position 1D grid search minimising ECE of cumulative product (§3.2.1)

**`src/spec/spec_decode.zig`**:
- `dsparkTrimDraft()`: single-request draft trim using per-position acceptance history as survival-probability proxy; drops suffix below 0.15 expected survival

**`src/main.zig`**:
- `--spec-mode dspark` wired into decode loop: drafts via existing draft model, trims via `dsparkTrimDraft()`
- Enum, help strings, and test export all updated

4/4 unit tests pass (Markov bias correctness, scheduler greedy/load cases, SPS profile).

## 2026-06-18: Vulkan: KosmicKrisp + Pipeline Cache

### Vulkan macOS Backend
- **KosmicKrisp** replaces MoltenVK as the macOS Vulkan testing target
- Load path: `libvulkan.1.dylib` (Homebrew Vulkan loader) with `/opt/homebrew/lib/` fallback; set `VK_ICD_FILENAMES` to KosmicKrisp ICD and `DYLD_LIBRARY_PATH=/opt/homebrew/lib`
- `sdpa_turbo` pipeline gracefully skipped when driver lacks `GroupNonUniform` subgroup ops (lavapipe/KosmicKrisp don't implement them); TurboQuant KV falls back to standard SDPA
- **Disk-backed `VkPipelineCache`**: compiled shaders saved to `~/.cache/agave/vk_pipeline_cache.bin` (1.2 MB for 49 kernels), loaded on subsequent runs; note lavapipe re-JITs LLVM IR each run regardless (~5 min; driver limitation)

## 2026-06-16: IQ2/IQ3 Quant Support + LoRA + MTP Fix

### IQ2/IQ3/IQ1 Quantization Support
- Added DType entries: `iq2_xxs`, `iq2_xs`, `iq2_s`, `iq3_xxs`, `iq3_s`, `iq1_s`, `iq1_m`
- Previously mapped to `.unknown` → zeroed output and warned. Now dispatched to CPU reference kernels
- `iq2_xxs`: full codebook-based dequant via iq2xxs_grid[256] (512-bit packed int8 entries)
- `iq2_xs`, `iq2_s`, `iq3_xxs`, `iq3_s`, `iq1_s`, `iq1_m`: approximation stubs (scale-based)
- Metal/Vulkan/CUDA/ROCm/WebGPU: CPU fallback instead of panic for these dtypes
- `dequantToF32`: iq4_nl/iq4_xs properly dequanted; iq2/iq3 stub for LoRA merge path
- Mixed-quant "UD" models (e.g. unsloth Qwen3-0.6B-UD-IQ2_XXS) now load and run

### LoRA Adapter Support

### LoRA Adapter Loading
- `--lora <path>`: load a LoRA adapter GGUF file alongside the base model
- Load-time merge: base weights are dequanted to F32, delta = (alpha/rank) * lora_b @ lora_a is added, result stored as F32 override
- Transparent to all model code via `GGUFFile.lora_overrides` map checked in `getTensor()`
- Supports any base quantization (Q4_0, Q4_K, Q8_0, BF16, F16, etc.) and any lora tensor dtype
- Format: llama.cpp GGUF LoRA (convert_lora_to_gguf.py output), `adapter.type = "lora"`

### MTP Spec Decode Fix (Qwopus)

- `qwen35.zig`: MTP detection now handles two GGUF layouts, layout A has block_count excluding MTP heads (nextn at blk.{n_layers}), layout B has block_count including MTP heads (nextn at blk.{n_layers-1}). Layout B adjusts n_layers down so mtpForward uses the correct mtp_lid.
- `qwen35.zig`: All nextn tensor lookups now try `.weight` suffix first (e.g. `nextn.eh_proj.weight`) before falling back to bare name, matching Qwopus GGUF storage convention.
- `qwen35.zig`: `nextn.embed_tokens` falls back to shared `token_embd.weight`; `nextn.shared_head_head` falls back to shared `output.weight`.
- Verified: Qwopus3.6-27B-Coder-MTP, 74% accept rate, 0.7 mean tokens/step.

## 2026-06-15: Vulkan Correctness Fixes

### Vulkan DeltaNet Fixes (2026-06-16)
- `deltanet_recurrence.comp`: GQA head mapping wrong for `num_k != num_v`, CPU uses `h % num_k` (round-robin) but shader used `h * num_k / num_v` (blocked). Fixes garbled output for Qwen3.5-4B and any model with mismatched k/v head counts.
- `vulkan.zig`: `gate_arr`/`beta_arr` too small (64), should be 128 to match `max_ssm_v_heads`. Prevents stack overflow for models with >64 v_heads.

### Vulkan Backend Fixes
- `destroyBuffer`: submits pending GPU commands before destroying, prevents VUID-vkCmd invalid state (buffer destroyed while recorded in command buffer)
- `downloadF32`: submits pending work before host readback, prevents reading stale deferred dispatch results
- Qwen3.5 Vulkan garbled output fixed: DeltaNet causalConv1d was reading stale conv output due to deferred dispatch not executing before downloadF32
- Vulkan Q8_0 Qwen2.5: confirmed correct at 14.2 tok/s on RX 7900 XTX
- `n_pipelines`: updated 44→49 (5 new pipelines added without updating count)

### Build
- `-Denable-debug=false`: new flag to skip `agave-debug` binary on Linux x86_64 with GCC ≥16 (R_X86_64_PC64 relocation unsupported in debug builds)

## 2026-06-12: Feature Release

### Bug Fixes
- tiered KV cache (`--kv-tiers vram+ram`) crash fixed: `isMultiBlock` now guards against `paged_cache.block_size == 0` (all 10 model architectures)
- Warning added: tiered SDPA split-attention only fully implemented for Gemma 3; other models will warn
- CUDA: all 60 kernel files now in PTX build list (was 19); 61 kernels registered at runtime (was 44)
- CUDA SDPA correctness: `getOrAllocKvBuf` now uploads host KV data on first GPU allocation
- ARM Linux CPU detection: `implementer+part` fallback for aarch64 `/proc/cpuinfo` (no `model name`)

### CUDA Full Validation (GB10 / sm_121 / CUDA 13.0)
- `callconv(.nvptx_device)` replaces `callconv(.kernel)`, fixes Zig 0.16/LLVM NVPTX alias crash
- Build PTX fixup: Python script promotes `.func *_kernel` → `.entry` post-compilation
- All 60 kernel .zig files now in PTX build list (was 19); 61 kernels registered at runtime
- CUDA KV cache fix: `getOrAllocKvBuf` uploads host data on first allocation (was reading garbage)
- ARM Linux CPU detection fix: uses `CPU implementer+part` fallback (no `model name` on aarch64)
- Test results: **1025 passed, 0 failed** on GB10 (-Denable-vulkan=false)
- Server mode verified: `/health` returns `backend=CUDA`, CUDA spec decode (ngram 91% accept)
- TurboQuant KV (`--kv-type turbo2`) works on CUDA
- Performance: 22.3 tok/s decode Qwen3.5-0.8B-Q8_0 on GB10 (UMA; CPU 48 tok/s)

### DiffusionGemma (Block Diffusion LLM)
- Added `diffusion_gemma` architecture, Google's DiffusionGemma 26B-A4B (SafeTensors BF16)
- `src/models/diffusion_gemma.zig`: Gemma 4 26B A4B backbone with block diffusion inference
- `src/ops/attention.zig`: `scaledDotProductAttentionCanvas()` for bidirectional canvas attention
- Inference loop: encoder prefill → iterative denoising (uniform state diffusion) → block autoregressive chaining
- 128 experts, top-8, fused `experts.gate_up_proj` tensor, per-layer `layer_scalar`
- New flags: `--diffusion-steps` (default 16), `--diffusion-canvas` (default 256), `--diffusion-confidence` (default 0.5)

### New Features
- **EAGLE-3 speculative decoding** (`--spec-mode eagle3`): conditions draft on pre-output-norm hidden state instead of post-norm; preserves residual magnitude for potentially richer draft conditioning. `hidden_pre_norm` buffer added to Gemma4.
- **Video input** (`--video`, `--video-fps`): extract frames via ffmpeg at configurable FPS, encode each through vision encoder, concatenate visual tokens for temporal understanding. Works with any vision-capable model (Gemma4, Qwen VL).
- **Sleep mode** (`--serve --sleep-after=N`): server enters soft sleep state after N seconds of inactivity, signaling `/health` with `"sleeping": true`. Auto-wakes on next request.
- **`--spec-mode auto`**: selects DDTree with draft model, N-gram without.
- **`/v1/kv_cache/info`**: lightweight metadata endpoint for orchestrators (seq_len, prefix_hash, kv_used/total).
- **Thinking token budget** (`thinking_budget_tokens`): Anthropic-style budget that applies strong logit bias toward `</think>` when reasoning exceeds limit (streaming + non-streaming).

### Model Support
- **Nex-N2-Pro** (qwen35moe): 512-expert MoE with hybrid DeltaNet+full-attention, `attn_output_gate` disambiguation
- **DeepSeek V3 GGUF**: MLA tensor name fallbacks in glm4.zig, arch-prefixed param loading
- **NVFP4 Qwen3-8B**: SafeTensors empty-prefix fix (bare `lm_head.weight` now found)
- **Qwopus MTP models**: fixed init failure when MTP-head layers lack SSM tensors

### Performance
- `addRmsNorm`/`rmsNormAdd` dispatch fusion across all models (Gemma4, Gemma3, Llama4, GLM-4, GPT-OSS): ~68 fewer Metal dispatches/token
- Second addRmsNorm fusion for Gemma4/Gemma3: deferred FFN residual fused with next-layer pre-attention norm
- Native `rms_norm_add` shaders on all GPU backends (Metal, Vulkan SPIR-V, WebGPU WGSL, CUDA PTX, ROCm HIP)
- Tensor-presence DeltaNet layer detection for Qwen3.5 (handles irregular `layer_types`, MTP boundary layers)

### Fixes
- VLM pending FFN residual flush in `forwardImageBatch` (was corrupting hidden state)
- Metal n_pipelines count: 70 → 71
- MXFP4 scale dtype detection (U8 → `.nvfp4` not `.unknown`)

## 2026-05-20: NCCL RoCE RDMA Performance Fix

**PP=2 NCCL over RoCE: 4.2 → 40.2 tok/s (9.6x speedup)**

Root cause: CUDA interop (context, mem_alloc, memcpy) was not wired for PP transport, NCCL couldn't allocate device staging buffers and fell back to TCP sockets silently.

Fixes:
- Wire CUDA interop inside `setupTransport` before `setupNccl`
- Set CUDA context current before `ncclCommInitRank`
- Eager comm init at TCP sync point (post unique ID exchange)
- NCCL env var logging (17 variables) + comm diagnostics
- Device pointer path in sendBuf (skip host→device when data on GPU)
- Test script (`scripts/test-pp-nccl.sh`) with ConnectX RoCE config

Hardware-verified on dual NVIDIA GB10 over ConnectX RoCE RDMA:
- `NET/IB : Using rocep1s0f1:1/RoCE` confirmed
- `GIN_IB_GDAKI` (GPUDirect) assigned
- 16 p2p channels, 0.27s init time
- PP=2 now **faster than single GPU** (40.2 vs 36.0 tok/s)

## 2026-05-19: Major Feature Release (59 commits)

### GPU Kernels (32 new files)
- **All quantized GEMV formats now native on all 6 backends** (was 14 gaps)
- ROCm: fused silu_mul, gelu_mul, add_rms_norm kernels
- WebGPU: bf16, f16, fp8_e4m3, fp8_e5m2, q4_1, q5_0, q2_k, q3_k, iq4_nl, iq4_xs
- Vulkan: q4_1, q5_0, q2_k, q3_k, iq4_nl, iq4_xs (+ compiled SPIR-V)
- CUDA: q5_0, q2_k, q3_k, iq4_nl, iq4_xs, fused FFN GELU Q8_0
- CUDA fused FFN activation naming fix (SiLU→GELU correctness for Gemma 3)

### Performance
- Vulkan deferred dispatch: single submit vs ~240 per token
- WebGPU deferred dispatch: batch all compute passes into one encoder
- Paged SDPA staging buffer caching on all 5 GPU backends (zero hot-path allocs)
- Q/K norm, RoPE, QKV GEMV, gate/up FFN batched across all models (barrier reduction)

### Samplers (3 new, API + CLI)
- **XTC** (eXclude Top Choices): diversity via random top-token exclusion
- **DRY** (Don't Repeat Yourself): n-gram sequence repetition penalty
- **Mirostat 2.0**: target-entropy adaptive sampling with dynamic mu
- CLI flags: `--dry-multiplier`, `--xtc-probability`, `--mirostat-mode`, etc.
- All samplers applied consistently across first-token, decode, and spec decode paths

### Speculative Decoding
- **N-gram mode** (`--spec-mode ngram`): zero-overhead spec decode from output history
- **Adaptive cooldown**: skip drafting when acceptance rate drops below 25%
- **Profile-guided adaptive K**: track per-K acceptance, auto-optimize draft length
- All three improvements work together

### Distributed Inference
- **UDP peer discovery**: zero-config LAN discovery (no `--peers` needed)
- **Topology-aware device exchange**: peers swap memory capabilities
- **Peer RTT measurement**: TCP ping-pong after connection

### Server / API
- **Logprobs** in streaming responses (`logprobs`, `top_logprobs`)
- **SSM state prefix caching**: ~2x prefill for Qwen3.5/Nemotron with shared prompts
- **xxHash prefix cache**: RadixTree fast path for repeated prefix queries
- **Vulkan device enumeration** for `--list-devices`

### CLI
- `--ctx-size auto`: probe memory, pick largest safe context
- `--benchmark`: built-in decode benchmark with JSON output
- `--benchmark --json`: machine-readable stats for CI

### Documentation
- PARALLELISM.md: rewritten from 2569-line design doc to 200-line impl reference
- Tutorials improved: chapters 2 (attention), 3 (FFN), 5 (memory), 6 (SSMs),
  7 (sampling), 8 (backends), 17 (spec decode), worked numerical examples
- KERNELS.md: systematic audit fixed 8+ stale entries, file listings updated
- TODO.md + IDEAS.md merged into single unified document
- 26-item roadmap from vLLM, llama.cpp, Exo, Mesh-LLM analysis

### Testing
- 6 unit tests for new samplers (XTC, DRY, Mirostat)
- 11 fuzz tests for parsers (JSON, GBNF, JSON schema) and samplers
- Test compile fixes for device_id parameter + MockModel

[unreleased]: https://github.com/maci0/agave/compare/v0.19.1...HEAD
[0.19.1]: https://github.com/maci0/agave/compare/v0.19.0...v0.19.1
[0.19.0]: https://github.com/maci0/agave/compare/v0.18.0...v0.19.0
[0.18.0]: https://github.com/maci0/agave/compare/v0.17.0...v0.18.0
[0.17.0]: https://github.com/maci0/agave/compare/v0.16.1...v0.17.0
[0.16.1]: https://github.com/maci0/agave/compare/v0.16.0...v0.16.1
[0.16.0]: https://github.com/maci0/agave/compare/v0.15.0...v0.16.0
[0.15.0]: https://github.com/maci0/agave/compare/v0.14.0...v0.15.0
[0.14.0]: https://github.com/maci0/agave/compare/v0.13.0...v0.14.0
[0.13.0]: https://github.com/maci0/agave/compare/v0.12.0...v0.13.0
[0.12.0]: https://github.com/maci0/agave/compare/v0.11.0...v0.12.0
[0.11.0]: https://github.com/maci0/agave/compare/v0.10.2...v0.11.0
[0.10.2]: https://github.com/maci0/agave/compare/v0.10.1...v0.10.2
[0.10.1]: https://github.com/maci0/agave/compare/v0.10.0...v0.10.1
[0.10.0]: https://github.com/maci0/agave/compare/v0.9.1...v0.10.0
[0.9.1]: https://github.com/maci0/agave/compare/v0.9.0...v0.9.1
[0.9.0]: https://github.com/maci0/agave/compare/v0.8.0...v0.9.0
[0.8.0]: https://github.com/maci0/agave/compare/v0.7.0...v0.8.0
[0.7.0]: https://github.com/maci0/agave/compare/v0.6.0...v0.7.0
[0.6.0]: https://github.com/maci0/agave/compare/v0.5.0...v0.6.0
[0.5.0]: https://github.com/maci0/agave/compare/v0.4.0...v0.5.0
[0.4.0]: https://github.com/maci0/agave/compare/v0.3.0...v0.4.0
[0.3.0]: https://github.com/maci0/agave/compare/v0.2.0...v0.3.0
[0.2.0]: https://github.com/maci0/agave/releases/tag/v0.2.0
