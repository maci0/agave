/* oxlint-disable @rikalabs/no-standalone-classes -- public constructor API per web/index.html */
/* oxlint-disable eslint/max-classes-per-file -- AgaveError and AgaveEngine are the WASM API */
/**
 * Agave WASM browser inference glue (`web/`), not the HTTP chat UI.
 *
 * The server chat UI lives in `src/web/` and is embedded by `server.zig`.
 * This file pairs with `web/index.html` and `agave.wasm` for in-browser runs.
 *
 * Usage:
 *   const agave = new AgaveEngine();
 *   await agave.init(); // or agave.init(wasmBytes)
 *   await agave.loadModel('https://example.com/model.gguf');
 *   try {
 *     const report = await agave.generate('What is 2+2?', { maxTokens: 100 });
 *   } catch (e) {
 *     if (e instanceof AgaveError && e.code === 'no_model') {
 *       // load a model, then retry
 *     }
 *     throw e;
 *   }
 *   agave.destroy();
 *
 * `generate()` resolves with the engine's tokenization report, not model output:
 * until the wasm32 forward pass lands, `agave_generate` encodes the prompt and
 * writes back what it tokenized. Callers must not present the string as a
 * completion. A large download can be streamed and observed first:
 *   const bytes = await agave.fetchModel(url, { onProgress: (p) => report(p) });
 *   await agave.loadModel(bytes);
 */

type AgaveWasmExports = {
  memory: WebAssembly.Memory;
  agave_alloc: (len: number) => number;
  agave_dealloc: (ptr: number, len: number) => void;
  agave_init: (ptr: number, len: number) => number;
  agave_get_output: (ctx: number, buf: number, len: number) => number;
  agave_generate: (ctx: number, promptPtr: number, promptLen: number, maxTokens: number) => number;
  agave_last_error: (ctx: number) => number;
  agave_free: (ctx: number) => void;
};

type GenerateOptions = {
  maxTokens?: number;
};

type ModelSource = string | ArrayBuffer | ArrayBufferView;

/** Download progress. `total` is 0 when the server sends no `content-length`. */
type DownloadProgress = {
  received: number;
  total: number;
};

type FetchModelOptions = {
  signal?: AbortSignal;
  onProgress?: (progress: DownloadProgress) => void;
};

/** Codes a caller can switch on without matching `Error.message`. */
type AgaveErrorCode =
  | 'not_initialized'
  | 'no_model'
  | 'alloc_failed'
  | 'wasm_invalid'
  | 'wasm_fetch_failed'
  | 'download_failed'
  | 'gguf_parse'
  | 'unsupported_arch'
  | 'no_vocab'
  | 'tokenizer'
  | 'init_failed'
  | 'tokenize'
  | 'generate_failed'
  | 'invalid_argument';

/**
 * Recoverable engine failure. `code` is stable; `message` is diagnostic text.
 * `httpStatus` is set when a fetch failed with an HTTP status.
 */
class AgaveError extends Error {
  public readonly code: AgaveErrorCode;
  public readonly httpStatus: number | undefined;

  public constructor(code: AgaveErrorCode, message: string, httpStatus?: number) {
    super(message);
    this.name = 'AgaveError';
    this.code = code;
    this.httpStatus = httpStatus;
  }
}

/** Token budget used when the caller omits one or passes zero. */
const default_max_tokens = 100;

/** Hard cap on `maxTokens`. The engine's generation buffer holds at most this
 * many token IDs; a larger budget would be silently truncated. */
const max_tokens_cap = 4096;

/** Hard cap on prompt bytes. Bounding the prompt keeps the tokenization
 * buffer and the WASM allocation a caller can force to a known size. */
const max_prompt_bytes = 256 * 1024;

/* Locale byte/megabyte labels, matching `fmtBytes`/`fmtMegabytes` in
 * `src/web/chat/format.ts`. Inlined rather than imported: this SDK is a
 * standalone script (`moduleDetection: legacy`) that installs `AgaveEngine`
 * on `globalThis` for the shell, and an import would turn it into a module
 * and drop that global. `toLocaleString` with a unit style supplies the
 * grouping, decimal mark, and unit spacing the reader's locale writes, so
 * no caller pastes on " MB" or "-byte". */
const fmtBytes = (bytes: number): string =>
  bytes.toLocaleString(undefined, {
    style: 'unit',
    unit: 'byte',
    unitDisplay: 'long',
    maximumFractionDigits: 0,
  });
const fmtInt = (amount: number): string =>
  amount.toLocaleString(undefined, { maximumFractionDigits: 0 });
const fmtMegabytes = (bytes: number): string =>
  (bytes / 1_000_000).toLocaleString(undefined, {
    style: 'unit',
    unit: 'megabyte',
    unitDisplay: 'short',
    minimumFractionDigits: 1,
    maximumFractionDigits: 1,
  });

/** Scratch buffer for `agave_get_output` (matches `max_output_bytes` in wasm_entry). */
const output_buf_size = 16_384;

/** Default `init()` fetch when the caller does not pass a module URL or bytes. */
const default_wasm_url = 'agave.wasm';

/** Numeric values of `WasmError` in `src/wasm_entry.zig`. */
const wasm_err = {
  ok: 0,
  not_ready: 1,
  tokenize: 2,
  gguf_parse: 3,
  unsupported_arch: 4,
  no_vocab: 5,
  tokenizer: 6,
  model_init: 7,
  invalid_handle: 8,
} as const;

/** Every function export this glue calls, checked once at instantiation. */
const required_exports = [
  'agave_alloc',
  'agave_dealloc',
  'agave_init',
  'agave_get_output',
  'agave_generate',
  'agave_last_error',
  'agave_free',
] as const;

const wrapFetchError = (cause: unknown, code: AgaveErrorCode, label: string): AgaveError => {
  if (cause instanceof AgaveError) {return cause;}
  const msg = cause instanceof Error ? cause.message : String(cause);
  return new AgaveError(code, `Failed to download ${label}: ${msg}`);
};

const fetchOrThrow = async (
  url: string,
  init: RequestInit | undefined,
  code: AgaveErrorCode,
  label: string,
): Promise<Response> => {
  try {
    return await fetch(url, init);
  } catch (error) {
    throw wrapFetchError(error, code, label);
  }
};

const fetchBuffer = async (
  url: string,
  code: AgaveErrorCode,
  label: string,
  signal?: AbortSignal,
): Promise<ArrayBuffer> => {
  /* `mode: 'cors'` matches the `crossorigin` on web/index.html's agave.wasm
     preload, so the fetch reuses the preloaded response instead of downloading
     the module a second time under a different request mode. Same-origin
     default host keeps serving it; cross-origin hosts answer CORS as before. */
  const init: RequestInit = { mode: 'cors' };
  if (signal !== undefined) { init.signal = signal; }
  const response = await fetchOrThrow(url, init, code, label);
  if (!response.ok) {
    throw new AgaveError(
      code,
      `Failed to download ${label} (HTTP ${String(response.status)})`,
      response.status,
    );
  }
  try {
    return await response.arrayBuffer();
  } catch (error) {
    throw wrapFetchError(error, code, label);
  }
};

/* Fetch a response and check its status, turning a network or HTTP failure
   into the caller's named error. The body stays unread: `init` streams it
   into the compiler, and reading it here would spend the overlap. */
const fetch_checked = async (
  url: string,
  code: AgaveErrorCode,
  label: string,
  signal?: AbortSignal,
): Promise<Response> => {
  const init: RequestInit = { mode: 'cors' };
  if (signal !== undefined) { init.signal = signal; }
  const response = await fetchOrThrow(url, init, code, label);
  if (!response.ok) {
    throw new AgaveError(
      code,
      `Failed to download ${label} (HTTP ${String(response.status)})`,
      response.status,
    );
  }
  return response;
};

const instantiateModule = async (
  source: Response | ArrayBuffer,
  importObject: WebAssembly.Imports,
): Promise<WebAssembly.Instance> => {
  /* `compileStreaming` compiles as the bytes arrive instead of buffering the
     whole module first, so a slow connection overlaps transfer and compile.
     It needs an `application/wasm` response (a host serving the wrong MIME
     type rejects it), so anything else, and any streaming failure, falls
     back to buffering. A failed streaming attempt consumes its body, so the
     fallback re-fetches through the caller rather than re-reading it. */
  try {
    // oxlint-disable-next-line anti-slop/no-runtime-typeof -- `source` is a Response only on the URL path; the buffer path has no body to stream
    if (typeof Response !== 'undefined' && source instanceof Response
      && source.headers.get('content-type')?.includes('application/wasm') === true) {
      const { instance } = await WebAssembly.instantiateStreaming(source, importObject);
      return instance;
    }
    const bytes = source instanceof ArrayBuffer ? source : await source.arrayBuffer();
    const { instance } = await WebAssembly.instantiate(bytes, importObject);
    return instance;
  } catch (error) {
    if (error instanceof AgaveError) {throw error;}
    const msg = error instanceof Error ? error.message : String(error);
    throw new AgaveError('wasm_invalid', `Failed to instantiate agave.wasm: ${msg}`);
  }
};

/**
 * Narrow a freshly instantiated module's exports to the shape this file calls.
 *
 * `WebAssembly.Instance.exports` is an untyped record, so this is a trust
 * boundary: a mismatched agave.wasm otherwise fails much later as "not a
 * function" inside a generate call. Throws naming the missing export instead.
 */
const wasmExports = (instance: WebAssembly.Instance): AgaveWasmExports => {
  const { exports } = instance;
  if (!(exports['memory'] instanceof WebAssembly.Memory)) {
    throw new AgaveError('wasm_invalid', 'agave.wasm: missing or invalid memory export');
  }
  for (const name of required_exports) {
    // oxlint-disable-next-line anti-slop/no-runtime-typeof -- boundary check on an untyped wasm export record
    if (typeof exports[name] !== 'function') {
      throw new AgaveError('wasm_invalid', `agave.wasm: missing export ${name}`);
    }
  }
  // SAFETY: Memory and every entry of required_exports were verified just above.
  // Together they are the whole of AgaveWasmExports.
  // oxlint-disable-next-line typescript-eslint/no-unsafe-type-assertion -- narrowing after the checks above
  return exports as AgaveWasmExports;
};

const bytesFromBuffer = (source: ArrayBuffer | ArrayBufferView): Uint8Array => {
  if (source instanceof ArrayBuffer) {
    return new Uint8Array(source);
  }
  return new Uint8Array(source.buffer, source.byteOffset, source.byteLength);
};

/** Copy a view (possibly SharedArrayBuffer-backed) into a detachable ArrayBuffer. */
const arrayBufferFromSource = (source: ArrayBuffer | ArrayBufferView): ArrayBuffer => {
  if (source instanceof ArrayBuffer) {
    return source;
  }
  const copy = new Uint8Array(source.byteLength);
  copy.set(bytesFromBuffer(source));
  return copy.buffer;
};

const readCtxOutput = (exp: AgaveWasmExports, ctx: number): string => {
  const outPtr = exp.agave_alloc(output_buf_size);
  if (outPtr === 0) {
    throw new AgaveError('alloc_failed', 'Failed to allocate WASM memory for output');
  }
  try {
    const outLen = exp.agave_get_output(ctx, outPtr, output_buf_size);
    return new TextDecoder().decode(new Uint8Array(exp.memory.buffer, outPtr, outLen));
  } finally {
    exp.agave_dealloc(outPtr, output_buf_size);
  }
};

const initErrorCode = (wasm_code: number): AgaveErrorCode => {
  switch (wasm_code) {
    case wasm_err.gguf_parse: {
      return 'gguf_parse';
    }
    case wasm_err.unsupported_arch: {
      return 'unsupported_arch';
    }
    case wasm_err.no_vocab: {
      return 'no_vocab';
    }
    case wasm_err.tokenizer: {
      return 'tokenizer';
    }
    default: {
      return 'init_failed';
    }
  }
};

const generateErrorCode = (wasm_code: number): AgaveErrorCode => {
  if (wasm_code === wasm_err.not_ready || wasm_code === wasm_err.invalid_handle) {
    return 'no_model';
  }
  if (wasm_code === wasm_err.tokenize) {
    return 'tokenize';
  }
  return 'generate_failed';
};

class AgaveEngine {
  /* The instance and the context pointer are engine state, not part of the
     public contract: a caller writing them corrupts the engine. `ready`,
     `hasModel`, and `initMessage` are the read-only view. */
  #wasm: WebAssembly.Instance | null = null;
  #ctx = 0;
  #init_message = '';

  /** True once `init()` has instantiated a module. `destroy()` keeps it true. */
  public get ready(): boolean {
    return this.#wasm !== null;
  }

  /** True while a model is loaded and `generate()` can run. */
  public get hasModel(): boolean {
    return this.#ctx !== 0;
  }

  /** Model banner from the last successful `loadModel()` ('' when none). */
  public get initMessage(): string {
    return this.#init_message;
  }

  /**
   * Instantiate `agave.wasm`. Pass a URL or an already-fetched module buffer to
   * skip the default same-origin fetch (tests, custom hosting). `signal` aborts
   * the URL fetch; it does not unload a module that already instantiated.
   */
  public async init(
    source: string | ArrayBuffer | ArrayBufferView = default_wasm_url,
    signal?: AbortSignal,
  ): Promise<void> {
    // oxlint-disable-next-line anti-slop/no-runtime-typeof -- boundary type test for the string|buffer union
    const module_source: Response | ArrayBuffer = typeof source === 'string'
      ? await fetch_checked(source, 'wasm_fetch_failed', 'agave.wasm', signal)
      : arrayBufferFromSource(source);
    let wasmMemory: WebAssembly.Memory | null = null;
    const importObject: WebAssembly.Imports = {
      env: {
        // The module needs no host functions: it runs the CPU backend only.
      },
      wasi_snapshot_preview1: {
        // Minimal WASI stubs for Zig's std library
        fd_write: () => 0,
        fd_read: () => 0,
        fd_close: () => 0,
        fd_seek: () => 0,
        proc_exit: (code: number) => { throw new AgaveError('wasm_invalid', `Process exit: ${String(code)}`); },
        environ_get: () => 0,
        environ_sizes_get: () => 0,
        clock_time_get: () => 0,
        random_get: (ptr: number, len: number) => {
          if (!wasmMemory) {return -1;}
          crypto.getRandomValues(new Uint8Array(wasmMemory.buffer, ptr, len));
          return 0;
        },
      },
    };

    const instance = await instantiateModule(module_source, importObject);
    wasmMemory = wasmExports(instance).memory;
    /* Swap only after the new module is valid so a failed re-init keeps the
       previous engine. Free the old context against the old instance: its
       pointer is meaningless in the new linear memory. */
    const prev = this.#wasm;
    const prev_ctx = this.#ctx;
    this.#wasm = instance;
    this.#ctx = 0;
    this.#init_message = '';
    if (prev && prev_ctx) {wasmExports(prev).agave_free(prev_ctx);}
    // oxlint-disable-next-line no-console -- engine diagnostics for WASM debugging
    console.log('Agave WASM engine initialized');
  }

  /**
   * Download a GGUF file from a URL, reporting progress as it arrives.
   * `signal` aborts the download. Pair with `loadModel()` when you want the
   * progress bar; `loadModel(url)` alone never reports progress.
   *
   * Throws `AgaveError` with code `download_failed`, carrying `httpStatus` for
   * an HTTP error response.
   */
  // oxlint-disable-next-line eslint/class-methods-use-this -- engine instance method for discoverability; it touches no engine state
  public async fetchModel(url: string, options: FetchModelOptions = {}): Promise<ArrayBuffer> {
    const init: RequestInit | undefined = options.signal === undefined
      ? undefined
      : { signal: options.signal };
    const response = await fetchOrThrow(url, init, 'download_failed', 'model');
    if (!response.ok) {
      throw new AgaveError(
        'download_failed',
        `Failed to download model (HTTP ${String(response.status)})`,
        response.status,
      );
    }
    if (!options.onProgress) {
      try {
        return await response.arrayBuffer();
      } catch (error) {
        throw wrapFetchError(error, 'download_failed', 'model');
      }
    }

    const total = Number(response.headers.get('content-length')) || 0;
    const reader = response.body?.getReader();
    if (!reader) {
      const buffer = await response.arrayBuffer();
      options.onProgress({ received: buffer.byteLength, total });
      return buffer;
    }
    const chunks: Array<Uint8Array> = [];
    let received = 0;
    for (;;) {
      const { done, value } = await reader.read();
      if (done) {break;}
      chunks.push(value);
      received += value.byteLength;
      options.onProgress({ received, total });
    }
    const out = new Uint8Array(received);
    let offset = 0;
    for (const chunk of chunks) {
      out.set(chunk, offset);
      offset += chunk.byteLength;
    }
    return out.buffer;
  }

  /**
   * Load a model from a URL, ArrayBuffer, or typed-array view. `signal` aborts
   * the URL fetch; a model already copied into WASM is not cancelled.
   *
   * Throws `AgaveError` with code `gguf_parse`, `unsupported_arch`, `no_vocab`,
   * `tokenizer`, or `init_failed` when the bytes are not a model this engine can
   * use. A failed load leaves any previously loaded model in place.
   */
  public async loadModel(source: ModelSource, signal?: AbortSignal): Promise<void> {
    if (!this.#wasm) { throw new AgaveError('not_initialized', 'Engine not initialized'); }
    const exp = wasmExports(this.#wasm);
    // oxlint-disable-next-line anti-slop/no-runtime-typeof -- boundary type test for the string|buffer union; no schema parser to delegate to
    const data = typeof source === 'string'
      ? new Uint8Array(await fetchBuffer(source, 'download_failed', 'model', signal))
      : bytesFromBuffer(source);
    if (data.byteLength === 0) {
      throw new AgaveError('invalid_argument', 'Model source is empty');
    }

    // Allocate WASM memory and copy model data
    const ptr = exp.agave_alloc(data.byteLength);
    if (ptr === 0) { throw new AgaveError('alloc_failed', 'Failed to allocate WASM memory for model'); }

    const wasmMem = new Uint8Array(exp.memory.buffer, ptr, data.byteLength);
    wasmMem.set(data);

    /* Initialize a new context first; keep the previous one until this succeeds
       so a failed reload does not leave the chat with no model. */
    const newCtx = exp.agave_init(ptr, data.byteLength);
    /* Model buffer is borrowed by GGUF and freed by agave_free. If init could
       not allocate a context, the host still owns `ptr` and must dealloc it. */
    if (newCtx === 0) {
      exp.agave_dealloc(ptr, data.byteLength);
      throw new AgaveError('init_failed', 'Failed to initialize model');
    }

    const initMessage = ((): string => {
      try {
        return readCtxOutput(exp, newCtx);
      } catch (error) {
        exp.agave_free(newCtx);
        throw error;
      }
    })();
    const wasm_code = exp.agave_last_error(newCtx);

    /* The agave_init export returns a context on parse/init errors too, with a
       diagnostic instead of the "Loaded:" banner. Do not treat that as a successful load. */
    if (wasm_code !== wasm_err.ok || !initMessage.startsWith('Loaded:')) {
      exp.agave_free(newCtx);
      throw new AgaveError(
        initErrorCode(wasm_code),
        initMessage || 'Failed to initialize model',
      );
    }

    if (this.#ctx) {exp.agave_free(this.#ctx);}
    this.#ctx = newCtx;
    this.#init_message = initMessage;

    // oxlint-disable-next-line no-console -- engine diagnostics for WASM debugging
    console.log(`Model loaded: ${fmtMegabytes(data.byteLength)}, ${this.#init_message}`);
  }

  /**
   * Tokenize a prompt and return the engine's report for it.
   *
   * `maxTokens` is the generation budget; omit it or pass 0 for the default
   * (100). Anything else must be a non-negative integer that fits in 32 bits,
   * else `invalid_argument`.
   *
   * Throws `AgaveError` with code `no_model` before `loadModel()`,
   * `tokenize` when the prompt cannot be encoded, and `generate_failed`
   * otherwise. Until the wasm32 forward pass lands the returned string is the
   * tokenization report, not model output, and the name keeps the promise
   * narrow: this method does not generate text yet.
   */
  // oxlint-disable-next-line eslint/require-await, typescript-eslint/require-await -- async signature is the documented Promise API contract
  public async generate(prompt: string, options: GenerateOptions = {}): Promise<string> {
    if (!this.#wasm) { throw new AgaveError('not_initialized', 'Engine not initialized'); }
    if (!this.#ctx) { throw new AgaveError('no_model', 'No model loaded'); }
    const exp = wasmExports(this.#wasm);

    const requested = options.maxTokens;
    const out_of_range = requested !== undefined && requested !== 0
      && (!Number.isInteger(requested) || requested < 0 || requested > max_tokens_cap);
    if (out_of_range) {
      throw new AgaveError(
        'invalid_argument',
        `maxTokens must be a non-negative integer up to ${fmtInt(max_tokens_cap)} (${fmtInt(0)} uses the default)`,
      );
    }
    // Both an omitted and an explicitly zero budget mean "use the default".
    const maxTokens = requested === undefined || requested === 0
      ? default_max_tokens
      : requested;
    const encoder = new TextEncoder();
    const promptBytes = encoder.encode(prompt);
    if (promptBytes.length > max_prompt_bytes) {
      throw new AgaveError(
        'invalid_argument',
        `Prompt exceeds the ${fmtBytes(max_prompt_bytes)} limit`,
      );
    }

    // Copy prompt to WASM memory. alloc(0) returns 0, which is not an OOM.
    let promptPtr = 0;
    try {
      if (promptBytes.length > 0) {
        promptPtr = exp.agave_alloc(promptBytes.length);
        if (promptPtr === 0) {
          throw new AgaveError('alloc_failed', 'Failed to allocate WASM memory for prompt');
        }
        const promptMem = new Uint8Array(exp.memory.buffer, promptPtr, promptBytes.length);
        promptMem.set(promptBytes);
      }

      exp.agave_generate(this.#ctx, promptPtr, promptBytes.length, maxTokens);

      const output = readCtxOutput(exp, this.#ctx);
      const wasm_code = exp.agave_last_error(this.#ctx);
      if (wasm_code !== wasm_err.ok) {
        throw new AgaveError(
          generateErrorCode(wasm_code),
          output || 'Generation failed',
        );
      }

      return output;
    } finally {
      if (promptPtr !== 0) {exp.agave_dealloc(promptPtr, promptBytes.length);}
    }
  }

  /**
   * Free the loaded model. The WASM instance stays, so `loadModel()` can run
   * again without another `init()`. Safe to call twice.
   */
  public destroy(): void {
    if (this.#wasm && this.#ctx) {
      wasmExports(this.#wasm).agave_free(this.#ctx);
    }
    this.#ctx = 0;
    this.#init_message = '';
  }
}

// Explicit binding: classic scripts should not rely on declaration-position magic.
// Object.assign widens globalThis structurally, so no cast is needed.
Object.assign(globalThis, { AgaveEngine, AgaveError });
