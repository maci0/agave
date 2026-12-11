/** Model loading for the browser WASM shell.
 *
 *  Owns everything between "the reader asked for a model" and "the engine can
 *  take a prompt": the URL field, the file drop zone, the download progress
 *  line, and the error copy. The conversation itself lives in `shell.tsx`.
 */

/* global AgaveEngine */

import { useCallback, useEffect, useRef, useState, type DragEvent } from 'react';
import { friendlyLoadError } from './load-errors';
import { fmtList, fmtMegabytes, fmtPercent } from '../src/web/chat/format';

const IDLE_HINT = 'Load a GGUF model to begin';
/* The status names the state the engine is actually in. "Ready" read as "a
   chat is ready"; the browser build tokenizes prompts and does not generate,
   so the line says which one it is. */
const READY_HINT = 'Model loaded. Prompts are tokenized, not answered.';
const GGUF_MAGIC = [0x47, 0x47, 0x55, 0x46] as const;

export type Report = (text: string, level: 'error' | 'info') => void;

export type ModelLoader = {
  status: string;
  ready: boolean;
  loading: boolean;
  url: string;
  urlError: string | null;
  /** File name of the model that loaded, or null before the first one does. */
  modelName: string | null;
  busy: boolean;
  /** Aborts the in-flight model load, when one is running. */
  cancelLoad: () => void;
  /** True while a file hovers the drop zone, for its highlighted state. */
  dragOver: boolean;
  onDragOver: (event: DragEvent) => void;
  onDragLeave: (event: DragEvent) => void;
  onDrop: (event: DragEvent) => void;
  setUrl: (next: string) => void;
  loadFromUrl: () => void;
  loadFromBuffer: (file: File, ignored?: Array<string>) => void;
  onReport: Report;
  focusPrompt: () => void;
};

/* ASCII-only fold for the extension: `toLowerCase()` is locale-sensitive
 * and length-changing (U+0130 lowercases to two code points), so a name
 * like `model.ĞGUF` or a Turkish-locale `I` could fold into or out of
 * `.gguf` unpredictably. Extensions are protocol tokens: fold A-Z only. */
const foldAsciiLower = (s: string): string => {
  let out = '';
  for (let i = 0; i < s.length; i += 1) {
    const code = s.codePointAt(i) ?? 0;
    out += String.fromCodePoint(code >= 65 && code <= 90 ? code + 32 : code);
  }
  return out;
};

const isGgufName = (name: string): boolean =>
  name.length >= 5 && foldAsciiLower(name.slice(-5)) === '.gguf';

/** The file a drop or pick loads, and what was turned away.
 *
 *  One model loads at a time, so a drop carrying several files silently
 *  took the first (and a non-GGUF first file refused the whole drop even
 *  when a usable model rode along). The picker takes the first usable
 *  GGUF and names every ignored file, so the one-model choice reads as a
 *  choice instead of a silent loss. Exported for the shell smoke test. */
export type PickedModel =
  | { file: File; ignored: Array<string> }
  | { refused: string };

export const pickModelFile = (files: Iterable<File>): PickedModel => {
  const dropped = [...files];
  const usable = dropped.find((file) => isGgufName(file.name));
  if (usable === undefined) {
    return { refused: 'This is not a GGUF model file. Choose a file ending in .gguf.' };
  }
  return { file: usable, ignored: dropped.filter((file) => file !== usable).map((file) => file.name) };
};

/** The report copy for files a drop carried past the one that loaded. */
export const ignoredModelsMessage = (ignored: Array<string>): string =>
  `Only the first model was loaded. ${fmtList(ignored)} ignored. Drop one GGUF file at a time.`;

const isGgufBuffer = (modelBytes: ArrayBuffer): boolean => {
  if (modelBytes.byteLength < GGUF_MAGIC.length) {return false;}
  const head = new Uint8Array(modelBytes, 0, GGUF_MAGIC.length);
  return head[0] === GGUF_MAGIC[0] && head[1] === GGUF_MAGIC[1] && head[2] === GGUF_MAGIC[2] && head[3] === GGUF_MAGIC[3];
};

const isHttpUrl = (candidate: string): boolean => {
  try {
    const parsed = new URL(candidate);
    return parsed.protocol === 'http:' || parsed.protocol === 'https:';
  } catch { // oxlint-disable-line @rikalabs/no-silent-catch-fallback -- an unparseable URL is the error path, reported by the caller
    return false;
  }
};

/** The file name at the end of a model URL, so a download and a dropped file
 *  read the same in the bar that names the loaded model. */
const nameFromUrl = (candidate: string): string => {
  const tail = new URL(candidate).pathname.split('/').pop() ?? '';
  return tail === '' ? candidate : tail;
};

type LoadState = {
  setStatus: (text: string) => void;
  setReady: (ready: boolean) => void;
  setLoading: (loading: boolean) => void;
  setUrlError: (message: string | null) => void;
};

/** The engine handshake and the failure report, shared by both load paths. */
const useEngineInit = (engine: AgaveEngine, state: LoadState, onReport: Report, focusPrompt: () => void, abortRef: { current: AbortController | null }) => {
  const hadModel = useRef(false);
  /* `load` receives the in-flight `init()` promise instead of waiting on it up
     front: fetching and compiling agave.wasm does not need the model bytes, so
     the (often multi-hundred-MB) model download starts immediately and overlaps
     the WASM round trip instead of queueing behind it. The caller awaits
     `engineReady()` right before `loadModel`, which is the first step that
     actually needs an instantiated module. */
  return useCallback(async (load: (engineReady: () => Promise<void>, signal: AbortSignal) => Promise<void>, fromUrl: boolean) => {
    hadModel.current = engine.hasModel;
    state.setLoading(true);
    state.setReady(false);
    state.setStatus('Initializing engine…');
    const controller = new AbortController();
    abortRef.current = controller;
    /* Mark the eager `init()` promise handled so a load that throws before it
       reaches `engineReady` (a dead model URL, say) cannot leave an unhandled
       rejection behind; the original promise still rejects for the await. */
    const engineReady = engine.ready ? Promise.resolve() : engine.init();
    engineReady.catch(() => undefined);
    try {
      await load(() => engineReady, controller.signal);
      /* A retry that lands clears the field's error: it described the URL
         field until the next edit, long after the load it belonged to had
         succeeded. */
      state.setUrlError(null);
      onReport(engine.initMessage || 'Model loaded', 'info');
      state.setStatus(READY_HINT);
      state.setReady(true);
      /* After the commit that enables #prompt: focusing while disabled
         drops to body in browsers, so the focus must land post-render. */
      setTimeout(() => { focusPrompt(); }, 0);
    } catch (error) { // oxlint-disable-line @rikalabs/no-silent-catch-fallback -- reported to the reader, not swallowed
      const cancelled = error instanceof Error && error.name === 'AbortError';
      /* A failed reload that leaves the previous model loaded must say so in
         the status line, not only restore `ready`: the status read as "no
         model loaded" while the composer was enabled, and pressing Done
         collapsed the panel over it, hiding the failure behind the working
         model's name. The field's error keeps the failure; the status names
         what still works. */
      const stillLoaded = hadModel.current && engine.hasModel;
      let message = cancelled ? 'Model load cancelled.' : friendlyLoadError(error);
      if (stillLoaded) { message += ' The previous model is still loaded.'; }
      state.setStatus(message);
      onReport(message, cancelled ? 'info' : 'error');
      if (fromUrl && !cancelled) { state.setUrlError(friendlyLoadError(error)); }
      if (stillLoaded) { state.setReady(true); }
    } finally {
      if (abortRef.current === controller) { abortRef.current = null; }
      state.setLoading(false);
    }
  }, [abortRef, engine, focusPrompt, onReport, state]);
};

/** The two ways a model arrives: a URL to fetch, or a file the reader dropped. */
const useModelSources = (
  engine: AgaveEngine,
  state: LoadState,
  onReport: Report,
  failUrl: (message: string) => void,
  focusPrompt: () => void,
  abortRef: { current: AbortController | null },
) => {
  const initAndLoad = useEngineInit(engine, state, onReport, focusPrompt, abortRef);
  const [url, setUrl] = useState('');
  /* Set only after the engine accepts the bytes, so the bar never names a model
     that failed to load: a stale name would read as a working model. */
  const [modelName, setModelName] = useState<string | null>(null);

  const loadFromUrl = useCallback(() => {
    /* The same in-flight guard as the file path: the Load key disables while
       a load runs, but once a model is loaded the panel can collapse around
       a started reload, and Enter in the reopened field would otherwise
       start a second download over the first. */
    if (abortRef.current !== null) { failUrl('Wait for the current model load to finish, or cancel it first.'); return; }
    const target = url.trim();
    if (!target) { failUrl('Enter a model URL first'); return; }
    if (!isHttpUrl(target)) { failUrl('Enter a valid http(s) URL to a GGUF file'); return; }
    state.setUrlError(null);
    void initAndLoad(async (engineReady: () => Promise<void>, signal: AbortSignal) => {
      state.setStatus('Downloading model…');
      const modelBytes = await engine.fetchModel(target, {
        signal,
        onProgress ({ received, total }) {
          /* Both figures go through the locale formatter: the size keeps its
             own unit label and the percent its own mark, instead of a "MB"
             and a "%" pasted onto numbers that already carry a grouped
             thousands separator. */
          if (total > 0) {
            state.setStatus(`Downloading model… ${fmtMegabytes(received)} / ${fmtMegabytes(total)} (${fmtPercent(received / total, 0)})`);
          } else {
            state.setStatus(`Downloading model… ${fmtMegabytes(received)}`);
          }
        },
      });
      if (!isGgufBuffer(modelBytes)) { throw new Error('This file is not a valid GGUF model.'); }
      await engineReady();
      await engine.loadModel(modelBytes);
      setModelName(nameFromUrl(target));
    }, true);
  }, [engine, failUrl, initAndLoad, state, url]);

  const loadFromBuffer = useCallback((file: File, ignored: Array<string> = []) => {
    /* A load is already running: the URL field, the Load key and the file
       input all disable while it does, but a drop carries no such gate, and
       `initAndLoad` mints a fresh controller over the old one, so the first
       download lost its Cancel handle and the second load's bytes reached
       `loadModel` under the first's status line. Name the wait instead of
       starting a second load the reader cannot cancel. */
    if (abortRef.current !== null) {
      onReport('Wait for the current model load to finish, or cancel it first.', 'error');
      return;
    }
    if (file.name && !isGgufName(file.name)) {
      onReport('This is not a GGUF model file. Choose a file ending in .gguf.', 'error');
      return;
    }
    void initAndLoad(async (engineReady: () => Promise<void>, signal: AbortSignal) => {
      signal.throwIfAborted();
      state.setStatus(`Reading ${file.name} (${fmtMegabytes(file.size)})…`);
      const modelBytes = await file.arrayBuffer();
      /* Cancel is offered for the whole load, file path included: without
         this check a Cancel pressed during the read (or while the engine
         handshake is still in flight) was ignored and the model loaded
         anyway, so the key lied about the one job it has. The URL path
         gets this from its abortable fetch; a local read has no signal
         of its own, so the checkpoints are where the cancel lands. */
      signal.throwIfAborted();
      if (!isGgufBuffer(modelBytes)) { throw new Error('This file is not a valid GGUF model.'); }
      await engineReady();
      signal.throwIfAborted();
      await engine.loadModel(modelBytes);
      setModelName(file.name);
      if (ignored.length > 0) { onReport(ignoredModelsMessage(ignored), 'info'); }
    }, false);
  }, [engine, initAndLoad, onReport, state]);

  return { url, setUrl, modelName, loadFromUrl, loadFromBuffer };
};

/** A file let go outside the drop-zone label takes the browser default and
 *  navigates the tab away from the shell, losing the loaded model with it.
 *  Swallow the window drop (the serve composer does the same) and name the
 *  usable target, so the miss costs a message instead of the page. */
const useSwallowStrayDrops = (onReport: Report): void => {
  const onStrayDrag = useCallback((event: globalThis.DragEvent) => {
    event.preventDefault();
    /* A drop that landed on the picker itself already loaded; reporting it
       here too would tell the reader the load they just made failed. */
    if (event.type === 'drop' && event.target instanceof Element && event.target.closest('label[for="file-input"]') !== null) {return;}
    if (event.dataTransfer?.types.includes('Files') === true) {
      onReport('Drop the GGUF file on the model picker at the top of the screen.', 'error');
    }
  }, [onReport]);

  useEffect(() => {
    globalThis.addEventListener('dragover', onStrayDrag);
    globalThis.addEventListener('drop', onStrayDrag);
    return function () {
      globalThis.removeEventListener('dragover', onStrayDrag);
      globalThis.removeEventListener('drop', onStrayDrag);
    };
  }, [onStrayDrag]);
};

export const useModelLoader = (engine: AgaveEngine, onReport: Report): ModelLoader => {
  const [status, setStatus] = useState(IDLE_HINT);
  const [ready, setReady] = useState(false);
  const [loading, setLoading] = useState(false);
  const [urlError, setUrlError] = useState<string | null>(null);
  const [dragOver, setDragOver] = useState(false);

  /** Focus the composer. The prompt element is owned by the shell's composer,
   *  not by the loader: looking it up by id keeps it working straight after a
   *  load lands, when focus would otherwise drop to the body. */
  const focusPrompt = useCallback((): void => { document.querySelector<HTMLInputElement>('#prompt')?.focus(); }, []);
  /* The reader is looking at the URL field, and the error renders beside it,
     so focus stays where it is: the prompt is disabled until a model loads,
     and moving focus there drops it on the body instead. */
  const failUrl = useCallback((message: string) => {
    setStatus(message);
    setUrlError(message);
  }, []);

  const state: LoadState = { setStatus, setReady, setLoading, setUrlError };
  const abortRef = useRef<AbortController | null>(null);
  const sources = useModelSources(engine, state, onReport, failUrl, focusPrompt, abortRef);
  const cancelLoad = useCallback(() => { abortRef.current?.abort(); }, []);
  const setUrl = useCallback((next: string) => { setUrlError(null); sources.setUrl(next); }, [sources]);

  const onDragOver = useCallback((event: DragEvent) => { event.preventDefault(); setDragOver(true); }, []);
  const onDragLeave = useCallback((event: DragEvent) => {
    // Ignore a leave that stays inside the zone (child to child flicker).
    if (event.relatedTarget instanceof Node && event.currentTarget.contains(event.relatedTarget)) {return;}
    setDragOver(false);
  }, []);
  const onDrop = useCallback((event: DragEvent) => {
    event.preventDefault();
    setDragOver(false);
    if (event.dataTransfer.files.length === 0) { return; }
    const picked = pickModelFile(event.dataTransfer.files);
    if ('refused' in picked) { onReport(picked.refused, 'error'); return; }
    sources.loadFromBuffer(picked.file, picked.ignored);
  }, [onReport, sources]);
  useSwallowStrayDrops(onReport);

  return {
    status,
    ready,
    loading,
    url: sources.url,
    urlError,
    modelName: sources.modelName,
    busy: loading,
    cancelLoad,
    dragOver,
    onDragOver,
    onDragLeave,
    onDrop,
    setUrl,
    loadFromUrl: sources.loadFromUrl,
    loadFromBuffer: sources.loadFromBuffer,
    onReport,
    focusPrompt,
  };
};
