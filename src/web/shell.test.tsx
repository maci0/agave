/**
 * Runtime smoke test for the standalone browser WASM shell.
 *
 * `web/shell.tsx` builds a `Shell` tree that only exists once it is mounted, so
 * this drives the real entry point against a stubbed `AgaveEngine` in a DOM. The
 * property it pins is engine identity: the shell owns an instantiated WASM
 * module and a loaded model, and a state change re-renders the tree. If the
 * component body constructs the engine instead of holding one per mount, every
 * render discards the module and the composer falls back to "Load a GGUF model
 * first." even though a model is loaded, and the reader never sees a reply.
 *
 * Run: bun test src/web (also wired into scripts/lint-web.sh).
 */

import { afterAll, expect, test } from 'bun:test';
import { GlobalRegistrator } from '@happy-dom/global-registrator';

GlobalRegistrator.register({ url: 'http://127.0.0.1:49453' });

/** The bytes `use-model-loader` requires before it accepts a model. */
const GGUF = [0x47, 0x47, 0x55, 0x46, 1, 2, 3, 4];

/** A model URL the loader accepts (`isHttpUrl`) and then fetches. */
const MODEL_URL = 'https://example.com/model.gguf';

/** Every engine the shell built, with the prompts that reached it. An engine
 *  that answered a prompt is the one holding the model. */
const engines: Array<{ hasModel: boolean; downloads: number; prompted: Array<string> }> = [];

/** Resolves when the transcript holds `text`. Keeps the wait out of the test
 *  body, which the lint rules read as a conditional in a test. */
const transcriptHolds = async (text: string): Promise<boolean> => {
  for (let attempt = 0; attempt < 100; attempt += 1) {
    if (document.querySelector('#chat')?.textContent.includes(text) === true) { return true; }
    // oxlint-disable-next-line promise/avoid-new -- a timer is the only clock the test needs
    await new Promise((resolve) => { setTimeout(resolve, 10); });
  }
  return false;
};

/** Stands in for `web/agave.ts`'s `AgaveEngine`, which needs agave.wasm. It
 *  keeps the one property the shell depends on: `hasModel` is false until
 *  `loadModel()` and true after, so an engine rebuilt on re-render is
 *  detectable without a WebAssembly instance. `generate()` returns the shape
 *  the real one does while the wasm32 forward pass is blocked: a tokenization
 *  report, not model output. Every method is async because the shell awaits
 *  it; the bodies resolve on the microtask queue. */
class StubEngine {
  public ready = false;
  public hasModel = false;
  public initMessage = '';
  public downloads = 0;
  public readonly prompted: Array<string> = [];
  /** True once `init()` has run to completion, whether it was gated or not. */
  public initialized = false;
  /** True when `fetchModel()` ran before `init()` finished. */
  public downloadStartedBeforeInit = false;
  /** The latch a gated `init()` parks on; null until that call arrives. */
  public releaseInit: (() => void) | null = null;
  /** True holds `init()` open until the test calls `releaseInit`, so the
   *  model's download can be observed against an unfinished WASM handshake. */
  public gated = false;
  /** True makes `generate()` reject after recording the prompt, so a test
   *  drives the engine-failure restore path. */
  public failGenerate = false;

  public constructor() { engines.push(this); }

  public async init(): Promise<void> {
    await (this.gated
      // oxlint-disable-next-line promise/avoid-new -- a deferred latch is the point; no library promise defers a later call
      ? new Promise<void>((resolve) => { this.releaseInit = resolve; })
      : Promise.resolve());
    this.initialized = true;
    this.ready = true;
  }

  public async fetchModel(): Promise<ArrayBuffer> {
    await Promise.resolve();
    this.downloadStartedBeforeInit = !this.initialized;
    this.downloads += 1;
    return new Uint8Array(GGUF).buffer;
  }

  public async loadModel(): Promise<void> {
    await Promise.resolve();
    this.hasModel = true;
    this.initMessage = 'Loaded: stub-model';
  }

  public async generate(prompt: string): Promise<string> {
    await Promise.resolve();
    if (!this.hasModel) { throw new Error('Engine not initialized'); }
    this.prompted.push(prompt);
    if (this.failGenerate) { throw new Error('engine exploded'); }
    return '[stub-model] Tokenized 1 tokens from prompt.';
  }
}

/** The value, or a thrown error naming what was missing, so a test body reads
 *  as straight-line assertions. */
const present = <T,>(value: T | null | undefined, what: string): T => {
  if (value === null || value === undefined) { throw new Error(`${what} missing`); }
  return value;
};

/** Let Preact flush its render, its effects and the load promises. */
const settle = (ms = 10): Promise<void> =>
  // oxlint-disable-next-line promise/avoid-new -- a timer is the only clock the test needs
  new Promise((resolve) => { setTimeout(resolve, ms); });

/** Poll for a condition. Preact commits on its own scheduler, so a fixed
 *  number of ticks is a guess a loaded machine can lose. */
const waitFor = async (condition: () => boolean): Promise<boolean> => {
  for (let attempt = 0; attempt < 100; attempt += 1) {
    if (condition()) { return true; }
    await settle(10);
  }
  return condition();
};

/* The framework installs its own value setter on the node, so the native
   descriptor is the only way to write a value the controlled field observes.
   The prompt field is a textarea now, so the setter follows the element:
   each prototype's own `value` setter, never the other's. */
const typeInto = (input: HTMLInputElement | HTMLTextAreaElement, text: string): void => {
  const proto = input instanceof HTMLTextAreaElement ? HTMLTextAreaElement.prototype : HTMLInputElement.prototype;
  // oxlint-disable-next-line typescript-eslint/unbound-method -- `.call` below binds the node, which is the point
  const nativeSetter = present(Object.getOwnPropertyDescriptor(proto, 'value')?.set, 'field value setter');
  // SAFETY: the descriptor is the DOM value setter of this field type.
  nativeSetter.call(input, text);
  input.dispatchEvent(new Event('input', { bubbles: true }));
};

const clickButtonLabelled = (text: string): void => {
  const button = [...document.querySelectorAll('button')].find((node) => node.textContent.includes(text));
  present(button, `button reading "${text}"`).click();
};

/* `failGenerate` arms the engine the shell builds on mount: the shell
   keeps the instance it constructs, so the test reads the flag back off
   `engines[0]` and flips it there instead of subclassing. */
const failNextGenerate = (): void => {
  /* `engines` only ever holds StubEngine instances the shell built, so
     the flag the array type does not carry is the one the test flips. */
  // SAFETY: every entry in `engines` is a StubEngine the shell constructed.
  const engine = present(engines[0] as (typeof engines[number] & { failGenerate: boolean }) | undefined, 'stub engine');
  engine.failGenerate = true;
};

const stubEngineHost = (): void => {
  document.body.innerHTML = '<div id="root"></div>';
  engines.length = 0;
  Object.assign(globalThis, { AgaveEngine: StubEngine });
  // SAFETY: the stub answers only the model fetch the shell makes on this path.
  globalThis.fetch = function (_input: RequestInfo | URL): Promise<Response> {
    return Promise.resolve(new Response(new Uint8Array(GGUF)));
  } as typeof fetch;
};

afterAll(async () => {
  /* Preact's scheduler drains through `window`, so let the pending work from
     the mounted tree land before the registrator takes the DOM globals away. */
  for (let index = 0; index < 40; index += 1) { await settle(5); }
  await GlobalRegistrator.unregister();
});

/** The transcript, as one line of text, for a copy assertion. */
const transcriptText = (): string => present(document.querySelector('#chat'), 'chat log').textContent;

/** Mount the shell against whatever `globalThis.AgaveEngine` currently is. The
 *  cache-busting query re-runs the module's top-level `createRoot`, so each
 *  test owns its own tree instead of sharing the first one. */
let mountSeq = 0;
const mountShell = async (): Promise<void> => {
  mountSeq += 1;
  document.body.innerHTML = '<div id="root"></div>';
  await import(`../../web/shell?mount=${String(mountSeq)}`);
  await settle(30);
};

test('the model download overlaps the WASM handshake instead of queueing behind it', async () => {
  engines.length = 0;
  const engine = new StubEngine();
  engine.gated = true;
  // oxlint-disable-next-line eslint/object-shorthand -- the shell calls `new AgaveEngine()`, which a method shorthand cannot be
  Object.assign(globalThis, { AgaveEngine: function () { return engine; } });
  await mountShell();

  typeInto(present(document.querySelector<HTMLInputElement>('#model-url'), 'model url field'), MODEL_URL);
  await settle();
  clickButtonLabelled('Load model');
  await settle();

  /* `init()` has not settled, yet the fetch is already in flight: a load that
     awaited init() up front could not have started the download yet. */
  expect(engine.initialized).toBe(false);
  expect(engine.downloadStartedBeforeInit).toBe(true);

  present(engine.releaseInit, 'init() latch')();
  expect(await transcriptHolds('Loaded: stub-model')).toBe(true);
  /* The bytes land only once the module exists: loadModel rejects otherwise. */
  expect(engine.hasModel).toBe(true);
}, 30_000);

test('a loaded model survives the re-render a prompt triggers', async () => {
  stubEngineHost();
  await mountShell();

  /* Docs/brand/README.md ("Honest status") forbids presenting the WASM build
     as a working chat, so the header and the empty state say what this build
     does before a prompt is written. */
  expect(transcriptText()).toContain('Forward pass pending a Zig wasm32 fix');
  expect(document.querySelector('header')?.textContent).toContain('blocked in this build');

  typeInto(present(document.querySelector<HTMLInputElement>('#model-url'), 'model url field'), MODEL_URL);
  await settle();
  clickButtonLabelled('Load model');
  expect(await transcriptHolds('Loaded: stub-model')).toBe(true);
  /* The model banner is a model-load report, not a reply, so it lands under
     the Engine label too. */

  /* Typing is the re-render: every keystroke runs the Shell body again. */
  typeInto(present(document.querySelector<HTMLTextAreaElement>('#prompt'), 'prompt field'), 'hi');
  await settle();
  present(document.querySelector('form'), 'composer form')
    .dispatchEvent(new Event('submit', { bubbles: true, cancelable: true }));

  expect(await transcriptHolds('Tokenized 1 tokens')).toBe(true);
  expect(engines.filter((engine) => engine.prompted.length > 0)).toHaveLength(1);

  /* The engine's report is not model output, so it is labelled Engine and the
     log never claims a reply from "Agave" the way the serve UI's turns do. */
  expect(transcriptText()).toContain('Engine');
  expect(transcriptText()).not.toContain('Agave');

  /* One engine for the whole mount: a second one would be a second module. */
  expect(engines).toHaveLength(1);
  expect(engines[0]?.prompted).toEqual(['hi']);
  /* One download for the one load: a rebuilt engine would fetch the model again. */
  expect(engines[0]?.downloads).toBe(1);
  /* Clear stays enabled once the transcript holds anything. */
  expect(present(document.querySelector<HTMLButtonElement>('button[aria-label="Clear conversation"]'), 'clear key').disabled).toBe(false);
}, 30_000);

test('a file dropped outside the drop zone is swallowed and says where GGUF files go', async () => {
  /* Only the drop-zone label handled the drop, so a file let go anywhere
     else on the page took the browser default and navigated the tab away
     from the shell. The serve composer swallows every drop for the same
     reason and reports the usable target instead. */
  stubEngineHost();
  await mountShell();
  // SAFETY: the stub carries exactly the dataTransfer shape the window handler reads.
  // oxlint-disable-next-line @rikalabs/no-pass-through-intermediate-vars -- the same event is stubbed, dispatched, then asserted on
  const event = new Event('drop', { bubbles: true, cancelable: true }) as Event & { dataTransfer: { files: Array<File>; types: Array<string> } };
  Object.defineProperty(event, 'dataTransfer', {
    value: { files: [new File(['x'], 'model.gguf')], types: ['Files'] },
  });
  globalThis.dispatchEvent(event);
  expect(event.defaultPrevented).toBe(true);
  expect(await transcriptHolds('Drop the GGUF file on the model picker at the top of the screen.')).toBe(true);
}, 30_000);

test('the prompt field is a textarea: long prompts stay visible, Enter sends, Shift+Enter breaks the line', async () => {
  /* The field was a one-line input, so a prompt longer than the screen
     scrolled out of view: the reader could neither proofread nor trim it
     before sending, and Shift+Enter (which the serve composer promises)
     did nothing. A textarea grows with its content to the same ceiling
     as the serve composer, and the hint now promises only what the
     field does: Enter sends, Shift+Enter inserts the line break. */
  stubEngineHost();
  await mountShell();
  typeInto(present(document.querySelector<HTMLInputElement>('#model-url'), 'model url field'), MODEL_URL);
  await settle();
  clickButtonLabelled('Load model');
  expect(await transcriptHolds('Loaded: stub-model')).toBe(true);
  const field = present(document.querySelector<HTMLTextAreaElement>('#prompt'), 'prompt field');
  expect(field.tagName).toBe('TEXTAREA');
  const hint = present(document.querySelector('#input-hint'), 'input hint');
  expect(hint.textContent).toContain('Enter send');
  expect(hint.textContent).toContain('Shift+Enter new line');
  typeInto(field, 'first line\nsecond line');
  await settle();
  expect(field.value).toBe('first line\nsecond line');
  /* Shift+Enter must not send: it is the line break the hint promises. */
  field.dispatchEvent(new KeyboardEvent('keydown', { key: 'Enter', shiftKey: true, bubbles: true, cancelable: true }));
  await settle();
  expect(engines[0]?.prompted).toEqual([]);
  /* A plain Enter re-enters the form, which is the send. */
  field.dispatchEvent(new KeyboardEvent('keydown', { key: 'Enter', bubbles: true, cancelable: true }));
  expect(await transcriptHolds('[stub-model] Tokenized')).toBe(true);
  expect(engines[0]?.prompted).toEqual(['first line\nsecond line']);
}, 30_000);

test('a failed prompt typed over mid-turn joins the new draft instead of vanishing', async () => {
  /* The turn clears the field at send, so a reader who starts the next
     prompt while the engine works has words in the field when the turn
     fails. The restore used to write the failed words back only into an
     empty field, silently dropping them in exactly that case; now they
     land below the newer draft, where the reader can trim the seam and
     resend both. */
  stubEngineHost();
  await mountShell();
  typeInto(present(document.querySelector<HTMLInputElement>('#model-url'), 'model url field'), MODEL_URL);
  await settle();
  clickButtonLabelled('Load model');
  expect(await transcriptHolds('Loaded: stub-model')).toBe(true);
  failNextGenerate();
  typeInto(present(document.querySelector<HTMLTextAreaElement>('#prompt'), 'prompt field'), 'the failed prompt');
  await settle();
  clickButtonLabelled('Send');
  /* The send clears the field, so the typed-ahead draft starts from
     empty; poll until the reader's next words land in it, then type over
     them. The failure lands after the submit already cleared the field,
     so the restore sees the newer draft and joins below it. Poll for the
     joined value rather than a fixed tick: the engine stub rejects on a
     microtask, and a fixed sleep races it. */
  expect(await waitFor(() => document.querySelector<HTMLTextAreaElement>('#prompt')?.value !== '')).toBe(true);
  typeInto(present(document.querySelector<HTMLTextAreaElement>('#prompt'), 'prompt field'), 'the next draft');
  expect(await waitFor(() => document.querySelector<HTMLTextAreaElement>('#prompt')?.value === 'the next draft\nthe failed prompt')).toBe(true);
}, 30_000);

test('the file picker is reachable by keyboard and carries a name', async () => {
  /* The drop zone hid its input with `display: none`, which is not focusable
     at all: the label took clicks and drops, and a keyboard user had no route
     to the one control that opens the model picker. Clipping keeps the focus
     stop, and the label's `:focus-within` ring shows where it went. */
  engines.length = 0;
  await mountShell();

  const file = present(document.querySelector<HTMLInputElement>('#file-input'), 'file input');
  expect(file.type).toBe('file');
  /* The input is the keyboard stop: a `<label>` never takes focus and the
     old clipped input sat out of the tab order with `aria-hidden`, so a
     keyboard user had no route to the picker at all (WCAG 2.1.1). Now the
     input is a normal tab stop named by the wrapping label, stretched
     over the visible dashed target, and the label's `:focus-within` ring
     shows where focus landed (WCAG 2.4.7, 4.1.2). */
  expect(file.tabIndex).toBe(0);
  expect(file.getAttribute('aria-hidden')).toBeNull();
  expect(file.className).toContain('inset-0');

  /* A label that owns the input is the accessible name, so the control is not
     announced as an unlabelled file input. */
  const label = present(document.querySelector<HTMLLabelElement>('label[for="file-input"]'), 'file label');
  expect(label.textContent).toContain('GGUF');
  /* The label draws its focus ring from :focus-within, which only matches a
     descendant: with the input as a sibling the ring never fired and focus
     sat on an invisible 1px box (WCAG 2.4.7). The input is inside the label. */
  expect(label.contains(file)).toBe(true);
  expect(label.className).toContain('focus-within:');
  /* The log stays silent (aria-live off): a role="log" element is polite by
     default, so without it every bubble announced itself and then again
     through the announcer (WCAG 4.1.3). */
  const log = present(document.querySelector('#chat'), 'chat log');
  expect(log.getAttribute('role')).toBe('log');
  expect(log.getAttribute('aria-live')).toBe('off');
});

test('the model bar is quiet until a load fails, and a failure is announced once', async () => {
  /* The bar names a state on every render, so a live region on it read
     "Load a GGUF model to begin" over whatever the reader was on, and every
     download tick on top of it. It stays plain text. */
  engines.length = 0;
  await mountShell();
  const status = present([...document.querySelectorAll('p')].find((node) => node.textContent.includes('Load a GGUF')), 'status line');
  expect(status.getAttribute('aria-live')).toBeNull();
  expect(status.textContent).toContain('Load a GGUF model to begin');

  /* A dead URL leaves the failure in three places by design: the status line,
     the field's description, and the bubble a model-load report is recorded
     in. All three carry it, so none of them is live as well. */
  typeInto(present(document.querySelector<HTMLInputElement>('#model-url'), 'model url field'), 'not a url');
  await settle();
  clickButtonLabelled('Load model');
  const error = present(document.querySelector('#url-error'), 'url error region');
  expect(await waitFor(() => error.textContent.includes('Enter a valid'))).toBe(true);

  /* One live region carries it: the alert beside the field, which also
     describes the field. The status line above it and `sr-announce` repeat the
     sentence on screen and in the log region, so neither announces as well. */
  expect(document.querySelectorAll('[role="alert"]')).toHaveLength(1);
  expect(status.textContent).toContain('Enter a valid');
  expect(document.querySelector('#sr-announce')?.textContent).not.toContain('Enter a valid');
  expect(document.querySelector('#model-url')?.getAttribute('aria-describedby')).toBe('url-error');
}, 30_000);

/** The collapsed bar's only control, which is where focus belongs once the
 *  panel that had it is gone. */
const changeModelHasFocus = (): boolean => {
  const key = document.querySelector<HTMLButtonElement>('#change-model');
  return key === document.activeElement;
};

test('closing the model panel puts focus back on the key that reopens it', async () => {
  /* Done collapses the panel it lives in, taking the focused control with it:
     focus fell to the body and a keyboard user had to Tab back through the
     whole bar. The collapsed bar keeps one control, so focus goes there. */
  stubEngineHost();
  await mountShell();
  typeInto(present(document.querySelector<HTMLInputElement>('#model-url'), 'model url field'), MODEL_URL);
  await settle();
  clickButtonLabelled('Load model');
  expect(await transcriptHolds('Loaded: stub-model')).toBe(true);

  clickButtonLabelled('Change model');
  expect(await waitFor(() => document.querySelector('#model-url') !== null)).toBe(true);
  clickButtonLabelled('Done');

  expect(await waitFor(changeModelHasFocus)).toBe(true);
}, 30_000);

test('opening Change model puts focus in the URL field the press was for', async () => {
  /* The press unmounts the key that had focus, and nothing took it: focus
     fell to the body, so the URL the reader went to type was typed into
     nowhere. Done already returned focus on close; opening is the other
     half of the same move. */
  stubEngineHost();
  await mountShell();
  typeInto(present(document.querySelector<HTMLInputElement>('#model-url'), 'model url field'), MODEL_URL);
  await settle();
  clickButtonLabelled('Load model');
  expect(await transcriptHolds('Loaded: stub-model')).toBe(true);

  clickButtonLabelled('Change model');
  expect(await waitFor(() => document.querySelector<HTMLInputElement>('#model-url') !== null)).toBe(true);
  /* Poll for the property itself: the load's completion timer focuses
     `#prompt` a tick after the load lands, and a click that races it reads
     that focus instead. The field this press was for is the one that must
     end up focused. */
  expect(await waitFor(() => document.activeElement === document.querySelector('#model-url'))).toBe(true);
}, 30_000);

test('a multi-file drop loads the first GGUF and names the rest as ignored', async () => {
  /* The drop took files[0] and let the others vanish, and a non-GGUF first
     file refused the whole drop even when a usable model rode along. The
     picker takes the first usable GGUF and names every ignored file.
     Tested as a helper because happy-dom never delivers a synthetic drop
     to the label; the drop and picker handlers are thin calls into it. */
  const { pickModelFile } = await import('../../web/use-model-loader');
  const good = new File(['x'], 'model.gguf');
  const other = new File(['y'], 'second.gguf');
  const textFile = new File(['z'], 'notes.txt');
  expect(pickModelFile([good, other])).toEqual({ file: good, ignored: ['second.gguf'] });
  expect(pickModelFile([textFile, good])).toEqual({ file: good, ignored: ['notes.txt'] });
  expect(pickModelFile([good])).toEqual({ file: good, ignored: [] });
  expect(pickModelFile([textFile])).toEqual({ refused: 'This is not a GGUF model file. Choose a file ending in .gguf.' });
  // ASCII fold: upper-case extension matches, non-ASCII lookalike does not.
  const upper = new File(['u'], 'MODEL.GGUF');
  expect(pickModelFile([upper])).toEqual({ file: upper, ignored: [] });
  const lookalike = new File(['v'], 'model.ĞGUF');
  expect(pickModelFile([lookalike])).toEqual({ refused: 'This is not a GGUF model file. Choose a file ending in .gguf.' });
}, 30_000);

test('a file dropped while a load runs is refused, not loaded over it', async () => {
  /* The file input and the Load key disable during a download, but a drop
     carries no such gate: it minted a second load over the first, orphaning
     the first download's cancel handle and writing the second model's name
     under the first's status. The refusal names the wait instead. */
  /* Hold the download open: the stub resolves on the microtask queue, so a
     load started and finished inside one poll interval and the window this
     guards never opened. */
  engines.length = 0;
  const gated = new StubEngine();
  gated.releaseInit = null;
  // oxlint-disable-next-line eslint/object-shorthand -- the shell calls `new AgaveEngine()`, which a method shorthand cannot be
  Object.assign(globalThis, { AgaveEngine: function () { return gated; } });
  gated.gated = true;
  await mountShell();
  typeInto(present(document.querySelector<HTMLInputElement>('#model-url'), 'model url field'), MODEL_URL);
  await settle();
  clickButtonLabelled('Load model');
  expect(await waitFor(() => document.querySelector('button[aria-label="Cancel model load"]') !== null)).toBe(true);

  /* Drive the file path the change handler uses: happy-dom's Preact never
     delivers a synthetic `drop` to the label, so the window-level stray
     handler is all a dispatched drop reaches. The guard sits in
     `loadFromBuffer`, which the change handler calls directly. */
  Object.defineProperty(present(document.querySelector<HTMLInputElement>('#file-input'), 'file input'), 'files', { value: [new File(['x'], 'second.gguf')], configurable: true });
  present(document.querySelector<HTMLInputElement>('#file-input'), 'file input').dispatchEvent(new Event('change', { bubbles: true }));
  await settle(30);

  expect(await transcriptHolds('Wait for the current model load to finish')).toBe(true);

  /* Let the load already running finish: it still lands, one download. */
  const release = (): void => { present(gated.releaseInit, 'init() latch')(); };
  release();
  expect(await transcriptHolds('Loaded: stub-model')).toBe(true);
  expect(gated.downloads).toBe(1);
}, 30_000);

test('a failed model load is announced from a region that was already there', async () => {
  /* A `role="alert"` element that appears already holding its text is the case
     assistive tech stays silent about, and a failed load leaves focus on the
     Load key rather than in the field, so `aria-describedby` alone would never
     be read either. */
  engines.length = 0;
  await mountShell();

  const region = present(document.querySelector('#url-error'), 'url error region');
  expect(region.getAttribute('role')).toBe('alert');
  expect(region.getAttribute('aria-live')).toBe('assertive');
  /* Mounted and empty before anything has failed, so it is a live region the
     screen reader is already listening to. */
  expect(region.textContent).toBe('');

  const input = present(document.querySelector<HTMLInputElement>('#model-url'), 'model url field');
  expect(input.getAttribute('aria-describedby')).toBeNull();
});

test('a prompt past the engine cap is refused before it reads as sent', async () => {
  // The cap lives in the SDK (max_prompt_bytes in web/agave.ts), so a long
  // Prompt was once appended as the reader's own turn, then answered by the
  // SDK refusal after the field had already been cleared. The refusal now
  // Happens first, names the cap, and keeps the text in the field so the
  // Reader can shorten it instead of retyping it.
  stubEngineHost();
  await mountShell();
  typeInto(present(document.querySelector<HTMLInputElement>('#model-url'), 'model url field'), MODEL_URL);
  await settle();
  clickButtonLabelled('Load model');
  expect(await transcriptHolds('Loaded: stub-model')).toBe(true);

  typeInto(present(document.querySelector<HTMLTextAreaElement>('#prompt'), 'prompt field'), 'x'.repeat(256 * 1024 + 1));
  await settle();
  present(document.querySelector('form'), 'composer form')
    .dispatchEvent(new Event('submit', { bubbles: true, cancelable: true }));

  expect(await transcriptHolds('Prompt too long')).toBe(true);
  const promptInput = present(document.querySelector<HTMLTextAreaElement>('#prompt'), 'prompt field');
  expect(promptInput.value).toBe('x'.repeat(256 * 1024 + 1));
  expect(engines[0]?.prompted).toEqual([]);
  expect(transcriptText()).not.toContain('x'.repeat(256 * 1024 + 1));
}, 30_000);

test('cancelling a file load before the engine lands keeps the model out', async () => {
  /* The URL path honours Cancel through its abortable fetch; the file path
     read the whole model and loaded it anyway, so the Cancel key lied on
     exactly the path a dropped file takes. Hold the engine handshake open,
     start the file load, cancel during the wait, then release the engine:
     the load must report the cancel and never call loadModel. */
  engines.length = 0;
  const gated = new StubEngine();
  // oxlint-disable-next-line eslint/object-shorthand -- the shell calls `new AgaveEngine()`, which a method shorthand cannot be
  Object.assign(globalThis, { AgaveEngine: function () { return gated; } });
  gated.gated = true;
  await mountShell();

  const fileInput = present(document.querySelector<HTMLInputElement>('#file-input'), 'file input');
  const ggufFile = new File([new Uint8Array(GGUF)], 'model.gguf');
  Object.defineProperty(fileInput, 'files', { value: [ggufFile], configurable: true });
  fileInput.dispatchEvent(new Event('change', { bubbles: true }));
  expect(await waitFor(() => document.querySelector('button[aria-label="Cancel model load"]') !== null)).toBe(true);

  present(document.querySelector<HTMLButtonElement>('button[aria-label="Cancel model load"]'), 'cancel key').click();
  present(gated.releaseInit, 'init() latch')();
  expect(await transcriptHolds('Model load cancelled.')).toBe(true);
  expect(gated.hasModel).toBe(false);
}, 30_000);

test('clear asks in the page, and cancel leaves the transcript standing', async () => {
  /* A native confirm loses the reader's place, breaks the visual language,
     and in an embedded frame often returns false without showing, so Clear
     read as a dead key. The header now arms an in-page confirm: the first
     press only asks, Cancel stands the transcript down, and only the
     explicit confirm press clears it. */
  stubEngineHost();
  let nativeAsked = 0;
  globalThis.confirm = function () { nativeAsked += 1; return true; };
  await mountShell();

  typeInto(present(document.querySelector<HTMLInputElement>('#model-url'), 'model url field'), MODEL_URL);
  await settle();
  clickButtonLabelled('Load model');
  expect(await transcriptHolds('Loaded: stub-model')).toBe(true);

  clickButtonLabelled('Clear');
  expect(await waitFor(() => document.querySelector('button[aria-label="Confirm clear conversation"]') !== null)).toBe(true);
  expect(transcriptText()).toContain('Loaded: stub-model');
  expect(nativeAsked).toBe(0);

  clickButtonLabelled('Keep');
  expect(await waitFor(() => document.querySelector('button[aria-label="Confirm clear conversation"]') === null)).toBe(true);
  expect(transcriptText()).toContain('Loaded: stub-model');

  /* Escape is the way out every other layer of the shell offers, and the
     Clear comment promises it: the armed question used to answer only its two
     keys. Arming again and pressing Escape must stand the transcript down. */
  clickButtonLabelled('Clear');
  expect(await waitFor(() => document.querySelector('button[aria-label="Confirm clear conversation"]') !== null)).toBe(true);
  document.dispatchEvent(new KeyboardEvent('keydown', { key: 'Escape', bubbles: true }));
  expect(await waitFor(() => document.querySelector('button[aria-label="Confirm clear conversation"]') === null)).toBe(true);
  expect(transcriptText()).toContain('Loaded: stub-model');

  clickButtonLabelled('Clear');
  expect(await waitFor(() => document.querySelector('button[aria-label="Confirm clear conversation"]') !== null)).toBe(true);
  clickButtonLabelled('Clear it');
  expect(await waitFor(() => !transcriptText().includes('Loaded: stub-model'))).toBe(true);
  expect(nativeAsked).toBe(0);
}, 30_000);
