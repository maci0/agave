/**
 * Runtime smoke test for the serve chat UI.
 *
 * The UI is a Preact tree that only exists once it is mounted, so this drives the
 * real entry point against a stubbed server in a DOM: it proves the bundle
 * mounts, the SSE stream paints, and the turn lands in the log. It also pins the
 * two properties the markdown path owes model output: a turn renders as text
 * until DOMPurify is in place, and a link that survives the sanitizer still
 * loses its script scheme. Everything else (Tailwind classes, Radix behavior) is
 * covered by the manual pass; this is the check that would catch a broken mount,
 * a dead import, or an unsanitized response before a browser ever sees the page.
 *
 * Run: bun test src/web (also wired into scripts/lint-web.sh).
 */

import { afterAll, expect, test } from 'bun:test';
import { GlobalRegistrator } from '@happy-dom/global-registrator';

import { renderMarkdown } from './chat/markdown';
/* The stylesheet server.zig embeds, read as text. A text import declares no
   global and pulls in no Node module, which is what src/web's lint scope
   allows; see scripts/build-web.sh for the committed artifact's provenance. */
import SERVED_STYLESHEET from './style.css' with { type: 'text' };
import { fmtMegabytes, fmtNum, fmtPercent } from './chat/format';
import { clearDraft, readDraft } from './chat/storage';
import type { Bubble } from './chat/types';
import type { ComposerProps } from './chat/components/composer';

GlobalRegistrator.register({ url: 'http://127.0.0.1:49453' });

/** A turn body carrying both an injected tag and a script-scheme link. */
const UNSANITIZED_TEXT = '<img src=x onerror=alert(1)> and [a](javascript:alert(2))';

/** What a sanitizer that returns its input hands the DOM: the worst case
 *  `hardenLinks` exists to contain. */
const LINK_PAYLOAD = String.raw`<a id="bad" href="javascript:alert(1)">bad</a><a id="good" href="https://example.com/page">good</a><a id="data" href="data:text/html;base64,PHNjcmlwdD4=">data</a><a id="protocol-relative" href="//evil.example/x">pr</a><a id="triple-slash" href="///evil.example/x">ts</a><a id="slash-backslash" href="/\evil.example/x">sb</a><a id="backslashes" href="\\evil.example/x">bs</a><a id="obfuscated" href="java	script:alert(1)">obfuscated</a>`;

const clearCdn = (): void => {
  Reflect.deleteProperty(globalThis, 'marked');
  Reflect.deleteProperty(globalThis, 'DOMPurify');
};

/** Standalone element for the markdown tests: `renderMarkdown` replaces
 *  whatever was in it, so one node serves both. */
const markdownTarget = document.createElement('div');

/** The value, or a thrown error naming what was missing, so a test body reads
 *  as straight-line assertions. */
const present = <T,>(value: T | null | undefined, what: string): T => {
  if (value === null || value === undefined) { throw new Error(`${what} missing`); }
  return value;
};

/** Let Preact flush its render and the stream throttle timer. */
const settle = (ms = 1): Promise<void> =>
  // oxlint-disable-next-line promise/avoid-new -- a timer is the only clock the test needs
  new Promise((resolve) => { setTimeout(resolve, ms); });

/** A callback the tests never assert on, so they share one sink rather than a
 *  dozen empty bodies the lint rules reject. */
const VOID = (..._args: ReadonlyArray<unknown>): void => {
  /* Nothing to record: no test below depends on a callback firing. */
};

const tick = async (times = 4): Promise<void> => {
  for (let index = 0; index < times; index += 1) { await settle(5); }
};

/** Poll for a condition. Preact commits on its own scheduler, so a fixed
 *  number of ticks is a guess the loaded machine can lose. */
const waitFor = async (condition: () => boolean): Promise<boolean> => {
  for (let attempt = 0; attempt < 100; attempt += 1) {
    if (condition()) { return true; }
    await settle(10);
  }
  return condition();
};

/** `waitFor` for a node that may mount late: Radix renders dialog content
 *  through a Portal from an effect, so the element is absent on the first poll
 *  even when the tree is already mounted. Returns the node, not a boolean. */
const waitForNode = async <T,>(condition: () => T | null, what: string): Promise<T> => {
  for (let attempt = 0; attempt < 100; attempt += 1) {
    const found = condition();
    if (found !== null) { return found; }
    await settle(10);
  }
  throw new Error(`${what} never appeared`);
};

afterAll(async () => {
  /* Preact's scheduler drains through `window`, so let the pending work from
     the mounted trees land before the registrator takes the DOM globals away. */
  for (let index = 0; index < 40; index += 1) { await settle(5); }
  await GlobalRegistrator.unregister();
});

/** A host element for a tree the test drives by hand. */
const mountHost = (): HTMLDivElement => {
  document.body.append(document.createElement('div'));
  const host = document.body.lastElementChild;
  if (!(host instanceof HTMLDivElement)) { throw new Error('host element missing'); }
  return host;
};

const sseResponse = (frames: Array<string>): Response => {
  const encoder = new TextEncoder();
  const stream = new ReadableStream<Uint8Array>({
    start(controller) {
      for (const frame of frames) { controller.enqueue(encoder.encode(frame)); }
      controller.close();
    },
  });
  return new Response(stream, { status: 200, headers: { 'Content-Type': 'text/event-stream' } });
};

const MODEL = { data: [{ id: 'test-model', backend: 'cpu', ctx_size: 4096, kv_seq_len: 5, vision: false }] };

/** One finished assistant turn, for the `MessageList` state tests. The literal
 *  is what fixes `role` and `phase`; the return type pins both. */
type StubTurn = { id: number; role: 'assistant'; text: string; phase: 'done' };
const stubTurn = (text: string): StubTurn => ({ id: text.length, role: 'assistant', text, phase: 'done' });

/** Mounting the real tree and waiting out the stream throttle costs more than
 *  the 5s default on a loaded machine; a timeout here is not a verdict. */
const MOUNT_TIMEOUT_MS = 30_000;

const stubServer = (): void => {
  // SAFETY: the stub answers only the three routes the UI calls on this path.
  globalThis.fetch = function (input: RequestInfo | URL, init: RequestInit = {}): Promise<Response> {
    const url = input instanceof Request ? input.url : String(input);
    if (url === '/v1/models') { return Promise.resolve(Response.json(MODEL)); }
    if (url === '/v1/conversations') { return Promise.resolve(Response.json([])); }
    if (url === '/v1/chat' && init.method === 'POST') {
      return Promise.resolve(sseResponse([
        'data: {"t":"The answer "}\n\n',
        'data: {"t":"is 4."}\n\n',
        'data: {"done":true,"n":4,"tps":12.5,"ms":320,"pn":8,"pms":40,"ptps":200.0}\n\n',
        'data: [DONE]\n\n',
      ]));
    }
    return Promise.resolve(new Response('not found', { status: 404 }));
  } as typeof fetch;
};

test('a prompt streams into the log and the model badge resolves', async () => {
  document.body.innerHTML = '<div id="root"></div>';
  stubServer();
  await import('./app');
  await tick();

  const log = document.querySelector('#chat');
  expect(log).not.toBeNull();
  expect(document.querySelector('a[href="#msg"]')).not.toBeNull();
  expect(document.body.textContent).toContain('test-model');

  const input = present(document.querySelector<HTMLTextAreaElement>('#msg'), 'composer input');

  /* The framework installs its own value setter on the node, so the native descriptor
     is the only way to write a value the controlled input will observe. */
  // oxlint-disable-next-line typescript-eslint/unbound-method -- `.call` below binds the node, which is the point
  const nativeSetter = present(Object.getOwnPropertyDescriptor(HTMLTextAreaElement.prototype, 'value')?.set, 'textarea value setter');
  // SAFETY: the descriptor is the DOM value setter of a textarea.
  nativeSetter.call(input, 'What is 2+2?');
  input.dispatchEvent(new Event('input', { bubbles: true }));
  await tick();

  const form = document.querySelector<HTMLFormElement>('form');
  expect(form).not.toBeNull();
  form?.dispatchEvent(new Event('submit', { bubbles: true, cancelable: true }));

  // The stream paints on a 60ms throttle, so poll rather than guess a delay.
  expect(await waitFor(() => document.body.textContent.includes('is 4.'))).toBe(true);

  const text = document.body.textContent;
  expect(text).toContain('What is 2+2?');
  expect(text).toContain('The answer ');
  expect(text).toContain('is 4.');
  expect(text).toContain('agave');

  // The thinking placeholder is replaced by the stream, not prepended to it.
  const bodies = [...document.querySelectorAll('.agave-prose')];
  expect(bodies.at(-1)?.textContent).toBe('The answer is 4.');
}, MOUNT_TIMEOUT_MS);

test('a streaming turn replaces the thinking placeholder instead of extending it', async () => {
  /* Imported here, not at the top: react-dom reads the global document when
     it loads, so it has to load after the registrator. */
  const { createRoot } = await import('react-dom/client');
  const { MessageBody } = await import('./chat/components/message');
  const host = mountHost();
  const root = createRoot(host);
  const announced: Array<string> = [];
  const paint = (text: string, phase: Bubble['phase']): void => {
    root.render(<MessageBody text={text} phase={phase} onRendered={function (rendered) { announced.push(rendered); }} />);
  };
  paint('', 'thinking');
  expect(await waitFor(() => host.textContent === '…')).toBe(true);
  paint('The answer', 'streaming');
  expect(await waitFor(() => host.textContent === 'The answer')).toBe(true);
  paint('The answer is 4.', 'streaming');
  expect(await waitFor(() => host.textContent === 'The answer is 4.')).toBe(true);
  // A turn in flight is not a rendered turn, so it announces nothing.
  expect(announced).toEqual([]);
  root.unmount();
  host.remove();
});

test('model text renders as text when the sanitizer has not loaded', () => {
  clearCdn();
  renderMarkdown(markdownTarget, UNSANITIZED_TEXT);
  expect(markdownTarget.querySelector('img')).toBeNull();
  expect(markdownTarget.textContent).toBe(UNSANITIZED_TEXT);
});

/** Whether the conversation-list stub rejects its next call. Module scope, so
 *  the branch is the stub's rather than a test body's. */
const conversationsFetchState = { failing: false };

/** Answers `GET /v1/conversations` and nothing else: it is the single route
 *  `useConversations` calls, and it ignores the input rather than routing on
 *  it, so an unexpected call still reaches the same list. */
const conversationsFetch = function (_input: RequestInfo | URL): Promise<Response> {
  if (conversationsFetchState.failing) { return Promise.reject(new TypeError('Failed to fetch')); }
  return Promise.resolve(Response.json([{ id: 'a', title: 'Chat a', active: true }]));
};

test('a conversation list that fails to refresh keeps the last copy on screen', async () => {
  conversationsFetchState.failing = false;
  const { createRoot } = await import('react-dom/client');
  const { useBubbleLog, useConversations } = await import('./chat/hooks');
  // SAFETY: the stub answers only `GET /v1/conversations`, the one route this hook calls.
  globalThis.fetch = conversationsFetch as typeof fetch;
  const toasts: Array<string> = [];
  let api: { conversations: Array<unknown> | null; loadError: string | null; load: () => Promise<void> } | null = null;
  const host = mountHost();
  const root = createRoot(host);
  const Probe = function Probe(): null {
    /* The real bubble log rather than a stub: `useConversations` forwards it
       to the action callbacks, and this test drives none of them. */
    api = useConversations({
      log: useBubbleLog(),
      /* Nothing below depends on an announcement reaching the reader. */
      announce() { VOID(); },
      pushToast(text: string) { toasts.push(text); },
    });
    return null;
  };
  root.render(<Probe />);
  const live = () => present(api, 'useConversations result');
  expect(await waitFor(() => live().conversations?.length === 1)).toBe(true);

  /* `load` also runs after every turn, so a blip on the refresh must not
     replace a list the reader is already looking at with the retry state. */
  conversationsFetchState.failing = true;
  await live().load();
  expect(live().conversations).toHaveLength(1);
  expect(live().loadError).toBeNull();
  expect(toasts.at(-1)).toContain('Could not refresh the conversation list');
  root.unmount();
  host.remove();
});

test('switching conversations hides the outgoing transcript while it loads', async () => {
  const { createRoot } = await import('react-dom/client');
  const { MessageList } = await import('./chat/components/message-list');
  const host = mountHost();
  const root = createRoot(host);

  /* The outgoing conversation is still in the log when the fetch starts, so
     it stayed readable behind the loader and read as the selected one. */
  root.render(
    <MessageList
      bubbles={[stubTurn('the previous answer')]}
      toasts={[]}
      showStats={false}
      vision={false}
      streaming={false}
      loading
      lastAssistantId={null}
      onRegenerate={VOID}
      onRendered={VOID}
      onRunCommand={VOID}
      onDismissToast={VOID}
    />,
  );
  expect(await waitFor(() => host.textContent.includes('Loading conversation'))).toBe(true);
  /* `MessageBody` paints markdown, and the sanitizer is torn down by an
     earlier test, so the turn's words are not in the DOM. The message group
     is: with the outgoing transcript left on screen the loader would have a
     rendered turn above it. */
  expect(host.querySelectorAll('[role="group"]')).toHaveLength(0);

  /* Once the fetch lands, the transcript takes the column back: both turns
     are rendered and the loader is gone. */
  root.render(
    <MessageList
      bubbles={[stubTurn('the previous answer'), stubTurn('the selected answer')]}
      toasts={[]}
      showStats={false}
      vision={false}
      streaming={false}
      loading={false}
      lastAssistantId={null}
      onRegenerate={VOID}
      onRendered={VOID}
      onRunCommand={VOID}
      onDismissToast={VOID}
    />,
  );
  expect(await waitFor(() => host.querySelectorAll('[role="group"]').length === 2)).toBe(true);
  expect(host.textContent).not.toContain('Loading conversation');
  root.unmount();
  host.remove();
});

test('a link that survives the sanitizer loses its script scheme', () => {
  Object.assign(globalThis, {
    marked: { setOptions () { return undefined; }, parse () { return LINK_PAYLOAD; } },
    DOMPurify: { sanitize (dirty: string) { return dirty; } },
  });
  try {
    renderMarkdown(markdownTarget, LINK_PAYLOAD);
    expect(markdownTarget.querySelector('#bad')?.getAttribute('href')).toBeNull();
    expect(markdownTarget.querySelector('#data')?.getAttribute('href')).toBeNull();
    expect(markdownTarget.querySelector('#obfuscated')?.getAttribute('href')).toBeNull();
    expect(markdownTarget.querySelector('#protocol-relative')?.getAttribute('href')).toBeNull();
    expect(markdownTarget.querySelector('#triple-slash')?.getAttribute('href')).toBeNull();
    expect(markdownTarget.querySelector('#slash-backslash')?.getAttribute('href')).toBeNull();
    expect(markdownTarget.querySelector('#backslashes')?.getAttribute('href')).toBeNull();
    expect(markdownTarget.querySelector('#good')?.getAttribute('target')).toBe('_blank');
    expect(markdownTarget.querySelector('#good')?.getAttribute('rel')).toBe('noopener noreferrer');
  } finally {
    clearCdn();
  }
});

test('a bare image in model output still gets an accessible name', () => {
  Object.assign(globalThis, {
    marked: { setOptions () { return undefined; }, parse () { return '<img src="https://example.com/x.png"><img src="https://example.com/y.png" alt="chart of losses"><img src="data:image/png;base64,iVBORw0KGgo=" alt="attached">'; } },
    DOMPurify: { sanitize (dirty: string) { return dirty; } },
  });
  try {
    renderMarkdown(markdownTarget, 'x');
    const images = markdownTarget.querySelectorAll('img');
    expect(images[0]?.getAttribute('alt')).toBe('Image in response');
    expect(images[1]?.getAttribute('alt')).toBe('chart of losses');
    expect(images[0]?.getAttribute('loading')).toBe('lazy');
    expect(images[0]?.getAttribute('decoding')).toBe('async');
    expect(images[1]?.getAttribute('loading')).toBe('lazy');
    /* Remote srcs stripped: model output must not make the browser fetch
     * attacker-chosen URLs. Inline data images survive. */
    expect(images[0]?.getAttribute('src')).toBeNull();
    expect(images[1]?.getAttribute('src')).toBeNull();
    expect(images[2]?.getAttribute('src')?.startsWith('data:image/png')).toBe(true);
  } finally {
    clearCdn();
  }
});

const COMPOSER_PROPS: ComposerProps = {
  /* The sampling the composer holds until a turn reports otherwise; the tests
     below assert the key's rendering, not a decode, so these are inert. */
  // oxlint-disable-next-line @rikalabs/no-hardcoded-secrets -- a decode bound, not a credential
  sampling: { temperature: 0.7, topP: 0.95, maxTokens: '512', system: '' },
  onSamplingChange(next) { VOID(next); },
  onSubmit(text, image) { VOID(text, image); },
  streaming: false,
  onStop() { VOID(); },
  vision: false,
  pendingImage: null,
  onImageFile(file, label) { VOID(file, label); },
  onRemoveImage() { VOID(); },
  onDropRejected(message) { VOID(message); },
  onClearSystem() { VOID(); },
  tps: null,
  settingsOpen: false,
  onToggleSettings() { VOID(); },
  focusToken: 0,
  draftKey: 'test-chat',
};

test('the send key wears the solid variant the two surfaces share', async () => {
  /* The brand guide (docs/brand/README.md) assigns `solid` to the send key.
     This mounted `primaryOutline` while the WASM shell wore `solid`, so one
     action looked different on two surfaces the guide holds to one product.
     The outline variant stays right for other actions, so what is pinned is
     the send key's own class, not the variant's existence. */
  const { createRoot } = await import('react-dom/client');
  const { Composer } = await import('./chat/components/composer');
  const host = mountHost();
  const root = createRoot(host);
  root.render(<Composer {...COMPOSER_PROPS} />);
  expect(await waitFor(() => host.querySelector('button[aria-label="Send message"]') !== null)).toBe(true);

  const send = present(host.querySelector<HTMLButtonElement>('button[aria-label="Send message"]'), 'send key');
  expect(send.textContent).toBe('Send');
  expect(send.className).toContain('bg-primary');
  expect(send.className).not.toContain('border-primary');
  /* Still a submit inside the composer form, not a click handler, and disabled
     on an empty composer, which is the resting state a reader meets. */
  expect(send.type).toBe('submit');
  expect(send.form).toBe(present(host.querySelector('form'), 'composer form'));
  expect(send.disabled).toBe(true);
  root.unmount();
  host.remove();
});

test('a streaming turn swaps the send key for the stop key', async () => {
  /* The variant change is scoped to the idle key: the control that replaces it
     is the destructive one, and a composer mid-turn must not offer Send. */
  const { createRoot } = await import('react-dom/client');
  const { Composer } = await import('./chat/components/composer');
  const host = mountHost();
  const root = createRoot(host);
  root.render(<Composer {...COMPOSER_PROPS} streaming />);
  expect(await waitFor(() => host.querySelector('button[aria-label="Stop generation"]') !== null)).toBe(true);

  const stop = present(host.querySelector<HTMLButtonElement>('button[aria-label="Stop generation"]'), 'stop key');
  expect(stop.textContent).toBe('Stop');
  expect(stop.className).toContain('bg-destructive');
  expect(host.querySelector('button[aria-label="Send message"]')).toBeNull();
  /* The draft stays editable mid-turn: typing ahead is the next message,
     not lost text. Enter still refuses the send (see the submit guard). */
  const field = present(host.querySelector<HTMLTextAreaElement>('textarea'), 'prompt field');
  expect(field.disabled).toBe(false);
  root.unmount();
  host.remove();
});

test('a file dropped outside the composer is swallowed and says where images go', async () => {
  /* Only the composer form handled the drop, so a file let go over the
     transcript took the browser default and navigated the tab away from
     the conversation. The WASM shell swallows the window drop for the
     same reason and reports the usable target instead. */
  const { createRoot } = await import('react-dom/client');
  const { Composer } = await import('./chat/components/composer');
  const rejected: Array<string> = [];
  const host = mountHost();
  const root = createRoot(host);
  root.render(<Composer {...COMPOSER_PROPS} vision onDropRejected={function (message) { rejected.push(message); }} />);
  expect(await waitFor(() => host.querySelector('textarea') !== null)).toBe(true);
  await tick();

  // SAFETY: the stub carries exactly the dataTransfer shape the window handler reads.
  // oxlint-disable-next-line @rikalabs/no-pass-through-intermediate-vars -- the same event is stubbed, dispatched, then asserted on
  const event = new Event('drop', { bubbles: true, cancelable: true }) as Event & { dataTransfer: { files: Array<File>; types: Array<string> } };
  Object.defineProperty(event, 'dataTransfer', {
    value: { files: [new File(['x'], 'photo.png', { type: 'image/png' })], types: ['Files'] },
  });
  globalThis.dispatchEvent(event);
  expect(event.defaultPrevented).toBe(true);
  expect(rejected).toEqual(['Drop the image on the message box at the bottom of the screen.']);
  root.unmount();
  host.remove();
});

test('a multi-file drop attaches the first image and names the rest as ignored', async () => {
  /* The drop took files[0] and let the others vanish: two photos dropped
     together showed one preview with no sign the second was left behind,
     and a non-image first file refused the whole drop even when a usable
     image rode along. The picker takes the first usable image and names
     every ignored file. Tested as a helper because happy-dom never
     delivers a synthetic drop to the form (the shell tests hit the same
     limit); the form handler is a thin call into this picker. */
  const { pickDroppedImage } = await import('./chat/components/composer');
  const good = new File(['x'], 'photo.png', { type: 'image/png' });
  const other = new File(['y'], 'second.jpg', { type: 'image/jpeg' });
  const textFile = new File(['z'], 'notes.txt', { type: 'text/plain' });
  expect(pickDroppedImage([good, other], true)).toEqual({ file: good, ignored: ['second.jpg'] });
  expect(pickDroppedImage([textFile, good], true)).toEqual({ file: good, ignored: ['notes.txt'] });
  expect(pickDroppedImage([good], true)).toEqual({ file: good, ignored: [] });
  expect(pickDroppedImage([textFile], true)).toEqual({ refused: 'Only images can be attached here. JPEG, PNG, GIF, or WebP.' });
  expect(pickDroppedImage([good], false)).toEqual({ refused: 'This model cannot view images.' });
});

test('a slash command held with an image survives the refused submit', async () => {
  /* The app refuses a slash command that carries an image and toasts to
     remove it or send as a message. The composer cleared the field on
     submit regardless, so obeying the toast left no command to send and
     only the image preview stayed: the refusal read as a no-op. */
  const { createRoot } = await import('react-dom/client');
  const { Composer } = await import('./chat/components/composer');
  const host = mountHost();
  const root = createRoot(host);
  const rejected: Array<string> = [];
  root.render(<Composer {...COMPOSER_PROPS} vision pendingImage="data:image/png;base64,x" onDropRejected={function (message) { rejected.push(message); }} />);
  expect(await waitFor(() => host.querySelector('textarea') !== null)).toBe(true);

  const field = present(host.querySelector<HTMLTextAreaElement>('textarea'), 'prompt field');
  // oxlint-disable-next-line typescript-eslint/unbound-method -- `.call` below binds the node, which is the point
  const nativeSetter = present(Object.getOwnPropertyDescriptor(HTMLTextAreaElement.prototype, 'value')?.set, 'textarea value setter');
  // SAFETY: the descriptor is the DOM value setter of a textarea.
  nativeSetter.call(field, '/clear');
  field.dispatchEvent(new Event('input', { bubbles: true }));
  await tick();

  const form = present(host.querySelector<HTMLFormElement>('form'), 'composer form');
  form.dispatchEvent(new Event('submit', { bubbles: true, cancelable: true }));
  await tick();
  expect(field.value).toBe('/clear');
  expect(host.querySelector('img')).not.toBeNull();
  /* The refusal must reach the reader at submit time, not only if the app
     layer happens to see the same submit: the composer is where the command
     and the image meet, and a silent return reads as a dead Send key. */
  expect(rejected).toEqual(['Slash commands do not send images. Remove the image or send it as a message.']);
  root.unmount();
  host.remove();
});

test('a draft stays with its own conversation when switching chats', async () => {
  /* The composer held one text state across switches, so a half-written
     message for chat A was sitting in the field, ready to send, in chat B. */
  const { createRoot } = await import('react-dom/client');
  const { Composer } = await import('./chat/components/composer');
  const host = mountHost();
  const root = createRoot(host);
  root.render(<Composer {...COMPOSER_PROPS} draftKey="chat-a" />);
  expect(await waitFor(() => host.querySelector('textarea') !== null)).toBe(true);
  await tick();

  const field = present(host.querySelector<HTMLTextAreaElement>('textarea'), 'prompt field');
  // oxlint-disable-next-line typescript-eslint/unbound-method -- `.call` below binds the node, which is the point
  const nativeSetter = present(Object.getOwnPropertyDescriptor(HTMLTextAreaElement.prototype, 'value')?.set, 'textarea value setter');
  // SAFETY: the descriptor is the DOM value setter of a textarea.
  nativeSetter.call(field, 'for chat a');
  field.dispatchEvent(new Event('input', { bubbles: true }));
  await tick();

  root.render(<Composer {...COMPOSER_PROPS} draftKey="chat-b" />);
  expect(await waitFor(() => field.value === '')).toBe(true);

  root.render(<Composer {...COMPOSER_PROPS} draftKey="chat-a" />);
  expect(await waitFor(() => field.value === 'for chat a')).toBe(true);
  root.unmount();
  host.remove();
});

test('a deleted conversation draft does not resurrect on switch', async () => {
  /* The delete handler drops the stored draft, but the composer still holds
     the text live until the list reload switches draftKey; the switch must
     not write it back under the deleted id. */
  const { createRoot } = await import('react-dom/client');
  const { Composer } = await import('./chat/components/composer');
  const host = mountHost();
  const root = createRoot(host);
  root.render(<Composer {...COMPOSER_PROPS} draftKey="chat-a" />);
  expect(await waitFor(() => host.querySelector('textarea') !== null)).toBe(true);
  await tick();

  const field = present(host.querySelector<HTMLTextAreaElement>('textarea'), 'prompt field');
  // oxlint-disable-next-line typescript-eslint/unbound-method -- `.call` below binds the node, which is the point
  const nativeSetter = present(Object.getOwnPropertyDescriptor(HTMLTextAreaElement.prototype, 'value')?.set, 'textarea value setter');
  // SAFETY: the descriptor is the DOM value setter of a textarea.
  nativeSetter.call(field, 'for chat a');
  field.dispatchEvent(new Event('input', { bubbles: true }));
  await tick();
  expect(readDraft('chat-a')).toBe('for chat a');

  clearDraft('chat-a');
  root.render(<Composer {...COMPOSER_PROPS} draftKey="chat-b" />);
  expect(await waitFor(() => field.value === '')).toBe(true);
  expect(readDraft('chat-a')).toBe('');

  root.render(<Composer {...COMPOSER_PROPS} draftKey="chat-a" />);
  expect(await waitFor(() => field.value === '')).toBe(true);
  root.unmount();
  host.remove();
});

test('the slider takes its radius from the pill token, not the framework default', async () => {
  /* `rounded-full` is a Tailwind default, not a token on the radius ramp, so
     editing --radius-pill could not move the track or the thumb. Both are the
     same 999px today, so this asserts the token's name in the class: that is
     what makes the slider follow the ramp if the ramp ever changes. */
  const { createRoot } = await import('react-dom/client');
  const { Slider } = await import('./ui/slider');
  const host = mountHost();
  const root = createRoot(host);
  root.render(<Slider value={1} onValueChange={VOID} />);
  expect(await waitFor(() => host.querySelector('input[type="range"]') !== null)).toBe(true);

  const track = present(host.querySelector<HTMLInputElement>('input[type="range"]'), 'slider');
  const classes = track.className.split(' ');
  expect(classes).toContain('rounded-pill');
  expect(classes).not.toContain('rounded-full');
  /* One arbitrary variant per class, so each thumb pseudo-element carries its
     own `rounded-pill`; both engines are named or one platform loses the ramp.
     The pseudo-elements differ (`-webkit-slider-thumb` and `-moz-range-thumb`),
     so each is looked up by its exact name. */
  expect(classes).toContain('[&::-webkit-slider-thumb]:rounded-pill');
  expect(classes).toContain('[&::-moz-range-thumb]:rounded-pill');
  /* No thumb fell back to the framework default. */
  expect(classes.filter((name) => name.endsWith('thumb]:rounded-full'))).toHaveLength(0);
  root.unmount();
  host.remove();
});

test('the open settings panel carries its own way back', async () => {
  /* The gear key below the panel was the only route back, past three
     sliders and a textarea: a reader who opened the panel had to hunt
     below the thing they were looking at to close it. The panel now
     closes from its own corner, through the same toggle the gear uses,
     so the two routes cannot disagree about state. */
  const { createRoot } = await import('react-dom/client');
  const { Composer } = await import('./chat/components/composer');
  const host = mountHost();
  const root = createRoot(host);
  let toggles = 0;
  root.render(
    <Composer
      {...COMPOSER_PROPS}
      settingsOpen
      onToggleSettings={function () { toggles += 1; }}
    />,
  );
  expect(await waitFor(() => host.querySelector('button[aria-label="Close sampling settings"]') !== null)).toBe(true);
  present(host.querySelector<HTMLButtonElement>('button[aria-label="Close sampling settings"]'), 'settings close key').click();
  expect(toggles).toBe(1);
  root.unmount();
  host.remove();
});

test('opening settings moves focus in, and closing returns it to the gear key', async () => {
  /* The panel renders before the gear in the tab order, so leaving focus on
     the gear made the next Tab skip the panel; closing from the panel's own
     key unmounted the focused control and dropped focus to the body
     (WCAG 2.4.3). Both ends now land on a real stop. */
  /* The app from the first test stays mounted and carries the same ids. The
     focus hook looks its gear up by id, so this composer has to be the only
     one in the document. */
  const app = present(document.querySelector<HTMLElement>('#root'), 'mounted app');
  app.remove();
  const { createRoot } = await import('react-dom/client');
  const { Composer } = await import('./chat/components/composer');
  const host = mountHost();
  const root = createRoot(host);
  root.render(<Composer {...COMPOSER_PROPS} />);
  await tick(2);
  const gear = present(host.querySelector<HTMLButtonElement>('button[aria-label="Open sampling settings"]'), 'settings gear key');
  expect(gear.getAttribute('aria-controls')).toBeNull();
  root.render(<Composer {...COMPOSER_PROPS} settingsOpen />);
  expect(await waitFor(() => host.querySelector('[id="settings-panel"]') !== null)).toBe(true);
  await tick(2);
  const panel = present(host.querySelector<HTMLElement>('[id="settings-panel"]'), 'settings panel');
  expect(panel.contains(document.activeElement)).toBe(true);
  root.render(<Composer {...COMPOSER_PROPS} />);
  await tick(4);
  expect(document.activeElement).toBe(gear);
  root.unmount();
  host.remove();
  document.body.prepend(app);
});

test('Enter in the system prompt starts a new line instead of leaving the field', async () => {
  /* The system prompt is a multiline textarea: Enter blurring out of it read
     as the field rejecting the keystroke, and a two-line prompt could not be
     typed at all. A textarea Enter inserts its newline by default; only a
     form submit has to be stopped. */
  const { createRoot } = await import('react-dom/client');
  const { SettingsPanel } = await import('./chat/components/settings-panel');
  const host = mountHost();
  const root = createRoot(host);
  root.render(
    <SettingsPanel
      // oxlint-disable-next-line @rikalabs/no-hardcoded-secrets -- a decode bound, not a credential
      sampling={{ temperature: 0.7, topP: 0.95, maxTokens: '512', system: '' }}
      onChange={VOID}
      onClearSystem={VOID}
    />,
  );
  await tick(2);
  const field = present(host.querySelector<HTMLTextAreaElement>('textarea'), 'system prompt field');
  field.focus();
  const notPrevented = field.dispatchEvent(new KeyboardEvent('keydown', { key: 'Enter', bubbles: true, cancelable: true }));
  expect(notPrevented).toBe(true);
  expect(document.activeElement).toBe(field);
  root.unmount();
  host.remove();
});

test('a failed prompt restore appends below a draft typed ahead mid-turn', async () => {
  /* The field stays editable while a turn streams, so a reader who starts
     the next prompt mid-turn has words in it when the turn fails. The
     restore used to write only into an empty field, silently dropping the
     failed words in exactly that case; now they land below the newer
     draft on their own line, where the reader can trim the seam and
     resend, and an empty field still takes them as-is. */
  const { createRoot } = await import('react-dom/client');
  const { Composer } = await import('./chat/components/composer');
  const host = mountHost();
  const root = createRoot(host);
  // SAFETY: the composer registers its restore on mount, before any call below.
  const restore = { current: null as ((text: string) => void) | null };
  root.render(
    <Composer
      {...COMPOSER_PROPS}
      onRegisterPromptRestore={function (next) { restore.current = next; }}
    />,
  );
  expect(await waitFor(() => host.querySelector('textarea') !== null)).toBe(true);
  const field = present(host.querySelector<HTMLTextAreaElement>('textarea'), 'prompt field');
  /* The framework installs its own value setter on the node, so the native
     descriptor is the only way to write a value the controlled field
     observes. */
  const type = (value: string): void => {
    // oxlint-disable-next-line typescript-eslint/unbound-method -- `.call` below binds the node, which is the point
    const setter = present(Object.getOwnPropertyDescriptor(HTMLTextAreaElement.prototype, 'value')?.set, 'textarea value setter');
    // SAFETY: the descriptor is this element's own value setter.
    setter.call(field, value);
    field.dispatchEvent(new Event('input', { bubbles: true }));
  };
  const invokeRestore = (text: string): void => {
    present(restore.current, 'registered prompt restore')(text);
  };
  type('the next draft');
  await tick(4);
  invokeRestore('the failed prompt');
  expect(await waitFor(() => field.value === 'the next draft\nthe failed prompt')).toBe(true);
  type('');
  await tick(4);
  invokeRestore('the failed prompt');
  expect(await waitFor(() => field.value === 'the failed prompt')).toBe(true);
  root.unmount();
  host.remove();
});

test('a focus token during a turn lands in the message field, not on the body', async () => {
  /* Regenerate unmounts the key that was pressed, so the hook moves focus to
     the composer (WCAG 2.4.3). The field stays editable mid-turn, so the
     token must land there even while streaming, not drop to <body> and
     restart the tab order from the top. */
  const { createRoot } = await import('react-dom/client');
  const { Composer } = await import('./chat/components/composer');
  const host = mountHost();
  const root = createRoot(host);
  root.render(<Composer {...COMPOSER_PROPS} streaming />);
  expect(await waitFor(() => host.querySelector('textarea') !== null)).toBe(true);
  await tick(2);
  root.render(<Composer {...COMPOSER_PROPS} streaming focusToken={1} />);
  await tick(4);
  const field = present(host.querySelector<HTMLTextAreaElement>('textarea'), 'prompt field');
  expect(field.disabled).toBe(false);
  expect(document.activeElement).toBe(field);
  root.unmount();
  host.remove();
});

test('the model badge names the model in text a reader can hear', async () => {
  /* The badge is a span, whose generic role takes no accessible name, so the
     aria-label it carried was dropped and the badge reached a screen reader
     as a bare model id with nothing saying it was the model (WCAG 4.1.2). The
     name is now real text, and the visible id is hidden so it is not read twice. */
  const { createRoot } = await import('react-dom/client');
  const { AppHeader } = await import('./chat/components/app-header');
  const host = mountHost();
  const root = createRoot(host);
  const base = {
    modelResolved: true,
    ctx: null,
    sidebarOpen: false,
    streaming: false,
    exportEmpty: false,
    clearEmpty: false,
    onOpenSidebar: VOID,
    onRetryModel: VOID,
    onNew: VOID,
    onExport: VOID,
    onClear: VOID,
    onAbout: VOID,
  };
  root.render(<AppHeader {...base} model={{ id: 'test-model.gguf' }} />);
  await tick(2);
  const badge = present(host.querySelector('#model-badge'), 'model badge');
  expect(badge.getAttribute('aria-label')).toBeNull();
  expect([...badge.querySelectorAll('.sr-only')].map((node) => node.textContent)).toContain('Model: test-model.gguf');
  root.unmount();
  host.remove();
});

test('the served stylesheet gives a think block label a fill token, not an edge token', () => {
  /* The summary row painted its hover background with --color-border, which the
     brand guide reserves for control edges. As a fill it put --color-faint text
     at 1.57:1 dark and 1.56:1 light. This reads the stylesheet the server
     embeds and serves, so the assertion is about the rule a reader meets, not
     the source line it came from: editing theme.css without rebuilding fails
     here exactly as `scripts/check-web-artifacts.sh` reports it. */
  const matches = SERVED_STYLESHEET.match(/think-block summary:hover\{[^}]*\}/gu);
  /* Exactly one such rule in the served sheet, or a later one silently wins. */
  expect(matches).toHaveLength(1);
  expect(present(matches, 'think-block hover rule')[0]).toContain('background:var(--color-muted)');
  expect(present(matches, 'think-block hover rule')[0]).not.toContain('--color-border');
});

test('the served sheet insets both surfaces by one gutter token, not two literals', () => {
  /* The header, transcript and composer were `px-6` in the serve UI and
     `px-8` in the shell, so two surfaces meant to read as one product
     indented by different amounts. Both resolve through one token now; a
     literal step back in either sheet fails here. */
  const steps = SERVED_STYLESHEET.match(/\.px-gutter\{padding-inline:var\(--spacing-gutter\)\}/gu);
  expect(steps).toHaveLength(1);
  /* The token ships, or `px-gutter` silently drops the inset. */
  expect(SERVED_STYLESHEET).toContain('--spacing-gutter:24px');
});

test('the empty state sits on the transcript edge instead of centering the mark', () => {
  /* A centered rosette over a centered headline over a centered chip row is
     the shape every generated app opens on. This reads the served rule, so
     editing theme.css without rebuilding fails here the way
     `scripts/check-web-artifacts.sh` reports it. */
  const matches = SERVED_STYLESHEET.match(/\.mark-lg\{[^}]*\}/gu);
  /* Exactly one such rule in the served sheet, or a later one silently wins. */
  expect(matches).toHaveLength(1);
  /* `margin: 0 0 16px`, not `0 auto`: auto is what centers the block. */
  expect(present(matches, 'mark-lg rule')[0]).toContain('margin:0 0 16px');
  expect(present(matches, 'mark-lg rule')[0]).not.toContain('auto');
});

test("a percentage carries the locale's mark, not a pasted one", () => {
  /* German writes the mark tight, French puts a narrow no-break space before
     it, and Arabic-Indic digits carry their own sign: `fmtNum(x * 100) + "%"`
     produced "12,3%" for de-DE and "١٢٫٣%" for ar-EG, both wrong. */
  /* U+00A0, not an ASCII space: CLDR's percent pattern for both locales puts a
     no-break space before the mark, so a pasted "%" lost a separator the
     line wrapping and the screen reader both rely on. */
  expect(fmtPercent(0.123, 1, 'de-DE')).toBe('12,3\u00A0%');
  expect(fmtPercent(0.123, 1, 'fr-FR')).toBe('12,3\u00A0%');
  expect(fmtPercent(0.5, 0, 'en-US')).toBe('50%');
  /* A bidi locale supplies its own percent sign (U+066A) and the isolation
     mark (U+061C) that keeps a trailing Latin sign from being reordered
     around the digits; an appended ASCII "%" had neither. */
  const arabic = fmtPercent(0.5, 0, 'ar-EG');
  expect(arabic).toContain('\u066A');
  expect(arabic).toContain('\u061C');
  expect(arabic).not.toContain('%');
});

test("megabytes keep the locale's unit label and spacing", () => {
  expect(fmtMegabytes(10_485_760, 'de-DE')).toBe('10,5 MB');
  expect(fmtMegabytes(1_572_864, 'en-US')).toBe('1.6 MB');
  expect(fmtMegabytes(1_000_000, 'en-US')).toBe('1.0 MB');
  /* A grouped size beside a hardcoded " MB" read "1,572,864.0 MB". */
  expect(fmtMegabytes(1_572_864, 'en-US')).not.toContain(',');
});

test('the tok/s readout rounds like the rest of the stats', () => {
  expect(fmtNum(1234.56, 1, 'en-US')).toBe('1,234.6');
  expect(fmtNum(12.34, 2, 'de-DE')).toBe('12,34');
});

test('the stats line shows a rate once, not beside a second copy of it', async () => {
  /* `StatsLine` pasted the rate twice over: a bare `fmtNum(tps)` beside the
     `fmtTokensPerSecond(tps)` that already carries the number, reading
     "512 tok @ 42.50 42.50 sec". The unit formatter is the whole readout. */
  const { createRoot } = await import('react-dom/client');
  const { Message } = await import('./chat/components/message');
  const host = mountHost();
  const root = createRoot(host);
  root.render(
    <Message
      bubble={{
        id: 1,
        role: 'assistant',
        text: 'An answer',
        phase: 'done',
        stats: { tokens: 512, tps: 42.5, time: 100, pfTok: 128, pfMs: 50, pfTps: 12.5 },
      }}
      showStats
      canRegenerate={false}
      onRegenerate={VOID}
      onRendered={VOID}
    />,
  );
  await tick(2);
  const text = host.textContent;
  expect(text).toContain('512 tok @ 42.50 sec');
  expect(text).toContain('128 tok @ 12.5 sec');
  expect(text).not.toContain('42.50 42.50');
  expect(text).not.toContain('12.5 12.5');
  root.unmount();
  host.remove();
});

test('the max tokens helper carries the locale grouping, not a bare range', async () => {
  /* The range hint and its error sentence interpolated the raw bounds:
     "1–4096" in every locale, so a German reader got no grouping mark on
     the bound the field rejects against. Both go through `fmtInt`. */
  const { createRoot } = await import('react-dom/client');
  const { SettingsPanel } = await import('./chat/components/settings-panel');
  const host = mountHost();
  const root = createRoot(host);
  root.render(
    <SettingsPanel
      // oxlint-disable-next-line @rikalabs/no-hardcoded-secrets -- a token bound, not a credential
      sampling={{ temperature: 0.7, topP: 0.95, maxTokens: 'not-a-number', system: '' }}
      onChange={VOID}
      onClearSystem={VOID}
    />,
  );
  await tick(2);
  const text = host.textContent;
  /* The bound carries a grouping mark in the runtime locale, comma or
     period; the raw four-digit run beside the en dash is the failure. */
  expect(text).toMatch(/1–4[.,]096/u);
  expect(text).toMatch(/Max tokens must be a whole number from 1 to 4[.,]096\./u);
  root.unmount();
  host.remove();
});

test('the About dialog reports the running configuration, not a feature list', async () => {
  /* Three capability bullets ('runs locally', 'opens models', 'streams
     responses') read the same in every generated app and told a reader
     standing at an OpenAI-compatible endpoint nothing they could not see.
     The context window and the KV cache in use are the facts the dialog
     has and the generic list did not. */
  const { createRoot } = await import('react-dom/client');
  const { AboutDialog } = await import('./chat/components/about-dialog');
  const host = mountHost();
  const root = createRoot(host);
  root.render(
    <AboutDialog
      open
      onOpenChange={VOID}
      modelName="qwen2.5-1.5b-instruct-q4k.gguf"
      backendName="metal"
      ctxSize={32_768}
      kvUsed={4096}
    />,
  );
  /* Radix renders the content through a Portal onto document.body, not into
     the host, so the assertion reads the dialog itself. */
  const dialog = await waitForNode(() => document.querySelector('[role="dialog"]'), 'about dialog');
  expect(dialog.textContent).toContain('metal');
  /* 32768 through fmtCtx is '32K', and 4096 is '4K', in the reader's own
     digit script rather than a hardcoded group separator. */
  expect(dialog.textContent).toContain('32K');
  expect(dialog.textContent).toContain('4K');
  expect(dialog.textContent).not.toContain('Runs locally on CPU or GPU');
  root.unmount();
  host.remove();
});

test('the About dialog says what it does not know rather than showing a bare zero', async () => {
  /* An offline server has no `ctx_size`. Rendering '0' next to Window read
     as a real, wrong number, so the row names the missing value instead. */
  const { createRoot } = await import('react-dom/client');
  const { AboutDialog } = await import('./chat/components/about-dialog');
  const host = mountHost();
  const root = createRoot(host);
  root.render(<AboutDialog open onOpenChange={VOID} modelName="" backendName="" ctxSize={0} kvUsed={0} />);
  const dialog = await waitForNode(() => document.querySelector('[role="dialog"]'), 'about dialog');
  expect(dialog.textContent).toContain('unknown');
  expect(dialog.textContent).toContain('n/a');
  root.unmount();
  host.remove();
});

test('the served sheet stills every element under reduced motion, not only its pseudos', () => {
  /* The reduce block listed only pseudo elements, so the pulse-soft dot's
     own animation ran at full speed for a reader who had asked for
     stillness (WCAG 2.3.3 / 2.2.2). This reads the served sheet: editing
     theme.css without rebuilding fails here as the freshness check reports. */
  const block = /@media \(prefers-reduced-motion:reduce\)\{[^@]*?agave-reveal\{transition:none\}\}/u.exec(SERVED_STYLESHEET);
  expect(block).not.toBeNull();
  expect(present(block, 'reduced motion block')[0]).toContain('{*,:before,:after{');
  expect(present(block, 'reduced motion block')[0]).toContain('animation-duration:.01ms');
});

test('the served sheet rings the think-block summary on keyboard focus', () => {
  /* Summary is a keyboard control but matched none of the base focus
     selectors, so it took the browser default instead of the one ring every
     other control wears (WCAG 2.4.7). */
  /* One author-color ring plus its forced-colors counterpart, which drops
     author color for the system Highlight (WCAG 2.4.7 in forced-colors mode). */
  const matches = SERVED_STYLESHEET.match(/think-block summary:focus-visible\{[^}]*\}/gu);
  expect(matches).toHaveLength(2);
  expect(present(matches, 'think-block focus rule')[0]).toContain('outline:2px solid var(--color-primary)');
  expect(present(matches, 'think-block focus rule')[1]?.toLowerCase()).toContain('highlight');
});

test('the conversation list is a keyboard stop with a name and an inset ring', async () => {
  /* The list scrolled past its box on a short viewport with no keyboard
     route to the rows below the fold (WCAG 2.1.1), and the base focus ring
     draws outside the box where the column clips it (WCAG 2.4.7). */
  const { Sidebar } = await import('./chat/components/sidebar');
  const host = mountHost();
  const { createRoot } = await import('react-dom/client');
  const root = createRoot(host);
  root.render(<Sidebar conversations={[]} loadError={null} streaming={false} onSelect={VOID} onNew={VOID} onRetryLoad={VOID} onDelete={function () { return true; }} />);
  await tick(2);
  const list = present(host.querySelector<HTMLDivElement>('[role="region"]'), 'conversation list region');
  expect(list.getAttribute('aria-label')).toBe('Conversation list');
  expect(list.tabIndex).toBe(0);
  expect(list.getAttribute('aria-describedby')).toBe('sidebar-scroll-hint');
  expect(present(host.querySelector('#sidebar-scroll-hint'), 'scroll hint').textContent).toContain('Scrollable');
  root.unmount();
  host.remove();
  /* The inset ring plus its forced-colors counterpart (see the think-block
     test above): the author ring draws inside the clipped column, the forced
     one keeps the inset offset with the system Highlight color. */
  const ring = SERVED_STYLESHEET.match(/\.agave-scroll:focus-visible\{[^}]*\}/gu);
  expect(ring).toHaveLength(2);
  expect(present(ring, 'scroll region focus rule')[0]).toContain('outline-offset:-2px');
  expect(present(ring, 'scroll region focus rule')[1]?.toLowerCase()).toContain('highlight');
});

test('the skip link target is focusable, so activating it lands focus on the field', () => {
  /* An anchor to a non-focusable id moved the viewport but left focus on
     the link, so the next Tab press re-entered the header chrome the link
     exists to skip (WCAG 2.4.1). tabIndex -1 on the field makes the
     fragment activation move focus itself. The full-app mount above leaves
     its tree in the document, so the target it built is the one asserted. */
  const skip = present(document.querySelector<HTMLAnchorElement>('a[href="#msg"]'), 'skip link');
  const input = present(document.querySelector<HTMLTextAreaElement>('#msg'), 'composer input');
  expect(skip.getAttribute('href')).toBe('#msg');
  /* TabIndex 0, not -1: the field is a normal tab stop (WCAG 2.1.1), and the
     skip still works because browsers move focus to a focusable fragment
     target on activation (WCAG 2.4.3). */
  expect(input.tabIndex).toBe(0);
});

test('a code block is a scroll stop without an ignored accessible name', () => {
  /* A pre element has no naming role, so the aria-label it carried was
     dropped and the stop announced as bare "code" (WCAG 4.1.2). The stop
     stays; the name goes. */
  Object.assign(globalThis, {
    marked: { setOptions () { return undefined; }, parse () { return '<pre><code class="language-zig">fn main() {}</code></pre>'; } },
    DOMPurify: { sanitize (dirty: string) { return dirty; } },
  });
  try {
    renderMarkdown(markdownTarget, 'x');
    const pre = present(markdownTarget.querySelector('pre'), 'code block');
    expect(pre.getAttribute('tabindex')).toBe('0');
    expect(pre.getAttribute('aria-label')).toBeNull();
  } finally {
    clearCdn();
  }
});

test('a chain-of-thought body is a named keyboard scroll stop', () => {
  /* The thought body scrolls past its 400px box; without a tab stop the
     overflow was unreachable by keyboard (WCAG 2.1.1). It takes the same
     stop the table wrapper and code block take, named for its block. The
     think markup is produced by expandThinkBlocks before marked runs, so
     the fixture is its output verbatim. */
  Object.assign(globalThis, {
    marked: { setOptions () { return undefined; }, parse () { return '<details class="think-block"><summary>Chain of thought 1</summary><div class="think-content agave-scroll" tabindex="0" aria-label="Chain of thought 1, scrollable">thought</div></details>'; } },
    DOMPurify: { sanitize (dirty: string) { return dirty; } },
  });
  try {
    renderMarkdown(markdownTarget, 'x');
    const body = present(markdownTarget.querySelector('.think-content'), 'thought body');
    expect(body.getAttribute('tabindex')).toBe('0');
    expect(body.getAttribute('aria-label')).toBe('Chain of thought 1, scrollable');
    expect(body.textContent).toBe('thought');
  } finally {
    clearCdn();
  }
});

test('a table wrapper is a named scroll stop, not a landmark', () => {
  /* The region role made every table a landmark a reader navigates by, and
     tables already carry their own semantics (WCAG 4.1.2). The numbered
     label still names the stop for a keyboard reader landing on it. */
  Object.assign(globalThis, {
    marked: { setOptions () { return undefined; }, parse () { return '<table><tr><th>h</th></tr><tr><td>v</td></tr></table>'; } },
    DOMPurify: { sanitize (dirty: string) { return dirty; } },
  });
  try {
    renderMarkdown(markdownTarget, 'x');
    const wrap = present(markdownTarget.querySelector('.table-wrap'), 'table wrap');
    expect(wrap.getAttribute('tabindex')).toBe('0');
    expect(wrap.getAttribute('role')).toBeNull();
    expect(wrap.getAttribute('aria-label')).toBe('Data table 1, scrollable');
    expect(markdownTarget.querySelector('th')?.getAttribute('scope')).toBe('col');
  } finally {
    clearCdn();
  }
});

test('the /help hint keeps its visible words in its accessible name', async () => {
  /* The accessible name dropped the visible words, so voice control could
     not say what it sees (WCAG 2.5.3). The name now starts with them. */
  const { MessageList } = await import('./chat/components/message-list');
  const host = mountHost();
  const { createRoot } = await import('react-dom/client');
  const root = createRoot(host);
  root.render(
    <MessageList
      bubbles={[]}
      toasts={[]}
      showStats={false}
      vision={false}
      streaming={false}
      loading={false}
      lastAssistantId={null}
      onRegenerate={VOID}
      onRendered={VOID}
      onRunCommand={VOID}
      onDismissToast={VOID}
    />,
  );
  await tick(2);
  const key = present(host.querySelector<HTMLButtonElement>('button[aria-label]'), 'help hint key');
  expect(key.textContent).toContain('/help for commands');
  expect(key.getAttribute('aria-label')).toContain('/help for commands');
  root.unmount();
  host.remove();
});

/** Props for the MessageList toast tests below. */
const TOAST_PROPS = {
  bubbles: [],
  showStats: false,
  vision: false,
  streaming: false,
  loading: false,
  lastAssistantId: null,
  onRegenerate: VOID,
  onRendered: VOID,
  onRunCommand: VOID,
  onDismissToast: VOID,
};

test('a toast reaches a screen reader through a region that was already on the page', async () => {
  /* A live region added to the DOM together with the text it carries is the
     one case assistive tech reliably does not announce, so every toast and
     error notice reached a screen reader as silence. The overlay holding the
     toasts stays mounted and holds the live semantics itself; each toast is an
     addition to it. */
  const { createRoot } = await import('react-dom/client');
  const { MessageList } = await import('./chat/components/message-list');
  const host = mountHost();
  const root = createRoot(host);
  root.render(<MessageList {...TOAST_PROPS} toasts={[]} />);
  await tick(2);
  const region = present(host.querySelector('[role="status"]'), 'toast live region');
  expect(region.getAttribute('aria-live')).toBe('polite');
  expect(region.textContent).toBe('');

  root.render(<MessageList {...TOAST_PROPS} toasts={[{ id: 1, text: 'Could not clear on the server.', level: 'error' }]} />);
  expect(await waitFor(() => region.textContent.includes('Could not clear'))).toBe(true);
  /* One region, and not a second live role per toast. */
  expect(host.querySelectorAll('[role="status"]')).toHaveLength(1);
  expect(host.querySelectorAll('[role="alert"]')).toHaveLength(0);
  root.unmount();
  host.remove();
});

test('the confirm bar keep key is named for what it says (SC 2.5.3)', async () => {
  /* The key read "Keep" but its name said "Cancel", so voice control could
     not name what it sees (WCAG 2.5.3): "click Cancel" found no such key.
     The name now starts with the visible word, as every other key in this
     shell already does. */
  const { createRoot } = await import('react-dom/client');
  const { MessageList } = await import('./chat/components/message-list');
  const host = mountHost();
  const root = createRoot(host);
  root.render(<MessageList {...TOAST_PROPS} toasts={[]} pendingConfirm={{ kind: 'clear' }} />);
  await tick(2);
  const keep = present(host.querySelector<HTMLButtonElement>('button[aria-label="Keep"]'), 'keep key');
  expect(keep.textContent).toContain('Keep');
  const confirm = present(host.querySelector<HTMLButtonElement>('button[aria-label="Clear it. Confirm clear conversation"]'), 'confirm key');
  expect(confirm.textContent).toContain('Clear it');
  root.unmount();
  host.remove();
});

test('an error toast does not auto-dismiss away from a reader still reaching for it (SC 2.2.1)', async () => {
  const { createRoot } = await import('react-dom/client');
  const { MessageList } = await import('./chat/components/message-list');
  const host = mountHost();
  const root = createRoot(host);
  let dismissed = 0;
  const onDismissToast = () => { dismissed += 1; };
  root.render(<MessageList {...TOAST_PROPS} onDismissToast={onDismissToast} toasts={[{ id: 7, text: 'Could not reach the server.', level: 'error' }]} />);
  await tick(2);
  const dismiss = present(host.querySelector<HTMLButtonElement>('button[aria-label="Dismiss notification: Could not reach the server."]'), 'dismiss key');
  await tick(3);
  expect(dismissed).toBe(0);
  expect(host.contains(dismiss)).toBe(true);
  dismiss.click();
  expect(dismissed).toBe(1);
  root.unmount();
  host.remove();
});

test('the thinking glyph names the state it shows (SC 4.1.3)', async () => {
  const { createRoot } = await import('react-dom/client');
  const { Message } = await import('./chat/components/message');
  const host = mountHost();
  const root = createRoot(host);
  const base: Bubble = { id: 3, role: 'assistant', text: '', phase: 'thinking' };
  root.render(<Message bubble={{ ...base, phase: 'thinking' }} showStats={false} canRegenerate={false} onRegenerate={VOID} onRendered={VOID} />);
  await tick(2);
  const thinking = present(host.querySelector('.agave-prose'), 'message body');
  expect(thinking.getAttribute('aria-label')).toBe('Thinking');
  expect(thinking.getAttribute('aria-busy')).toBe('true');
  root.render(<Message bubble={{ ...base, phase: 'streaming', text: 'Hello' }} showStats={false} canRegenerate={false} onRegenerate={VOID} onRendered={VOID} />);
  await tick(2);
  expect(thinking.getAttribute('aria-label')).toBeNull();
  root.unmount();
  host.remove();
});

test('the copy key names the outcome it just reported', async () => {
  /* The visible label swapped to "Copied" or "Failed" while the accessible
     name stayed "Copy response", so a screen-reader user pressing the key
     heard no result at all (SC 4.1.3). */
  const { createRoot } = await import('react-dom/client');
  const { Message } = await import('./chat/components/message');
  const host = mountHost();
  const root = createRoot(host);
  root.render(
    <Message
      bubble={{ id: 1, role: 'assistant', text: 'An answer', phase: 'done' }}
      showStats={false}
      canRegenerate={false}
      onRegenerate={VOID}
      onRendered={VOID}
    />,
  );
  await tick(2);
  const copy = present(host.querySelector<HTMLButtonElement>('button[aria-label]'), 'copy key');
  expect(copy.getAttribute('aria-label')).toBe('Copy response');

  /* The stub stands in for the clipboard write the key awaits; the assertion
     is about the accessible name the key takes from the result. */
  Object.defineProperty(navigator, 'clipboard', { value: { writeText: () => Promise.resolve() }, configurable: true });
  copy.click();
  expect(await waitFor(() => copy.getAttribute('aria-label') === 'Copy response: Copied')).toBe(true);
  root.unmount();
  host.remove();
});

test('the export key names the dead end', async () => {
  const { createRoot } = await import('react-dom/client');
  const { AppHeader } = await import('./chat/components/app-header');
  const host = mountHost();
  const root = createRoot(host);
  const base = {
    model: null,
    modelResolved: false,
    ctx: null,
    sidebarOpen: false,
    streaming: false,
    onOpenSidebar: VOID,
    onRetryModel: VOID,
    onNew: VOID,
    onExport: VOID,
    onClear: VOID,
    onAbout: VOID,
  };
  root.render(<AppHeader {...base} exportEmpty clearEmpty={false} />);
  await tick(2);
  const key = present(host.querySelector<HTMLButtonElement>('button[aria-label*="Export"]'), 'export key');
  expect(key.disabled).toBe(true);
  expect(key.getAttribute('title')).toBe('Nothing to export yet');
  expect(key.getAttribute('aria-label')).toContain('Nothing to export yet');
  root.render(<AppHeader {...base} exportEmpty={false} clearEmpty={false} />);
  await tick(2);
  expect(key.disabled).toBe(false);
  expect(key.getAttribute('title')).toBe('Export conversation');
  expect(key.getAttribute('aria-label')).toBe('Export conversation');
  root.unmount();
  host.remove();
});

test('the clear key names the dead end an empty log makes of it', async () => {
  /* Clear on an empty log is a no-op behind a confirm dialog: the click
     asks about nothing. Like the export key beside it, the key is
     disabled and says so instead of spending a dialog on it. */
  const { createRoot } = await import('react-dom/client');
  const { AppHeader } = await import('./chat/components/app-header');
  const host = mountHost();
  const root = createRoot(host);
  const base = {
    model: null,
    modelResolved: false,
    ctx: null,
    sidebarOpen: false,
    streaming: false,
    onOpenSidebar: VOID,
    onRetryModel: VOID,
    onNew: VOID,
    onExport: VOID,
    onClear: VOID,
    onAbout: VOID,
  };
  root.render(<AppHeader {...base} exportEmpty={false} clearEmpty />);
  await tick(2);
  const key = present(host.querySelector<HTMLButtonElement>('button[aria-label*="Clear"]'), 'clear key');
  expect(key.disabled).toBe(true);
  expect(key.getAttribute('title')).toBe('Nothing to clear');
  expect(key.getAttribute('aria-label')).toContain('Nothing to clear');
  root.render(<AppHeader {...base} exportEmpty={false} clearEmpty={false} />);
  await tick(2);
  expect(key.disabled).toBe(false);
  expect(key.getAttribute('title')).toBe('Clear conversation');
  root.unmount();
  host.remove();
});

test('the header keys keep their visible words in their accessible names', async () => {
  /* Voice control can only name what it sees (WCAG 2.5.3): the offline key
     said "click to retry" but its name said "Activate to retry connection",
     and the About key's visible word was "Info" under the name "About
     Agave". Both names now start with the visible words. */
  const { createRoot } = await import('react-dom/client');
  const { AppHeader } = await import('./chat/components/app-header');
  const host = mountHost();
  const root = createRoot(host);
  root.render(
    <AppHeader
      model={null}
      modelResolved={false}
      ctx={null}
      sidebarOpen={false}
      streaming={false}
      exportEmpty={false}
      clearEmpty={false}
      onOpenSidebar={VOID}
      onRetryModel={VOID}
      onNew={VOID}
      onExport={VOID}
      onClear={VOID}
      onAbout={VOID}
    />,
  );
  await tick(2);
  const offline = present(host.querySelector<HTMLButtonElement>('button[aria-label*="Offline"]'), 'offline key');
  expect(offline.getAttribute('aria-label')).toBe('offline - retry: Offline. Retry connection');
  expect(offline.textContent).toContain('Offline, retry');
  const about = present(host.querySelector<HTMLButtonElement>('[id="about-toggle"]'), 'about key');
  expect(about.getAttribute('aria-label')).toBe('Info: About Agave');
  expect(about.getAttribute('title')).toBe('About Agave');
  root.unmount();
  host.remove();
});

test('a failed offline retry says it is still offline instead of changing nothing', async () => {
  /* The badge read the same before and after a failed retry (unresolved
     to unresolved), so the click looked like a no-op and the reader had no
     signal to check the server. The retry now toasts the outcome. */
  const { createRoot } = await import('react-dom/client');
  const { useModelInfo } = await import('./chat/hooks');
  const host = mountHost();
  const root = createRoot(host);
  const toasts: Array<string> = [];
  // SAFETY: the stub rejects every route, which is all this hook calls.
  globalThis.fetch = function (_input: RequestInfo | URL, _init?: RequestInit): Promise<Response> {
    void _input;
    void _init;
    return Promise.reject(new Error('offline'));
  } as typeof fetch;
  // SAFETY: the Probe below assigns the hook retry callback on every render.
  const apiRef = { current: null as { retry: () => void } | null };
  const Probe = function Probe(): null {
    const model = useModelInfo((text: string) => { toasts.push(text); });
    apiRef.current = { retry: model.retry };
    return null;
  };
  root.render(<Probe />);
  await tick(4);
  toasts.length = 0;
  apiRef.current?.retry();
  expect(await waitFor(() => toasts.length === 1)).toBe(true);
  expect(toasts[0]).toContain('Still offline');
  root.unmount();
  host.remove();
});

test('clearing an empty log asks for no confirmation and clears nothing', async () => {
  const { createRoot } = await import('react-dom/client');
  const { useBubbleLog, useConversations } = await import('./chat/hooks');
  const host = mountHost();
  const root = createRoot(host);
  let calls = 0;
  let announced = 0;
  const toasts: Array<string> = [];
  globalThis.confirm = function () { calls += 1; return true; };
  // SAFETY: the stub answers only the one route this hook calls.
  globalThis.fetch = conversationsFetch as typeof fetch;
  // SAFETY: The ref object is written only by the Probe below, which assigns the hook's clearAll to it on every render, so it holds that function after the first mount.
  const apiRef = { current: null as { clearAll: () => boolean } | null };
  const Probe = function Probe(): null {
    const conv = useConversations({ log: useBubbleLog(), announce () { announced += 1; }, pushToast(text: string) { toasts.push(text); } });
    apiRef.current = { clearAll: conv.clearAll };
    return null;
  };
  root.render(<Probe />);
  await tick(4);
  /* Declining nothing must run nothing, and the caller staging bubbles
     before asking (the `/clear` command) reads exactly this: `clearAll`
     (the executed clear) returns false on an empty log, and `requestClear`
     arms no question. The command itself is still feedback: typing /clear
     with nothing to clear used to land silently on an empty transcript. */
  expect(apiRef.current?.clearAll()).toBe(false);
  expect(calls).toBe(0);
  expect(announced).toBe(0);
  expect(toasts).toEqual(['Nothing to clear.']);
  root.unmount();
  host.remove();
});

/** Answers `POST /v1/chat` (the clear route) the way the server does, and
 *  counts how often it saw one. */
let clearPosts = 0;
// SAFETY: the stub answers only the routes this hook calls.
const clearFetch = function (input: RequestInfo | URL): Promise<Response> {
  const url = input instanceof Request ? input.url : String(input);
  if (url === '/v1/chat') { clearPosts += 1; return Promise.resolve(new Response('ok')); }
  return conversationsFetch(input);
} as typeof fetch;

test('a declined clear leaves the log standing and posts nothing', async () => {
  /* The `/clear` command stages its own bubble before `runSlash` asks, so
     the refusal had to reach the caller: with no signal back the declined
     command stayed in the transcript as if it had run, and the only way
     back was to delete the conversation. The question is now in-page:
     `requestClear` only arms it, `cancelPending` stands it down, and only
     `confirmPending` posts. A native dialog is never asked for. */
  const { createRoot } = await import('react-dom/client');
  const { useBubbleLog, useConversations } = await import('./chat/hooks');
  const host = mountHost();
  const root = createRoot(host);
  clearPosts = 0;
  let nativeAsked = 0;
  globalThis.confirm = function () { nativeAsked += 1; return true; };
  // SAFETY: the stub answers only the routes this hook calls.
  globalThis.fetch = clearFetch;
  // SAFETY: The ref object is written only by the Probe below, which assigns the hook's log and confirm controls to it on every render, so they hold the current values after the first mount.
  const apiRef = { current: null as { log: ReturnType<typeof useBubbleLog>; pendingConfirm: ReturnType<typeof useConversations>['pendingConfirm']; requestClear: ReturnType<typeof useConversations>['requestClear']; confirmPending: ReturnType<typeof useConversations>['confirmPending']; cancelPending: ReturnType<typeof useConversations>['cancelPending'] } | null };
  const Probe = function Probe(): null {
    const log = useBubbleLog();
    const conv = useConversations({ log, announce: VOID, pushToast: VOID });
    apiRef.current = { log, pendingConfirm: conv.pendingConfirm, requestClear: conv.requestClear, confirmPending: conv.confirmPending, cancelPending: conv.cancelPending };
    return null;
  };
  root.render(<Probe />);
  await tick(4);
  const live = () => present(apiRef.current, 'conversations probe');
  live().log.append(live().log.allocate({ role: 'assistant', text: 'kept', phase: 'done' }));
  live().log.append(live().log.allocate({ role: 'user', text: '/clear', phase: 'done' }));
  await tick(4);
  expect(live().log.bubbles).toHaveLength(2);

  /* Arming posts nothing and leaves the staged command bubble standing
     while the question is pending. */
  expect(live().requestClear(true)).toBe(true);
  await tick(4);
  expect(live().pendingConfirm).toEqual({ kind: 'clear', fromSlash: true });
  expect(live().log.bubbles).toHaveLength(2);
  expect(clearPosts).toBe(0);
  expect(nativeAsked).toBe(0);

  /* Declining drops only the staged "/clear" bubble: the turns it was
     typed after keep standing, exactly as the reader left them. */
  live().cancelPending();
  await tick(4);
  expect(live().pendingConfirm).toBeNull();
  expect(live().log.bubbles.map((bubble) => bubble.text)).toEqual(['kept']);
  expect(clearPosts).toBe(0);

  /* Confirming runs the clear the question named. */
  expect(live().requestClear()).toBe(true);
  await tick(4);
  expect(live().confirmPending()).toBe(true);
  expect(await waitFor(() => clearPosts === 1)).toBe(true);
  await tick(4);
  expect(live().pendingConfirm).toBeNull();
  expect(live().log.bubbles).toHaveLength(0);
  expect(nativeAsked).toBe(0);
  root.unmount();
  host.remove();
});

test('an image staged for one chat does not follow the reader into the next', async () => {
  /* The draft text already switches with the conversation; the attachment
     did not, so a photo staged in chat A was sitting attached in chat B,
     one Enter away from sending into the wrong thread. */
  const { createRoot } = await import('react-dom/client');
  const { useImageAttachment } = await import('./chat/hooks');
  const host = mountHost();
  const root = createRoot(host);
  let announcedDeletes = 0;
  // SAFETY: The ref object is written only by the Probe below, which assigns the hook to it on every render, so it holds the current values after the first mount.
  const apiRef = { current: null as { pending: string | null; attach: (file: File, label: string) => void } | null };
  const Probe = function Probe({ keyName }: { keyName: string }): null {
    const image = useImageAttachment({
      vision: true,
      visionKnown: true,
      announce (text) { if (text === 'Image removed') { announcedDeletes += 1; } }, // oxlint-disable-line vitest/no-conditional-in-test -- counting only the removal announce is the assertion
      pushToast: VOID,
      draftKey: keyName,
    });
    apiRef.current = { pending: image.pending, attach: image.attach };
    return null;
  };
  root.render(<Probe keyName="chat-a" />);
  await tick(4);
  present(apiRef.current, 'image probe').attach(new File(['x'], 'photo.png', { type: 'image/png' }), 'attached');
  expect(await waitFor(() => present(apiRef.current, 'image probe').pending !== null)).toBe(true);

  root.render(<Probe keyName="chat-b" />);
  expect(await waitFor(() => present(apiRef.current, 'image probe').pending === null)).toBe(true);
  expect(announcedDeletes).toBe(1);
  root.unmount();
  host.remove();
});

/** State for the create-retry stub below: the keys the create route saw,
 *  how many of them to fail first, and how many Retry actions fired. */
// SAFETY: the empty array needs its element type stated; the other fields infer from their literals.
const createRetryState = { keys: [] as Array<string | null>, failuresLeft: 1, retriesSeen: 0 };

/* The stub answers only the conversation routes the hook calls. It fails
   the first create, then answers it, so the retry's key can be compared
   against the first attempt's. */
// SAFETY: the stub answers only the conversation routes this hook calls.
const createRetryFetch = function (input: RequestInfo | URL, init: RequestInit = {}): Promise<Response> {
  const url = input instanceof Request ? input.url : String(input);
  if (url === '/v1/conversations' && init.method === 'POST') {
    createRetryState.keys.push(new Headers(init.headers ?? {}).get('X-Request-Id'));
    if (createRetryState.failuresLeft > 0) {
      createRetryState.failuresLeft -= 1;
      return Promise.reject(new TypeError('Failed to fetch'));
    }
    return Promise.resolve(Response.json({ ok: true, id: 9 }));
  }
  return conversationsFetch(input);
} as typeof fetch;

/** Fires the Retry action a failed action's toast carries, when it has one. */
const createRetryPushToast = (_text: string, _level?: string, retry?: () => void): void => {
  if (retry !== undefined) { createRetryState.retriesSeen += 1; retry(); }
};

test('a failed create retries under its first idempotency key', async () => {
  const { createRoot } = await import('react-dom/client');
  const { useBubbleLog, useConversations } = await import('./chat/hooks');
  const host = mountHost();
  const root = createRoot(host);
  createRetryState.keys = [];
  createRetryState.failuresLeft = 1;
  createRetryState.retriesSeen = 0;
  globalThis.fetch = createRetryFetch;
  // SAFETY: The ref object is written only by the Probe below, which assigns the hook's startNew to it on every render, so it holds that function after the first mount.
  const apiRef = { current: null as { startNew: () => void } | null };
  const Probe = function Probe(): null {
    const conv = useConversations({
      log: useBubbleLog(),
      announce: VOID,
      pushToast: createRetryPushToast,
    });
    apiRef.current = { startNew: conv.startNew };
    return null;
  };
  root.render(<Probe />);
  await tick(4);
  apiRef.current?.startNew();
  expect(await waitFor(() => createRetryState.keys.length === 2)).toBe(true);
  expect(createRetryState.retriesSeen).toBe(1);
  expect(createRetryState.keys[0]).not.toBeNull();
  expect(createRetryState.keys[1]).toBe(createRetryState.keys[0]);
  root.unmount();
  host.remove();
});

test('a slash reply is not the regenerate target, and its drop keeps the real answer', async () => {
  /* Slash output is client-only: it never reached the server log. Offering
     Regenerate on it posted to a route that pops the last stored assistant
     turn, deleting the real answer above it and leaving the slash reply
     standing as if it were the model output. The log now marks such replies
     local, lastAssistantId skips them, and dropLastAssistant removes the
     stored turn they were mistaken for. */
  const { createRoot } = await import('react-dom/client');
  const { useBubbleLog } = await import('./chat/hooks');
  const host = mountHost();
  const root = createRoot(host);
  // SAFETY: the ref object is written only by the Probe below, which assigns the hook's log on every render, so it holds that log after the first mount.
  const apiRef = { current: null as ReturnType<typeof useBubbleLog> | null };
  const Probe = function Probe(): null {
    apiRef.current = useBubbleLog();
    return null;
  };
  root.render(<Probe />);
  expect(await waitFor(() => apiRef.current !== null)).toBe(true);
  const live = () => present(apiRef.current, 'bubble log');

  live().append(live().allocate({ role: 'user', text: 'hello', phase: 'done' }));
  live().append(live().allocate({ role: 'assistant', text: 'the real answer', phase: 'done' }));
  live().append(live().allocate({ role: 'user', text: '/help', phase: 'done' }));
  live().append(live().allocate({ role: 'assistant', text: 'Commands: ...', phase: 'done', local: true }));
  expect(await waitFor(() => live().lastAssistantId !== null)).toBe(true);

  const realAnswer = present(live().bubbles.find((bubble) => bubble.text === 'the real answer'), 'real answer bubble');
  expect(live().lastAssistantId).toBe(realAnswer.id);

  live().dropLastAssistant();
  expect(await waitFor(() => live().bubbles.every((bubble) => bubble.text !== 'the real answer'))).toBe(true);
  expect(live().bubbles.some((bubble) => bubble.local === true)).toBe(true);
  root.unmount();
  host.remove();
});
