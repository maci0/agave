/* global AgaveEngine */

/**
 * Standalone WASM chat shell. Preact tree mounted by `web/index.html` after
 * `agave.js` has put `AgaveEngine` on `globalThis`.
 * Distinct from `src/web/` (HTTP --serve chat UI).
 *
 * Shares the agave theme (src/web/ui/theme.css) and the shadcn primitives with
 * the server UI, so both chat surfaces read as one product.
 */

import { useCallback, useEffect, useRef, useState, type RefObject } from 'react';
import { createRoot } from 'react-dom/client';
import { Button } from '../src/web/ui/button';
import { EmptyState } from '../src/web/ui/empty-state';
import { HintChip } from '../src/web/ui/hint-chip';
import { Input } from '../src/web/ui/input';
import { JumpToLatestIcon, Mark } from '../src/web/ui/icons';
import { SkipLink } from '../src/web/ui/skip-link';
import { cn } from '../src/web/ui/cn';
import { friendlyGenerateError } from './load-errors';
import { pickModelFile, useModelLoader, type ModelLoader } from './use-model-loader';
import { fmtBytes, writingDirection } from '../src/web/chat/format';

const MAX_TOKENS = 200;
const ANNOUNCE_DELAY_MS = 100;
/** The engine's prompt cap, in UTF-8 bytes (`max_prompt_bytes` in
 *  `web/agave.ts`). Named here because the composer is where the reader meets
 *  it: a prompt past the cap is refused before it is sent, so the refusal
 *  carries the number instead of a raw SDK message. */
const MAX_PROMPT_BYTES = 256 * 1024;
/** Autosize ceiling for the prompt field, matching the serve composer's
 *  `COMPOSER_MAX_HEIGHT_PX`: past it the field scrolls instead of
 *  pushing the transcript off the screen. */
const PROMPT_MAX_HEIGHT_PX = 200;
/** The one control the collapsed model bar keeps, and where focus lands when
 *  the panel that had focus collapses. */
const CHANGE_MODEL_ID = 'change-model';

/* There is no `assistant` role: the wasm32 forward pass is blocked (see the
   note in src/wasm_entry.zig), so `generate()` resolves with the engine's
   tokenization report, not model output. Everything the engine says is
   labelled `engine`, which keeps a report from reading as a reply and makes a
   regression to an `assistant` bubble a type error. */
type Role = 'user' | 'engine' | 'error';

type Message = {
  id: number;
  role: Role;
  text: string;
};

const ROLE_LABELS = { user: 'You', engine: 'Engine', error: 'Error' } as const;

const BUBBLE = {
  user: 'w-auto max-w-4/5 rounded-ee-xs border-transparent bg-primary/10',
  engine: 'border-divider bg-card text-sm text-muted-foreground',
  error: 'border-destructive bg-destructive/10 text-sm text-destructive-foreground',
} as const;

/** Replace the live-region text, emptying it first so the same sentence
 *  announces twice. Returns the cancel handle for the pending timer. */
const announceLater = (setter: (text: string) => void, text: string): void => {
  setter('');
  setTimeout(() => { setter(text); }, ANNOUNCE_DELAY_MS);
};

const ShellMessage = ({ message }: { message: Message }) => (
  <div
    /* The error bubble is the log's alert: it is a new node inside a region
     * mounted with the page, which is the one live-region case assistive tech
     * does announce. It announces itself, so `sr-announce` is left for the
     * states with no bubble of their own (a prompt cleared, a stop, a clear).
     * An `aria-live="off"` log would have kept a static alert from firing at
     * all, which is why the log drops its live semantics here instead of on
     * the region: on the log every later turn, error or not, would talk over
     * the announcement. */
    role={message.role === 'error' ? 'alert' : 'group'}
    aria-labelledby={message.role === 'error' ? undefined : `msg-role-${String(message.id)}`}
    className={cn(
      'mx-auto my-2 flex w-full agave-measure flex-col gap-1',
      message.role === 'user' ? 'ms-auto items-end' : 'me-auto items-start',
    )}
  >
    <span id={`msg-role-${String(message.id)}`} className="sr-only">{ROLE_LABELS[message.role]}</span>
    <div
      dir="auto"
      className={cn(
        'agave-wrap w-full rounded-lg border px-4 py-3 text-base whitespace-pre-wrap',
        BUBBLE[message.role],
      )}
    >
      {message.text}
    </div>
  </div>
);

/** The file drop zone. The label wraps the file input, so the same control
 *  takes a click and a drop, and the highlight follows the drag.
 *
 *  The input is the tab stop, not the 1px clipped box an earlier shell
 *  carried: `tabIndex={-1}` plus `aria-hidden` on it left a keyboard user
 *  with no route at all (the label never takes focus, the hidden input
 *  never enters the tab order, Enter on it opens nothing), so the first
 *  action on the page was mouse-only (WCAG 2.1.1). Now the input itself is
 *  focusable and named by the wrapping label, and the label's
 *  `:focus-within` ring shows where focus landed (WCAG 2.4.7). The input
 *  is stretched over the label's box but kept visually transparent, so
 *  the visible dashed target and the tab stop are the one control; the
 *  native picker still opens from the input, and a wrapping click
 *  forwards to it once. */
const ModelDropZone = ({ loader }: { loader: ModelLoader }) => (
  <label
    htmlFor="file-input"
    data-drag={loader.dragOver ? 'true' : undefined}
    onDragOver={loader.onDragOver}
    onDragLeave={loader.onDragLeave}
    onDrop={loader.onDrop}
    className={cn(
      'agave-dropzone relative inline-flex min-h-11 cursor-pointer items-center rounded-md border-2 border-dashed px-4 py-2 font-mono text-sm transition-colors hover:border-primary hover:text-primary focus-within:outline-2 focus-within:outline-offset-2 focus-within:outline-primary aria-disabled:pointer-events-none aria-disabled:opacity-60',
      loader.dragOver ? 'border-primary text-primary' : 'border-border text-faint',
    )}
  >
    Choose or drop a GGUF file
    <input
      id="file-input"
      type="file"
      accept=".gguf"
      /* Stretched over the label box so the focusable control is the visible
         target; transparent so the label text reads through it. The label
         names it (WCAG 4.1.2), and the `:focus-within` ring on the label
         carries the visible indicator. */
      className="absolute inset-0 size-full cursor-pointer opacity-0"
      disabled={loader.busy}
      onChange={function (event) {
        const { files } = event.target;
        /* Clear the field so choosing the same file again is still a change
           event: a rejected file is often re-picked after the reader fixes it. */
        event.target.value = '';
        if (files === null || files.length === 0) { return; }
        const picked = pickModelFile(files);
        if ('refused' in picked) { loader.onReport(picked.refused, 'error'); return; }
        loader.loadFromBuffer(picked.file, picked.ignored);
      }}
    />
  </label>
);

/** A failed model load, announced where it lands rather than only where the
 *  field is.
 *
 *  The region is mounted with the page and holds the live semantics, because a
 *  `role="alert"` element that appears already holding its text is the case
 *  assistive tech stays silent about — and a failed load leaves focus on the
 *  Load key, not in the field, so `aria-describedby` on the field alone would
 *  never be read. The empty state carries no text, so the region announces
 *  nothing until it has something to say. */
const UrlError = ({ message }: { message: string | null }) => (
  <div id="url-error" role="alert" aria-live="assertive" className="empty:hidden w-full text-sm text-destructive-foreground">
    {message ?? ''}
  </div>
);

/** Collapsing the panel returns focus to the control that reopens it, so the
 *  focused Done does not vanish with the branch it lives in.
 *
 *  Its own hook because the bar is already at this file's
 *  max-lines-per-function budget. */
const useFocusOnPanelClose = (editing: boolean, setEditing: (next: boolean) => void): (() => void) => {
  const [returning, setReturning] = useState(false);
  useEffect(() => {
    if (!returning || editing) { return; }
    /* By id, not through a ref: the button is mounted by the collapsed branch,
       which is the commit this effect runs in. */
    document.querySelector<HTMLButtonElement>(`#${CHANGE_MODEL_ID}`)?.focus();
    setReturning(false);
  }, [editing, returning]);
  return function () {
    setEditing(false);
    setReturning(true);
  };
};

/** The expanded half of the model bar, split out so ModelBar itself stays
 *  under the per-function line budget now that the cancel key rides along.
 *  The effect puts focus in the URL field when the panel opens: the reader
 *  pressed Change model to replace the model, and leaving focus on that key
 *  (now unmounted) dropped it on the body, so the next thing they typed went
 *  nowhere. It lands on the field the press was for. An effect rather than
 *  the `autoFocus` attribute, which only fires on the host element's own
 *  mount: the field mounts inside this branch on every open, so both would
 *  work, but the effect also covers a panel that opens already busy, where
 *  the attribute's focus is dropped with the disabled field. */
const ModelBarExpanded = ({ loader, closePanel }: { loader: ModelLoader; closePanel: () => void }) => {
  /* By id, the way `useFocusOnPanelClose` finds the key that reopens this
     panel: `Input` spreads its props onto the element, so a ref prop never
     reaches the DOM node under the Preact shim. */
  useEffect(() => { document.querySelector<HTMLInputElement>('#model-url')?.focus(); }, []);
  return (
  <div
    role="region"
    aria-label="Model loading"
    className="flex flex-wrap items-center gap-2 border-b border-divider bg-card px-gutter py-4 max-drawer:flex-col max-drawer:items-stretch max-drawer:px-4"
  >
    <label htmlFor="model-url" className="flex-none font-mono text-xs text-faint">Model URL</label>
    <Input
      id="model-url"
      type="url"
      placeholder="https://example.com/model.gguf"
      autoComplete="url"
      spellCheck={false}
      font="mono"
      className="min-w-50 flex-1"
      value={loader.url}
      disabled={loader.busy}
      aria-invalid={loader.urlError !== null}
      aria-describedby={loader.urlError === null ? undefined : 'url-error'}
      onChange={function (event) { loader.setUrl(event.target.value); }}
      onKeyDown={function (event) {
        // Ignore Enter during IME composition (CJK input), as the composer
        // Does: there, Enter confirms the conversion and must not load.
        if (event.key === 'Enter' && !event.nativeEvent.isComposing) { event.preventDefault(); loader.loadFromUrl(); }
      }}
    />
    <Button
      type="button"
      variant="solid"
      size="lg"
      onClick={loader.loadFromUrl}
      disabled={loader.busy || loader.url.trim() === ''}
    >
      {loader.loading ? 'Loading…' : 'Load model'}
    </Button>
    {loader.loading ? (
      <Button type="button" size="lg" onClick={loader.cancelLoad} aria-label="Cancel model load">
        Cancel
      </Button>
    ) : null}
    <ModelDropZone loader={loader} />
    {loader.ready ? (
      <Button type="button" size="lg" onClick={closePanel}>Done</Button>
    ) : null}
    <UrlError message={loader.urlError} />
  </div>
  );
};

const ModelBar = ({ loader }: { loader: ModelLoader }) => {
  const [editing, setEditing] = useState(false);
  const closePanel = useFocusOnPanelClose(editing, setEditing);
  const name = loader.modelName ?? 'Model loaded';
  if (loader.ready && !editing) {
    return (
      <div
        role="region"
        aria-label="Loaded model"
        className="flex items-center gap-2 border-b border-divider bg-card px-gutter py-2 max-drawer:px-4"
      >
        <span className="min-w-0 flex-1 truncate font-mono text-xs text-faint" title={name}>{name}</span>
        <Button id={CHANGE_MODEL_ID} type="button" size="sm" onClick={function () { setEditing(true); }}>Change model</Button>
      </div>
    );
  }
  return <ModelBarExpanded loader={loader} closePanel={closePanel} />;
};

/** Before the first prompt. Same anchor as the serve UI's empty state, drawn by
 *  the same component, so the two surfaces read as one product rather than a
 *  chat page and a demo page.
 *
 *  The states name what the browser build does, which is init, parse and
 *  tokenize: docs/brand/README.md ("Honest status") forbids presenting the
 *  WASM shell as a working chat, and the reader has to learn the limit before
 *  the first prompt, not from the report it returns. */
const ShellEmptyState = ({ ready }: { ready: boolean }) => (
  <EmptyState
    title={ready ? 'Prompt the model' : 'Load a model to start'}
    line={ready
      ? 'The engine tokenizes the prompt and reports the token count. It does not generate text in this build.'
      : 'Drop a GGUF file or paste a model URL above, then prompt it.'}
    hints={
      <>
        <HintChip>GGUF only</HintChip>
        <HintChip>Enter to send</HintChip>
        <HintChip>Forward pass pending a Zig wasm32 fix</HintChip>
      </>
    }
  />
);

/** Pixels from the bottom that still count as "following the stream". */
const STICK_SLACK_PX = 80;

/** The log: the transcript, the empty hint, and the pending bubble. `role="log"`
 *  with no live semantics: the reader is told a turn ended through
 *  `sr-announce`, and the log itself stays silent so a new bubble, or the
 *  download status rewriting the log's surroundings, never talks over it.
 *
 *  Same stick policy as the serve UI (`src/web/chat/components/message-list.tsx`):
 *  a reader who scrolled up to read an earlier turn is left alone when a new
 *  bubble lands, and a "Jump to latest" button appears so they can get back.
 *  The difference between the surfaces accounts for the difference: the serve
 *  UI's streaming turns arrive token by token, so an unconditional stick
 *  yanked the viewport several times a second; here a turn lands whole, so
 *  only a window into a long history makes the difference. */
/** Scroll state for ChatLog: stick-to-bottom and the jump key, coalesced to one read per frame. */
const useLogScroll = () => {
  const logRef = useRef<HTMLDivElement>(null);
  const nearBottom = useRef(true);
  const scrollFrame = useRef(0);
  const [showJump, setShowJump] = useState(false);
  useEffect(() => function () { cancelAnimationFrame(scrollFrame.current); }, []);
  const jumpToLatest = useCallback(() => {
    const log = logRef.current;
    if (!log) { return; }
    log.scrollTop = log.scrollHeight;
    nearBottom.current = true;
    setShowJump(false);
    /* Pressing the key unmounts it. Focus must land on the log the key jumped
       to, not fall to the body (WCAG 2.4.3), as the serve UI does. */
    requestAnimationFrame(() => { logRef.current?.focus(); });
  }, []);
  const onScroll = useCallback(() => {
    if (scrollFrame.current !== 0) {return;}
    scrollFrame.current = requestAnimationFrame(() => {
      scrollFrame.current = 0;
      const log = logRef.current;
      if (!log) {return;}
      nearBottom.current = log.scrollHeight - log.scrollTop - log.clientHeight < STICK_SLACK_PX;
      setShowJump(!nearBottom.current);
    });
  }, []);
  return { logRef, nearBottom, showJump, jumpToLatest, onScroll };
};

const ChatLog = ({ messages, sending, ready }: { messages: Array<Message>; sending: boolean; ready: boolean }) => {
  const { logRef, nearBottom, showJump, jumpToLatest, onScroll } = useLogScroll();
  useEffect(() => {
    const log = logRef.current;
    if (log && nearBottom.current) { log.scrollTop = log.scrollHeight; }
  }, [messages, sending]);
  return (
    <div className="relative flex min-h-0 flex-1 flex-col">
    <div
      id="chat"
      ref={logRef}
      role="log"
      aria-label="Conversation"
      aria-live="off"
      aria-busy={sending}
      tabIndex={0}
      aria-describedby="chat-scroll-hint"
      onScroll={onScroll}
      className="agave-scroll flex-1 overflow-y-auto px-gutter py-4 max-drawer:px-4"
    >
      {messages.length === 0 ? <ShellEmptyState ready={ready} /> : null}
      {messages.map((message) => <ShellMessage key={message.id} message={message} />)}
      {sending ? (
        <div className="mx-auto flex w-full agave-measure flex-col items-start">
          <div className="w-full animate-pulse-soft px-1 py-3 text-base text-faint">
            <span className="sr-only">Tokenizing the prompt</span>
            <span aria-hidden="true">…</span>
          </div>
        </div>
      ) : null}
    </div>
    <p id="chat-scroll-hint" className="sr-only">Scrollable chat history. Use the Jump to latest button to return to the newest message.</p>
    {showJump ? (
      <div className="pointer-events-none absolute inset-x-0 bottom-0 z-10 flex justify-center px-gutter pb-4 max-drawer:px-4">
        <Button type="button" variant="floating" size="sm" onClick={jumpToLatest} className="pointer-events-auto">
          <JumpToLatestIcon className="size-4" aria-hidden="true" />
          Jump to latest
        </Button>
      </div>
    ) : null}
    </div>
  );
};

/** The product line, and the control that clears the transcript.
 *  Disabled on an empty transcript, matching the serve UI's clear key: an
 *  enabled clear that silently does nothing (or asks to confirm nothing)
 *  is the dead end the serve UI already names. A failed model load leaves
 *  a transcript the reader still needs to clear, so `ready` must not join
 *  the disabled reasons. `disabled` while busy but always mounted:
 *  removing it on clear shifted the header layout and made the remaining
 *  controls jump.
 *
 *  The first press arms an in-page confirmation instead of a native dialog:
 *  a native `confirm()` loses the reader's place in the page, cannot be
 *  styled to match, and in an embedded frame often returns false without
 *  ever showing, so Clear read as a dead key. Arming swaps the single key
 *  for Confirm and Cancel in the same spot, so nothing shifts; Cancel (or
 *  Escape) disarms with the transcript standing. */
const ShellHeader = ({ busy, hasMessages, confirming, onClear, onConfirmClear, onCancelClear }: {
  busy: boolean;
  hasMessages: boolean;
  confirming: boolean;
  onClear: () => void;
  onConfirmClear: () => void;
  onCancelClear: () => void;
}) => {
  /* The confirm key takes focus when the question arms, as it does on the
     serve UI (confirm-bar.tsx): the next Enter is the answer. Queried by
     name, not ref: preact/compat passes no ref through a component that
     expects React's prop form. */
  useEffect(() => {
    if (confirming) { document.querySelector<HTMLButtonElement>('button[aria-label="Confirm clear conversation"]')?.focus(); }
  }, [confirming]);
  return (
  <header className="flex items-center justify-between gap-4 border-b border-divider bg-card px-gutter py-4 max-drawer:flex-wrap max-drawer:px-4 max-drawer:py-3">
    <div className="flex flex-wrap items-baseline gap-x-3 gap-y-1">
      {/* No tight tracking on the wordmark: outlined Adwaita Mono Bold has
          the tracking inside the outlines, so squeezing the live text under
          the mono stack does not match the mark beside it. (Spelled out:
          Tailwind scans comments too, so naming the utility here would
          ship it.) */}
      <h1 className="inline-flex items-center gap-2 font-mono text-lg font-medium text-primary">
        <Mark />
        agave
      </h1>
      {/* Chrome beside the wordmark is mono at the xs step (Label, badges,
          stats), never the prose size: a sans 13px note next to the mono
          wordmark is a second type idea nobody chose. */}
      <small className="font-mono text-xs text-faint">Init, parse and tokenize only. Text generation is blocked in this build.</small>
    </div>
    {confirming ? (
      <div className="flex items-center gap-2">
        <span className="font-mono text-xs text-faint">Clear this conversation?</span>
        <Button type="button" size="sm" variant="destructiveSolid" onClick={onConfirmClear} aria-label="Confirm clear conversation">
          Clear it
        </Button>
        <Button type="button" size="sm" onClick={onCancelClear} aria-label="Keep">
          Keep
        </Button>
      </div>
    ) : (
      <Button
        type="button"
        size="sm"
        onClick={onClear}
        title={hasMessages ? 'Clear conversation' : 'Nothing to clear'}
        aria-label={hasMessages ? 'Clear conversation' : 'Nothing to clear. Clear conversation'}
        disabled={busy || !hasMessages}
      >
        Clear
      </Button>
    )}
  </header>
  );
};

type ComposerProps = {
  prompt: string;
  onPrompt: (next: string) => void;
  onSend: () => void;
  ready: boolean;
  sending: boolean;
  busy: boolean;
  focus: () => void;
};

/* A raw textarea, not the shared Textarea primitive and not the one-line
   Input this shell opened with: a prompt is prose, and a one-line field
   hid everything past the scroll position, so a long prompt could not
   be proofread or trimmed before it was sent (and Shift+Enter, which
   both surfaces now promise in their hints, had no line to insert).
   Enter sends and Shift+Enter breaks the line, exactly as the serve
   composer does, and the field grows with its content to the same
   ceiling. Raw, because the serve composer wears this shape on a raw
   element for the same reason: the primitive owns the settings-field
   shape, and a variant for one prompt field would restyle the other. */

/* The prompt field grows with its content to `PROMPT_MAX_HEIGHT_PX`,
   re-measured on every edit including the restore after a failed turn:
   without it a restored multi-line prompt would sit in a one-line field.
   Border read before the reset so both reads share one style flush, as
   the serve composer does. */
const usePromptAutosize = (prompt: string): RefObject<HTMLTextAreaElement | null> => {
  const inputRef = useRef<HTMLTextAreaElement>(null);
  useEffect(() => {
    const element = inputRef.current;
    if (!element) {return;}
    const border = element.offsetHeight - element.clientHeight;
    element.style.height = 'auto';
    element.style.height = `${Math.min(element.scrollHeight + border, PROMPT_MAX_HEIGHT_PX)}px`;
  }, [prompt]);
  return inputRef;
};

const Composer = ({ prompt, onPrompt, onSend, ready, sending, busy, focus }: ComposerProps) => {
  const inputRef = usePromptAutosize(prompt);
  useEffect(() => { focus(); }, [focus]);
  let hint = 'Enter send · Shift+Enter new line';
  let promptTitle: string | undefined = undefined;
  if (!ready) { hint = 'Load a model first'; promptTitle = 'Load a model first'; }
  else if (busy && !sending) { hint = 'Busy: wait for the current turn'; promptTitle = 'Busy: wait for the current turn'; }
  else if (busy) { hint = 'Tokenizing…'; }
  return (
    <>
      <form
        aria-label="Send message"
        onSubmit={function (event) { event.preventDefault(); onSend(); }}
        className="border-t border-divider bg-card px-gutter py-4 max-drawer:px-4"
      >
        <div className="mx-auto flex w-full agave-measure items-end gap-2">
          <textarea
            ref={inputRef}
            id="prompt"
            name="message"
            rows={1}
            placeholder={ready ? 'Prompt' : 'Load a model first'}
            aria-label="Message input"
            enterKeyHint="send"
            autoComplete="off"
            dir="auto"
            className="max-h-50 min-h-12 min-w-0 flex-1 resize-none rounded-md border border-input bg-background px-4 py-3 leading-normal text-base text-foreground transition-border duration-instant focus-visible:border-primary focus-visible:shadow-focus disabled:opacity-60 max-drawer:text-touch"
            value={prompt}
            /* Read-only, not disabled, while no model is loaded: a disabled
               field leaves the tab order, so a keyboard or screen-reader user
               never reaches the field that explains "Load a model first"
               (WCAG 2.1.1 / 4.1.2). Read-only stays focusable and announces
               its hint; typing is refused by the attribute. */
            readOnly={!ready}
            title={promptTitle}
            aria-describedby="input-hint"
            aria-disabled={!ready || busy ? true : undefined}
            onChange={function (event) { onPrompt(event.target.value); }}
            onKeyDown={function (event) {
              // Ignore Enter during IME composition (CJK input).
              // There, Enter confirms the conversion; it must not send.
              if (event.key === 'Enter' && !event.shiftKey && !event.nativeEvent.isComposing) {
                event.preventDefault();
                event.currentTarget.form?.requestSubmit();
              }
            }}
          />
          <Button
            type="submit"
            variant="solid"
            size="lg"
            aria-label="Send message"
            aria-busy={sending}
            disabled={!ready || busy || !prompt.trim()}
          >
            {sending ? 'Tokenizing…' : 'Send'}
          </Button>
        </div>
      </form>
      <p id="input-hint" className="mx-auto w-full agave-measure pt-2 pb-4 font-mono text-2xs text-faint">
        {hint}
      </p>
    </>
  );
};

/** Escape disarms an armed question, as it is on the serve UI (the Escape
 *  ladder in src/web/app.tsx) and as the Clear comment promises: the drawer and
 *  panel dialogs on both surfaces close on it, and a question showing only two
 *  keys should too. Its own hook to keep `useShellChat` under the line budget. */
const useEscapeToCancel = (armed: boolean, cancel: () => void): void => {
  useEffect(() => {
    if (!armed) { return undefined; }
    const controller = new AbortController();
    document.addEventListener('keydown', (event) => {
      if (event.key === 'Escape') { cancel(); }
    }, { signal: controller.signal });
    return function () { controller.abort(); };
  }, [armed, cancel]);
};

/** Mirror document.hidden onto <html> so theme.css pauses animations on hidden tabs. */
const usePageHiddenAttribute = (): void => {
  useEffect(() => {
    const sync = function () {
      if (document.hidden) {
        document.documentElement.dataset['pageHidden'] = 'true';
      } else {
        delete document.documentElement.dataset['pageHidden'];
      }
    };
    sync();
    document.addEventListener('visibilitychange', sync);
    return function () {
      document.removeEventListener('visibilitychange', sync);
      delete document.documentElement.dataset['pageHidden'];
    };
  }, []);
};

/** The transcript, the composer, and the send and clear actions. */
const useShellChat = (engine: AgaveEngine) => {
  const [messages, setMessages] = useState<Array<Message>>([]);
  const [prompt, setPrompt] = useState('');
  const [sending, setSending] = useState(false);
  const [announcement, setAnnouncement] = useState('');
  const nextId = useRef(1);
  const announce = useCallback((text: string) => { announceLater(setAnnouncement, text); }, []);

  const addMessage = useCallback((role: Role, text: string) => {
    const id = nextId.current;
    nextId.current += 1;
    setMessages((previous) => [...previous, { id, role, text }]);
    /* An error bubble is `role="alert"`, so the region reads it when it lands;
     * announcing the same sentence here as well said it twice. */
    if (role === 'engine') { announce(text); }
  }, [announce]);

  const send = useCallback((ready: boolean, focus: () => void) => {
    const text = prompt.trim();
    if (!text || sending || !ready) {return;}
    /* A prompt past the engine cap was appended as the user's own turn and
       then refused by the SDK (invalid_argument), so the transcript showed
       what looked like a sent message answered by an error that named a
       number the field never stated. Refuse before appending, and keep the
       text in the field so the reader can shorten it instead of retyping. */
    if (new TextEncoder().encode(text).length > MAX_PROMPT_BYTES) {
      addMessage('error', `Prompt too long: this build accepts at most ${fmtBytes(MAX_PROMPT_BYTES)}. Shorten it and send again.`);
      focus();
      return;
    }
    setSending(true);
    addMessage('user', text);
    setPrompt('');
    announce('Tokenizing the prompt…');
    void (async function () {
      let failed = false;
      try {
        addMessage('engine', await engine.generate(text, { maxTokens: MAX_TOKENS }));
      } catch (error) { // oxlint-disable-line @rikalabs/no-silent-catch-fallback -- rendered as an alert in the log
        failed = true;
        addMessage('error', friendlyGenerateError(error));
        /* The prompt was cleared at send, so a failed turn left the reader
           retyping from the bubble above (this shell saves no draft to
           reload into). Put the words back so the next action is
           edit-and-resend, not retype: into the empty field as-is, or
           below a draft typed mid-turn, never over it. */
        setPrompt((previous) => (previous === '' ? text : `${previous.trimEnd()}\n${text}`));
      } finally {
        setSending(false);
        /* Only a landed report may be announced ready: a failed turn
           announced "Tokenization report ready" over its own alert, so a
           screen-reader user who heard the second sentence last believed
           the turn had succeeded. */
        if (!failed) { announce('Tokenization report ready'); }
        focus();
      }
    })();
  }, [addMessage, announce, engine, prompt, sending]);

  /* In-page confirmation state for the header Clear key. Arming only names
     the state; the transcript clears on the explicit confirm press. */
  const [confirmingClear, setConfirmingClear] = useState(false);

  const requestClear = useCallback(() => {
    if (sending || messages.length === 0) {return;}
    setConfirmingClear(true);
  }, [messages.length, sending]);

  const cancelClear = useCallback(() => { setConfirmingClear(false); }, []);

  const confirmClear = useCallback((focus: () => void) => {
    if (sending) {return;}
    setConfirmingClear(false);
    setMessages([]);
    announce('Conversation cleared');
    focus();
  }, [announce, sending]);

  useEscapeToCancel(confirmingClear, () => { cancelClear(); document.querySelector<HTMLElement>('#prompt')?.focus(); });

  /* A transcript that empties some other way (never today) or a turn that
     starts while armed must not leave a confirm aimed at nothing: sending
     disarms it, so the pending key cannot clear a turn that landed after
     the press that armed it without a fresh look. */
  useEffect(() => { if (sending) { setConfirmingClear(false); } }, [sending]);

  return { messages, prompt, setPrompt, sending, announcement, addMessage, send, confirmingClear, requestClear, cancelClear, confirmClear };
};

const Shell = () => {
  usePageHiddenAttribute();
  /* One engine per mount, not per render: `new AgaveEngine()` in the component
     body threw away the instantiated module and the loaded model on every state
     change, so the composer came back "Load a GGUF model first." after a load.
     A lazy ref keeps the instance stable and still constructs it during render,
     which is when the first instance was built. */
  const engineRef = useRef<AgaveEngine | null>(null);
  engineRef.current ??= new AgaveEngine();
  const engine = engineRef.current;
  const chat = useShellChat(engine);
  const loader = useModelLoader(engine, (text, level) => {
    chat.addMessage(level === 'error' ? 'error' : 'engine', text);
  });

  const busy = loader.busy || chat.sending;
  return (
    <div className="flex h-dvh flex-col overflow-hidden bg-background text-foreground">
      <SkipLink href="#prompt">Skip to message input</SkipLink>
      <ShellHeader
        busy={busy}
        hasMessages={chat.messages.length > 0}
        confirming={chat.confirmingClear}
        onClear={chat.requestClear}
        onConfirmClear={function () { chat.confirmClear(loader.focusPrompt); }}
        onCancelClear={chat.cancelClear}
      />
      <ModelBar loader={loader} />
      <main aria-label="Conversation" className="flex min-h-0 flex-1 flex-col">
        {/* Plain text, no live region. This line names a state on every
            render, and a live region on it read "Load a GGUF model to begin"
            over whatever the reader was on, then each download tick on top of
            that. When it carries a failure the DOM swaps `loader.status`
            for the inline error: the line is the visible copy, the
            `#url-error` alert beside the field is the announced one, and
            the same sentence is never in two live regions at once. */}
        <p className="bg-background px-gutter py-2 font-mono text-xs text-faint max-drawer:px-4">
          {loader.urlError ?? loader.status}
        </p>
        <ChatLog messages={chat.messages} sending={chat.sending} ready={loader.ready} />
        <Composer
          prompt={chat.prompt}
          onPrompt={chat.setPrompt}
          onSend={function () { chat.send(loader.ready, loader.focusPrompt); }}
          ready={loader.ready}
          sending={chat.sending}
          busy={busy}
          focus={loader.focusPrompt}
        />
      </main>
      <div id="sr-announce" className="sr-only" aria-live="polite" aria-atomic="true">{chat.announcement}</div>
    </div>
  );
};

const root = document.querySelector('#root');
if (root === null) { throw new Error('missing #root'); }
/* The shell stylesheet uses logical properties throughout, so this attribute
   is the whole of its right-to-left support. Set before the first render so
   the panel starts on the reader's own side instead of flipping after paint.
   The UI chrome is English only (web/index.html declares `en`), so `lang`
   stays `en` whatever the browser locale is: naming the document `ar` made
   screen readers voice the English chrome with an Arabic voice (WCAG 3.1.1).
   Direction follows the reader's locale. */
document.documentElement.dir = writingDirection(navigator.language);
createRoot(root).render(<Shell />);
