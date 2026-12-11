/** The chat UI's state, split by concern.
 *
 *  Each hook owns one slice of the surface so the component that assembles them
 *  stays a layout rather than a store. The logic is the logic the hand-written
 *  `app.ts` held at module scope; nothing here changes what the UI does.
 */

import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  type StreamRequest,
  clearServerConversation,
  createConversation,
  deleteConversation,
  loadConversations,
  loadModels,
  newRequestId,
  samplingParams,
  selectConversation,
  streamChat,
  userFacingError,
} from './api';
import { fmtMegabytes } from './format';
import { loadMarkdown, warmMarkdownOnIntent } from './markdown';
import { clearDraft, clearStoredSystemPrompt, readSampling, readShowStats, writeSampling, writeShowStats } from './storage';
import type { Bubble, ConvRecord, ModelRecord, Sampling, StreamStats, Toast } from './types';

/** One paint per window: faster than the eye, far cheaper than one per token. */
const STREAM_FLUSH_MS = 60;
/** The screen reader needs the region emptied before the same text re-announces. */
const ANNOUNCE_DELAY_MS = 100;
/** The tok/s counter is a live region, so it refreshes at most once a second. */
const TPS_UPDATE_MS = 1000;
const MAX_IMAGE_BYTES = 10_485_760;
/* One statement of the ceiling, rendered in the reader's own units:
   MAX_IMAGE_BYTES is 10 MiB, which Intl's SI megabyte renders as 10.5 MB. */
const MAX_IMAGE_LABEL = fmtMegabytes(MAX_IMAGE_BYTES);
const ALLOWED_IMAGE_TYPES = new Set(['image/jpeg', 'image/png', 'image/gif', 'image/webp']);

/** `setTimeout` handle. The DOM lib types it as a number, the Bun types as a
 *  Timeout object; the UI is browser code, so it needs both. */
type Timer = ReturnType<typeof setTimeout>;

export type Announce = (text: string) => void;
export type PushToast = (text: string, level?: Toast['level'], retry?: () => void) => void;

type Announcer = { announcement: string; announce: Announce };

export const useAnnouncer = (): Announcer => {
  const [announcement, setAnnouncement] = useState('');
  const timer = useRef<Timer | null>(null);
  const announce = useCallback((text: string) => {
    if (timer.current !== null) { clearTimeout(timer.current); }
    setAnnouncement('');
    timer.current = setTimeout(() => { setAnnouncement(text); }, ANNOUNCE_DELAY_MS);
  }, []);
  return { announcement, announce };
};

type Toaster = {
  toasts: Array<Toast>;
  pushToast: PushToast;
  dismissToast: (id: number) => void;
};

export const useToasts = (): Toaster => {
  const [toasts, setToasts] = useState<Array<Toast>>([]);
  const nextId = useRef(1);
  const pushToast = useCallback((text: string, level: Toast['level'] = 'error', retry?: () => void) => {
    const id = nextId.current;
    nextId.current += 1;
    const toast: Toast = retry === undefined ? { id, text, level } : { id, text, level, action: 'Retry', onAction: retry };
    setToasts((previous) => [...previous, toast]);
  }, []);
  const dismissToast = useCallback((id: number) => {
    setToasts((previous) => previous.filter((toast) => toast.id !== id) );
  }, []);
  return { toasts, pushToast, dismissToast };
};

/** The model the server has loaded, and the context window it reports.
 *  `pushToast` reports a manual retry's outcome: the offline badge looked
 *  identical before and after a failed retry, so the click read as a no-op. */
export const useModelInfo = (pushToast?: PushToast) => {
  const [model, setModel] = useState<ModelRecord | null>(null);
  const [modelResolved, setModelResolved] = useState(false);
  const [context, setContext] = useState<{ used: number; max: number } | null>(null);
  const [vision, setVision] = useState(false);
  const [visionKnown, setVisionKnown] = useState(false);
  const resolved = useRef(false);

  const refresh = useCallback(async (): Promise<ModelRecord | null> => {
    try {
      const record = await loadModels();
      if (record === null) { return null; }
      resolved.current = true;
      setModel(record);
      setModelResolved(true);
      setVision(record.vision === true);
      setVisionKnown(true);
      setContext({ used: record.kv_seq_len ?? 0, max: record.ctx_size ?? 0 });
      return record;
    } catch { // oxlint-disable-line @rikalabs/no-silent-catch-fallback -- the offline badge already reports it
      return null;
    }
  }, []);

  const markOffline = useCallback(() => {
    /* A failed refresh after a name is known only means the numbers
       are stale, so a live model never becomes an offline badge. */
    if (resolved.current) { return; }
    setModelResolved(false);
  }, []);

  useEffect(() => {
    void refresh().then((record) => { if (record === null) { markOffline(); } });
  }, [refresh, markOffline]);

  const retry = useCallback(() => {
    setModelResolved(false);
    void refresh().then((record) => {
      if (record === null) {
        markOffline();
        pushToast?.('Still offline. Check that the server is running, then retry.');
        return;
      }
      pushToast?.('Connected.', 'info');
    });
  }, [markOffline, pushToast, refresh]);

  return {
    model,
    modelName: model?.id ?? '',
    backendName: model?.backend ?? '',
    modelResolved,
    context,
    vision,
    visionKnown,
    refresh,
    markOffline,
    retry,
  };
};

export type LogApi = {
  bubbles: Array<Bubble>;
  /** Build a bubble with the next id. */
  allocate: (bubble: Omit<Bubble, 'id'>) => Bubble;
  /** Append a new bubble and hand back its id, for the caller that then
   *  patches it as the turn streams. */
  addTurn: (bubble: Omit<Bubble, 'id'>) => number;
  append: (bubble: Bubble) => void;
  replaceAll: (bubbles: ReadonlyArray<Omit<Bubble, 'id'>>) => void;
  patch: (id: number, change: Partial<Bubble>) => void;
  clear: () => void;
  dropLastAssistant: () => void;
  /** Drop the newest user bubble (a staged `/clear` the reader declined). */
  dropLastUser: () => void;
  /** Remove one bubble by id, returning what it held. A failed turn rolls
   *  back only its own user bubble, never whatever is newest now. */
  removeBubble: (id: number) => { role: string; text: string } | null;
  schedulePaint: (id: number, content: string) => void;
  flushNow: (id: number, content: string, change: Partial<Bubble>) => void;
  lastAssistantId: number | null;
};

/** The streaming paint queue: a burst of tokens costs one repaint per
 *  window (`STREAM_FLUSH_MS`), not one per token. `flushNow` cancels the
 *  pending paint so a finished or failed turn never repaints over itself. */
const useStreamPaint = (
  patch: (id: number, change: Partial<Bubble>) => void,
  flushTimer: { current: Timer | null },
  pendingText: { current: string },
) => {
  const schedulePaint = useCallback((id: number, content: string) => {
    pendingText.current = content;
    if (flushTimer.current !== null) {return;}
    flushTimer.current = setTimeout(() => {
      flushTimer.current = null;
      const next = pendingText.current;
      pendingText.current = '';
      patch(id, { text: next, phase: 'streaming' });
    }, STREAM_FLUSH_MS);
  }, [flushTimer, patch, pendingText]);

  const flushNow = useCallback((id: number, content: string, change: Partial<Bubble>) => {
    if (flushTimer.current !== null) { clearTimeout(flushTimer.current); flushTimer.current = null; }
    pendingText.current = '';
    patch(id, { text: content, ...change });
  }, [flushTimer, patch, pendingText]);

  return { schedulePaint, flushNow };
};

/** The bubbles in the log, and the streaming paint queue. */
export const useBubbleLog = (): LogApi => {
  useEffect(() => { warmMarkdownOnIntent(); }, []);
  const [bubbles, setBubbles] = useState<Array<Bubble>>([]);
  const nextId = useRef(1);
  const flushTimer = useRef<Timer | null>(null);
  const pendingText = useRef('');

  const allocate = useCallback((bubble: Omit<Bubble, 'id'>): Bubble => {
    const id = nextId.current;
    nextId.current += 1;
    return { ...bubble, id };
  }, []);

  const append = useCallback((bubble: Bubble) => { setBubbles((previous) => [...previous, bubble]); }, []);

  const addTurn = useCallback((bubble: Omit<Bubble, 'id'>): number => {
    const { id } = allocate(bubble);
    setBubbles((previous) => [...previous, { ...bubble, id }]);
    return id;
  }, [allocate]);

  const replaceAll = useCallback((next: ReadonlyArray<Omit<Bubble, 'id'>>) => {
    nextId.current = 1;
    setBubbles(next.map((bubble) => allocate(bubble)));
  }, [allocate]);

  const patch = useCallback((id: number, change: Partial<Bubble>) => {
    setBubbles((previous) => previous.map((bubble) => bubble.id === id ? { ...bubble, ...change } : bubble));
  }, []);

  const clear = useCallback(() => { setBubbles([]); }, []);

  const dropLastWhere = useCallback((keep: (bubble: Bubble) => boolean) => {
    setBubbles((previous) => {
      const index = previous.map((bubble) => keep(bubble)).lastIndexOf(true);
      return index === -1 ? previous : previous.filter((_bubble, at) => at !== index);
    });
  }, []);
  const dropLastAssistant = useCallback(() => {
    dropLastWhere((bubble) => bubble.role === 'assistant' && bubble.local !== true);
  }, [dropLastWhere]);
  const dropLastUser = useCallback(() => {
    dropLastWhere((bubble) => bubble.role === 'user');
  }, [dropLastWhere]);
  const bubblesRef = useRef<Array<Bubble>>([]);
  bubblesRef.current = bubbles;
  const removeBubble = useCallback((id: number): { role: string; text: string } | null => {
    const held = bubblesRef.current.find((bubble) => bubble.id === id);
    if (held === undefined) {return null;}
    setBubbles((previous) => previous.filter((bubble) => bubble.id !== id));
    return { role: held.role, text: held.text };
  }, []);

  const { schedulePaint, flushNow } = useStreamPaint(patch, flushTimer, pendingText);

  const lastAssistantId = useMemo(() => {
    for (let index = bubbles.length - 1; index >= 0; index -= 1) {
      const bubble = bubbles[index];
      if (bubble?.role === 'assistant' && bubble.local !== true) { return bubble.id; }
    }
    return null;
  }, [bubbles]);

  return { bubbles, allocate, addTurn, append, replaceAll, patch, clear, dropLastAssistant, dropLastUser, removeBubble, schedulePaint, flushNow, lastAssistantId };
};

/** How a turn ended. `error` is the message already written into the failed
 *  bubble, so the announcement can say what went wrong instead of reporting a
 *  turn that failed as one that completed. */
type TurnOutcome = { stopped: boolean; error: string | null };

/** Consume one `stream=1` response into a bubble. */
const runStream = async (
  log: LogApi,
  id: number,
  request: { body: string; url: string | undefined; signal: AbortSignal; errorLabel: string; requestId: string },
  onFinish: (outcome: TurnOutcome) => void,
  onToken: (elapsedSeconds: number) => void,
): Promise<void> => {
  let content = '';
  const tokenCount = { value: 0 };
  const started = performance.now();
  let lastTick = 0;
  // Regenerate replays the last turn, so it posts to its own route. The
  // Key comes from `send`, not here: a failed turn's Retry re-sends the
  // Same logical operation and must reuse it, or the server pops twice.
  const target: StreamRequest = { body: request.body, signal: request.signal, requestId: request.requestId };
  if (request.url !== undefined) { target.url = request.url; }
  try {
    await streamChat(target, {
      onText (next) {
        content = next;
        tokenCount.value += 1;
        const now = performance.now();
        if (now - lastTick >= TPS_UPDATE_MS) {
          lastTick = now;
          const elapsedSeconds = (now - started) / 1000;
          onToken(elapsedSeconds > 0 ? tokenCount.value / elapsedSeconds : 0);
        }
        log.schedulePaint(id, next);
      },
      onStats (stats: StreamStats) { log.patch(id, { stats }); },
    });
    log.flushNow(id, content || 'No response.', { phase: 'done' });
    onFinish({ stopped: false, error: null });
  } catch (error) { // oxlint-disable-line @rikalabs/no-silent-catch-fallback -- rendered as an alert in the log
    const stopped = error instanceof Error && error.name === 'AbortError';
    const failure = `${request.errorLabel}: ${userFacingError(error)}`;
    log.flushNow(id, stopped ? (content || 'Stopped.') : failure, {
      phase: stopped ? 'done' : 'error',
      error: failure,
    });
    onFinish({ stopped, error: stopped ? null : failure });
  }
};

export type ChatTurn = {
  streaming: boolean;
  /** True while a turn is in flight. Reads the same ref `send` checks, so it
   *  answers inside the tick a click happened in: `streaming` is state and is
   *  still false until the re-render commits. A caller that mutates the log
   *  before handing off to `send` reads this first. */
  busy: () => boolean;
  tps: number | null;
  /** `retryKey` replays a failed turn under its original key. `userBubbleId`
   *  names the user bubble this send added, so a failure can roll back
   *  exactly that bubble; regenerate sends none. */
  send: (body: string, errorLabel: string, url?: string, retryKey?: string, userBubbleId?: number) => void;
  /** Key of the last failed turn, or null. Retry passes it back to `send`. */
  failedRequestId: () => string | null;
  /** Hands a failed regular prompt back to the composer. Set by the caller
   *  that owns the field; null when no field is mounted to receive it. */
  setPromptRestore: (restore: ((text: string) => void) | null) => void;
  stop: () => void;
};

/** One assistant turn: the request, the abort handle and the rate counter. */
export const useChatTurn = ({ log, announce, onTurnEnd }: { log: LogApi; announce: Announce; onTurnEnd: () => void }): ChatTurn => {
  const [streaming, setStreaming] = useState(false);
  const [tps, setTps] = useState<number | null>(null);
  const abortRef = useRef<AbortController | null>(null);
  const stopped = useRef(false);
  /* Synchronous in-flight latch. `streaming` is React state, so it is still
     false in the closure of a second click that lands before the re-render
     commits, and `send` mints a fresh idempotency key per call. A duplicate
     therefore reached the server as a distinct logical operation: a second
     `/v1/chat` appended a second user turn, and a second
     `/v1/chat/regenerate` popped a second assistant message. A ref writes
     during the click, so the latch holds across that window. It clears only
     when the turn actually ends, which is also when the retry affordance
     appears and a deliberate second message has to go through. */
  const inFlight = useRef(false);
  /* Key of the last turn that failed after the server may have mutated:
     no successful stream, and not a user stop (stop aborts client-side only,
     the server still appends/pops, so a stop is not retryable either).
     Retry reuses it so the ledger collapses onto the first execution.
     Cleared on success, on stop, and when a fresh send supersedes it. */
  const failedKey = useRef<string | null>(null);
  const promptRestore = useRef<((text: string) => void) | null>(null);
  const busy = useCallback((): boolean => inFlight.current, []);
  const failedRequestId = useCallback((): string | null => failedKey.current, []);

  const stop = useCallback(() => { abortRef.current?.abort(); }, []);
  const setPromptRestore = useCallback((restore: ((text: string) => void) | null): void => {
    promptRestore.current = restore;
  }, []);

  const send = useCallback((body: string, errorLabel: string, url?: string, retryKey?: string, userBubbleId?: number): void => {
    if (inFlight.current) {return;}
    inFlight.current = true;
    const requestId = retryKey ?? newRequestId();
    if (retryKey === undefined) { failedKey.current = null; }
    const turnBubble: Omit<Bubble, 'id'> = { role: 'assistant', text: '', phase: 'thinking' };
    if (url === '/v1/chat/regenerate') { turnBubble.fromRegenerate = true; }
    const turnId = log.addTurn(turnBubble);
    /* Start the markdown fetch alongside the request: by the last
       chunk, marked and DOMPurify are normally already in place. */
    void loadMarkdown();
    const controller = new AbortController();
    abortRef.current = controller;
    stopped.current = false;
    setStreaming(true);
    /* No rate yet: 0 tok/s at turn start read as a measured stall on a
       healthy stream, and the readout appeared a second before any number
       was real. It stays blank until the first second ticks. */
    setTps(null);
    announce('Generating response…');
    void runStream(log, turnId, { body, url, signal: controller.signal, errorLabel, requestId },
      ({ stopped: wasStopped, error: failure }) => {
        stopped.current = wasStopped;
        abortRef.current = null;
        inFlight.current = false;
        /* A failure keeps its key for Retry; success and stop clear it.
           Stop still mutated server-side, but its bubble reads done, so no
           Retry is offered for it. */
        failedKey.current = failure === null ? null : requestId;
        /* A failed regular turn leaves server state ambiguous: its user
           turn may or may not have landed, so resending the same words
           could double-post. Roll back only the bubble this send added
           (the regenerate path posts no user bubble, so it never rolls
           back) and hand its words to the composer, where the reader
           sees them again and chooses: edit, resend as a new turn, or
           leave them as a draft. The failed assistant bubble stays as
           the record that the turn did not complete. */
        if (failure !== null && url !== '/v1/chat/regenerate' && userBubbleId !== undefined) {
          const removedUser = log.removeBubble(userBubbleId);
          if (removedUser?.role === 'user') {
            promptRestore.current?.(removedUser.text);
          }
        }
        setStreaming(false);
        setTps(null);
        onTurnEnd();
        /* A failed turn announced "Response complete." while the bubble beside
           it read the failure: the one sentence a screen-reader user is
           guaranteed to hear contradicted what the log says. The failure text
           is announced instead, and only the message the bubble carries, so the
           region does not read a second copy of a paragraph nobody asked for. */
        if (failure !== null) { announce(failure); return; }
        announce(wasStopped ? 'Generation stopped.' : 'Response complete.');
      },
      setTps);
  }, [announce, log, onTurnEnd]);

  return { streaming, busy, tps, send, failedRequestId, setPromptRestore, stop };
};

type ConversationsInput = {
  log: LogApi;
  announce: Announce;
  pushToast: PushToast;
  load: () => Promise<void>;
  setLoading: (loading: boolean) => void;
};

/** The name a confirmation shows for one conversation, falling back to the
 *  label the sidebar row itself uses. */
const conversationLabel = (conversations: Array<ConvRecord>, id: string): string => {
  const target = conversations.find((conversation) => conversation.id === id);
  const title = target?.title?.trim();
  return title === '' || title === undefined ? 'Untitled conversation' : title;
};

/** Selecting, creating, clearing and deleting a conversation. */
type ConversationActionsInput = ConversationsInput & {
  conversationsRef: { current: Array<ConvRecord> };
  /** Id of the active conversation (`'new'` before one exists), so a clear
   *  can drop its draft; a delete names its own id. */
  activeIdRef: { current: string };
};

const useOpenConversation = ({ announce, load, log, pushToast, setLoading }: ConversationActionsInput) => {
  const seq = useRef(0);
  return useCallback((id: string) => {
    seq.current += 1;
    const mine = seq.current;
    setLoading(true);
    announce('Loading conversation…');
    const attempt = (conversationId: string): void => {
      void selectConversation(conversationId).then(
        (data) => {
          if (mine !== seq.current) {return;}
          setLoading(false);
          log.replaceAll((data.messages ?? []).map((message) => (
            { role: message.role === 'user' ? 'user' : 'assistant', text: message.content, phase: 'done' }
          )));
          void load();
        },
        () => {
          if (mine !== seq.current) {return;}
          setLoading(false);
          pushToast('Failed to load conversation. Check that the server is running.', 'error', () => { attempt(conversationId); });
        },
      );
    };
    attempt(id);
  }, [announce, load, log, pushToast, setLoading]);
};

const useCreateConversation = ({ announce, conversationsRef, load, log, pushToast }: ConversationActionsInput) =>
  useCallback((retryKey?: string) => {
    /* Creating another conversation while the active one is already empty
       only piles up blank rows the user has to delete one by one. Say so
       instead of minting a duplicate; an empty log with no active record
       (before the first load lands) still creates one. A retry skips this
       guard: it replays the failed attempt, whose guard already passed. */
    const active = conversationsRef.current.find((conversation) => conversation.active === true);
    if (retryKey === undefined && active !== undefined && log.bubbles.length === 0) {
      pushToast('You are already in a new conversation.', 'info');
      return;
    }
    const attempt = (requestId: string): void => {
      void createConversation(requestId).then(
        () => {
          log.clear();
          void load();
          announce('New conversation started'); pushToast('New conversation started.', 'info');
        },
        () => { pushToast('Could not create a new conversation. Check that the server is running.', 'error', () => { attempt(requestId); }); },
      );
    };
    attempt(retryKey ?? newRequestId());
  }, [announce, conversationsRef, load, log, pushToast]);

/** A destructive action the reader armed but has not confirmed yet. The
 *  question renders in the page (see chat/components/confirm-bar.tsx): a
 *  native `confirm()` loses the reader's place, cannot be styled to match,
 *  and in an embedded frame often returns false without ever showing, so
 *  Clear/Delete read as dead keys. The WASM shell made this move first
 *  (`web/shell.tsx` ShellHeader); both surfaces now ask the same way. */
export type PendingConfirm =
  | { kind: 'clear'; fromSlash?: boolean }
  | { kind: 'delete'; id: string; label: string };

type ConfirmSetter = (next: PendingConfirm | null | ((pending: PendingConfirm | null) => PendingConfirm | null)) => void;

/* The clear itself, once confirmed (or replayed by a Retry toast under its
   original idempotency key). */
const useClearConversation = ({ activeIdRef, announce, load, log, pushToast }: ConversationActionsInput) =>
  useCallback((retryKey?: string): boolean => {
    if (retryKey === undefined && log.bubbles.length === 0) { pushToast('Nothing to clear.', 'info'); return false; }
    const attempt = (requestId: string): void => {
      void clearServerConversation(requestId).then(
        () => { clearDraft(activeIdRef.current); log.clear(); void load(); announce('Conversation cleared'); pushToast('Conversation cleared.', 'info'); },
        () => {
          log.clear();
          // Failure styling: every other failed action in the UI toasts in red.
          pushToast('Could not clear on the server. The view was reset locally, but the conversation is still stored.', 'error', () => { attempt(requestId); });
        },
      );
    };
    attempt(retryKey ?? newRequestId());
    return true;
  }, [activeIdRef, announce, load, log, pushToast]);

const useDeleteConversation = ({ conversationsRef, load, log, pushToast }: ConversationActionsInput) =>
  useCallback((id: string, retryKey?: string): boolean => {
    const label = conversationLabel(conversationsRef.current, id);
    const attempt = (requestId: string): void => {
      void deleteConversation(id, requestId).then(
        (data) => { clearDraft(id); void load(); if (data.cleared === true) { log.clear(); } pushToast(`Deleted "${label}".`, 'info'); },
        () => { pushToast('Could not delete that conversation. Check that the server is running.', 'error', () => { attempt(requestId); }); },
      );
    };
    attempt(retryKey ?? newRequestId());
    return true;
  }, [conversationsRef, load, log, pushToast]);

/** The arming half of clear/delete: record what was asked, run nothing.
 *  Returns whether a question is now pending, so callers that staged UI
 *  before asking (the `/clear` bubble) can tell "asked" from "nothing to
 *  ask" the way an executed clear used to answer. */
const useConversationConfirms = (
  input: ConversationActionsInput,
  setPending: ConfirmSetter,
  runClear: (retryKey?: string) => boolean,
  runDelete: (id: string, retryKey?: string) => boolean,
) => {
  const requestClear = useCallback((fromSlash = false): boolean => {
    if (input.log.bubbles.length === 0) { input.pushToast('Nothing to clear.', 'info'); return false; }
    setPending(fromSlash ? { kind: 'clear', fromSlash: true } : { kind: 'clear' });
    return true;
  }, [input.log.bubbles.length, input.pushToast, setPending]);

  const requestDelete = useCallback((id: string): void => {
    setPending({ kind: 'delete', id, label: conversationLabel(input.conversationsRef.current, id) });
  }, [input.conversationsRef, setPending]);

  /* Cancelling a `/clear` question must also drop the command bubble the
     slash path staged before asking, or it stands in the transcript as if
     the command had run. */
  const cancelPending = useCallback(() => {
    setPending((pending) => {
      if (pending?.kind === 'clear' && pending.fromSlash === true) { input.log.dropLastUser(); }
      return null;
    });
  }, [input.log, setPending]);

  return { requestClear, requestDelete, cancelPending, runClear, runDelete };
};

/** The conversation actions, composed for `useConversations`. The pending
 *  question lives here so every control (header, sidebar, slash command)
 *  arms the same one and the single confirm bar answers it. */
const useConversationActions = (input: ConversationActionsInput) => {
  const runClear = useClearConversation(input);
  const runDelete = useDeleteConversation(input);
  const [pendingConfirm, setPendingConfirm] = useState<PendingConfirm | null>(null);
  const { requestClear, requestDelete, cancelPending } = useConversationConfirms(input, setPendingConfirm, runClear, runDelete);
  /* Switching conversations must disarm a question armed in the one being
     left: a pending clear carries no conversation id and would wipe the
     chat it lands on, and a pending delete confirmation outliving its row
     asks about a conversation the reader has left. Dropping the question
     here (through `cancelPending`, so a staged `/clear` bubble goes with it)
     mirrors the WASM shell, which disarms when a turn starts. Wrapping the
     open/new callbacks keeps every caller site (sidebar, header) covered
     without each one remembering to cancel first. */
  const openConversation = useOpenConversation(input);
  const startNewConversation = useCreateConversation(input);
  const open = useCallback((id: string) => { cancelPending(); openConversation(id); }, [cancelPending, openConversation]);
  const startNew = useCallback(() => { cancelPending(); startNewConversation(); }, [cancelPending, startNewConversation]);

  /* Answering the question runs the action it named. A pending clear armed
     from `/clear` already staged its command bubble, so confirming drops
     the log anyway (the bubble goes with it). */
  const confirmPending = useCallback((): boolean => {
    setPendingConfirm((pending) => {
      if (pending === null) { return null; }
      if (pending.kind === 'clear') { runClear(); }
      else { runDelete(pending.id); }
      return null;
    });
    return true;
  }, [runClear, runDelete]);

  return { open, startNew, clearAll: runClear, remove: runDelete, pendingConfirm, requestClear, requestDelete, confirmPending, cancelPending };
};

/** The conversation list, and the actions that mutate it. */
export const useConversations = ({ log, announce, pushToast }: {
  log: LogApi;
  announce: Announce;
  pushToast: PushToast;
}) => {
  const [conversations, setConversations] = useState<Array<ConvRecord> | null>(null);
  const [loadError, setLoadError] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);

  /* True once a fetch has landed, so a later failure has a list to keep. */
  const loaded = useRef(false);
  const conversationsRef = useRef<Array<ConvRecord>>([]);
  /* Mirror of the active id `app.tsx` derives from `conversations`, kept in
     sync on every load so a clear reads the same id the composer drafts
     under. `'new'` before the first load lands, matching `app.tsx`. */
  const activeIdRef = useRef('new');
  const load = useCallback(async () => {
    try {
      const records = await loadConversations();
      conversationsRef.current = records;
      activeIdRef.current = records.find((conversation) => conversation.active === true)?.id ?? 'new';
      setConversations(records);
      loaded.current = true;
      setLoadError(null);
    } catch { // oxlint-disable-line @rikalabs/no-silent-catch-fallback -- reported by the sidebar or a toast
      /* `load` also runs after every turn, so a blip here used to replace the
         whole list with the retry state: the reader lost sight of every
         conversation and had to guess that Retry was the way back. Only the
         first fetch has nothing to keep, so only it takes over the list. */
      if (loaded.current) { pushToast('Could not refresh the conversation list. Showing the last copy.'); return; }
      setLoadError('Could not load conversations.');
    }
  }, [pushToast]);

  useEffect(() => { void load(); }, [load]);

  const actions = useConversationActions({ log, announce, pushToast, load, setLoading, conversationsRef, activeIdRef });

  return { conversations, loadError, loading, load, ...actions };
};

export const useSettings = (announce: Announce) => {
  const [sampling, setSampling] = useState<Sampling>(readSampling);
  const [showStats, setShowStats] = useState(readShowStats);
  const [open, setOpen] = useState(false);

  const change = useCallback((next: Sampling) => {
    setSampling(next);
    writeSampling(next);
  }, []);

  const clearSystem = useCallback(() => {
    /* An empty field is the resting state: clearing it is a no-op, not an
       action to confirm. Skip the announce so the control does not claim
       work it did not do. */
    setSampling((previous) => {
      if (previous.system === '') { return previous; }
      clearStoredSystemPrompt();
      announce('System prompt cleared');
      return { ...previous, system: '' };
    });
  }, [announce]);

  const toggleStats = useCallback(() => {
    setShowStats((previous) => {
      writeShowStats(!previous);
      return !previous;
    });
  }, []);

  const togglePanel = useCallback(() => {
    setOpen((wasOpen) => {
      announce(`Settings panel ${wasOpen ? 'closed' : 'opened'}`);
      return !wasOpen;
    });
  }, [announce]);

  return { sampling, change, showStats, toggleStats, open, togglePanel, clearSystem };
};

export const useImageAttachment = ({ vision, visionKnown, announce, pushToast, draftKey }: {
  vision: boolean;
  visionKnown: boolean;
  announce: Announce;
  pushToast: PushToast;
  /** The conversation the attachment belongs to, as the composer's draft
   *  key does for its text. An image staged in one chat and sent in another
   *  reads as part of that other chat's turn, so switching chats drops it
   *  the way the draft switches with the chat. */
  draftKey: string;
}) => {
  const [pending, setPending] = useState<string | null>(null);
  const [pendingKey, setPendingKey] = useState(draftKey);

  useEffect(() => {
    if (visionKnown && !vision && pending !== null) {
      setPending(null);
      pushToast('This model cannot view images.');
    }
  }, [pending, pushToast, vision, visionKnown]);

  useEffect(() => {
    if (pendingKey !== draftKey) {
      setPendingKey(draftKey);
      /* Announced like a manual remove: the preview vanishing silently
         reads as a failed attach, not a dropped one. */
      if (pending !== null) { announce('Image removed'); }
      setPending(null);
    }
  }, [announce, draftKey, pending, pendingKey]);

  const attach = useCallback((file: File, label: string) => {
    if (visionKnown && !vision) { pushToast('This model cannot view images.'); return; }
    if (!ALLOWED_IMAGE_TYPES.has(file.type)) { pushToast('Unsupported image format. Use JPEG, PNG, GIF, or WebP.'); return; }
    if (file.size > MAX_IMAGE_BYTES) { pushToast(`Image too large (max ${MAX_IMAGE_LABEL}).`); return; }
    const reader = new FileReader();
    reader.addEventListener('load', (event) => {
      const encoded = event.target?.result;
      if (encoded === null || encoded === undefined || encoded instanceof ArrayBuffer) {return;}
      setPending(encoded);
      announce(label);
    });
    reader.addEventListener('error', () => { pushToast('Could not read that image. Try another file.'); });
    reader.readAsDataURL(file);
  }, [announce, pushToast, vision, visionKnown]);

  const clear = useCallback(() => {
    setPending(null);
    announce('Image removed');
  }, [announce]);

  return { pending, attach, clear };
};

/** The request body for a user turn, including any attached image. */
export const chatRequestBody = (text: string, image: string | null, sampling: Sampling): string => {
  let body = `message=${encodeURIComponent(text)}&stream=1${samplingParams(sampling)}`;
  if (image !== null) { body += `&image=${encodeURIComponent(image)}`; }
  return body;
};

export const regenerateBody = (sampling: Sampling): string => `stream=1${samplingParams(sampling)}`;
