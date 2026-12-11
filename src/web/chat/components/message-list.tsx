import { CloseIcon, JumpToLatestIcon } from '../../ui/icons';
import { memo, useCallback, useEffect, useRef, useState } from 'react';
import { Message } from './message';
import { Button } from '../../ui/button';
import type { Bubble, Toast } from '../types';
import { EmptyState } from '../../ui/empty-state';
import { HintAction, HintChip } from '../../ui/hint-chip';
import { cn } from '../../ui/cn';
import type { PendingConfirm } from '../hooks';
import { ConfirmBar } from './confirm-bar';

/**
 * Auto-dismiss windows. An essential toast (an error, or one carrying a
 * retry action the reader must reach) never expires on its own: a reader
 * still tabbing toward the dismiss or retry key loses the message and its
 * only recovery path (WCAG 2.2.1 Timing Adjustable). An informational
 * toast with no action still leaves on a timer, paused while hovered or
 * focused, and longer under reduced motion.
 */
const TOAST_INFO_MS = 5000;
/** A message the user is reading gets twice as long before it leaves. */
const REDUCED_MOTION_FACTOR = 2;

const ToastItem = ({ toast, onDismiss }: { toast: Toast; onDismiss: (id: number) => void }) => {
  const [paused, setPaused] = useState(false);
  const sticky = toast.level === 'error' || toast.action !== undefined;
  useEffect(() => {
    if (paused || sticky) { return undefined; }
    const base = TOAST_INFO_MS;
    const doubled = globalThis.matchMedia('(prefers-reduced-motion: reduce)').matches;
    const timer = setTimeout(() => { onDismiss(toast.id); }, doubled ? base * REDUCED_MOTION_FACTOR : base);
    return function () { clearTimeout(timer); };
  }, [paused, sticky, toast.id, onDismiss]);

  /* No live-region role of its own: the region it is rendered into (see
     LogOverlay) is mounted with the page and holds the live semantics, so the
     toast is announced as an addition to a region that was already there. A
     role on this node announced the same text a second time, and when it
     arrived with the toast it announced nothing at all. */
  return (
    <div
      onMouseEnter={function () { setPaused(true); }}
      onMouseLeave={function () { setPaused(false); }}
      onFocus={function () { setPaused(true); }}
      onBlur={function () { setPaused(false); }}
      className={cn(
        /* The toast text starts at the transcript's inline-start edge (the same
           `.agave-measure` the turns read from), not centered over it: a centered
           floating notice is the stock chat-UI tell, and it would slide sideways
           against the column it is announcing. Layout centers the box; the
           content stays on the measure's leading edge. */
        'mx-auto flex w-full agave-measure items-center gap-2 rounded-md border px-4.5 py-3 text-sm shadow-overlay',
        toast.level === 'error'
          ? 'border-destructive bg-destructive/10 text-destructive-foreground'
          : 'border-border-strong bg-popover text-muted-foreground',
      )}
    >
      <span className="flex-1">{toast.text}</span>
      {toast.action ? (
        <button
          type="button"
          onClick={function () { onDismiss(toast.id); toast.onAction?.(); }}
          aria-label={`Retry: ${toast.text}`}
          className="inline-flex min-h-11 items-center rounded-sm border border-current px-3 font-mono text-xs"
        >
          {toast.action}
        </button>
      ) : null}
      <button
        type="button"
        onClick={function () { onDismiss(toast.id); }}
        aria-label={`Dismiss notification: ${toast.text}`}
        className="inline-flex size-11 shrink-0 items-center justify-center opacity-70 transition-opacity hover:opacity-100"
      >
        <CloseIcon className="size-5" aria-hidden="true" />
      </button>
    </div>
  );
};

const TranscriptEmptyState = ({ vision, onRunCommand }: { vision: boolean; onRunCommand: (command: string) => void }) => (
  <EmptyState
    title="Prompt the model"
    line="Runs locally. Conversations stay on this machine."
    hints={
      <>
        <HintAction label="/help for commands. Show the command list" onClick={function () { onRunCommand('/help'); }}>/help for commands</HintAction>
        <HintChip>Enter to send</HintChip>
        {vision ? <HintChip>Paste or drop an image</HintChip> : null}
      </>
    }
  />
);
type MessageListProps = {
bubbles: Array<Bubble>;
toasts: Array<Toast>;
showStats: boolean;
vision: boolean;
streaming: boolean;
/** A conversation fetch is in flight; the log says so instead of guessing. */
loading: boolean;
lastAssistantId: number | null;
onRegenerate: () => void;
onRendered: (id: number, rendered: string) => void;
onRunCommand: (command: string) => void;
onDismissToast: (id: number) => void;
/** A destructive question the reader armed; rendered over the transcript. */
pendingConfirm?: PendingConfirm | null | undefined;
onConfirmPending?: (() => void) | undefined;
onCancelPending?: (() => void) | undefined;
/** Reports whether the log is still within a thumb of the newest content. */
onScroll?: (nearBottom: boolean) => void;
};

const Transcript = (props: Pick<MessageListProps, 'bubbles' | 'loading' | 'vision' | 'showStats' | 'lastAssistantId' | 'streaming' | 'onRegenerate' | 'onRendered' | 'onRunCommand'>) => {
  /* A fetch replaces the log rather than joining it. The outgoing turns stayed
     on screen behind "Loading conversation…", so a reader who clicked a
     conversation could not tell the click from a no-op and read the old answer
     as the newly-selected one. */
  if (props.loading) {
    /* No role of its own: the log this renders into is the live region, and a
       `role="status"` node inserted here with its text already in it is the
       case screen readers stay silent about. The swap is announced through the
       log; the visible line stays plain text. */
    return <div className="m-auto font-mono text-xs text-faint">Loading conversation…</div>;
  }
  return (
    <>
      {props.bubbles.length === 0 ? (
        <TranscriptEmptyState vision={props.vision} onRunCommand={props.onRunCommand} />
      ) : null}
      {props.bubbles.map((bubble) =>
        (
          <Message
            key={bubble.id}
            bubble={bubble}
            showStats={props.showStats}
            canRegenerate={bubble.id === props.lastAssistantId && !props.streaming
              && !(bubble.phase === 'error' && bubble.fromRegenerate !== true)}
            onRegenerate={props.onRegenerate}
            onRendered={props.onRendered}
          />
        )
      )}
    </>
  );
};

/** The toasts, oldest last, in the same column as the transcript. */
const ToastList = ({ toasts, onDismiss }: { toasts: Array<Toast>; onDismiss: (id: number) => void }) => (
  <>
    {toasts.map((toast) =>
      <ToastItem key={toast.id} toast={toast} onDismiss={onDismiss} />
    )}
  </>
);

/** Shown only while the reader is scrolled away from the newest turn. */
const JumpToLatest = ({ onClick }: { onClick: () => void }) => (
  <Button type="button" variant="floating" size="sm" onClick={onClick}>
    <JumpToLatestIcon className="size-4" aria-hidden="true" />
    Jump to latest
  </Button>
);

/** Toasts and the jump key ride above the transcript instead of inside it: a
 *  reader who has scrolled up would otherwise never see a failure, and the log
 *  used to yank them back to the bottom to make one visible.
 *
 *  The toast region stays in the tree, empty, when there is nothing to say. A
 *  live region that is added to the page together with the text it carries is
 *  the one case assistive tech reliably stays silent about: every toast, error
 *  and "nothing to export" notice was reaching a screen reader as silence
 *  (WCAG 4.1.3). The region is polite for all of them: a failed turn is also
 *  announced through `announce()` with the failure text, so the region only
 *  has to add the message the reader can dismiss, not interrupt whatever they
 *  are on. */
const LogOverlay = ({ toasts, showJump, onJump, onDismiss, pendingConfirm, onConfirmPending, onCancelPending }: {
  toasts: Array<Toast>;
  showJump: boolean;
  onJump: () => void;
  onDismiss: (id: number) => void;
  pendingConfirm?: PendingConfirm | null | undefined;
  onConfirmPending?: (() => void) | undefined;
  onCancelPending?: (() => void) | undefined;
}) => (
  /* The overlay is a layout box, not a hit target: it sits over the newest
     turn's copy/regenerate row, so events fall through except on the jump
     key and the toasts themselves. */
  <div className="pointer-events-none absolute inset-x-0 bottom-0 z-20 flex flex-col items-center gap-2 p-4">
    {pendingConfirm ? (
      <ConfirmBar pending={pendingConfirm} onConfirm={function () { onConfirmPending?.(); }} onCancel={function () { onCancelPending?.(); }} />
    ) : null}
    {showJump ? <div className="pointer-events-auto"><JumpToLatest onClick={onJump} /></div> : null}
    <div
      className="pointer-events-auto flex w-full flex-col gap-2 empty:hidden"
      role="status"
      aria-live="polite"
      aria-atomic="false"
    >
      <ToastList toasts={toasts} onDismiss={onDismiss} />
    </div>
  </div>
);

/** Pixels from the bottom that still count as "following the stream". */
const STICK_SLACK_PX = 80;
/** The chat log. It owns its scroll position: a reader who scrolls up is left
 *  alone, and a reader at the bottom is carried along by every new turn. */
export const MessageList = memo((props: MessageListProps) => {
const ref = useRef<HTMLDivElement>(null);
const nearBottom = useRef(true);
const scrollFrame = useRef(0);
const [showJump, setShowJump] = useState(false);
useEffect(() => function () { cancelAnimationFrame(scrollFrame.current); }, []);
useEffect(() => {
  const log = ref.current;
  if (log && nearBottom.current) { log.scrollTop = log.scrollHeight; }
}, [props.bubbles]);
const jumpToLatest = useCallback(() => {
  const log = ref.current;
  if (!log) { return; }
  log.scrollTop = log.scrollHeight;
  nearBottom.current = true;
  setShowJump(false);
  /* Pressing the key unmounts it. Focus must land on the log the key jumped
     to, not fall to the body (WCAG 2.4.3): the same return the model panel
     makes when it collapses under a focused Done. */
  requestAnimationFrame(() => { ref.current?.focus(); });
}, []);
return (
  <div className="relative flex min-h-0 flex-1 flex-col">
  <div
    id="chat"
    ref={ref}
    role="log"
    aria-label="Conversation"
    aria-live="off"
    aria-busy={props.streaming}
    tabIndex={0}
    aria-describedby="chat-scroll-hint"
    onScroll={function () {
      /* One geometry read and state write per frame, not per scroll event:
         a burst while dragging, and the scroll events a streaming append
         itself fires, coalesce to the latest position. Reading scrollHeight
         and clientHeight here also forced a layout on every event. */
      if (scrollFrame.current !== 0) {return;}
      scrollFrame.current = requestAnimationFrame(() => {
        scrollFrame.current = 0;
        const log = ref.current;
        if (!log) {return;}
        nearBottom.current = log.scrollHeight - log.scrollTop - log.clientHeight < STICK_SLACK_PX;
        /* A reader who scrolls up during a stream otherwise gets no sign that
           the turn kept growing below the fold, and no way back to it. */
        setShowJump(!nearBottom.current);
        props.onScroll?.(nearBottom.current);
      });
    }}
    className={cn(
      'agave-scroll flex flex-1 flex-col gap-6 overflow-y-auto px-gutter pt-6 focus-visible:outline-2 focus-visible:outline-primary max-drawer:px-4 max-drawer:pt-4',
      // Room for the jump key alone, so the newest turn clears it.
      // Toasts carry their own bottom clearance in the overlay padding.
      showJump ? 'pb-16' : 'pb-2',
    )}
  >
    <Transcript {...props} />
  </div>
  <p id="chat-scroll-hint" className="sr-only">Scrollable chat history. Use the Jump to latest button to return to the newest message.</p>
  <LogOverlay toasts={props.toasts} showJump={showJump} onJump={jumpToLatest} onDismiss={props.onDismissToast} pendingConfirm={props.pendingConfirm} onConfirmPending={props.onConfirmPending} onCancelPending={props.onCancelPending} />
  </div>
);
});