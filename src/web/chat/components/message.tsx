import { CopyIcon, Mark, RegenerateIcon } from '../../ui/icons';
import { memo, useCallback, useEffect, useRef, useState } from 'react';
import { copyText, markdownReady, onIdle, renderMarkdown } from '../markdown';
import { fmtInt, fmtMilliseconds, fmtTokensPerSecond, truncateAnnounce } from '../format';
import type { Bubble, StreamStats } from '../types';
import { cn } from '../../ui/cn';

const THINKING_GLYPH = '…';

/** Write `next` into an element, appending only what is new. Rebuilding
 *  textContent on every token re-copied the whole string and re-ran line
 *  wrapping; appending the delta keeps a flush proportional to the tokens that
 *  arrived. A stream that no longer extends what is on screen (a rebuild, a
 *  regenerated turn) refills instead of appending. */
const appendDelta = (element: HTMLElement, painted: string, next: string): string => {
  const node = element.firstChild;
  if (node instanceof Text && next.startsWith(painted)) {
    node.appendData(next.slice(painted.length));
    return next;
  }
  element.textContent = next;
  return next;
};

type MessageBodyProps = {
  text: string;
  phase: Bubble['phase'];
  /** Called once per finished turn with the rendered response text, for the
   *  screen-reader announcement. A late markdown upgrade must not repeat it. */
  onRendered: (rendered: string) => void;
};

/**
 * The body of an assistant turn.
 *
 * Preact owns the element, not its children: the streaming path appends text
 * nodes and the final path fills the same node from sanitized markdown, so a
 * turn that goes from hundreds of partial tokens to a full markdown render
 * costs one reconcile rather than a re-render per token.
 */
export const MessageBody = memo(({ text, phase, onRendered }: MessageBodyProps) => {
  const ref = useRef<HTMLDivElement>(null);
  const painted = useRef('');
  const announced = useRef<string | null>(null);

  useEffect(() => {
    const element = ref.current;
    if (!element) {return;}
    if (phase === 'streaming') {
      painted.current = appendDelta(element, painted.current, text);
      return;
    }
    if (phase === 'thinking') {
      element.textContent = THINKING_GLYPH;
      /* The glyph is what the node holds, so the next stream paint does not
         extend it. `painted` tracks the text on screen, not the response. */
      painted.current = THINKING_GLYPH;
      return;
    }
    if (phase === 'error') {
      element.textContent = text;
      painted.current = text;
      return;
    }
    element.textContent = '';
    painted.current = '';
    renderMarkdown(element, text);
    if (announced.current !== text) {
      announced.current = text;
      onRendered(truncateAnnounce(element.textContent, 200));
    }
    if (!markdownReady()) {
      /* The libraries were still in flight, so rebuild once they land,
         one message per idle slot, never a whole history in one task. */
      onIdle(() => {
        if (element.isConnected) { renderMarkdown(element, text); }
      });
    }
  }, [text, phase, onRendered]);

  return (
    /* While thinking, the node holds only the "…" glyph: a screen reader
       browsing the turn hears a bare ellipsis (or nothing), never that the
       model is still working. The visible glyph stays the paint target the
       streaming path replaces; the state is named on the element itself
       (WCAG 4.1.3), and the name clears with the glyph once text lands. */
    <div
      ref={ref}
      aria-label={phase === 'thinking' ? 'Thinking' : undefined}
      aria-busy={phase === 'thinking' || phase === 'streaming' ? true : undefined}
      className={cn('agave-prose min-w-0', phase === 'thinking' && 'animate-pulse-soft text-faint')}
    />
  );
});

const StatsLine = ({ stats }: { stats: StreamStats }) => {
  const total = Math.trunc(stats.time) + (Math.trunc(stats.pfMs) || 0);
  const decode = `${fmtInt(stats.tokens)} tok @ ${fmtTokensPerSecond(stats.tps, 2)}`;
  const prefill = `${fmtInt(stats.pfTok)} tok @ ${fmtTokensPerSecond(stats.pfTps, 1)}`;
  return (
    <div className="mt-2.5 flex flex-wrap gap-x-4 border-t border-divider pt-2.5 font-mono text-2xs text-faint">
      <span>
        decode <span className="font-medium text-primary">{decode}</span>
      </span>
      {stats.pfTok === 0 ? null : (
        <span>
          prefill <span className="font-medium text-primary">{prefill}</span>
        </span>
      )}
      {stats.pfMs === 0 ? null : (
        <span>
          TTFT <span className="font-medium text-primary">{fmtMilliseconds(stats.pfMs)}</span>
        </span>
      )}
      <span>
        total <span className="font-medium text-primary">{fmtMilliseconds(total)}</span>
      </span>
    </div>
  );
};

type MessageProps = {
  bubble: Bubble;
  showStats: boolean;
  /** True for the newest assistant turn, the only one that can be retried. */
  canRegenerate: boolean;
  onRegenerate: () => void;
  onRendered: (id: number, rendered: string) => void;
};

const COPY_REVERT_MS = 2000;

/** The row under a response: copy and regenerate. Revealed with the message on
 *  hover or focus, always shown on touch (see .agave-reveal). */
const ACTION =
  'agave-reveal inline-flex min-h-11 items-center gap-1.5 rounded-md px-2.5 py-1 font-mono text-2xs text-faint ' +
  'transition-colors hover:bg-muted hover:text-primary';

/** Copy a finished response.
 *
 *  The name reports the result. The key kept a fixed `aria-label="Copy
 *  response"` while the visible text swapped to "Copied" or "Failed", so a
 *  screen-reader user pressing it heard nothing about whether the write
 *  landed — the state lived only in the pixels (WCAG 4.1.3). The name carries
 *  the outcome and reverts with the text. */
const CopyResponse = ({ text }: { text: string }) => {
  const [label, setLabel] = useState('Copy');
  const copy = useCallback(() => {
    void copyText(text).then((result) => {
      setLabel(result === 'copied' ? 'Copied' : 'Failed');
      setTimeout(() => { setLabel('Copy'); }, COPY_REVERT_MS);
    });
  }, [text]);
  return (
    <button type="button" onClick={copy} aria-label={label === 'Copy' ? 'Copy response' : `Copy response: ${label}`} className={ACTION}>
      {/* Size-3.5 beside 2xs text: the brand guide's message-action step
          (docs/brand/README.md, Icons), not size-4, which is the toolbar step. */}
      <CopyIcon className="size-3.5" aria-hidden="true" />
      {label}
    </button>
  );
};

/** Replay the newest assistant turn. A failed turn's Retry is the way out
 * of the error, so it stays visible instead of hiding behind a hover. */
const RegenerateButton = ({ retry, onRegenerate }: { retry: boolean; onRegenerate: () => void }) => (
  <button
    type="button"
    onClick={onRegenerate}
    aria-label={retry ? 'Retry generating response' : 'Regenerate response'}
    className={retry ? ACTION.replace('agave-reveal ', '') : ACTION}
  >
    <RegenerateIcon className="size-3.5" aria-hidden="true" />
    {retry ? 'Retry' : 'Regenerate'}
  </button>
);

const Message = memo(({ bubble, showStats, canRegenerate, onRegenerate, onRendered }: MessageProps) => {
  const isUser = bubble.role === 'user';
  const roleId = `msg-role-${bubble.id}`;
  const failed = bubble.phase === 'error';
  const canCopy = !isUser && !failed && bubble.phase === 'done';
  const handleRendered = useCallback((rendered: string) => { onRendered(bubble.id, rendered); }, [bubble.id, onRendered]);
  return (
    <div
      role="group"
      aria-labelledby={roleId}
      className={cn(
        'group mx-auto flex w-full agave-measure flex-col gap-1',
        isUser ? 'items-end' : 'items-start',
        /* A finished turn renders once and does not change again, so the
           browser may skip its layout and paint while it is off screen (see
           .agave-offscreen in theme.css). The live turn and the thinking
           glyph stay fully rendered: they are what the reader is watching. */
        bubble.phase === 'done' || bubble.phase === 'error' ? 'agave-offscreen' : false,
      )}
    >
      <span
        id={roleId}
        className={cn('inline-flex items-center gap-1.5 px-1 font-mono text-xs font-medium', isUser ? 'text-faint' : 'text-primary')}
      >
        {isUser ? null : <Mark size="sm" />}
        {/* Color alone never carries the speaker: user is faint, assistant is
            primary. The words themselves are the cue (WCAG 1.4.1). */}
        {isUser ? 'You' : 'agave'}
      </span>
      <div
        dir="auto"
        className={cn(
          'relative min-w-0 max-w-full rounded-lg text-base',
          failed && 'w-full border border-destructive bg-destructive/10 px-4.5 py-3.5 text-sm text-destructive-foreground',
          !isUser && !failed && 'w-full px-1 py-1',
          isUser && 'max-w-4/5 rounded-ee-xs bg-primary/10 px-4.5 py-3',
        )}
      >
        {bubble.image === undefined ? null : (
          <img className="mb-2 block max-w-50 rounded-md border border-divider" src={bubble.image} alt="Attached image" width={200} height={80} loading="lazy" decoding="async" draggable={false} />
        )}
        {isUser ? <div className="agave-prose min-w-0">{bubble.text}</div> : <MessageBody text={bubble.text} phase={bubble.phase} onRendered={handleRendered} />}
      </div>
      {bubble.stats && showStats ? <StatsLine stats={bubble.stats} /> : null}
      {canCopy || canRegenerate ? (
        <div className="flex gap-1">
          {canCopy ? <CopyResponse text={bubble.text} /> : null}
          {canRegenerate ? <RegenerateButton retry={failed} onRegenerate={onRegenerate} /> : null}
        </div>
      ) : null}
    </div>
  );
});

export { Message };
