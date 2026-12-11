import { useEffect, useRef } from 'react';
import { Button } from '../../ui/button';
import type { PendingConfirm } from '../hooks';

/** The question either surface asked, rendered where the reader already is.
 *
 *  Arming swaps the asking control's spot for the question; here the bar
 *  rides over the transcript beside the toasts, so a clear asked from the
 *  header, a delete asked from the sidebar row, and a `/clear` typed into
 *  the composer all land in one place with one pair of answers. The confirm
 *  key takes focus when the bar appears: the next Enter is the answer the
 *  reader is being asked for, and leaving focus on a control that just
 *  armed (or unmounted) would strand it on the body. Escape cancels, as it
 *  closes every other layer in this shell: it returns focus to the field
 *  that asked, the same return a Radix dialog makes on close. Confirming
 *  lets the caller move focus itself (the composer after a clear, the
 *  next row after a delete). */
/* Accessible names start with the printed word, so voice control can name
   what it sees (WCAG 2.5.3 Label in Name): "click Clear it" matches a key
   named "Clear it. Confirm clear conversation", where the old name
   ("Confirm clear conversation") matched nothing on screen. The action
   still rides in the name for a reader who lands on the key cold. */
const confirmCopy = (pending: PendingConfirm) => {
  if (pending.kind === 'clear') {
    return { question: 'Clear this conversation?', confirmLabel: 'Clear it. Confirm clear conversation', confirmText: 'Clear it' };
  }
  return {
    question: `Delete "${pending.label}"?`,
    confirmLabel: `Delete it. Confirm delete conversation: ${pending.label}`,
    confirmText: 'Delete it',
  };
};

export const ConfirmBar = ({ pending, onConfirm, onCancel }: {
  pending: PendingConfirm | null;
  onConfirm: () => void;
  onCancel: () => void;
}) => {
  const confirmRef = useRef<HTMLButtonElement>(null);
  const returnRef = useRef<HTMLElement | null>(null);
  useEffect(() => {
    if (pending === null) { return; }
    /* The asking control: the composer field for a slash command, the
       focused sidebar row or header key otherwise. Captured before the
       confirming key takes focus, returned to on cancel (WCAG 2.4.3). */
    returnRef.current = document.activeElement instanceof HTMLElement ? document.activeElement : null;
    confirmRef.current?.focus();
  }, [pending]);
  /* `pending` identity in the effect above re-arms on every new ask (each
     `requestDelete`/`requestClear` builds a fresh object), so a re-arm
     while the bar is up simply re-captures the confirm key it focused;
     `onCancel` then returns there. Guarded by the contains check below. */
  const cancel = (): void => {
    onCancel();
    const target = returnRef.current;
    if (target !== null && target.isConnected && target !== confirmRef.current) {
      target.focus();
    }
  };

  if (pending === null) { return null; }
  const copy = confirmCopy(pending);
  return (
    <div
      role="alertdialog"
      aria-label={copy.question}
      aria-describedby="confirm-bar-question"
      className="pointer-events-auto mx-auto flex w-full agave-measure flex-wrap items-center gap-2 rounded-md border border-border-strong bg-popover px-4.5 py-3 text-sm shadow-overlay"
    >
      <span id="confirm-bar-question" className="flex-1">{copy.question}</span>
      <Button
        ref={confirmRef}
        type="button"
        size="sm"
        variant="destructiveSolid"
        onClick={onConfirm}
        aria-label={copy.confirmLabel}
      >
        {copy.confirmText}
      </Button>
      <Button type="button" size="sm" onClick={cancel} aria-label="Keep">
        Keep
      </Button>
    </div>
  );
};
