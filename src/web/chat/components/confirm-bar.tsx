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
 *  closes every other layer in this shell. */
const confirmCopy = (pending: PendingConfirm) => {
  if (pending.kind === 'clear') {
    return { question: 'Clear this conversation?', confirmLabel: 'Confirm clear conversation', confirmText: 'Clear it' };
  }
  return {
    question: `Delete "${pending.label}"?`,
    confirmLabel: `Confirm delete conversation: ${pending.label}`,
    confirmText: 'Delete it',
  };
};

export const ConfirmBar = ({ pending, onConfirm, onCancel }: {
  pending: PendingConfirm | null;
  onConfirm: () => void;
  onCancel: () => void;
}) => {
  const confirmRef = useRef<HTMLButtonElement>(null);
  useEffect(() => {
    if (pending !== null) { confirmRef.current?.focus(); }
  }, [pending]);

  if (pending === null) { return null; }
  const copy = confirmCopy(pending);
  return (
    <div
      role="alertdialog"
      aria-label={copy.question}
      aria-describedby="confirm-bar-question"
      className="pointer-events-auto mx-auto flex w-full agave-measure flex-wrap items-center gap-2 rounded-lg border border-border-strong bg-popover px-4.5 py-3 text-sm shadow-overlay"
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
      <Button type="button" size="sm" onClick={onCancel} aria-label="Cancel">
        Keep
      </Button>
    </div>
  );
};
