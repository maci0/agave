import type { ReactNode } from 'react';

/**
 * The hints under an empty state: mono, 2xs, one short line each. They state
 * what the surface will and will not do before a turn runs, so the two chat
 * surfaces state it in the same shape rather than each inventing one.
 *
 * A static hint is plain text with a leading square mark, so it cannot be
 * mistaken for a control; only `HintAction` wears a frame, because only it
 * can be pressed. The mark is square (radius-xs), not a pill dot: pill is
 * reserved for the circular image remove on the ramp. */
export const HintChip = ({ children }: { children: ReactNode }) => (
  <span className="inline-flex min-h-6 items-center gap-2 px-2 font-mono text-2xs text-faint before:size-1 before:rounded-xs before:bg-success before:content-['']">
    {children}
  </span>
);

/** The one hint that is also a control. The label starts with the visible
 *  text, so voice control ("click /help for commands") still matches the
 *  button's name (WCAG 2.5.3 Label in Name). */
export const HintAction = ({ children, onClick, label }: { children: ReactNode; onClick: () => void; label: string }) => (
  <button
    type="button"
    onClick={onClick}
    aria-label={label}
    className="inline-flex min-h-11 items-center justify-center rounded-md border border-border bg-card px-3 py-1 font-mono text-2xs text-muted-foreground transition-colors hover:border-primary hover:text-primary"
  >
    {children}
  </button>
);
