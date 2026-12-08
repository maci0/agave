/**
 * "Skip to message input": off-screen until focused, then pinned to the top
 * inline-start corner above everything else. Both chat surfaces render it first
 * in the tab order.
 *
 * The href target must be focusable (`tabIndex={-1}` on the field): an anchor
 * to a non-focusable id moves the viewport but leaves focus on the link, so
 * the next Tab press lands on the second stop instead of past the header
 * chrome the link exists to skip (WCAG 2.4.1).
 */
export const SkipLink = ({ href, children }: { href: string; children: string }) => (
  <a
    href={href}
    className={
      'sr-only z-100 rounded-md bg-primary px-4 py-2 font-mono text-sm font-medium text-primary-foreground ' +
      'focus:not-sr-only focus:fixed focus:start-4 focus:top-4'
    }
  >
    {children}
  </a>
);
