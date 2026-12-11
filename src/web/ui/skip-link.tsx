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
      /* `not-sr-only` zeroes the padding (Tailwind's utility resets it), so
         the focused link would show bare text on the amber: re-assert the
         padding after it, or the one control a keyboard reader meets first
         has no visible padding or focus offset (SC 2.4.7). */
      'focus:not-sr-only focus:fixed focus:start-4 focus:top-4 focus:px-4 focus:py-2'
    }
  >
    {children}
  </a>
);
