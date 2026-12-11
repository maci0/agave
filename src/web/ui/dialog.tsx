import {
  Close,
  Content,
  Description,
  Overlay,
  Portal,
  Root,
  Title,
} from '@radix-ui/react-dialog';
import { CloseIcon } from './icons';
import type { ComponentProps } from 'react';
import { cn } from './cn';

/**
 * Modal dialog.
 *
 * Radix supplies the focus trap, the `aria-modal` wiring, Escape handling and
 * the focus restore that the hand-rolled modal reimplemented. `side="left"`
 * turns the same primitive into the mobile conversation drawer, which is the
 * one place this surface uses a sheet instead of a centered card.
 */
export const Dialog = (props: ComponentProps<typeof Root>) => <Root data-slot="dialog" {...props} />;

type DialogContentProps = ComponentProps<typeof Content> & {
  /** `left` renders a drawer pinned to the inline start edge. */
  side?: 'center' | 'left';
  /** Hide the built-in close button; the drawer carries its own. */
  hideClose?: boolean;
};

/** The centered card. Only top and the inline-start edge are pinned:
 *  `inset-1/2` would also pin the inline-end and bottom edges at 50%, which
 *  collapses the box to zero height. The inline-start pin keeps the card
 *  centered in an RTL page too: `left-1/2` with a physical `-translate-x-1/2`
 *  still centers, but `start-1/2` resolves to `right` there, so the shift
 *  must follow it (`translate-x` has no logical twin, hence the RTL flip). */
/* Width and height cap are theme tokens (--container-dialog, --max-height-dialog). */
const centerClass =
  'top-1/2 start-1/2 w-dialog max-h-dialog -translate-x-1/2 -translate-y-1/2 rtl:translate-x-1/2 overflow-y-auto rounded-md p-7';

const overlayClass =
  'fixed inset-0 z-40 bg-scrim transition-opacity duration-fast data-[state=closed]:opacity-0 data-[state=open]:opacity-100';

export const DialogContent = ({ className, children, side = 'center', hideClose, ...props }: DialogContentProps) => (
  <Portal>
    <Overlay className={overlayClass} />
    <Content
      className={cn(
        'fixed z-50 border border-border bg-popover text-popover-foreground shadow-overlay',
        side === 'center' ? centerClass : 'inset-y-0 start-0 flex w-(--spacing-sidebar) max-w-drawer flex-col border-e',
        className,
      )}
      {...props}
    >
      {children}
      {hideClose === true ? null : (
        <Close
          /* Hover wash is --color-muted, the token every other hover fill uses
             (Button ghost/plain, sidebar row, composer); bg-card here drifted
             from that one token, the same drift theme.css records for the
             think-block summary. */
          className="absolute end-4 top-4 inline-flex size-11 items-center justify-center rounded-sm text-faint transition-colors hover:bg-muted hover:text-foreground"
          aria-label="Close dialog"
        >
          <CloseIcon className="size-5" aria-hidden="true" />
        </Close>
      )}
    </Content>
  </Portal>
);

export const DialogTitle = ({ className, children, ...props }: ComponentProps<typeof Title>) => (
  <Title className={cn('flex items-center gap-2 font-mono text-lg font-medium text-foreground', className)} {...props}>{children}</Title>
);

/** The dialog's accessible description. Radix warns in the console and omits
 *  `aria-describedby` when a dialog has neither a `Description` nor the
 *  attribute (WCAG 4.1.2): nothing breaks for a screen reader, but the warning
 *  is the only signal that the description slot was never decided. Prefer a
 *  real description; pass empty text only when the title alone is intended. */
export const DialogDescription = ({ className, children, ...props }: ComponentProps<typeof Description>) => (
  <Description className={cn('text-sm text-muted-foreground', className)} {...props}>{children}</Description>
);
