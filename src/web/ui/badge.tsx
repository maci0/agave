import { cva, type VariantProps } from 'class-variance-authority';
import type { HTMLAttributes } from 'react';
import { cn } from './cn';

/** Badge: the header model name, the context-window counter, status pills.
 *  `rounded-sm`, not a pill: the radius ramp's pill is reserved for the
 *  circular image remove, and a pill badge is the stock shadcn look.
 *  `warning` text is --color-destructive-foreground (the light clay red,
 *  4.7:1 on the wash), not --color-primary-foreground (the ink on a solid
 *  primary key), which would fall below 4.5:1 on the same wash. */
const badgeVariants = cva(
  'inline-flex max-w-50 items-center truncate rounded-sm border px-2.5 py-1 font-mono text-xs',
  {
    variants: {
      variant: {
        default: 'border-border bg-popover text-muted-foreground',
        warning: 'border-destructive bg-destructive/10 text-destructive-foreground',
        primary: 'border-primary bg-primary/10 text-primary',
        invisible: 'hidden',
      },
    },
    defaultVariants: { variant: 'default' },
  },
);

type BadgeProps = HTMLAttributes<HTMLSpanElement> & VariantProps<typeof badgeVariants>;

/** Span badge. Pass a `title` and `aria-label` when the text is truncated. */
export const Badge = ({ className, variant, ...props }: BadgeProps) =>
  <span className={cn(badgeVariants({ variant }), className)} {...props} />;

export { badgeVariants };
