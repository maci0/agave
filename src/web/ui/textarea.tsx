import type { TextareaHTMLAttributes } from 'react';
import { cn } from './cn';

/** Multiline input: system prompt, message composer. The disabled wash
 *  matches `Button`'s 60% (see button.tsx): the field's own text is the
 *  only thing a reader with a model still loading can still read. */
export const Textarea = ({ className, ...props }: TextareaHTMLAttributes<HTMLTextAreaElement>) => (
  <textarea
    className={cn(
      'w-full rounded-md border border-input bg-background px-3 py-2 text-sm text-foreground',
      'transition-border duration-instant',
      'focus-visible:border-primary focus-visible:shadow-focus',
      'disabled:pointer-events-none disabled:opacity-60',
      className,
    )}
    {...props}
  />
);