import { CloseIcon, DeleteIcon, NewIcon } from '../../ui/icons';
import { Button } from '../../ui/button';
import { cn } from '../../ui/cn';
import type { ReactNode } from 'react';
import type { ConvRecord } from '../types';

export type SidebarProps = {
  conversations: Array<ConvRecord> | null;
  loadError: string | null;
  /** A turn is in flight: the mutating actions wait for it. */
  streaming: boolean;
  onSelect: (id: string) => void;
  /** True only when the deletion ran; a cancelled confirmation is false. */
  onDelete: (id: string) => boolean;
  onNew: () => void;
  onRetryLoad: () => void;
  /** Hide the drawer-only close control. */
  onClose?: () => void;
};

/** The non-list states of the sidebar: loading, empty, and the retry after a
 *  failed fetch. Inline-start aligned like the rows they replace: a centered
 *  block is the stock resting state of every generated list, and here it would
 *  also jump sideways when the first conversation loads. */
const ListState = ({ children }: { children: ReactNode }) => (
  <div className="px-3 py-5 font-mono text-xs text-faint">{children}</div>
);

const RetryState = ({ message, onRetry }: { message: string; onRetry: () => void }) => (
  <ListState>
    {message}
    <div className="mt-2.5">
      <Button type="button" variant="primaryOutline" size="sm" onClick={onRetry} aria-label="Retry loading conversations">
        Retry
      </Button>
    </div>
  </ListState>
);

/** One row: the title button and the delete control beside it. */
const ConversationRow = ({ conversation, streaming, onSelect, onDelete }: {
  conversation: ConvRecord;
  streaming: boolean;
  onSelect: (id: string) => void;
  onDelete: (id: string) => boolean;
}) => {
  const label = conversation.title ?? 'Untitled conversation';
  /* The active row is the one the user is in. Selecting it again is a no-op,
     and a disabled copy says so instead of loading the same log back. */
  const isActive = conversation.active === true;
  const name = label.trim() === '' ? 'Untitled conversation' : label;
  const wait = 'Wait for the current turn to finish';
  const selectLabel = streaming && !isActive ? `${wait}. ${name}` : name;
  let selectTitle: string | undefined = undefined;
  if (isActive) { selectTitle = 'Current conversation'; }
  else if (streaming) { selectTitle = wait; }
  const deleteLabel = streaming ? `${wait}. Delete conversation: ${label}` : `Delete conversation: ${label}`;
  const deleteTitle = streaming ? wait : 'Delete conversation';
  return (
    <li
      className={cn(
        'mb-0.5 flex items-center gap-1 rounded-md border border-transparent ps-3 pe-0.5 transition-colors',
        isActive ? 'border-primary/25 bg-primary/10' : 'hover:bg-muted',
      )}
    >
      <button
        type="button"
        onClick={function () { onSelect(conversation.id); }}
        aria-label={selectLabel}
        aria-current={isActive ? 'true' : undefined}
        disabled={streaming || isActive}
        title={selectTitle}
        className="flex min-h-11 min-w-0 flex-1 items-center rounded-sm text-start"
      >
        <span
          className={cn('flex-1 truncate text-sm', conversation.active === true ? 'text-foreground' : 'text-muted-foreground')}
          title={conversation.title}
        >
          {label}
        </span>
      </button>
      <button
        type="button"
        onClick={function () { onDelete(conversation.id); }}
        disabled={streaming}
        aria-label={deleteLabel}
        title={deleteTitle}
        className="inline-flex size-11 shrink-0 items-center justify-center rounded-xs text-muted-foreground transition-colors hover:bg-destructive/10 hover:text-destructive"
      >
        <DeleteIcon className="size-5" aria-hidden="true" />
      </button>
    </li>
  );
};

const ConversationList = ({ conversations, loadError, streaming, onSelect, onDelete, onRetryLoad }: SidebarProps) => {
  if (loadError !== null) { return <RetryState message={loadError} onRetry={onRetryLoad} />; }
  if (conversations === null) { return <ListState>Loading conversations…</ListState>; }
  if (conversations.length === 0) {
    return (
      <ListState>
        No conversations yet.
        <br />
        Use <strong className="font-medium text-muted-foreground">New</strong> to start.
      </ListState>
    );
  }
  return (
    <ul aria-label="Conversations" className="m-0 list-none p-0">
      {conversations.map((conversation) =>
        (
          <ConversationRow
            key={conversation.id}
            conversation={conversation}
            streaming={streaming}
            onSelect={onSelect}
            onDelete={onDelete}
          />
        )
      )}
    </ul>
  );
};

/** The conversation drawer body, shared by the desktop column and the mobile
 *  sheet so both surfaces stay identical.
 *
 *  The heading carries a fixed id so the mobile sheet can point
 *  `aria-labelledby` at it: inside the drawer this whole panel is the dialog's
 *  content, and the Radix dialog carried no title of its own, so a screen
 *  reader announced the sheet as an unnamed dialog. On the desktop column the
 *  dialog is not involved and `aside`'s `aria-label` names the landmark. */
export const Sidebar = (props: SidebarProps) => (
  <div className="flex h-full w-full flex-col bg-card">
    <div className="flex shrink-0 items-center justify-between gap-2 border-b border-divider px-3 py-3">
      <h2 id="sidebar-heading" className="font-mono text-xs font-medium text-faint">Conversations</h2>
      <div className="flex shrink-0 items-center gap-1.5">
        <Button type="button" variant="primaryOutline" size="sm" onClick={props.onNew} disabled={props.streaming} title={props.streaming ? 'Wait for the current turn to finish' : undefined} aria-label={props.streaming ? 'Wait for the current turn to finish. New conversation' : 'New conversation'}>
          <NewIcon className="size-4" aria-hidden="true" />
          New
        </Button>
        {props.onClose ? (
          <Button type="button" variant="plain" size="iconSm" onClick={props.onClose} aria-label="Close conversations">
            <CloseIcon className="size-5" aria-hidden="true" />
          </Button>
        ) : null}
      </div>
    </div>
    {/* TabIndex 0: the list scrolls past its box on a short viewport, and
        without a keyboard stop there is no way to reach the rows below the
        fold (WCAG 2.1.1). The hint names the region for the reader who lands
        on it; .agave-scroll draws the inset ring (WCAG 2.4.7). */}
    <div
      className="agave-scroll flex-1 overflow-y-auto p-2"
      tabIndex={0}
      role="region"
      aria-label="Conversation list"
      aria-describedby="sidebar-scroll-hint"
    >
      <ConversationList {...props} />
    </div>
    <p id="sidebar-scroll-hint" className="sr-only">Scrollable conversation list. Use Tab to move through the conversations.</p>
  </div>
);