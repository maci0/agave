/* Server chat UI, embedded by src/server/server.zig, not the WASM shell.
   Source of truth is the .tsx sources: `scripts/build-web.sh` refreshes the
   committed app.js and style.css. */

import { useCallback, useEffect, useState, type ReactNode } from 'react';
import { createRoot } from 'react-dom/client';
import { AboutDialog } from './chat/components/about-dialog';
import { AppHeader } from './chat/components/app-header';
import { Composer as ComposerForm } from './chat/components/composer';
import { MessageList } from './chat/components/message-list';
import { Sidebar, type SidebarProps } from './chat/components/sidebar';
import { Dialog, DialogContent } from './ui/dialog';
import { SkipLink } from './ui/skip-link';
import {
  type Announce,
  type PushToast,
  chatRequestBody,
  regenerateBody,
  useAnnouncer,
  useBubbleLog,
  useChatTurn,
  useConversations,
  useImageAttachment,
  useModelInfo,
  useSettings,
  useToasts,
} from './chat/hooks';
import { fmtInt, fmtPercent, localDateYmd, writingDirection } from './chat/format';
import type { Toast } from './chat/types';

const DRAWER_BREAKPOINT = '(max-width: 700px)';

const HELP_TEXT = [
  '**Commands:**',
  '- `/clear` / `/reset`: Clear conversation',
  '- `/stats`: Toggle generation statistics',
  '- `/context` / `/ctx`: Show context window usage',
  '- `/model`: Show model name',
  '- `/regenerate`: Re-run the last message and replace its answer',
  '- `/help`: Show this help',
  '',
  '**Shortcuts:**',
  '- `Enter`: Send message',
  '- `Shift+Enter`: New line',
  '- `Escape`: Stop generation, or close the topmost panel, question or dialog',
  '',
  'Use the settings panel to configure temperature, top-p, max tokens, and system prompt.',
].join('\n');

/** Every slash command `runSlash` accepts, for the unknown-command reply. One
 *  list, so the reply cannot name a command the handler refuses, and a typo a
 *  command away is pointed at it the way the REPL points at its own. */
const SLASH_COMMANDS = ['/clear', '/reset', '/stats', '/context', '/ctx', '/model', '/regenerate', '/help'] as const;

/** Within two substitutions, or one insertion or deletion, of `b`. */
const closeSlashMatch = (a: string, b: string): boolean => {
  if (a.length === b.length) {
    let diffs = 0;
    for (let index = 0; index < a.length; index += 1) {
      if (a[index] !== b[index]) {diffs += 1;}
      if (diffs > 2) {return false;}
    }
    return diffs > 0;
  }
  const shorter = a.length < b.length ? a : b;
  const longer = a.length < b.length ? b : a;
  if (longer.length - shorter.length !== 1) {return false;}
  let shortIndex = 0;
  let skips = 0;
  for (let longIndex = 0; longIndex < longer.length && shortIndex < shorter.length; longIndex += 1) {
    if (shorter[shortIndex] === longer[longIndex]) {
      shortIndex += 1;
    } else {
      skips += 1;
      if (skips > 1) {return false;}
    }
  }
  return true;
};

/** Closest command to `text`, or null. A prefix ("cont" for "/context") is
 *  the common truncation; an edit distance over 2 never suggests, or
 *  unrelated input reads as a typo. Two characters or fewer cannot say which
 *  command was meant, so they get no suggestion. */
const suggestSlashCommand = (text: string): string | null => {
  if (text.length <= 2) {return null;}
  for (const name of SLASH_COMMANDS) {
    if (name !== text && name.startsWith(text)) {return name;}
  }
  for (const name of SLASH_COMMANDS) {
    if (closeSlashMatch(text, name)) {return name;}
  }
  return null;
};

type ChatShellProps = {
  header: ReactNode;
  sidebar: ReactNode;
  log: ReactNode;
  composer: ReactNode;
  announcement: string;
  about: ReactNode;
};

/** The page frame: skip link, header, the two columns, and the live region. */
const ChatShell = ({ header, sidebar, log, composer, announcement, about }: ChatShellProps) => (
  <div className="flex h-dvh flex-col overflow-hidden bg-background text-foreground">
    <SkipLink href="#msg">Skip to message input</SkipLink>
    {header}
    <div className="relative z-1 flex flex-1 overflow-hidden">
      {sidebar}
      <main className="flex min-w-0 flex-1 flex-col">
        {log}
        {composer}
      </main>
    </div>
    <div id="sr-announce" className="sr-only" aria-live="polite" aria-atomic="true">{announcement}</div>
    {about}
  </div>
);

/** Render the sidebar, as a desktop column or as a sheet below the breakpoint. */
const ConversationPanel = ({
  isDrawer,
  drawerOpen,
  onDrawerChange,
  sidebarProps,
}: {
  isDrawer: boolean;
  drawerOpen: boolean;
  onDrawerChange: (open: boolean) => void;
  sidebarProps: SidebarProps;
}) => {
  if (!isDrawer) {
    return (
      <aside id="sidebar" aria-label="Conversations" className="z-20 w-sidebar shrink-0 border-e border-divider">
        <Sidebar {...sidebarProps} />
      </aside>
    );
  }
  // Radix supplies the scrim, the focus trap and the inert backdrop.
  return (
    <Dialog open={drawerOpen} onOpenChange={onDrawerChange}>
      <DialogContent
        id="sidebar"
        side="left"
        hideClose
        aria-labelledby="sidebar-heading"
        aria-describedby={undefined}
        onCloseAutoFocus={function (event) {
          /* No Radix Trigger owns this dialog, so the default restore has no
             target and focus fell to the body. Return it to the menu key. */
          event.preventDefault();
          document.querySelector<HTMLElement>('#sidebar-toggle')?.focus();
        }}
      >
        <Sidebar {...sidebarProps} onClose={function () { onDrawerChange(false); }} />
      </DialogContent>
    </Dialog>
  );
};

/** Answer `/context` from the last `/v1/models` refresh. */
const reportContext = (reply: (text: string) => void, model: ReturnType<typeof useModelInfo>): void => {
  void model.refresh().then((record) => {
    const used = record?.kv_seq_len ?? 0;
    const max = record?.ctx_size ?? 0;
    if (record === null || max <= 0) { reply('Could not retrieve context info.'); return; }
    reply(`Context: **${fmtInt(used)} / ${fmtInt(max)}** tokens (${fmtPercent(used / max, 1)} used)`);
  });
};

/** A counter the composer watches to pull focus back after a turn. */
const useFocusToken = () => {
  const [focusToken, setFocusToken] = useState(0);
  const focusComposer = useCallback(() => {
    setFocusToken((token) => token + 1);
  }, []);
  return { focusToken, focusComposer };
};

/** Mirror document.hidden onto <html> so theme.css pauses animations on hidden tabs. */
const usePageHiddenAttribute = (): void => {
  useEffect(() => {
    const sync = function () {
      if (document.hidden) {
        document.documentElement.dataset['pageHidden'] = 'true';
      } else {
        delete document.documentElement.dataset['pageHidden'];
      }
    };
    sync();
    document.addEventListener('visibilitychange', sync);
    return function () {
      document.removeEventListener('visibilitychange', sync);
      delete document.documentElement.dataset['pageHidden'];
    };
  }, []);
};

/** The chrome around the conversation: the About dialog, the mobile drawer, the
 *  viewport breakpoint, and the Escape ladder that closes one layer at a time. */
const useShellChrome = (settings: ReturnType<typeof useSettings>, stopGeneration: () => void, pendingConfirm: ReturnType<typeof useConversations>['pendingConfirm'], cancelPending: () => void, focusComposer: () => void) => {
  const [aboutOpen, setAboutOpen] = useState(false);
  const [drawerOpen, setDrawerOpen] = useState(false);
  const [isDrawer, setIsDrawer] = useState(false);

  useEffect(() => {
    const query = globalThis.matchMedia(DRAWER_BREAKPOINT);
    const sync = function () {
      setIsDrawer(query.matches);
      /* Leaving the drawer breakpoint drops the sheet; otherwise the chat
         stays behind a scrim with no visible way to close it. */
      if (!query.matches) { setDrawerOpen(false); }
    };
    sync();
    query.addEventListener('change', sync);
    return function () { query.removeEventListener('change', sync); };
  }, []);

  const { togglePanel: closeSettings, open: settingsOpen } = settings;
  const onEscapeKey = useCallback((event: KeyboardEvent) => {
    if (event.key !== 'Escape') {return;}
    if (aboutOpen) { setAboutOpen(false); }
    /* Escape is the confirm bar's cancel key (its own handler returns focus
       on a pointer cancel); routing it through the composer keeps the one
       Escape path from dropping focus to the body (WCAG 2.4.3). */
    else if (pendingConfirm !== null) { cancelPending(); focusComposer(); }
    else if (drawerOpen) { setDrawerOpen(false); }
    else if (settingsOpen) { closeSettings(); }
    else { stopGeneration(); }
  }, [aboutOpen, cancelPending, closeSettings, drawerOpen, focusComposer, pendingConfirm, settingsOpen, stopGeneration]);

  useEffect(() => {
    document.addEventListener('keydown', onEscapeKey);
    return function () { document.removeEventListener('keydown', onEscapeKey); };
  }, [onEscapeKey]);

  return { aboutOpen, setAboutOpen, drawerOpen, setDrawerOpen, isDrawer };
};

/** Every state slice the shell renders, wired together. */
const useChatState = (announce: Announce, focusComposer: () => void) => {
  const { toasts, pushToast, dismissToast } = useToasts();
  const model = useModelInfo(pushToast);
  const settings = useSettings(announce);
  const log = useBubbleLog();
  const convs = useConversations({ log, announce, pushToast });
  /* The active conversation id, read the way the composer reads it for its
     draft key below: an attachment staged for one chat must not survive
     into the next. */
  const activeId = convs.conversations?.find((conversation) => conversation.active === true)?.id ?? 'new';
  const image = useImageAttachment({ vision: model.vision, visionKnown: model.visionKnown, announce, pushToast, draftKey: activeId });
  const turn = useChatTurn({
    log,
    announce,
    onTurnEnd () { void model.refresh(); void convs.load(); focusComposer(); },
  });
  return { toasts, pushToast, dismissToast, model, log, convs, image, turn, settings, activeId };
};

/* Retry of a failed regenerate reuses its key: the first attempt already
   Popped the server reply, so a fresh key would pop a second. */
const regenerateKey = (turn: ReturnType<typeof useChatTurn>, bubbles: ReturnType<typeof useBubbleLog>['bubbles']): string | undefined => {
  const failedId = turn.failedRequestId();
  const last = bubbles.at(-1);
  return failedId !== null && last?.role === 'assistant' && last.phase === 'error' ? failedId : undefined;
};

/** Whether a regenerate can replay from this log. Needs a stored assistant
 *  reply to pop (done, preceded by its user turn), a stored user turn at the
 *  end (a failed send whose user turn survived), or a failed regenerate
 *  (already popped, so its Retry replays under the same key). A failed
 *  regular turn is none of those: its user turn was rolled back, so posting
 *  there 400s or pops the answer before it. Client-only slash replies are
 *  skipped: they were never stored. */
const canRegenerateFrom = (bubbles: ReturnType<typeof useBubbleLog>['bubbles']): boolean => {
  const stored = bubbles.filter((bubble) => bubble.local !== true);
  const last = stored.at(-1);
  if (last === undefined) {return false;}
  if (last.role === 'user') {return true;}
  if (last.phase === 'error' && last.fromRegenerate === true) {return true;}
  return last.phase === 'done' && stored.at(-2)?.role === 'user';
};

/** The `/model` reply. "Model: unknown" named no way onward and read as a
 *  model name while the same page's badge offered a retry for exactly this
 *  state. Name the unresolved state the way the badge does, and point at
 *  `/help` like every other dead end in this log. */
const modelReply = (name: string): string => name === ''
  ? 'No model loaded yet. The server may be offline; use the Retry control by the model name at the top, or type `/help` for commands.'
  : `Model: **${name}**`;

/** The markdown export, the log downloaded as `agave-chat-<date>.md`. Defined
 *  after its caller here only because lint reads const order top-down; the
 *  call above runs after module init either way. */
const useExportConversation = ({ log, pushToast }: {
  log: ReturnType<typeof useBubbleLog>;
  pushToast: PushToast;
}) => useCallback(() => {
  /* Local slash replies were never sent to the server, so an export that
     carried them read as model output the conversation never had. */
  const markdown = log.bubbles.filter((bubble) => bubble.local !== true).map((bubble) =>
    `## ${bubble.role === 'user' ? 'User' : 'Assistant'}\n\n${bubble.text.trim()}\n\n`
  ).join('');
  if (markdown.trim() === '') { pushToast('Nothing to export yet. Send a message first.', 'info'); return; }
  const url = URL.createObjectURL(new Blob([markdown], { type: 'text/markdown' }));
  const anchor = document.createElement('a');
  anchor.href = url;
  anchor.download = `agave-chat-${localDateYmd()}.md`;
  document.body.append(anchor);
  anchor.click();
  anchor.remove();
  /* Revoking in the same tick can cancel the download some browsers
     only start after the click returns. Defer one tick: the URL stays
     valid long enough to be fetched, then it is freed. */
  globalThis.setTimeout(() => { URL.revokeObjectURL(url); }, 0);
  pushToast('Conversation exported.', 'info');
}, [log.bubbles, pushToast]);

/** Everything the reader can do from the log or the composer: send, retry,
 *  export, and the client-side slash commands. */
const useChatCommands = ({ log, model, convs, image, turn, settings, announce, pushToast, focusComposer }: {
  log: ReturnType<typeof useBubbleLog>;
  model: ReturnType<typeof useModelInfo>;
  convs: ReturnType<typeof useConversations>;
  image: ReturnType<typeof useImageAttachment>;
  turn: ReturnType<typeof useChatTurn>;
  settings: ReturnType<typeof useSettings>;
  announce: Announce;
  pushToast: PushToast;
  focusComposer: () => void;
}) => {
  const regenerate = useCallback(() => {
    /* Drop the reply only for a turn that will actually run. Popping first on a
       refused duplicate would delete the live turn's bubble and leave no
       request to replace it. `busy` reads the same latch `send` checks, so it
       holds before the re-render that sets `turn.streaming`. The drop has to
       precede `send`, which appends the new turn's own bubble.
       Retry after a failure reuses the failed turn's key: the first attempt
       already popped the server reply, so a fresh key would pop a second.

       A regenerate needs a stored assistant reply to pop, or a stored user
       turn at the end (a failed send whose user turn survived). A failed
       regular turn is neither: its user turn was rolled back, so posting
       there 400s, or pops the answer before it under the wrong question.
       A failed regenerate already popped, so its Retry replays there under
       the same key. Client-only slash replies are skipped throughout.
       Refuse here and name the way onward instead of posting blind. */
    if (turn.busy()) {return;}
    if (!canRegenerateFrom(log.bubbles)) {
      pushToast(log.bubbles.length === 0
        ? 'Nothing to regenerate yet. Send a message first.'
        : 'Nothing to regenerate from. Send a new message to continue.', 'info');
      return;
    }
    const retryKey = regenerateKey(turn, log.bubbles);
    log.dropLastAssistant();
    turn.send(regenerateBody(settings.sampling), 'Failed to regenerate', '/v1/chat/regenerate', retryKey);
    /* The key that was pressed unmounts with the dropped reply, so focus
       falls to the body unless it is moved here (WCAG 2.4.3): the composer
       field, which stays editable mid-turn, is where the reader goes next. */
    focusComposer();
  }, [focusComposer, log, pushToast, settings.sampling, turn]);

  const runSlash = useCallback((text: string) => {
    const reply = function (message: string) {
      log.append(log.allocate({ role: 'assistant', text: message, phase: 'done', local: true }));
    };
    if (text === '/help') { reply(HELP_TEXT); return; }
    if (text === '/stats') { settings.toggleStats(); reply(`Statistics ${settings.showStats ? 'disabled' : 'enabled'}.`); return; }
    if (text === '/model') { reply(modelReply(model.modelName)); return; }
    /* `requestClear` arms the in-page question and runs nothing yet. The
       "/clear" bubble staged above stays while the question is pending;
       confirming drops the whole log with it, and declining drops just the
       command bubble (`convs.cancelPending`), so neither answer leaves it
       standing as if the command had run. With nothing to clear there is
       no question: the toast names that, and the staged bubble is dropped
       here for the same reason. */
    if (text === '/reset' || text === '/clear') {
      if (convs.requestClear(true)) { return; }
      log.dropLastUser();
      focusComposer();
      return;
    }
    if (text === '/context' || text === '/ctx') { reportContext(reply, model); return; }
    if (text === '/regenerate') { regenerate(); return; }
    /* Unknown command: give feedback like the REPL does, rather than
       silently sending the "/..." text to the model as a message. A mistyped
       command names the one it was probably meant to be, the way the REPL
       does, so the dead end has a way onward instead of only "/help". */
    const suggestion = suggestSlashCommand(text);
    reply(`Unknown command: \`${text}\`\n\n${suggestion === null ? '' : `Did you mean \`${suggestion}\`?\n\n`}Type \`/help\` to see the available commands.`);
    announce(`Unknown command ${text}`);
  }, [announce, convs, focusComposer, log, model, regenerate, settings]);

  const submitMessage = useCallback((text: string, attached: string | null) => {
    if (turn.busy()) {return;}
    /* Commands run client-side and never post an image, so the bubble
       would show an attachment the model never received. Keep both. */
    if (attached !== null && text.startsWith('/')) {
      pushToast('Slash commands do not send images. Remove the image or send it as a message.');
      return;
    }
    const bubble = log.allocate({ role: 'user', text: text || '(image)', phase: 'done' });
    if (attached !== null) { bubble.image = attached; }
    log.append(bubble);
    image.clear();
    focusComposer();
    if (text.startsWith('/')) { runSlash(text); } else { turn.send(chatRequestBody(text, attached, settings.sampling), 'Failed to get response', undefined, undefined, bubble.id); }
  }, [focusComposer, image, log, pushToast, settings.sampling, turn]);

  const exportConversation = useExportConversation({ log, pushToast });

  return { runSlash, submitMessage, regenerate, exportConversation };
};


/** The composer form, with the sampling and turn state folded in. */
const Composer = ({ settings, turn, model, image, submit, focusToken, reject, draftKey }: {
  settings: ReturnType<typeof useSettings>;
  turn: ReturnType<typeof useChatTurn>;
  model: ReturnType<typeof useModelInfo>;
  image: ReturnType<typeof useImageAttachment>;
  submit: (text: string, image: string | null) => void;
  focusToken: number;
  reject: PushToast;
  draftKey: string;
}) => (
  <ComposerForm
    sampling={settings.sampling}
    onSamplingChange={settings.change}
    onSubmit={submit}
    streaming={turn.streaming}
    onStop={turn.stop}
    vision={model.vision}
    pendingImage={image.pending}
    onImageFile={image.attach}
    onRemoveImage={image.clear}
    onDropRejected={reject}
    onClearSystem={settings.clearSystem}
    tps={turn.tps}
    settingsOpen={settings.open}
    onToggleSettings={settings.togglePanel}
    focusToken={focusToken}
    draftKey={draftKey}
    onRegisterPromptRestore={turn.setPromptRestore}
  />
);

/** The header, with the conversation actions folded in. */
const ChatHeader = ({ model, convs, turn, chrome, focusComposer, exportConversation, exportEmpty, clearEmpty }: {
  model: ReturnType<typeof useModelInfo>;
  convs: ReturnType<typeof useConversations>;
  turn: ReturnType<typeof useChatTurn>;
  chrome: ReturnType<typeof useShellChrome>;
  focusComposer: () => void;
  exportConversation: () => void;
  exportEmpty: boolean;
  clearEmpty: boolean;
}) => (
  <AppHeader
    model={model.model}
    modelResolved={model.modelResolved}
    ctx={model.context}
    streaming={turn.streaming}
    exportEmpty={exportEmpty}
    clearEmpty={clearEmpty}
    onRetryModel={model.retry}
    onExport={exportConversation}
    onNew={function () { convs.startNew(); focusComposer(); }}
    /* Arming only asks: the confirm bar over the transcript takes focus
       and runs the clear on its own press. The log itself clears inside
       `convs.confirmPending`. */
    onClear={function () { convs.requestClear(); }}
    onAbout={function () { chrome.setAboutOpen(true); }}
    sidebarOpen={chrome.drawerOpen}
    onOpenSidebar={function () { chrome.setDrawerOpen(true); }}
  />
);

/** The transcript, with the log's own state folded in. */
const ChatLogPanel = ({ log, toasts, settings, model, turn, convs, commands, dismissToast, focusComposer, onAfterConfirm }: {
  log: ReturnType<typeof useBubbleLog>;
  toasts: Array<Toast>;
  settings: ReturnType<typeof useSettings>;
  model: ReturnType<typeof useModelInfo>;
  turn: ReturnType<typeof useChatTurn>;
  convs: ReturnType<typeof useConversations>;
  commands: ReturnType<typeof useChatCommands> & { announce: Announce };
  dismissToast: (id: number) => void;
  focusComposer: () => void;
  onAfterConfirm?: (() => void) | undefined;
}) => (
  <MessageList
    bubbles={log.bubbles}
    toasts={toasts}
    showStats={settings.showStats}
    vision={model.vision}
    streaming={turn.streaming}
    loading={convs.loading}
    lastAssistantId={log.lastAssistantId}
    onRegenerate={commands.regenerate}
    onRendered={function (_id, rendered) { commands.announce(`Agave responded: ${rendered}`); }}
    onRunCommand={commands.runSlash}
    onDismissToast={dismissToast}
    pendingConfirm={convs.pendingConfirm}
    onConfirmPending={function () { convs.confirmPending(); onAfterConfirm?.(); focusComposer(); }}
    onCancelPending={function () { convs.cancelPending(); focusComposer(); }}
  />
);

const ChatApp = () => {
  usePageHiddenAttribute();
  const { announcement, announce } = useAnnouncer();
  const { focusToken, focusComposer } = useFocusToken();
  const { toasts, pushToast, dismissToast, model, log, convs, image, turn, settings, activeId } = useChatState(announce, focusComposer);
  const chrome = useShellChrome(settings, turn.stop, convs.pendingConfirm, convs.cancelPending, focusComposer);
  const commands = { ...useChatCommands({ log, model, convs, image, turn, settings, announce, pushToast, focusComposer }), announce };
  /* Below the drawer breakpoint the sidebar is a modal sheet: selecting,
     creating or deleting a conversation must close it, otherwise the chat
     stays behind the scrim and the user has to find the close control. */
  const closeDrawer = function () { if (chrome.isDrawer) { chrome.setDrawerOpen(false); } };
  const sidebarProps: SidebarProps = {
    conversations: convs.conversations,
    loadError: convs.loadError,
    streaming: turn.streaming,
    onSelect (id) { convs.open(id); closeDrawer(); focusComposer(); },
    /* Arming a delete asks in the page, in the confirm bar over the
       transcript. The question has to be in front of the reader, so the
       drawer closes as it is asked: as a modal sheet it kept the page
       behind it inert, and the bar (with the row it was about) was
       unreachable until the reader found the drawer's own close key.
       Cancelling leaves the drawer shut; the row is one menu press away. */
    onDelete (id) { closeDrawer(); convs.requestDelete(id); return true; },
    onNew () { convs.startNew(); closeDrawer(); focusComposer(); },
    onRetryLoad () { void convs.load(); },
  };

  return (
    <ChatShell
      header={<ChatHeader model={model} convs={convs} turn={turn} chrome={chrome} focusComposer={focusComposer} exportConversation={commands.exportConversation} exportEmpty={!log.bubbles.some((bubble) => bubble.local !== true)} clearEmpty={log.bubbles.length === 0} />}
      sidebar={<ConversationPanel isDrawer={chrome.isDrawer} drawerOpen={chrome.drawerOpen} onDrawerChange={chrome.setDrawerOpen} sidebarProps={sidebarProps} />}
      log={<ChatLogPanel log={log} toasts={toasts} settings={settings} model={model} turn={turn} convs={convs} commands={commands} dismissToast={dismissToast} focusComposer={focusComposer} onAfterConfirm={closeDrawer} />}
      composer={<Composer settings={settings} turn={turn} model={model} image={image} submit={commands.submitMessage} focusToken={focusToken} reject={pushToast} draftKey={activeId} />}
      announcement={announcement}
      about={<AboutDialog
        open={chrome.aboutOpen}
        onOpenChange={chrome.setAboutOpen}
        modelName={model.modelName}
        backendName={model.backendName}
        ctxSize={model.context?.max ?? 0}
        kvUsed={model.context?.used ?? 0}
      />}
    />
  );
};

const root = document.querySelector('#root');
if (root === null) { throw new Error('missing #root'); }
/* Every layout rule in the tree is a CSS logical property, so mirroring the
   page for a right-to-left reader is this attribute and nothing else. Set
   before the first render so the sidebar, the message bubbles and the composer
   start on the reader's own side instead of flipping after paint. The UI
   chrome is English only (head.html declares `en`), so `lang` stays `en`
   whatever the browser locale is: naming the document `ar` made screen
   readers voice the English chrome with an Arabic voice (WCAG 3.1.1).
   Direction follows the reader's locale; responses in another language
   carry their own `dir="auto"`. */
document.documentElement.dir = writingDirection(navigator.language);
createRoot(root).render(<ChatApp />);
