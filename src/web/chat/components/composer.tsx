import { AttachImageIcon, CloseIcon, SettingsIcon } from '../../ui/icons';
import { useCallback, useEffect, useRef, useState, type RefObject, type SyntheticEvent } from 'react';
import { Button } from '../../ui/button';
import { SettingsPanel } from './settings-panel';
import { fmtList, fmtTokensPerSecond } from '../format';
import { readDraft, writeDraft, clearDraft } from '../storage';
import { cn } from '../../ui/cn';
import type { Sampling } from '../types';

const COMPOSER_MAX_HEIGHT_PX = 200;

/** The file a drop attaches, and what was turned away.
 *
 *  One image attaches per message, so a drop carrying several files took
 *  the first and let the rest vanish unseen (and a non-image first file
 *  refused the whole drop even when a usable image rode along). The picker
 *  takes the first usable image and names every ignored file, so the
 *  one-image choice reads as a choice instead of a silent loss. Exported
 *  for the smoke test, which cannot deliver a synthetic drop to the form. */
export type DroppedImage =
  | { file: File; ignored: Array<string> }
  | { refused: string };

export const pickDroppedImage = (files: Iterable<File>, vision: boolean): DroppedImage => {
  if (!vision) { return { refused: 'This model cannot view images.' }; }
  const dropped = [...files];
  const usable = dropped.find((file) => file.type.startsWith('image/'));
  if (usable === undefined) {
    return { refused: 'Only images can be attached here. JPEG, PNG, GIF, or WebP.' };
  }
  return { file: usable, ignored: dropped.filter((file) => file !== usable).map((file) => file.name) };
};

/** The toast copy for files a drop carried past the one that attached. */
export const droppedIgnoredMessage = (ignored: Array<string>): string =>
  `Only the first image was attached. ${fmtList(ignored)} ignored. Drop one image at a time.`;

/** Exported so the smoke test can mount the real composer with one prop set
 *  rather than restating it and drifting from the component. */
export type ComposerProps = {
  sampling: Sampling;
  onSamplingChange: (next: Sampling) => void;
  onSubmit: (text: string, image: string | null) => void;
  streaming: boolean;
  onStop: () => void;
  vision: boolean;
  pendingImage: string | null;
  onImageFile: (file: File, label: string) => void;
  onRemoveImage: () => void;
  /** Reports a drop the composer cannot act on, so a file the reader let go of
   *  comes back with a reason instead of vanishing. */
  onDropRejected: (message: string) => void;
  onClearSystem: () => void;
  /** Tokens per second, or null when idle. */
  tps: number | null;
  settingsOpen: boolean;
  onToggleSettings: () => void;
  /** Bumped by the app to pull focus back to the composer after a turn. */
  focusToken: number;
  /** Active conversation id, so a draft stays with its own chat. */
  draftKey: string;
  /** Registers the failed-turn prompt restore with the turn hook. Optional
   *  so mounted fixtures without a turn still render. */
  onRegisterPromptRestore?: (restore: ((text: string) => void) | null) => void;
};

/** The attached image, with the control that removes it. */
const ImagePreview = ({ src, onRemove }: { src: string; onRemove: () => void }) => (
  <div className="mx-auto block w-full agave-measure p-2 max-drawer:px-0">
    <div className="relative inline-block max-w-full">
      <img
        className="block max-h-20 max-w-50 rounded-md border border-divider"
        src={src}
        alt="Attached image preview"
        width={200}
        height={80}
        decoding="async"
        draggable={false}
      />
      <Button
        type="button"
        size="iconRound"
        onClick={onRemove}
        aria-label="Remove image"
        title="Remove image"
        variant="destructiveSolid"
        className="absolute -end-2 -top-2"
      >
        <CloseIcon className="size-5" aria-hidden="true" />
      </Button>
    </div>
  </div>
);

/** The message field: Enter to send, Shift+Enter for a new line, paste or drop
 *  an image, and a height that follows its content. */
type PromptFieldProps = ComposerProps & {
  text: string;
  onText: (next: string) => void;
  area: RefObject<HTMLTextAreaElement | null>;
};

const PromptField = (props: PromptFieldProps) => (
  <textarea
    ref={props.area}
    id="msg"
    name="message"
    rows={1}
    value={props.text}
    dir="auto"
    placeholder="Prompt"
    aria-label="Message input"
    aria-describedby="input-hint"
    enterKeyHint="send"
    autoComplete="off"
    autoFocus
    onChange={function (event) { props.onText(event.target.value); }}
    onKeyDown={function (event) {
      // Ignore Enter while an IME composition is active (CJK input).
      // There, Enter confirms the conversion; it must not send.
      if (event.key === 'Enter' && !event.shiftKey && !event.nativeEvent.isComposing) {
        event.preventDefault();
        event.currentTarget.form?.requestSubmit();
      }
    }}
    onPaste={function (event) {
      /* Safari's DataTransferItemList is array-like without an iterator,
         so it is copied to a real array before the scan. A paste carrying
         files (a copied image, a file copied in Finder) that holds no
         image used to do nothing at all: the field kept the clipboard
         text, no preview appeared, and nothing said why. Routing the
         pasted files through the drop picker names the refusal, and a
         paste with no files at all (plain text) stays a normal paste. */
      const items = [...event.clipboardData.items];
      const pasted = items.map((item) => item.getAsFile()).filter((file): file is File => file !== null);
      if (pasted.length === 0) { return; }
      const picked = pickDroppedImage(pasted, props.vision);
      if ('refused' in picked) {
        props.onDropRejected(picked.refused);
        return;
      }
      event.preventDefault();
      props.onImageFile(picked.file, 'Image pasted');
      if (picked.ignored.length > 0) { props.onDropRejected(droppedIgnoredMessage(picked.ignored)); }
    }}
    // Min-width: 0 lets the field shrink below its intrinsic width.
    // The field is never disabled (the draft stays editable mid-turn).
    // Its disabled wash matches Button's 60% for the day that changes.
    className="max-h-50 min-h-12 min-w-0 flex-1 resize-none rounded-md border border-input bg-background px-4 py-3 leading-normal text-base text-foreground transition-border duration-instant focus-visible:border-primary focus-visible:shadow-focus disabled:opacity-60 max-drawer:text-touch"
  />
);

/** The send key, which becomes the stop key while a turn is running. */
const SendControl = ({ streaming, canSend, onStop }: { streaming: boolean; canSend: boolean; onStop: () => void }) => (
  streaming ? (
    <Button type="button" variant="destructive" size="lg" onClick={onStop} title="Stop generation" aria-label="Stop generation">
      Stop
    </Button>
  ) : (
    <Button type="submit" variant="solid" size="lg" disabled={!canSend} title="Send message (Enter)" aria-label="Send message">
      Send
    </Button>
  )
);

/** The generation-speed readout, empty until a turn reports one.
 *
 *  Plain text, no live region. The number refreshes about once a second for
 *  the length of a turn, so a live region on it talks over the response
 *  announcement in `sr-announce` for as long as the turn runs. It also carried
 *  `role="status"` with an `aria-label`, which a live role cannot take as an
 *  accessible name, so the "Generation speed" label reached nobody. The rate
 *  is in the turn's own stats line (`/stats`) and in the response's stats
 *  block; the readout is the glanceable one, and the tooltip plus the
 *  screen-reader-only prefix name it for assistive technology. */
const SpeedReadout = ({ tps }: { tps: number | null }) => (
  tps === null ? null : (
    <span title="Generation speed" className="flex items-center px-1 font-mono text-xs whitespace-nowrap text-primary">
      <span className="sr-only">Generation speed </span>
      {fmtTokensPerSecond(tps, 1)}
    </span>
  )
);

/** The attach key, the settings key, and the send or stop control. */
const InputRow = (props: ComposerProps & {
  text: string;
  onText: (next: string) => void;
  canSend: boolean;
  area: RefObject<HTMLTextAreaElement | null>;
  fileInput: RefObject<HTMLInputElement | null>;
}) => (
  <div className="mx-auto flex w-full agave-measure items-end gap-2.5">
    <input
      ref={props.fileInput}
      type="file"
      accept="image/jpeg,image/png,image/gif,image/webp"
      /* Clipped rather than `display: none`. The attach key opens the picker
         through a ref, so the input is not a visible stop in the tab order:
         removing it from the tab order (`tabIndex={-1}`) leaves the attach
         key as the single keyboard entry point, and `aria-hidden` keeps the
         clipped, unnamed control out of the accessibility tree. The two
         agree: a focusable control hidden from assistive tech, or an
         exposed control with no name, would each strand a reader (WCAG
         4.1.2 / 2.4.7). */
      className="absolute size-px overflow-hidden border-0 p-0 opacity-0"
      tabIndex={-1}
      aria-hidden="true"
      onChange={function (event) {
        const file = event.target.files?.[0];
        /* Clear the field so picking the same image again is still a change
           event: an unsupported or oversized file is often re-picked smaller. */
        event.target.value = '';
        if (file !== undefined) { props.onImageFile(file, 'Image attached'); }
      }}
    />
    {props.vision ? (
      <Button
        type="button"
        size="icon"
        onClick={function () { props.fileInput.current?.click(); }}
        title="Attach image (or paste / drop)"
        aria-label="Attach image. You can also paste or drop an image."
      >
        <AttachImageIcon className="size-5" aria-hidden="true" />
      </Button>
    ) : null}
    <PromptField {...props} text={props.text} onText={props.onText} />
    <Button
      id="settings-toggle"
      type="button"
      size="icon"
      active={props.settingsOpen}
      onClick={props.onToggleSettings}
      title="Sampling settings"
      aria-label={props.settingsOpen ? 'Close sampling settings' : 'Open sampling settings'}
      aria-expanded={props.settingsOpen}
      /* The panel mounts only while open, so the reference exists only
         then: pointing at an absent id while closed left a dangling
         `aria-controls` for assistive tech to resolve to nothing. */
      aria-controls={props.settingsOpen ? 'settings-panel' : undefined}
    >
      <SettingsIcon className="size-5" aria-hidden="true" />
    </Button>
    <SendControl streaming={props.streaming} canSend={props.canSend} onStop={props.onStop} />
    <SpeedReadout tps={props.tps} />
  </div>
);

/** Panel focus follows the panel: closing from its own Close key (or Escape)
 *  unmounts the focused control, so focus lands on the gear key that owns it
 *  (WCAG 2.4.3); opening moves focus in, since the panel renders before the
 *  gear in the tab order and the next Tab would skip it entirely. By id, not
 *  through a ref: a ref prop never reaches the DOM node under the Preact shim
 *  (the WASM shell finds its Change-model key the same way). */
const useSettingsPanelFocus = (open: boolean) => {
  const wasOpen = useRef(false);
  useEffect(() => {
    if (wasOpen.current && !open) {
      document.querySelector<HTMLElement>('#settings-toggle')?.focus();
    } else if (!wasOpen.current && open) {
      document.querySelector('#settings-panel')?.querySelector<HTMLElement>('button, input, textarea')?.focus();
    }
    wasOpen.current = open;
  }, [open]);
};

/** The form's own behavior: autosize, the drag-and-drop image path, and the
 *  focus pull the app requests after a turn. */
const useComposerForm = (props: ComposerProps, text: string, setText: (next: string) => void) => {
  const [dragOver, setDragOver] = useState(false);
  const area = useRef<HTMLTextAreaElement>(null);
  const fileInput = useRef<HTMLInputElement>(null);
  useSettingsPanelFocus(props.settingsOpen);
  const focusedOnce = useRef(false);

  useEffect(() => {
    const element = area.current;
    if (!element) {return;}
    /* Re-measured when streaming flips too: the tok/s readout narrows the
       field mid-turn, and the wrapped hint text would keep that height. Read
       the border before clearing the height, so both layout reads share one
       style flush instead of forcing a reflow between write and read. The
       border does not depend on height, and scrollHeight excludes it, so it
       is added back below or the field is 2px short and scrolls. */
    const border = element.offsetHeight - element.clientHeight;
    element.style.height = 'auto';
    element.style.height = `${Math.min(element.scrollHeight + border, COMPOSER_MAX_HEIGHT_PX)}px`;
  }, [text, props.streaming]);

  useEffect(() => {
    if (!focusedOnce.current) {
      focusedOnce.current = true;
      return;
    }
    area.current?.focus();
  }, [props.focusToken]);

  /* A file let go outside this form takes the browser default and navigates
     the tab away from the conversation. Swallow the window drop (the WASM
     shell does the same) and name the usable target, so the miss costs a
     message instead of the page. */
  const onStrayDrop = useCallback((event: globalThis.DragEvent) => {
    event.preventDefault();
    if (event.type === 'dragover') {return;}
    if (event.target instanceof Element && event.target.closest('form[aria-label="Conversation"]') !== null) {return;}
    if (event.dataTransfer?.types.includes('Files') === true) {
      props.onDropRejected(props.vision
        ? 'Drop the image on the message box at the bottom of the screen.'
        : 'This model cannot view images.');
    }
  }, [props]);

  useEffect(() => {
    globalThis.addEventListener('dragover', onStrayDrop);
    globalThis.addEventListener('drop', onStrayDrop);
    return function () {
      globalThis.removeEventListener('dragover', onStrayDrop);
      globalThis.removeEventListener('drop', onStrayDrop);
    };
  }, [onStrayDrop]);

  /* While a turn runs the draft stays editable, so typing ahead is kept
     as the next message rather than lost when the field re-enables. */
  const onSubmit = useCallback((event: SyntheticEvent<HTMLFormElement>) => {
    event.preventDefault();
    /* The Stop key is not a submit, so Enter on a live turn lands here.
       The draft stays in the field instead of sending a question the
       user has not finished reading. */
    if (props.streaming) {return;}
    /* A submit that originates inside the sampling panel (Enter in the
       Max tokens field, Enter in the system prompt) must never send the
       draft. The panel prevents its own Enter where it matters, but this
       guard is the one place a submit from the panel is dropped, so the
       draft cannot be spent on a keystroke meant for a setting. */
    if (event.target instanceof HTMLFormElement && event.target.contains(document.activeElement)
      && document.activeElement?.closest('#settings-panel') !== null) {return;}
    if (!text.trim() && props.pendingImage === null) {return;}
    /* The app refuses a slash command that carries an image and tells the
       reader to remove it or send it as a message. Clearing here would
       delete the command they were told to keep, and the image preview
       would still show, so the refusal reads as a no-op. Keep both. */
    if (props.pendingImage !== null && text.trim().startsWith('/')) {
      props.onDropRejected('Slash commands do not send images. Remove the image or send it as a message.');
      return;
    }
    props.onSubmit(text.trim(), props.pendingImage);
    setText('');
  }, [props, setText, text]);

  return { dragOver, setDragOver, area, fileInput, onSubmit };
};

/** The field text, stashed per conversation. Switching chats swaps in that
 *  chat's own draft; the outgoing text is kept, so nothing rides along --
 *  except when the outgoing conversation was deleted while its draft was
 *  live: `clearDraft` runs in the delete handler, before the list reload
 *  switches `draftKey`, so the switch effect must not write the live text
 *  back under the deleted id. The deleted id is tracked here, the only
 *  place that sees both the delete and the switch. */
const useDraftText = (draftKey: string) => {
  const [text, setText] = useState(() => readDraft(draftKey));
  const draftKeyRef = useRef(draftKey);
  /* Ids whose draft the delete handler dropped while this composer still
     held their text live. Their switch writes nothing. */
  const droppedKeysRef = useRef<Set<string>>(new Set());
  useEffect(() => {
    if (draftKeyRef.current === draftKey) {return;}
    const outgoing = draftKeyRef.current;
    /* A deleted outgoing draft reads back empty even though `text` still
       holds it: the handler cleared storage first. A live draft always
       equals what `writeDraft` last stored (or `''` once sent or emptied,
       which `writeDraft` removes too), so equality is the signal without
       a second store. */
    const outgoingStored = readDraft(outgoing);
    if (outgoingStored === text) {
      writeDraft(outgoing, text);
    } else {
      droppedKeysRef.current.add(outgoing);
      clearDraft(outgoing);
    }
    draftKeyRef.current = draftKey;
    setText(readDraft(draftKey));
  }, [draftKey, text]);
  const onText = useCallback((next: string) => { setText(next); if (!droppedKeysRef.current.has(draftKeyRef.current)) { writeDraft(draftKeyRef.current, next); } }, [setText]);
  return { text, onText };
};

/** Registers the failed-turn prompt restore with the turn hook. Restores
 *  only into an empty field: the reader may have typed ahead mid-turn, and
 *  replacing that newer draft would trade one lost message for another.
 *  When the field already holds a typed-ahead draft, the failed words are
 *  appended below it instead, so the failure cannot silently drop them:
 *  the reader can trim the seam and resend, or delete the restored tail. */
const useFailedPromptRestore = (
  register: ((restore: ((text: string) => void) | null) => void) | undefined,
  text: string,
  onText: (next: string) => void,
) => {
  const restore = useCallback((failedText: string) => {
    if (text.trim() === '') {
      onText(failedText);
      return;
    }
    onText(`${text.trimEnd()}\n${failedText}`);
  }, [onText, text]);
  useEffect(() => {
    register?.(restore);
    return function () { register?.(null); };
  }, [register, restore]);
};

export const Composer = (props: ComposerProps) => {
  const { text, onText } = useDraftText(props.draftKey);
  const form = useComposerForm(props, text, onText);
  useFailedPromptRestore(props.onRegisterPromptRestore, text, onText);
  const canSend = Boolean(text.trim() || props.pendingImage) && !props.streaming;

  return (
    <form
      aria-label="Conversation"
      onSubmit={form.onSubmit}
      onDragOver={function (event) {
        event.preventDefault();
        if (props.vision) { form.setDragOver(true); }
      }}
      onDragLeave={function (event) {
        // Ignore leave events that stay inside the form (child to child flicker).
        if (event.relatedTarget instanceof Node && event.currentTarget.contains(event.relatedTarget)) {return;}
        form.setDragOver(false);
      }}
      onDrop={function (event) {
        /* Every drop is swallowed here, usable or not: the browser's default
           would navigate the tab away from the conversation. */
        event.preventDefault();
        form.setDragOver(false);
        const { files } = event.dataTransfer;
        if (files.length === 0) { return; }
        const picked = pickDroppedImage(files, props.vision);
        if ('refused' in picked) {
          props.onDropRejected(picked.refused);
          return;
        }
        props.onImageFile(picked.file, 'Image dropped');
        if (picked.ignored.length > 0) { props.onDropRejected(droppedIgnoredMessage(picked.ignored)); }
      }}
      className={cn(
        'relative z-10 border-t border-divider bg-card px-gutter pt-4 pb-5 transition-colors max-drawer:p-4',
        form.dragOver && 'border-primary bg-primary/10',
      )}
    >
      {props.pendingImage === null ? null : (
        <ImagePreview src={props.pendingImage} onRemove={props.onRemoveImage} />
      )}

      {props.settingsOpen ? (
        <SettingsPanel sampling={props.sampling} onChange={props.onSamplingChange} onClearSystem={props.onClearSystem} onClose={props.onToggleSettings} />
      ) : null}

      <InputRow
        {...props}
        text={text}
        onText={onText}
        canSend={canSend}
        area={form.area}
        fileInput={form.fileInput}
      />
      <p id="input-hint" className="mx-auto mt-2 w-full agave-measure font-mono text-2xs text-faint">
        {props.streaming ? 'Esc stop' : 'Enter send · Shift+Enter new line · /help commands'}
      </p>
    </form>
  );
};
