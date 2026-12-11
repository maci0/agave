/* Markdown rendering for model responses.
 *
 *  Security posture, unchanged from the pre-React implementation: marked and
 *  DOMPurify load from a pinned CDN URL with an SRI hash, on the first response
 *  rather than on page load (nothing on the first paint needs them, and the CSP
 *  in src/server/server.zig allowlists exactly that origin). Every HTML string
 *  below is sanitized through DOMPurify before it reaches the DOM, and link
 *  schemes are re-checked afterwards in case a sanitizer gap lets one through
 *  (CWE-79). When the CDN is blocked the renderer falls back to escaped plain
 *  text, and a rebuild is queued for when the libraries land.
 */

import { fmtInt } from './format';

const MARKED_URL = 'https://cdn.jsdelivr.net/npm/marked@11.1.1/marked.min.js';
const MARKED_INTEGRITY = 'sha384-zbcZAIxlvJtNE3Dp5nxLXdXtXyxwOdnILY1TDPVmKFhl4r4nSUG1r8bcFXGVa4Te';
const PURIFY_URL = 'https://cdn.jsdelivr.net/npm/dompurify@3.4.14/dist/purify.min.js';
const PURIFY_INTEGRITY = 'sha384-46dPGH1XlTmj7bc50bqLjTdORXs/3EP2QpA/6EWbelYWOY9VGp+87RT61S3Mcslb';
const HLJS_URL = 'https://cdn.jsdelivr.net/gh/highlightjs/cdn-release@11.9.0/build/highlight.min.js';
const HLJS_INTEGRITY = 'sha384-F/bZzf7p3Joyp5psL90p/p89AZJsndkSoGwRpXcZhleCWhd8SnRuoYo4d0yirjJp';

/** Give up on a CDN script that neither loads nor errors. A proxy that accepts
 *  the connection and then stalls fires no event, which would leave the load
 *  promise pending forever: the plain-text fallback rendered and the upgrade
 *  never ran. */
const CDN_SCRIPT_TIMEOUT_MS = 10_000;

/** How long a copy key keeps its "Copied" state before it returns to "Copy". */
const COPY_REVERT_MS = 2000;

/**
 * The deferred CDN libraries, read off `globalThis` rather than as bare
 * identifiers. A free `marked` reference throws a ReferenceError until the
 * script that declares it has run, and the first response arrives before that
 * on a cold page; a missing property on globalThis is simply undefined.
 */
/** `setTimeout` handle, which the Bun types call a Timeout object. */
type Timer = ReturnType<typeof setTimeout>;

// SAFETY: the shape is the ambient declaration in globals.d.ts.
// The cast only widens globalThis to carry those optional properties.
// oxlint-disable-next-line typescript-eslint/no-unsafe-type-assertion -- the declaration above is the contract
const cdn = globalThis as {
  marked?: MarkedStatic;
  DOMPurify?: DOMPurifyStatic;
  hljs?: HljsStatic;
};

let markdownLoad: Promise<boolean> | null = null;
let highlightLoad: Promise<boolean> | null = null;
let markedConfigured = false;

/** Append a pinned CDN script. Resolves false on load failure or timeout; every
 *  caller has a working fallback, so a blocked CDN degrades the page instead of
 *  breaking it. */
const loadCdnScript = async (url: string, integrity: string): Promise<boolean> => {
  const script = document.createElement('script');
  script.defer = true;
  script.src = url;
  script.integrity = integrity;
  script.crossOrigin = 'anonymous';
  script.referrerPolicy = 'no-referrer';
  // oxlint-disable-next-line promise/avoid-new -- a script load is an event, so it needs a promise to await
  const result = await new Promise<'load' | 'error' | 'timeout'>((resolve) => {
    let settled = false;
    const handles: Array<Timer> = [];
    const settle = function (outcome: 'load' | 'error' | 'timeout') {
      if (settled) { return; }
      settled = true;
      for (const handle of handles) { clearTimeout(handle); }
      resolve(outcome);
    };
    handles.push(setTimeout(() => { settle('timeout'); }, CDN_SCRIPT_TIMEOUT_MS));
    script.addEventListener('load', () => { settle('load'); }, { once: true });
    script.addEventListener('error', () => { settle('error'); }, { once: true });
    document.head.append(script);
  });
  return result === 'load';
};

/** Fetch (or reuse the in-flight or finished fetch of) marked and DOMPurify.
 *  Resolves false when either fails; the renderers then fall back to escaped
 *  plain text. Called on the first send today, so the fetch runs beside
 *  generation; `warmMarkdownOnIntent` starts the same fetch earlier, on
 *  intent, when the reader has shown any. */
export const loadMarkdown = (): Promise<boolean> => {
  if (markdownLoad) {return markdownLoad;}
  if (cdn.marked && cdn.DOMPurify) {return Promise.resolve(true);}
  markdownLoad = Promise.all([loadCdnScript(MARKED_URL, MARKED_INTEGRITY), loadCdnScript(PURIFY_URL, PURIFY_INTEGRITY)]).then(
    () => Boolean(cdn.marked && cdn.DOMPurify),
  );
  return markdownLoad;
};

/** Start the markdown fetch at the reader's first sign of intent: the first
 *  keypress or pointer press anywhere, or a pointer pass over the window,
 *  whichever comes first. The pointer pass is the early signal: moving
 *  toward the composer is the reader about to type, and the fetch can land
 *  during composition and generation instead of competing with the first
 *  rendered chunk for bandwidth. A first paint is never waited on: nothing
 *  loads until one of these fires, and a reader who only opens the page and
 *  reads history spends no bytes and no cross-origin connection slot. The
 *  listeners are one-shot and `loadMarkdown` is idempotent, so a send
 *  reusing the in-flight promise is the same fetch, not a second one.
 *  Keyboard intent has no hover pass, so keydown and pointerdown cover the
 *  touch and keyboard paths the hover misses. */
export const warmMarkdownOnIntent = (): void => {
  globalThis.addEventListener('keydown', () => { void loadMarkdown(); }, { once: true, passive: true });
  globalThis.addEventListener('pointerdown', () => { void loadMarkdown(); }, { once: true, passive: true });
  globalThis.addEventListener('pointerover', () => { void loadMarkdown(); }, { once: true, passive: true });
};

/** Fetch highlight.js on the first code block. Copy and language chrome do not
 *  wait for it. The token colors are theme tokens in src/web/ui/theme.css, so
 *  no highlight.js stylesheet is fetched. */
export const loadHighlightJs = (): Promise<boolean> => {
  if (highlightLoad) {return highlightLoad;}
  if (cdn.hljs) {return Promise.resolve(true);}
  highlightLoad = loadCdnScript(HLJS_URL, HLJS_INTEGRITY).then((ok) => ok && Boolean(cdn.hljs));
  return highlightLoad;
};

const escapeHtmlEntities = (text: string): string =>
  text.replaceAll('&', '&amp;').replaceAll('<', '&lt;').replaceAll('>', '&gt;');

const escapeHtmlText = (text: string): string =>
  escapeHtmlEntities(text).replaceAll('\n', '<br>');

const markdownToHtml = (source: string): string => {
  if (!cdn.marked) {return escapeHtmlText(source);}
  if (!markedConfigured) {
    cdn.marked.setOptions({ breaks: true, gfm: true });
    markedConfigured = true;
  }
  try {
    return cdn.marked.parse(source);
  } catch { // oxlint-disable-line @rikalabs/no-silent-catch-fallback -- fall back to escaped plain text instead of killing the response render
    return escapeHtmlText(source);
  }
};

/** Rewrite <think> blocks into a collapsed chain-of-thought disclosure. An
 *  unclosed tag is stripped and escaped so marked cannot treat the remainder as
 *  raw HTML (marked 11 passes HTML through; CWE-79). */
const expandThinkBlocks = (content: string): string => {
  if (!content.includes('<think>')) {return content;}
  let thinkIndex = 0;
  const expanded = content.replaceAll(/<think>(?<thought>[\s\S]*?)<\/think>\s*/gu, (_match, part: string) => {
    const thought = part.trim();
    if (!thought) {return '';}
    thinkIndex += 1;
    return `<details class="think-block"><summary>Chain of thought ${fmtInt(thinkIndex)}</summary><div class="think-content agave-scroll" tabindex="0" aria-label="Chain of thought ${fmtInt(thinkIndex)}, scrollable">${escapeHtmlText(thought)}</div></details>`;
  });
  if (expanded.startsWith('<think>')) {return escapeHtmlEntities(expanded.slice(7));}
  return expanded;
};

/** Demote headings two levels so a model response cannot outrank the page
 *  structure. Attributes are not copied across (CWE-79): re-applying them
 *  could reintroduce handlers if a sanitizer gap exists. */
const demoteHeadings = (root: HTMLElement): void => {
  for (const heading of root.querySelectorAll('h1, h2, h3, h4, h5, h6')) {
    const level = Number(heading.tagName.charAt(1));
    const next = Math.min(level + 2, 6);
    if (next === level) {continue;}
    const replacement = document.createElement(`h${next}`);
    while (heading.firstChild) {replacement.append(heading.firstChild);}
    heading.parentNode?.replaceChild(replacement, heading);
  }
};

const wrapTables = (root: HTMLElement): void => {
  let index = 0;
  for (const table of root.querySelectorAll('table')) {
    index += 1;
    const wrapper = document.createElement('div');
    wrapper.className = 'table-wrap';
    wrapper.setAttribute('tabindex', '0');
    wrapper.setAttribute('aria-label', `Data table ${fmtInt(index)}, scrollable`);
    /* No `role="region"`: a landmark needs a distinct name a reader navigates
       by, and tables already carry their own semantics, so the wrapper is a
       scroll stop, not a landmark (WCAG 4.1.2). The numbered label still
       names the stop for a keyboard reader landing on it. */
    table.before(wrapper);
    wrapper.append(table);
    for (const header of table.querySelectorAll('th')) {
      if (header.getAttribute('scope') !== null) {continue;}
      /* A header in the first column names its row, not its column. */
      const cell = header.closest('td');
      header.setAttribute('scope', cell?.cellIndex === 0 ? 'row' : 'col');
    }
  }
};

/** Strip the characters browsers ignore inside a URL scheme (CWE-79). A
 *  `java&#x09;script:` href is inert as text but browsers strip tab/newline
 *  before scheme dispatch and run it, so a blocklist on the raw string misses
 *  it; what remains after stripping must start with an allowlisted scheme. */
const stripUrlIgnorables = (rawUrl: string): string =>
  // oxlint-disable-next-line no-control-regex -- stripping ASCII controls and C0/DEL is the sanitization contract
  rawUrl.replaceAll(/[\u0000-\u0020\u007F]/gu, '').toLowerCase();

const isSafeLinkHref = (href: string): boolean => {
  const stripped = stripUrlIgnorables(href);
  /* Reject backslashes at the start: WHATWG URL parsing treats `\` like `/`
   * in special schemes, so `/\evil.example`, `\\evil.example`, and `\/evil.example`
   * navigate off-origin (CWE-79). The stripped form keeps the backslash. */
  if (stripped.startsWith('\\') || stripped.startsWith('/\\') || stripped.startsWith('\\/')) { return false; } // oxlint-disable-line unicorn/prefer-string-raw -- single backslash cannot use String.raw template
  if (stripped.startsWith('#') || stripped.startsWith('/') || stripped.startsWith('?')) {
    /* Any `//` prefix is protocol-relative, however many slashes follow:
     * browsers collapse `///host` to `//host`. */
    return !stripped.startsWith('//');
  }
  return /^(?:https?:|mailto:)/u.test(stripped);
};

/** Give every rendered image an accessible name. Model output can emit a bare
 *  `![](url)` with no alt: the image then announces as its filename or stays
 *  silent, so the reader never learns a picture was there. The name states
 *  what the picture is without inventing what it shows. Also defer off-screen
 *  images: a restored history can carry many, and loading them eagerly
 *  competes with the turn in flight for bandwidth and decode. */
const nameImages = (root: HTMLElement): void => {
  for (const image of root.querySelectorAll('img')) {
    /* Model output is untrusted: a remote src makes the reader's browser
     * fetch an attacker-chosen URL (tracking pixel, LAN probe). Only inline
     * data and blob images, which the user attached, survive. */
    const src = stripUrlIgnorables(image.getAttribute('src') ?? '');
    if (!src.startsWith('data:') && !src.startsWith('blob:')) { image.removeAttribute('src'); }
    if (image.alt === '') { image.alt = 'Image in response'; }
    if (!image.hasAttribute('loading')) { image.loading = 'lazy'; }
    if (!image.hasAttribute('decoding')) { image.decoding = 'async'; }
  }
};

/** Neutralize active-content URL schemes that may survive sanitizer gaps (CWE-79). */
const hardenLinks = (root: HTMLElement): void => {
  for (const anchor of root.querySelectorAll('a[href]')) {
    const href = anchor.getAttribute('href') ?? '';
    if (!isSafeLinkHref(href)) {
      anchor.removeAttribute('href');
      continue;
    }
    if (href && !href.startsWith('#')) {
      anchor.setAttribute('target', '_blank');
      anchor.setAttribute('rel', 'noopener noreferrer');
      if (!anchor.querySelector('.sr-only-newtab')) {
        const tip = document.createElement('span');
        tip.className = 'sr-only sr-only-newtab';
        tip.textContent = ' (opens in new tab)';
        anchor.append(tip);
      }
    }
  }
};

/** Copy to the clipboard. The caller owns the label and its revert timer, so
 *  this only reports whether the write landed.
 *
 *  The async Clipboard API needs a secure context, but this UI is served over
 *  plain HTTP on a LAN address (api.ts `newRequestId` makes the same point),
 *  where `navigator.clipboard` is undefined or the write rejects: every Copy
 *  key then read "Failed" with no way onward. Fall back to the legacy
 *  textarea + `execCommand('copy')` path, which works in that context, so
 *  Copy works wherever the page itself loads. */
/** Clipboard write for insecure contexts, where the async Clipboard API is
 *  unavailable. Deprecated, but the only path that works there. */
const copyTextSyncPath = (text: string): boolean => {
  const area = document.createElement('textarea');
  area.value = text;
  area.setAttribute('readonly', '');
  area.style.position = 'fixed';
  area.style.opacity = '0';
  document.body.append(area);
  area.select();
  let copied = false;
  try {
    // oxlint-disable-next-line typescript/no-deprecated -- sync path for insecure contexts; see above
    copied = document.execCommand('copy') || copied;
  } catch { // oxlint-disable-line @rikalabs/no-silent-catch-fallback -- the caller renders the failure
    copied = false;
  }
  area.remove();
  return copied;
};

export const copyText = async (text: string): Promise<'copied' | 'failed'> => {
  try {
    await navigator.clipboard.writeText(text);
    return 'copied';
  } catch { // oxlint-disable-line @rikalabs/no-silent-catch-fallback -- falls through to the legacy path below
    return copyTextSyncPath(text) ? 'copied' : 'failed';
  }
};

const decorateCodeBlock = (block: Element): void => {
  const pre = block.parentElement;
  if (!pre || pre.querySelector('.copy-btn')) {return;}
  /* A long code line scrolls inside the pre, which a keyboard user cannot
     reach or scroll without a tab stop on it (WCAG 2.1.1 / 1.4.10): the
     transcript scrolls with arrows once focused, so the pre takes the same
     stop. `agave-scroll` draws the inset focus ring (.agave-scroll:focus-visible). */
  if (!pre.hasAttribute('tabindex')) { pre.setAttribute('tabindex', '0'); }
  if (!pre.classList.contains('agave-scroll')) { pre.classList.add('agave-scroll'); }
  /* No `aria-label`: `<pre>` has no naming role, so the attribute is ignored
     and the stop announced as bare "code" (WCAG 4.1.2). The scroll hint lives
     in the text the reader lands on; naming belongs on a landmark or not at
     all. */
  const lang = /language-(?<lang>\w+)/u.exec(block.className)?.groups?.['lang'] ?? '';
  if (lang) {
    const label = document.createElement('span');
    label.className = 'code-lang';
    label.textContent = lang;
    pre.append(label);
  }
  const copy = document.createElement('button');
  copy.type = 'button';
  copy.className = 'copy-btn';
  copy.textContent = 'Copy';
  /* The key reports its result by swapping its text, so it is a live region:
     A screen reader that is not reading the page still has to hear that the
     clipboard write landed (SC 4.1.3), and the name has to stop saying
     "Copy" once it did. `aria-live`, not `role="status"`, because a role on
     this node would take the `aria-label` below as an accessible name, and
     live roles do not take one; the visible text is the name. */
  copy.setAttribute('aria-live', 'polite');
  copy.setAttribute('aria-atomic', 'true');
  const what = lang === '' ? 'code' : `${lang} code`;
  copy.setAttribute('aria-label', `Copy ${what}`);
  copy.addEventListener('click', () => {
    void copyText(block.textContent).then((result) => {
      const state = result === 'copied' ? 'copied' : 'failed';
      copy.textContent = result === 'copied' ? 'Copied' : 'Failed';
      copy.setAttribute('aria-label', `Copy ${what}, ${state}`);
      setTimeout(() => {
        copy.textContent = 'Copy';
        copy.setAttribute('aria-label', `Copy ${what}`);
      }, COPY_REVERT_MS);
    });
  });
  pre.append(copy);
};

const highlightCodeBlocks = (root: HTMLElement): void => {
  const blocks = root.querySelectorAll('pre code');
  if (blocks.length === 0) {return;}
  for (const block of blocks) {decorateCodeBlock(block);}
  const apply = function () {
    if (!cdn.hljs || !root.isConnected) {return;}
    for (const block of root.querySelectorAll('pre code')) {
      if (block.classList.contains('hljs')) {continue;}
      /* The CDN build carries the common languages only; a fence naming
         another one stays plain text instead of logging a highlight.js warning. */
      const lang = /language-(?<lang>[\w-]+)/u.exec(block.className)?.groups?.['lang'];
      if (lang !== undefined && cdn.hljs.getLanguage(lang) === undefined) {continue;}
      /* SAFETY: a `pre code` descendant is an HTMLElement, which is what
         highlight.js takes; a selector never returns an SVG. */
      // oxlint-disable-next-line typescript-eslint/no-unsafe-type-assertion -- narrowed by the query above
      cdn.hljs.highlightElement(block as HTMLElement);
    }
  };
  if (cdn.hljs) {apply(); return;}
  void loadHighlightJs().then((ok) => { if (ok) {apply();} });
};

/**
 * Render `content` as sanitized markdown into `target`, replacing whatever was
 * there. Callers own the element: the streaming path appends plain text to the
 * same node, this path rebuilds it once the turn is final.
 */
export const renderMarkdown = (target: HTMLElement, content: string): void => {
  const parsed = markdownToHtml(expandThinkBlocks(content));
  if (!cdn.DOMPurify) {
    // No sanitizer: escape everything rather than trust marked's output.
    target.textContent = content;
    return;
  }
  const sanitized = cdn.DOMPurify.sanitize(parsed, { ADD_TAGS: ['details', 'summary'] });
  target.innerHTML = sanitized;
  highlightCodeBlocks(target);
  demoteHeadings(target);
  wrapTables(target);
  hardenLinks(target);
  nameImages(target);
};

/** True when the markdown libraries are in place, so callers know whether a
 *  plain-text render is the final one. */
export const markdownReady = (): boolean =>
  Boolean(cdn.marked && cdn.DOMPurify);

const idleQueue: Array<() => void> = [];
let idleDraining = false;

const scheduleIdle = (fn: () => void): void => {
  // Safari has no requestIdleCallback until 18. A timeout is the fallback.
  if ('requestIdleCallback' in globalThis) { globalThis.requestIdleCallback(fn); return; }
  setTimeout(fn, 0);
};

const drainIdle = (): void => {
  const task = idleQueue.shift();
  if (!task) { idleDraining = false; return; }
  task();
  if (idleQueue.length > 0) { scheduleIdle(drainIdle); } else { idleDraining = false; }
};

/** Responses that finished before the deferred libraries landed are rebuilt one
 *  per idle slot, so a restored history does not re-render in one task. */
export const onIdle = (fn: () => void): void => {
  idleQueue.push(fn);
  if (idleDraining) {return;}
  idleDraining = true;
  scheduleIdle(drainIdle);
};
