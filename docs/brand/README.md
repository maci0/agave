# Agave brand

Visual and copy rules. Color token values live in [src/web/ui/theme.css](../../src/web/ui/theme.css); this file documents usage, components, and linter-enforced conventions.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="lockup-dark.svg">
    <img src="lockup-light.svg" alt="Agave, LLM inference engine" width="420">
  </picture>
</p>

## The mark

Five broad blades on a flat ground line tapering to spine tips (an agave rosette, not a leaf). Front blades cut thin gaps into rear blades so the mark stays single-color and legible at 16px.

| File | Use |
|------|-----|
| [mark.svg](mark.svg) | Sage mark on dark surface (default) |
| [mark-deep.svg](mark-deep.svg) | Sage Deep mark on light pages |
| [mark-sand.svg](mark-sand.svg), [mark-ink.svg](mark-ink.svg) | Monochrome fallback |
| [lockup-dark.svg](lockup-dark.svg), [lockup-light.svg](lockup-light.svg) | Mark, wordmark, tagline (README, slides) |
| [app-icon.svg](app-icon.svg) | Mark on Night tile (favicons, app icons, avatars) |
| [social-card.svg](social-card.svg), [social-card.png](social-card.png) | 1280x640 social preview (GitHub uses PNG) |

Rules:
- Clear space: at least one outer blade width on every side.
- Align the mark's ground line with the wordmark baseline in lockups.
- Minimum size: 14px wide on screen (assistant-turn label), 10mm in print.
- Never outline, rotate, recolor outside the palette, add gradients/shadows, or place on a photo.
- In UI, use `Mark` (`src/web/ui/icons.tsx`), a CSS mask over `--mark` in `theme.css`, always `aria-hidden` beside "agave".

## Wordmark and type

Wordmark: lowercase "agave" in outlined Adwaita Mono Bold (SIL Open Font License). Tagline: tracked uppercase Adwaita Mono Regular. Write "Agave" in prose and `agave` for the binary.

UI uses system fonts (no web fonts) so both chat surfaces ship self-contained:

| Role | Stack | Where |
|------|-------|-------|
| Prose | `--font-sans`: system UI, Noto for CJK/Arabic | Model output, user turns, dialog copy |
| Chrome | `--font-mono`: `ui-monospace`, Cascadia Code, Menlo, Consolas | Buttons, labels, badges, stats, header wordmark |

Type scale (~1.2x steps): `2xs` 11px, `xs` 12px, `sm` 13px, `base` 15px, `lg` 18px, plus `touch` 16px for phone inputs (prevents iOS auto-zoom). Headings are the mono face at `lg`, medium weight (wordmark, dialog title, empty state); prose headings in `.agave-prose` are sans at 1.4em/1.2em/1.1em, weight 600. No semibold mono, the stock shadcn title weight.

Radius ramp (`theme.css` `--radius-*`): `xs` 3px (inline marks), `sm` 4px (small controls), `md` 6px (cards, inputs, fields, dialogs, toasts), `lg` 8px (messages, primary buttons), `pill` only for the circular image remove and range track/thumb. `slider` = `pill`, `sidebar` = 260px.

## Color

![Agave palette](palette.svg)

Follows system color scheme via shared tokens in `@theme` (dark: desert night) and `prefers-color-scheme: light` (light: paper) in `theme.css`, keeping components scheme-agnostic.

| Token (theme.css) | Dark | Light | Use | Measured (dark / light) |
|-------------------|------|-------|-----|-------------------------|
| `background` | Night `#1a1714` | Paper `#faf8f5` | Page | |
| `card` | Char `#231f1c` | Linen `#f3efea` | Header, sidebar, composer | |
| `popover` | Ash `#2c2825` | `#ffffff` | Dialogs | |
| `muted` | Ash `#2c2825` | `#ece6df` | Hover fills | |
| `divider` | `#3a3430` | `#e2dcd5` | Layout separators, table and code frames | Decorative, exempt from 1.4.11 |
| `border`, `input` | `#77716d` | `#8a8179` | Control edges | 3:1 or better on every surface |
| `foreground` | Sand `#ebe3db` | Ink `#2a2522` | Text | 11.5:1 on Ash / 13.2:1 on Linen |
| `muted-foreground` | Dust `#aba39b` | Umber `#5f5750` | Secondary text | 5.9:1 / 6.2:1 |
| `faint` | `#a8a099` | `#645b54` | Tertiary text, hints | 5.7:1 / 5.4:1 on the hover fill (muted); 4.7:1 / 4.7:1 on the primary wash over popover/muted. Both lifted from the paper set (`#9a928b` / Stone `#6b625b`) where the 10% wash fell below 4.5:1; see theme.css |
| `primary` | Amber `#d4a574` | Amber Deep `#8a531c` | Actions, focus ring, links | 6.9:1 / 5.46:1 on bg-primary/10 over popover (4.45:1 over muted, so primary text never sits on the muted wash) |
| `success` | Sage `#8faa7b` | Sage Deep `#4f6f3f` | The mark, success states | 5.7:1 / 4.6:1 on the muted fill (see theme.css; the static mark on light pages keeps the paper set's `#5a7a48`, which is not a text step) |
| `destructive` | Signal `#e57373` | Signal Deep `#a8322a` | Errors, destructive keys | 6.0:1 / 6.3:1 on the page |
| `scrim` | `rgb(26 23 20 / 0.6)` | `rgb(42 37 34 / 0.45)` | The wash behind a dialog or drawer | Each scheme's own near-black, never stock black |
| `syntax-*` | kimbie-dark hues | darker steps of the same hues | Code in responses | 5.6:1 or better on the page |

Use tokens, never hex values, in UI code (`@shadcn/lint` `no-raw-colors` and `no-arbitrary-values` fail the build). Diagrams use their own light-derived role palette in [docs/CONTRIBUTING.md](../CONTRIBUTING.md#diagram-palette).

The CLI uses the eight standard ANSI colors plus bold and dim to follow the user's terminal theme.

## Icons

![Agave icon set](icons.svg)

Icons come from [Lucide](https://lucide.dev) (ISC), imported exclusively through [src/web/ui/icons.tsx](../../src/web/ui/icons.tsx) (enforced by oxlint `no-restricted-imports`), with one semantic export per action across both surfaces:

- 24px grid, 2px stroke, round caps/joins, `currentColor`.
- Sizes: `size-3.5` beside `2xs` (message actions), `size-4` beside `xs`/`sm` (toolbar keys), `size-5` on icon-only keys.
- Always `aria-hidden="true"`; label via button text or `aria-label`.
- Add a new semantic export in `icons.tsx` and a tile above for new actions rather than reusing unrelated glyphs.

## Components

Both chat surfaces use shadcn primitives in [src/web/ui/](../../src/web/ui/). `@shadcn/lint` enforces all rules as errors; `no-restyle` allows only layout classes at call sites, so new visual styles must be variants in the component file.

| Component | Variants |
|-----------|----------|
| `Button` | `solid` (send), `primaryOutline` (agave action), `ghost` (bordered chrome), `plain` (borderless toolbar key), `destructive`, `plainDestructive`, `destructiveSolid`, `floating` (over transcript); sizes `xs`, `sm`, `default`, `lg`, `icon`, `iconSm`, `iconRound` |
| `Input` | `font`: `sans`, `mono`; `size`: `default`, `lg` (composer, 16px on phones) |
| `Badge` | `default`, `warning`, `primary`, `invisible` |
| `DialogContent` | `side`: `center`, `left` (phone drawer) |
| `HintChip`, `HintAction` | Static hints are plain text; only actions have frames |

Keep 44px hit targets on every control. Borders mark controls; `divider` is decorative.

## Voice

State what happens plainly and stop.

- Give mechanisms and numbers: "23 tok, 4.6 tok/s", not "blazing fast".
- State exact status: `"Loading conversation…"`, `"Model URL was not found. Check the link."`
- No marketing adjectives, filler, or vague sales verbs.
- No em dashes; use comma, colon, period, or parentheses.
- Sentence case for headings and buttons ("New", "Export", "Clear"); lowercase `agave` only in wordmark and header brand.
- Report partial status honestly: WASM runs init, parse, and tokenize only and must never present as a working chat.

## Regenerating the assets

Generated by [scripts/build-brand.ts](../../scripts/build-brand.ts) using geometry in that script and Adwaita Mono outlines via [scripts/brand-glyphs.py](../../scripts/brand-glyphs.py). Requires `uv` and `rsvg-convert`:

```console
$ BRAND_FONT_BOLD="$(fc-match -f '%{file}' 'Adwaita Mono:bold')" \
  BRAND_FONT_REGULAR="$(fc-match -f '%{file}' 'Adwaita Mono')" \
  bun scripts/build-brand.ts
```

Copy the printed `--mark` mask and favicon data URIs into `src/web/ui/theme.css`, `src/web/head.html`, and `web/index.html`, rebuild web bundles (`scripts/build-web.sh`), and inspect in a browser at 16px, 32px, and full size.
