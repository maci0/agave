import { useId } from 'react';
import { CloseIcon } from '../../ui/icons';
import { Button } from '../../ui/button';
import { Input } from '../../ui/input';
import { Label } from '../../ui/label';
import { Slider } from '../../ui/slider';
import { Textarea } from '../../ui/textarea';
import { fmtInt, fmtNum } from '../format';
import { MAX_TOKENS_MAX, MAX_TOKENS_MIN, clampMaxTokens, isMaxTokensValid } from '../storage';
import type { Sampling } from '../types';

const TEMPERATURE_MAX = 2;
const TOP_P_MAX = 1;

type SettingsPanelProps = {
  sampling: Sampling;
  onChange: (next: Sampling) => void;
  onClearSystem: () => void;
  /** Closes the panel from inside it, so the way back is where the reader
      already is; the gear key below stays the other route. */
  onClose?: () => void;
};

const SettingSlider = ({
  label,
  value,
  min,
  max,
  step,
  digits,
  hint,
  onChange,
}: {
  label: string;
  value: number;
  min: number;
  max: number;
  step: number;
  digits: number;
  hint: string;
  onChange: (next: number) => void;
}) => {
  const id = useId();
  const shown = fmtNum(value, digits);
  return (
    <div>
      <div className="mb-1.5 flex items-baseline justify-between gap-2">
        <Label htmlFor={id}>{label}</Label>
        <span className="font-mono text-xs text-primary">{shown}</span>
      </div>
      <Slider
        id={id}
        min={min}
        max={max}
        step={step}
        value={value}
        onValueChange={onChange}
        aria-label={label}
        aria-describedby={`${id}-hint`}
        aria-valuetext={shown}
      />
      <span id={`${id}-hint`} className="mt-0.5 block font-mono text-2xs text-faint">{hint}</span>
    </div>
  );
};

/** The token budget: a numeric field with an inline range error. It is the one
 *  setting that is typed rather than dragged, so it validates as you type. */
const MaxTokensField = ({ sampling, onChange }: { sampling: Sampling; onChange: (next: Sampling) => void }) => {
  const fieldId = useId();
  const valid = isMaxTokensValid(sampling.maxTokens);
  return (
  <div>
    <Label htmlFor={fieldId} className="mb-1.5 block">
      Max tokens
    </Label>
    {/* Text, not `number`: a number input sanitizes its value to the ASCII
        floating-point grammar before React ever sees it, so digits typed in
        another script (Arabic-Indic, fullwidth, Thai) or a grouped budget
        ("1,024", "١٬٠٢٤") arrived as "" and clamped to the minimum on blur.
        `parseLocaleInt` (via `isMaxTokensValid`/`clampMaxTokens`) already
        reads those spellings; the field only has to let them through.
        `inputMode="numeric"` keeps the numeric keyboard on touch. */}
    <Input
      id={fieldId}
      type="text"
      inputMode="numeric"
      min={MAX_TOKENS_MIN}
      max={MAX_TOKENS_MAX}
      value={sampling.maxTokens}
      font="mono"
      aria-invalid={!valid}
      aria-describedby={`${fieldId}-range${valid ? '' : ` ${fieldId}-error`}`}
      onChange={function (event) { onChange({ ...sampling, maxTokens: event.target.value }); }}
      onKeyDown={function (event) {
        if (event.key === 'Enter') { event.preventDefault(); }
      }}
      onBlur={function () {
        if (valid) {return;}
        onChange({ ...sampling, maxTokens: String(clampMaxTokens(sampling.maxTokens)) });
      }}
    />
    <span id={`${fieldId}-range`} className="mt-0.5 block font-mono text-2xs text-faint">
      {`${fmtInt(MAX_TOKENS_MIN)}–${fmtInt(MAX_TOKENS_MAX)}`}
    </span>
    {valid ? null : (
      /* No `role="alert"`. The field names it through `aria-describedby`, which
         reads it on the next focus, and the node is inserted already holding its
         text, so a role here announced nothing when it appeared — while a live
         region that did fire re-read the whole sentence on every keystroke that
         left the field invalid, talking over the value being typed. */
      <span id={`${fieldId}-error`} className="mt-1 block font-mono text-2xs text-destructive-foreground">
        {`Max tokens must be a whole number from ${fmtInt(MAX_TOKENS_MIN)} to ${fmtInt(MAX_TOKENS_MAX)}.`}
      </span>
    )}
  </div>
  );
};

/** The system prompt, with the control that clears it from both stores. */
const SystemPromptField = ({ sampling, onChange, onClear }: {
  sampling: Sampling;
  onChange: (next: Sampling) => void;
  onClear: () => void;
}) => {
  const fieldId = useId();
  return (
    <div>
      <div className="mb-1.5 flex items-center justify-between">
        <Label htmlFor={fieldId}>System prompt</Label>
        <Button
          type="button"
          variant="plainDestructive"
          size="xs"
          onClick={onClear}
          disabled={sampling.system === ''}
          title={sampling.system === '' ? 'Nothing to clear' : 'Clear system prompt'}
          aria-label={sampling.system === '' ? 'Nothing to clear. Clear system prompt' : 'Clear system prompt'}
        >
          Clear
        </Button>
      </div>
      <Textarea
        id={fieldId}
        rows={2}
        spellCheck={false}
        autoCapitalize="off"
        dir="auto"
        placeholder="Optional system prompt"
        value={sampling.system}
        className="min-h-10 max-h-30 resize-y"
        onChange={function (event) { onChange({ ...sampling, system: event.target.value }); }}
        /* No Enter handler: a textarea Enter inserts its newline by default,
           and Enter in a textarea never submits the form, so the draft cannot
           be spent from here. The composer's submit guard drops panel submits
           as the last line. Blurring on Enter instead ate the newline the
           keystroke asked for and left the field. */
      />
    </div>
  );
};

export const SettingsPanel = ({ sampling, onChange, onClearSystem, onClose }: SettingsPanelProps) => (
  <fieldset
    id="settings-panel"
    className="relative mx-auto mb-3 agave-measure rounded-lg border border-divider bg-popover p-4"
  >
    <legend className="font-mono text-xs font-medium text-faint">Sampling settings</legend>
    {onClose === undefined ? null : (
      <Button
        type="button"
        variant="plain"
        size="iconSm"
        onClick={onClose}
        title="Close sampling settings"
        aria-label="Close sampling settings"
        className="absolute end-2 top-2"
      >
        <CloseIcon className="size-5" aria-hidden="true" />
      </Button>
    )}
    <div className="mb-3 grid grid-cols-3 gap-4 max-drawer:grid-cols-1">
      <SettingSlider
        label="Temperature"
        value={sampling.temperature}
        min={0}
        max={TEMPERATURE_MAX}
        step={0.1}
        digits={1}
        hint={`${fmtNum(0, 1)} is focused, higher is more random`}
        onChange={function (next) { onChange({ ...sampling, temperature: next }); }}
      />
      <SettingSlider
        label="Top-p"
        value={sampling.topP}
        min={0}
        max={TOP_P_MAX}
        step={0.05}
        digits={2}
        hint={`${fmtNum(1, 1)} considers all tokens`}
        onChange={function (next) { onChange({ ...sampling, topP: next }); }}
      />
      <MaxTokensField sampling={sampling} onChange={onChange} />
    </div>
    <SystemPromptField sampling={sampling} onChange={onChange} onClear={onClearSystem} />
  </fieldset>
);
