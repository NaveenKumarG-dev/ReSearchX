import { useEffect, useState, type FormEvent } from 'react';
import type { PublicConfigResponse, RankingOption, WorkspaceMode } from '../api/types';
import { MODE_ACTIONS, MODE_HINTS } from '../lib/validation';
import { IconSearch, IconX } from './Icons';

interface ComposerProps {
  mode: WorkspaceMode;
  question: string;
  ranking: RankingOption;
  searchLimit: number;
  config: PublicConfigResponse;
  scopeCount: number;
  scopeIssue: string | null;
  isScopeSyncing?: boolean;
  isBusy: boolean;
  elapsedSeconds: number;
  onQuestionChange: (value: string) => void;
  onRankingChange: (ranking: RankingOption) => void;
  onLimitChange: (limit: number) => void;
  onSubmit: () => void;
  onCancel: () => void;
}

const RANKING_DETAILS: Record<RankingOption, string> = {
  'MiniLM-L6': 'Scores top 16 candidates locally',
  'MiniLM-L12': 'Scores top 32 candidates (single paper only)',
  'Hybrid only': 'Vector + BM25 only, skips neural reranking',
};

export function Composer({
  mode,
  question,
  ranking,
  searchLimit,
  config,
  scopeCount,
  scopeIssue,
  isScopeSyncing = false,
  isBusy,
  elapsedSeconds,
  onQuestionChange,
  onRankingChange,
  onLimitChange,
  onSubmit,
  onCancel,
}: ComposerProps) {
  const isSearch = mode === 'Search';
  const [limitDraft, setLimitDraft] = useState(String(searchLimit));
  useEffect(() => {
    setLimitDraft(String(searchLimit));
  }, [searchLimit]);
  const maxChars = config.max_question_chars;
  const charRatio = question.length / maxChars;
  const requiresText = mode === 'Search' || mode === 'Ask';
  const submitDisabled =
    isBusy || isScopeSyncing || scopeCount === 0 || Boolean(scopeIssue);

  const handleSubmit = (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    if (submitDisabled) return;
    onSubmit();
  };

  return (
    <form
      className="composer"
      onSubmit={handleSubmit}
      aria-label={`${mode} request form`}
      noValidate
    >
      <div className="composer-field">
        <label htmlFor="workspace-query" className="sr-only">
          {isSearch ? 'Search query' : `${mode} question or optional focus`}
        </label>
        <textarea
          id="workspace-query"
          rows={2}
          onKeyDown={(e) => {
            if (e.key === 'Enter' && !e.shiftKey && !e.nativeEvent.isComposing) {
              e.preventDefault();
              e.currentTarget.form?.requestSubmit();
            }
          }}
          className="composer-input"
          value={question}
          maxLength={maxChars}
          placeholder={MODE_HINTS[mode]}
          autoComplete="off"
          required={requiresText}
          aria-describedby="composer-description"
          onChange={(e) => onQuestionChange(e.target.value)}
        />
        {charRatio >= 0.75 ? (
          <span
            className={`char-counter${charRatio >= 0.95 ? ' is-near-limit' : ''}`}
            aria-live="polite"
          >
            {question.length}/{maxChars}
          </span>
        ) : null}
      </div>

      <div id="composer-description" className="composer-meta">
        {isSearch ? (
          <div className="search-options">
            <fieldset className="ranking-fieldset">
              <legend className="option-label">Passage ranking</legend>
              <div className="ranking-group">
                {config.ranking_options.map((option) => {
                  const l12Disabled = option === 'MiniLM-L12' && scopeCount !== 1;
                  const checked = ranking === option;
                  return (
                    <label
                      key={option}
                      className={`ranking-option${checked ? ' is-selected' : ''}${l12Disabled ? ' is-disabled' : ''}`}
                      title={RANKING_DETAILS[option]}
                    >
                      <input
                        type="radio"
                        name="passage-ranking"
                        value={option}
                        checked={checked}
                        disabled={l12Disabled}
                        onChange={() => onRankingChange(option)}
                      />
                      <span>{option}</span>
                    </label>
                  );
                })}
              </div>
              <p className="helper-text ranking-help">
                MiniLM downloads a local model on first use. L6 scores 16 candidates. L12 scores 32 and requires a single selected paper. Hybrid skips neural reranking.
              </p>
            </fieldset>

            <div className="limit-control">
              <label htmlFor="search-limit" className="option-label">
                Max passages
              </label>
              <input
                id="search-limit"
                type="number"
                min={1}
                max={32}
                step={1}
                value={limitDraft}
                className="limit-input"
                onChange={(e) => {
                  const val = e.target.value;
                  setLimitDraft(val);
                  if (val.trim() === '') return;
                  const raw = Number.parseInt(val, 10);
                  if (!Number.isNaN(raw)) {
                    onLimitChange(Math.min(32, Math.max(1, raw)));
                  }
                }}
                onBlur={() => {
                  const raw = Number.parseInt(limitDraft, 10);
                  const clamped = Number.isNaN(raw)
                    ? searchLimit
                    : Math.min(32, Math.max(1, raw));
                  onLimitChange(clamped);
                  setLimitDraft(String(clamped));
                }}
              />
            </div>
          </div>
        ) : (
          <p className="task-description">
            {mode === 'Ask' ? 'Shift + Enter for a new line' : config.analysis_tasks[mode]}
          </p>
        )}
      </div>

      <div className="composer-actions">
        <button
          type="submit"
          className="btn btn-primary"
          disabled={submitDisabled}
        >
          {isSearch ? <IconSearch width={15} height={15} /> : null}
          <span>{MODE_ACTIONS[mode]}</span>
        </button>

        {isScopeSyncing && !isBusy ? (
          <div className="busy-bar" role="status" aria-live="polite">
            <span className="spinner" aria-hidden="true" />
            <span className="busy-label">Updating scope…</span>
          </div>
        ) : null}

        {isBusy ? (
          <div className="busy-bar" role="status" aria-live="polite">
            <span className="spinner" aria-hidden="true" />
            <span className="busy-label">
              {isSearch ? 'Searching passages…' : 'Running analysis…'} ({elapsedSeconds}s)
            </span>
            <button
              type="button"
              className="btn btn-ghost btn-sm"
              onClick={onCancel}
            >
              <IconX width={14} height={14} />
              <span>Stop waiting</span>
            </button>
          </div>
        ) : null}
      </div>
    </form>
  );
}
