import type { PaperDTO, WorkspaceMode } from '../api/types';
import { IconAlert, IconCheck } from './Icons';

interface ScopeSelectorProps {
  papers: PaperDTO[];
  selectedIds: string[];
  mode: WorkspaceMode;
  maxAnalysisPapers: number;
  scopeIssue: string | null;
  disabled: boolean;
  onChange: (nextIds: string[]) => void;
}

export function ScopeSelector({
  papers,
  selectedIds,
  mode,
  maxAnalysisPapers,
  scopeIssue,
  disabled,
  onChange,
}: ScopeSelectorProps) {
  if (papers.length === 0) {
    return null;
  }

  const selectedSet = new Set(selectedIds);
  const allSelected = selectedIds.length === papers.length;
  const noneSelected = selectedIds.length === 0;

  const togglePaper = (paperId: string) => {
    if (selectedSet.has(paperId)) {
      onChange(selectedIds.filter((id) => id !== paperId));
    } else {
      onChange([...selectedIds, paperId]);
    }
  };

  return (
    <section className={papers.length === 1 ? 'scope-section single-paper' : 'scope-section'} aria-labelledby="scope-heading">
      <div className="scope-header">
        <div className="scope-title-row">
          <h2 id="scope-heading" className="section-label">
            {papers.length === 1 ? 'Include in query' : 'Papers in scope'}
          </h2>
          <span className="scope-count" aria-live="polite">
            {selectedIds.length} of {papers.length} selected
            {mode !== 'Search' && papers.length > maxAnalysisPapers
              ? ` · max ${maxAnalysisPapers} for ${mode}`
              : ''}
          </span>
        </div>
        {papers.length > 1 && <div className="scope-actions">
          <button
            type="button"
            className="text-btn"
            disabled={disabled || allSelected}
            onClick={() => onChange(papers.map((p) => p.id))}
          >
            Select all
          </button>
          <button
            type="button"
            className="text-btn"
            disabled={disabled || noneSelected}
            onClick={() => onChange([])}
          >
            Clear
          </button>
        </div>}
      </div>

      <div
        className="scope-chips"
        role="group"
        aria-label="Select papers to include in queries"
      >
        {papers.map((paper) => {
          const checked = selectedSet.has(paper.id);
          return (
            <label
              key={paper.id}
              className={`scope-chip${checked ? ' is-selected' : ''}${disabled ? ' is-disabled' : ''}`}
            >
              <input
                type="checkbox"
                className="scope-chip-input"
                checked={checked}
                disabled={disabled}
                onChange={() => togglePaper(paper.id)}
              />
              <span className="scope-chip-check" aria-hidden="true">
                {checked ? <IconCheck width={12} height={12} /> : null}
              </span>
              <span className="scope-chip-name">{paper.name}</span>
            </label>
          );
        })}
      </div>

      {scopeIssue ? (
        <p className="inline-callout is-warning" role="status">
          <IconAlert width={15} height={15} />
          <span>{scopeIssue}</span>
        </p>
      ) : null}

      {!scopeIssue && selectedIds.length === 0 ? (
        <p className="helper-text">
          Select at least one paper above to search or run analysis.
        </p>
      ) : null}

      {!scopeIssue && selectedIds.length > 1 && (mode === 'Ask' || mode === 'Search') ? (
        <p className="helper-text">
          For a question about one study, select just that paper above. Use Compare to examine all selected studies together.
        </p>
      ) : null}
    </section>
  );
}
