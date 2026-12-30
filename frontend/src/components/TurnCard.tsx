import { useState } from 'react';
import type { CitationDTO, TurnDTO } from '../api/types';
import { formatTurnNotes, notesFilename } from '../lib/validation';
import { IconAlert, IconChevron, IconDownload, IconInfo, IconQuote } from './Icons';

interface CitationItemProps {
  source: CitationDTO;
}

function CitationItem({ source }: CitationItemProps) {
  const [open, setOpen] = useState(false);

  return (
    <div className={`citation${open ? ' is-open' : ''}`}>
      <button
        type="button"
        className="citation-toggle"
        aria-expanded={open}
        onClick={() => setOpen((prev) => !prev)}
      >
        <IconQuote width={14} height={14} className="citation-quote-icon" />
        <span className="citation-label">
          {source.name} · PDF p. {source.page}
        </span>
        <IconChevron width={14} height={14} className="citation-chevron" />
      </button>
      {open ? (
        <div className="citation-body">
          <blockquote className="quote"><mark>{source.quote}</mark></blockquote>
          <p className="citation-passage-label">Surrounding passage</p>
          <p className="passage-text">{source.passage}</p>
        </div>
      ) : null}
    </div>
  );
}

function downloadNotes(turn: TurnDTO) {
  const text = formatTurnNotes(turn);
  const blob = new Blob([text], { type: 'text/plain;charset=utf-8' });
  const url = URL.createObjectURL(blob);
  const link = document.createElement('a');
  link.href = url;
  link.download = notesFilename(turn.mode);
  document.body.appendChild(link);
  link.click();
  document.body.removeChild(link);
  URL.revokeObjectURL(url);
}

interface TurnCardProps {
  turn: TurnDTO;
  turnNumber: number;
}

export function TurnCard({ turn, turnNumber }: TurnCardProps) {
  const answer = turn.answer;
  const results = turn.results;

  return (
    <article
      className="turn-card"
      aria-label={`Result ${turnNumber}: ${turn.mode}`}
    >
      <header className="turn-header">
        <span className="mode-badge">{turn.mode}</span>
        {turn.question ? <p className="turn-question">{turn.question}</p> : null}
      </header>

      {turn.warning ? (
        <p className="inline-callout is-warning" role="status">
          <IconAlert width={15} height={15} />
          <span>{turn.warning}</span>
        </p>
      ) : null}

      <div className="turn-body">
        {answer != null ? (
          <div className="answer-view">
            <p className="helper-text">
              Check AI findings against the original paper. Automated checks cannot establish scientific accuracy.
            </p>
            {answer.findings.length === 0 ? (
              <p className="inline-callout is-warning" role="status">
                <IconAlert width={15} height={15} />
                <span>
                  No findings passed the automated evidence checks. Try a narrower question or inspect Search results.
                </span>
              </p>
            ) : (
              <ol className="findings-list">
                {answer.findings.map((finding, idx) => (
                  <li key={`${finding.topic}-${idx}`} className="finding-item">
                    <p className="kicker">{finding.topic}</p>
                    <p className="finding-statement">{finding.statement}</p>
                    {finding.sources.length > 0 ? (
                      <div className="citations-list">
                        {finding.sources.map((source, sIdx) => (
                          <CitationItem
                            key={`${source.name}-${source.page}-${sIdx}`}
                            source={source}
                          />
                        ))}
                      </div>
                    ) : null}
                  </li>
                ))}
              </ol>
            )}

            {answer.missing.length > 0 ? (
              <div className="answer-meta">
                <p className="caption-label">No findings passed the automated checks for</p>
                <p className="passage-text">{answer.missing.join(', ')}</p>
              </div>
            ) : null}

            {answer.rejected > 0 ? (
              <p className="helper-text">
                {answer.rejected}{' '}
                {answer.rejected === 1 ? 'finding' : 'findings'} withheld during citation review.
              </p>
            ) : null}

            {answer.findings.length > 0 ? (
              <div className="turn-footer">
                <button
                  type="button"
                  className="btn btn-secondary btn-sm"
                  onClick={() => downloadNotes(turn)}
                >
                  <IconDownload width={14} height={14} />
                  <span>Download notes</span>
                </button>
              </div>
            ) : null}
          </div>
        ) : !results || results.length === 0 ? (
          <p className="inline-callout is-info">
            <IconInfo width={15} height={15} />
            <span>
              No matching passages found. Try broader terms or select additional papers.
            </span>
          </p>
        ) : (
          <ol className="passages-list">
            {results.map((doc, idx) => (
              <li key={`${doc.paper_id}-${doc.page}-${idx}`} className="passage-item">
                <div className="passage-meta">
                  <span className="kicker">
                    {doc.name} · PDF p. {doc.page}
                  </span>
                  {typeof doc.score === 'number' && Number.isFinite(doc.score) ? (
                    <span className="score-chip" title="Retrieval/rerank score">
                      Score {doc.score.toFixed(3)}
                    </span>
                  ) : null}
                </div>
                <p className="passage-text">{doc.text}</p>
              </li>
            ))}
          </ol>
        )}
      </div>
    </article>
  );
}
