import type { TurnDTO } from '../api/types';
import { IconTrash } from './Icons';
import { TurnCard } from './TurnCard';

interface HistoryListProps {
  turns: TurnDTO[];
  isBusy: boolean;
  onClear: () => void;
}

export function HistoryList({ turns, isBusy, onClear }: HistoryListProps) {
  if (turns.length === 0) {
    return null;
  }

  const ordered = [...turns].map((turn, idx) => ({ turn, turnNumber: idx + 1 })).reverse();

  return (
    <section className="history-section" aria-labelledby="history-heading">
      <div className="history-header">
        <h2 id="history-heading" className="section-label">
          Evidence &amp; history ({turns.length})
        </h2>
        <button
          type="button"
          className="text-btn text-btn-danger"
          onClick={onClear}
          disabled={isBusy}
        >
          <IconTrash width={14} height={14} />
          <span>Clear conversation</span>
        </button>
      </div>

      <div className="history-list">
        {ordered.map(({ turn, turnNumber }) => (
          <TurnCard
            key={`turn-${turnNumber}-${turn.mode}-${turn.question}`}
            turn={turn}
            turnNumber={turnNumber}
          />
        ))}
      </div>
    </section>
  );
}
