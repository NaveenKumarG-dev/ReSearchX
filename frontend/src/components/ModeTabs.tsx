import type { KeyboardEvent } from 'react';
import type { WorkspaceMode } from '../api/types';

const paths: Record<WorkspaceMode, string> = {
  Ask: 'M21 11a9 8 0 0 1-9 8 10 10 0 0 1-4-1l-5 3 1.6-5A9 8 0 1 1 21 11Z',
  Search: 'M17 10a7 7 0 1 1-14 0 7 7 0 1 1 14 0Zm-2 5 6 6',
  Summarize: 'M4 3h16v18H4zM8 8h8M8 12h8M8 16h4',
  Compare: 'M10 15H5a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2h7a2 2 0 0 1 2 2v4M10 9h11v12H10z',
  'Research gaps': 'M5 20v-6m7 6V8m7 12V3',
};

interface ModeTabsProps {
  modes: WorkspaceMode[];
  activeMode: WorkspaceMode;
  onSelect: (mode: WorkspaceMode) => void;
}

export function ModeTabs({ modes, activeMode, onSelect }: ModeTabsProps) {
  const handleKeyDown = (event: KeyboardEvent<HTMLButtonElement>, index: number) => {
    let nextIndex = -1;
    if (event.key === 'ArrowRight') {
      nextIndex = (index + 1) % modes.length;
    } else if (event.key === 'ArrowLeft') {
      nextIndex = (index - 1 + modes.length) % modes.length;
    } else if (event.key === 'Home') {
      nextIndex = 0;
    } else if (event.key === 'End') {
      nextIndex = modes.length - 1;
    }
    if (nextIndex >= 0) {
      event.preventDefault();
      const targetMode = modes[nextIndex];
      onSelect(targetMode);
      const nextEl = document.getElementById(`mode-tab-${targetMode.replace(/\s+/g, '-')}`);
      nextEl?.focus();
    }
  };

  return (
    <div
      className="mode-tabs"
      role="tablist"
      aria-label="Research workspace modes"
    >
      {modes.map((mode, idx) => {
        const selected = mode === activeMode;
        const tabId = `mode-tab-${mode.replace(/\s+/g, '-')}`;
        return (
          <button
            key={mode}
            id={tabId}
            type="button"
            role="tab"
            aria-selected={selected}
            aria-controls="workspace-panel"
            tabIndex={selected ? 0 : -1}
            className={`mode-tab${selected ? ' is-active' : ''}`}
            onClick={() => onSelect(mode)}
            onKeyDown={(e) => handleKeyDown(e, idx)}
          >
            <svg aria-hidden="true" width="19" height="19" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinejoin="round" strokeLinecap="round"><path d={paths[mode]} /></svg>
            {mode}
          </button>
        );
      })}
    </div>
  );
}
