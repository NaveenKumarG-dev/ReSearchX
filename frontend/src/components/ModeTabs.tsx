import type { KeyboardEvent } from 'react';
import type { WorkspaceMode } from '../api/types';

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
            {mode}
          </button>
        );
      })}
    </div>
  );
}
