import { IconMenu } from './Icons';

interface BannerProps {
  onOpenLibrary: () => void;
  paperCount: number;
  mobileOpen: boolean;
}

export function Banner({ onOpenLibrary, paperCount, mobileOpen }: BannerProps) {
  return (
    <header className="banner">
      <h1 className="headline">Workspace</h1>
      <button
        type="button"
        className="mobile-library-btn"
        onClick={onOpenLibrary}
        aria-expanded={mobileOpen}
        aria-controls="library-sidebar"
      >
        <IconMenu />
        <span>Library ({paperCount})</span>
      </button>
    </header>
  );
}
