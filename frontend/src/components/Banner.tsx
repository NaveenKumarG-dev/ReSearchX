import { IconMenu } from './Icons';

interface BannerProps {
  onOpenLibrary: () => void;
  paperCount: number;
  mobileOpen: boolean;
}

export function Banner({ onOpenLibrary, paperCount, mobileOpen }: BannerProps) {
  return (
    <header className="banner">
      <div className="banner-rings" aria-hidden="true" />
      <div className="banner-top">
        <p className="kicker banner-kicker">ResearchX &nbsp;/&nbsp; Reading room</p>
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
      </div>
      <h1 className="headline">Explore the evidence</h1>
      <p className="banner-subtitle">
        Search across papers and trace findings back to the page.
      </p>
    </header>
  );
}
