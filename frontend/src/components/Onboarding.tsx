import type { WorkspaceMode } from '../api/types';

const guidance: Record<WorkspaceMode, string> = {
  Ask: 'Add a paper to ask questions and check each answer against the original page.',
  Search: 'Add papers to search their text locally for methods, datasets or results.',
  Summarize: 'Add a paper to summarize its main findings with page references.',
  Compare: 'Add at least two papers to compare their methods and results.',
  'Research gaps': 'Add papers to explore limitations and unanswered questions.',
};

export function Onboarding({ mode, uploadRef }: {
  mode: WorkspaceMode;
  uploadRef: (host: HTMLDivElement | null) => void;
}) {
  return (
    <section className="onboarding" aria-labelledby="onboarding-heading">
      <svg className="papers-art" aria-hidden="true" viewBox="0 0 184 120">
        <g transform="rotate(-17 89 102)">
          <rect x="42" y="18" width="73" height="86" rx="5" fill="#b8d6ff" />
          <path d="M50 31h39M50 39h27M50 47h36" stroke="#639df2" strokeWidth="3" />
        </g>
        <g transform="rotate(16 99 99)">
          <rect x="73" y="15" width="70" height="90" rx="5" fill="#2465ef" />
          <path d="M90 32h44M90 40h44M90 48h38" stroke="#90bbff" strokeWidth="3" />
        </g>
        <rect x="56" y="6" width="74" height="102" rx="5" fill="white" stroke="#204683" strokeWidth="2" />
        <path d="M66 19h44M66 25h31" stroke="#152e59" strokeWidth="3" />
        <path d="M66 37h54M66 43h54M66 49h46M66 60h23M66 66h23M66 72h23M66 78h16M66 89h54M66 95h37" stroke="#adbedb" strokeWidth="2.5" />
        <path d="M65 43h40" stroke="#ffe264" strokeWidth="6" opacity=".8" />
        <path d="M98 79v-9m9 9V60m9 19V53" stroke="#1863eb" strokeWidth="6" />
      </svg>
      <h2 id="onboarding-heading">Start with your papers</h2>
      <p>{guidance[mode]}</p>
      <div ref={uploadRef} className="upload-host" />
    </section>
  );
}
