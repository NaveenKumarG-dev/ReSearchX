const STEPS = [
  {
    kicker: '01   Import',
    detail: 'Add text-based PDFs in the library sidebar, then select Index papers.',
  },
  {
    kicker: '02   Investigate',
    detail: 'Ask a question or compare methods, datasets and results.',
  },
  {
    kicker: '03   Verify',
    detail: 'Open each citation to check the exact wording and PDF page.',
  },
];

export function Onboarding() {
  return (
    <section className="onboarding" aria-labelledby="onboarding-heading">
      <h2 id="onboarding-heading" className="onboarding-title">
        Start with your papers
      </h2>
      <div className="onboarding-grid">
        {STEPS.map((step) => (
          <article key={step.kicker} className="onboarding-card">
            <p className="kicker">{step.kicker}</p>
            <p className="onboarding-detail">{step.detail}</p>
          </article>
        ))}
      </div>
    </section>
  );
}
