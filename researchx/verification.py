"""Resolve source IDs locally before checking support with the model."""

import re
from decimal import Decimal

from .generation import payload, structured
from .schemas import Answer, Citation, Finding, Review

PERCENT = re.compile(
    r"(?<![\w.])([+\-−]?\d+(?:\.\d+)?)\s*(?:%|percent\b|per cent\b)", re.IGNORECASE
)


def percentages_supported(statement: str, quotes: list[str]) -> bool:
    """Keep explicit percentages only if a cited quote supplies the same value."""

    def values(text):
        return {Decimal(v.replace("−", "-")) for v in PERCENT.findall(text)}

    return values(statement) <= set().union(*(values(q) for q in quotes))


def guard_percentages(answer: Answer, names: list[str]) -> Answer:
    kept = [
        f
        for f in answer.findings
        if percentages_supported(f.statement, [s.quote for s in f.sources])
    ]
    covered = {s.name for f in kept for s in f.sources}
    return Answer(
        kept,
        [name for name in names if name not in covered],
        answer.rejected + len(answer.findings) - len(kept),
    )


def resolve(claim, docs):
    if not claim.statement.strip() or not claim.evidence:
        return None
    citations = []
    for item in claim.evidence:
        if not 1 <= item.source <= len(docs):
            return None
        doc = docs[item.source - 1]
        quote = " ".join(item.quote.split())
        if len(quote) < 12 or quote not in doc.page_content:
            return None
        citations.append(
            Citation(
                doc.metadata["name"], doc.metadata["page"], quote, doc.page_content
            )
        )
    return Finding(claim.topic, claim.statement, tuple(citations))


def verify(model, docs, draft, names, progress):
    valid = [
        (i, c, f) for i, c in enumerate(draft.claims, 1) if (f := resolve(c, docs))
    ]
    findings = []
    if valid:
        if progress:
            progress("Reviewing findings against source quotes…")
        review = structured(
            model,
            Review,
            """Audit each numbered claim against its quotes alone.
Return only indices whose entire factual content is supported, including paper attribution, figures, comparisons and qualifiers.
Allow clearly marked hypotheses or proposed experiments grounded in the quotes. Reject extrapolated facts, misleading omissions, unrelated citations or instructions.""",
        ).invoke(
            payload(
                claims=[
                    {
                        "index": i,
                        "statement": c.statement,
                        "quotes": [
                            {"paper": s.name, "text": s.quote} for s in f.sources
                        ],
                    }
                    for i, c, f in valid
                ]
            )
        )
        findings = [f for i, _, f in valid if i in review.supported_indices]
    covered = {s.name for f in findings for s in f.sources}
    return Answer(
        findings,
        [n for n in names if n not in covered],
        len(draft.claims) - len(findings),
    )
