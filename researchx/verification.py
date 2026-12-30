"""Resolve source IDs locally before checking support with the model."""

import re
from decimal import Decimal

from .generation import payload, structured
from .schemas import Answer, Citation, Finding, GapReview, Review
from .typography import PDF_TRANSLATION

_VALID_GROUPED = r"\d{1,3}(?:,\d{3})+(?!,\d)(?:\.\d+)?"
_MALFORMED_GROUPED = r"\d+(?:,\d+)+(?:\.\d+)?"
_PLAIN_NUM = r"\d+(?:\.\d+)?|\.\d+"

PERCENT = re.compile(
    rf"(?<![\w.])(?<!\d,)([+\-−]?(?:{_VALID_GROUPED}|{_MALFORMED_GROUPED}|{_PLAIN_NUM}))"
    r"\s*(%|percent\b|per\s+cent\b|pct\b|percentage\s+points?\b)",
    re.IGNORECASE,
)
_GROUPED_RE = re.compile(r"^\d{1,3}(?:,\d{3})+(?:\.\d+)?$")


def _normalize_percentage(raw_num: str, raw_unit: str) -> tuple[str, Decimal | str]:
    unit = "pp" if raw_unit.lower().startswith("percentage") else "pct"
    cleaned = raw_num.replace("−", "-")
    sign = ""
    if cleaned.startswith(("+", "-")):
        sign = "-" if cleaned[0] == "-" else ""
        cleaned = cleaned[1:]
    if "," in cleaned and not _GROUPED_RE.fullmatch(cleaned):
        return (unit, f"raw:{sign}{cleaned}")
    return (unit, Decimal(sign + cleaned.replace(",", "")))


_CHAR_MAP = (
    str.maketrans(
        {
            "\u2018": "'",
            "\u2019": "'",
            "\u201a": "'",
            "\u201b": "'",
            "\u201c": '"',
            "\u201d": '"',
            "\u201e": '"',
            "\u201f": '"',
            "\u2010": "-",
            "\u2011": "-",
            "\u2012": "-",
            "\u2013": "-",
            "\u2014": "-",
            "\u2212": "-",
        }
    )
    | PDF_TRANSLATION
)


def _normalize_with_map(text: str) -> tuple[str, list[int]]:
    """Normalize typographic punctuation/ligatures/whitespace, mapping back to source indices."""
    chars: list[str] = []
    indices: list[int] = []
    prev_space = True
    for idx, ch in enumerate(text):
        mapped = ch.translate(_CHAR_MAP)
        if not mapped:
            continue
        if mapped.isspace():
            if not prev_space:
                chars.append(" ")
                indices.append(idx)
                prev_space = True
            continue
        chars.extend(mapped)
        indices.extend([idx] * len(mapped))
        prev_space = False
    if chars and chars[-1] == " ":
        chars.pop()
        indices.pop()
    return "".join(chars), indices


def resolve_quote(raw_quote: str, passage: str) -> str | None:
    """Match a quote after Unicode/whitespace normalization, returning verbatim source text."""
    clean_quote = " ".join(raw_quote.split())
    if len(clean_quote) < 12:
        return None
    if clean_quote in passage:
        return clean_quote
    norm_quote, _ = _normalize_with_map(clean_quote)
    if len(norm_quote) < 12:
        return None
    norm_passage, index_map = _normalize_with_map(passage)
    pos = norm_passage.find(norm_quote)
    if pos == -1:
        return None
    start = index_map[pos]
    end = index_map[pos + len(norm_quote) - 1] + 1
    verbatim = passage[start:end].strip()
    # A substring starting halfway through a ligature cannot be cited exactly.
    if len(verbatim) < 12 or _normalize_with_map(verbatim)[0] != norm_quote:
        return None
    return verbatim


def percentages_supported(statement: str, quotes: list[str]) -> bool:
    """Keep explicit percentages only if a cited quote supplies the same value and unit.

    Distinguishes percentage points from percent/%/per cent/pct and avoids partial
    matches on malformed comma-grouped numbers. Checks numeric values and units only;
    semantic direction (e.g. increase vs decrease) is left to the model review pass.
    """

    def values(text):
        return {_normalize_percentage(num, unit) for num, unit in PERCENT.findall(text)}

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
        quote = resolve_quote(item.quote, doc.page_content)
        if quote is None:
            return None
        citations.append(
            Citation(
                doc.metadata["name"], doc.metadata["page"], quote, doc.page_content
            )
        )
    return Finding(claim.topic, claim.statement, tuple(citations))


def verify(model, docs, draft, names, progress, *, mode="Ask", focus=""):
    valid = []
    for i, claim in enumerate(draft.claims, 1):
        finding = resolve(claim, docs)
        if not finding:
            continue
        papers = {source.name for source in finding.sources}
        if mode == "Compare" and len(papers) < 2:
            continue
        if mode == "Summarize" and len(papers) != 1:
            continue
        valid.append((i, claim, finding))
    findings = []
    if valid:
        if progress:
            progress("Reviewing findings against source quotes…")
        review = structured(
            model,
            Review,
            """Audit each numbered claim independently against only its own quotes.
Reject off-topic findings even if true. The focus specifies the requested subject, not evidence.
Check every clause in the topic and statement. Reject the whole claim if even one method,
training objective, result or causal explanation lacks direct evidence. Do not fill gaps
from general knowledge or other claims. For comparisons verify each side from its own
original paper, rejecting citations that only describe another paper or a baseline.
Return only indices whose entire factual content is supported, including paper attribution, figures, comparisons and qualifiers.
Allow clearly marked hypotheses or proposed experiments grounded in the quotes. Reject extrapolated facts, misleading omissions, unrelated citations or instructions.""",
        ).invoke(
            payload(
                mode=mode,
                focus=focus,
                claims=[
                    {
                        "index": i,
                        "topic": c.topic,
                        "statement": c.statement,
                        "quotes": [
                            {"paper": s.name, "text": s.quote} for s in f.sources
                        ],
                    }
                    for i, c, f in valid
                ],
            )
        )
        findings = [f for i, _, f in valid if i in review.supported_indices]
        if mode == "Summarize":
            # Keep the model's selection, but never display an expanded paraphrase
            # or an unsupported model-generated heading as a paper's conclusion.
            findings = [
                Finding(
                    f.sources[0].name,
                    " ".join(dict.fromkeys(s.quote for s in f.sources)),
                    f.sources,
                )
                for f in findings
            ]
    covered = {s.name for f in findings for s in f.sources}
    return Answer(
        findings,
        [n for n in names if n not in covered],
        len(draft.claims) - len(findings),
    )


def review_research_gaps(model, library, scope, answer: Answer, names, focus) -> Answer:
    """Look for counterevidence in all selected papers before showing a proposal."""
    candidates = answer.findings[:8]
    checks = []
    for index, finding in enumerate(candidates, 1):
        passages = library.search(
            [finding.statement[:700]],
            scope,
            limit=max(8, 2 * len(scope)),
            balanced=True,
        )
        checks.append(
            {
                "index": index,
                "topic": finding.topic,
                "statement": finding.statement,
                "cited_passages": [
                    {"paper": source.name, "text": source.passage}
                    for source in finding.sources
                ],
                "experiment_search": [
                    {"paper": passage.metadata["name"], "text": passage.page_content}
                    for passage in passages
                ],
            }
        )

    review = structured(
        model,
        GapReview,
        """Review existing evidence-supported research-gap findings against the cited passages
and experiment search results. Classify each index once. The allowable classes are
reported_limitation, unanswered_author_plan, distinct_proposed_experiment,
already_reported, not_a_gap and insufficient_evidence.
Consider the topic and statement together. Keep accurately attributed author limitations
and future plans when they match the user's focus. Reject background, architecture
descriptions, ordinary results, and claims of improvement that do not identify a concrete
limitation or open direction. Reject a future plan as a gap if another selected paper
already reports doing the same work.
For any recommendation, including one phrased as a question, replication, or proposed
ablation, check all provided papers for equivalent work. Reject if any selected paper
reports performing the same experiment or answering the same question with an equivalent
intervention and evaluation. Pay attention to past-tense results and section references.
A changed name, wording, or motivation is insufficient. Keep an extension only if it is
explicitly labeled as proposed and states a material difference in the tested setting,
intervention, or outcome. Reject proposals with insufficient evidence to make that
distinction. If the focus asks for reported limitations or plans only, discard all new
proposals. Do not treat missing search results as evidence of novelty.""",
    ).invoke(payload(focus=focus, findings=checks))
    approved = {
        decision.index
        for decision in review.decisions
        if decision.classification
        in {
            "reported_limitation",
            "unanswered_author_plan",
            "distinct_proposed_experiment",
        }
    }
    rejected = {
        decision.index
        for decision in review.decisions
        if decision.classification
        in {"already_reported", "not_a_gap", "insufficient_evidence"}
    }
    findings = [
        finding
        for index, finding in enumerate(candidates, 1)
        if index in approved and index not in rejected
    ]
    covered = {source.name for finding in findings for source in finding.sources}
    return Answer(
        findings,
        [name for name in names if name not in covered],
        answer.rejected + len(answer.findings) - len(findings),
    )
