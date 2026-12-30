from .generation import payload, structured
from .schemas import Plan

TASKS = {
    "Ask": "Answer the question directly. Break complex results into short, precise claims.",
    "Summarize": "Summarize each paper separately. Prioritize the requested focus. Give each distinct method or training objective its own direct supporting quotation. Never combine different papers in a finding.",
    "Compare": "Each claim must be a complete paired comparison with direct evidence from at least two different original papers in that same claim. Name both subjects. Never split the sides into separate claims or use a related-work description in place of the original paper. Avoid ranking incomparable experiments.",
    "Research gaps": "Distinguish explicit limitations from possible gaps in this collection. Pair each proposed direction with a concrete experiment. Label hypotheses. Never claim global novelty.",
}
FACETS = [
    "abstract motivation approach methodology architecture",
    "experiments datasets benchmarks results metrics findings",
    "discussion limitations conclusion future work",
]


def plan_search(model, mode, question, names, history, progress):
    query = question.strip()
    if mode == "Ask" or history or (mode == "Research gaps" and query):
        if progress:
            progress("Resolving the question and planning searches…")
        plan = structured(
            model,
            Plan,
            "Resolve follow-ups using recent turns. Return a standalone question preserving names, numbers and intent, plus up to three short complementary search queries for its components. Do not answer.",
        ).invoke(
            payload(
                question=query, task=TASKS[mode], papers=names, history=history[-4:]
            )
        )
        query = plan.standalone.strip() or query
        searches = [query, *plan.searches[:3]]
    else:
        searches = [query] if query else []
    if mode != "Ask" and not (mode == "Research gaps" and query):
        searches += FACETS
    searches = list(
        dict.fromkeys(trimmed for s in searches if (trimmed := s[:700].strip()))
    )

    return query, searches
