from .generation import payload, structured
from .schemas import Plan

TASKS = {
    "Ask": "Answer the question directly. Break complex results into short, precise claims.",
    "Summarize": "For each paper separately, summarize motivation, approach, evaluation, results and limitations.",
    "Compare": "Compare methods, model architectures, datasets, evaluation and findings by dimension. Cite both sides of contrasts. Avoid ranking incomparable experiments.",
    "Research gaps": "Distinguish explicit limitations from possible gaps in this collection. Pair each proposed direction with a concrete experiment. Label hypotheses. Never claim global novelty.",
}
FACETS = [
    "abstract motivation approach methodology architecture",
    "experiments datasets benchmarks results metrics findings",
    "discussion limitations conclusion future work",
]


def plan_search(model, mode, question, names, history, progress):
    query = question.strip()
    if mode == "Ask" or history:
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
    if mode != "Ask":
        searches += FACETS
    searches = list(
        dict.fromkeys(trimmed for s in searches if (trimmed := s[:700].strip()))
    )

    return query, searches
