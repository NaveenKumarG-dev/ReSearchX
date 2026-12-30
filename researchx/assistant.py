"""Orchestrate retrieval, writing and evidence checks."""

from collections.abc import Callable

from langchain_core.runnables import RunnableLambda, RunnablePassthrough

from .generation import gemini, payload, writer_chain
from .library import Library, LibraryError
from .planning import TASKS, plan_search
from .schemas import Answer, Claim, Draft, Plan, Review
from .verification import guard_percentages, review_research_gaps, verify

__all__ = ["TASKS", "Answer", "Claim", "Draft", "Plan", "Review", "analyze", "gemini"]


def analyze(
    lib: Library,
    scope,
    mode,
    question,
    history=(),
    model=None,
    progress: Callable[[str], None] | None = None,
    *,
    context_limit: int | None = None,
    post_filter: Callable[[Answer, list[str]], Answer] = guard_percentages,
) -> Answer:
    if mode == "Compare" and len(scope) < 2:
        raise LibraryError("Choose at least two papers to compare.")
    if not scope or len(scope) > 8:
        raise LibraryError("Choose one to eight papers for analysis.")
    if mode == "Ask" and not question.strip():
        raise LibraryError("Enter a research question.")
    model = model or gemini()
    names = [lib.papers[key].name for key in scope]

    limit = max(14, 5 * len(scope)) if context_limit is None else context_limit
    if limit < len(scope):
        raise LibraryError("Context budget must accommodate all selected papers.")
    query, searches = plan_search(model, mode, question, names, history, progress)

    def retrieve(inputs):
        if progress:
            progress("Ranking passages across selected papers…")
        docs = lib.search(inputs, scope, limit=limit, balanced=True)
        if progress:
            progress(f"Analyzing {len(docs)} passages with Gemini…")
        return payload(
            question=query,
            papers=names,
            passages=[
                {"source": i, "paper": d.metadata["name"], "text": d.page_content}
                for i, d in enumerate(docs, 1)
            ],
        ) | {"documents": docs}

    writer = writer_chain(model, TASKS[mode])
    chain = RunnableLambda(retrieve) | RunnablePassthrough.assign(draft=writer)
    result = chain.invoke(searches)
    docs, draft = result["documents"], result["draft"]
    checked = verify(model, docs, draft, names, progress, mode=mode, focus=query)
    if mode == "Research gaps" and checked.findings:
        if progress:
            progress(
                "Checking research gaps against experiments in the selected papers…"
            )
        checked = review_research_gaps(model, lib, scope, checked, names, query)
    return post_filter(checked, names)
