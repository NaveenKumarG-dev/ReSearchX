"""Sidebar library controls communicating strictly via the ResearchX API client."""

from collections.abc import Callable
from typing import Any

import streamlit as st

from .client import ApiError, ResearchXClient
from .results import plain


def sidebar(
    state: Any,
    client: ResearchXClient,
    session_id: str,
    *,
    on_session_expired: Callable[[], None],
) -> dict[str, dict[str, Any]]:
    papers: dict[str, dict[str, Any]] = state.get("papers", {})
    with st.sidebar:
        st.html('<div class="brand">ResearchX</div>')
        st.caption("PERSONAL LIBRARY")
        files = st.file_uploader(
            "Add papers",
            type=["pdf"],
            accept_multiple_files=True,
            key=f"files{state.batch}",
        )
        notices = state.pop("import_notices", ())
        for level, message, label in notices:
            getattr(st, level)(message)
            plain(label)
        if st.button(
            "Index papers", type="primary", width="stretch", disabled=not files
        ):
            payloads = [(f.name, f.getvalue()) for f in files]
            with st.spinner("Indexing PDF…"):
                try:
                    resp = client.upload_papers(session_id, payloads)
                except ApiError as err:
                    if err.code == "SESSION_NOT_FOUND":
                        on_session_expired()
                    st.error(err.message)
                else:
                    batch_notices = []
                    for item in resp["results"]:
                        status = item["status"]
                        if status == "indexed":
                            batch_notices.append(
                                ("success", item["message"], item["paper"]["name"])
                            )
                        elif status == "duplicate":
                            batch_notices.append(
                                ("info", item["message"], item["paper"]["name"])
                            )
                        else:
                            batch_notices.append(
                                ("error", item["message"], item["filename"])
                            )
                    prev_ids = set(papers.keys())
                    new_papers = {p["id"]: p for p in resp["papers"]}
                    state.papers = new_papers
                    state.active = frozenset(resp["selected_scope"])
                    if set(new_papers.keys()) != prev_ids:
                        state.turns = []
                        state.pop("scope", None)
                    papers = new_papers
                    if resp["had_error"]:
                        for level, message, label in batch_notices:
                            getattr(st, level)(message)
                            plain(label)
                    else:
                        state.import_notices = batch_notices
                        state.batch += 1
                        st.rerun()

        st.divider()
        st.subheader(f"Library · {len(papers)}")
        for paper in papers.values():
            plain(paper["name"])
            st.caption(f"{paper['pages']} pages · {paper['passages']} passages")
            if paper.get("skipped"):
                st.caption(
                    "No text on PDF pages " + ", ".join(map(str, paper["skipped"]))
                )
        if papers and st.button("Clear library and history", width="stretch"):
            try:
                client.clear_papers(session_id)
            except ApiError as err:
                if err.code == "SESSION_NOT_FOUND":
                    on_session_expired()
                else:
                    st.error(err.message)
            else:
                state.papers = {}
                state.turns = []
                state.active = frozenset()
                state.batch += 1
                state.pop("scope", None)
                st.rerun()
        st.caption(
            "Session only. Refreshing can clear your library. Search runs locally on the API server. "
            "Analysis sends excerpts, filenames and questions to Gemini."
        )

    return papers
