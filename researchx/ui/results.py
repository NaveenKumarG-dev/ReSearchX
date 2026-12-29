"""Render verified search passages and cited analysis results from API DTOs."""

import re
from collections.abc import Callable
from html import escape
from typing import Any

import streamlit as st

_MD_SPECIAL = re.compile(r"([\\*_`\[\]$~])")


def _md_escape(text: str) -> str:
    return _MD_SPECIAL.sub(r"\\\1", text)


def plain(text: str) -> None:
    st.html(f"<div style='overflow-wrap:anywhere'>{escape(text)}</div>")


def export(turn: dict[str, Any]) -> str:
    answer = turn["answer"]
    lines = [turn["mode"], turn["question"], ""]
    for f in answer["findings"]:
        lines.extend([f["topic"], f["statement"]])
        for s in f["sources"]:
            lines.append(f"  {s['name']}, PDF p. {s['page']} — “{s['quote']}”")
        lines.append("")
    if answer["missing"]:
        lines.append("No verified coverage for " + ", ".join(answer["missing"]))
    return "\n".join(lines)


def show_answer(turn: dict[str, Any], index: int) -> None:
    answer = turn["answer"]
    if not answer["findings"]:
        st.warning(
            "Insufficient verified evidence. Try a narrower question or inspect Search results."
        )
    for f in answer["findings"]:
        st.html(
            f'<div class="kicker">{escape(f["topic"])}</div>'
            f'<div class="finding">{escape(f["statement"])}</div>'
        )
        for s in f["sources"]:
            with st.expander(
                f"{_md_escape(s['name'])} · PDF p. {s['page']}",
                icon=":material/format_quote:",
            ):
                st.html(f'<div class="quote">{escape(s["quote"])}</div>')
                st.caption("Surrounding passage")
                plain(s["passage"])
    if answer["missing"]:
        st.caption("No verified coverage for")
        plain(", ".join(answer["missing"]))
    if answer["rejected"]:
        st.caption(f"{answer['rejected']} findings withheld during citation review.")
    if answer["findings"]:
        filename = f"researchx-{turn['mode'].lower().replace(' ', '-')}.txt"
        st.download_button(
            "Download notes",
            export(turn),
            filename,
            key=f"notes{index}",
            icon=":material/download:",
        )


def render_history(state: Any, *, on_clear: Callable[[], None] | None = None) -> None:
    if not state.turns:
        return
    if st.button("Clear conversation", type="tertiary"):
        if on_clear is not None:
            on_clear()
        state.turns = []
        st.rerun()
    for i, turn in reversed(list(enumerate(state.turns))):
        with st.container(border=True):
            st.badge(turn["mode"])
            if turn.get("question"):
                plain(turn["question"])
            st.divider()
            if turn.get("answer") is not None:
                show_answer(turn, i)
            elif not turn.get("results"):
                st.info(
                    "No matching passages found. Try broader terms or select additional papers."
                )
            else:
                for doc in turn["results"]:
                    st.html(
                        f'<div class="kicker">{escape(doc["name"])} · PDF p. {doc["page"]}</div>'
                    )
                    plain(doc["text"])
                    st.divider()
