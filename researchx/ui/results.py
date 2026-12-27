from html import escape

import streamlit as st


def plain(text):
    st.html(f"<div style='overflow-wrap:anywhere'>{escape(text)}</div>")


def export(turn):
    lines = [turn["mode"], turn["question"], ""]
    for f in turn["answer"].findings:
        lines.extend([f.topic, f.statement])
        for s in f.sources:
            lines.append(f"  {s.name}, PDF p. {s.page} — “{s.quote}”")
        lines.append("")
    if turn["answer"].missing:
        lines.append("No verified coverage for " + ", ".join(turn["answer"].missing))
    return "\n".join(lines)


def show_answer(turn, index):
    answer = turn["answer"]
    if not answer.findings:
        st.warning(
            "Insufficient verified evidence. Try a narrower question or inspect Search results."
        )
    for f in answer.findings:
        st.html(
            f'<div class="kicker">{escape(f.topic)}</div><div class="finding">{escape(f.statement)}</div>'
        )
        for s in f.sources:
            with st.expander(
                f"{s.name} · PDF p. {s.page}", icon=":material/format_quote:"
            ):
                st.html(f'<div class="quote">{escape(s.quote)}</div>')
                st.caption("Surrounding passage")
                plain(s.passage)
    if answer.missing:
        st.caption("No verified coverage for")
        plain(", ".join(answer.missing))
    if answer.rejected:
        st.caption(f"{answer.rejected} findings withheld during citation review.")
    if answer.findings:
        st.download_button(
            "Download notes",
            export(turn),
            "researchx.txt",
            key=f"notes{index}",
            icon=":material/download:",
        )


def render_history(state):
    if state.turns:
        if st.button("Clear conversation", type="tertiary"):
            state.turns = []
            st.rerun()
        for i, turn in reversed(list(enumerate(state.turns))):
            with st.container(border=True):
                st.badge(turn["mode"])
                if turn["question"]:
                    plain(turn["question"])
                st.divider()
                if "answer" in turn:
                    show_answer(turn, i)
                else:
                    for doc in turn["results"]:
                        meta = doc.metadata
                        st.html(
                            f"""<div class="kicker">{escape(meta["name"])} · PDF p. {meta["page"]}</div>"""
                        )
                        plain(doc.page_content)
                        st.divider()
