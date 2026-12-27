"""Streamlit entry point. Only model weights are shared across sessions."""

import os
from html import escape

import streamlit as st
from dotenv import load_dotenv

from researchx.assistant import TASKS, analyze
from researchx.library import Library, LibraryError, encoder

load_dotenv()
st.set_page_config(
    page_title="ResearchX · Reading room",
    page_icon=":material/local_library:",
    layout="wide",
)
state = st.session_state
state.setdefault("turns", [])
state.setdefault("batch", 0)
st.html("""
<style>
.stMainBlockContainer{max-width:1100px;padding-top:4rem}
.brand{font: bold 1.8rem Georgia;color:#154e42;letter-spacing:-1px}
.kicker{font:600 .72rem monospace;letter-spacing:.14em;color:#196c59;text-transform:uppercase}
.banner{border-radius:18px;background:radial-gradient(circle at 94% 106%,transparent 0 54px,#679c8355 55px 56px,transparent 57px 79px,#679c8366 80px 81px,transparent 82px 104px,#679c8377 105px 106px,transparent 107px 129px,#679c8388 130px 131px,transparent 132px 154px,#679c8399 155px 156px,transparent 157px),#123f36;padding:28px 32px;color:#e6f2e8;margin-bottom:10px}
.banner .kicker{color:#bcdcc2}
.headline{font:normal clamp(2rem,4vw,3rem) Georgia;letter-spacing:-.04em;color:#fff;margin:9px 0}
.finding{font:1.18rem/1.55 Georgia;margin:6px 0 10px}
.quote{border-left:3px solid #76a991;padding:8px 14px;background:#edf3ed;margin:8px 0}
</style>""")


@st.cache_resource(show_spinner=False)
def weights():
    return encoder()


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


with st.sidebar:
    st.html('<div class="brand">ResearchX</div>')
    st.caption("PERSONAL LIBRARY")
    files = st.file_uploader(
        "Add papers",
        type=["pdf"],
        accept_multiple_files=True,
        key=f"files{state.batch}",
    )
    if st.button("Index papers", type="primary", width="stretch", disabled=not files):
        for file in files:
            with st.spinner("Indexing PDF…"):
                try:
                    if "library" not in state:
                        state.library = Library(weights())
                    before = len(state.library.papers)
                    paper = state.library.add(file.name, file.getvalue())
                    if len(state.library.papers) == before:
                        st.info("Already indexed")
                    else:
                        state.turns = []
                        state.pop("scope", None)
                        st.success("Indexed")
                    plain(paper.name)
                except LibraryError as err:
                    plain(file.name)
                    st.error(str(err))
                except Exception:  # noqa: BLE001 - avoid showing raw PDF or model errors
                    plain(file.name)
                    st.error(
                        "Indexing failed. Check model download access and SQLite extension support."
                    )
    lib = state.get("library")
    papers = lib.papers if lib else {}
    st.divider()
    st.subheader(f"Library · {len(papers)}")
    for paper in papers.values():
        plain(paper.name)
        st.caption(f"{paper.pages} pages · {paper.passages} passages")
        if paper.skipped:
            st.caption("No text on PDF pages " + ", ".join(map(str, paper.skipped)))
    if papers and st.button("Clear library and history", width="stretch"):
        state.library.db.close()
        del state.library
        state.batch += 1
        state.turns = []
        state.pop("scope", None)
        st.rerun()
    st.caption(
        "Session only. Refreshing can clear your library. Search runs locally. Analysis sends excerpts, filenames and questions to Gemini."
    )

st.html("""<div class="banner"><div class="kicker">ResearchX &nbsp; / &nbsp; Reading room</div>
<div class="headline">Explore the evidence</div>
Search across papers and trace findings back to the page.</div>""")

if not os.getenv("GEMINI_API_KEY"):
    st.info(
        "Local search is available. Set GEMINI_API_KEY in .env and restart to enable analysis."
    )

mode = (
    st.segmented_control(
        "Workspace",
        ["Ask", "Search", "Summarize", "Compare", "Research gaps"],
        default="Ask",
        label_visibility="collapsed",
        width="stretch",
    )
    or "Ask"
)
if papers:
    scope = st.multiselect(
        "Papers in scope",
        list(papers),
        default=list(papers),
        format_func=lambda key: papers[key].name,
        key="scope",
    )
else:
    scope = []
hints = {
    "Ask": "How do the authors account for dataset bias?",
    "Search": "Search for a concept, method or dataset…",
    "Compare": "Optional focus, e.g. architecture and training cost",
    "Summarize": "Optional focus, e.g. experimental setup",
    "Research gaps": "Optional focus, e.g. external validity",
}
actions = {
    "Ask": "Ask Gemini",
    "Search": "Search passages",
    "Summarize": "Generate summaries",
    "Compare": "Compare papers",
    "Research gaps": "Find research gaps",
}
with st.form(f"request{mode}", clear_on_submit=False, border=True):
    question = st.text_input(
        "Question or focus",
        placeholder=hints[mode],
        max_chars=1500,
        label_visibility="collapsed",
    )
    if mode != "Search":
        st.caption(TASKS[mode])
    run = st.form_submit_button(actions[mode], type="primary", disabled=not scope)
if not papers:
    st.subheader("Start with your papers")
    for col, (title, detail) in zip(
        st.columns(3),
        [
            (
                "01   Import",
                "Add text-based PDFs in the sidebar, then select Index papers.",
            ),
            (
                "02   Investigate",
                "Ask a question or compare methods, datasets and results.",
            ),
            (
                "03   Verify",
                "Open each citation to check the exact wording and PDF page.",
            ),
        ],
        strict=True,
    ):
        with col.container(border=True):
            st.html(f'<div class="kicker">{title}</div>')
            st.write(detail)
    st.stop()

if tuple(scope) != state.get("active"):
    state.turns = []
    state.active = tuple(scope)

if run:
    try:
        stage = st.empty()
        with st.spinner("Working…", show_time=True):
            turn = {"mode": mode, "question": question.strip()}
            if mode == "Search":
                if not question.strip():
                    raise LibraryError("Enter a search term.")
                turn["results"] = lib.search([question], scope)
            else:
                history = [
                    {
                        "request": t["question"] or t["mode"],
                        "answer": [f.statement for f in t["answer"].findings][:8],
                    }
                    for t in state.turns
                    if "answer" in t
                ]
                turn["answer"] = analyze(
                    lib,
                    scope,
                    mode,
                    question,
                    history if mode == "Ask" else [],
                    progress=stage.caption,
                )
            state.turns = (state.turns + [turn])[-20:]
    except LibraryError as err:
        st.warning(str(err))
    except Exception as err:  # noqa: BLE001 - sanitize provider errors
        code = str(err).lower()
        if "timeout" in code or "deadline" in code:
            st.error("The request timed out. Retry or select fewer papers.")
        elif "429" in code or "quota" in code:
            st.error("Gemini quota reached. Check your API plan or retry later.")
        elif "api_key" in code or "403" in code:
            st.error("Gemini access denied. Check the key and model permissions.")
        else:
            st.error(
                "Request failed. Check connectivity and model settings, then retry with a shorter query."
            )

    finally:
        stage.empty()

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
