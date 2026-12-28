"""Streamlit entry point. Only model weights are shared across sessions."""

import os

import streamlit as st
from dotenv import load_dotenv

from researchx.assistant import TASKS, analyze
from researchx.library import LibraryError
from researchx.neural import (
    DEPTH,
    L6,
    L12,
    cross_model,
    rerank,
    search_order,
    z_fusion_order,
)
from researchx.ui.results import render_history
from researchx.ui.sidebar import sidebar

load_dotenv()


@st.cache_resource(show_spinner=False)
def ranking_model(name):
    return cross_model(name)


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


lib, papers = sidebar(state)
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
    if len(scope) > 1 and mode in ("Ask", "Search"):
        st.caption(
            "For a question about one study, select just that paper above. Use Compare to examine all selected studies together."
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
    else:
        options = ["MiniLM-L6", "Hybrid only"]
        if len(scope) == 1:
            options.insert(1, "MiniLM-L12")
        ranking = st.radio(
            "Passage ranking",
            options,
            horizontal=True,
            help="MiniLM downloads a local model on first use. L6 scores 16 candidates. L12 scores 32 and is available for a single paper. Hybrid skips neural reranking.",
        )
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
                deep = ranking == "MiniLM-L12"
                depth = 32 if deep else DEPTH
                candidates = lib.search([question], scope, limit=depth)
                if ranking != "Hybrid only" and len(candidates) > 1:
                    stage.caption("Reranking passages locally…")
                    try:
                        candidates = rerank(
                            ranking_model(L12 if deep else L6),
                            question,
                            candidates,
                            ordering=z_fusion_order if deep else search_order,
                            depth=depth,
                        )
                    except Exception:  # noqa: BLE001 - optional model, preserve hybrid results
                        st.warning(
                            "MiniLM unavailable. Showing hybrid results. Check the model download or disable reranking."
                        )
                turn["results"] = candidates[:10]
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

render_history(state)
