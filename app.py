"""Streamlit entry point communicating strictly with the FastAPI backend."""

import streamlit as st

from researchx.ui.client import ApiError, ResearchXClient
from researchx.ui.results import render_history
from researchx.ui.sidebar import sidebar

st.set_page_config(
    page_title="ResearchX · Reading room",
    page_icon=":material/local_library:",
    layout="wide",
)
state = st.session_state
state.setdefault("turns", [])
state.setdefault("batch", 0)
state.setdefault("papers", {})
state.setdefault("active", frozenset())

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


def _get_client() -> ResearchXClient:
    if "api_client" not in state:
        state.api_client = ResearchXClient()
    return state.api_client


def _reset_session(client: ResearchXClient) -> None:
    created = client.create_session()
    state.session_id = created["session_id"]
    state.papers = {}
    state.turns = []
    state.active = frozenset()
    state.pop("scope", None)
    state.session_notice = "Your backend session expired. Started a fresh session."


def _ensure_ready(client: ResearchXClient) -> tuple[dict, str]:
    config = state.get("api_config")
    if config is None:
        config = client.get_config()
        state.api_config = config
    if "session_id" not in state:
        created = client.create_session()
        state.session_id = created["session_id"]
    return config, state.session_id


client = _get_client()
try:
    config, session_id = _ensure_ready(client)
except ApiError as err:
    st.html("""<div class="banner"><div class="kicker">ResearchX &nbsp; / &nbsp; Reading room</div>
<div class="headline">Explore the evidence</div>
Search across papers and trace findings back to the page.</div>""")
    st.error(err.message)
    st.stop()


def _on_session_expired() -> None:
    try:
        _reset_session(client)
    except ApiError as err:
        st.error(err.message)


papers = sidebar(state, client, session_id, on_session_expired=_on_session_expired)
session_id = state.session_id

st.html("""<div class="banner"><div class="kicker">ResearchX &nbsp; / &nbsp; Reading room</div>
<div class="headline">Explore the evidence</div>
Search across papers and trace findings back to the page.</div>""")

if notice := state.pop("session_notice", None):
    st.warning(notice)

if not config["gemini_configured"]:
    st.info(
        "Local search is available. Set GEMINI_API_KEY in .env and restart the backend to enable analysis."
    )

mode = (
    st.segmented_control(
        "Workspace",
        config["modes"],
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
        format_func=lambda key: papers[key]["name"],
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


def _scope_issue(selected_mode: str, selected_scope: list[str]) -> str | None:
    if not selected_scope:
        return None
    if selected_mode == "Compare" and len(selected_scope) < 2:
        return "Select at least two papers to compare."
    if (
        selected_mode != "Search"
        and len(selected_scope) > config["max_analysis_papers"]
    ):
        return "Select at most eight papers for analysis. Search supports all indexed papers."
    return None


scope_issue = _scope_issue(mode, scope)
if scope_issue:
    st.warning(scope_issue)

with st.form(f"request{mode}", clear_on_submit=False, border=True):
    question = st.text_input(
        "Question or focus",
        placeholder=hints[mode],
        max_chars=config["max_question_chars"],
        label_visibility="collapsed",
    )
    if mode != "Search":
        st.caption(config["analysis_tasks"][mode])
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
    run = st.form_submit_button(
        actions[mode], type="primary", disabled=not scope or bool(scope_issue)
    )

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

if frozenset(scope) != state.get("active"):
    try:
        updated = client.set_scope(session_id, scope)
    except ApiError as err:
        if err.code == "SESSION_NOT_FOUND":
            _on_session_expired()
            st.rerun()
        st.error(err.message)
    else:
        state.active = frozenset(updated["selected_scope"])
        if updated["turns_cleared"]:
            state.turns = []

if run:
    try:
        with st.spinner("Working…", show_time=True):
            query_text = question.strip()
            if mode == "Search":
                if not query_text:
                    st.warning("Enter a search term.")
                else:
                    resp = client.search(
                        session_id, query_text, scope, ranking=ranking, limit=10
                    )
                    if resp.get("warning"):
                        st.warning(resp["warning"])
                    if resp.get("persisted", True):
                        state.turns = (state.turns + [resp["turn"]])[
                            -config["max_turns_per_session"] :
                        ]
            else:
                resp = client.analyze(session_id, mode, query_text, scope)
                if resp.get("persisted", True):
                    state.turns = (state.turns + [resp["turn"]])[
                        -config["max_turns_per_session"] :
                    ]
    except ApiError as err:
        if err.code == "SESSION_NOT_FOUND":
            _on_session_expired()
            st.rerun()
        elif err.status_code in (400, 422):
            st.warning(err.message)
        else:
            st.error(err.message)


def _clear_turns() -> None:
    try:
        client.clear_turns(session_id)
    except ApiError as err:
        if err.code == "SESSION_NOT_FOUND":
            _on_session_expired()


render_history(state, on_clear=_clear_turns)
