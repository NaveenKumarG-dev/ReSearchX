import streamlit as st

from researchx.library import Library, LibraryError, encoder

from .results import plain


@st.cache_resource(show_spinner=False)
def weights():
    return encoder()


def sidebar(state):
    with st.sidebar:
        st.html('<div class="brand">ResearchX</div>')
        st.caption("PERSONAL LIBRARY")
        files = st.file_uploader(
            "Add papers",
            type=["pdf"],
            accept_multiple_files=True,
            key=f"files{state.batch}",
        )
        if st.button(
            "Index papers", type="primary", width="stretch", disabled=not files
        ):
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
            state.library.close()
            del state.library
            state.batch += 1
            state.turns = []
            state.pop("scope", None)
            st.rerun()
        st.caption(
            "Session only. Refreshing can clear your library. Search runs locally. Analysis sends excerpts, filenames and questions to Gemini."
        )

    return lib, papers
