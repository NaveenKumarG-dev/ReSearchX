"""Integration tests comparing FastAPI backend retrieval parity and Streamlit client flow."""

import httpx
import pytest
from fastapi.testclient import TestClient
from test_api import FakeLLM
from test_library import pdf

from researchx.api import Settings, create_app
from researchx.api.models import ModelRegistry
from researchx.embeddings import encoder
from researchx.library import Library
from researchx.neural import (
    DEPTH,
    L6,
    L12,
    cross_model,
    rerank,
    search_order,
    z_fusion_order,
)
from researchx.ui.client import ResearchXClient


@pytest.mark.integration
def test_api_retrieval_parity_with_direct_library():
    emb = encoder()
    ranker_l6 = cross_model(L6)
    ranker_l12 = cross_model(L12)
    docs_in = [
        (
            "Atlas.pdf",
            pdf("Atlas uses a CNN encoder on Orion17.", "Atlas achieved 83% accuracy."),
        ),
        (
            "Beacon.pdf",
            pdf(
                "Beacon uses a transformer encoder on Orion17.",
                "Beacon achieved 89% accuracy.",
            ),
        ),
    ]
    query = "Which accuracy did Atlas achieve?"

    # Direct domain pipeline baseline
    lib = Library(emb)
    try:
        papers_direct = [lib.add(name, data) for name, data in docs_in]
        pids_direct = [p.id for p in papers_direct]
        direct_hybrid = [
            (d.metadata["name"], d.metadata["page"], d.page_content)
            for d in lib.search([query], pids_direct, limit=10)
        ]
        cand_l6 = lib.search([query], pids_direct, limit=DEPTH)
        direct_l6 = [
            (d.metadata["name"], d.metadata["page"], d.page_content)
            for d in rerank(
                ranker_l6, query, cand_l6, ordering=search_order, depth=DEPTH
            )[:10]
        ]
        cand_l12 = lib.search([query], [pids_direct[0]], limit=32)
        direct_l12 = [
            (d.metadata["name"], d.metadata["page"], d.page_content)
            for d in rerank(
                ranker_l12, query, cand_l12, ordering=z_fusion_order, depth=32
            )[:10]
        ]
    finally:
        lib.close()

    # FastAPI backend using same models
    app = create_app(
        settings=Settings(load_dotenv_on_start=False),
        models=ModelRegistry(
            embed_factory=lambda: emb,
            rank_factory=lambda name: ranker_l12 if name == L12 else ranker_l6,
        ),
        llm_factory=lambda: FakeLLM(),
    )
    with TestClient(app) as tc:
        api = ResearchXClient(client=tc)
        sid = api.create_session()["session_id"]
        up = api.upload_papers(sid, docs_in)
        pids_api = [p["id"] for p in up["papers"]]
        assert pids_api == pids_direct

        api_hybrid = [
            (r["name"], r["page"], r["text"])
            for r in api.search(sid, query, pids_api, ranking="Hybrid only")["turn"][
                "results"
            ]
        ]
        api_l6 = [
            (r["name"], r["page"], r["text"])
            for r in api.search(sid, query, pids_api, ranking="MiniLM-L6")["turn"][
                "results"
            ]
        ]
        api_l12 = [
            (r["name"], r["page"], r["text"])
            for r in api.search(sid, query, [pids_api[0]], ranking="MiniLM-L12")[
                "turn"
            ]["results"]
        ]

        assert api_hybrid == direct_hybrid
        assert api_l6 == direct_l6
        assert api_l12 == direct_l12


def test_client_handles_unavailable_backend():
    def down(_req: httpx.Request):
        raise httpx.ConnectError("connection refused")

    hc = httpx.Client(
        base_url="http://127.0.0.1:9", transport=httpx.MockTransport(down)
    )
    api = ResearchXClient(client=hc)
    try:
        from researchx.ui.client import ApiError

        with pytest.raises(ApiError) as exc_info:
            api.health()
        assert exc_info.value.code == "BACKEND_UNAVAILABLE"
    finally:
        hc.close()


def test_frontend_has_no_direct_backend_imports():
    import ast
    from pathlib import Path

    root = Path(__file__).resolve().parent.parent
    ui_files = [
        root / "app.py",
        root / "researchx" / "ui" / "sidebar.py",
        root / "researchx" / "ui" / "results.py",
        root / "researchx" / "ui" / "client.py",
    ]
    forbidden_prefixes = (
        "researchx.library",
        "researchx.assistant",
        "researchx.embeddings",
        "researchx.neural",
        "researchx.pdf",
        "researchx.chunking",
        "researchx.storage",
        "researchx.lexical",
        "researchx.retrieval",
        "researchx.reranking",
        "researchx.generation",
        "researchx.planning",
        "researchx.verification",
        "researchx.api",
        "dotenv",
    )
    for path in ui_files:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module:
                assert not node.module.startswith(forbidden_prefixes), (
                    f"{path.name} imports forbidden backend module {node.module}"
                )
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith(forbidden_prefixes), (
                        f"{path.name} imports forbidden backend module {alias.name}"
                    )
