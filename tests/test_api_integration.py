"""Integration tests comparing FastAPI retrieval parity with the direct library."""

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
        session = tc.post("/api/v1/sessions")
        session.raise_for_status()
        sid = session.json()["session_id"]
        prefix = f"/api/v1/sessions/{sid}"
        headers = {"X-Session-Id": sid}
        upload = tc.post(
            f"{prefix}/papers",
            headers=headers,
            files=[
                ("files", (name, data, "application/pdf")) for name, data in docs_in
            ],
        )
        upload.raise_for_status()
        pids_api = [p["id"] for p in upload.json()["papers"]]
        assert pids_api == pids_direct

        for ranking, scope, expected in [
            ("Hybrid only", pids_api, direct_hybrid),
            ("MiniLM-L6", pids_api, direct_l6),
            ("MiniLM-L12", pids_api[:1], direct_l12),
        ]:
            response = tc.post(
                f"{prefix}/search",
                headers=headers,
                json={
                    "query": query,
                    "paper_ids": scope,
                    "ranking": ranking,
                    "limit": 10,
                },
            )
            response.raise_for_status()
            results = response.json()["turn"]["results"]
            assert [(r["name"], r["page"], r["text"]) for r in results] == expected
