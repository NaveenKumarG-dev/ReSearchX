"""Contract, upload, error, concurrency, OpenAPI, and session-isolation tests for FastAPI."""

from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta

import pytest
from fastapi.testclient import TestClient
from langchain_core.runnables import RunnableLambda
from test_library import Model, pdf

from researchx.api import Settings, create_app
from researchx.api.models import ModelRegistry
from researchx.schemas import Claim, Draft, Plan, Review


class FakeRanker:
    def __init__(self, fail: bool = False):
        self.fail = fail

    def rerank(self, query, texts, batch_size=8):
        if self.fail:
            raise RuntimeError("reranker unavailable")
        terms = set(query.lower().split())
        return [float(sum(t in text.lower() for t in terms)) for text in texts]


class FakeLLM:
    def __init__(self, error: Exception | None = None, quote: str | None = None):
        self.error = error
        self.quote = quote

    def with_structured_output(self, schema, **kwargs):
        def respond(_payload):
            if self.error is not None:
                raise self.error
            if schema == Plan:
                return Plan(standalone="accuracy", searches=[])
            if schema == Review:
                return Review(supported_indices=[1])
            q = self.quote or "Atlas achieved 83% accuracy."
            return Draft(
                claims=[
                    Claim(
                        topic="Metric",
                        statement="Atlas achieved 83% accuracy.",
                        evidence=[{"source": 1, "quote": q}],
                    )
                ]
            )

        return RunnableLambda(respond)


def make_app(
    *,
    settings: Settings | None = None,
    rank_fail: bool = False,
    llm_factory=None,
):
    cfg = settings or Settings(load_dotenv_on_start=False)
    models = ModelRegistry(
        embed_factory=lambda: Model(),
        rank_factory=lambda _name: FakeRanker(fail=rank_fail),
    )
    return create_app(
        settings=cfg,
        models=models,
        llm_factory=llm_factory or (lambda: FakeLLM()),
    )


def test_health_ready_config_and_no_secrets(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "SUPER-SECRET-TOKEN-12345")
    monkeypatch.setenv("GEMINI_MODEL", "  ")
    app = make_app(settings=Settings.from_env())
    with TestClient(app) as client:
        h = client.get("/healthz")
        assert h.status_code == 200
        assert h.json() == {"status": "ok"}
        assert "X-Request-ID" in h.headers

        r = client.get("/readyz")
        assert r.status_code == 200
        body = r.json()
        assert body["status"] == "ready"
        assert body["gemini_configured"] is True
        assert "SUPER-SECRET-TOKEN-12345" not in r.text

        c = client.get("/api/v1/config")
        assert c.status_code == 200
        cfg = c.json()
        assert cfg["gemini_configured"] is True
        assert cfg["gemini_model"] == "gemini-3.1-flash-lite"
        assert cfg["max_upload_bytes"] == 30 * 1024 * 1024
        assert "SUPER-SECRET-TOKEN-12345" not in c.text


def test_upload_batch_limit_applies_before_multipart_parsing():
    app = make_app(
        settings=Settings(load_dotenv_on_start=False, max_upload_request_bytes=2048)
    )
    with TestClient(app) as client:
        sid = client.post("/api/v1/sessions").json()["session_id"]
        # More than the request limit, including when the body is delivered in chunks.
        response = client.post(
            f"/api/v1/sessions/{sid}/papers",
            content=iter([b"x" * 1024, b"y" * 1025]),
            headers={"Content-Type": "multipart/form-data; boundary=test"},
        )
        assert response.status_code == 413
        assert response.json()["error"]["code"] == "UPLOAD_BATCH_TOO_LARGE"
        assert client.get(f"/api/v1/sessions/{sid}/papers").json()["papers"] == []


def test_cross_site_browser_writes_are_rejected():
    app = make_app()
    with TestClient(app) as client:
        for origin in (
            "https://attacker.example",
            "null",
            "http://localhost.attacker.example",
        ):
            response = client.post("/api/v1/sessions", headers={"Origin": origin})
            assert response.status_code == 403
            assert response.json()["error"]["code"] == "UNTRUSTED_ORIGIN"
        assert client.get("/readyz").json()["active_sessions"] == 0
        assert (
            client.post(
                "/api/v1/sessions", headers={"Origin": "http://127.0.0.1:5173"}
            ).status_code
            == 201
        )
        assert client.post("/api/v1/sessions").status_code == 201

    configured = make_app(
        settings=Settings(
            load_dotenv_on_start=False, allowed_origins=("https://trusted.example",)
        )
    )
    with TestClient(configured) as client:
        assert (
            client.post(
                "/api/v1/sessions", headers={"Origin": "https://trusted.example"}
            ).status_code
            == 201
        )


def test_launcher_rejects_network_binding(monkeypatch):
    from researchx.api.__main__ import main

    monkeypatch.setenv("RESEARCHX_API_HOST", "0.0.0.0")
    with pytest.raises(ValueError, match="loopback"):
        main()


def test_openapi_schema_contract():
    app = make_app()
    spec = app.openapi()
    assert spec["info"]["title"] == "ReSearchX API"
    expected_paths = {
        "/healthz",
        "/readyz",
        "/api/v1/config",
        "/api/v1/sessions",
        "/api/v1/sessions/{session_id}",
        "/api/v1/sessions/{session_id}/papers",
        "/api/v1/sessions/{session_id}/scope",
        "/api/v1/sessions/{session_id}/turns",
        "/api/v1/sessions/{session_id}/search",
        "/api/v1/sessions/{session_id}/analyze",
    }
    assert expected_paths <= set(spec["paths"].keys())
    assert "ErrorResponse" in spec["components"]["schemas"]
    assert "SearchRequest" in spec["components"]["schemas"]
    assert "AnalyzeRequest" in spec["components"]["schemas"]


def test_session_lifecycle_validation_and_isolation():
    app = make_app()
    with TestClient(app) as client:
        # Invalid UUID rejected cleanly
        bad = client.get("/api/v1/sessions/not-a-uuid")
        assert bad.status_code == 400
        assert bad.json()["error"]["code"] == "INVALID_SESSION_ID"

        # Unknown UUID returns 404
        missing = client.get("/api/v1/sessions/00000000-0000-4000-8000-000000000001")
        assert missing.status_code == 404
        assert missing.json()["error"]["code"] == "SESSION_NOT_FOUND"

        s1 = client.post("/api/v1/sessions").json()["session_id"]
        s2 = client.post("/api/v1/sessions").json()["session_id"]
        assert s1 != s2

        # Mismatched header vs path rejected
        mismatch = client.get(
            f"/api/v1/sessions/{s1}/papers", headers={"X-Session-Id": s2}
        )
        assert mismatch.status_code == 400
        assert mismatch.json()["error"]["code"] == "SESSION_MISMATCH"

        # Upload Atlas into s1 only
        up = client.post(
            f"/api/v1/sessions/{s1}/papers",
            files=[
                (
                    "files",
                    (
                        "Atlas.pdf",
                        pdf("Atlas achieved 83% accuracy."),
                        "application/pdf",
                    ),
                )
            ],
        )
        assert up.status_code == 200
        atlas_id = up.json()["papers"][0]["id"]

        # s2 cannot see s1's papers or scope them
        assert client.get(f"/api/v1/sessions/{s2}/papers").json()["papers"] == []
        cross_scope = client.put(
            f"/api/v1/sessions/{s2}/scope", json={"paper_ids": [atlas_id]}
        )
        assert cross_scope.status_code == 400
        assert cross_scope.json()["error"]["code"] == "UNKNOWN_PAPER"

        cross_search = client.post(
            f"/api/v1/sessions/{s2}/search",
            json={"query": "Atlas", "paper_ids": [atlas_id]},
        )
        assert cross_search.status_code == 400

        # Deleting s1 leaves s2 valid
        assert client.delete(f"/api/v1/sessions/{s1}").status_code == 204
        assert client.get(f"/api/v1/sessions/{s1}").status_code == 404
        assert client.get(f"/api/v1/sessions/{s2}").status_code == 200


def test_session_ttl_and_max_cap():
    cfg = Settings(load_dotenv_on_start=False, session_ttl_seconds=60, max_sessions=2)
    app = make_app(settings=cfg)
    with TestClient(app) as client:
        s1 = client.post("/api/v1/sessions").json()["session_id"]
        s2 = client.post("/api/v1/sessions").json()["session_id"]
        s3 = client.post("/api/v1/sessions").json()["session_id"]
        # Oldest (s1) evicted by max_sessions=2
        assert client.get(f"/api/v1/sessions/{s1}").status_code == 404
        assert client.get(f"/api/v1/sessions/{s2}").status_code == 200
        assert client.get(f"/api/v1/sessions/{s3}").status_code == 200

        # Expire s2 via last_accessed
        app.state.sessions._sessions[s2].last_accessed = datetime.now(UTC) - timedelta(
            seconds=120
        )
        assert client.get(f"/api/v1/sessions/{s2}").status_code == 404
        assert app.state.sessions.count() == 1


def test_upload_constraints_duplicates_and_partial_errors():
    cfg = Settings(load_dotenv_on_start=False, max_upload_bytes=1024 * 1024)
    app = make_app(settings=cfg)
    with TestClient(app) as client:
        sid = client.post("/api/v1/sessions").json()["session_id"]
        good_bytes = pdf("Valid paper text about neural networks.")
        bad_bytes = b"not a pdf at all"
        empty_page = pdf("")

        # Partial batch: good + corrupt + blank
        up = client.post(
            f"/api/v1/sessions/{sid}/papers",
            files=[
                ("files", ("Good.pdf", good_bytes, "application/pdf")),
                ("files", ("Bad.pdf", bad_bytes, "application/pdf")),
                ("files", ("Blank.pdf", empty_page, "application/pdf")),
            ],
        )
        assert up.status_code == 200
        data = up.json()
        assert data["had_error"] is True
        statuses = [r["status"] for r in data["results"]]
        assert statuses == ["indexed", "error", "error"]
        assert len(data["papers"]) == 1

        # Re-upload exact duplicate bytes -> duplicate
        dup = client.post(
            f"/api/v1/sessions/{sid}/papers",
            files=[("files", ("GoodCopy.pdf", good_bytes, "application/pdf"))],
        )
        assert dup.status_code == 200
        assert dup.json()["results"][0]["status"] == "duplicate"
        assert len(dup.json()["papers"]) == 1

        # Oversized upload rejected with 413 during streaming read
        oversize = b"%PDF-1.4\n" + b"0" * (cfg.max_upload_bytes + 1)
        big = client.post(
            f"/api/v1/sessions/{sid}/papers",
            files=[("files", ("Huge.pdf", oversize, "application/pdf"))],
        )
        assert big.status_code == 413
        assert big.json()["error"]["code"] == "UPLOAD_TOO_LARGE"


def test_search_scope_rerank_fallback_and_validation():
    app = make_app(rank_fail=True)
    with TestClient(app) as client:
        sid = client.post("/api/v1/sessions").json()["session_id"]
        up = client.post(
            f"/api/v1/sessions/{sid}/papers",
            files=[
                (
                    "files",
                    (
                        "Atlas.pdf",
                        pdf("Atlas achieved 83% accuracy.", "Only one city studied."),
                        "application/pdf",
                    ),
                ),
                (
                    "files",
                    (
                        "Beacon.pdf",
                        pdf("Beacon used a transformer on Orion17."),
                        "application/pdf",
                    ),
                ),
            ],
        )
        pids = [p["id"] for p in up.json()["papers"]]

        # Empty query rejected
        empty = client.post(
            f"/api/v1/sessions/{sid}/search", json={"query": "   ", "paper_ids": pids}
        )
        assert empty.status_code == 400
        assert empty.json()["error"]["code"] == "EMPTY_QUERY"

        # Extra unknown field rejected by strict schema
        extra = client.post(
            f"/api/v1/sessions/{sid}/search",
            json={"query": "accuracy", "unexpected": True},
        )
        assert extra.status_code == 422

        # MiniLM-L12 with 2 papers rejected
        l12_multi = client.post(
            f"/api/v1/sessions/{sid}/search",
            json={"query": "accuracy", "paper_ids": pids, "ranking": "MiniLM-L12"},
        )
        assert l12_multi.status_code == 400
        assert l12_multi.json()["error"]["code"] == "INVALID_RANKING_SCOPE"

        # Reranker failure falls back cleanly with warning
        fb = client.post(
            f"/api/v1/sessions/{sid}/search",
            json={"query": "accuracy", "paper_ids": pids, "ranking": "MiniLM-L6"},
        )
        assert fb.status_code == 200
        assert "MiniLM unavailable" in (fb.json()["warning"] or "")
        assert fb.json()["turn"]["results"][0]["name"] == "Atlas.pdf"

        # Reordering scope preserves turns; changing set clears turns
        same_set = client.put(
            f"/api/v1/sessions/{sid}/scope", json={"paper_ids": [pids[1], pids[0]]}
        )
        assert same_set.status_code == 200
        assert same_set.json()["turns_cleared"] is False
        assert len(client.get(f"/api/v1/sessions/{sid}/turns").json()["turns"]) == 1

        new_set = client.put(
            f"/api/v1/sessions/{sid}/scope", json={"paper_ids": [pids[0]]}
        )
        assert new_set.json()["turns_cleared"] is True
        assert client.get(f"/api/v1/sessions/{sid}/turns").json()["turns"] == []


@pytest.mark.parametrize(
    ("exc", "expected_status", "expected_code", "must_not_contain"),
    [
        (
            RuntimeError("401 UNAUTHENTICATED api_key SECRET_XYZ"),
            502,
            "PROVIDER_AUTH_ERROR",
            "SECRET_XYZ",
        ),
        (
            RuntimeError("429 RESOURCE_EXHAUSTED quota exceeded"),
            429,
            "PROVIDER_RATE_LIMIT",
            "RESOURCE_EXHAUSTED",
        ),
        (
            RuntimeError("404 NOT_FOUND secret-model-id"),
            502,
            "PROVIDER_MODEL_NOT_FOUND",
            "secret-model-id",
        ),
        (
            TimeoutError("deadline exceeded"),
            504,
            "PROVIDER_TIMEOUT",
            "deadline",
        ),
        (
            ConnectionError("socket reset"),
            502,
            "PROVIDER_ERROR",
            "socket reset",
        ),
    ],
)
def test_analyze_provider_errors_sanitized(
    exc, expected_status, expected_code, must_not_contain
):
    app = make_app(llm_factory=lambda: FakeLLM(error=exc))
    with TestClient(app) as client:
        sid = client.post("/api/v1/sessions").json()["session_id"]
        up = client.post(
            f"/api/v1/sessions/{sid}/papers",
            files=[
                (
                    "files",
                    (
                        "Atlas.pdf",
                        pdf("Atlas achieved 83% accuracy."),
                        "application/pdf",
                    ),
                )
            ],
        )
        pid = up.json()["papers"][0]["id"]
        res = client.post(
            f"/api/v1/sessions/{sid}/analyze",
            json={"mode": "Ask", "question": "What accuracy?", "paper_ids": [pid]},
        )
        assert res.status_code == expected_status
        assert res.json()["error"]["code"] == expected_code
        assert must_not_contain not in res.text


def test_analyze_success_and_mode_guards():
    app = make_app()
    with TestClient(app) as client:
        sid = client.post("/api/v1/sessions").json()["session_id"]
        up = client.post(
            f"/api/v1/sessions/{sid}/papers",
            files=[
                (
                    "files",
                    (
                        "Atlas.pdf",
                        pdf("Atlas achieved 83% accuracy."),
                        "application/pdf",
                    ),
                )
            ],
        )
        pid = up.json()["papers"][0]["id"]

        # Compare requires >= 2 papers
        bad_cmp = client.post(
            f"/api/v1/sessions/{sid}/analyze",
            json={"mode": "Compare", "question": "", "paper_ids": [pid]},
        )
        assert bad_cmp.status_code == 400
        assert bad_cmp.json()["error"]["code"] == "INVALID_SCOPE"

        # Valid Ask returns verified citation
        ok = client.post(
            f"/api/v1/sessions/{sid}/analyze",
            json={"mode": "Ask", "question": "What accuracy?", "paper_ids": [pid]},
        )
        assert ok.status_code == 200
        ans = ok.json()["turn"]["answer"]
        assert len(ans["findings"]) == 1
        assert ans["findings"][0]["sources"][0]["name"] == "Atlas.pdf"
        assert ans["findings"][0]["sources"][0]["page"] == 1
        assert ans["rejected"] == 0

        # Clear turns & clear papers
        assert client.delete(f"/api/v1/sessions/{sid}/turns").status_code == 204
        assert client.get(f"/api/v1/sessions/{sid}/turns").json()["turns"] == []
        assert client.delete(f"/api/v1/sessions/{sid}/papers").status_code == 204
        assert client.get(f"/api/v1/sessions/{sid}/papers").json()["papers"] == []


def test_concurrent_sessions_and_requests():
    app = make_app()
    with TestClient(app) as client:

        def run_session(i: int):
            sid = client.post("/api/v1/sessions").json()["session_id"]
            token = f"UNIQUE_TOKEN_{i}"
            up = client.post(
                f"/api/v1/sessions/{sid}/papers",
                files=[
                    (
                        "files",
                        (
                            f"Paper_{i}.pdf",
                            pdf(f"Paper {i} reports {token} at 8{i % 10}% accuracy."),
                            "application/pdf",
                        ),
                    )
                ],
            )
            assert up.status_code == 200
            pid = up.json()["papers"][0]["id"]
            srch = client.post(
                f"/api/v1/sessions/{sid}/search",
                json={"query": token, "paper_ids": [pid], "ranking": "Hybrid only"},
            )
            assert srch.status_code == 200
            hits = srch.json()["turn"]["results"]
            assert hits and token in hits[0]["text"]
            assert hits[0]["name"] == f"Paper_{i}.pdf"
            assert client.get("/healthz").status_code == 200
            return sid

        with ThreadPoolExecutor(max_workers=6) as pool:
            sids = list(pool.map(run_session, range(8)))
        assert len(set(sids)) == 8
        assert client.get("/readyz").json()["active_sessions"] == 8

        # Clean one session shouldn't affect others
        assert client.delete(f"/api/v1/sessions/{sids[0]}").status_code == 204
        assert client.get("/readyz").json()["active_sessions"] == 7


def test_event_loop_responsive_while_session_lock_held_and_evicted():
    import asyncio
    import threading
    import time

    import httpx

    cfg = Settings(load_dotenv_on_start=False, session_ttl_seconds=60, max_sessions=2)
    app = make_app(settings=cfg)

    async def scenario():
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(
            transport=transport, base_url="http://testserver"
        ) as ac:
            s1 = (await ac.post("/api/v1/sessions")).json()["session_id"]
            s2 = (await ac.post("/api/v1/sessions")).json()["session_id"]
            # Populate s1 with a real Library so eviction exercises library close path
            up = await ac.post(
                f"/api/v1/sessions/{s1}/papers",
                files=[
                    (
                        "files",
                        ("Held.pdf", pdf("Held session text."), "application/pdf"),
                    )
                ],
            )
            assert up.status_code == 200
            # Keep s1 as oldest accessed
            app.state.sessions._sessions[s1].last_accessed = datetime.now(
                UTC
            ) - timedelta(seconds=30)
            app.state.sessions._sessions[s2].last_accessed = datetime.now(UTC)

            sess1 = app.state.sessions._sessions[s1]
            # Wrap lib.close to verify deferred close happens once after release
            closed_count = {"n": 0}
            orig_close = sess1.library.close

            def tracked_close():
                closed_count["n"] += 1
                return orig_close()

            sess1.library.close = tracked_close

            locked = threading.Event()
            release = threading.Event()

            def hold_session_lock():
                with sess1.operation(), sess1.lock:
                    locked.set()
                    release.wait(timeout=5)

            holder = threading.Thread(target=hold_session_lock)
            holder.start()
            assert locked.wait(timeout=2)

            try:
                t0 = time.perf_counter()
                h = await asyncio.wait_for(ac.get("/healthz"), timeout=1.0)
                r = await asyncio.wait_for(ac.get("/readyz"), timeout=1.0)
                s2_state = await asyncio.wait_for(
                    ac.get(f"/api/v1/sessions/{s2}"), timeout=1.0
                )
                # Trigger max_sessions eviction of s1 while s1.lock is still held!
                s3_resp = await asyncio.wait_for(
                    ac.post("/api/v1/sessions"), timeout=1.0
                )
                # Also exercise TTL eviction on s2 while s1's worker holds s1.lock
                app.state.sessions._sessions[s2].last_accessed = datetime.now(
                    UTC
                ) - timedelta(seconds=120)
                r2 = await asyncio.wait_for(ac.get("/readyz"), timeout=1.0)
                elapsed = time.perf_counter() - t0

                assert h.status_code == 200
                assert r.status_code == 200
                assert s2_state.status_code == 200
                assert s3_resp.status_code == 201
                assert r2.status_code == 200
                assert r2.json()["active_sessions"] == 1
                assert elapsed < 1.0
                # Deferred close has not run yet while holder is inside operation()
                assert closed_count["n"] == 0
                assert sess1.closed is True
            finally:
                release.set()
                holder.join(timeout=2)

            # Deferred close executes exactly once when worker exits operation()
            assert closed_count["n"] == 1
            assert (await ac.get(f"/api/v1/sessions/{s1}")).status_code == 404

    asyncio.run(scenario())


def test_create_app_loads_dotenv_before_settings_without_overriding(
    tmp_path, monkeypatch
):
    from dotenv import load_dotenv as real_load_dotenv

    from researchx.api import app as api_app

    env_file = tmp_path / ".env"
    env_file.write_text(
        "GEMINI_MODEL=dotenv-test-model\n"
        "RESEARCHX_MAX_SESSIONS=11\n"
        "RESEARCHX_SESSION_TTL_SECONDS=900\n"
        "GEMINI_API_KEY=dotenv-synthetic-key\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(
        api_app,
        "load_dotenv",
        lambda: real_load_dotenv(dotenv_path=env_file, override=False),
    )
    for var in (
        "GEMINI_MODEL",
        "RESEARCHX_MAX_SESSIONS",
        "RESEARCHX_SESSION_TTL_SECONDS",
        "GEMINI_API_KEY",
    ):
        monkeypatch.delenv(var, raising=False)

    # Case A: settings=None loads .env BEFORE Settings.from_env()
    app_a = create_app()
    assert app_a.state.settings.gemini_model == "dotenv-test-model"
    assert app_a.state.settings.max_sessions == 11
    assert app_a.state.settings.session_ttl_seconds == 900
    assert app_a.state.settings.gemini_configured is True
    with TestClient(app_a) as c:
        cfg_resp = c.get("/api/v1/config")
        assert cfg_resp.status_code == 200
        assert cfg_resp.json()["gemini_model"] == "dotenv-test-model"
        assert "dotenv-synthetic-key" not in cfg_resp.text

    # Case B: existing process env overrides .env
    monkeypatch.setenv("GEMINI_MODEL", "env-wins-model")
    app_b = create_app()
    assert app_b.state.settings.gemini_model == "env-wins-model"
    assert app_b.state.settings.max_sessions == 11

    # Case C: explicit Settings wins over .env and respects load_dotenv_on_start=False
    monkeypatch.delenv("GEMINI_MODEL", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    explicit = Settings(
        gemini_model="explicit-model", max_sessions=5, load_dotenv_on_start=False
    )
    app_c = create_app(settings=explicit)
    assert app_c.state.settings.gemini_model == "explicit-model"
    assert app_c.state.settings.max_sessions == 5
    assert app_c.state.settings.gemini_configured is False


def test_analyze_survives_concurrent_clear_and_replacement_without_use_after_close():
    import asyncio
    import threading
    import time

    import httpx

    entered_plan = threading.Event()
    release_plan = threading.Event()

    class BlockingPlanLLM(FakeLLM):
        def with_structured_output(self, schema, **kwargs):
            def respond(payload):
                if schema == Plan:
                    entered_plan.set()
                    release_plan.wait(timeout=5)
                    return Plan(standalone="accuracy", searches=[])
                return (
                    super(BlockingPlanLLM, self)
                    .with_structured_output(schema, **kwargs)
                    .invoke(payload)
                )

            return RunnableLambda(respond)

    app = make_app(llm_factory=lambda: BlockingPlanLLM())

    async def scenario():
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(
            transport=transport, base_url="http://testserver"
        ) as ac:
            s1 = (await ac.post("/api/v1/sessions")).json()["session_id"]
            s2 = (await ac.post("/api/v1/sessions")).json()["session_id"]
            up1 = await ac.post(
                f"/api/v1/sessions/{s1}/papers",
                files=[
                    (
                        "files",
                        (
                            "Atlas.pdf",
                            pdf("Atlas achieved 83% accuracy."),
                            "application/pdf",
                        ),
                    )
                ],
            )
            up2 = await ac.post(
                f"/api/v1/sessions/{s2}/papers",
                files=[
                    (
                        "files",
                        ("Other.pdf", pdf("Other paper text."), "application/pdf"),
                    )
                ],
            )
            assert up1.status_code == 200 and up2.status_code == 200
            atlas_id = up1.json()["papers"][0]["id"]

            # Track close calls on s1's original Library instance.
            old_lib = app.state.sessions._sessions[s1].library
            assert old_lib is not None
            closed_count = {"n": 0}
            orig_close = old_lib.close

            def tracked_close():
                closed_count["n"] += 1
                return orig_close()

            old_lib.close = tracked_close

            # Start analysis in background; it blocks in Plan BEFORE calling lib.search().
            analyze_task = asyncio.create_task(
                ac.post(
                    f"/api/v1/sessions/{s1}/analyze",
                    json={
                        "mode": "Ask",
                        "question": "What accuracy?",
                        "paper_ids": [atlas_id],
                    },
                )
            )
            assert await asyncio.to_thread(entered_plan.wait, 2.0)

            try:
                t0 = time.perf_counter()
                # Global responsiveness + cross-session isolation while analyze blocks
                assert (
                    await asyncio.wait_for(ac.get("/healthz"), timeout=1.0)
                ).status_code == 200
                assert (
                    await asyncio.wait_for(ac.get("/readyz"), timeout=1.0)
                ).status_code == 200
                s2_papers = await asyncio.wait_for(
                    ac.get(f"/api/v1/sessions/{s2}/papers"), timeout=1.0
                )
                assert s2_papers.status_code == 200
                assert [p["name"] for p in s2_papers.json()["papers"]] == ["Other.pdf"]

                # Concurrent DELETE /papers retires old_lib without blocking or closing it yet
                clr = await asyncio.wait_for(
                    ac.delete(f"/api/v1/sessions/{s1}/papers"), timeout=1.0
                )
                assert clr.status_code == 204
                assert closed_count["n"] == 0
                assert (await ac.get(f"/api/v1/sessions/{s1}/papers")).json()[
                    "papers"
                ] == []

                # Uploading a fresh paper into the cleared session creates a new isolated Library
                fresh_up = await asyncio.wait_for(
                    ac.post(
                        f"/api/v1/sessions/{s1}/papers",
                        files=[
                            (
                                "files",
                                (
                                    "Fresh.pdf",
                                    pdf("Fresh isolated content."),
                                    "application/pdf",
                                ),
                            )
                        ],
                    ),
                    timeout=1.0,
                )
                assert fresh_up.status_code == 200
                assert time.perf_counter() - t0 < 2.0
            finally:
                release_plan.set()

            # Blocked analysis finishes cleanly against its leased old_lib (no ProgrammingError)
            res = await asyncio.wait_for(analyze_task, timeout=5.0)
            assert res.status_code == 200
            body = res.json()
            assert body["persisted"] is False
            assert body["turn_count"] == 0
            assert (
                body["turn"]["answer"]["findings"][0]["sources"][0]["name"]
                == "Atlas.pdf"
            )

            # old_lib closed exactly once after analyze exited its lease
            assert closed_count["n"] == 1

            # Final state: s1 has only Fresh.pdf and no stale turn; s2 untouched
            s1_papers = (await ac.get(f"/api/v1/sessions/{s1}/papers")).json()["papers"]
            assert [p["name"] for p in s1_papers] == ["Fresh.pdf"]
            assert (await ac.get(f"/api/v1/sessions/{s1}/turns")).json()["turns"] == []
            s2_papers_after = (await ac.get(f"/api/v1/sessions/{s2}/papers")).json()[
                "papers"
            ]
            assert [p["name"] for p in s2_papers_after] == ["Other.pdf"]

    asyncio.run(scenario())


def test_scope_change_mid_analyze_discards_stale_turn():
    import asyncio
    import threading

    import httpx

    entered_plan = threading.Event()
    release_plan = threading.Event()

    class BlockingPlanLLM(FakeLLM):
        def with_structured_output(self, schema, **kwargs):
            def respond(payload):
                if schema == Plan:
                    entered_plan.set()
                    release_plan.wait(timeout=5)
                    return Plan(standalone="accuracy", searches=[])
                return (
                    super(BlockingPlanLLM, self)
                    .with_structured_output(schema, **kwargs)
                    .invoke(payload)
                )

            return RunnableLambda(respond)

    app = make_app(llm_factory=lambda: BlockingPlanLLM())

    async def scenario():
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(
            transport=transport, base_url="http://testserver"
        ) as ac:
            s1 = (await ac.post("/api/v1/sessions")).json()["session_id"]
            up = await ac.post(
                f"/api/v1/sessions/{s1}/papers",
                files=[
                    (
                        "files",
                        (
                            "Atlas.pdf",
                            pdf("Atlas achieved 83% accuracy."),
                            "application/pdf",
                        ),
                    ),
                    (
                        "files",
                        (
                            "Beacon.pdf",
                            pdf("Beacon transformer study."),
                            "application/pdf",
                        ),
                    ),
                ],
            )
            pids = [p["id"] for p in up.json()["papers"]]

            analyze_task = asyncio.create_task(
                ac.post(
                    f"/api/v1/sessions/{s1}/analyze",
                    json={
                        "mode": "Ask",
                        "question": "What accuracy?",
                        "paper_ids": pids,
                    },
                )
            )
            assert await asyncio.to_thread(entered_plan.wait, 2.0)

            try:
                sc = await asyncio.wait_for(
                    ac.put(
                        f"/api/v1/sessions/{s1}/scope", json={"paper_ids": [pids[0]]}
                    ),
                    timeout=1.0,
                )
                assert sc.status_code == 200
                assert sc.json()["turns_cleared"] is True
            finally:
                release_plan.set()

            res = await asyncio.wait_for(analyze_task, timeout=5.0)
            assert res.status_code == 200
            assert res.json()["persisted"] is False
            assert (await ac.get(f"/api/v1/sessions/{s1}/turns")).json()["turns"] == []

    asyncio.run(scenario())
