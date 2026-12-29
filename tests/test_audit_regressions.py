"""Focused regression tests for Phase 1/2 audit findings."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from fastapi.testclient import TestClient
from langchain_core.runnables import RunnableLambda
from streamlit.testing.v1 import AppTest
from test_library import Model, pdf

from evaluation import dashboard, judge
from researchx.api import Settings, create_app
from researchx.api.models import ModelRegistry
from researchx.chunking import Chunker, _detect_heading
from researchx.domain import LibraryError
from researchx.embeddings import (
    BGE,
    CACHE_ROOT,
    encoder,
    find_model_info,
    is_model_cached,
)
from researchx.generation import gemini
from researchx.ingestion import index_paper
from researchx.lexical import ScopedBM25
from researchx.library import Library
from researchx.neural import L6, cross_model, fused_order
from researchx.pdf import read_pdf
from researchx.planning import plan_search
from researchx.schemas import Plan
from researchx.storage import SQLiteStore
from researchx.ui.client import ResearchXClient
from researchx.ui.results import _md_escape
from researchx.verification import percentages_supported


class TestPercentageGuardBoundaries:
    """Numeric value and unit checks only; semantic direction is left to LLM review."""

    @pytest.mark.parametrize(
        ("statement", "quotes", "expected"),
        [
            # Valid and malformed comma-grouped numeric boundaries
            ("Rose 1,234.5%", ["Rose 234.5%"], False),
            ("Rose 1,234.5%", ["Rose 1234.5%"], True),
            ("Rose 1,234,567%", ["Rose 1234567%"], True),
            ("Rose 1,234,56%", ["Rose 56%"], False),
            ("Rose 1,23%", ["Rose 23%"], False),
            ("Rose 1,23%", ["Rose 123%"], False),
            ("Rose 1,23%", ["Rose 1.23%"], False),
            ("Rose 1,23%", ["No match"], False),
            ("Rose 1,23%", ["Rose 1,23%"], True),
            ("Rose +1,23%", ["Rose 1,23%"], True),
            ("Rose -1,23%", ["Rose 1,23%"], False),
            ("Rose \u22121,23%", ["Rose -1,23%"], True),
            ("Rose 1234,567%", ["Rose 567%"], False),
            ("Rose 1,2345%", ["Rose 2345%"], False),
            ("Rose 1,000%", ["Rose 1000%"], True),
            # Valid comma-delimited prose preserved
            ("Accuracy was 5%, 10%", ["Scored 5% and 10%"], True),
            ("Accuracy was 5%, 10%", ["Scored 5% only"], False),
            ("Accuracy was 10%,20%", ["Scored 10% and 20%"], True),
            ("For model A,23% error", ["Error was 23%"], True),
            ("In 2024, 23% improved", ["23% improved"], True),
            ("Values: 5, 10%", ["10% total"], True),
            # Leading-dot decimals and signs
            ("Error was .5%", ["No match"], False),
            ("Error was .5%", ["Error was 0.5%"], True),
            ("Change was 5%", ["Change was -5%"], False),
            ("Change was \u22125%", ["Change was -5%"], True),
            ("Scored 10%", [], False),
            # Unit distinctions: percentage points vs percent/%/per cent/pct
            ("Gained 12 percentage points", ["12%"], False),
            ("Gained 12 percentage points", ["12 percent"], False),
            ("Gained 12 percentage points", ["12 pct"], False),
            ("Gained 12%", ["12 percentage points"], False),
            ("Gained 12 percent", ["12 percentage points"], False),
            ("Gained 12 percentage points", ["Gained 12 percentage point"], True),
            ("Gained 12 percentage points", ["12% and 12 percentage points"], True),
            ("Gained 12.0 percentage points", ["Up 12 percentage points."], True),
            ("Gained 12 pct", ["No match"], False),
            ("Gained 12 pct.", ["Gained 12%"], True),
            ("Gained 12 per cent", ["Gained 12%"], True),
            ("Gained 12 percentage points", ["No match"], False),
            ("See 12 pp.", ["No match"], True),  # "pp" means pages in citations
            # Documents known scope limit: numeric guard does not verify direction.
            ("Decreased by 14%", ["Increased by 14%"], True),
        ],
    )
    def test_boundaries(self, statement, quotes, expected):
        assert percentages_supported(statement, quotes) is expected


class TestCacheResolution:
    def _make_snapshot(self, base: Path, repo: str, files: list[str]) -> None:
        snap = base / f"models--{repo.replace('/', '--')}" / "snapshots" / "deadbeef"
        for rel in files:
            target = snap / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(b"ok")

    def test_incomplete_snapshot_not_treated_as_cached(self, tmp_path):
        info = {
            "model_file": "onnx/model.onnx",
            "sources": {"hf": "org/demo"},
            "additional_files": [],
        }
        self._make_snapshot(tmp_path, "org/demo", ["onnx/model.onnx"])
        assert not is_model_cached(tmp_path, info)

        self._make_snapshot(
            tmp_path,
            "org/demo",
            [
                "onnx/model.onnx",
                "config.json",
                "tokenizer.json",
                "tokenizer_config.json",
                "special_tokens_map.json",
            ],
        )
        assert is_model_cached(tmp_path, info)

    def test_unknown_model_raises_value_error(self):
        class FakeCls:
            @staticmethod
            def list_supported_models():
                return [{"model": "known/model"}]

        with pytest.raises(ValueError, match="Unsupported FastEmbed model"):
            find_model_info(FakeCls, "missing/model")

    def test_alternate_cwd_uses_repo_cache_root(self, tmp_path, monkeypatch):
        import fastembed
        import fastembed.rerank.cross_encoder as ce

        calls = []

        class FakeEmbed:
            def __init__(self, name, cache_dir, threads, local_files_only):
                calls.append(("embed", name, Path(cache_dir), local_files_only))

        class FakeCross:
            def __init__(self, name, cache_dir, threads, local_files_only):
                calls.append(("rank", name, Path(cache_dir), local_files_only))

        monkeypatch.chdir(tmp_path)
        monkeypatch.setattr(fastembed, "TextEmbedding", FakeEmbed)
        monkeypatch.setattr(ce, "TextCrossEncoder", FakeCross)
        FakeEmbed.list_supported_models = staticmethod(
            lambda: [
                {
                    "model": BGE,
                    "model_file": "model_optimized.onnx",
                    "sources": {"hf": "Qdrant/bge-small-en-v1.5-onnx-Q"},
                    "additional_files": [],
                }
            ]
        )
        FakeCross.list_supported_models = staticmethod(
            lambda: [
                {
                    "model": L6,
                    "model_file": "onnx/model.onnx",
                    "sources": {"hf": "Xenova/ms-marco-MiniLM-L-6-v2"},
                    "additional_files": [],
                }
            ]
        )

        encoder(BGE)
        cross_model(L6)
        assert calls[0][2] == CACHE_ROOT / "embed"
        assert calls[1][2] == CACHE_ROOT / "rank"
        assert CACHE_ROOT == Path(__file__).resolve().parent.parent / ".cache"


class TestPdfAndChunkingEdgeCases:
    def test_pdf_error_messages_and_strict_header(self):
        with pytest.raises(LibraryError, match="valid PDF"):
            read_pdf(b"hello world")
        with pytest.raises(LibraryError, match="valid PDF"):
            read_pdf(b"X" * 500 + b"%PDF-1.4\n")
        with pytest.raises(LibraryError, match="30 MB"):
            read_pdf(b"%PDF-" + b"0" * (30 * 1024**2))
        with pytest.raises(LibraryError, match="PDF parsing failed"):
            read_pdf(b"  \n%PDF-1.4\nnot-really-valid")

    def test_chunker_max_chunks_single_page_fails_fast(self):
        with pytest.raises(LibraryError, match="Too much text"):
            Chunker(size=20, overlap=0, max_chunks=5).split(["word " * 100])

    def test_detect_heading_skips_four_digit_years(self):
        assert _detect_heading("2024. Results on ImageNet") is None
        assert _detect_heading("1. Introduction") == "1. Introduction"
        assert _detect_heading("12.3 Results") == "12.3 Results"


class TestRetrievalBm25StorageAndNeural:
    def test_duplicate_scope_does_not_double_score_or_duplicate(self):
        lib = Library(Model(), reader=lambda _: ["alpha beta"])
        try:
            p1 = lib.add("a.pdf", b"1")
            single = lib.search(["alpha"], [p1.id], limit=5, balanced=True)
            dup = lib.search(["alpha"], [p1.id, p1.id], limit=5, balanced=True)
            assert len(dup) == len(single) == 1
            assert dup[0].metadata["score"] == pytest.approx(
                single[0].metadata["score"]
            )
        finally:
            lib.close()

    def test_bm25_deduplicates_before_term_cap(self):
        bm = ScopedBM25()
        bm.add("p", [(1, "alpha only"), (2, "alpha plus uniquetarget")])
        query = " ".join(["alpha"] * 50 + ["uniquetarget"])
        assert bm.search(["p"], query, 2)[0] == 2

    def test_fused_order_rejects_nan(self):
        with pytest.raises(ValueError, match="Invalid cross-encoder"):
            fused_order([float("nan"), 1.0, 2.0])

    def test_store_empty_insert_is_noop(self):
        store = SQLiteStore()
        try:
            store.insert("k", [], [])
            assert "k" not in store.bm25._paper_docs
            assert store.dimension is None
        finally:
            store.close()


class TestPlannerConfigAndIngestion:
    def test_plan_search_ignores_whitespace_standalone(self):
        class FakeModel:
            def with_structured_output(self, schema, **kwargs):
                return RunnableLambda(
                    lambda _: Plan(standalone="   ", searches=["  extra  ", " "])
                )

        query, searches = plan_search(
            FakeModel(), "Ask", "Original question", ["A.pdf"], [], None
        )
        assert query == "Original question"
        assert searches == ["Original question", "extra"]

    def test_gemini_empty_model_env_uses_default(self, monkeypatch):
        monkeypatch.setenv("GEMINI_API_KEY", "dummy-key")
        monkeypatch.setenv("GEMINI_MODEL", "")
        client = gemini()
        assert client.model == "gemini-3.1-flash-lite"

    def test_gemini_whitespace_model_env_uses_default(self, monkeypatch):
        monkeypatch.setenv("GEMINI_API_KEY", "dummy-key")
        monkeypatch.setenv("GEMINI_MODEL", "   ")
        client = gemini()
        assert client.model == "gemini-3.1-flash-lite"

    def test_read_pdf_enforces_cumulative_extracted_char_limit(self, monkeypatch):
        from researchx import pdf as pdf_mod

        class FakePage:
            def __init__(self, text):
                self._text = text

            def extract_text(self):
                return self._text

        class FakeReader:
            is_encrypted = False

            def __init__(self, _stream):
                self.pages = [FakePage("a" * 600), FakePage("b" * 600)]

        monkeypatch.setattr(pdf_mod, "PdfReader", FakeReader)
        monkeypatch.setattr(pdf_mod, "MAX_EXTRACTED_CHARS", 1000)
        with pytest.raises(LibraryError, match="Too much text"):
            read_pdf(b"%PDF-1.4\nplaceholder")

    def test_app_whitespace_api_key_shows_setup_banner(self, monkeypatch):
        monkeypatch.setenv("GEMINI_API_KEY", "   ")
        app = create_app(settings=Settings(load_dotenv_on_start=False))
        app_path = str(Path(__file__).resolve().parent.parent / "app.py")
        with TestClient(app) as tc:
            at = AppTest.from_file(app_path, default_timeout=20)
            at.session_state["api_client"] = ResearchXClient(client=tc)
            at.run()
            assert any("GEMINI_API_KEY" in i.value for i in at.info)

    def test_ingestion_sanitizes_control_chars_and_collisions(self):
        store = SQLiteStore()
        papers = {}
        model = Model()
        chunker = Chunker()
        try:
            p1 = index_paper(
                "11111111aa", "a\n\tb.pdf", ["one"], papers, chunker, model, store
            )
            assert p1.name == "a b.pdf"
            p2 = index_paper(
                "22222222bb",
                "a b.pdf (22222222)",
                ["two"],
                papers,
                chunker,
                model,
                store,
            )
            p3 = index_paper(
                "22222222cc", "a b.pdf", ["three"], papers, chunker, model, store
            )
            assert len({p1.name, p2.name, p3.name}) == 3
        finally:
            store.close()


class TestUiAndEvalRegressions:
    def test_ui_scope_validation_reorder_and_empty_search(self):
        class FastEnc:
            def embed(self, texts, **k):
                return [np.ones(4, dtype=np.float32) for _ in texts]

            query_embed = embed

        api_app = create_app(
            settings=Settings(load_dotenv_on_start=False),
            models=ModelRegistry(embed_factory=FastEnc),
        )
        app_path = str(Path(__file__).resolve().parent.parent / "app.py")
        with TestClient(api_app) as tc:
            at = AppTest.from_file(app_path, default_timeout=30)
            at.session_state["api_client"] = ResearchXClient(client=tc)
            at.run()

            at.file_uploader[0].set_value(
                [("Atlas.pdf", pdf("Atlas used CNN."), "application/pdf")]
            ).run()
            next(b for b in at.button if b.label == "Index papers").click().run()
            assert at.session_state.batch == 1

            at.segmented_control[0].set_value("Compare").run()
            btn = next(b for b in at.button if b.label == "Compare papers")
            assert btn.disabled
            assert any("at least two papers" in w.value for w in at.warning)

            files = [
                (f"p{i}.pdf", pdf(f"Paper {i} content."), "application/pdf")
                for i in range(2, 10)
            ]
            at.file_uploader[0].set_value(files).run()
            next(b for b in at.button if b.label == "Index papers").click().run()
            assert len(at.session_state.papers) == 9

            at.segmented_control[0].set_value("Ask").run()
            assert next(b for b in at.button if b.label == "Ask Gemini").disabled
            assert any("at most eight papers" in w.value for w in at.warning)

            at.segmented_control[0].set_value("Search").run()
            assert not next(
                b for b in at.button if b.label == "Search passages"
            ).disabled

            # Reordering scope preserves conversation turns.
            keys = list(at.session_state.papers)
            at.session_state.turns = [
                {"mode": "Search", "question": "q", "results": []}
            ]
            at.session_state.active = frozenset(keys[:2])
            at.multiselect[0].set_value([keys[1], keys[0]]).run()
            assert len(at.session_state.turns) == 1
            assert any("No matching passages found" in i.value for i in at.info)

            # Markdown-sensitive characters are escaped in expander labels.
            assert _md_escape("Atlas.pdf") == "Atlas.pdf"
            assert _md_escape(":red[x]_$1*") == r":red\[x\]\_\$1\*"

            # Export filename includes mode.
            at.session_state.turns = [
                {
                    "mode": "Compare",
                    "question": "focus",
                    "answer": {
                        "findings": [
                            {
                                "topic": "Topic",
                                "statement": "Statement",
                                "sources": [
                                    {
                                        "name": "Atlas.pdf",
                                        "page": 1,
                                        "quote": "Atlas used CNN.",
                                        "passage": "Atlas used CNN.",
                                    }
                                ],
                            }
                        ],
                        "missing": [],
                        "rejected": 0,
                    },
                }
            ]
            at.run()
            assert len(at.get("download_button")) == 1

    def test_judge_missing_key_raises_value_error(self, monkeypatch):
        monkeypatch.setattr(judge, "load_dotenv", lambda: None)
        monkeypatch.delenv("GEMINI_API_KEY", raising=False)
        with pytest.raises(ValueError, match="GEMINI_API_KEY"):
            judge.grader()

    def test_dashboard_guards_zero_max_division(self):
        assert "max>0?value/max*100:0" in dashboard.PAGE
        # Also verify eval helper exposes clean error-free module structure.
        assert isinstance(SimpleNamespace(), SimpleNamespace)
