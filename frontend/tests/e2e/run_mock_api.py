"""Start FastAPI with real Library/PDF/SQLite pipelines and synthetic models for E2E.

Run from D:\\ReSearchX\\frontend with the project venv Python:
  ..\\.venv\\Scripts\\python.exe tests/e2e/run_mock_api.py
"""

from __future__ import annotations

import os
import sys
from io import BytesIO
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import uvicorn
from langchain_core.runnables import RunnableLambda
from reportlab.pdfgen import canvas

from researchx.api import Settings, create_app
from researchx.api.models import ModelRegistry
from researchx.schemas import Claim, Draft, Plan, Review


class SyntheticEmbedder:
    """Deterministic 384-dim embedder using hashed term counts for real sqlite-vec search."""

    dim = 384

    def _vec(self, text: str) -> list[float]:
        arr = np.zeros(self.dim, dtype=np.float32)
        for token in text.lower().split():
            clean = token.strip(".,;:!?()[]{}\"'")
            if clean:
                idx = hash(clean) % self.dim
                arr[idx] += 1.0
        norm = float(np.linalg.norm(arr))
        if norm > 0:
            arr /= norm
        else:
            arr[0] = 1.0
        return arr.tolist()

    def embed(self, texts: list[str], batch_size: int = 32) -> np.ndarray:  # noqa: ARG002
        return np.asarray([self._vec(t) for t in texts], dtype=np.float32)

    def query_embed(self, queries: list[str]) -> list[np.ndarray]:
        return [np.asarray(self._vec(q), dtype=np.float32) for q in queries]


class SyntheticRanker:
    def rerank(self, query: str, texts: list[str], batch_size: int = 8) -> list[float]:  # noqa: ARG002
        terms = {t.strip(".,;:!?").lower() for t in query.split() if t.strip()}
        return [float(sum(1 for t in terms if t in text.lower())) for text in texts]


class SyntheticLLM:
    def with_structured_output(self, schema, **_kwargs):
        def respond(prompt_value):
            if schema == Plan:
                return Plan(standalone="accuracy", searches=["city bias"])
            if schema == Review:
                return Review(supported_indices=[1])
            # Find the actual supplied passage containing the Atlas quote so real
            # citation verification passes regardless of retrieval ordering.
            import json as _json

            source_id = 1
            quote = "Atlas achieved 83% accuracy."
            try:
                raw_json = prompt_value.to_messages()[-1].content
                data = _json.loads(raw_json)
                for item in data.get("passages", []):
                    body = str(item.get("text") or "")
                    if quote in body:
                        source_id = int(item["source"])
                        break
            except Exception:
                pass
            return Draft(
                claims=[
                    Claim(
                        topic="Accuracy",
                        statement="Atlas achieved 83% accuracy in a single city.",
                        evidence=[
                            {
                                "source": source_id,
                                "quote": quote,
                            }
                        ],
                    )
                ]
            )

        return RunnableLambda(respond)


def make_synthetic_pdf(*pages: str) -> bytes:
    buf = BytesIO()
    c = canvas.Canvas(buf)
    for page_text in pages:
        if page_text:
            text_obj = c.beginText(72, 720)
            for line in page_text.splitlines():
                text_obj.textLine(line)
            c.drawText(text_obj)
        c.showPage()
    c.save()
    return buf.getvalue()


def main() -> None:
    fixtures_dir = Path(__file__).parent / "fixtures"
    fixtures_dir.mkdir(parents=True, exist_ok=True)
    atlas_path = fixtures_dir / "Atlas.pdf"
    beacon_path = fixtures_dir / "Beacon.pdf"
    if not atlas_path.exists():
        atlas_path.write_bytes(
            make_synthetic_pdf(
                "Atlas achieved 83% accuracy. Only one city was studied.",
                "",
                "Dataset bias was evaluated using stratified sampling across districts.",
            )
        )
    if not beacon_path.exists():
        beacon_path.write_bytes(
            make_synthetic_pdf(
                "Beacon explores galaxy rotation curves using optical spectroscopy.",
            )
        )

    port = int(os.getenv("E2E_API_PORT", "8000"))
    web_port = os.getenv("E2E_WEB_PORT", "15173")
    settings = Settings(
        host="127.0.0.1",
        port=port,
        allowed_origins=(
            "http://127.0.0.1:5173",
            "http://localhost:5173",
            f"http://127.0.0.1:{web_port}",
            f"http://localhost:{web_port}",
        ),
        load_dotenv_on_start=False,
    )
    os.environ["GEMINI_API_KEY"] = "synthetic-e2e-key-never-sent"
    models = ModelRegistry(
        embed_factory=SyntheticEmbedder,
        rank_factory=lambda _name: SyntheticRanker(),
    )
    app = create_app(
        settings=settings,
        models=models,
        llm_factory=SyntheticLLM,
    )
    uvicorn.run(
        app,
        host="127.0.0.1",
        port=port,
        log_level="warning",
        timeout_graceful_shutdown=1,
    )


if __name__ == "__main__":
    main()
