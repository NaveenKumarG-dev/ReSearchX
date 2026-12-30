# ResearchX

**Search research papers locally and trace generated findings back to the PDF page.**

ResearchX builds a searchable library from text-based PDFs. Select a set of papers, compare their methods, then open a citation to see the exact words behind a claim. You can index papers and search passages without an API key. Four analysis modes use Google Gemini.

[Quick start](#quick-start) · [Screenshots](#screenshots) · [Architecture](#architecture) · [API](#api) · [Benchmark](#benchmark)

![ResearchX comparing decoder masking with bidirectional context using citations from both papers](docs/media/compare.png)

*Compare brings both sides of a finding together. Here the Transformer decoder masks future positions, while BERT uses left and right context. The two citation rows lead to different PDFs.*

## Quick start

Use Python 3.12 or 3.13, [uv](https://docs.astral.sh/uv/), Node.js 22.12+ and npm. SQLite must allow extension loading for sqlite-vec. Run both terminals from the repository root.

**1. Start the API.**

```sh
uv sync --locked
uv run --locked python -m researchx.api
```

The API listens on `http://127.0.0.1:8000`. Visit `/readyz` to check session capacity, model caches and Gemini configuration. Interactive API documentation is at `/docs`.

**2. Start the React workspace in another terminal.**

```sh
cd frontend
npm ci
npm run dev
```

Open `http://127.0.0.1:5173`. Vite proxies `/api`, `/healthz` and `/readyz` to the API. The first import downloads embedding weights. The first neural search downloads the selected reranker. Allow network access for those downloads.

**3. Try a local search.** Choose **Browse files**, select PDFs and click **Index papers**. Check the import summary for skipped pages. Select **Search**, enter a phrase and choose **Search passages**. Use **Hybrid only** to skip the neural reranker.

**4. Enable analysis if needed.** Create a root `.env` from [.env.example](.env.example) if one does not already exist. Set `GEMINI_API_KEY` using a [Google AI Studio key](https://aistudio.google.com/apikey) and restart the API. Keep the key on the backend. Analysis sends the question, relevant history, filenames and retrieved excerpts to Google. Provider quotas and charges may apply.

<details>
<summary>Run the alternative Streamlit client</summary>

Keep FastAPI running. From the repository root, run `uv run --locked streamlit run app.py` and open `http://127.0.0.1:8501`. Streamlit uses the same HTTP API as React. Set `RESEARCHX_API_URL` if the API address changes.

</details>

## Working with papers

| Mode | What to try | Evidence returned |
| --- | --- | --- |
| Search | Find “scaled dot-product attention” | Ranked passages with filenames, PDF pages and scores |
| Ask | What fraction of tokens does BERT select for masking? | Short claims with expandable quotations |
| Summarize | Identify the architecture of each model | Extractive findings using the paper’s own words |
| Compare | How do the models use context? | Paired findings with sources from at least two papers |
| Research gaps | Which limitations do the authors acknowledge? | Reported limitations and possible experiments to investigate |

Start with one paper for a narrow question. Select more for comparison. Adding a new paper or changing the selection clears the conversation. The session retains up to 20 turns. Ask can use up to four previous analysis turns for follow-ups.

Open a citation to inspect its quotation in context. Page numbers count physical PDF pages from one, including covers and blank pages. **Download notes** saves one answer and its supporting quotations as plain text.

## Screenshots

These Chrome captures use [Attention Is All You Need](https://arxiv.org/abs/1706.03762) and [BERT](https://arxiv.org/abs/1810.04805). Together the two PDFs yielded 125 passages across 31 pages.

| Import papers | Search the collection |
| :--- | :--- |
| [![Two PDFs staged for indexing](docs/media/upload.png)](docs/media/upload.png) | [![Search with MiniLM ranking and a page 4 result](docs/media/search.png)](docs/media/search.png) |
| Review filenames and batch size before indexing. | Inspect the top passage and adjust the ranking method or result count. |

<details>
<summary>Ask, Summarize and Research gaps · full-size screenshots</summary>

**Ask** · The highlighted text on BERT page 4 supports the 15% masking selection rate.

![An expanded BERT citation and its surrounding passage](docs/media/ask.png)

**Summarize** · Each architecture description comes directly from its own paper.

![Extractive findings for the Transformer and BERT](docs/media/summarize.png)

**Research gaps** · This follow-up retained the BERT finding and flagged missing coverage for the other paper. A withheld finding does not imply the paper lacks relevant evidence.

![BERT mismatch evidence and a notice about a withheld finding](docs/media/research-gaps.png)

</details>

## Architecture

```mermaid
flowchart TB
  R["React 19 · TypeScript · Vite"] -->|HTTP via Vite proxy| API
  S["Streamlit client"] -->|HTTP| API
  API["FastAPI · Pydantic · Uvicorn"] --> Session["Session manager · scope and history"]
  Session -->|Upload| PDF["pypdf · page extraction and chunking"]
  PDF --> E["FastEmbed · BGE embeddings"]
  E --> V[("SQLite · sqlite-vec")]
  PDF --> B[("Scoped BM25 postings")]
  Session -->|Search| H["Hybrid retrieval · reciprocal rank fusion"]
  Session -->|Analysis| P["Query planning"]
  P -->|Balanced retrieval| H
  H -->|Vector lookup| V
  H -->|Keyword lookup| B
  H -->|Search| M["Optional MiniLM reranking"]
  M --> Results["Ranked passages"]
  H -->|Analysis context| W["Structured claim generation"]
  W --> C["Resolve source IDs and match quotations"]
  C --> A["Claim review and percentage checks"]
  A --> Results2["Findings with page references"]
  P -.->|When planning is needed| G["Google Gemini via LangChain"]
  W -.-> G
  A -.-> G
```

The API returns passages or reviewed findings to the requesting client. Dotted arrows indicate external model calls. The evaluation tools call the Python core directly.

### Indexing and retrieval

1. **Ingest.** SHA-256 detects duplicate files. The parser normalizes text and splits each page independently into passages of up to 1,050 characters with a target overlap of 160. The library publishes vectors and term postings together.
2. **Retrieve.** FastEmbed uses `BAAI/bge-small-en-v1.5` to produce 384-dimensional vectors. SQLite computes exact cosine distance. BM25 calculates term statistics within the selected papers. Reciprocal rank fusion combines up to 80 candidates per channel with a rank constant of 20.
3. **Rank.** Search can rerank 16 candidates with MiniLM-L6 or 32 with MiniLM-L12 for a single paper. Failed reranking falls back to hybrid results with a warning. Analysis instead balances context across papers, prioritizes leading matches and discounts repeated pages within a default budget of 14–40 passages.
4. **Verify.** Gemini drafts claims with numbered sources. ResearchX resolves filenames and pages locally and matches contiguous quotations against normalized passage text. Compare requires two distinct source papers per finding. Summarize displays the reviewed excerpts from one paper at a time. A separate Gemini pass assesses support, and a local check rejects explicit percentages absent from the cited quotes.

A quotation establishes provenance. It cannot establish that a conclusion is scientifically sound. Check qualifiers, denominators and whether a proposed experiment was already performed. Research gaps can miss a relevant paper or mistake prior work for a future direction.

## API

Use `GET /healthz` for liveness, `GET /readyz` for readiness and `GET /api/v1/config` for modes and limits. Create a session with `POST /api/v1/sessions`. The following paths are relative to `/api/v1/sessions/{session_id}`.

| Method | Suffix | Operation |
| --- | --- | --- |
| GET / DELETE | Session root | Inspect or close the session |
| GET / POST / DELETE | `/papers` | List papers, upload multipart `files` or clear the library |
| PUT | `/scope` | Select paper IDs for the workspace |
| GET / DELETE | `/turns` | Read or clear conversation history |
| POST | `/search` | Retrieve passages for a query |
| POST | `/analyze` | Generate reviewed findings for an analysis mode |

If supplied, `X-Session-Id` must match the path. Use `X-Request-ID` to correlate requests. See [request and response schemas](researchx/api/schemas.py) for field definitions.

## Configuration

Process environment variables take precedence over root `.env` values. For Vite overrides, use `frontend/.env` as shown in [frontend/.env.example](frontend/.env.example). Only public settings belong in Vite variables.

| Variable | Default | Purpose |
| --- | --- | --- |
| `GEMINI_API_KEY` | Unset | Required for analysis |
| `GEMINI_MODEL` | `gemini-3.1-flash-lite` | Gemini model supporting structured output |
| `RESEARCHX_API_HOST` | `127.0.0.1` | Loopback bind address |
| `RESEARCHX_API_PORT` | `8000` | API port |
| `RESEARCHX_API_URL` | `http://127.0.0.1:8000` | Streamlit API destination |
| `VITE_API_PROXY_TARGET` | `http://127.0.0.1:8000` | Vite development and preview proxy target |
| `VITE_API_BASE_URL` | Same origin | Direct browser API destination |
| `RESEARCHX_CORS_ORIGINS` | Empty | Comma-separated additional browser origins |
| `RESEARCHX_SESSION_TTL_SECONDS` | `3600` | Idle expiry in seconds |
| `RESEARCHX_MAX_SESSIONS` | `64` | Session capacity before eviction |

### Data handling and limits

- **Local deployment.** Run one API worker. The launcher requires loopback binding. Origin checks restrict browser writes. The application has no user authentication or parser sandbox. Use trusted files and keep the API off untrusted networks.
- **Lifetime.** In-memory indexes and history disappear on restart, expiry or eviction. Refresh can reconnect an active tab. Model weights remain under `.cache/embed` and `.cache/rank`. Saved notes remain on disk. Disable external tracing for private work.
- **Import.** Up to 20 files per batch and 20 papers per session. Each PDF is limited to 30 MB, 300 pages, 2 million extracted characters and 1,500 passages. The API allows two concurrent uploads and 64 MB per multipart request. React reserves 1 MB for framing.
- **Analysis.** Select up to eight papers. Questions are limited to 1,500 characters. A request may involve planning, writing and review calls plus retries.
- **Extraction.** Unlock encrypted PDFs and run OCR on scans before importing. Tables, columns, figures and equations may lose structure. The embedding model targets English, and exact vector scans suit small libraries.

## Repository map

| Location | Responsibility |
| --- | --- |
| [frontend/src](frontend/src) | React workspace, HTTP client, validation and styles |
| [researchx/api](researchx/api) | Routes, contracts, model registry, worker dispatch and session lifecycle |
| [researchx/library.py](researchx/library.py) | Library operations over ingestion, storage and retrieval |
| [researchx/assistant.py](researchx/assistant.py) | Query planning, generation and [evidence verification](researchx/verification.py) |
| [researchx/ui](researchx/ui) | Streamlit client and views launched by [app.py](app.py) |
| [evaluation](evaluation) | QASPER experiments, scoring and charts |
| [tests](tests) and [frontend/tests](frontend/tests) | Python and browser regression suites |

Dependency constraints live in [pyproject.toml](pyproject.toml) and [frontend/package.json](frontend/package.json). The lockfiles pin the resolved versions.

## Benchmark

The [paired retrieval study](RELIABILITY_IMPROVEMENTS.md) reused 198 questions from 56 papers in the QASPER v0.3 development set. The table shows how often the top result was relevant and how ranking quality changed when the search included distractor papers.

| Search scope | Ranking | Precision@1 | nDCG@10 | Median latency |
| --- | --- | ---: | ---: | ---: |
| One paper | Hybrid | 0.3535 | 0.5198 | 20.3 ms |
| One paper | Hybrid + MiniLM-L6 | 0.3737 | 0.5465 | 784.4 ms |
| Four papers | Hybrid | 0.2778 | 0.4192 | 19.7 ms |
| Four papers | Hybrid + MiniLM-L6 | 0.2879 | 0.4376 | 816.6 ms |

In this sample, narrowing the search from four papers to the source paper improved nDCG@10 more than adding L6. These are historical measurements on annotated paragraphs. They do not measure PDF extraction, real page accuracy, Gemini answer quality or latency on your hardware.

[Reproduction guide and dataset license](docs/benchmarks.md) · [Original evaluation](EVALUATION.md) · [Reranking study](RERANKING.md) · [Retrieval analysis](RETRIEVAL_RCA.md)

## Contributing

Include a reproducible example with changes to retrieval or citations. Use synthetic fixtures for automated tests and keep private PDFs, environment files and generated traces out of commits. Check that citations still resolve to the expected page after changing extraction or ranking.

### Verification

Frontend checks from the repository root require Chrome for Playwright.

```sh
cd frontend
npm run typecheck
npm run test
npm run build
npm run test:e2e
```

Run backend and Streamlit checks from the repository root.

```sh
uv run --locked pytest -q
uv run --locked ruff check app.py researchx evaluation tests
uv run --locked ruff format --check app.py researchx evaluation tests
```

Default tests include the real embedding model, both MiniLM cross-encoders (L6 and L12), and Streamlit with a simulated Gemini responder. Use `pytest -m "not integration and not live"` inside the environment for lightweight checks without model downloads.

For live tests with synthetic papers and your configured key, run the following in PowerShell. These tests consume Gemini quota and outputs may vary.

```powershell
$env:RUN_LIVE = "1"
uv run --locked pytest -m live -q
Remove-Item Env:RUN_LIVE
```

### Extension points

Pass a reader, chunker, embedding model, store or retriever to `Library`. A reader returns ordered page strings. `add_pages` bypasses PDF decoding for already parsed text. Supply `sections=` with one heading per page, or explicitly opt in to heuristic `detect_headings=True`. Prefixes affect embedding and the built-in lexical index only. Automatic heading detection is disabled on PDF uploads. Implement the `Embedder` and `Store` protocols for replacement adapters, preserving atomic writes and scoped queries. Rebuild the library when changing embedding models, even when dimensions match. Inject a LangChain chat model supporting JSON-schema structured output into `analyze(model=...)`. Its optional `context_limit` must allow at least one passage per selected paper.

```python
from researchx.chunking import Chunker
from researchx.embeddings import encoder
from researchx.library import Library
from researchx.reranking import Reranker
from researchx.retrieval import Retrieval

library = Library(
    encoder(),
    chunker=Chunker(size=520, overlap=80),
    retriever=Retrieval(dense_weight=2, reranker=Reranker(phrase_weight=0)),
)
```

## License

This repository does not include a project license. The QASPER dataset license applies to the dataset only.
