# ResearchX

ResearchX is a local Streamlit workspace for investigating academic PDFs. Search for a concept, compare a collection, or ask a follow-up and inspect the quoted evidence behind each finding.

## Quick start

Use Python 3.12 and [uv](https://docs.astral.sh/uv/). The project also accepts Python 3.13. SQLite must support FTS5 and loading extensions. Windows x64 with Python 3.12 is tested.

```sh
uv sync --locked
```

For Gemini analysis, create a project-root `.env` from `.env.example` if one does not already exist. Set `GEMINI_API_KEY` to a [Gemini API key](https://aistudio.google.com/apikey). You can also set the process environment directly. Environment variables take precedence. Restart the server after changing keys. The default model is `gemini-3.1-flash-lite`. Override it with `GEMINI_MODEL` using a Gemini model that supports structured output.

```sh
uv run --locked streamlit run app.py
```

Open [the reading room](http://127.0.0.1:8501). Add PDFs in the sidebar and choose **Index papers**. The first import downloads the quantized BGE model from Hugging Face into `.cache/embed`. Later searches use the local copy. If a download was interrupted, clear that model cache and retry.

## Working with papers

- **Search** ranks passages locally using semantic similarity and keyword relevance, then combines that order with a MiniLM cross-encoder over the top 16 chunks. A final step uses score differences to order the leading five while retaining exactly the same evidence set. Uncheck **Rerank with MiniLM** to skip the extra download and roughly 0.5 seconds of scoring. The first reranked search downloads model weights to `.cache/rank`. If scoring fails the app displays the hybrid results with a warning. Try exact dataset names or paraphrases. Results are candidates, even when the query has no clear answer.
- **Ask** combines selected papers. Try “Which studies used independent test sets?” followed by “How did those studies measure error?”
- **Summarize** covers objectives, approach, evaluation, results and limitations. Optionally specify a focus.
- **Compare** examines methods, architecture, data and findings across at least two papers. Ask about comparability before interpreting score differences.
- **Research gaps** distinguishes reported limitations from proposed experiments. Check broader literature before claiming novelty.

Open a citation to see the quote and its surrounding passage. Page numbers count from the first physical PDF page, including covers and blank pages. **Download notes** exports one answer with supporting quotes as plain text. Changing the selection or adding a paper starts a fresh conversation. The session keeps 20 recent requests and uses up to four analysis turns for follow-ups.

## Architecture

The application keeps its existing ResearchX package name. The Streamlit entry point and evaluation commands use the same domain code.

| Module under `researchx/` | Responsibility |
| --- | --- |
| `domain.py`, `library.py` | Domain records and protocols, session locking and the public add/search/close API |
| `pdf.py`, `chunking.py`, `ingestion.py` | Parse PDFs, split pages, validate imports and publish metadata after transactional indexing |
| `embeddings.py`, `storage.py` | FastEmbed factory and SQLite vector/FTS adapter. Infer vector dimensions on first write |
| `retrieval.py`, `reranking.py`, `neural.py` | Candidate selection and weighted rank fusion, then diversity, phrase boosts and scope balancing |
| `assistant.py`, `planning.py` | LangChain orchestration, history resolution, complementary searches and context budgets |
| `generation.py`, `schemas.py`, `verification.py` | Gemini provider, structured models, citation resolution, claim review and percentage checks |
| `ui/sidebar.py`, `ui/results.py`, root `app.py` | Import controls, evidence views and notes export, workspace state and requests |
| Root `evaluation/` | QASPER reader, search experiments, live trials, judge, paired statistics and charts |

1. SHA-256 identifies duplicate files. Each page is split independently into passages of up to 1,050 characters with a target overlap of 160. A transaction writes 384-dimensional BGE-small-en-v1.5 vectors and FTS5 entries together.
2. Gemini resolves follow-ups into standalone questions and generates up to three complementary searches. Other analysis modes add queries for methodology, evaluation and limitations.
3. SQLite with sqlite-vec computes exact cosine distance over scoped vectors. FTS5 ranks matching terms by BM25. Reciprocal rank fusion combines the top 40 results per channel with a rank constant of 20. Analysis prioritizes each query’s leading match per paper, discounts redundant pages and interleaves papers within a 14–40 passage budget.
4. Gemini returns structured findings and passage IDs. The application rejects missing or invalid IDs and requires contiguous quotes from whitespace-normalized text. It derives filenames and page numbers from local metadata. A separate Gemini pass checks claims against the quotes. A final check suppresses explicit percentage claims missing from cited quotes. Rejected findings are withheld and missing coverage is shown.

### Extension points

Pass a reader, chunker, embedding model, store or retriever to `Library`. A reader returns ordered page strings. `add_pages` bypasses PDF decoding for already parsed text. Implement the `Embedder` and `Store` protocols for replacement adapters, preserving atomic writes and scoped queries. Rebuild the library when changing embedding models, even when dimensions match. Inject a LangChain chat model supporting JSON-schema structured output into `analyze(model=...)`. Its optional `context_limit` must allow at least one passage per selected paper.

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

## Data handling and limits

- The server binds to localhost. PDFs, indexes and conversation state are session-local in memory. Reloading can reset them. Model files are cached on disk. Downloaded notes remain wherever you save them.
- Search and embedding run locally. Analysis sends the request, relevant history, filenames and retrieved text to Google. Use only papers you are authorized to share. A request can make two or three Gemini calls plus retries, subject to API billing and quotas.
- Keep secrets out of source control, disable external tracing for private work and rotate exposed keys. Use trusted PDFs. This local application does not sandbox parsers or provide multi-user authentication.
- Up to 20 papers per session, 30 MB, 300 pages and 1,500 passages per paper. Select up to eight for synthesis. The English embedding model is optimized for English text. Exact vector scans suit small libraries.
- Run OCR externally for scans and unlock encrypted files before import. Blank pages are flagged. Complex columns, equations, figures and tables may extract imperfectly. Summaries reflect retrieved evidence and can miss details. Quote matching establishes provenance. Model review can still misinterpret evidence.

## Verification

```sh
uv run --locked pytest -q
uv run --locked ruff check app.py researchx evaluation tests
uv run --locked ruff format --check app.py researchx evaluation tests
```

Default tests include the real embedding model and Streamlit with a simulated Gemini responder. Use `pytest -m "not integration and not live"` inside the environment for lightweight checks without model downloads.

For live tests with synthetic papers and your configured key, run the following in PowerShell. These tests consume Gemini quota and outputs may vary.

```powershell
$env:RUN_LIVE = "1"
uv run --locked pytest -m live -q
Remove-Item Env:RUN_LIVE
```

## Benchmark

See the [retrieval root cause analysis](RETRIEVAL_RCA.md) for the current Search comparison and the [reranking and faithfulness follow-up](RERANKING.md) for the preceding baseline. Read the [evaluation report](EVALUATION.md) for measured results, confidence intervals, scoring rules and limitations. The benchmark uses [AI2 QASPER](https://huggingface.co/datasets/allenai/qasper) v0.3 by Dasigi et al. (2021), listed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). See the [paper](https://aclanthology.org/2021.naacl-main.365/). The [original train/dev tarball](https://qasper-dataset.s3.us-west-2.amazonaws.com/qasper-train-dev-v0.3.tgz) is downloaded on demand and verified against the SHA-256 pinned in the loader. Only the development JSON is read. It maps arXiv IDs to sections and paragraphs, questions, answers and evidence strings. The loader preserves IDs and derives one-based paragraph judgments by whitespace-normalized exact matching across answerable annotations.

Run from the repository root after syncing dependencies. No key is needed for the search sweep. The first run needs network access for the archive and two embedding snapshots. Expect several minutes on CPU. Local data, response traces and charts stay in ignored `data/`. A fresh checkout has no results. For a clean rerun use a new working directory or archive your previous `data/` folder first. Existing batches and completed live questions are resumed, so avoid mixing experiments from different revisions or model settings.

```sh
uv run --locked python -m evaluation.search
uv run --locked python -m evaluation.summary
uv run --locked python -m evaluation.dashboard
```

Open `data/dashboard.html` locally for interactive charts. The summary command checks paired IDs and settings. The search sweep saves one JSON per index and four-paper group with IDs, judgments, ranks, latency, configuration and metrics. `data/summary.json` contains aggregate retrieval results and, when available, live scores. The default experiment uses 48 papers from sorted IDs shuffled with seed 1729. Paragraphs serve as logical pages. Dataset evidence numbers are not physical PDF pages.

For original-code parity, use a separate checkout of commit `4fc90f6` and run `uv run --locked python -m evaluation.baseline` there. Copy the resulting ignored `data/original.jsonl` into this checkout’s `data/` before running the summary command. It compares the full original rankings against the refactored baseline. The same command on current code writes `data/reference.jsonl` for a new reference run.

### Opt-in Gemini trials

The next commands send public benchmark material to Google and consume quota. Each arm runs eight questions with up to three API calls per question plus retries. The separate judge grades shuffled findings in up to eight additional calls. The two arms use the original review policy to allow before/after replay of the percentage check. Real outputs and timing vary. Complete both arms and grading before summarizing once live files exist.

```sh
uv run --locked python -m evaluation.live baseline
uv run --locked python -m evaluation.live compact
uv run --locked python -m evaluation.judge
uv run --locked python -m evaluation.summary
uv run --locked python -m evaluation.dashboard
```

Use `GEMINI_API_KEY` in the environment or ignored `.env`. The measured writer was `gemini-3.1-flash-lite` and the judge was `gemini-3.5-flash-lite` (override via `GEMINI_MODEL` and `JUDGE_MODEL`). The sample uses the first eligible question in every sixth paper. The compact trial uses six passages instead of 14. The seeded question order and model settings are fixed, while service-side model revisions and sampling can change results.

The measured FastEmbed snapshots were `Qdrant/bge-small-en-v1.5-onnx-Q` revision `aa8f8b060edb00e03bfdd08813a2949946c8ba55` and `Qdrant/all-MiniLM-L6-v2-onnx` revision `d13954661f83248295ba75c1ed411eef3b7b936e`. FastEmbed uses the available local snapshot or downloads from the model repository. Check the revisions under `.cache/embed` before comparing reruns.

### Reproduce the reranking and faithfulness comparison

Run the original search sweep first. The challenge checks the saved 133-question rankings for exact parity and adds 171 questions from 48 more papers. It saves intermediate files under ignored `data/challengers/`. Reserve a fresh directory for each revision. Existing files are resumed. The local model used was `Xenova/ms-marco-MiniLM-L-6-v2`, snapshot `a09144355adeed5f58c8ed011d209bf8ee5a1fec`. The installed FastEmbed version downloads the currently available snapshot if uncached.

```sh
uv run --locked python -m evaluation.challenge
uv run --locked python -m evaluation.cross
```

The following second stage requires `evaluation.live baseline` from the previous section. It uses the configured Gemini key for writing, review, revisions and blinded scoring. It can consume substantial quota across 16 questions and three paired trials. Only `evaluation.plans`, `evaluation.paired` and `evaluation.dashboard` below run without Gemini calls. Keep model settings consistent. If a provider request fails, rerun the affected command to finish missing questions before continuing.

```sh
uv run --locked python -m evaluation.grounding
uv run --locked python -m evaluation.plans
uv run --locked python -m evaluation.revision
uv run --locked python -m evaluation.answer_ranking
uv run --locked python -m evaluation.assess
uv run --locked python -m evaluation.paired
uv run --locked python -m evaluation.dashboard
```

Inspect `data/challengers/summary.json` for both cohorts, paired intervals and grader counts. The dashboard also needs the original `data/summary.json`. Use the experiment selector to compare cohorts. The trial-specific prompts and candidate strategies live under `evaluation/`.

## Retrieval root cause analysis

[Read the stage-by-stage findings and paired comparisons](RETRIEVAL_RCA.md). This study compares against the full MiniLM Search policy from commit `9dbb025`. The original search and Ask studies retain their historical ordering and outputs.

Run after `uv sync --locked` from the repository root. These commands use local models and require no Gemini calls. Uncached weights and the checksum-pinned QASPER archive need network access on first use.

```sh
uv run --locked python -m evaluation.trace_search
uv run --locked python -m evaluation.diagnosis
uv run --locked python -m evaluation.verify_search
```

The capture step processes 144 papers in 36 groups and can take several minutes. It resumes completed groups. Use a fresh `data/diagnosis-v1/` directory after changing a model, corpus or indexing configuration. Existing runs elsewhere under `data/` are untouched. If the earlier `data/challengers/rerank-*.json` files are present, the diagnosis also reports how many original rankings matched. The baseline is recomputed even without archived results.

- `data/diagnosis-v1/summary.json` contains all ablations, grouped uncertainty estimates and diagnostics. Compare `rrf16` with `lead_0.5` for the production change.
- `data/diagnosis-v1/metrics.json` contains per-query measurements for both search scopes, including unique-paragraph and displayed-slot metrics.
- `data/diagnosis-v1/timings.json` contains the paired inference checks. Missing or mismatched source text, ordering or citation metadata fails verification.
