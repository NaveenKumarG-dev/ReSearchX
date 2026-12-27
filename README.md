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

- **Search** ranks passages locally using semantic similarity and keyword relevance. Try exact dataset names or paraphrases. Results are candidates, even when the query has no clear answer.
- **Ask** combines selected papers. Try “Which studies used independent test sets?” followed by “How did those studies measure error?”
- **Summarize** covers objectives, approach, evaluation, results and limitations. Optionally specify a focus.
- **Compare** examines methods, architecture, data and findings across at least two papers. Ask about comparability before interpreting score differences.
- **Research gaps** distinguishes reported limitations from proposed experiments. Check broader literature before claiming novelty.

Open a citation to see the quote and its surrounding passage. Page numbers count from the first physical PDF page, including covers and blank pages. **Download notes** exports one answer with supporting quotes as plain text. Changing the selection or adding a paper starts a fresh conversation. The session keeps 20 recent requests and uses up to four analysis turns for follow-ups.

## Architecture

| Module | Responsibility |
| --- | --- |
| `researchx/library.py` | pypdf extraction, LangChain recursive splitting, FastEmbed inference and per-session SQLite storage |
| `researchx/assistant.py` | LangChain prompt and runnable pipeline, Gemini structured output, citation resolution and claim review |
| `app.py` | Streamlit upload, paper selection, session history, evidence inspection and export |
| `tests/` | Generated ReportLab PDFs, retrieval and transaction checks, simulated and live Gemini tests, Streamlit AppTest |

1. SHA-256 identifies duplicate files. Each page is split independently into passages of up to 1,050 characters with a target overlap of 160. A transaction writes 384-dimensional BGE-small-en-v1.5 vectors and FTS5 entries together.
2. Gemini resolves follow-ups into standalone questions and generates up to three complementary searches. Other analysis modes add queries for methodology, evaluation and limitations.
3. SQLite with sqlite-vec computes exact cosine distance over scoped vectors. FTS5 ranks matching terms by BM25. Reciprocal rank fusion combines the top 40 results per channel with a rank constant of 20. Analysis prioritizes each query’s leading match per paper, discounts redundant pages and interleaves papers within a 14–40 passage budget.
4. Gemini returns structured findings and passage IDs. The application rejects missing or invalid IDs and requires contiguous quotes from whitespace-normalized text. It derives filenames and page numbers from local metadata. A separate Gemini pass checks claims against the quotes. Unsupported findings are withheld and missing coverage is shown.

## Data handling and limits

- The server binds to localhost. PDFs, indexes and conversation state are session-local in memory. Reloading can reset them. Model files are cached on disk. Downloaded notes remain wherever you save them.
- Search and embedding run locally. Analysis sends the request, relevant history, filenames and retrieved text to Google. Use only papers you are authorized to share. A request can make two or three Gemini calls plus retries, subject to API billing and quotas.
- Keep secrets out of source control, disable external tracing for private work and rotate exposed keys. Use trusted PDFs. This local application does not sandbox parsers or provide multi-user authentication.
- Up to 20 papers per session, 30 MB, 300 pages and 1,500 passages per paper. Select up to eight for synthesis. The English embedding model is optimized for English text. Exact vector scans suit small libraries.
- Run OCR externally for scans and unlock encrypted files before import. Blank pages are flagged. Complex columns, equations, figures and tables may extract imperfectly. Summaries reflect retrieved evidence and can miss details. Quote matching establishes provenance. Model review can still misinterpret evidence.

## Verification

```sh
uv run --locked pytest -q
uv run --locked ruff check app.py researchx tests
uv run --locked ruff format --check app.py researchx tests
```

Default tests include the real embedding model and Streamlit with a simulated Gemini responder. Use `pytest -m "not integration and not live"` inside the environment for lightweight checks without model downloads.

For live tests with synthetic papers and your configured key, run the following in PowerShell. These tests consume Gemini quota and outputs may vary.

```powershell
$env:RUN_LIVE = "1"
uv run --locked pytest -m live -q
Remove-Item Env:RUN_LIVE
```
