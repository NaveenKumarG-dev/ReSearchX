# Reproducing the ResearchX benchmarks

Read the [paired Search and Gemini Ask results](../RELIABILITY_IMPROVEMENTS.md) for the recorded comparison. Run from a Git clone containing commit `815ccc1`. The evaluation imports its original package from a temporary Git archive without changing your checkout. Normal app usage does not require Git history.

```sh
uv run --locked python -m evaluation.comparison
uv run --locked python -m evaluation.compare_scores
# Optional live generation and blind grading on 16 public QASPER questions. Uses Gemini quota.
uv run --locked python -m evaluation.faithfulness --live
# Offline verification and summary of saved answers
uv run --locked python -m evaluation.faithfulness
```

Outputs stay in ignored `data/comparison/` and `data/ask-comparison/`. Use matching `--output` paths for new runs and scoring. Search supports matching `--start` and `--stop` multiples of four. Use `--live --resume` only for interrupted Ask runs on the same revision and model settings.

## Historical benchmarks

See the [retrieval root cause analysis](../RETRIEVAL_RCA.md) for the earlier Search comparison and the [reranking and faithfulness follow-up](../RERANKING.md) for the preceding baseline. Read the [evaluation report](../EVALUATION.md) for measured results, confidence intervals, scoring rules and limitations. The benchmark uses [AI2 QASPER](https://huggingface.co/datasets/allenai/qasper) v0.3 by Dasigi et al. (2021), listed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). See the [paper](https://aclanthology.org/2021.naacl-main.365/). The [original train/dev tarball](https://qasper-dataset.s3.us-west-2.amazonaws.com/qasper-train-dev-v0.3.tgz) is downloaded on demand and verified against the SHA-256 pinned in the loader. Only the development JSON is read. It maps arXiv IDs to sections and paragraphs, questions, answers and evidence strings. The loader preserves IDs and derives one-based paragraph judgments by whitespace-normalized exact matching across answerable annotations.

Run from the repository root after syncing dependencies. No key is needed for the search sweep. The first run needs network access for the archive and two embedding snapshots. Expect several minutes on CPU. Local data, response traces and charts stay in ignored `data/`. A fresh checkout has no results. For a clean rerun use a new working directory or archive your previous `data/` folder first. Existing batches and completed live questions are resumed, so avoid mixing experiments from different revisions or model settings.

```sh
uv run --locked python -m evaluation.search
uv run --locked python -m evaluation.summary
uv run --locked python -m evaluation.dashboard
```

Open `data/dashboard.html` locally for interactive charts. The summary command checks paired IDs and settings. The search sweep saves one JSON per index and four-paper group with IDs, judgments, ranks, latency, configuration and metrics. `data/summary.json` contains aggregate retrieval results and, when available, live scores. The default experiment uses 48 papers from sorted IDs shuffled with seed 1729. Paragraphs serve as logical pages. Dataset evidence numbers are not physical PDF pages.

For original-code parity, use a separate checkout of commit `4fc90f6` and run `uv run --locked python -m evaluation.baseline` there. Copy the resulting ignored `data/original.jsonl` into this checkout’s `data/` before running the summary command. It compares the full original rankings against the refactored baseline. The same command on current code writes `data/reference.jsonl` for a new reference run.

## Opt-in Gemini trials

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

## Reproduce the reranking and faithfulness comparison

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

[Read the stage-by-stage findings and paired comparisons](../RETRIEVAL_RCA.md). This study compares against the full MiniLM Search policy from commit `9dbb025`. The original search and Ask studies retain their historical ordering and outputs.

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
