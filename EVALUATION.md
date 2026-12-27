# ResearchX evaluation · QASPER v0.3

**Decision.** Keep BGE hybrid retrieval, the 1,050-character splitter and the existing Ask budget. Paper selection had a larger observed effect than the tested ranking changes. The interface now calls attention to scope. A new percentage check withheld two unsupported findings in an offline replay. No retrieval variant showed a reliable nDCG gain in this sample.

[Reproduce the experiment](README.md#benchmark) · [Open locally generated charts](data/dashboard.html) (created by the dashboard command)

## What was measured

[Dasigi et al., 2021](https://aclanthology.org/2021.naacl-main.365/) introduced QASPER, questions about research papers with answers and evidence. The [AI2 dataset card](https://huggingface.co/datasets/allenai/qasper) lists CC BY 4.0. The [official archive](https://qasper-dataset.s3.us-west-2.amazonaws.com/qasper-train-dev-v0.3.tgz) contains a development split of 281 papers. This benchmark uses a derived subset with normalized evidence mappings. No paper text or raw annotations are redistributed. [BEIR SciFact](https://huggingface.co/datasets/BeIR/scifact) offers scientific claim retrieval. QASPER better fits the goal of evaluating both full-paper retrieval and question answering.

- Sort arXiv IDs, shuffle with Python seed 1729, take 48 papers. Keep the source question IDs and paper IDs. Use one-based paragraph ordinals in section order for evidence IDs. Retain 2,384 body paragraphs, including papers without eligible queries as possible distractors.
- Accept nonempty extractive, free-form and yes/no answers from answerable annotations. Union their evidence across annotators. Match paragraphs exactly after whitespace normalization. Duplicate matches all count. Of 157 questions, 133 across 47 papers had at least one match, yielding 271 positive question–paragraph pairs. Exclude the remaining 24 from every strategy. No abstract, title, table image or reference answer enters search.
- A paragraph is a logical page for this benchmark. The original run supplied these pages through a substituted PDF reader. Later runs use the native page ingestion API, sharing the same chunking, embedding, vector search and synthesis code as the UI. This evaluates **text RAG**, with separate PDF and UI tests. It cannot measure OCR, layout extraction or physical citation-page accuracy on real PDFs.
- Original application commit `cef54a9`, reproducible baseline harness `4fc90f6`. All 266 ordered lists of paper and paragraph IDs (up to 40 chunks each) matched exactly after refactoring. The baseline search ran before the refactor. Later ablations share the refactored baseline index when applicable.
- Run each query alone against its paper, then against its group of four consecutive shuffled papers. This second task measures ambiguity with distractors. Only the source paper is annotated. Other papers may contain plausible answers. This is not a benchmark of true cross-paper synthesis.
- Nine configurations × 133 questions × two scopes = **2,394 timed retrievals** plus 266 original runs. Search uses the raw question. The separate Ask evaluation includes query planning, balanced retrieval, writing, source resolution and model review.

## Retrieval

For each query, collapse duplicate (paper, paragraph) pairs in first-hit order. Any chunk from a gold paragraph counts as a match. This can over-credit partial chunks. Precision divides unique hits by K, including missing slots. Recall divides by all gold paragraphs. MRR@10 is the reciprocal of the first relevant rank through 10, or zero. nDCG@10 uses binary gain, log₂(rank + 1) discount and ideal ordering of all known positives. All scores are unweighted means across questions.

BGE-small-en-v1.5 and all-MiniLM-L6-v2 use FastEmbed on CPU. The baseline uses SQLite cosine distance and Porter-tokenized FTS5 BM25, up to 40 per channel. Reciprocal rank fusion adds 1/(20 + rank) per channel. Repeated pages get a 0.8 multiplier. Dense ×2 doubles the dense contribution. Phrase boost multiplies the fused score by 1 + 2 × the fraction of unique query bigrams present. Short and disjoint change only chunk size and target overlap in characters. MiniLM changes only the model. BM25 skips query encoding but shares the indexed corpus.

The last column is the paired 95% percentile interval for the nDCG@10 difference from hybrid. We resampled the 12 four-paper groups with replacement 5,000 times, seed 1729, retaining all questions and their pairing. These exploratory intervals are approximate, with few groups and no multiplicity correction.

### Single-paper search

| Configuration | P@1 | P@5 | R@5 | R@10 | MRR@10 | nDCG@10 | Median ms | Δ nDCG interval |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Hybrid 1050/160 | .278 | .182 | .546 | .758 | .470 | .498 | 8.21 | — |
| Dense only | .256 | .191 | .563 | .721 | .449 | .482 | 7.59 | −.049 to .016 |
| BM25 | .248 | .173 | .518 | .661 | .428 | .443 | .71 | −.085 to −.021 |
| Dense ×2 | .301 | .186 | .558 | .736 | .476 | .498 | 8.08 | −.011 to .012 |
| Phrase boost | .233 | .174 | .538 | .742 | .434 | .479 | 9.69 | −.056 to .021 |
| No page penalty | .278 | .182 | .546 | .758 | .470 | .498 | 8.25 | .000 to .000 |
| MiniLM | .271 | .170 | .516 | .729 | .447 | .472 | 6.15 | −.053 to −.002 |
| Short 520/80 | .301 | .171 | .548 | .748 | .491 | .512 | 8.16 | −.018 to .047 |
| Disjoint 520/0 | .301 | .173 | .553 | .749 | .486 | .509 | 9.71 | −.027 to .052 |

### Four-paper search

| Configuration | P@1 | P@5 | R@5 | R@10 | MRR@10 | nDCG@10 | Median ms | Δ nDCG interval |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Hybrid 1050/160 | .188 | .143 | .444 | .588 | .365 | .383 | 8.68 | — |
| Dense only | .195 | .122 | .371 | .549 | .330 | .351 | 8.13 | −.064 to −.003 |
| BM25 | .158 | .120 | .379 | .530 | .309 | .326 | .77 | −.089 to −.023 |
| Dense ×2 | .195 | .138 | .433 | .567 | .363 | .377 | 8.70 | −.027 to .013 |
| Phrase boost | .180 | .146 | .462 | .568 | .349 | .370 | 11.15 | −.042 to .023 |
| No page penalty | .188 | .143 | .444 | .588 | .365 | .383 | 9.20 | .000 to .000 |
| MiniLM | .188 | .117 | .360 | .535 | .326 | .331 | 6.73 | −.096 to −.013 |
| Short 520/80 | .241 | .135 | .443 | .598 | .396 | .407 | 8.44 | −.019 to .073 |
| Disjoint 520/0 | .241 | .132 | .432 | .591 | .391 | .400 | 10.50 | −.026 to .067 |

### Failure analysis

**Scope.** The pooled top result came from another paper 40 times. Twenty questions lost every top-five match after widening scope. None gained a first hit. For the 72 questions of seven words or fewer, mean Recall@5 fell from .548 to .396. For the other 61 it fell from .544 to .500. This post-hoc split suggests missing referents matter. A baseline question from 1707.03569 ranked a paragraph from 1911.02855 first. Paper-specific questions should be scoped before retrieval.

**Ranking.** Short chunks improved the pooled nDCG point estimate by .024 but had nearly unchanged Recall@5. Shortening creates more candidates, including several for the same paragraph. Removing the repeated-page penalty had no measured effect because evaluation collapses duplicate pages and the penalty leaves first occurrences intact. Overlap changed the passage count by only ten in the 520-character runs. A target overlap is not guaranteed by recursive splitting. Phrase boosting increased pooled Recall@5 while lowering MRR and nDCG. Exact wording can elevate a lower-ranked match or distractor above better evidence.

**Cost.** On Windows, Python 3.12.10, Core i7-13620H, four embedding threads, 32-item batch setting, total indexing across 12 batches took 115.5 s for BGE (2,496 chunks), 62.9 s for MiniLM (2,496), 110.3 s for short (3,599), and 116.9 s for disjoint (3,589). These exclude download and model startup. MiniLM used about 45% less measured indexing time with lower retrieval quality. The original median search times were 7.74 and 7.94 ms. The refactor made no demonstrated latency improvement. Configuration order was fixed, other workloads ran concurrently and timings are single observations per query. Do not treat them as capacity estimates.

## Live Gemini Ask

We took the first eligible question at paper offsets 0, 6, …, 42, before observing answer quality. The baseline used the original app and 14 passages. The refactored compact variant used six. Both used Gemini 3.1 Flash-Lite, BGE hybrid retrieval, one paper, no history, and the same prompts. Plans were regenerated independently. These are paired **whole runs**, not a causal isolation of passage count. Eight questions per arm are a diagnostic sample only.

| Metric | 14 passages | 6 passages |
|---|---:|---:|
| Context precision | .125 | .208 |
| Context recall | .581 | .376 |
| Supported findings / all | 16/18 (.889) | 8/11 (.727) |
| Relevant findings / all | 12/18 (.667) | 9/11 (.818) |
| Questions with a finding | 8/8 | 8/8 |
| Questions with zero gold context | 2/8 | 3/8 |
| Input tokens | 21,140 | 11,359 |
| Output tokens | 3,432 | 2,495 |
| Total tokens | 24,572 | 13,854 |
| Median wall time | 9.92 s | 11.35 s |
| Maximum wall time | 96.75 s | 102.49 s |

Context precision divides distinct retrieved gold paragraphs by supplied passage slots. Repeats consume slots. Context recall divides distinct hits by the size of the gold union. Both are macro means from actual writer contexts. LangChain usage metadata covers successful model responses across planning, generation and review. Wall time includes retries and excludes indexing and external grading. Usage is not a billing statement. Compact used 43.6% fewer tokens with lower evidence coverage and no observed median speedup.

**Faithfulness and answer relevancy** are micro-averaged binary judgments per emitted finding. A separate Gemini 3.5 Flash-Lite call per question received shuffled findings without profile labels, their source passages, question and reference answers. It judged whether all details followed from cited passages and whether each finding answered or was necessary to answer the question. The rubric reserves references for relevance only. Grading consumed 12,397 additional reported tokens. This judge shares a model family with the writer, sees references and can be wrong. It measures neither answer completeness nor human agreement. In particular a list missing an item may be graded harshly. No finding was rejected by the original in-app verifier in this sample.

**Concrete fix.** On paper 1802.06024, the compact response treated two numbered formula placeholders as 12% and 14% gains. The exact quotes existed but did not contain those percentages. A new deterministic post-filter requires explicitly formatted percentages to be present in the cited quotes, allowing equivalent decimal formatting. Replaying all 29 saved findings removed both unsupported claims and zero judge-supported findings. Compact support among remaining claims rose from 8/11 to 8/9, with one newly unanswered question. The 14-passage run was unchanged. This is an in-sample regression fix. It cannot establish generalization, verify the meaning of a number or handle every numeric format. Calculated percentages absent from the text may be suppressed.

## Limits and next experiments

Only a subset of the development split was used. This is not an official QASPER leaderboard score. Unanswerable, figure-only and unmatched cases need a separate abstention benchmark. The live test covers Ask. Summaries, comparisons, research-gap generation and follow-ups have functional tests without annotated quality scores. Next, reserve fresh papers for confirmation, compare plans held constant across budgets, add expert ratings and measure recall of evidence spans on real PDFs. Include multi-document questions requiring both papers before changing the balancing strategy. Test a learned reranker against the same hybrid candidate lists and measure tail latency on an idle machine.

The raw JSON, outputs, annotations and charts stay under ignored `data/`. This report contains only aggregate results and diagnostic observations. See the [README](README.md#benchmark) for regeneration and version details.
