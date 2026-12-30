# Retrieval root cause analysis

Baseline commit `9dbb025` shipped dense BGE retrieval, porter-stemmed FTS5 BM25, reciprocal rank fusion (RRF) and a MiniLM cross-encoder. The [earlier results](RERANKING.md) remain intact. The comparison below uses that full Search path, including the cross-encoder. The older BGE/BM25-only system is an ablation.

## Where evidence was lost

We traced 613 human-labeled question–paragraph pairs from 304 questions across the original 96 [QASPER](https://huggingface.co/datasets/allenai/qasper) development papers. Every eligible gold paragraph had indexed text. Each row below counts distinct labeled pairs, so questions with many supporting paragraphs contribute more than once.

| Stage on the same questions | Within one paper | In a group of four |
|---|---:|---:|
| Indexed positives | 613 | 613 |
| Present in both top-40 channels | 473 | 346 |
| Dense only | 98 | 89 |
| Lexical only | 12 | 64 |
| Missing in both | 30 | 114 |
| Reached the first-stage union | 583 | 499 |
| Reached the first 32 | 561 | 427 |
| Reached the first 16 scored by MiniLM | 461 | 334 |
| Reached an actual top-five result slot | 286 | 223 |

**1. Candidate competition is worse across papers.** With three distractors, 114 labeled pairs were outside both channel lists, compared with 30 in one paper. Another 165 pooled positives were in the union but outside the 16 rescored chunks. In pooled Search, 77 of 304 top hits came from another paper. Dense and lexical results complement each other. Dropping either would remove unique evidence. SQLite computes exact cosine distances within the selected scope, so approximate nearest-neighbor error cannot explain these losses. FTS5 corpus statistics span the indexed papers even when the SQL filter narrows the visible set.

**2. Shortlisting constrains recall, but a larger window alone is ineffective.** The average per-question ceiling from the 16 candidates was 85.2% for one paper and 64.3% for four. Expanding to 32 raised the ceilings to 96.9% and 78.5%. Applying the same RRF ordering at 32 barely changed measured nDCG@10. The added candidates still competed with the same passages at the top. The released path keeps 16, avoiding extra MiniLM calls and scores.

**3. Rank-only fusion loses the strength of agreement.** If one chunk is first in the hybrid list and second in MiniLM and another is second then first, their two RRF sums are equal regardless of how large the model's score gap is. Stable sorting breaks this tie in favor of the first-stage ordering. More generally the old rank transform treats every score gap the same at a given pair of ranks. On the multilingual training question for paper 1809.01541, the pooled search led with paragraph 27 (hybrid rank 1, MiniLM logit 6.51). The new order leads with annotated paragraph 26 (hybrid rank 3, logit 7.45). The model already scored the evidence higher.

**4. Evidence coverage is a separate problem.** Baseline pooled Recall@5 was .576 on the 172 single-evidence questions versus .324 on the 132 multi-evidence questions. A five-slot list cannot cover all labels for questions with more than five positives. The earlier finding about short questions did not generalize. Across all 304, pooled recall was .466 for questions of seven words or fewer and .467 for longer ones. These are descriptive slices, not causal estimates.

**5. Some apparent misses come from the evaluation design.** Of 347 questions, 22 had only unanswerable annotations, 12 had figure-only evidence, eight lacked supporting evidence and one had no matching body text. These 43 were excluded before ranking. A paper's paragraphs are logical pages. The benchmark bypasses PDF decoding and may miss extraction issues such as scrambled columns. Only the source paper has annotations and other papers can contain reasonable answers. Previous metrics collapse repeated paragraph IDs before cutting off at K. In 89 single and 68 pooled cases the first 16 chunks contained repeated paragraph IDs. We also scored real display slots, giving each paragraph credit once without moving lower results up.

## What changed

The candidate was fixed using the first 96 papers, before scoring outcomes for the next 48. We chose a local adjustment with a hard coverage guarantee. Keep RRF's five leading chunks and reorder only those five by

```text
MiniLM logit − 0.5 × ln(one-based hybrid rank)
```

Here hybrid rank means the position before the neural stage. The second term favors early hybrid matches when neural scores are close. The coefficient is specific to this model's score scale. A replacement model should be recalibrated. The ordered tail and the top-five and top-ten sets are invariant, including when a paper has multiple chunks on one page. This improves **ordering**, not evidence recall.

### Alternatives on the original 304 questions

| Policy | One-paper nDCG@10 | Four-paper nDCG@10 | One-paper R@5 | Four-paper R@5 |
|---|---:|---:|---:|---:|
| Original hybrid only | .494 | .380 | .542 | .433 |
| Shipped RRF, depth 16 | .519 | .404 | .590 | .466 |
| RRF, depth 32 | .520 | .408 | .588 | .464 |
| Neural scores only, depth 16 | .536 | .411 | .576 | .453 |
| Log prior 0.5, all 16 | .541 | .419 | .591 | .464 |
| Log prior 0.5, all 32 | .545 | .423 | .598 | .464 |
| Adjacent-page support, depth 32, prior 0.5 | .549 | .433 | .597 | .464 |
| **Log prior 0.5, leading five** | **.542** | **.422** | **.590** | **.466** |

We tested raw logits with prior weights 0, 0.5, 1, 2 and 4 at depths 16 and 32, alternative promotions within ten, five-slot bands and a nearby-page boost. The neighborhood variant added 30% of the strongest positive adjusted score above −5 on a different page one or two positions away in the same paper, discounted by distance. It performed well on this paragraph-based benchmark but required scoring up to twice as many pairs, lost some pooled recall and relied on a proximity assumption that may not transfer to physical pages. The selected change kept the same model workload and guaranteed coverage at both cutoffs. The entire comparison grid is in the local summary.

## Paired verification

Each cell shows shipped Search → new Search. Precision@1 is the fraction of questions whose first result is annotated as relevant. Metrics average questions equally, counting a paragraph only once. MRR and nDCG use cutoff 10. The interval is the paired 95% percentile range for the nDCG change from 5,000 resamples of four-paper groups with seed 1729.

| Cohort | Scope | Precision@1 | MRR@10 | nDCG@10 | Δ nDCG interval |
|---|---|---:|---:|---:|---:|
| Existing 304 | One | .329 → .375 | .500 → .534 | .519 → .542 | +.010 to +.036 |
| Existing 304 | Four | .253 → .289 | .400 → .428 | .404 → .422 | +.005 to +.032 |
| Fresh 144 | One | .278 → .313 | .464 → .483 | .499 → .511 | −.004 to +.027 |
| Fresh 144 | Four | .222 → .243 | .356 → .362 | .372 → .376 | −.006 to +.018 |
| All 448 | One | .313 → .355 | .488 → .518 | .513 → .532 | +.009 to +.029 |
| All 448 | Four | .243 → .275 | .386 → .407 | .394 → .408 | +.004 to +.024 |

The fresh cohort uses the next 48 papers in the same shuffled QASPER development split. Both fresh estimates are positive, but their intervals include zero. Combined intervals include the selection set and are descriptive. The experiment does not establish a statistically conclusive gain on a new population. There are individual regressions. Across 448 questions, 36 first hits improved and 17 were lost in single-paper search. The pooled figures were 24 gains and 10 losses.

Combined recall at five stayed .593 for one paper and .460 for four. At ten it stayed .754 and .582. Counting actual display slots instead of collapsing duplicates gave nDCG@10 of .511 → .530 and .393 → .406. This rules out duplicate collapsing as the explanation for the ranking change.

### Reproducibility and scope

- The [original evaluation](EVALUATION.md) describes the licensed data, deterministic sampling, ground truth and normalization. The trace command runs real ingestion of logical pages, exact dense search, FTS5, fusion and local cross-encoder inference. It saves chunk IDs, channel ranks, raw text and model scores only in ignored storage. It reuses identical query–passage scores between scopes and sorts by length to reduce padding. The original top-40 paragraph sequences matched all 608 archived runs when replaying the original ordering.
- All 896 query/scope pairs were checked for unchanged top-five membership and tail order, and the application ordering was checked against the experimental formula. The previous Ask trial explicitly requests legacy fusion to keep its reproduction stable.
- Normal 16-candidate inference independently reproduced all 24 sampled query/scope rankings under each policy, including passage text, paper ID and page. Median warm search plus reranking was 481 ms before and 478 ms after. Both use the same model and batch size. This small timing check supports no claim of a speedup.
- The improvement applies to Search with MiniLM enabled. Hybrid-only fallback, the Gemini planner, balanced Ask retrieval, summaries, comparisons, gap analysis and citation verification remain unchanged. The [previous controlled Ask test](RERANKING.md) found that reranking its context did not improve faithfulness. This study makes no claim of improved answer quality.
- Remaining limits include evidence outside the 16-candidate shortlist, competing papers under ambiguous queries, multi-paragraph answer coverage and extraction quality. A defensible follow-up would require annotated multi-paper questions and physical PDF evidence to validate any broader context expansion.

[Reproduction commands](docs/benchmarks.md#retrieval-root-cause-analysis)
