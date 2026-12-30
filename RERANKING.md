# Reranking and faithfulness experiments

This follow-up uses the [existing QASPER v0.3 benchmark](EVALUATION.md) and the same question IDs, paragraph evidence rules and seed. The baseline is the hybrid Search and verified Ask pipeline at `467645c`. All original ordered top-40 chunk rankings matched for 133 questions in two scopes before the new experiments.

## Search decision

**Ship rank fusion in Search.** Rerank the first 16 chunks with the MS MARCO MiniLM-L6 cross-encoder, then combine its order with the initial hybrid order using equal reciprocal rank weights and rank constant 20. First-stage order breaks ties. Keep the remaining candidates in order. The UI displays ten passages. This runs locally, preserves citation metadata and adds a median of roughly half a second. The radio control *(previously a checkbox)* restores fast hybrid search. If the model cannot load or score, Search warns and returns the hybrid list.

The primary outcome was mean nDCG@10. We also checked Recall@5 for regressions. The original sample favored fusion because nDCG intervals excluded zero and Recall@5 improved in both scopes. Pure neural ranking scored higher on nDCG, but lost pooled Recall@5 on the original set (.444 to .434). The additional cohort comprised the next 48 papers in the same seeded shuffle. Its 171 eligible questions were separate from the 133 used to select fusion. Both cohorts come from the development split. This is a replication within that split, not an official test-set result.

### Primary comparison

| Questions | Scope | Hybrid → fused nDCG@10 | Paired Δ interval | Hybrid → fused Recall@5 |
|---|---|---:|---:|---:|
| Original 133 | One | .498 → .531 | +.010 to +.053 | .546 → .577 |
| Original 133 | Four | .383 → .405 | +.004 to +.037 | .444 → .472 |
| Additional 171 | One | .490 → .510 | −.005 to +.043 | .540 → .599 |
| Additional 171 | Four | .377 → .404 | +.002 to +.053 | .425 → .462 |
| Combined 304 | One | .494 → .519 | +.008 to +.041 | .542 → .590 |
| Combined 304 | Four | .380 → .404 | +.008 to +.041 | .433 → .466 |

Intervals are 95% paired percentile bootstrap ranges using 5,000 resamples of four-paper groups, retaining within-group pairing. Combined Recall@5 differences had intervals of +.019 to +.077 and +.007 to +.058 respectively. The additional single-paper nDCG interval includes zero. Combined intervals include the selection cohort, so they are descriptive. Multiple comparisons and incomplete relevance labels limit certainty.

### All retrieval strategies

304 questions × two scopes × five rankings. All strategies use the same BGE model and 1,050/160 splitter. Rewrite removes common question filler and adds fixed scholarly synonyms for dataset, baseline, metric, limitation and model terms. Dual runs the original and rewrite through the existing multi-query fusion. No answer text enters rewriting. Raw search and the two rewrite arms are timed separately. Cross and fusion share one inference over cached candidates (batch size eight). Their reported time sums the measured first-stage search and scoring, excluding model startup, disk replay and final sorting. Timing varies with other local workloads.

| Scope | Ranking | P@1 | P@5 | Recall@5 | Recall@10 | MRR@10 | nDCG@10 | Median ms |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| One | Hybrid | .299 | .175 | .542 | .732 | .471 | .494 | 8.5 |
| One | Rewrite | .270 | .174 | .524 | .720 | .450 | .476 | 7.7 |
| One | Dual | .276 | .180 | .560 | .736 | .464 | .491 | 13.7 |
| One | Cross only | .372 | .186 | .576 | .738 | .531 | .536 | 503 |
| One | **Fusion** | .329 | .189 | .590 | .755 | .500 | .519 | 503 |
| Four | Hybrid | .224 | .138 | .433 | .571 | .371 | .380 | 8.7 |
| Four | Rewrite | .178 | .132 | .413 | .543 | .335 | .347 | 7.9 |
| Four | Dual | .201 | .138 | .428 | .562 | .363 | .369 | 14.6 |
| Four | Cross only | .280 | .143 | .453 | .571 | .418 | .411 | 497 |
| Four | **Fusion** | .253 | .147 | .466 | .591 | .400 | .404 | 497 |

Removing words can discard useful context, and generic expansions can favor other papers. Both rewrite variants lowered combined nDCG. The neural stage cannot recover evidence missing from the first 16 candidates. Rank fusion trades some first-hit accuracy for better top-five evidence coverage compared with neural order alone. This experiment measures passage search only. Multi-paper answer synthesis has a different, balanced candidate order.

## Ask experiments

The generation sample uses the first eligible question on every third paper among the original 48. It includes the eight previously recorded baseline answers plus eight new baseline runs. For each question, reuse one Gemini plan, one single-paper index and the same source text across arms. Verify that replayed paragraph order matches saved contexts. The original eight baseline answers passed the percentage guard unchanged in the previous replay. The new questions use it directly.

### Query planning on 16 questions

| Queries supplied to balanced retrieval | Recall@5 | nDCG@10 | Recall@14 |
|---|---:|---:|---:|
| Raw question | .300 | .417 | .602 |
| Gemini standalone rewrite | .301 | .408 | .747 |
| Original plus Gemini plan | .378 | .425 | .706 |
| Existing Gemini plan | .393 | .418 | .675 |
| Existing plan then neural rank fusion | .365 | .451 | .717 |

Recall here uses unique paragraph IDs among the top 14 supplied chunks. The standalone rewrite reached the most gold paragraphs at 14 yet dropped early accuracy. The reranked plan gained nDCG and lost some early recall. This small diagnostic study provides no basis to replace the current follow-up planner.

### Answer quality

The writer and reviewer use Gemini 3.1 Flash-Lite. A separate Gemini 3.5 Flash-Lite grades the two arms together for each question with order randomized and profile labels hidden. Support requires all factual details in the finding to follow from the cited passages. Relevance requires a direct answer or necessary reasoning. The judge also sees references for relevance. The same baseline is graded afresh in each pair, so compare within rows. Coverage counts questions with a finding. Fully supported counts nonempty answers for which every finding passed.

| Paired experiment | Supported findings | Relevant findings | Coverage | Fully supported answers |
|---|---:|---:|---:|---:|
| Baseline → focused writing | 31/35 → 29/32 | 26/35 → 23/32 | 16 → 15 | 12 → 12 |
| Baseline → citation-based editing | 26/35 → 26/35 | 29/35 → 29/35 | 16 → 16 | 12 → 12 |
| Baseline → reranked passages | 28/35 → 26/35 | 29/35 → 29/35 | 16 → 15 | 12 → 11 |

**Keep Ask unchanged.** The focused prompt selected evidence first and discouraged speculation. Its per-finding support rate rose from 88.6% to 90.6%, but it returned fewer supported findings and lost a whole answer. Citation-based revision gave the model only the original question formulation from the plan, findings and quotes. It could narrow or remove statements without changing the citation. It made no measured difference to support. Reranking changed the order and sometimes the membership of the context by rescoring the first 16 planned results against the raw question and passing 14 to the unchanged writer. The aggregate support and answer count both fell.

The judge gave the same baseline 26–31 supported findings across comparison batches, a larger spread than any observed change. It consistently marked 12 of 16 baseline answers fully supported. This is a small model-judged pilot with correlated findings and stochastic generation. No quality gain in faithfulness has been demonstrated. A better next experiment would freeze independent human claim labels and separately measure omissions, false assertions and abstentions, including unanswerable questions. Until then the existing quotation checks, reviewer and percentage guard remain in effect.

[Reproduction instructions](docs/benchmarks.md#reproduce-the-reranking-and-faithfulness-comparison) · [Original evaluation](EVALUATION.md)
