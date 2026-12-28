# ResearchX retrieval and answer audit

**Keep MiniLM-L6 as the default.** The updated first stage improved nDCG@10 and Recall@10 in both scopes. With L6, single-paper nDCG@10 rose from .5266 to .5465 and Recall@10 from .7073 to .7569. The pooled change remains uncertain. L12 is an optional single-paper experiment. Ask showed no clear faithfulness improvement.

## What changed

- The old FTS5 query filtered rows by paper, while its document frequencies and average length still described the whole session. The same question could score differently after importing an unrelated paper. The new BM25 index computes both statistics inside the selected scope. It uses k1 1.2, b 0.2, English stemming, question stopwords, hyphenated compounds and their components. It retains Unicode letters and single-character terms. The stop list remains English-specific.
- Indexing no longer writes a redundant FTS table. A failure during lexical publication rolls back both SQLite rows and the staged postings under the session lock. A regression test raises after the postings have been written, retries with a different dimension, and checks both indexes.
- BGE-small now gets a retrieval instruction on questions. Length-sorted passage batches are restored to input order before insertion. Dense and sparse channels each return up to 80 candidates, previously 40. Fusion still uses reciprocal ranks with constant 20 and a 0.8 repeat-page discount. Chunks stay at 1,050 characters with target overlap 160.
- The original Ask planner remains in place. Adding the raw follow-up as another equally weighted search could reintroduce unresolved references. No evidence from this run supports changing that behavior. The Search cross-encoder is separate from Ask.
- Citation matching accepts typographic variants but returns a contiguous substring of the stored passage. It never appends inferred headings to quoted text. Stored text has normalized PDF ligatures, line breaks and whitespace. This is a provenance check, not a guarantee that a statement follows from its quote.

## Study design

This is a repeat evaluation of a previously examined QASPER development slice, **not a fresh holdout**. See [dataset and license](README.md#benchmark) and [the earlier RCA](RETRIEVAL_RCA.md). The checksum-pinned v0.3 loader sorts paper IDs and shuffles with seed 1729. Positions 224 through 279 contain 56 papers, 198 eligible questions and 405 evidence pairs. Answerable annotations contribute a union of exact whitespace-normalized paragraph matches. Missing evidence and unanswerable cases are excluded. Paragraph numbers serve as logical pages, so PDF extraction and real page boundaries are outside this benchmark.

The reference imports the actual package from Git tree `815ccc1996cf794fcaf78b2ec4bed3dd50963599`. Each consecutive group of four papers forms a session. Each question runs once scoped to its paper and once against all four papers. No headings, paper titles or answer labels enter Search. The comparison measures these complete configurations.

| Arm | First stage | Neural pass |
|---|---|---|
| Old hybrid | Original BGE + FTS5 | None |
| Old L6 | Original BGE + FTS5 | Original unsorted MiniLM-L6 over 16, reciprocal-rank fusion and lead-five adjustment |
| Hybrid | Updated BGE + scoped BM25 | None |
| L6 | Updated hybrid | Length-sorted L6 over 16, same fusion and lead-five adjustment |
| L12 | Updated hybrid | Length-sorted MiniLM-L12 over 32, 75% standardized logits and 25% standardized negative log rank |

The L6 and L12 comparison changes model, depth and fusion together. The first-stage comparison is also a bundle. Neither isolates the causal contribution of an individual parameter. L6 uses four threads, L12 and the current embedder use up to eight. The ONNX snapshots for Xenova L6 and L12 were `a09144355adeed5f58c8ed011d209bf8ee5a1fec` and `42a4a787e30451cf9dbd09080c2a5b8dde332c1e`. BGE-small uses the snapshot in the README. Check local model revisions before comparing runs.

## Search results

The primary measure is mean nDCG@10 on unique (paper, paragraph) pairs. Other rank metrics use the same deduplication. Slot nDCG@10 preserves duplicate display positions and gives repeated evidence no extra gain. Missing hits count as zero. Paired percentile intervals use 5,000 resamples of the 14 four-paper groups with seed 1729, weighting questions equally. Intervals are exploratory and unadjusted for multiple comparisons. Median times include query retrieval and any scoring, excluding model loading and ingestion. CPU contention from other evaluations and fixed run order make timings indicative only.

| Scope | Arm | P@1 | P@5 | R@5 | R@10 | MRR@10 | nDCG@10 | Slot nDCG | Median ms |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Single | Old hybrid | .2980 | .1707 | .5425 | .7076 | .4722 | .4854 | .4853 | 18.6 |
| Single | Hybrid | .3535 | .1838 | .5852 | .7439 | .5122 | .5198 | .5198 | 20.3 |
| Single | Old L6 | .3788 | .1818 | .5844 | .7073 | .5297 | .5266 | .5260 | 842.7 |
| Single | **L6** | .3737 | .1899 | .6145 | .7569 | .5354 | **.5465** | .5437 | 784.4 |
| Single | L12 | .3838 | .1828 | .5951 | .7441 | .5412 | .5440 | .5425 | 1828.9 |
| Pool | Old hybrid | .2172 | .1394 | .4378 | .5901 | .3726 | .3825 | .3801 | 19.4 |
| Pool | Hybrid | .2778 | .1485 | .4759 | .6197 | .4143 | .4192 | .4190 | 19.7 |
| Pool | Old L6 | .2980 | .1576 | .5071 | .6026 | .4378 | .4364 | .4361 | 802.5 |
| Pool | **L6** | .2879 | .1586 | .5111 | .6143 | .4351 | **.4376** | .4357 | 816.6 |
| Pool | L12 | .2828 | .1535 | .4917 | .5986 | .4239 | .4291 | .4270 | 2043.6 |

### Paired 95% intervals for differences

| Change | Single nDCG@10 | Pool nDCG@10 | Single R@10 | Pool R@10 |
|---|---|---|---|---|
| Hybrid vs old hybrid | [.0146, .0536] | [.0136, .0638] | [.0121, .0614] | [.0070, .0503] |
| L6 vs old L6 | [.0057, .0366] | [-.0093, .0117] | [.0239, .0771] | [-.0090, .0326] |
| L6 vs hybrid | [.0119, .0409] | [-.0023, .0390] | [-.0131, .0383] | [-.0284, .0163] |
| L12 vs L6 | [-.0152, .0087] | [-.0213, .0045] | [-.0441, .0109] | [-.0428, .0109] |

**Tradeoffs.** L6 improves the single-paper ranking, including Recall@5 vs old L6 (interval [.0041, .0590]). Its first hit is slightly less often correct in both scopes. In pools, L6 increases Recall@5 over hybrid alone (interval [.0057, .0688]), but hybrid alone has slightly higher Recall@10. Pooled MRR and slot nDCG fall slightly against old L6. The primary pooled interval includes both small losses and gains. Do not infer equivalence. Narrowing the paper selection remains useful when the intended paper is known.

L12 improves single-paper nDCG over old L6 (interval [.0031, .0296]) but fails to establish an advantage over the new L6. Its median scoring path takes more than twice as long. L6 remains the default for either scope. The UI offers L12 only for a single paper and hybrid-only search for both scopes.

## Ask faithfulness

The first eligible question of every third eligible paper in the slice, capped at 16, goes through the full single-paper Ask pipeline for both versions. Execution order alternates. Each arm independently plans queries, retrieves up to 14 passages, writes findings and applies its own quote, review and percentage checks. This captures provider variation as well as retrieval changes.

The writer and reviewer use `gemini-3.1-flash-lite`. A separate `gemini-3.5-flash-lite` judge sees shuffled claims, questions, reference answers and cited passages without model labels. It checks whether every detail is supported by the cited passages and whether the claim addresses the question. The judge uses provider-fixed sampling settings. The scorer also verifies that every quoted substring belongs to a recorded passage on the given page. A fully supported answer must contain at least one finding. A grounded answer needs at least one finding judged both supported and relevant. Neither metric measures completeness.

| Metric | Original Ask | Updated Ask |
|---|---:|---:|
| Questions answered | 16/16 | 15/16 |
| Findings judged supported | 30/31 (96.8%) | 32/32 (100%) |
| Findings judged relevant | 24/31 (77.4%) | 25/32 (78.1%) |
| Fully supported answers | 15/16 | 15/16 |
| Answers with a supported, relevant finding | 14/16 | 13/16 |
| Citations matching source page and substring | 40/40 | 36/36 |
| Context precision@14 | .1071 | .1116 |
| Context recall@14 | .8625 | .9250 |
| Mean tokens per completed call | 3,199 | 3,217 |
| Mean seconds per completed call | 34.2 | 18.7 |

The higher claim support fraction **does not establish a faithfulness gain**. One original claim about a supervised baseline in paper 1603.01514 was flagged as unsupported. The reason appears to concern which baseline was asked about. The passage actually describes the stated procedure. The table preserves the blind grade. Reclassifying that one finding as supported would tie the two versions on claim support. Automated labels can conflate entailment with relevance.

The updated system withheld its sole draft finding on a question about characters in paper 1910.08293. The original answer cited both the training subset and the larger population. The new planner included BERT vocabulary searches even though the relevant characters were people in TV shows. The trace records one rejected finding, but cannot distinguish quote rejection from model review or the percentage guard. These observations argue for evaluating ambiguous terms and abstentions explicitly before changing the planner.

Context precision counts unique gold hits in 14 slots. The average precision is low in part because few paragraphs are labeled for each question. Tokens and times cover completed planner, writer and verification calls, excluding ingestion, failed attempts outside those calls and the separate judge (25,983 tokens). Two provider interruptions required resuming at the first missing answer. Service latency varied substantially. No speedup is inferred. Sixteen questions and correlated findings are too few for a reliable quality comparison.

## Reproduction and limits

Follow the [benchmark commands](README.md#benchmark). Search stores per-question rankings, group IDs, scope, timing and metrics. The scorer recomputes metrics from the saved rankings and rejects missing pairs, duplicate observations or invalid scopes. Ask stores each answer, plan, context pages, timing, token counts and a digest-bound audit under ignored local data paths. Use a fresh output directory when changing the code or models. Hosted model results can vary even for identical requests.

Earlier scratch results used a replica with newer normalization and sorted baseline batches. They reported single/pool flat hybrid nDCG of .5183/.4215 and L12 of .5456/.4293. The higher section-aware values (.5301/.4306 hybrid, .5526/.4408 L12) relied on supplied QASPER section metadata. They cannot establish a gain on actual PDF uploads. Heading detection now splits at mid-page transitions and carries the last heading forward. It remains opt-in pending evaluation with real PDFs. Previous experiment files and reports remain separate.

A four-paper pool with one labeled source is a distractor task. It does not evaluate cross-paper synthesis or exhaustively label valid evidence in other papers. Future work should use unseen documents with page-level evidence, deliberately ambiguous names, unanswerable questions and independent human judgments of completeness and entailment.
