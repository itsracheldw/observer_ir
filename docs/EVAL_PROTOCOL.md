# Evaluation protocol: four retrieval systems on the category query set

Written before any system is scored on these labels. It fixes what we compare, how we score it and how we report it,
so the choices can't drift after we see results. A change made after scoring goes in the deviations log at the end and
is reported as exploratory.

Status: **draft**. The open items at the end must be settled before the freeze tag (`eval-protocol-v1`) is set.

## 1. Question

How do four retrieval systems compare at finding the relevant clinic visits, overall and broken down by question
type, topic area and wording?

## 2. Systems

All four are named configurations in `SYSTEMS` (`core/retrieval.py`). The code under `core/` that ranks visits is
frozen at the protocol tag. Changes that only affect where files are read from are allowed and must be logged.

| System | What it is | Learns from these labels? |
|---|---|---|
| `bm25` | Keyword baseline: BM25 on 512-word chunks, best chunk per visit | No |
| `qwen3` | Dense (semantic) search with Qwen/Qwen3-Embedding-0.6B | No |
| `observer_sparse` | BM25 + TF-IDF fused, synonym expansion, hand-set clinical context re-ranking | No |
| `observer_ltr` | `observer_sparse` candidates re-ranked by the learned logistic-regression re-ranker, with the intent guard | Yes (see 5) |

The agents (rule agent, LLM agent) are out of scope. They return a short cited list, not a ranking.

The Qwen3 model revision, package versions (`requirements.lock`) and the data fingerprint are recorded in every
report.

## 3. Data and labels

- **Corpus:** the local Observer export, 104 visits, notes plus transcripts, loaded by `core/data.py`. Every system
  searches the same visit documents. The data fingerprint is recorded with each run.
- **Queries:** `data/category_queries.csv`, 200 queries = 40 topics x 5 wordings. Each topic is one information need.
  It sits in exactly one cell of the 8 question types x 5 topic areas grid (one topic per cell).
- **Labels:** `query_visit_labels.csv` (SHA-256 `ca58bced337756f1b3cf5b22b5e5b4b08734bcd78bfc3d72b1eb477989f1deea`).
  Every query is judged against all 104 visits: 1 = relevant, 0 = not relevant, -1 = unsure. All five wordings of a
  topic share one label set. Judging every visit means there is no pooling bias towards any system.
- **Split** (fixed in the query file, by topic): dev 24 topics, test 16 topics (2 per question type).

### Excluded topics (fixed now)

- **Topics with no relevant visit are excluded.** nDCG, AP and recall are undefined without one. Today that is
  **NEG03** (dev), so Negation has 4 topics instead of 5 and the slides show n = 4 for it. 39 topics are usable, 16
  of them in test.
- **Topics with one relevant visit stay in.** These are ABB02, MED03, RAR04 (dev) and RAR05 (test). Their scores are
  all-or-nothing, so the robustness check in section 8 repeats every result without them.
- No other topic is removed for any reason after scoring.

### Unsure labels

- **Primary:** condensed lists. Unsure visits are removed from each ranking before scoring, so a system is neither
  rewarded nor penalized for them (Sakai, SIGIR 2007).
- **Sensitivity:** unsure counted as relevant, and unsure counted as not relevant (section 8).

## 4. Metrics

Relevance is binary (gain 1 for label 1). R = number of relevant visits for the query.

- **Primary: nDCG@10.** DCG uses a log2(rank + 1) discount, and ideal DCG uses min(R, 10) relevant visits. This is
  the current `eval/metrics.py` definition.
- **Secondary:**
  - Average precision (AP) over the full ranking.
  - R-precision: precision at rank R, which adjusts for how many visits are relevant.
  - P@10.
  - Recall@10: it can't reach 1 when R > 10, so it is reported but not ranked on.
  - MRR.
- **Depth:** each system is asked for up to all 104 visits. Keyword systems only return visits that share a word with
  the query. Relevant visits a system doesn't return count as missed (the trec_eval convention). No visits are
  appended to fill a ranking.
- **Random baseline:** the expected score of a uniformly random order of the (condensed) 104 visits, per query,
  estimated from 1,000 shuffles (seed 5980). It is shown on every chart. It matters because R ranges from 1 to 76:
  on a topic with 76 relevant visits, random order already scores high.

## 5. Evaluation sets

Two sets, each with its own role.

### Confirmatory: the 16 test topics (80 queries)

- This is the only place a statistical claim is made, and only for the **overall** comparison of the four systems.
- `observer_ltr` is fit on the 23 usable dev topics. Its setting C is chosen by topic-grouped 5-fold
  cross-validation on dev only. The model is scored on test once.
- The other three systems learn nothing from labels and run as frozen.

### Breakdown: all 39 usable topics (195 queries)

- Used for the per-question-type, per-topic-area and per-wording results.
- `bm25`, `qwen3` and `observer_sparse` run on every topic as they are.
- `observer_ltr` gets out-of-fold rankings, so no topic is ranked by a model that saw it:
  - Topics go into 5 folds, stratified by question type (seed 5980).
  - For each fold, the re-ranker is fit on the other 4 folds, with C chosen by an inner topic-grouped CV on those 4
    folds only.
  - The held-out fold is then ranked.
- This gives about 5 topics per question type, 8 per topic area and 39 per wording, instead of 2, 2-5 and 16 on test
  alone.

## 6. Analysis

**The unit is the topic, not the query.** The five wordings of a topic share labels and are not independent samples.

### Aggregation

1. Score each query.
2. Overall, question type and topic area: average the 5 wordings into one topic score, then average topics. Each
   topic weighs the same.
3. Wording: average each wording over topics. Every topic has all 5 wordings, so wording comparisons are paired by
   topic.

### Intervals

95% percentile bootstrap that resamples **topics**: 10,000 resamples, seed 5980. For wording, the topic is the
resampled unit and its 5 wordings move together.

### System comparisons (confirmatory, overall nDCG@10)

- Use a paired randomization test on per-topic differences: sign flips, 10,000 permutations, two-sided (Smucker,
  Allan & Carterette, CIKM 2007).
- Run all 6 pairs of systems with a Holm correction, family-wise alpha = 0.05.
- Report the mean paired difference with its bootstrap interval next to every p-value.

### Breakdowns (exploratory)

- Report each system's mean with interval, and the paired difference from `bm25` with interval. There are no
  p-values or significance marks on cells of about 5 topics.
- Comparing systems **within** a question type or topic area is paired (same topics), so it is the better-supported
  reading.
- Comparing question types or topic areas **against each other** is weak. Each one is a different, small set of
  topics, so a hard question type and a hard topic look the same.
- Category x topic area has one topic per cell, so their interaction can't be estimated. It is not reported.

### Power

- The confirmatory set has 16 topics. We report the smallest paired difference the test could detect at 80% power,
  estimated from the observed spread.
- A difference that is not significant is reported as "no clear difference", not "no difference".

## 7. Outputs (four slides)

1. **Overall.** For each system: the mean nDCG@10 over all 39 topics with its interval, a dot per topic, and the
   random baseline. Add a table of secondary metrics and the confirmatory test-set result (16 topics) with Holm-adjusted
   p-values.
2. **By question type.** 8 rows x 4 systems, dot and interval, with n topics per row. Negation n = 4.
3. **By topic area.** 5 rows x 4 systems, same layout.
4. **By wording.** 5 wordings x 4 systems, paired by topic. This shows how much each system loses from clinical
   wording to lay, shorthand and misspelled wording.

Every slide carries:
- one headline sentence;
- the n behind it;
- a footnote: "95% topic-level bootstrap intervals; breakdowns are exploratory".

Reports and charts hold visit IDs and numbers only, never note or transcript text.

## 8. Robustness checks (reported in an appendix)

- Unsure labels counted as relevant, then as not relevant.
- Every result without the four one-relevant-visit topics.
- The test-set-only breakdown (16 topics), to show it agrees with the 39-topic breakdown or where it doesn't.
- Secondary metrics in place of nDCG@10, for each slide.

## 9. What is not blind

- The team has seen earlier per-category results (3 Dec report, `results/2026-12-03_072036_query_types.md`). It is
  not certain which answer key produced them, and they are not part of this evaluation.
- The re-ranker's features were developed while looking at dev results on earlier answer keys.
- The synonym rules (`core/clinical.py`) last changed on 28 Nov, before the category query set existed (3 Dec), so
  they were not tuned on these topics.

## 10. Open items (settle before the freeze tag)

- [ ] Confirm the four systems in section 2. The alternative is `observer_ltr_ce` in place of `qwen3`.
- [ ] Confirm that -1 means "unsure".
- [ ] Confirm that NEG03 having no relevant visit is correct and not a labeling slip. If it is relabeled, it returns
      to the evaluation and section 3 is updated before the freeze.
- [ ] Label provenance: who labeled, what they looked at (notes, transcripts, other tables), and whether PennChat or
      another model assisted.
- [ ] Optional: a second annotator labels about 8 topics (one per question type) against all 104 visits, reported as
      Cohen's kappa.
- [ ] Confirm the data folder for the run and record its fingerprint.

## Deviations log

Each change made after the freeze tag: date, what changed, why, and whether results had been seen.

| Date | Change | Reason | Results seen before? |
|---|---|---|---|

## References

- Sakai, T. (2007). Alternatives to Bpref. *SIGIR 2007*.
- Smucker, M. D., Allan, J., & Carterette, B. (2007). A comparison of statistical significance tests for information
  retrieval evaluation. *CIKM 2007*.
