# Evaluation protocol: five retrieval systems on the category query set

Written before any system is scored on these labels. It fixes what we compare, how we score it and how we report it,
so the choices can't drift after we see results. A change made after scoring goes in the deviations log at the end and
is reported as exploratory.

Status: **draft**. The open items at the end must be settled before the freeze tag (`eval-protocol-v1`) is set.

## 1. Question

How do five retrieval systems compare at finding the relevant clinic visits, overall and broken down by question
type, topic area and wording?

## 2. Systems

All five are named configurations in `SYSTEMS` (`core/retrieval.py`). The code under `core/` that ranks visits is
frozen at the protocol tag. Changes that only affect where files are read from are allowed and must be logged.

### Main systems

The first four are the systems the team built and compared on 3 Dec. They form a ladder: each one adds to the one
before it. `qwen3` is added because none of the four is a meaning-based search on its own. Without it, the wording
results can't show whether lay or misspelled questions hurt keyword search more than semantic search.

| System | What it is | Learns from these labels? |
|---|---|---|
| `bm25` | Keyword baseline: BM25 on 512-word chunks, best chunk per visit | No |
| `observer_sparse` | BM25 + TF-IDF fused, synonym expansion, hand-set clinical context re-weighting | No |
| `observer_ltr` | Re-orders the top 50 `observer_sparse` candidates with the learned logistic-regression re-ranker (keyword, context and Qwen3 embedding features), with the intent guard | Yes (see 5) |
| `observer_ltr_ce` | `observer_ltr`, then the MedCPT cross-encoder re-scores its top 20: score = 0.5 x re-ranker + 0.5 x cross-encoder | Through `observer_ltr` only |
| `qwen3` | Dense (semantic) search only, with Qwen/Qwen3-Embedding-0.6B on 512-word chunks | No |

What each step of the ladder changes:

| Step | What changes | One change? |
|---|---|---|
| `bm25` → `observer_sparse` | TF-IDF fusion, synonym expansion, context re-weighting | No: 3 changes (split in the ablations below) |
| `observer_sparse` → `observer_ltr` | Learned re-ranker, Qwen3 features, intent guard | No: 3 changes (split in the ablations below) |
| `observer_ltr` → `observer_ltr_ce` | Cross-encoder on the top 20 | Yes |
| `bm25` → `qwen3` | Keyword matching replaced by embedding similarity | Yes |

The agents (rule agent, LLM agent) are out of scope. They return a short cited list, not a ranking.

### Ablations (appendix only)

These split the ladder steps that change several things at once. They are not on the main slides and carry no
p-values.

| Ablation | Compared with | What it isolates |
|---|---|---|
| `agent_sparse` (`observer_sparse` without the synonym rules) | `observer_sparse` | The hand-written synonym rules |
| `observer_ltr` without the Qwen3 features | `observer_ltr` | The semantic features inside the re-ranker |
| `observer_ltr` without the intent guard | `observer_ltr` | The denial / family / past-history guard |

The two `observer_ltr` ablations need a re-ranker fit without the Qwen3 features, and a guard switch. They reuse the
existing code, and no ranking logic changes. Each is fit exactly like `observer_ltr` (section 5).

### Fairness rules

- **One corpus.** Every system searches the same visit documents, including the diagnosis and medication header on
  each chunk.
- **Re-ranker refit on these labels only.** The committed `models/ltr.json` was trained on the earlier LLM-assisted
  key (`golden_llm.jsonl`). It is not used for any reported number.
- **Cross-encoder weight fixed in advance** at 0.5, the default (`ce_weight`), and top 20 (`ce_top`). It is not tuned
  on these labels.
- **No tuning of the label-free systems.** BM25 keeps its standard settings (k1 = 1.5, b = 0.75). The synonym rules
  and context weights stay as committed.
- **Candidate pool reported.** `observer_ltr` and `observer_ltr_ce` can only re-order the 50 candidates
  `observer_sparse` returns, so a relevant visit outside that pool can never be found. The share of relevant visits
  that reach the pool is reported (section 4).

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
- **Candidate-pool recall** (`observer_ltr`, `observer_ltr_ce`): the share of relevant visits among the 50
  candidates the re-ranker gets. It is the most these systems could ever find.

## 5. Evaluation sets

Two sets, each with its own role.

### Confirmatory: the 16 test topics (80 queries)

- This is the only place a statistical claim is made, and only for the **overall** comparison: the four planned comparisons in section 6.
- `observer_ltr` is fit on the 23 usable dev topics. Its setting C is chosen by topic-grouped 5-fold
  cross-validation on dev only. The model is scored on test once.
- `observer_ltr_ce` uses that same fitted re-ranker, with the fixed cross-encoder weight.
- `bm25`, `observer_sparse` and `qwen3` learn nothing from labels and run as frozen.

### Breakdown: all 39 usable topics (195 queries)

- Used for the per-question-type, per-topic-area and per-wording results.
- `bm25`, `observer_sparse` and `qwen3` run on every topic as they are.
- `observer_ltr` gets out-of-fold rankings, so no topic is ranked by a model that saw it:
  - Topics go into 5 folds, stratified by question type (seed 5980).
  - For each fold, the re-ranker is fit on the other 4 folds, with C chosen by an inner topic-grouped CV on those 4
    folds only.
  - The held-out fold is then ranked.
- `observer_ltr_ce` applies the fixed cross-encoder to those same out-of-fold rankings.
- The two `observer_ltr` ablations are fit with the same folds.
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

Four planned comparisons, each answering one question. The other 6 pairs of the 5 systems are shown as numbers only,
with no test.

| Comparison | Question |
|---|---|
| `observer_sparse` vs `bm25` | Do the hand-built clinical rules help? |
| `observer_ltr` vs `observer_sparse` | Does learning from labels help? |
| `observer_ltr_ce` vs `observer_ltr` | Does the cross-encoder help? |
| `qwen3` vs `bm25` | Does meaning-based search beat keyword search? |

- Each uses a paired randomization test on per-topic differences: sign flips, 10,000 permutations, two-sided
  (Smucker, Allan & Carterette, CIKM 2007).
- Holm correction across the 4 comparisons, family-wise alpha = 0.05.
- Report the mean paired difference with its bootstrap interval next to every p-value.

### Breakdowns (exploratory)

- Report each system's mean with interval, and the paired difference for each of the four planned comparisons with
  interval. There are no p-values or significance marks on cells of about 5 topics.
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

1. **Overall.** For each of the 5 systems: the mean nDCG@10 over all 39 topics with its interval, a dot per topic, and
   the random baseline. Add a table of secondary metrics and the confirmatory test-set result (16 topics), with the
   four planned comparisons and their Holm-adjusted p-values.
2. **By question type.** 8 rows x 5 systems, dot and interval, with n topics per row. Negation n = 4.
3. **By topic area.** 5 rows x 5 systems, same layout.
4. **By wording.** 5 wordings x 5 systems, paired by topic. This shows how much each system loses from clinical
   wording to lay, shorthand and misspelled wording, and whether `qwen3` loses less than `bm25`.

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
- The three ablations from section 2, overall and by question type, as paired differences with intervals.
- Candidate-pool recall for `observer_ltr` and `observer_ltr_ce`, overall and by question type.

## 9. What is not blind

- The team has seen earlier per-category results (3 Dec report, `results/2026-12-03_072036_query_types.md`). It is
  not certain which answer key produced them, and they are not part of this evaluation.
- The re-ranker's features were developed while looking at dev results on earlier answer keys.
- The synonym rules (`core/clinical.py`) last changed on 28 Nov, before the category query set existed (3 Dec), so
  they were not tuned on these topics.

## 10. Open items (settle before the freeze tag)

- [ ] Team sign-off on the proposed design in section 2 and section 6:
  - the five main systems (the four from 3 Dec plus `qwen3`);
  - the three appendix ablations;
  - the fairness rules, including the cross-encoder weight fixed at 0.5;
  - the four planned comparisons in place of all pairs.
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
