# Evaluation protocol: comparing retrieval models on clinic-visit data

Written before any model is scored on these labels. It fixes the data, the models, the metrics, the statistics and the
outputs, so the choices can't drift after we see results. A change made after scoring goes in the deviations log
(section 8) and is reported as exploratory.

Status: **draft**. The open decisions (section 7) must be settled before the freeze tag `eval-protocol-v1` is set.
The tag marks the commit whose code produces every reported number.

---

## 1. Aims

### 1.1 Research questions

How well do five retrieval approaches find the clinic visits that answer a researcher's question? How does that
change with:
1. the **question type** (8 types, e.g. negation, abbreviations, inferential);
2. the **topic area** (5 areas, e.g. symptoms, medications);
3. the **wording** (5 ways of asking the same thing, e.g. clinical, lay, misspelled)?

### 1.2 Planned comparisons

Each of these isolates one design factor (section 3.2):

| ID | Comparison | Question |
|---|---|---|
| C1 | S2 vs S1 | Does clinical knowledge (vocabularies, negation and context handling) help keyword search? |
| C2 | S3 vs S1 | Does meaning-based (dense) search beat keyword search? |
| C3 | S4 vs S1 | Does adding dense search to keyword search help? |
| C4 | S4 vs S3 | Does adding keyword search to dense search help? |
| C5 | S5 vs S4 | Does a cross-encoder, reading question and passage together, improve the ranking? |

### 1.3 Expectations stated in advance

These are written down so they can't be invented after the fact. They are **not** tested formally.

- **Wording:** S3 loses less than S1 from clinical to lay and misspelled wording.
- **Negation, abbreviations and shorthand:** S2 gains most over S1.
- **Long or ambiguous and inferential questions:** S5 gains most over S4.

---

## 2. Data

### 2.1 Corpus

- **Source:** the Observer project export (OMOP tables) from Dr. Kevin Johnson's lab, kept only on approved storage
  (local disk, or the Penn-managed Google Drive and Colab). It is never committed.
- **Layout:**
  - `Data/Tables/`: one CSV per table, described in `observer_data_dic_tables_and_cols.xlsx`.
  - `Data/Transcripts/`: one CSV per visit, named `<visit_occurrence_id>.csv`.
- **Unit:** the visit (`visit_occurrence_id`). There are 104 visits from 101 patients. 94 have clinic notes and
  transcripts; 10 have only a transcript.
- **Tables used:**
  - `visit_occurrence`, `person`
  - `note`
  - `condition_occurrence` (diagnoses, ICD-10)
  - `drug_exposure`
  - `procedure_occurrence` (referrals, immunizations, imaging)
  - `measurement` (blood pressure)
  - the visit transcript

  Other tables in the export (observations, labs, surveys) are not used (open decision 7.5).
- **Fingerprint:** the data fingerprint from `scripts/check_setup.py` is recorded with every run. A run on different
  data is not comparable.

### 2.2 Queries

- **File:** `data/category_queries.csv` (SHA-256 `6f8423e1a6eecb3a7617a80811490531032cdfd4fdd98a6b7b25ef9bcc228413`).
- **Design:** 200 queries = 40 topics x 5 wordings.
  - A topic is one information need, e.g. PLN01, chest pain.
  - The 40 topics fill an 8 question type x 5 topic area grid, one topic per cell.
  - Each topic is asked in 5 wordings: clinical, lay, long sentence, shorthand and misspelling.
- How the queries were written, including whether any model's output was looked at, is recorded before the freeze
  (open decision 7.3).

### 2.3 Relevance labels

- **File:** `query_visit_labels.csv` (SHA-256 `ca58bced337756f1b3cf5b22b5e5b4b08734bcd78bfc3d72b1eb477989f1deea`).
- **Judging:** every query was judged against **all 104 visits**: 1 = relevant, 0 = not relevant, -1 = unsure.
  - Judging every visit means there is no pooling bias: no model's output decided which visits were judged.
  - All 5 wordings of a topic share one label set.
- **Provenance:** who labeled, what they looked at and whether a model assisted are recorded here before the freeze
  (open decision 7.3).
- **Unsure labels:** handled as described in section 4.1.

### 2.4 Exclusions (fixed now)

- **Topics with no relevant visit are excluded,** because nDCG, AP and recall are undefined without one. Today that is
  **NEG03**. Negation therefore has 4 topics, and the analysis uses 39 topics (195 queries).
- **Topics with one relevant visit stay in.** These are ABB02, MED03, RAR04 and RAR05. Their scores are
  all-or-nothing, so section 4.4 repeats every result without them.
- No topic or query is removed for any other reason after scoring.

### 2.5 Split

- The query file fixes a split by topic: dev 24 topics, test 16 topics (2 per question type).
- No main model learns from labels (section 3), so the main analysis uses **all 39 topics**.
- The split is used for two things only:
  - the supervised appendix model, which is fit on dev and scored on test;
  - the sensitivity sweeps in section 4.4, which are run on dev only and never change a main model.

---

## 3. Methods

### 3.1 Shared pipeline

Every model gets exactly the same input. The models differ only in how they score it.

1. **Visit document.** One function builds each visit's text and every model uses it:
   - **Note passages:** the visit's notes, HTML-decoded, progress notes first.
   - **Transcript passages:** "Doctor: ..." / "Patient: ..." lines in time order.
   - **One structured-fields passage:** diagnoses (name and ICD-10 code), medications, procedures and orders, blood
     pressure.

   The structured fields appear **once**, as their own passage. They are not repeated on every passage, so code-based
   facts don't count several times over.
2. **Passages.** Windows of 250 words with a 50-word overlap, within each source, so a passage never mixes note and
   transcript. 250 words fits every model's input limit, including about 512 tokens for the cross-encoder.
3. **Visit score.** A visit's score is the score of its best passage (MaxP; Dai & Callan, 2019).
4. **Query cleanup,** the same for all models: Unicode normalization, removal of invisible and control characters,
   lowercasing. Any other query rewriting belongs to S2 only, because rewriting is what S2 tests.
5. **Depth.** Every model scores and ranks **all 104 visits**. Nothing is limited to a candidate pool. Ties are broken
   by ascending visit ID.
6. **No tuning on labels.** Every setting below is taken from the literature or the model card and fixed here.

### 3.2 Models

The five models compare along four factors: keyword vs meaning, clinical knowledge, fusion and reranking. **None
learns from the labels.**

#### S1: BM25 (keyword baseline)

- **What:** Okapi BM25 (Robertson & Zaragoza, 2009) over the passages, with MaxP.
- **Text processing:** lowercase, split into words, an English stopword list and the Porter stemmer.
- **Settings:** k1 = 1.2, b = 0.75 (common defaults).

#### S2: BM25 + clinical knowledge

- **What:** S1 plus two published resources in place of hand-written rules. It is S1 in every other respect.
- **Query expansion:**
  - Query words and phrases are matched (longest match first) against:
    - RxNorm and RxClass, for drug names, brand and generic names, and drug classes;
    - the medical abbreviation meta-inventory (Grossman Liu et al., 2021), for abbreviations and their long forms,
      in both directions.
  - Matched terms are expanded with their synonyms. Each expansion term has query weight 0.5, the original terms 1.0.
  - An abbreviation with n senses adds each sense at weight 0.5 / n.
  - The vocabulary files are fetched by `scripts/update_vocab.py`, and their versions are recorded.
- **Mention context:**
  - ConText (Harkema et al., 2009; the medspaCy implementation, Eyre et al., 2021) labels each matched mention in a
    passage as affirmed, negated, historical, family or hypothetical.
  - Questions in transcripts ("any chest pain?") count as hypothetical.
- **Query intent:** ConText also runs on the query. If the query asks about a denial, a family history or a past
  history, only mentions with that status count. Otherwise, only affirmed mentions count. A passage's BM25 score is
  computed over the counted mentions only.
- **No other weights.** The earlier hand-set multipliers (x0.3, 0.5, 1.4, 1.5) and the 26 hand-written synonym groups
  are not used. They were set while looking at earlier results. The old version is kept for comparison (section 3.3).

#### S3: Dense retrieval (meaning-based)

- **What:** Qwen3-Embedding-0.6B (Zhang et al., 2025), cosine similarity between query and passage embeddings, MaxP.
- **Instruction:** queries get the instruction format from the model card, with this task text fixed word for word:
  "Given a researcher's question, retrieve clinic visit notes that answer it". Passages get no instruction.
- **Settings:** the pinned model revision, fp32, embeddings L2-normalized.

#### S4: Hybrid (keyword + meaning)

- **What:** reciprocal rank fusion of the S1 and S3 rankings, score = sum of 1 / (60 + rank) (Cormack, Clarke &
  Büttcher, 2009).
- **Why S1 and not S2:** fusing S1 keeps the comparison to one factor. The fusion of S2 and S3 is in the appendix.
- **Settings:** k = 60 (the published default). Nothing to tune.

#### S5: Hybrid + cross-encoder

- **What:** Qwen3-Reranker-0.6B (Zhang et al., 2025), zero-shot. It reads the query and each passage together and
  scores every passage of all 104 visits, with MaxP.
- **Score:** the cross-encoder score alone, with no blending weight to choose. S4's ranking only breaks exact ties.
- **Settings:** the pinned model revision, with the same task text as S3.

### 3.3 Appendix models

Reported in an appendix, with no p-values:

| Model | Purpose |
|---|---|
| **S2a:** S1 + query expansion only | Splits S2: vocabulary effect |
| **S2b:** S1 + mention context only | Splits S2: negation and context effect |
| **S4b:** fusion of S2 and S3 | Best combination of the label-free parts |
| **S5b:** S5 with the MedCPT cross-encoder (Jin et al., 2023) in place of Qwen3-Reranker | Domain-specific (PubMed-trained) vs general cross-encoder |
| **Legacy `observer_sparse`** (hand-written rules) | How the team's earlier system compares to S2 |
| **Supervised re-ranker:** logistic regression on the S1-S5 scores and the ConText flags | Does training on about 30 labeled topics beat the zero-shot models? |

The supervised re-ranker is evaluated two ways:
- **Nested topic-grouped cross-validation over all 39 topics:**
  - outer: 5 folds, stratified by question type, seed 5980;
  - inner: C chosen on the training folds only.
- **Fit on dev, scored once on the 16 test topics.**

### 3.4 Out of scope

- The agents (rule agent and LLM agent). They return a short cited list, not a ranking.
- Remote LLM rerankers. Sending records to a remote model needs lab / IRB approval.

### 3.5 Reproducibility

- **Code:** every number comes from the commit tagged `eval-protocol-v1`, or a later commit named in the deviations
  log.
- **Versions:** model revisions (Hugging Face commit hashes), vocabulary versions, `requirements.lock`, the Python
  version and the device are written into every report.
- **Caching:** embeddings are cached by model revision and data fingerprint.
- **Seeds:** 5980 everywhere.
- **Run files:** each model's rankings are written in the standard TREC run format (query, visit, rank, score). They
  hold visit IDs only and stay in `results/runs/`, which git ignores.
- **Metrics:** computed with `ir-measures` (MacAvaney et al., 2022) and checked against `eval/metrics.py` on the same
  run files. Any disagreement stops the analysis until it is explained.
- **Tests:** unit tests cover the document builder, the passage splitter, MaxP, RRF and every metric (on small
  hand-worked examples).

---

## 4. Evaluation

### 4.1 Metrics

Relevance is binary. R = the number of relevant visits for the query.

- **Unsure labels (primary handling):** condensed lists. Unsure visits are removed from each ranking before scoring,
  so a model is neither rewarded nor penalized for them (Sakai, 2007).
- **Primary metric: nDCG@10.** Binary gain, log2(rank + 1) discount, ideal DCG over min(R, 10) relevant visits.
- **Secondary metrics:**
  - average precision (AP);
  - R-precision (precision at rank R, which adjusts for how many visits are relevant);
  - P@10;
  - Recall@10 (it can't reach 1 when R > 10, so it is reported but not ranked on);
  - reciprocal rank.
- **Random baseline:** the expected value of each metric under a random order of the condensed visit list, from 1,000
  shuffles (seed 5980). It is shown on every chart, because R ranges from 1 to 76: on a topic with 76 relevant visits,
  random order already scores high.

### 4.2 Aggregation

**The unit of analysis is the topic, not the query.** The 5 wordings of a topic share labels and are not independent.

1. Score each query.
2. **Overall, question type and topic area:** average the 5 wordings into one topic score, then average over topics.
   Each topic weighs the same.
3. **Wording:** average each wording over the 39 topics. Every topic has all 5 wordings, so wording comparisons are
   paired by topic.

### 4.3 Statistical analysis

- **Intervals:** 95% percentile bootstrap that resamples **topics** (10,000 resamples, seed 5980). For wording, a
  topic's 5 wordings are resampled together.
- **Confirmatory tests:** only C1-C5 (section 1.2), only on overall nDCG@10, over the 39 topics.
  - Each uses a paired randomization test on per-topic differences: sign flips, 10,000 permutations, two-sided
    (Smucker, Allan & Carterette, 2007).
  - Holm correction across the 5, family-wise alpha = 0.05.
  - Every p-value is reported next to the mean paired difference and its bootstrap interval.
  - A difference that is not significant is reported as "no clear difference", not "no difference".
- **Power:** the smallest paired difference detectable at 80% power, estimated from the observed spread of per-topic
  differences, is reported with the tests.
- **Breakdowns (exploratory):** by question type, topic area and wording.
  - Each model's mean with its interval, and the C1-C5 paired differences with intervals.
  - No p-values or significance marks. Cells have about 5 topics (question type), 8 (topic area) or 39 (wording).
- **How far the breakdowns can be read:**
  - Comparing **models within** a question type or topic area is paired (same topics), so it is the better-supported
    reading.
  - Comparing **question types or topic areas against each other** is weak. Each one is a different, small set of
    topics, so a hard question type can't be told apart from a hard topic.
  - Question type x topic area has one topic per cell. Their interaction can't be estimated and is not reported.

### 4.4 Sensitivity analyses (appendix)

- **Unsure labels:** counted as relevant, then as not relevant.
- **Topic subsets:**
  - every result without the four one-relevant-visit topics;
  - the 16 test topics alone, to show whether they agree with the 39.
- **Metrics:** each slide repeated with AP and R-precision.
- **Settings,** run on dev topics only and never adopted:
  - passage size 128 / 250 / 512 words;
  - BM25 k1 in {0.9, 1.2, 1.5} and b in {0.4, 0.75};
  - the structured fields repeated on every passage (the earlier design).

---

## 5. Reporting

### 5.1 Four result slides

1. **Overall.**
   - Each model's mean nDCG@10 over 39 topics with its interval, one dot per topic, and the random baseline.
   - A table of secondary metrics.
   - C1-C5 with mean differences, intervals and Holm-adjusted p-values.
2. **By question type.** 8 rows x 5 models, dot and interval, with the number of topics per row (Negation n = 4).
3. **By topic area.** 5 rows x 5 models, same layout.
4. **By wording.** 5 wordings x 5 models, paired by topic. This shows each model's drop from clinical to lay,
   shorthand and misspelled wording.

Each slide carries:
- one headline sentence;
- the n behind it;
- the footnote: "95% topic-level bootstrap intervals; breakdowns are exploratory".

The same color for each model is used on all four slides.

### 5.2 Appendix

- The appendix models (section 3.3).
- The sensitivity analyses (section 4.4).
- A per-topic table of scores.

### 5.3 Privacy

- Reports, charts and run files hold visit IDs and numbers only, never note or transcript text.
- `scripts/check_no_notes.py` runs before every commit.

---

## 6. Limitations and threats to validity

- **Small sample.** 39 topics. Breakdown cells hold about 5 topics, so they show direction, not proof.
- **Topic and question type are confounded.** Each question type is represented by a handful of specific topics.
- **Labels.**
  - Pending provenance: if a single annotator labeled everything, there is no agreement measure (open decision 7.4).
  - If the labeler relied on the structured fields, models that read those fields have an advantage that reflects
    the labeling, not only retrieval quality.
- **Lay wording gap in S2.** The vocabularies cover clinical terms, drugs and abbreviations, not lay phrasing. The
  consumer health vocabulary needs a UMLS license, so S2 is not expected to help lay wording.
- **Not blind.**
  - The team has seen earlier per-category results on other models (3 Dec report).
  - The queries were written knowing the corpus.
- **External validity.** One site, 104 visits, English only, one data export.

---

## 7. Open decisions (settle before the freeze tag)

- [ ] **7.1** Team sign-off on the five models (S1-S5) and the planned comparisons C1-C5. The supervised re-ranker
      goes in the appendix (recommended) unless the team wants it among the main models, in which case one of S2 or S4
      gives way.
- [ ] **7.2** Cross-encoder for S5: Qwen3-Reranker-0.6B (recommended) or MedCPT.
- [ ] **7.3** Query and label provenance: how the queries were written; who labeled, what they looked at (notes, transcripts, structured fields, other
      tables), whether a model such as PennChat assisted, and confirmation that -1 means "unsure".
- [ ] **7.4** Optional second annotator: about 8 topics (one per question type) against all 104 visits, reported as
      Cohen's kappa.
- [ ] **7.5** Corpus scope: confirm that the tables in section 2.1 match what the labeler could see.
- [ ] **7.6** Confirm that NEG03 having no relevant visit is correct. If it is relabeled, it returns to the evaluation
      and section 2.4 is updated before the freeze.
- [ ] **7.7** Confirm the data folder for the run and record its fingerprint.

## 8. Deviations log

Each change made after the freeze tag: date, what changed, why, and whether results had been seen.

| Date | Change | Reason | Results seen before? |
|---|---|---|---|

## 9. References

To be checked against the original papers before they go on slides.

- Cormack, G. V., Clarke, C. L. A., & Büttcher, S. (2009). Reciprocal rank fusion outperforms Condorcet and individual
  rank learning methods. *SIGIR 2009*.
- Dai, Z., & Callan, J. (2019). Deeper text understanding for IR with contextual neural language modeling.
  *SIGIR 2019*.
- Eyre, H., et al. (2021). Launching into clinical space with medspaCy: a new clinical text processing toolkit in
  Python. *AMIA Annual Symposium 2021*.
- Grossman Liu, L., et al. (2021). A deep database of medical abbreviations and acronyms for natural language
  processing. *Scientific Data*, 8.
- Harkema, H., Dowling, J. N., Thornblade, T., & Chapman, W. W. (2009). ConText: an algorithm for determining
  negation, experiencer, and temporal status from clinical reports. *Journal of Biomedical Informatics*, 42(5).
- Jin, Q., et al. (2023). MedCPT: Contrastive pre-trained transformers with large-scale PubMed search logs for
  zero-shot biomedical information retrieval. *Bioinformatics*, 39(11).
- MacAvaney, S., Macdonald, C., & Ounis, I. (2022). Streamlining evaluation with ir-measures. *ECIR 2022*.
- Robertson, S., & Zaragoza, H. (2009). The probabilistic relevance framework: BM25 and beyond. *Foundations and
  Trends in Information Retrieval*, 3(4).
- Sakai, T. (2007). Alternatives to Bpref. *SIGIR 2007*.
- Smucker, M. D., Allan, J., & Carterette, B. (2007). A comparison of statistical significance tests for information
  retrieval evaluation. *CIKM 2007*.
- Zhang, Y., et al. (2025). Qwen3 Embedding: Advancing text embedding and reranking through foundation models. *arXiv
  preprint*.
