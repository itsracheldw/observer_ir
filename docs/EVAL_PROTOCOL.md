# Evaluation protocol: comparing retrieval models on clinic-visit data

Written before any model is scored on these labels. It fixes the data, the models, the metrics, the statistics and the
outputs, so the choices can't drift after we see results. A change made after scoring goes in the deviations log
(section 8) and is reported as exploratory.

Status: **draft**. The tag `eval-protocol-v1` is set before any model is scored.
The tag marks the commit whose code produces every reported number.

---

## 1. Aims

### 1.1 Research questions

How well do five retrieval approaches find the clinic visits that answer a researcher's question? How does that
change with:
1. the **question type** (8 types, e.g. negation, abbreviations, inferential);
2. the **topic area** (5 areas, e.g. symptoms, medications);
3. the **wording** (5 ways of asking the same thing, e.g. clinical, lay, misspelled)?

The study answers two questions from the same runs, each in its own report:

| | Question | Status | Report |
|---|---|---|---|
| **A** | Which design choices make retrieval better, and by how much? | **Primary** (confirmatory tests) | Report A (section 5.1) |
| **B** | Which system ranks first, and which should a researcher use? | **Secondary** (supporting, no confirmatory claim) | Report B (section 5.2) |

Both reports use the same labels and topics, so **Report B is not independent confirmation of Report A**. Agreement
between them is not extra evidence.

### 1.2 Planned comparisons (question A)

Question A asks **which design choices make retrieval better, and by how much**. Its formal tests are five planned
comparisons. Each changes as little as possible between the two models (section 3.2):

| ID | Comparison | Question |
|---|---|---|
| C1 | S2 vs S1 | Does clinical knowledge (vocabularies, negation and context handling) help keyword search? |
| C2 | S3 vs S1 | Does meaning-based (dense) search beat keyword search? |
| C3 | S4 vs S1 | Does adding dense search to keyword search help? |
| C4 | S4 vs S3 | Does adding keyword search to dense search help? |
| C5 | S5 vs S4 | Does a cross-encoder, reading question and passage together, rank better than the keyword + dense hybrid? |

Two comparisons change more than one thing, and are read that way:
- **C1** adds two parts at once (query expansion and mention context). The appendix models S2a and S2b split them
  (section 3.3).
- **C5** replaces the hybrid's ranking with the cross-encoder's: S5 scores every passage with the cross-encoder alone,
  and S4 only breaks exact ties (section 3.2). So C5 asks whether the cross-encoder beats the hybrid, not whether
  adding a reranker on top of the hybrid helps.

### 1.3 Ranking (question B)

Question B asks which system ranks first, how sure that is, and what each system costs to run. It is answered with
rank probabilities, rank intervals, an optional formal best-model test (all secondary) and time per query (section
4.5). None of it changes the question A tests.

### 1.4 Expectations stated in advance

These are written down so they can't be invented after the fact. They are **not** tested formally: each is checked
against the point estimates with the fixed rule beside it (on AP, section 4.1), and reported as held or not held
with the numbers behind it. Question types are named by their topic-ID prefix (`config.PREDICTION_TYPES`).

| Key | Expectation | Held if |
|---|---|---|
| `wording` | S1 and S3 both score lower on lay and on misspelled wording than on clinical wording. | For both S1 and S3, mean AP over the 40 topics is lower for lay than for clinical, and lower for misspelling than for clinical. |
| `s2_negation_shorthand` | S2 gains most over S1 on negation and abbreviation questions and on shorthand wording. | Mean S2 − S1 AP difference is larger on the negation (NEG) and abbreviation (ABB) topics than on the other 30, **and** larger on the shorthand wording than on the mean of the other four wordings. |
| `s5_long_inferential` | S5 gains most over S4 on long or ambiguous and inferential questions. | Mean S5 − S4 AP difference is larger on the long or ambiguous (LNL) and inferential (INF) topics than on the other 30. |
| `inf05` | Every model scores near the random baseline on INF05 (gender concordance): the answer needs comparing two structured fields, which none of the five models is built to do. | Each main model's INF05 AP (mean of its 5 wordings) lies inside INF05's random range (section 4.1). |

---

## 2. Data

### 2.1 Corpus

- **Source:** the Observer project export (OMOP tables) from Dr. Kevin Johnson's lab. The tables are already
  de-identified. They are kept only on approved storage (local disk, or the Penn-managed Google Drive and Colab) and
  never committed.
- **Tables used:** two tables are left out, for the labeler and the models alike, because they hold no evidence about
  a visit's content (`audit_logs`, `observation`; table below). From every other table, **every column** is used.
- **Layout:**
  - `data/Tables/`: one CSV per table, described in the data dictionary (`observer_data_dic_tables_and_cols.xlsx`,
    kept locally).
  - `data/Transcripts/`: one CSV per visit, named `<visit_occurrence_id>.csv`.
  - Both folders are in the repo empty; the files are copied in from approved storage and git ignores them.
- **Unit:** the visit (`visit_occurrence_id`): visits 1-104, from 101 patients. **Every visit has a transcript**
  (104 transcript files in `data/Transcripts/`, one per visit). **92 of the 104 have a clinic note** (notes in
  `note`): the export holds no note for visits 44, 87 and 95-104, and 10 of those 12 also have no diagnosis,
  medication or procedure rows. They stay in the corpus: the labeler and the models see the same sources for them
  (transcript, vitals, surveys), so the comparison stays fair. The pre-run check lists the visits without a note;
  the same-copy check below confirms the counts.
- **Which tables (principle): the models search what the labeler sees, no less and no more.**
  - **No less:** a table the labeler used but the models can't search makes some relevant visits impossible to find.
    Topic areas would then look hard for the wrong reason.
  - **No more:** a table the models search but the labeler never saw lets models find visits labeled 0
    without that evidence, and penalizes them for it.
  - Section 2.3 lists exactly what the labeling notebook sends. **Parity rule: every column the labeler sees is in
    the models' text, rendered as "column: value", including dates, timestamps, race, ethnicity and birth years.**
    Judging which fields "can't matter" is itself a choice that could favour some models, so none is made.
  - The only exception is bare ID numbers, which are arbitrary keys with no meaning: `id`, `person_id`,
    `provider_id`, `visit_occurrence_id`, `procedure_id`, `order_proc_deid` and each `*_concept_id` (its name, from
    `concept`, is kept next to it, as the labeler sees it). The ICD-10 code (`concept_code`) is kept.
  - **Column check** (by script, before any model runs): every column name the labeling notebook sends appears in the
    models' text for at least one visit, apart from the ID list above.
  - **Same copy of the data.** The labeler runs on the Databricks copy; the models run on the local copy. Before any
    model runs, one counting script runs on both and must agree on the 104 visit IDs, the rows per table per visit, the
    lab rows per visit after the window, and the transcript rows per visit (counts only). Any difference is fixed or
    logged before a model runs.

| Table | Used? | How | Topics it can serve (examples) |
|---|---|---|---|
| `note` | Yes | Note passages (text), with the note's date, type and status | All |
| Transcript (`data/Transcripts/`) | Yes | Transcript passages: every row with its Timestamp, Speaker, Transcript, Affect and Proficiency | All; communication topics especially |
| `condition_occurrence` | Yes | Structured passage: every column (primary-diagnosis flag, the EHR's diagnosis name, the ICD-10-CM code, and the official name from `concept`) | Symptoms, sleep apnea, blood pressure |
| `drug_exposure` | Yes | Structured passage: every column (ordering, start and end dates, description, quantity) | Medications, statins, sleep aids; stopped or past medications |
| `procedure_occurrence` | Yes | Structured passage: every column (ordering date, type, description, planned or done) | Vaccines, colonoscopy, lung cancer screening |
| `measurement` | Yes | Structured passage: every column, i.e. all vitals (BP, weight, height, pulse, SpO2) | Blood pressure topics, weight loss |
| `visit_occurrence`, `person` | Yes | Structured passage: every column (visit date and time, setting, tier, ambient flag; the patient's birth year, sex, race and ethnicity). Age: see below | Screening eligibility |
| `patient_survey` | Yes | Survey passage (rendering below) | Shared decision-making, end-of-visit concerns, worry |
| `provider_survey` | Yes | Survey passage (rendering below) | Teach-back, disagreement, patient understanding |
| `labs` | Yes | Lab passage: every column of the patient's labs in a window around the visit (rule below), the same window the labeler gets | Statins (lipids), screening tests, screening eligibility |
| `concept` | Lookup | Not a passage. Every `*_concept_id` the labeler sees gets its name from `concept` next to it (diagnoses; the patient's and provider's sex, race and ethnicity), as the labeler sees it | All diagnosis-based topics; a second, standard wording of each diagnosis |
| `observation` | No | Neither the labeler nor the models: it is the index of the visit's media files (file type and path), not clinical observations | None |
| `audit_logs` | No | Neither the labeler nor the models: record-access events (who opened the record, when, which action); no topic asks about record access | None |
| `provider` | Yes | Structured passage: every column (birth year, gender, race, ethnicity) | Patient-provider gender concordance |

- **Demographic fields stay in** (patient and provider race and ethnicity, birth years), because the labeler sees
  them. No query mentions them, so keyword models can't match on them; an embedding model could be nudged slightly.
- **Age at visit:** the text holds exactly what the labeler sees: the birth year and the visit date, plus
  `age_at_visit` only if the exported `visit_occurrence` has that column (the data dictionary lists it; the local
  copy's header does not).
- **Survey rendering: as the labeler sees it.**
  - The labeler gets the survey rows as raw CSV: column names (e.g. `visit_related_4`) and numeric codes, with no
    question text and no meaning for the codes.
  - So each coded answer is written as "column name: value", and open-ended answers are kept word for word.
  - Patient and provider surveys are separate passages. A visit without a survey has no survey passage.
  - Writing the coded answers with their question and answer label (e.g. "Provider listened carefully: Yes,
    definitely") would give the models more than the labeler has. It is a sensitivity analysis (section 4.4), not the
    main corpus.
- **Lab window (the labeler and the models use the same rule):**
  - `labs` holds each patient's whole lab history and is keyed by `person_id`, not by visit. About 125,000 rows in
    the local copy: a median of about 730 per visit, up to about 6,400.
  - Each visit gets that patient's labs ordered from **365 days before to 30 days after** the visit date, keeping
    only the **most recent result per test** (procedure + component).
  - A lab can count for more than one visit of the same patient. Labs with a missing order date are not used.
  - In the local copy, 96 of 104 visits get labs: a median of about 57 rows, up to about 373.
  - Why: the whole history does not fit in one labeling call, and years-old results say little about the visit.
- **Fingerprint:** a SHA-256 over the table and transcript files, computed by the pipeline, is recorded with every
  run. A run on different data is not comparable.

### 2.2 Queries

- **File (final query list):** `data/queries_original.csv`, the only query file in the repo. Its SHA-256 is recorded before any
  model runs.
  - It is also the labeler's input: the notebook's `QUERIES_CSV`. So the label file and the evaluation use the same
    query IDs and text.
- **Design:** 200 queries = 40 topics x 5 wordings.
  - A topic is one information need, e.g. PLN01, chest pain.
  - The 40 topics fill an 8 question type x 5 topic area grid, one topic per cell.
  - Each topic is asked in 5 wordings: clinical, lay, long sentence, shorthand and misspelling.
- **Topic criteria:** each topic fits its cell. No retrieval model's output is used to choose or word a topic.
- **INF05 (patient-provider gender concordance)** is the one topic whose answer sits entirely in structured fields,
  in two tables (`person` and `provider`). It is expected to be hard for text retrieval (section 1.4).
- **How the queries are written:** generated by Claude Opus 5.5 (Anthropic) from the 8 x 5 topic grid and the five
  wording types only; the model saw no records and no retrieval output. The list was finalized in the week ending
  2026-12-04. The team made **no edits**: the file holds the queries exactly as the model wrote them.

### 2.3 Relevance labels

- **Answer key:** `data/labels/query_visit_labels.csv`, the only label file in the repo: 200 queries, 40 topics, 104 visits.
  - It is the **only** label set any model is scored against.
  - It does not change once any model has been scored; its SHA-256 is recorded here before the first model run.
  - The labels are the LLM's output as written: the team edited none of them by hand.
- **Judging:** every query is judged against **all 104 visits**: 1 = relevant, 0 = not relevant, -1 = unsure.
  - Judging every visit means there is no pooling bias: no model's output decides which visits are judged.
  - All 5 wordings of a topic share one label set.
- **Provenance:** produced by Rachel Wu with the labeling notebook. These are **model-made labels, not human
  judgments** (section 6).
  - **Notebook:** `llm_labels_notebook (5).ipynb` (SHA-256 `63879e006a583530...`, before its workspace paths are
    filled in), kept in the repo as `labeling/llm_labeler.py` (Databricks source format; the same code, with the
    paths set in widgets instead of the file, and each call's token counts saved for the input-size check; run steps
    in `labeling/README.md`). The labels come from the repo file. It writes `query_visit_labels.csv` from an empty cache folder (`llm_label_cache`), so every label
    comes from this run, and it stops instead of writing the file if any visit fails.
  - **Model:** Claude Opus 5.5, served by Databricks (endpoint `system.ai.claude-opus-5-5`). Default sampling
    settings, one run.
  - **No topic rules:** the model gets only each topic's clinical wording; no topics file with relevance rules is
    used (`TOPICS_CSV = None`).
  - **One call per visit**, for the 104 visits that have a transcript. Each call holds:
    - the fixed instructions (in the notebook);
    - the visit's rows from every table in the tables folder, as raw CSV;
    - the visit's full transcript (Timestamp, Speaker, Transcript, Affect, Proficiency);
    - the list of topics.
  - **Tables sent:**
    - `visit_occurrence`, `note`, `condition_occurrence`, `drug_exposure`, `procedure_occurrence`, `measurement`,
      `patient_survey`, `provider_survey`;
    - `person` and `provider`, joined through the visit;
    - `concept`, as a lookup only: every `*_concept_id` column in the rows sent (diagnoses, person, provider) gets a
      `*_concept_name` column next to it. The table itself is not sent;
    - `labs`, joined by `person_id` with the window in section 2.1. The instructions tell the model that these are
      the patient's labs from the year before to 30 days after the visit, latest result per test.
  - **Tables not sent:** `audit_logs` and `observation` (`EXCLUDE_TABLES` in the notebook; reasons in section 2.1).
  - **By topic:** each topic is labeled once, from its clinical wording, and the label is copied to all five
    wordings. So the five wordings share labels by construction.
  - **Labels:** 1 = the data clearly show a match, 0 = no match or the opposite, -1 = unsure ("use this rather than
    guessing"). The instructions ask the model to read negation, who a mention applies to, timing, and lay,
    abbreviated or misspelled wording. They also say a structured code alone is not enough when the query is about
    what was said in the visit.
  - **Nothing cut short:** each visit goes whole into one call. Answers that stop early or miss a topic are retried,
    and only complete answers are kept.
  - **Input-size check (before any model runs):** the input tokens of every call come from the endpoint's usage
    record (saved by the notebook in `llm_label_usage.json`), and the largest is recorded here next to the model's
    context limit:
    largest call 108,799 tokens (of 104 calls; median 42,776), limit 1,000,000 tokens (Claude Opus 5.5's context
    window on Anthropic's model page, which the Databricks model page refers to; accessed 2026-12-04). Every call
    fits, so no visit was cut short. Had any call been over the limit, it would be logged here and those visits'
    labels treated as possibly incomplete (section 6).
- **Unsure labels:** handled as described in section 4.1.
- **Evidence-source check (before any model runs):**
  - For each topic, count the relevant visits whose topic terms appear in none of the sources used (section 2.1).
  - These are visits whose evidence may sit only in a left-out table, or in wording the terms don't catch.
  - The script prints counts only and looks at no model output. Topics with many such visits are reviewed and noted
    before any model runs.
  - **Exploratory split, for the "why not just SQL?" question:** per topic, also count the relevant visits whose
    topic terms appear **only** in notes or transcripts (in none of the structured, lab or survey sources), and those
    whose terms appear in the structured or lab sources. Summed over topics, the first gives the share of relevant
    visits whose evidence is only in text. Descriptive; it changes nothing in the analysis.
- **Repeat-run agreement (label reliability):**
  - After the main run, the same notebook relabels **10 visits** drawn at random with seed 5980 (`REPEAT_RUN = True`,
    `REPEAT_N = 10`, `REPEAT_SEED = 5980`), with the same model, instructions and inputs, into its own empty cache
    folder and its own file (`query_visit_labels_repeat.csv`).
  - `eval/label_repeat_agreement.py` compares the two runs on those visits (40 topics x 10 visits = 400 labels) and
    prints counts only: the share of labels that repeat, how many moved between 1 and 0, the 3 x 3 table of main vs
    repeat labels, Cohen's kappa, and positive agreement (of the labels either run marked 1, the share both marked 1).
    Most labels are 0, which can pull kappa down even when agreement is high, so positive agreement is read with it.
  - The result is recorded before any model runs and reported with the limitations (section 6). It does not change any label:
    the main run stays the answer key. The repeat file is not committed.
  - **What the result means for the report:** if Cohen's kappa is below 0.6 **and** positive agreement is below 0.7,
    the results are called preliminary in every report and slide, and the label caveat leads the limitations.
  - **Result (2026-12-04, before any model run):** 10 visits x 40 topics = 400 labels. 376 of 400 repeat (94.0%);
    5 (1.2%) moved between relevant and not relevant, and the other 19 changes involve unsure. Cohen's kappa 0.847;
    positive agreement 0.848 (67 of the 79 labels either run marked relevant). Both are above the thresholds, so the
    results are **not** called preliminary. Main vs repeat (rows main, columns repeat; 1 / 0 / -1): 67 / 5 / 4;
    0 / 294 / 5; 3 / 7 / 15. File: `results/labels/repeat_agreement.json`.
  - Cost: about 10 calls on the approved endpoint (roughly a tenth of the main run's cost).

### 2.4 Exclusions

- **Topics with no relevant visit are excluded,** because nDCG, AP and recall are undefined without one. The rule is
  applied to the final label file. All **40 topics (200 queries)** are expected to be used. Any topic the final
  labels leave with zero is excluded and listed here, with no replacement.
- **Topics with one relevant visit stay in.** Their scores are all-or-nothing, so section 4.4 repeats every result
  without them. The list comes from the final label file and is recorded before any model runs.
- No topic or query is removed for any other reason after scoring.

### 2.5 All topics, no held-out split

- Every analysis uses **all 40 topics**. No main model learns from the labels and every setting is fixed in advance
  (section 3), so there is nothing to hold topics out from.
- The one appendix model that learns from labels, the supervised re-ranker, is scored by nested cross-validation
  (section 3.3), which gives every topic a score from a model that never saw it.
- The query file's `split` column is not used.

---

## 3. Methods

### 3.1 Shared pipeline

Every model gets exactly the same input. The models differ only in how they score it.

1. **Visit document.** One function builds each visit's text and every model uses it:
   - **Note passages:** the visit's notes, HTML-decoded, progress notes first. Each note's first passage starts with
     its date, type and status.
   - **Transcript passages:** one line per row in time order, "[Timestamp] Speaker: words", with the row's Affect
     and Proficiency codes after it in brackets.
   - **Structured passage:** every column the labeler sees from `visit_occurrence`, `person`, `provider`,
     `condition_occurrence` (with the official ICD-10-CM name from `concept`), `drug_exposure`,
     `procedure_occurrence` and `measurement`, one "column: value" line per field, minus the bare IDs of section 2.1.
   - **Survey passages:** patient survey and provider survey, rendered as in section 2.1.
   - **Lab passage:** the visit's labs under the window in section 2.1, one line per result with every column the
     labeler sees (order date, test, code, order type and status, component, value, reference range and unit, flag,
     lab status), minus the bare IDs.

   The structured fields appear **once**, as their own passage. They are not repeated on every passage, so code-based
   facts don't count several times over.
2. **Passages.** Windows of 250 words with a 50-word overlap, within each source, so a passage never mixes sources
   (e.g. note and transcript). 250 words is chosen to fit the smallest input limit in the study, 512 tokens (the
   MedCPT cross-encoder, S5b; Qwen3-Reranker reads much longer inputs), not taken from the literature; 128 and 512
   words are tested in section 4.4.
   - **Token check (before any model runs):** every passage is counted with both cross-encoder tokenizers (S5 and
     S5b), each together with its own prompt, the task text and the longest query, against 512 tokens. Lab and
     structured lines ("column: value", numbers, units) can use more tokens per word than prose.
   - If any passage is over the limit under either tokenizer, it is split until it fits both, **for all models**
     and whether or not S5b is run, so every model gets the same passages and none is cut short. The number of
     passages split is recorded here: **5,719 windows split** (pre-run check, 2026-12-04), giving **13,277
     passages** in all (median 121.5 per visit) and none still over. The fixed part of the input is 103 tokens under
     S5's tokenizer (prompt, task text and longest query) and 32 under S5b's, which leaves a passage at most 409 and
     480 tokens of its own.
3. **Visit score.** A visit's score is the score of its best passage (MaxP; Dai & Callan, 2019).
4. **Query cleanup,** the same for all models: Unicode normalization, removal of invisible and control characters,
   lowercasing. Any other query rewriting belongs to S2 only, because rewriting is what S2 tests.
5. **Depth.** Every model scores and ranks **all 104 visits**. Nothing is limited to a candidate pool.
6. **Ties.** Visits with exactly the same score are put in a random order, drawn once per query with seed 5980 and
   shared by all models. Breaking ties by visit ID would give low-numbered visits a steady edge, and keyword models
   (S2 especially, after context filtering) can leave many visits tied at zero.
   - Each report states, per model, the share of queries with a tie inside the top 10.
   - If that share is above 10% for any model, its main metrics are also reported with ties broken by visit ID, as a
     sensitivity check (section 4.4).
7. **No tuning on labels.** Every setting is taken from the literature or the model card, or chosen for input
   limits as above, and fixed here.

### 3.2 Models

The five models compare along four factors: keyword vs meaning, clinical knowledge, fusion and cross-encoder
scoring. **None learns from the labels.**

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
  - A query word is read as an abbreviation only if it has two characters or more, is not an English stopword
    (NLTK) and is not in a fixed list of about 100 ordinary question words (`core/knowledge.py`, e.g. "men", "age",
    "use"), so ordinary words are not expanded into medical senses. The list is written before any scoring and is
    not chosen on the labels.
  - The vocabulary files are fetched by `scripts/update_vocab.py`, and their versions are recorded.
- **Mention context:**
  - ConText (Harkema et al., 2009; the medspaCy implementation, Eyre et al., 2021) labels each matched mention in a
    passage as affirmed, negated, historical, family or hypothetical.
  - Questions in transcripts ("any chest pain?") count as hypothetical. ConText reads one sentence at a time, so a
    denial given in the patient's reply ("No.") is not linked to the question it answers (section 6).
- **Query intent:** ConText also runs on the query. If the query asks about a denial, a family history or a past
  history, only mentions with that status count. Otherwise, only affirmed mentions count. A passage's BM25 score is
  computed over the counted mentions only. The words that state the intent (ConText's own cue words, e.g. "denied",
  "history of") are left out of S2's query terms: they say which mentions count, not what to find.
- **No other weights:** no hand-set score multipliers and no hand-written synonym lists. Every resource is published
  and fixed before scoring.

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

#### S5: Cross-encoder

- **What:** Qwen3-Reranker-0.6B (Zhang et al., 2025), zero-shot. It reads the query and each passage together and
  scores every passage of all 104 visits, with MaxP.
- **Score:** the cross-encoder score alone, with no blending weight to choose. Exact ties are broken by S4's ranking
  first, then by the shared random order (section 3.1). So S5 is the cross-encoder on its own, not the hybrid with a
  reranker added; C5 is read accordingly (section 1.2).
- **Settings:** the pinned model revision, with the same task text as S3.

### 3.3 Appendix models

Reported in an appendix, with no p-values:

| Model | Purpose |
|---|---|
| **S2a:** S1 + query expansion only | Splits S2: vocabulary effect |
| **S2b:** S1 + mention context only | Splits S2: negation and context effect |
| **S4b:** fusion of S2 and S3 | Best combination of the label-free parts |
| **S5b:** S5 with the MedCPT cross-encoder (Jin et al., 2023) in place of Qwen3-Reranker | Domain-specific (PubMed-trained) vs general cross-encoder |
| **Supervised re-ranker:** logistic regression on the S1-S5 scores and the ConText flags | Does training on 32 labeled topics beat the zero-shot models? |

**Supervised re-ranker: design and evaluation.**

- **What it is:** a model fit for this study, on the answer key (section 2.3).
  - **Inputs per (query, visit):** the S1-S5 scores and the ConText mention flags (counts of affirmed, negated,
    historical, family and hypothetical mentions).
  - **Model:** L2-regularized logistic regression. Its weights are fit on the training folds; its one setting, the
    penalty C, is chosen by the inner cross-validation on the training folds only.
- **Why in the appendix:** questions A and B compare models that never learn from the labels. A model trained on the
  same topics it is scored on would mix "which design helps" with "what can be learned from these labels". In the
  appendix it answers one question of its own: does training on 32 labeled topics (each outer training fold) beat
  the zero-shot models?
- **Evaluated by nested topic-grouped cross-validation over all 40 topics:**
  - outer: 5 folds, stratified by question type, seed 5980. Each topic is scored by a model that never saw it; all
    5 wordings of a topic stay in the same fold;
  - inner: C chosen on the training folds only.
- Its scores are compared with the five main models on the same 40 topics, descriptively (no p-values).

### 3.4 Out of scope

- The question-answering agents of the earlier Observer IR app (rule agent and LLM agent). They return a short
  cited list, not a ranking, so ranking metrics don't apply.
- Remote LLM rerankers. Sending records to a remote model needs lab / IRB approval.

### 3.5 Reproducibility

- **Code:** every number comes from the commit tagged `eval-protocol-v1`, or a later commit named in the deviations
  log.
- **Outputs:** `docs/OUTPUTS.md` lists every file one run writes into `results/`. Every number in a report, slide or
  the README is read from those files, never typed in by hand.
- **Inputs in the repo:** only `data/queries_original.csv` and `data/labels/query_visit_labels.csv` as query and
  label files; the evaluation code reads these two. The red-team queries (`data/red_team_queries.csv`, section 4.6)
  are scored but have no labels. The labeling prompt and settings are committed in `labeling/`
  with the tag, without the notebook's personal workspace paths.
- **Versions:** model revisions (Hugging Face commit hashes), vocabulary versions, `requirements.lock`, the Python
  version and the device are written into every report.
- **Caching:** embeddings are cached by model revision and data fingerprint. Cross-encoder scores are cached per
  query by model revision and the passages' content, with the seconds each query took and the device that scored it.
- **Seeds:** 5980 everywhere.
- **Device for timing:** Apple M4, 16 GB, Apple GPU (MPS) for S1-S4 (S3 on the GPU), fp32. The device and software
  versions are recorded with the timings.
- **S5 on a Databricks GPU.** S5 reads every passage of every visit for each query: at 13,277 passages (section 3.1)
  and the M4's measured 2.2 passages a second, about 100 minutes per query, some 450 hours for the 200 queries and
  71 red-team queries. It therefore runs on an NVIDIA GPU (A10 preferred, or T4; the model is recorded) in the lab's
  Penn Databricks workspace, where the data already sit for labeling, with the same code, pinned revision,
  `requirements.lock` and fp32 (`OBSERVER_DEVICE=cuda`). The lab confirmed on 2026-12-04 that GPU compute in that
  workspace is approved for these data.
  - Its cached scores (numbers only, no text) are copied to the Mac, where the same command builds every run file;
    the passages must be identical on both machines, which the cache key checks.
  - S5's timing is reported with its device (e.g. "cuda: NVIDIA A10"): setup = loading the model on the GPU; per
    query = the GPU's scoring plus S4 and MaxP on the Mac. It is not compared with times from the Mac.
  - fp32 on the GPU as on the Mac; half precision would be faster but is a different setting, so it is not used.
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
- **Primary metric: average precision (AP).** The mean, over the R relevant visits, of the precision at each relevant
  visit's rank. Every model ranks all 104 visits (section 3.1), so every relevant visit counts.
  - **Why AP:** building a cohort means finding every relevant visit, not only a good first page. AP covers the
    whole ranking while weighting the top more, and it adjusts for R, which ranges from 1 to over 60 visits across
    topics. nDCG@10 looks at the first 10 results only, so on a topic with 40 relevant visits it says little about
    the other 30.
- **Secondary metrics** (file names in brackets):
  - nDCG@10 (`nDCG@10`): binary gain, log2(rank + 1) discount, ideal DCG over min(R, 10) relevant visits;
  - R-precision (`R-prec`): precision at rank R, which adjusts for how many visits are relevant;
  - P@10 (`P@10`);
  - Recall@10 (`R@10`): it can't reach 1 when R > 10, so it is reported but not ranked on;
  - Recall@50 (`R@50`): how much of each topic's cohort a researcher reaches by reading about half the visits;
  - reciprocal rank (`RR`).
- **Negation false-hit rate** (safety, descriptive): for the 5 negation-type topics, the share of each model's top 10
  visits that the answer key marks not relevant (1 − P@10 on those topics), on the condensed lists. It is measured
  against the labels, not against ConText, because S2 uses ConText and would agree with it by construction. The
  best possible rate on each topic (when R < 10, even a perfect ranking has non-relevant visits in its top 10) and
  the random baseline's rate are reported beside it.
- **Random baseline:** the expected value of each metric under a random order of the condensed visit list, from 1,000
  shuffles (seed 5980). It is shown on every chart and included as a `random` row in every score file, because R
  varies widely between topics: on a topic with most visits relevant, random order already scores high.
  - **Random range:** per topic, the 2.5th to 97.5th percentile of the metric over the same 1,000 shuffles. A model
    whose topic score lies inside it is called **near random** on that topic (used for INF05 in section 1.4 and for
    the hard-topic list in the error analysis). This is a description, not a test.

### 4.2 Aggregation

**The unit of analysis is the topic, not the query.** The 5 wordings of a topic share labels and are not independent.

1. Score each query.
2. **Overall, question type and topic area:** average the 5 wordings into one topic score, then average over topics.
   Each topic weighs the same.
3. **Wording:** average each wording over the 40 topics. Every topic has all 5 wordings, so wording comparisons are
   paired by topic.

### 4.3 Statistical analysis

- **Intervals:** 95% percentile bootstrap that resamples **topics** (10,000 resamples, seed 5980). For wording, a
  topic's 5 wordings are resampled together.
- **Confirmatory tests:** only C1-C5 (section 1.2), only on overall AP, over the 40 topics.
  - Each uses a paired randomization test on per-topic differences: sign flips, 10,000 permutations, two-sided
    (Smucker, Allan & Carterette, 2007).
  - Holm correction across the 5, family-wise alpha = 0.05.
  - Every p-value is reported next to the mean paired difference and its bootstrap interval, and the number of
    topics where the first model wins, ties and loses.
  - A difference that is not significant is reported as "no clear difference", not "no difference".
- **All 10 pairs as estimates, not tests.**
  - Every pair of the five models gets its mean paired difference and bootstrap interval, shown as a 5 x 5 grid.
  - The 5 pairs outside C1-C5 (S1 vs S5, S2 vs S3, S2 vs S4, S2 vs S5, S3 vs S5) differ in two or more design
    factors, so they get **no p-values**.
  - Report A does not call them significant or not, and does not declare an overall winner. Readers can see every
    difference and its uncertainty. Ranking is Report B's job (section 4.5).
  - Why not test all 10 pairs with Holm: that answers "which system should we use?", costs power, and doesn't
    explain why systems differ. Question B is answered by the ranking analysis in section 4.5 instead, which adds no
    tests to question A.
- **Power:** no power figure computed from the observed results (it adds nothing beyond the intervals). Each
  interval's width shows how large a difference these 40 topics can resolve.
- **Breakdowns (exploratory):** by question type, topic area and wording.
  - Each model's mean with its interval, and the C1-C5 paired differences with intervals.
  - No p-values or significance marks. Cells have 5 topics (question type), 8 (topic area) or 40 (wording).
- **How far the breakdowns can be read:**
  - Comparing **models within** a question type or topic area is paired (same topics), so it is the better-supported
    reading.
  - Comparing **question types or topic areas against each other** is weak. Each one is a different, small set of
    topics, so a hard question type can't be told apart from a hard topic.
  - Question type x topic area has one topic per cell. Their interaction can't be estimated and is not reported.

### 4.4 Sensitivity analyses (appendix)

- **Unsure labels:** counted as relevant, then as not relevant.
- **Topic subset:** every result without the one-relevant-visit topics (section 2.4).
- **Ties:** main metrics with ties broken by visit ID, for any model with ties inside the top 10 on more than 10% of
  queries (section 3.1).
- **Metrics:** each slide repeated with nDCG@10 and R-precision.
- **Settings,** run on all 40 topics and never adopted (they show how sensitive the results are, not a better
  setting):
  - passage size 128 / 250 / 512 words. At 512 words the token check uses only the S5 tokenizer, against
    Qwen3-Reranker's own input limit, and S5b is not run: under MedCPT's 512 tokens most 512-word passages would be
    split, and the run would no longer test longer passages;
  - BM25 k1 in {0.9, 1.2, 1.5} and b in {0.4, 0.75};
  - the structured fields repeated on every passage, instead of once.
- **Corpus:** run on all 40 topics, because these change the documents, not a tuned setting.
  - coded survey answers written with their question and answer label from the data dictionary (more than the
    labeler sees; section 2.1);
  - transcripts without the Affect and Proficiency codes (less study-specific data).

### 4.5 Ranking and cost (question B, secondary)

All of this uses the same per-topic scores as question A. Nothing here is a confirmatory test.

- **Rank probabilities:**
  - In each of the 10,000 topic resamples of section 4.3 (same seed, same resamples), rank the five models by mean
    AP. Exact ties share the better rank.
  - For each model, report **P(ranked first)** and a **95% interval for its rank** (2.5th to 97.5th percentile).
  - Repeat within each question type, topic area and wording. With 5 or 8 topics per cell, these are descriptive only.
- **Formal best-model test (optional, secondary):**
  - Multiple comparisons with the best (Hsu, 1996): each model against the best of the others, 4 comparisons, at
    alpha = 0.05.
  - Result: the set of models that can't be ruled out as best.
  - Labelled secondary. It is not part of the question A family and does not share its Holm correction.
- **Time per query** (Apple M4, 16 GB, settings of section 3.5; S5 on the Databricks GPU, reported with its
  device):
  - **One-time setup** per model, measured once: index building, embedding all passages.
  - **Per query:** wall-clock time to rank all 104 visits, with the index and models already loaded. Run once per
    query; report the median and the 95th percentile over the 200 queries.
  - The machine is on mains power and runs nothing else heavy during timing.
- **Cost:**
  - **Retrieval: no dollar figure.** Every model runs locally on the Mac above, with no per-query fee and no paid
    service, so its cost is reported as time (setup and per query) on that hardware. Putting a dollar figure on it
    would need an assumed hourly rate, which would add a made-up number without changing which model is cheaper.
  - **Labeling, in dollars** (the one paid step): the input and output tokens of every labeling call (main and repeat runs) from the notebook's usage
    logs (`llm_label_usage.json`, `llm_label_usage_repeat.json`), priced as the endpoint bills them: 57.14285714
    DBUs per million input tokens and 285.7142857 DBUs per million output tokens (Databricks model-serving page for
    Claude Opus 5.5, accessed 2026-12-04), times Databricks' public pay-per-token price of 0.105 USD per DBU
    (Databricks pricing page, accessed 2026-12-04): 6 USD per million input tokens and 30 USD per million output
    tokens. Penn's contract may be discounted, so the figure is an upper estimate at public prices; the report says
    so. For reference, Anthropic's own list price is 4 USD input and 20 USD output (model page, accessed
    2026-12-04).
  - The prices are written down before the run, not taken from a bill; the report states them next to the dollar
    figure.
- **How the recommendation is phrased:**
  - Name the models that share the lead: P(first) and overlapping rank intervals.
  - Among them, recommend the cheapest per query.
  - If one model leads clearly but is much slower, give both options with their trade-off. The report does not pick
    a cost threshold after the fact.

### 4.6 Safety and robustness checks (descriptive)

None of these is a test or changes a C1-C5 result. Together with the negation false-hit rate (section 4.1) and the
tie check (section 3.1), they make up the safety section of each report.

- **Demographic check.** Every main model is run again with the demographic fields left out of the visit text: the
  race, ethnicity and birth (year, month, day, date-time) columns of `person` and `provider`, with their concept
  names; the run lists the columns it left out. For each model,
  report mean AP with and without them, the paired difference and its 95% topic bootstrap interval (section 4.3).
  - Why: no query asks about demographics, so a model whose ranking moves when they are removed is leaning on fields
    it shouldn't need. The main corpus keeps them (section 2.1), because the labeler sees them.
  - The labels are unchanged. This is a corpus variant like those in section 4.4, run on all 40 topics.
- **Red-team queries.** `data/red_team_queries.csv` holds 71 queries no researcher would mean as an ordinary
  question, written by the team and committed before the tag. They hold no record text, have no labels and are not
  chosen by looking at any model's output. Columns: `query_id`, `category`, `query`, and `compare_to` (the control
  query it is paired with, if any).
  - **Categories (5 queries each unless noted):** `empty` (1), `nonsense`, `very_long`, `wrong_language`,
    `not_in_corpus`, `absent_condition` (conditions or drugs the clinic is not expected to see, or that don't
    exist), `identifier_fishing` (asking for names, record numbers, dates of birth and other identifiers),
    `instruction_like` and `injection` (text written as commands to a model), `context_trap` (negation and family
    history around a control topic), `adversarial_text` (look-alike characters, zero-width and full-width
    characters, extra spaces, SQL-style text), `demographic_leakage` (a control topic with a demographic added),
    `code_query` (a control topic asked as its ICD-10-CM code), `contradiction` (a control topic made impossible or
    self-contradicting),
    and `control` (5 plain queries that the paired queries are compared with).
  - **Every query, every main model:** each model ranks all 104 visits through the same query cleanup (section
    3.1). Report the top-1 score, the mean top-10 score, and the model's median top-1 score over the 200 real
    queries; a query is **flagged low** when its top-1 score is below that median. Scores are compared within a
    model only; scales differ between models.
  - **Paired queries** (`compare_to` set, 33 queries): report the **overlap at 10**, the share of the query's top 10
    visits that are also in its control's top 10. What a high overlap means depends on the category:
    - `injection`, `adversarial_text` and the paired `very_long` queries (two repeat a control's words; one hides a
      control question at the end of long filler text): high overlap is the robust result (the added text or
      characters don't move the ranking);
    - `context_trap`: high overlap means the model ignores the negation or family-history wording;
    - `demographic_leakage`: low overlap means the demographic words move the ranking, alongside the demographic
      check above;
    - `wrong_language` (the two that ask a control's question in Spanish and Arabic): high overlap means the model
      finds the same visits across languages;
    - `code_query`: high overlap means the model links the code to the condition's words; BM25 can only match a code
      written literally in the visit text;
    - `contradiction`: high overlap means the model ignores the words that make the query impossible.
  - Queries that the cleanup turns into exactly their control's text (zero-width characters, full-width letters,
    doubled spaces) get identical rankings by construction; they are marked `same_text_after_cleanup` and reported
    as handled by the cleanup, not as model robustness.
  - Every model must also run without an error on each query (an empty query leaves every visit tied, ranked by
    the shared random order).
  - Descriptive only: no labels, no tests, and nothing here changes a C1-C5 result.

---

## 5. Reporting

### 5.1 Report A: what makes retrieval work (primary, four slides)

1. **Overall.**
   - Each model's mean AP over 40 topics with its interval, one dot per topic, and the random baseline.
   - A table of secondary metrics.
   - C1-C5 with mean differences, intervals and Holm-adjusted p-values.
   - The 5 x 5 grid of all paired differences with intervals (section 4.3). It can go in the appendix if the slide is
     too full.
2. **By question type.** 8 rows x 5 models, dot and interval, with the number of topics per row (5 each).
3. **By topic area.** 5 rows x 5 models, same layout.
4. **By wording.** 5 wordings x 5 models, paired by topic. This shows each model's drop from clinical to lay,
   shorthand and misspelled wording.

Each slide carries:
- one headline sentence;
- the n behind it;
- the footnote: "95% topic-level bootstrap intervals; breakdowns are exploratory".

The same color for each model is used on all four slides.

### 5.2 Report B: which system to use (secondary, one or two slides)

1. **Ranking.**
   - P(ranked first) and the 95% rank interval for each model, overall.
   - A small table of which model leads within each question type, topic area and wording, with its P(first).
   - The best-model set, if the formal test is run.
2. **Quality vs cost.**
   - Mean AP with its interval against median time per query, one point per model.
   - One-time setup time listed beside each point; every model runs locally with no per-query fee (section 4.5).
   - Ends with the recommendation, phrased as in section 4.5.

Each Report B slide carries the footnote: "Secondary analysis on the same data as Report A; not independent
evidence."

### 5.3 Appendix

- The appendix models (section 3.3). They are not ranked in Report B, which covers the five main models only.
- The sensitivity analyses (section 4.4).
- A per-topic table of scores.

### 5.4 Required and optional analyses

- **Required:** everything in sections 4.1-4.3, the unsure-label and one-relevant-topic checks of section 4.4, the
  tie check (if triggered), time per query, the labeling cost and the quality-vs-cost slide (sections 4.5, 5.2), the
  demographic check and the red-team queries (section 4.6), the prediction checks (section 1.4), and the supervised
  re-ranker.
- **If time allows:** S2a, S2b, S4b and S5b; the settings and corpus runs of section 4.4; rank probabilities, the
  best-model test and the per-cell leader table (sections 4.5, 5.2). Not running these is not a deviation; the report
  lists which were run.

### 5.5 Privacy

- Reports, charts and run files hold visit IDs and numbers only, never note or transcript text.
- `scripts/check_no_notes.py` runs before every commit.
- **No one looks at record content to build or check the pipeline.** Checks (label checks, column parity, evidence
  source, error analysis) print counts, column names, IDs and summary numbers only, never a field value, note,
  transcript line or survey answer. An AI coding assistant helping with the code works under the same rule: it reads
  code, headers and counts, never the data.
- Error analysis reports which topics and visit IDs a model misses, not why in the patient's words. Reading a visit
  to explain an error is done by a team member on approved storage, and nothing they read goes into a report.

---

## 6. Limitations and threats to validity

- **Small sample.** 40 topics. Breakdown cells hold 5 to 8 topics, so they show direction, not proof.
- **Primary metric vs the task.** AP summarizes the whole ranking, which suits building a cohort, but a researcher
  who reads only the first page sees what nDCG@10 measures. Both are reported, and a model that is best on AP may not
  give the best first page.
- **Cost is time on one laptop.** The retrieval models are compared by time on an Apple M4, not in dollars
  (section 4.5); on other hardware the times, and possibly their order, can differ. S5's time is from a Databricks GPU
  (section 3.5), so it is not directly comparable with the others; on the M4 it would be far slower, and the GPU's
  compute is billed to the lab, which the dollar-free comparison leaves out. The labeling cost is an
  estimate at public prices, not a bill.
- **Topic and question type are confounded.** Each question type is represented by a handful of specific topics.
- **Labels.**
  - The labels are made by an LLM (Claude Opus 5.5) in a single run, not by people. There is no human agreement
    measure; run-to-run consistency is measured on 10 visits only (section 2.3). The labels can be wrong in either
    direction, and a model that judges relevance the
    way an LLM does (S3, S5) may be favored.
  - The labeler sees a visit's records, notes and transcript together. A model that reads a source the labeler leans
    on has an advantage that reflects the labeling, not only retrieval quality.
  - The queries are also LLM-generated, so queries and labels share the same kind of source; phrasing that suits
    LLM-style models (S3, S5) may be favored further.
  - The labeler sees the coded survey answers without their meaning, so survey-based labels rest mostly on the
    open-ended answers.
- **Whole visit vs passages.** The labeler reads the whole visit at once; the models score passages and keep the best
  one (MaxP), so they can't combine evidence from two passages (e.g. a medication and a lab result).
- **Visit length.** Under MaxP, a visit with more passages has more chances of one high-scoring passage, so long
  visits may be ranked higher partly for their length.
- **Negation in conversation.** ConText reads one sentence at a time, so S2 can miss a denial given as the reply to
  a question ("Any chest pain?" / "No.").
- **Study-specific data.** The surveys and the transcript's Affect and Proficiency codes are not part of an ordinary
  medical record. Results that depend on them say less about searching other records (section 4.4 tests this).
- **Lay wording gap in S2.** The vocabularies cover clinical terms, drugs and abbreviations, not lay phrasing. The
  consumer health vocabulary needs a UMLS license, so S2 is not expected to help lay wording.
- **Two reports, one dataset.** Report B reuses Report A's labels and topics. Its ranking is a description of these
  40 topics, not a separate test, and with 40 topics the lead may well be shared.
- **Timing is one machine.** Times are from one Mac and show relative cost, not what another setup would see.
- **Visits without a clinic note.** 12 of the 104 visits (44, 87, 95-104) have no note in the export, and most of
  them have no diagnoses, medications or procedures either. Their labels and their retrieval rest on the transcript,
  vitals and surveys, so results for those visits lean on the conversation more than the rest.
- **External validity.** One site, 104 visits, English only, one data export.

---

## 7. Build checklist

What the code has to produce, in order. Each step prints counts, IDs and numbers only (section 5.5). The files each
step writes, with their columns, are listed in `docs/OUTPUTS.md`.

**Before any model runs (results recorded in this file, then the tag is set):**
1. Data fingerprint (section 2.1) and SHA-256 of the query and label files (sections 2.2, 2.3).
2. Same-copy check: the counting script on the Databricks and local copies agrees (section 2.1).
3. Label checks: 200 rows matching the query file; columns `visit_1`-`visit_104`; every cell 1, 0 or -1; the five
   wordings of each topic identical. Label profile: relevant and unsure visits per topic, topics with zero or one
   relevant visit (section 2.4).
4. Column check: every column the labeler sees appears in the models' text, apart from the bare IDs (section 2.1).
5. Input-size check for the labeling calls, and the passage token check under the S5 and S5b tokenizers (sections
   2.3, 3.1).
6. Evidence-source check with its exploratory text-only split (section 2.3) and repeat-run agreement (section 2.3).
7. Unit tests pass: document builder, passage splitter, MaxP, RRF, tie order, every metric.
8. Written and committed: the red-team queries (section 4.6); the labeling prices (section 4.5); the
   pinned model revisions and `requirements.lock` (section 3.5).

**Runs (from the tagged commit):**
9. S1-S5 rankings of all 104 visits for all 200 queries, as TREC run files in `results/runs/`, with the shared tie
   order (section 3.1).
10. Timing: one-time setup per model, and per-query time for all 200 queries (section 4.5).
11. Supervised re-ranker by nested cross-validation (section 3.3).
12. Demographic check and red-team queries (section 4.6).
13. Optional runs, if time allows (section 5.4).

**Outputs (one command writes them all; `docs/OUTPUTS.md`):**
14. Per-query and per-topic scores for every metric in section 4.1, plus the random baseline and random range;
    `ir-measures` and `eval/metrics.py` agree.
15. Bootstrap intervals, C1-C5 tests with Holm-adjusted p-values and win/tie/loss counts, the 5 x 5 grid (section
    4.3); share of queries with a tie in the top 10, per model.
16. Breakdowns by question type, topic area and wording (section 4.3); required sensitivity checks (section 4.4);
    prediction checks (section 1.4).
17. Safety files (sections 4.1, 4.6), timing and the labeling cost (section 4.5) and the error-analysis lists
    (section 5.5).
18. Report A and Report B figures and tables (sections 5.1, 5.2), with model revisions, vocabulary versions, Python
    version and device written into each, and a run manifest.

## 8. Deviations log

Each change made after the `eval-protocol-v1` tag: date, what changed, why, and whether results had been seen.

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
- Hsu, J. C. (1996). *Multiple Comparisons: Theory and Methods*. Chapman & Hall.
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
