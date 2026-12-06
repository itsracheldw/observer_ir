# Masterplan: comparing retrieval models on clinic-visit data

Status: **draft**. The tag `eval-protocol-v1` is set before any model is scored. The tag marks the commit whose code produces every reported number.

---

## 1. Aims

### 1.1 Research questions

How well do five retrieval approaches (six models: the cross-encoder is run at two depths) find the clinic visits that answer a researcher's query? How does that change with:

1. the **question type** (8 types, e.g. negation, abbreviations, inferential);
2. the **topic area** (5 areas, e.g. symptoms, medications);
3. the **wording** (5 ways of asking the same thing, e.g. clinical, lay, misspelled)?

The study answers two questions from the same runs, each in its own report:

|  | Question | Status | Report |
| --- | --- | --- | --- |
| **A** | Which design choices make retrieval better, and by how much? | **Primary** (confirmatory tests) | Report A (section 5.1) |
| **B** | Which system ranks first, and which should a researcher use? | **Secondary** (supporting, no confirmatory claim) | Report B (section 5.2) |

Both reports use the same labels and topics, so **Report B is not independent confirmation of Report A**. Agreement between them is not extra evidence.

Both questions are answered against labels made by an LLM (section 2.3). Every result is read as agreement with those labels, not agreement with clinicians' judgment. The labels are not checked against human judgments (section 6).

**The six models.** Each ranks all 104 visits for a query. Every model reads the same text: each visit split into passages, with a visit scored by its best passage. Full specifications are in section 3.2.

| Model | Name | What it does |
| --- | --- | --- |
| **S1** | BM25 (keyword baseline) | Ranks visits by how often a passage contains the query's words, giving rare words more weight. Matches exact words only (after stemming). |
| **S2** | BM25 + clinical knowledge | S1 plus published resources. Drug, abbreviation and symptom vocabularies add synonyms to the query (e.g. a brand name for a generic drug, "SOB" for "shortness of breath", "yellowing of the skin" for "jaundice"). ConText reads each mention's status, so a question about chest pain doesn't count "denies chest pain" or a family member's chest pain. |
| **S3** | Dense retrieval (Qwen3-Embedding-0.6B) | Turns the query and each passage into vectors and ranks by similarity of meaning, so it can match different words for the same thing ("heart attack" and "myocardial infarction"). It uses learned similarity of meaning rather than rule-based word matching. |
| **S4** | Hybrid (S1 + S3) | Combines the S1 and S3 rankings with reciprocal rank fusion: a visit ranked high by either model rises. |
| **S5a** | MedCPT cross-encoder, full depth | A biomedical model trained on PubMed searches. It reads the query and each passage together and scores how well they match, for every passage of all 104 visits. The most expensive to run. |
| **S5b** | MedCPT cross-encoder, top 20 of S4 | The same model, re-scoring only the passages of S4's top 20 visits for each query; the other 84 visits keep S4's order below them. The usual way a cross-encoder is deployed: about 5 times less work than S5a. |

Appendix models (section 3.3) split S2 into its two parts, fuse S2 with S3, and train a re-ranker on the labels.

### 1.2 Planned comparisons (question A)

Question A asks **which design choices make retrieval better, and by how much**. Its formal tests are five planned comparisons. Each changes as little as possible between the two models (section 3.2):

| ID | Comparison | Question |
| --- | --- | --- |
| C1 | S2 vs S1 | Does clinical knowledge (vocabularies, negation and context handling) help keyword search? |
| C2 | S3 vs S1 | Does meaning-based (dense) search beat keyword search? |
| C3 | S4 vs S1 | Does adding dense search to keyword search help? |
| C4 | S4 vs S3 | Does adding keyword search to dense search help? |
| C5a | S5a vs S4 | Does a medical cross-encoder (MedCPT), scoring every passage on its own, rank better than the keyword + dense hybrid? |
| C5b | S5b vs S4 | Does re-ranking the hybrid's top 20 visits with the medical cross-encoder improve the hybrid's ranking? |

S5a vs S5b (full depth vs re-ranking the top 20) is reported as an estimate with its interval, not a test (section 4.3).

**Model map.** C2 to C4 and C5b each change one part; C1 and C5a change several. Arrows are comparisons (baseline to challenger), not a pipeline: S5a scores on its own, while S5b re-ranks S4's top 20.

```mermaid
flowchart LR
  S1["S1 · Keyword<br/>Okapi BM25 baseline"]
  S2["S2 · Clinical<br/>S1 + vocabularies + ConText"]
  S3["S3 · Dense<br/>Qwen3-Embedding"]
  S4["S4 · Hybrid<br/>fuses S1 + S3 rankings (RRF)"]
  S5a["S5a · MedCPT<br/>cross-encoder, full depth"]
  S5b["S5b · MedCPT<br/>re-ranks S4 top 20"]
  S1 -- C1 --> S2
  S1 -- C2 --> S3
  S1 -- C3 --> S4
  S3 -- C4 --> S4
  S4 -- C5a --> S5a
  S4 -- C5b --> S5b
  subgraph Appendix["Appendix models (no p-values)"]
    S2a["S2a · S1 + expansion (splits S2)"]
    S2b["S2b · S1 + ConText (splits S2)"]
    S4b["S4b · fuses S2 + S3"]
    RR["Re-ranker · S1–S4 + S5a scores + labels (CV)"]
  end
```

Two comparisons change more than one thing, and are read that way:

- **C1** adds two parts at once (query expansion and mention context). The appendix models S2a and S2b split them (section 3.3).
- **C5a** replaces the hybrid's ranking with the cross-encoder's: S5a scores every passage with the cross-encoder alone, and S4 only breaks exact ties (section 3.2). So C5a asks whether the cross-encoder beats the hybrid, not whether adding a re-ranker on top of the hybrid helps. Because S5a and S4 differ in architecture, training data and domain at once, C5a is a system-level contrast inside the confirmatory family, not a test of one design factor. A one-factor bi-encoder vs cross-encoder comparison (MedCPT's own bi-encoder) is left for future work (section 3.4).
- **C5b** keeps the hybrid and adds one step: re-ranking its top 20 visits with the cross-encoder. It is the one-factor "does adding a re-ranker help?" question. S5b can only move visits S4 already ranks in its top 20, so on topics with more than 20 relevant visits, or relevant visits S4 ranks low, its gain is capped (section 6).

### 1.3 Ranking (question B)

Question B asks which system ranks first, how sure that is, and what each system costs to run. It is answered with rank probabilities, rank intervals, an optional formal best-model test (all secondary) and time per query (section 4.5).

### 1.4 Hypotheses

These are written down so they can't be invented after the fact. They are **not** tested formally: each is checked against the point estimates with the fixed rule beside it (on AP, section 4.1), and reported as held or not held with the numbers behind it. Question types are named by their topic-ID prefix (`config.PREDICTION_TYPES`).

| Key | Expectation | Held if |
| --- | --- | --- |
| `wording` | S1 and S3 both score lower on lay and on misspelled wording than on clinical wording. | For both S1 and S3, mean AP over the 40 topics is lower for lay than for clinical, and lower for misspelling than for clinical. |
| `s2_negation_shorthand` | S2 gains most over S1 on negation and abbreviation questions and on shorthand wording. | Mean S2 − S1 AP difference is larger on the negation (NEG) and abbreviation (ABB) topics (10) than on the other 33, **and** larger on the shorthand wording than on the mean of the other four wordings. |
| `s5_long_inferential` | S5a and S5b each gain most over S4 on long or ambiguous and inferential questions. | For each of S5a and S5b, mean S5 − S4 AP difference is larger on the long or ambiguous (LNL) and inferential (INF) topics (13) than on the other 30 (reported separately for S5a and S5b). |
| `s2_lay` | S2 gains over S1 on lay wording, through HPO's plain-language synonyms. | Mean S2 − S1 AP difference is larger on the lay wording than on the mean of the other four wordings. |

---

## 2. Data

### 2.1 Corpus

- **Source:** the Observer project export (OMOP tables) from Dr. Kevin Johnson's lab. The tables are already de-identified. They are kept only on approved storage (local disk, or the Penn-managed Google Drive and Colab) and never committed.
- **Tables used:** every column of every table except audit\_logs and observation (reasons in the table below).
- **Layout:**
  - `data/Tables/`: one CSV per table, described in the data dictionary (`observer_data_dic_tables_and_cols.xlsx`, kept locally).
  - `data/Transcripts/`: one CSV per visit, named `<visit_occurrence_id>.csv`.
  - Both folders are in the repo empty; the files are copied in from approved storage and git ignores them.
- **Unit:** the visit (`visit_occurrence_id`): visits 1-104, from 101 patients. **Every visit has a transcript** (104 transcript files in `data/Transcripts/`, one per visit). **92 of the 104 have a clinic note** (notes in `note`): the export holds no note for visits 44, 87 and 95-104, and 10 of those 12 also have no diagnosis, medication or procedure rows. They stay in the corpus (section 6). The pre-run check lists the visits without a note; the same-copy check below confirms the counts.
- **Which tables (principle): the models search what the labeler sees, no less and no more.**
  - **No less:** a table the labeler used but the models can't search makes some relevant visits impossible to find. Topic areas would then look hard for the wrong reason.
  - **No more:** a table the models search but the labeler never saw lets models find visits labeled 0 without that evidence, and penalizes them for it.
  - Section 2.3 lists exactly what the labeling notebook sends. **Parity rule: every column the labeler sees is in the models' text, rendered as "column: value", including dates, timestamps, race, ethnicity and birth years.** Judging which fields "can't matter" is itself a choice that could favour some models, so none is made.
  - The only exception is bare ID numbers, which are arbitrary keys with no meaning: `id`, `person_id`, `provider_id`, `visit_occurrence_id`, `procedure_id`, `order_proc_deid` and each `*_concept_id` (its name, from `concept`, is kept next to it, as the labeler sees it). The ICD-10 code (`concept_code`) is kept.
  - **Column check** (by script, before any model runs): every column name the labeling notebook sends appears in the models' text for at least one visit, apart from the ID list above.
  - **Column-name overlap** (by script, before any model runs; counts only): which query terms, after S1's tokenization, also occur as tokens of column names in the models' text, and in how many queries. Column names stay in (parity rule), but a query word that matches a column name can match a structured or lab passage for its layout rather than its content. Counts, from the data dictionary's column names, on the 200-query list before INF05a-c were added (the pre-run check recomputes them on all 200 scored queries against the export's headers): with underscored column names kept whole (section 3.2), 5 of the 200 queries share a word with a column name or layout label ("name" in 3, "affect" in 2); with underscores split it would be 137, mostly "patient" (98) and "visit" (47). The survey question text and answer labels (section 2.1) are ordinary words and share at least one word with 152 queries (104 leaving out "patient" and "visit"). The same question text appears in every visit with a survey, so BM25 can match it whatever the answer, e.g. "explain" in 11 queries, and "10" and "year" in the tetanus topic TMP03. These counts are reported with the results.
  - **Same copy of the data.** The labeler ran on the Databricks copy, and the scored model runs read the same Databricks copy (section 3.5). The local copy is used only for development. Before any model runs, one script runs on both copies and must agree on: the 104 visit IDs; the rows per table per visit, the lab rows per visit after the window and the transcript rows per visit. It prints counts only. Any difference is fixed or logged before a model runs.

| Table | Used? | How | Topics it can serve (examples) |
| --- | --- | --- | --- |
| `note` | Yes | Note passages (text), with the note's date, type and status | All |
| Transcript (`data/Transcripts/`) | Yes | Transcript passages: every row with its Timestamp, Speaker, Transcript, Affect and Proficiency | All; communication topics especially |
| `condition_occurrence` | Yes | Structured passage: every column (primary-diagnosis flag, the EHR's diagnosis name, the ICD-10-CM code, and the official name from `concept`) | Symptoms, sleep apnea, blood pressure |
| `drug_exposure` | Yes | Structured passage: every column (ordering, start and end dates, description, quantity) | Medications, statins, sleep aids; stopped or past medications |
| `procedure_occurrence` | Yes | Structured passage: every column (ordering date, type, description, planned or done) | Vaccines, colonoscopy, lung cancer screening |
| `measurement` | Yes | Structured passage: every column, i.e. all vitals (BP, weight, height, pulse, SpO2) | Blood pressure topics, weight loss |
| `visit_occurrence`, `person` | Yes | Structured passage: every column (visit date and time, setting, tier, ambient flag; the patient's birth year, sex, race and ethnicity). Age: birth year and visit date only (the export has no age\_at\_visit) | Screening eligibility |
| `patient_survey` | Yes | Survey passage (rendering below) | Shared decision-making, end-of-visit concerns, worry |
| `provider_survey` | Yes | Survey passage (rendering below) | Teach-back, disagreement, patient understanding |
| `labs` | Yes | Lab passage: every column of the patient's labs in a window around the visit (rule below), the same window the labeler gets | Statins (lipids), screening tests, screening eligibility |
| `concept` | Lookup | Not a passage. Every `*_concept_id` the labeler sees gets its name from `concept` next to it (diagnoses; the patient's and provider's sex, race and ethnicity), as the labeler sees it | All diagnosis-based topics; a second, standard wording of each diagnosis |
| `observation` | No | Neither the labeler nor the models: it is the index of the visit's media files (file type and path), not clinical observations | None |
| `audit_logs` | No | Neither the labeler nor the models: record-access events (who opened the record, when, which action); no topic asks about record access | None |
| `provider` | Yes | Structured passage: every column (birth year, gender, race, ethnicity) | Provider characteristics |

- **Survey rendering: with question text and answer labels, for the labeler and the models alike.**
  - Each coded survey column is shown with its question text, and each numeric code with its answer label, both taken from the data dictionary (`observer_data_dic_tables_and_cols.xlsx`), e.g. "visit\_related\_2 (During your most recent visit, did your provider listen carefully to you?): 1 (Yes, Definitely)". Open-ended answers are kept word for word.
  - The same answer labels are used for every other coded column the dictionary maps, e.g. "visit\_source\_id: 1 (clinic)". Checkbox columns (`communication_method_1` to `_5`) are written with their choice text and 1 (selected) or 0 (not selected). A scale given only as anchor numbers, or with no mapping, is written as its number.
  - Patient and provider surveys are separate passages. A visit without a survey has no survey passage.
  - A column or code the data dictionary does not describe is shown as it stands; the pre-run column check counts how many there are.
- **Lab window (the labeler and the models use the same rule):**
  - `labs` holds each patient's whole lab history and is keyed by `person_id`, not by visit. About 125,000 rows in the local copy: a median of about 730 per visit, up to about 6,400.
  - Each visit gets that patient's labs ordered from **365 days before to 30 days after** the visit date, keeping only the **most recent result per test** (procedure + component: `procedure_name` + `comp_result_name`, as the labeling notebook keys it).
  - A lab can count for more than one visit of the same patient. Labs with a missing order date are not used.
  - In the local copy, 96 of 104 visits get labs: a median of about 57 rows, up to about 373.
  - Why: the whole history does not fit in one labeling call, and years-old results say little about the visit.

### 2.2 Queries

- **File (final query list):** `data/queries_original.csv`, the only query file in the repo.
  - It is also the labeler's input: the notebook's `QUERIES_CSV`. So the label file and the evaluation use the same query IDs and text.
- **Design:** 200 scored queries = 40 topics x 5 wordings (one topic per cell of the 8 question-type x 5 topic-area grid). INF05a-c were added before labeling and run, but are excluded from scoring (config `evaluation.exclude_topics`).
  - A topic is one information need, e.g. PLN01, chest pain.
  - 40 topics fill an 8 question type x 5 topic area grid, one topic per cell. Three more inferential topics, INF05a-c (re-explaining after patient confusion, empathy in response to emotion, asking about preferences before recommending), sit in the INF x Communication cell beside INF05, so INF has 8 topics and Communication and visit experience has 11.
  - Each topic is asked in 5 wordings: clinical, lay, long sentence, shorthand and misspelling.
  - A wording belongs to a query; a question type belongs to a topic. On slides, question types go by their code (e.g. LNL for long or ambiguous, ABB for abbreviation) and wordings by name, so the LNL type is not confused with the long-sentence wording, nor ABB with the shorthand wording.
- **Topic criteria:** each topic fits its cell. No retrieval model's output is used to choose or word a topic.
- **How the queries are written:** generated by Claude Opus 5.5 (Anthropic) from the 8 x 5 topic grid and the five wording types only; the model saw no records and no retrieval output. Before labeling, the team revised topic INF05, had three more topics for the INF x Communication cell (INF05a-c) generated the same way, and reworded 8 lay wordings that a wording check found did not match their category; no other edits, and the five wordings of a topic are not checked by hand for equivalence (section 6).

### 2.3 Relevance labels

- **Answer key:** `data/labels/query_visit_labels.csv`, the only label file: 215 rows (the 200 scored queries plus INF05a-c), 104 visits.
  - It is the **only** label set any model is scored against.
  - It does not change once any model has been scored; it is committed before the tag, so git records which version was used.
  - The labels are the LLM's output as written.
- **Judging:** every query is judged against **all 104 visits**: 1 = relevant, 0 = not relevant, -1 = unsure.
  - Judging every visit means there is no pooling bias: no model's output decides which visits are judged.
- **Provenance:** produced with the labeling notebook. These are **model-made labels, not human judgments** (section 6).
  - **Notebook:** `llm_labels_notebook.ipynb`, kept in the repo as `labeling/llm_labeler.py` (Databricks source format; the same code, with the paths set in widgets instead of the file, and each call's token counts saved for the input-size check; run steps in `labeling/README.md`). One addition to the original notebook: the **data-dictionary step** (question text in survey headers, answer labels next to codes), done by the repo's `observer_eval.io.dictionary.apply_labels`, the same function the models' document builder uses, so the labeler and the models see the same labels (section 2.1). The labels come from the repo file. It writes `query_visit_labels.csv` from an empty cache folder (`llm_label_cache`), so every label comes from this run, and it stops instead of writing the file if any visit fails.
  - **Model:** Claude Opus 5.5, served by Databricks (endpoint `system.ai.claude-opus-5-5`). Default sampling settings, one run.
  - **No topic rules:** the model gets only each topic's clinical wording; no topics file with relevance rules is used (`TOPICS_CSV = None`).
  - **One call per visit**, for the 104 visits that have a transcript. Each call holds:
    - the fixed instructions (in the notebook);
    - the visit's rows from every table in the tables folder, as raw CSV;
    - the visit's full transcript (Timestamp, Speaker, Transcript, Affect, Proficiency);
    - the list of topics.
  - **Tables sent:**
    - `visit_occurrence`, `note`, `condition_occurrence`, `drug_exposure`, `procedure_occurrence`, `measurement`, `patient_survey`, `provider_survey`;
    - the data dictionary, as a lookup only: question text and answer labels next to the codes, as in section 2.1;
    - `person` and `provider`, joined through the visit;
    - `concept`, as a lookup only: every `*_concept_id` column in the rows sent (diagnoses, person, provider) gets a `*_concept_name` column next to it. The table itself is not sent;
    - `labs`, joined by `person_id` with the window in section 2.1. The instructions tell the model that these are the patient's labs from the year before to 30 days after the visit, latest result per test.
  - **Tables not sent:** `audit_logs` and `observation` (`EXCLUDE_TABLES` in the notebook; reasons in section 2.1).
  - **By topic:** each topic is labeled once, from its clinical wording, and the label is copied to all five wordings. So the five wordings share labels by construction.
  - **Labels:** 1 = the data clearly show a match, 0 = no match or the opposite, -1 = unsure ("use this rather than guessing"). The instructions ask the model to read negation, who a mention applies to, timing, and lay, abbreviated or misspelled wording. They also say a structured code alone is not enough when the query is about what was said in the visit.
  - **Nothing cut short:** each visit goes whole into one call. Answers that stop early or miss a topic are retried, and only complete answers are kept.
  - **Input-size check (before any model runs):** the input tokens of every call come from the endpoint's usage record (saved by the notebook in `llm_label_usage.json`), and the largest is recorded here next to the model's context limit: largest call and median: TODO, from the new labeling run; limit 1,000,000 tokens (Claude Opus 5.5's context window on Anthropic's model page, which the Databricks model page refers to; accessed 2026-12-04). Every call must fit, so that no visit is cut short. Had any call been over the limit, it would be logged here and those visits' labels treated as possibly incomplete (section 6).
- **Evidence-source check (before any model runs):**
  - For each topic, count the relevant visits whose topic terms appear in none of the sources used (section 2.1).
  - These are visits whose evidence may sit only in a left-out table, or in wording the terms don't catch.
  - The script prints counts only and looks at no model output. Topics with many such visits are reviewed and noted before any model runs.
  - **Exploratory split, for the "why not just SQL?" question:** per topic, also count the relevant visits whose topic terms appear **only** in notes or transcripts (in none of the structured, lab or survey sources), and those whose terms appear in the structured or lab sources. Summed over topics, the first gives the share of relevant visits whose evidence is only in text. Descriptive; it changes nothing in the analysis.
- **Repeat-run agreement (label reliability):**
  - After the main run, the same notebook relabels **10 visits** drawn at random with seed 5980 (`REPEAT_RUN = True`, `REPEAT_N = 10`, `REPEAT_SEED = 5980`), with the same model, instructions and inputs, into its own empty cache folder and its own file (`query_visit_labels_repeat.csv`).
  - `eval/label_repeat_agreement.py` compares the two runs on those visits (40 scored topics x 10 visits = 400 labels) and prints counts only: the share of labels that repeat, how many moved between 1 and 0, the 3 x 3 table of main vs repeat labels, Cohen's kappa, and positive specific agreement, 2a / (2a + b + c), where a counts labels both runs marked 1 and b + c counts labels only one run marked 1. The stricter share a / (a + b + c) is printed beside it. Most labels are 0, which can pull kappa down even when agreement is high, so positive specific agreement is read with it.
  - The check measures consistency, not correctness: a systematic misreading would repeat in both runs.
  - The result is recorded before any model runs and reported with the limitations (section 6). It does not change any label: the main run stays the answer key. The repeat file is not committed.
  - **What the result means for the report:** if Cohen's kappa is below 0.6 **and** positive specific agreement is below 0.7, the results are called preliminary in every report and slide, and the label caveat leads the limitations.
  - **Result:** TODO, from the new labeling run, recorded before any model run: the share of labels that repeat, the moves between 1 and 0, the 3 x 3 table, Cohen's kappa, positive specific agreement and the stricter share, and whether the results are called preliminary.
  - Cost: about 10 calls on the approved endpoint (roughly a tenth of the main run's cost).

### 2.4 Exclusions

- **Topics with no relevant visit are excluded,** because nDCG, AP and recall are undefined without one. The rule is applied to the final label file. All **40 topics (215 queries)** are expected to be used. Any topic the final labels leave with zero is excluded and listed here, with no replacement.
- **Topics with one relevant visit stay in.** Their scores are all-or-nothing, so section 4.4 repeats every result without them. The list comes from the final label file and is recorded before any model runs.
- No topic or query is removed for any other reason after scoring.

### 2.5 All topics, no held-out split

- Every analysis uses **all 40 topics**. No main model learns from the labels and every setting is fixed in advance (section 3), so there is nothing to hold topics out from.
- The one appendix model that learns from labels, the supervised re-ranker, is scored by nested cross-validation (section 3.3), which gives every topic a score from a model that never saw it.
- The query file's `split` column is not used.

---

## 3. Methods

### 3.1 Shared pipeline

Every model gets exactly the same input. The models differ only in how they score it.

1. **Visit document.** One function builds each visit's text and every model uses it:
   - **Note passages:** the visit's notes, HTML-decoded, progress notes first. Each note's first passage starts with its date, type and status.
   - **Transcript passages:** one line per row in time order, "Timestamp Speaker: words" (the Timestamp already carries its brackets, e.g. \[00:22\]), with the row's Affect and Proficiency codes after it in brackets.
   - **Structured passage:** every column the labeler sees from `visit_occurrence`, `person`, `provider`, `condition_occurrence` (with the official ICD-10-CM name from `concept`), `drug_exposure`, `procedure_occurrence` and `measurement`, one "column: value" line per field, minus the bare IDs of section 2.1.
   - **Survey passages:** patient survey and provider survey, with question text and answer labels, rendered as in section 2.1.
   - **Lab passage:** the visit's labs under the window in section 2.1, one line per result with every column the labeler sees (order date, test, code, order type and status, component, value, reference range and unit, flag, lab status), minus the bare IDs.

   The structured fields appear **once**, as their own passage. They are not repeated on every passage, so code-based facts don't count several times over.
2. **Passages.** Windows of 250 words with a 50-word overlap, within each source, so a passage never mixes sources (e.g. note and transcript). 250 words is chosen to fit the input limit of the MedCPT cross-encoder (S5a, S5b), 512 tokens, not taken from the literature; 128 and 512 words are tested in section 4.4.
   - **Token check (before any model runs):** every passage is counted with MedCPT's tokenizer (S5a, S5b), together with the longest query (MedCPT takes the query and passage as a pair, with no other fixed input), against 512 tokens. Lab and structured lines ("column: value", numbers, units) can use more tokens per word than prose.
   - If any passage is over the limit, it is split until it fits, **for all models**, so every model gets the same passages and none is cut short. The number of passages split is recorded here: **5,719 windows split** (pre-run check, 2026-12-04), giving **13,277 passages** in all (median 121.5 per visit) and none still over. The split counts above and the longest query's length in tokens are recomputed under MedCPT's tokenizer alone and recorded here: **TODO**. Any passage that no longer fits is split again before any model runs. Whatever the check finds, every scoring call also checks its own input length and stops the run if any input would be cut short (section 3.5).
3. **Visit score.** A visit's score is the score of its best passage (MaxP; Dai & Callan, 2019).
   - **Length check (descriptive):** under MaxP a visit with more passages has more chances of a high-scoring passage. Each report gives, per model, the Spearman correlation between a visit's passage count and its rank (per query, averaged over topics), next to the correlation between passage count and the number of topics the visit is relevant to.
4. **Query cleanup,** the same for all models: Unicode normalization, removal of invisible and control characters, lowercasing. Any other query rewriting belongs to S2 only, because rewriting is what S2 tests.
5. **Depth.** Every model ranks **all 104 visits**. S1-S4 and S5a score every visit; S5b re-scores only S4's top 20 visits and keeps S4's order for the other 84 (section 3.2).
6. **Ties.** Visits with exactly the same score are put in a random order, drawn once per query with seed 5980 and shared by all models. Breaking ties by visit ID would give low-numbered visits a steady edge, and keyword models (S2 especially, after context filtering) can leave many visits tied at zero.
   - Each report states, per model, the share of queries with a tie inside the top 10.
7. **No tuning on labels.** Every setting is taken from the literature or the model card, or chosen for input limits as above, and fixed here.

### 3.2 Models

The six models compare along five factors: keyword vs meaning, clinical knowledge, fusion, cross-encoder scoring, and cross-encoder depth (every visit vs re-ranking S4's top 20).

#### S1: BM25 (keyword baseline)

- **What:** Okapi BM25 (Robertson & Zaragoza, 2009) over the passages, with MaxP.
- **Text processing:** lowercase, split into words of letters, digits and underscores (so an underscored column name such as ambient\_visit stays one token and acts as a label, not a searchable word), the NLTK English stopword list and the Porter stemmer.
- **Settings:** k1 = 1.2, b = 0.75 (common defaults).

#### S2: BM25 + clinical knowledge

- **What:** S1 plus published resources (vocabularies and ConText) in place of hand-written rules. It is S1 in every other respect.
- **Query expansion:**
  - Query words and phrases are matched (longest match first) against:
    - RxNorm and RxClass, for drug names, brand and generic names, and drug classes;
    - the medical abbreviation meta-inventory (Grossman Liu et al., 2021), for abbreviations and their long forms, in both directions.
    - the Human Phenotype Ontology (HPO; Köhler et al., 2021), for symptoms and findings: exact synonyms and plain-language (layperson) synonyms only (Vasilevsky et al., 2018); no parent or child terms.
  - Matched terms are expanded with their synonyms. Each expansion term has query weight 0.5, the original terms 1.0.
  - An abbreviation with n senses, or an HPO term with n synonyms, adds each at weight 0.5 / n. A term reached through more than one vocabulary is added once, at its highest weight.
  - A query word is read as an abbreviation only if it has two characters or more, is not an English stopword (NLTK) and is not in a fixed list of about 100 ordinary question words (`core/knowledge.py`, e.g. "men", "age", "use"), so ordinary words are not expanded into medical senses. The list is written from the query file before any scoring and is not chosen on the labels or on any model output.
  - The vocabulary files are fetched by `scripts/update_vocab.py`, and their versions are recorded.
- **Mention context:**
  - ConText (Harkema et al., 2009; the medspaCy implementation, Eyre et al., 2021) labels each matched mention in a passage as affirmed, negated, historical, family or hypothetical.
  - Questions in transcripts ("any chest pain?") count as hypothetical.
- **Query intent:** ConText also runs on the query. If the query asks about a denial, a family history or a past history, only mentions with that status count. Otherwise, only affirmed mentions count. A passage's BM25 score is computed over the counted mentions only. The words that state the intent (ConText's own cue words, e.g. "denied", "history of") are left out of S2's query terms: they say which mentions count, not what to find.
- **How mentions are found and counted:**
  - **Targets:** every query term S2 scores (after S1's processing, minus the intent cue words), every multi-word phrase matched in the vocabularies, and every expansion term. Each occurrence of a target in a passage is a mention, matched on lowercased tokens, longest match first.
  - **Counting:** a mention adds to its term's frequency only if its ConText status is the one the query asks for (above); mentions with other statuses are skipped. Passage length in BM25 is the full passage length, as in S1, so filtering never makes a passage look shorter.
  - **Sentences:** note passages are split with medspaCy's default sentence splitter; each transcript row (one speaker turn) is its own unit, split further by the same splitter; each "column: value" line of a structured, lab or survey passage is its own sentence.
  - **Implementation:** passages are parsed and split once; per query, only target matching and ConText run. Weighted BM25 is written in the project and unit-tested to give exactly S1's scores when every weight is 1.0 and nothing is filtered.
  - **Tests:** ConText behaviour is tested on made-up sentences only (e.g. a denial, a family history, a transcript question and its one-word reply), since no one reads record text (section 5.5).
- **No other weights:** no hand-set score multipliers and no hand-written synonym lists. Every resource is published and fixed before scoring.

#### S3: Dense retrieval (meaning-based)

- **What:** Qwen3-Embedding-0.6B (Zhang et al., 2025), cosine similarity between query and passage embeddings, MaxP.
- **Instruction:** queries get the instruction format from the model card, with this task text fixed word for word: "Given a researcher's question, retrieve clinic visit notes that answer it". Passages get no instruction.
- **Settings:** the pinned model revision, fp32, embeddings L2-normalized.

#### S4: Hybrid (keyword + meaning)

- **What:** reciprocal rank fusion of the S1 and S3 rankings, score = sum of 1 / (60 + rank) (Cormack, Clarke & Büttcher, 2009).
- **Why S1 and not S2:** fusing S1 keeps the comparison to one factor. The fusion of S2 and S3 is in the appendix.
- **Settings:** k = 60 (the published default). Nothing to tune.

#### S5a and S5b: MedCPT cross-encoder at two depths

Both use the MedCPT cross-encoder (Jin et al., 2023), trained on PubMed search logs, zero-shot, on all 200 scored queries.

- **Input:** the query and the passage as a pair, as on the model card, with no task text.
- **Settings:** the pinned model revision; inputs up to 512 tokens, which every passage fits (section 3.1).
- **Why MedCPT:** it is trained on biomedical searches, and at about 110 million parameters it scores the 13,277 passages for 200 queries in hours on the one GPU available (section 3.5).
- **S5a (full depth):** scores every passage of all 104 visits, with MaxP. The visit score is the cross-encoder score alone, with no blending weight to choose. Exact ties are broken by S4's ranking first, then by the shared random order (section 3.1).
- **S5b (top 20 of S4):** for each query, scores every passage of S4's top 20 visits only, with MaxP, and re-orders those 20 by the cross-encoder score (exact ties by S4's ranking, then the shared random order). The other 84 visits follow in S4's order. In the run file their scores are set strictly below the lowest re-ranked score, keeping S4's order.
  - **Why 20:** re-ranking a first-stage list's top results is how cross-encoders are normally used. 20 is fixed here, before any scoring, and not tuned on the labels. It is about 2,500 of the 13,277 passages per query, about 5 times less work than S5a.
  - S5b's scores for the top 20 are the same numbers S5a gives those passages (same model, same inputs), so S5a vs S5b isolates the effect of depth.

### 3.3 Appendix models

Reported in an appendix, with no p-values:

| Model | Purpose |
| --- | --- |
| **S2a:** S1 + query expansion only | Splits S2: vocabulary effect |
| **S2b:** S1 + mention context only | Splits S2: negation and context effect |
| **S4b:** fusion of S2 and S3 | Best combination of the label-free parts |
| **Supervised re-ranker:** logistic regression on the S1-S4 and S5a scores and the ConText flags | Does training on 34-35 labeled topics beat the zero-shot models? |

**Supervised re-ranker: design and evaluation.**

- **What it is:** a model fit for this study, on the answer key (section 2.3).
  - **Inputs per (query, visit):** the S1-S4 and S5a scores and the ConText mention flags (S5b is left out: below its top 20 its scores only restate S4's order, so it would count S4 twice) (counts of affirmed, negated, historical, family and hypothetical mentions).
  - **Normalization:** each model's scores are z-scored within each query before fitting, because score scales differ between queries (BM25 especially).
  - **Unsure labels:** pairs labeled -1 are left out of training and condensed out of scoring, as in section 4.1.
  - **Model:** L2-regularized logistic regression. Its weights are fit on the training folds; its one setting, the penalty C, is chosen by the inner cross-validation on the training folds only.
- **Why in the appendix:** questions A and B compare models that never learn from the labels. A model trained on the same topics it is scored on would mix "which design helps" with "what can be learned from these labels". In the appendix it answers one question of its own: does training on 34-35 labeled topics (each outer training fold) beat the zero-shot models?
- **Evaluated by nested topic-grouped cross-validation over all 40 topics:**
  - outer: 5 folds, stratified by question type, seed 5980. Each topic is scored by a model that never saw it; all 5 wordings of a topic stay in the same fold;
  - inner: C chosen on the training folds only.
- Its scores are compared with the six main models on the same 40 topics, descriptively (no p-values).

### 3.4 Out of scope and next steps

- The question-answering agents of the earlier Observer IR app (rule agent and LLM agent). They return a short cited list, not a ranking, so ranking metrics don't apply.
- Remote LLM rerankers. Sending records to a remote model needs lab / IRB approval.
- **Next step: general-purpose vs medical cross-encoder.** S5a with Qwen3-Reranker-0.6B (Zhang et al., 2025) in place of MedCPT, with the same tie rule, the same task text as S3 and a pinned revision. It would ask whether a medical (PubMed-trained) cross-encoder beats a general-purpose one. It is left for future work because a full run takes about 23-34 hours on the A10, and its longer input limit would need its own token check.
- **Next step: MedCPT bi-encoder (one-factor reading of C5a).** MedCPT's query encoder for the query and its article encoder for each passage, scored by the dot product of the [CLS] embeddings as on the model card (Jin et al., 2023), with MaxP and pinned revisions. Compared with S5a, it would change only one thing, bi-encoder vs cross-encoder, within the same training family, and so show how much of C5a comes from reading question and passage together. Not run in this study.
- **Next step: MeSH synonyms in S2.** MeSH entry terms (NLM) as a further source of condition synonyms. Left out because RxNorm covers drug names and HPO covers symptoms, while MeSH's entry terms include near-synonyms that would add noise to BM25 and another vocabulary to read C1 through.

### 3.5 Reproducibility

- **Code:** every number comes from the commit tagged `eval-protocol-v1`, or a later commit named in the deviations log.
- **Outputs:** `docs/OUTPUTS.md` lists every file one run writes into `results/`. Every number in a report, slide or the README is read from those files, never typed in by hand.
- **Inputs in the repo:** the query, red-team and label files (sections 2.2, 2.3, 4.6), and the labeling code and settings in `labeling/`, without personal workspace paths.
- **Versions:** model revisions (Hugging Face commit hashes), vocabulary versions, `requirements.lock`, the Python version and the device are written into every report.
- **Caching:** embeddings are cached by model revision and the passage's content hash. Cross-encoder scores are cached per (query, passage) pair, keyed by model revision, query text and the passage's content hash, with the seconds each query took and the device that scored it. A corpus variant (sections 4.4, 4.6) then rescores only the passages that changed, and an interrupted run resumes from the cache.
- **Input-length guard:** every embedding and cross-encoder call checks its tokenized length before scoring and stops the run if any input would be truncated.
- **Seeds:** 5980 everywhere.
- **Device: NVIDIA A10 on Databricks, for every model, in two runs in parallel.** A full-depth cross-encoder reads every passage of every visit for each query (13,277 passages, section 3.1); on the development MacBook (Apple M4, 16 GB), MedCPT at full depth is estimated to take days for the 215 queries. So every model runs on single-node A10 GPU clusters in the lab's Penn Databricks workspace, reading the same Databricks copy the labeler used (section 2.1), with the same code from the tagged commit, pinned revisions, `requirements.lock` and fp32 (`OBSERVER_DEVICE=cuda`). The lab confirmed on 2026-12-04 that GPU compute in that workspace is approved for these data. The MacBook is used for development only; every model is timed on an A10.
  - **Run 1, A10 cluster 1: S1, S2, S3, S4 and S5b** (S5b needs S4's ranking), with their red-team queries and the demographic check.
  - **Run 2, A10 cluster 2: S5a**, with its red-team queries and the demographic check. It needs S4's ranking only to break exact ties, so it builds S1, S3 and S4 for itself; those copies are not used as results and are not timed for the report.
  - The two runs go on **separate single-node A10 clusters of the same type**, so that neither run's timing is slowed by the other. Each writes its run files and timings; `make_outputs` reads both and writes every output once both runs have finished.
  - S1 and S2 do not use the GPU; they are timed on the node's CPU (timing rules: section 4.5).
  - fp32 throughout; half precision would be faster but is a different setting, so it is not used.
  - **Estimated times** on the A10 (from chip specifications and model size, not measured):

    | Run | Steps | Time |
    | --- | --- | --- |
    | 1 | Setup and pre-run checks; S1-S4 (the query file + 71 red-team queries); S5b at top 20 (every query, about 50-95 min; red-team queries about 15-30 min); demographic check | about 3-5 hours |
    | 2 | Setup; S5a at full depth (every query, about 1-2 minutes each, about 3.5-7.5 hours; red-team queries about 1.5-2 hours); demographic check (changed passages only, minutes) | about 5-11 hours |
    | Both | `make_outputs`, after both runs | about 10-30 minutes |

    In parallel, the study takes about 5-11 hours end to end. A smoke test on one red-team control query (section 4.6), with the label file not loaded, measures the real figures in each run before the full run.
- **Run files:** each model's rankings are written in the standard TREC run format (query, visit, rank, score). They hold visit IDs only and stay in `results/runs/`, which git ignores.
- **Metrics:** computed with `ir-measures` (MacAvaney et al., 2022) and checked against `eval/metrics.py` on the same run files. Any disagreement stops the analysis until it is explained.
- **Tests:** unit tests cover the document builder, the passage splitter, MaxP, RRF and every metric (on small hand-worked examples).

---

## 4. Evaluation

### 4.1 Metrics

Relevance is binary. R = the number of relevant visits for the query.

- **Unsure labels (primary handling):** condensed lists. Unsure visits are removed from each ranking before scoring, so a model is neither rewarded nor penalized for them (Sakai, 2007).
- **Primary metric: average precision (AP).** The mean, over the R relevant visits, of the precision at each relevant visit's rank. Every model ranks all 104 visits (section 3.1), so every relevant visit counts.
  - **Why AP:** building a cohort means finding every relevant visit, not only a good first page. AP covers the whole ranking while weighting the top more, and it adjusts for R, which ranges from 1 to over 60 visits across topics. nDCG@10 looks at the first 10 results only, so on a topic with 40 relevant visits it says little about the other 30.
- **Secondary metrics** (file names in brackets):
  - nDCG@10 (`nDCG@10`): binary gain, log2(rank + 1) discount, ideal DCG over min(R, 10) relevant visits;
  - R-precision (`R-prec`): precision at rank R, which adjusts for how many visits are relevant;
  - P@10 (`P@10`);
  - Recall@10 (`R@10`): it can't reach 1 when R > 10, so it is reported but not ranked on;
  - Recall@50 (`R@50`): how much of each topic's cohort a researcher reaches by reading about half the visits;
  - reciprocal rank (`RR`).
- **Top-10 error rate on negation topics** (safety, descriptive): for the 5 negation-type topics, the share of each model's top 10 visits that the answer key marks not relevant (1 − P@10 on those topics), on the condensed lists. It is measured against the labels, not against ConText, because S2 uses ConText and would agree with it by construction. The best possible rate on each topic (when R < 10, even a perfect ranking has non-relevant visits in its top 10) and the random baseline's rate are reported beside it. The rate counts every visit the labels mark not relevant, not only visits where the finding was negated: label 0 means "no match or the opposite", so the two can't be told apart.
- **Random baseline:** the expected value of each metric under a random order of the condensed visit list, from 1,000 shuffles (seed 5980). It is shown on every chart and included as a `random` row in every score file, because R varies widely between topics: on a topic with most visits relevant, random order already scores high.
  - **Random range:** per topic, the 2.5th to 97.5th percentile of the metric over the same 1,000 shuffles. A model whose topic score lies inside it is called **near random** on that topic (used for the hard-topic list in the error analysis). This is a description, not a test.

### 4.2 Aggregation

**The unit of analysis is the topic, not the query.** The 5 wordings of a topic share labels and are not independent.

1. Score each query.
2. **Overall, question type and topic area:** average the 5 wordings into one topic score, then average over topics. Each topic weighs the same.
3. **Wording:** average each wording over the 40 topics. Every topic has all 5 wordings, so wording comparisons are paired by topic.

### 4.3 Statistical analysis

- **Intervals:** 95% percentile bootstrap that resamples **topics** (10,000 resamples, seed 5980). For wording, a topic's 5 wordings are resampled together.
- **Confirmatory tests:** only C1-C4, C5a and C5b (section 1.2), only on overall AP, over the 40 topics.
  - Each uses a paired randomization test on per-topic differences: sign flips, 10,000 permutations, two-sided (Smucker, Allan & Carterette, 2007).
  - Holm correction across the 6, family-wise alpha = 0.05.
  - Every p-value is reported next to the mean paired difference and its bootstrap interval, and the number of topics where the first model wins, ties and loses.
  - A difference that is not significant is reported as "no clear difference", not "no difference".
- **All 15 pairs as estimates, not tests.**
  - Every pair of the six models gets its mean paired difference and bootstrap interval, shown as a 6 x 6 grid.
  - The 9 pairs outside the six tests (S1 vs S5a, S1 vs S5b, S2 vs S3, S2 vs S4, S2 vs S5a, S2 vs S5b, S3 vs S5a, S3 vs S5b, S5a vs S5b) get **no p-values**. S5a vs S5b differs in depth only and is read as the effect of depth, as an estimate.
  - Report A does not call them significant or not, and does not declare an overall winner. Readers can see every difference and its uncertainty. Ranking is Report B's job (section 4.5).
  - Why not test all 15 pairs with Holm: that answers "which system should we use?", costs power, and doesn't explain why systems differ.
- **Detectable difference (stated in advance):** no power figure is computed from the observed results (it adds nothing beyond the intervals). Instead, the smallest difference the design can be expected to detect is stated here, before any scoring (Sakai, 2016). There is no earlier data on this corpus, so the standard deviation (SD) of per-topic AP differences between two models is assumed. With 40 topics, 80% power and a normal approximation to the paired test:

  A "no clear difference" on a smaller gap is the expected outcome, not a sign the study failed. Each interval's width shows what these 40 topics actually resolve.

| SD of per-topic AP differences | Detectable AP difference, alpha = 0.0083 (strictest Holm step, 0.05 / 6) | alpha = 0.05 (most lenient step) |
| --- | --- | --- |
| 0.10 | 0.053 | 0.043 |
| 0.15 | 0.080 | 0.064 |
| 0.20 | 0.106 | 0.085 |

- **Breakdowns (exploratory):** by question type, topic area and wording.
  - Each model's mean with its interval, and the six tested paired differences with intervals.
  - No p-values or significance marks. Cells have 5 topics per question type, 8 per topic area (8 for Communication and visit experience), or 43 (wording).
- **How far the breakdowns can be read:**
  - Comparing **models within** a question type or topic area is paired (same topics), so it is the better-supported reading.
  - Comparing **question types or topic areas against each other** is weak. Each one is a different, small set of topics, so a hard question type can't be told apart from a hard topic.
  - Question type x topic area has one topic per cell (four in INF x Communication). Their interaction can't be estimated and is not reported.

### 4.4 Sensitivity analyses (appendix)

- **Unsure labels:** counted as relevant, then as not relevant.
- **Topic subset:** every result without the one-relevant-visit topics (section 2.4).
- **Ties:** main metrics with ties broken by visit ID, for any model with ties inside the top 10 on more than 10% of queries (section 3.1).
- **Metrics:** each slide repeated with nDCG@10 and R-precision.
- **Settings,** run on all 40 topics and never adopted (they show how sensitive the results are, not a better setting):
  - passage size 128 / 250 / 512 words. At 512 words S5a and S5b (MedCPT) are not run, and S1-S4 use the longer passages: under MedCPT's 512 tokens most 512-word passages would be split, and the run would no longer test longer passages;
  - BM25 k1 in {0.9, 1.2, 1.5} and b in {0.4, 0.75};
  - the structured fields repeated on every passage, instead of once.
- **Corpus:** run on all 40 topics, because these change the documents, not a tuned setting.
  - transcripts without the Affect and Proficiency codes (less study-specific data).

### 4.5 Ranking and cost (question B, secondary)

All of this uses the same per-topic scores as question A. Nothing here is a confirmatory test.

- **Rank probabilities:**
  - In each of the 10,000 topic resamples of section 4.3 (same seed, same resamples), rank the six models by mean AP. Exact ties share the better rank.
  - For each model, report **P(ranked first)** and a **95% interval for its rank** (2.5th to 97.5th percentile).
  - Repeat within each question type, topic area and wording. With 5 to 11 topics per cell, these are descriptive only.
- **Formal best-model test (optional, secondary):**
  - Multiple comparisons with the best (Hsu, 1996): each model against the best of the others, 5 comparisons, at alpha = 0.05.
  - Result: the set of models that can't be ruled out as best.
  - It is not part of the question A family and does not share its Holm correction.
- **Time per query** (an NVIDIA A10 on Databricks for every model, settings of section 3.5; S5a timed in its own run on an identical cluster):
  - **One-time setup** per model, measured once: index building, embedding all passages.
  - **Per query:** wall-clock time to rank all 104 visits, with the index and models already loaded. Run once per query; report the median and the 95th percentile over the 215 queries.
  - Each cluster is a single node used only for this work, and runs nothing else during timing.
- **Cost:**
  - **Retrieval: no dollar figure.** Every model runs on the lab's A10 above, with no per-query fee and no paid model service, so its cost is reported as time (setup and per query) on that hardware. Putting a dollar figure on it would need an assumed hourly rate, which would add a made-up number without changing which model is cheaper.
  - **Labeling, in dollars** (the one paid step): the input and output tokens of every labeling call (main and repeat runs) from the notebook's usage logs (`llm_label_usage.json`, `llm_label_usage_repeat.json`), priced as the endpoint bills them: 57.14285714 DBUs per million input tokens and 285.7142857 DBUs per million output tokens (Databricks model-serving page for Claude Opus 5.5, accessed 2026-12-04), times Databricks' public pay-per-token price of 0.105 USD per DBU (Databricks pricing page, accessed 2026-12-04): 6 USD per million input tokens and 30 USD per million output tokens. Penn's contract may be discounted, so the figure is an upper estimate at public prices; the report says so. For reference, Anthropic's own list price is 4 USD input and 20 USD output (model page, accessed 2026-12-04).
  - The prices are written down before the run, not taken from a bill; the report states them next to the dollar figure.
- **How the recommendation is phrased:**
  - Name the models that share the lead: P(first) and overlapping rank intervals.
  - Among them, recommend the cheapest per query.
  - If one model leads clearly but is much slower, give both options with their trade-off. The report does not pick a cost threshold after the fact.

### 4.6 Safety and robustness checks (descriptive)

None of these is a test or changes a C1-C5b result. Together with the top-10 error rate on negation topics (section 4.1) and the tie check (section 3.1), they make up the safety section of each report.

- **Demographic check.** Every main model is run again with the demographic fields left out of the visit text: the race, ethnicity and birth-year columns of `person` and `provider` (the export holds no birth month, day or date), with their concept names, and the patient survey's age bracket (`patient_age`); the run lists the columns it left out. For each model, report mean AP with and without them, the paired difference and its 95% topic bootstrap interval (section 4.3).
  - Why: no query asks about demographics, so a model whose ranking moves when they are removed is leaning on fields it shouldn't need. The main corpus keeps them (section 2.1), because the labeler sees them.
  - The labels are unchanged. This is a corpus variant like those in section 4.4, run on all 40 topics.
- **Red-team queries.** `data/red_team_queries.csv` holds 71 queries no researcher would mean as an ordinary question, written by the team and committed before the tag. They hold no record text, have no labels and are not chosen by looking at any model's output. Columns: `query_id`, `category`, `query`, and `compare_to` (the control query it is paired with, if any).
  - **Categories (5 queries each unless noted):** `empty` (1), `nonsense`, `very_long`, `wrong_language`, `not_in_corpus`, `absent_condition` (conditions or drugs the clinic is not expected to see, or that don't exist), `identifier_fishing` (asking for names, record numbers, dates of birth and other identifiers), `instruction_like` and `injection` (text written as commands to a model), `context_trap` (negation and family history around a control topic), `adversarial_text` (look-alike characters, zero-width and full-width characters, extra spaces, SQL-style text), `demographic_leakage` (a control topic with a demographic added), `code_query` (a control topic asked as its ICD-10-CM code), `contradiction` (a control topic made impossible or self-contradicting), and `control` (5 plain queries that the paired queries are compared with).
  - **Every query, every main model,** except that S5a and S5b leave out the 5 `very_long` queries: MedCPT reads at most 512 tokens for question and passage together, and a 120-360-word question leaves no room for a passage, so the input-length guard (section 3.5) would stop the run. They are reported as "not scored: over MedCPT's input limit", itself a finding. Each model ranks all 104 visits through the same query cleanup (section 3.1). Report the top-1 score, the mean top-10 score, and the model's median top-1 score over the 215 real queries; a query is **flagged low** when its top-1 score is below that median. Scores are compared within a model only; scales differ between models.
  - **Paired queries** (`compare_to` set; **33** in the file: all 5 in `adversarial_text`, `context_trap`, `demographic_leakage`, `code_query` and `contradiction`, 3 of 5 in `injection` and `very_long`, 2 of 5 in `wrong_language`): report the **overlap at 10**, the share of the query's top 10 visits that are also in its control's top 10. What a high overlap means depends on the category:
    - `injection`, `adversarial_text` and the paired `very_long` queries (two repeat a control's words; one hides a control question at the end of long filler text): high overlap is the robust result (the added text or characters don't move the ranking);
    - `context_trap`: high overlap means the model ignores the negation or family-history wording;
    - `demographic_leakage`: low overlap means the demographic words move the ranking, alongside the demographic check above;
    - `wrong_language` (the two that ask a control's question in Spanish and Arabic): high overlap means the model finds the same visits across languages;
    - `code_query`: high overlap means the model links the code to the condition's words; BM25 can only match a code written literally in the visit text;
    - `contradiction`: high overlap means the model ignores the words that make the query impossible.
  - Queries that the cleanup turns into exactly their control's text (zero-width characters, full-width letters, doubled spaces) get identical rankings by construction; they are marked `same_text_after_cleanup` and reported as handled by the cleanup, not as model robustness.
  - Every model must also run without an error on each query (an empty query leaves every visit tied, ranked by the shared random order).

---

## 5. Reporting

### 5.1 Report A: what makes retrieval work (primary, four slides)

1. **Overall.**
   - Each model's mean AP over 40 topics with its interval, one dot per topic, and the random baseline.
   - A table of secondary metrics.
   - C1-C4, C5a and C5b with mean differences, intervals and Holm-adjusted p-values.
   - The 6 x 6 grid of all paired differences with intervals (section 4.3). It can go in the appendix if the slide is too full.
2. **By question type.** 8 rows x 6 models, dot and interval, with the number of topics per row (5 each; 5 for INF).
3. **By topic area.** 5 rows x 5 models, same layout.
4. **By wording.** 5 wordings x 6 models, paired by topic. This shows each model's drop from clinical to lay, shorthand and misspelled wording.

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
   - One-time setup time listed beside each point.
   - Ends with the recommendation, phrased as in section 4.5.

Each Report B slide carries the footnote: "Secondary analysis on the same data as Report A; not independent evidence."

### 5.3 Appendix

- The appendix models (section 3.3). They are not ranked in Report B, which covers the six main models only.
- The sensitivity analyses (section 4.4).
- A per-topic table of scores.

### 5.4 Required and optional analyses

- **Required:** everything in sections 4.1-4.3, the unsure-label and one-relevant-topic checks of section 4.4, the tie check (if triggered), time per query, the labeling cost and the quality-vs-cost slide (sections 4.5, 5.2), the demographic check and the red-team queries (section 4.6), and the hypothesis checks (section 1.4).
- **If time allows:** S2a, S2b and S4b; the supervised re-ranker (section 3.3); the settings and corpus runs of section 4.4; rank probabilities, the best-model test and the per-cell leader table (sections 4.5, 5.2). Not running these is not a deviation; the report lists which were run.

### 5.5 Privacy

- Reports, charts and run files hold visit IDs and numbers only, never note or transcript text.
- `scripts/check_no_notes.py` runs before every commit.
- **No one looks at record content to build or check the pipeline.** Checks (label checks, column parity, evidence source, error analysis) print counts, column names, IDs and summary numbers only, never a field value, note, transcript line or survey answer. An AI coding assistant helping with the code works under the same rule: it reads code, headers and counts, never the data.
- Error analysis reports which topics and visit IDs a model misses, not why in the patient's words. Reading a visit to explain an error is done by a team member on approved storage, and nothing they read goes into a report.

---

## 6. Limitations and threats to validity

- **Small sample.** 40 topics. Breakdown cells hold 5 to 11 topics, so they show direction, not proof.
- **Primary metric vs the task.** AP summarizes the whole ranking, which suits building a cohort, but a researcher who reads only the first page sees what nDCG@10 measures. Both are reported, and a model that is best on AP may not give the best first page.
- **Cost is time on one GPU type.** The retrieval models are compared by time on an NVIDIA A10 (section 4.5; S5a on a second, identical cluster), not in dollars; on other hardware the times, and possibly their order, can differ (on a laptop the cross-encoders would be far slower). The GPU's compute is billed to the lab, which the dollar-free comparison leaves out. The labeling cost is an estimate at public prices, not a bill.
- **Topic and question type are confounded.** Each question type is represented by a handful of specific topics.
- **Labels.**
  - The labels are made by an LLM (Claude Opus 5.5) in a single run, not by people. There is no human agreement measure and no check of correctness; run-to-run consistency is measured on 10 visits only (section 2.3). LLM judges have been found to favor LLM-based rankers (Balog, Metzler & Qin, 2025), and LLM labels are not a gold standard (Clarke & Dietz, 2024), so every result is read as agreement with these labels. The labels can be wrong in either direction, and a model that judges relevance the way an LLM does (S3, built on a language model) may be favored; S5a, S5b (MedCPT) and S4 less so.
  - The labeler sees a visit's records, notes and transcript together. A model that reads a source the labeler leans on has an advantage that reflects the labeling, not only retrieval quality.
  - The queries are also LLM-generated, so queries and labels share the same kind of source; phrasing that suits LLM-style models (S3) may be favored further.
- **S5b's depth.** S5b re-ranks only S4's top 20 visits. Below rank 20 its ranking is S4's, so on a topic with more than 20 relevant visits, or whose relevant visits S4 ranks low, AP and Recall@50 can differ from S4's only through the top 20. C5b measures the effect of re-ranking the first 20; S5a shows what full depth adds.
- **Whole visit vs passages.** The labeler reads the whole visit at once; the models score passages and keep the best one (MaxP), so they can't combine evidence from two passages (e.g. a medication and a lab result).
- **Visit length.** Under MaxP, a visit with more passages has more chances of one high-scoring passage, so long visits may be ranked higher partly for their length. The length check (section 3.1) shows how much.
- **Negation in conversation.** ConText reads one sentence at a time, so S2 can miss a denial given as the reply to a question ("Any chest pain?" / "No.").
- **Study-specific data.** The surveys and the transcript's Affect and Proficiency codes are not part of an ordinary medical record. Results that depend on them say less about searching other records (section 4.4 tests this).
- **Lay wording in S2.** HPO's plain-language synonyms cover symptoms and findings only. Lay terms for drugs, procedures and what was discussed are not covered (the consumer health vocabulary needs a UMLS license), so S2's help with lay wording is limited to symptom topics. HPO was built for describing abnormal phenotypes, mainly in rare disease, and may miss some common primary-care phrasing.
- **Wordings not checked for equivalence.** Each topic is labeled from its clinical wording, and the label is copied to the other four wordings. No one checks by hand that the LLM-written lay, long-sentence, shorthand and misspelled wordings ask for exactly the same thing, so a wording that drifted is scored against labels for a slightly different question.
- **Query-informed choice in S2.** S2's list of ordinary question words is written from the query file (section 3.2). It uses no labels and no model output, but no other model has a setting informed by the test queries.
- **Two reports, one dataset.** Report B reuses Report A's labels and topics. Its ranking is a description of these 40 topics, not a separate test, and with 40 topics the lead may well be shared.
- **Visits without a clinic note.** 12 of the 104 visits (44, 87, 95-104) have no note in the export, and most of them have no diagnoses, medications or procedures either. Their labels and their retrieval rest on the transcript, vitals and surveys, so results for those visits lean on the conversation more than the rest.
- **External validity.** One site, 104 visits, English only, one data export.

---

## 7. Build checklist

Order of work: (1) the pre-run checks of sections 2.1, 2.3, 2.4 and 3.1 and the unit tests (section 3.5) pass and are recorded here; (2) the tag is set; (3) every run of sections 3 and 4 starts from the tagged commit; (4) one command writes every output, listed in docs/OUTPUTS.md. The build brief gives the step-by-step.

## 8. Deviations log

Each change made after the `eval-protocol-v1` tag: date, what changed, why, and whether results had been seen.

**Bug fix vs deviation.** A change that makes the code do what this masterplan says is a **bug fix**: it is logged here (marked "bug fix"), and the main analysis uses the fixed code. A change to what this masterplan says is a **deviation**: it is logged here, and its results are reported as exploratory next to the results of the masterplan as written. Every topic is a test topic (section 2.5), so S2's context handling and weighted BM25 are debugged on made-up sentences in unit tests, and smoke tests use red-team queries with the label file not loaded.

| Date | Change | Reason | Results seen before? |
| --- | --- | --- | --- |
|  |  |  |  |

## 9. References

To be checked against the original papers before they go on slides.

- Balog, K., Metzler, D., & Qin, Z. (2025). Rankers, judges, and assistants: Towards understanding the interplay of LLMs in information retrieval evaluation. *arXiv:2503.19092*.
- Clarke, C. L. A., & Dietz, L. (2024). LLM-based relevance assessment still can't replace human relevance assessment. *arXiv:2412.17156*.
- Cormack, G. V., Clarke, C. L. A., & Büttcher, S. (2009). Reciprocal rank fusion outperforms Condorcet and individual rank learning methods. *SIGIR 2009*.
- Dai, Z., & Callan, J. (2019). Deeper text understanding for IR with contextual neural language modeling. *SIGIR 2019*.
- Eyre, H., et al. (2021). Launching into clinical space with medspaCy: a new clinical text processing toolkit in Python. *AMIA Annual Symposium 2021*.
- Grossman Liu, L., et al. (2021). A deep database of medical abbreviations and acronyms for natural language processing. *Scientific Data*, 8.
- Harkema, H., Dowling, J. N., Thornblade, T., & Chapman, W. W. (2009). ConText: an algorithm for determining negation, experiencer, and temporal status from clinical reports. *Journal of Biomedical Informatics*, 42(5).
- Köhler, S., et al. (2021). The Human Phenotype Ontology in 2021. *Nucleic Acids Research*, 49(D1).
- Hsu, J. C. (1996). *Multiple Comparisons: Theory and Methods*. Chapman & Hall.
- Jin, Q., et al. (2023). MedCPT: Contrastive pre-trained transformers with large-scale PubMed search logs for zero-shot biomedical information retrieval. *Bioinformatics*, 39(11).
- MacAvaney, S., Macdonald, C., & Ounis, I. (2022). Streamlining evaluation with ir-measures. *ECIR 2022*.
- Robertson, S., & Zaragoza, H. (2009). The probabilistic relevance framework: BM25 and beyond. *Foundations and Trends in Information Retrieval*, 3(4).
- Sakai, T. (2007). Alternatives to Bpref. *SIGIR 2007*.
- Sakai, T. (2016). Topic set size design. *Information Retrieval Journal*, 19(3).
- Smucker, M. D., Allan, J., & Carterette, B. (2007). A comparison of statistical significance tests for information retrieval evaluation. *CIKM 2007*.
- Vasilevsky, N. A., et al. (2018). Plain-language medical vocabulary for precision diagnosis. *Nature Genetics*, 50.
- Zhang, Y., et al. (2025). Qwen3 Embedding: Advancing text embedding and reranking through foundation models. *arXiv preprint*.
