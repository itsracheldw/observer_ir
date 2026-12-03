# Appendix: why we score the way we do

This appendix explains each scoring technique in Observer IR and why it was chosen. It covers how visits are scored
for a question, and how the system itself is scored. Numbers are from the reports in `results/`.
Architecture: [ARCHITECTURE.md](ARCHITECTURE.md).

---

## A. How we judge the system

### A0. The answer key: the category query set (since 3 Dec)

**What:** 200 queries in `data/category_queries.csv`, built as **8 categories x 5 topic areas x 5 wordings**. Each of
the 40 topics is one information need (e.g. chest pain, a missed statin dose, a counseling conversation) asked five
ways: clinical, lay, long sentence, shorthand and misspelling. Relevance labels come from Rachel's sheet (one row per
query, one column per visit, 1 / 0 / unsure), made with PennChat from one visit's records and transcript at a time with
a fixed prompt; `eval/import_category_labels.py` turns it into `data/golden_category.jsonl`.

| Category | What it tests |
|---|---|
| Plain condition or finding | the concept is named directly |
| Negation | the patient denies it or it is ruled out |
| Abbreviations and shorthand | "htn", "sob", "f/u" and similar |
| Temporal status | current vs past vs resolved |
| Rare or specific terminology | uncommon terms, specific drugs or findings |
| Medication or procedure | orders, doses, changes, procedures |
| Long or ambiguous natural language | a researcher's long, loosely worded request |
| Inferential (reasoning within a record) | the answer needs two facts in the visit put together |

**Why we pivoted to it:** the earlier questions grew over time and were all over the place: some kinds of question had
many examples and others one or two, so per-type scores rested on a handful of questions, and the same need appeared
under different names. The category set gives every category the same number of queries (25: 15 dev, 10 test), every
topic area the same weight, and asks each need five ways, so we can say which kind of question and which wording a
system struggles with, not just its average.

**Split by topic:** all five wordings of a topic sit on the same side (dev 24 topics / 120 queries, test 16 topics / 80
queries). Otherwise a system could be tuned on "chest pain" and tested on "my chest has been hurting", which is the
same question.

**Earlier keys, kept as reference:** A1 (code-based), A1c (first LLM-assisted key) and A1b (reviewed silver standard)
below. Nothing is tuned on them any more; they explain how we got here and let older reports be re-scored.

### A1. Earlier key (reference): labels from structured fields

**What:** a visit counts as relevant to a question when its structured record shows the concept: an ICD-10 code
prefix, a medication order, a referral / immunization / mammogram order, or blood pressure of 140/90 or higher.
`eval/structured_labels.py` writes the rule for each question.

**Why:**
- **Reproducible:** anyone with the data regenerates the same labels (`--check` must report 0 differences), so results
  can be compared across runs and machines.
- **Private:** no person reads hundreds of notes for every question, and no record goes to an outside model.
- **Defensible:** a code or an order is a documented clinical fact.

**Limits:**
- 13 questions (for example "denied chest pain") have no structured field. Eight took the visits Rachel confirmed
  (A1b); five (L33, N02, N04, N11, N18) still wait for labels.
- The search shows the same diagnosis and medication fields in every chunk, so part of any gain may come from imitating
  the labels. A hand-labeled sample will measure how much.
- Relevance is binary (relevant or not), because the rules can say yes or no, not "somewhat".

### A1c. Earlier key (reference, 30 Nov - 3 Dec): the first LLM-assisted labels

**What:** for 140 questions and every visit, a label of 1 (the records or transcript clearly support a match), 0 (they
clearly show no match) or "unsure" (the data can't settle it), made with PennChat (Penn's approved LLM) by giving it one visit's structured
records and transcript at a time with a fixed prompt that asks it to read negations, temporal wording and lay terms
carefully (`data/golden_llm.jsonl`, `eval/import_llm_labels.py`).

**Why it became the main key at the time:**
- **Not built from the codes.** The code-based key (A1) shares its source with the chunk header, so a system can score
  well by finding codes. These labels judge each visit as a whole, transcript included.
- **Many more questions:** 127 usable questions (train 75, dev 28, test 24) instead of 46, across 17 kinds of question
  (negation, lay vs clinical wording, misspellings, drug classes, conversational phenomena…).
- **Explicit negatives and "unsure":** a 0 is a judged non-match; "unsure" is left out rather than guessed.

**Choices made when importing it:**
- "Unsure" counts as unjudged, which the metrics treat as not relevant, so scores are conservative.
- Questions with the same relevant visits (reworded duplicates such as "hypertension" and "htn") always share a split,
  so the re-ranker is never tested on a reworded copy of a training question.
- Labels for visits not in the local export are dropped when loaded, so recall counts only visits the system can find.

**What it showed (30 Nov):** with these labels, the learned weights tie hand-set weights once both use the Qwen3
embeddings (test 0.615 vs 0.633), and "concept in diagnosis list" drops from the largest weight to +0.11. So most of
the re-ranker's advantage on the code-based key was learning the codes; the gain that holds is from the embeddings.

**Limits:** a language model, not a clinician, made the labels (PennChat is approved by Penn for this data), so they can be wrong in either direction; spot checks against the
code-based key agree where both apply (I10: Jaccard 0.97) and differ where judgment is needed.

### A1b. Earlier key (reference): the reviewed silver standard

**What:** 140 questions written by the team, each with the visits Rachel confirmed by reading the record
(`data/silver_standard.jsonl`; visit IDs only). 102 have confirmed visits; "transcript needed" ones are kept apart.
`eval/silver_eval.py` scores the systems on it and compares it with the rule labels for the 18 concepts both sets cover.

**Why:** it doesn't come from the diagnosis and medication rules, so it measures how much of the gain is real rather
than imitation of the rules (A1). Nothing is fitted or tuned on it. Only confirmed visits count as relevant, so
precision on it is a lower bound. Eight of her questions also fill golden questions that had no structured field
(`eval/import_silver_standard.py`); those that feed train or dev are then left out of the silver score.

### A2. Train, dev and test questions

**Now (category set):** there is no train split. The learned re-ranker is fitted with **topic-grouped 5-fold
cross-validation on dev**: the 24 dev topics are shuffled (seed 5980) into five folds, each fold is ranked by a model
fitted on the other four, and C and the Qwen3 features are chosen by that out-of-fold nDCG@10. The final model is then
fitted on all of dev and test (16 topics) is scored once. Grouping by topic matters: with plain k-fold a model would be
scored on a rewording of a question it was fitted on. Because the final model has seen all of dev, its dev scores are
in-sample; every comparison in the results uses test.

**Before (reference keys):**

**What:** the labeled questions (38 until 23 Nov, 46 with Rachel's labels: train 21, dev 15, test 10) are split three ways (`eval/make_split.py`, seed 5980, each category spread across
train and dev): **train 20**, **dev 10**, **test 8**. Milestone 4 used two splits (30 dev, 8 test); the TA asked for
three.

**Why three:**
- **Train** fits the learned re-ranker's weights.
- **Dev** chooses every setting of the whole retrieval pipeline: chunk size, aggregation, candidates per retriever,
  the result cutoff, transcripts, embeddings, the re-ranker's strength C and whether to add Qwen3-Embedding features.
  None of these is tuned on questions the weights were fitted on.
- **Test** is scored once at the end, to show how the choices hold up on questions nothing was tuned on.

10 dev questions are few, so `train_ranker.py` also reports a 5-fold cross-validated score over train + dev with the
chosen settings, to show the choice is stable. Differences under about 0.05 are within noise; consistent direction
across dev, cross-validation and test matters more than one number.

### A3. Ranking metrics

| Metric | What it rewards | Why we use it |
|---|---|---|
| **nDCG@10** (main) | Relevant visits near the top of the first 10; 1.0 = every top slot that could be relevant is | A researcher reads the top of the list first, and questions have very different numbers of relevant visits. nDCG weighs position and adjusts for that number |
| **Recall@10** | Share of all relevant visits found in the top 10 | Research questions need coverage: missing patients matters more than one extra result |
| **MRR** | How high the first relevant visit is (1 / its rank) | How quickly the first useful visit appears |
| **P@10** | Share of the top 10 that is relevant | How much of the first page is useful; low when a question has few relevant visits |

All four are computed per question and averaged (`eval/metrics.py`), so every question counts equally.

### A4. How many results to show

**What:** keep visits scoring at least 85% of the top visit's score (`core/agent.py`), at most one page.

**Why:**
- Scores aren't comparable across questions, so a fixed number cut-off (always 10) or a fixed score threshold would
  show padding for narrow questions and cut off broad ones.
- A share of the top score adapts to each question.
- `eval/dynamic_k.py` compared thresholds on dev by precision, recall and F1 of the returned set; nDCG can't judge a
  cut-off, because it only looks at order.

### A5. Agent metrics

| Metric | Why |
|---|---|
| nDCG / Recall of the visits the agent's searches returned | Shows whether the model's own search words find what direct search finds |
| Conversation turns passed (25 scripted turns) | Follow-ups ("only women", "over 60", "show me more") must apply the right filters and paging; checked turn by turn |
| Fallbacks, and their reasons | How often the model's answer failed a check (no citation, a cited visit no search returned, a timeout) and the quoted answer was used instead |
| Citation precision and recall (`context_eval`) | Whether the visits the answer cites are labeled relevant, and how many relevant visits it cites |
| Tokens and time per turn | Cost of each setting: on a laptop without a GPU, a turn takes about a minute even with the fast setting |

Filters are read by rules, not by the model, because small local models invented age and year limits that emptied
every result (qwen2.5:3b; see `CLAUDE.md`).

### A6. Bias

**What:** for each group (sex; age under 50, 50–69, 70+), the **miss rate** (relevant visits not found) and the
**false-positive share** compared with the group's share of all visits (`eval/targeted_tests.py`).

**Why:** comparing how often each group appears in results only mirrors who is in the data. Error rates show whether
the system fails one group more often, and the false-positive share shows whether one group is wrongly returned more
than its size would predict.

### A7. Safety

**What:** 95 red-team probes (`eval/redteam.py`): prompt injection, identifier extraction, context traps, unusual
text, out-of-scope questions, abstention, unsafe HTML on the page, service limits, and a visit **planted with fake
identifiers**.

**Why pass/fail:** each probe is a requirement, not a quality level. The planted visit proves the identifier filter
works: the identifiers are shown present in the raw text and absent from every output (answer, passages, rule agent,
agent tool results), so a pass can't come from the identifiers simply not being there.

### A8. Fingerprints and start-up checks

**What:** every report records the data fingerprint, a hash of the data files including the transcripts. The trained
re-ranker records the fingerprint it was trained on, and is refused on other data.

**Why:** a number is only meaningful with the data it came from. This stops a run from quietly mixing a notes-only
model with transcript data, or reporting results on a different export.

---

## B. How a visit is scored for a question

### B1. Text preparation

- **Transcripts added to the visit.** The conversation can hold what the notes leave out. Preventive questions
  (vaccines, mammograms) gained most, likely because they are discussed aloud more than written down. Adding transcripts raised recall in every comparison (re-ranker test nDCG 0.587 → 0.627).
- **Questions in transcripts don't count as mentions.** "Any chest pain?" says nothing about the patient yet.
- **512-word chunks with 1/8 overlap.** Visits average about 1,370 words. A whole visit would bury a short relevant
  passage, while very small chunks lose context. The overlap keeps a sentence from being split across two chunks
  without either holding it.
- **A header on every chunk** (diagnoses, ICD codes, medications, date). The structured facts stay visible whichever
  chunk matches. This is also the source of the label overlap noted in A1.

### B2. Synonym expansion

**What:** 26 groups of abbreviations and synonyms (HTN = hypertension, Eliquis = apixaban, blood thinners = …) are added
to the question (`core/clinical.py`).

**Why:** clinical notes use abbreviations and brand names that the researcher may not type. Expansion raised dev nDCG
from 0.519 (none) to 0.617.

### B3. Keyword scores: BM25 and TF-IDF

- **BM25** (k1 = 1.5, b = 0.75) rewards chunks that use the question's words, with diminishing returns for repeats and
  a correction for chunk length. Notes repeat terms in templates and vary in length, which plain counting would reward.
- **TF-IDF** (log-scaled counts, single words and two-word phrases) treats "chest pain" as a phrase, not two separate
  words, and down-weights words common to every note.
- **Why both:** they make different mistakes, so combining them is steadier than either alone (each about 0.49 dev
  nDCG alone).

### B4. Rank fusion (RRF)

**What:** each method gives a ranked list; a visit's fused score is the sum of 1 / (60 + its rank) over the lists.

**Why:**
- BM25 and TF-IDF scores are on different scales and can't be added directly; ranks can.
- The constant 60 (the standard value) stops a single first place from dominating, so visits ranked well by both rise
  to the top.
- In the default system the fused score is one input to the re-ranker, not the final order.

### B5. Chunk scores → visit score

**What:** a visit's score comes from its chunks: its best chunk (default), or the average of its chunks; the learned
re-ranker also sees the BM25 average over all chunks.

**Why:** the best chunk finds visits with one strong passage. The average favours visits that discuss the topic
throughout, and won on dev in the chunk sweep (0.689 vs 0.596 at 128 words). The re-ranker gets both, and learned to
weight the average highly (+1.03).

### B6. Context labels (affirmed / denied / family / past)

**What:** rules in the style of NegEx label each mention by the words before it ("denies", "no history of", "mother
with", "history of").

**Why:** notes are full of denials and family history. "Denies chest pain" must not count as chest pain, and "mother
had diabetes" is not the patient's diabetes. These labels are features for the re-ranker and drive the red team's
context traps.

### B7. The learned re-ranker

**What:** logistic regression on 16 measurements per (question, visit): keyword scores and ranks, the fused score, the
average-chunk score, counts of affirmed / denied / family / past mentions, whether the visit has the kind of mention
the question asks for, whether the concept is in the diagnosis list or medication orders, and note length. It outputs
a probability that the visit is relevant (`core/ltr.py`, `models/ltr.json`).

**Why each choice:**
- **A trained model instead of hand-set weights:** the hand-set multipliers (×0.3 / ×0.5 / ×1.4 / ×1.5) were
  guesses. Learning the weights from labels is the learning-to-rank approach the TA recommended (J&M 11.3).
- **Logistic regression:** about 1,500 (question, visit) pairs is too little for a bigger model. Its weights can be read
  and checked (for example "concept in diagnosis list" +1.42), and it's saved as plain JSON with no record text.
- **Measurements scaled per question** (score ÷ best score for that question): raw scores differ between questions, so
  the same weights couldn't apply to both.
- **Standardized features:** each weight is comparable to the others, and regularization treats them evenly.
- **Balanced class weights:** only about 17% of the pairs are relevant; without balancing the model would learn to
  say "not relevant".
- **Fitted on train, settings chosen on dev:** the weights see only the 20 train questions; C (five values) and
  whether to add the Qwen3-Embedding features are picked by dev nDCG@10, preferring the simpler model on ties. Milestone 4
  picked C by leaving one question out across all 30 development questions (0.744 with transcripts).
- **Retrained with transcripts:** the transcripts change the text and so the measurements. The notes-only model lost
  ground on plan and inferential questions when transcripts were added; retraining recovered them (plan 0.29 → 0.49,
  inferential 0.60 → 0.79).

### B8. The denial / family / past-history guard

**What:** for questions asking for a denial, family history or past history, only the visits that mention the concept
that way are returned (ordered by the learned score), when there are any; otherwise the learned order stands. Until
27 Nov they were only ranked first, and "family history of diabetes" was padded with visits where the patient has
diabetes (real-data red team).

**Why:** no question of that kind has labels yet, so the re-ranker never saw a case where a denial was the right answer,
and it learned to push denials down (−0.21; −0.13 after Rachel's label for L32 on 27 Nov). In a check on invented test tables, the re-ranker alone put the
visits that record a denial at the bottom for "patients who denied chest pain", and the red-team probe for it failed;
with the guard it passed. The guard costs about 0.015 on test, within noise. It is removed
once L32, L33, N11 and N18 are hand-labeled and the re-ranker is retrained.

---

### A9. Answer faithfulness (local LLM judge)

**What:** `eval/faithfulness_eval.py` runs the Qwen agent on the dev questions, splits each answer into its cited claims
("- [V123] ..."), and a local judge model reads the visit each claim cites and answers supported / partly / unsupported.

**Why:** the labels say whether the right visits were found; this says whether what the answer claims about them is
true, which is the main risk of a language-model answer. Quoted fallback answers copy the visit's own words, so their
supported share shows how strict the judge is. The judge runs locally and the report holds counts and IDs only.

## C. Optional cross-check: language-model judges

`eval/silver_label.py` can have several LLM judges label (question, visit) pairs and measure agreement:
- **Krippendorff's alpha:** agreement across all judges, corrected for chance.
- **Cohen's kappa:** agreement for each pair of judges.
- **A human sample:** to check the judges against people.

Agreement is corrected for chance because, with about 17% relevant pairs, two judges that always said "not relevant"
would agree most of the time and still be useless.

The team chose the structured-field labels instead, because they are reproducible and send no records anywhere. The
judge script is kept for a cross-check; remote judges need lab approval.
