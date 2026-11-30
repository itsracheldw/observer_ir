# Model Card (draft): Observer IR retrieval, agent and labeling models

**Version:** release candidate · **Owners:** Rachel Wu, Trisha Raju (CIS 5980)

## What the "model" is

Only one component is trained: the learned re-ranker, a logistic regression with 16 inputs (`models/ltr.json`). The
rest are off-the-shelf models or rules.

| Component | What it does | Source |
|---|---|---|
| BM25 (rank_bm25), TF-IDF (scikit-learn) | keyword ranking of visit chunks | open source, no training |
| Embedding models: Qwen3-Embedding-0.6B, all-MiniLM-L6-v2, bge-small-en-v1.5, e5-small-v2 (optional) | meaning-based ranking | open-source pretrained, run locally |
| Cross-encoder ms-marco-MiniLM-L-6-v2 (optional) | re-scores the top 50 by reading question and passage together | open-source pretrained |
| Learned re-ranker (`core/ltr.py`) | predicts relevance from keyword scores, mention context, diagnosis/medication matches, note length | trained by us on the golden-set labels (leave-one-query-out tuned) |
| Clinical rules (`core/clinical.py`) | mention context (affirmed / negated / family / historical); optional synonym expansion | written by the team |
| Agent model, default Qwen 2.5 7B Instruct via Ollama | plans searches (its own query expansion), calls tools, writes cited answers | open-weight, runs on the user's computer |
| Optional agent / judge models: Claude Haiku 4.5, Databricks-served models | the same roles; optional LLM-judge cross-check of labels | remote; only with `OBSERVER_ALLOW_REMOTE_LLM=1` after approval |

## Intended use

- Help clinical researchers find candidate visits for a cohort or question in de-identified Observer data, through a
  conversation, as a starting point for chart review (every claim cites a visit).

## Not intended for

- Clinical decisions about a patient, anything shown to patients, or statistics across visits.
- Identified data, or sending records to a remote model without approval.

## Evaluation summary (structured-field labels, 38 questions)

| System | Dev nDCG@10 (30 q) | Test nDCG@10 (8 q) |
|---|---|---|
| BM25 baseline | 0.491 | 0.373 |
| observer_sparse (synonyms + hand-set context weights) | 0.617 | 0.368 |
| observer_mean (128-word chunks, average chunk score) | 0.689 | 0.500 |
| observer_ltr (learned re-ranker; dev is leave-one-query-out), notes only | 0.715 | 0.591 |
| **observer_ltr retrained with transcripts (default)** | **0.744** | **0.627** |
| observer_qwen3 (BM25 + Qwen3-Embedding, synonyms, context weights) | 0.725 | 0.444 |
| observer (BM25 + MiniLM, the same otherwise) | 0.646 | 0.399 |
| observer_ltr + Qwen3-Embedding features, fitted on train (23 Nov) | 0.828 (10 q) | 0.693 |
| **observer_ltr + Qwen3, refitted with Rachel's labels (default, 27 Nov; 15 dev / 10 test questions, not comparable)** | **0.616** (5-fold 0.689) | **0.624** |
| Same model on Rachel's silver standard (95 held-out questions; BM25 0.410, observer_sparse 0.434) | | **0.540** |
| **Refitted on the main key, Rachel's LLM-assisted labels (30 Nov; 28 dev / 24 test questions; BM25 0.554 / 0.506)** | **0.658** | **0.625** |

Labels: a visit is relevant when its diagnosis codes, medication orders, other orders or blood pressure show the
concept (rules in `eval/structured_labels.py`, the same method as earlier versions). Agent (GPU run, Qwen 2.5 7B): 23/25
scripted conversation turns (rule agent 25/25), 8 of 55 turns fell back to quoted passages because the answer lacked
citations, chat turn p50 16.8 s; Qwen 2.5 3B: 23/25 with 27 fallbacks. Hand-written synonyms beat Qwen-written searches
(0.636 vs 0.571 dev nDCG@10). Qwen3-Embedding replaces MiniLM. Details: README, Milestone 4 results.

## Known limitations

- Labels come from diagnosis codes and orders; the re-ranker's largest weight is "concept in the diagnosis list", so
  part of its gain is learning to imitate the labels. A hand-labeled sample is needed to measure the real gain.
- 11 questions that only the note can answer are unlabeled and excluded until hand-labeled.
- 104 searchable visits (with transcripts), 8 held-out test queries: small differences are noise.
- The agent's behaviour depends on the model: Qwen 7B answered without citations in 8 of 55 turns (the guardrail
  used quoted passages instead); 3B did so in 27. Filters are set by rules because 3B invented them.
- Rule-based mention context misses negation written after the term.
- Relevant visits of women (miss rate 0.63 vs 0.58 for men) and of 50-69-year-olds (0.64) are missed slightly more
  often; false positives roughly track each group's share of visits.
- Typos reduce ranking quality (about -0.28 nDCG); left unfixed to avoid wrong-drug matches.

## Mitigations

- Every answer cites visits that a tool returned in the conversation; anything else is rejected.
- Identifiers are redacted in every answer, snippet and tool result (proven with planted identifiers).
- Each result shows how the condition is mentioned, so reviewers can spot context errors.
