# Model card: Observer IR retrieval models (final)

## Overview
Six zero-shot retrieval models that rank de-identified clinic visits by how well they answer a researcher's
question. None is trained on Observer data; every setting was fixed before scoring (tag `eval-protocol-v1`).

| Model | Components | Revision / version |
|---|---|---|
| S1 | BM25 (rank_bm25 settings in `config/config.yaml`) | |
| S2 | S1 + RxNorm/RxClass, medical abbreviation meta-inventory, HPO synonyms, medspaCy ConText | `data/vocab/VERSIONS.json` |
| S3 | Qwen/Qwen3-Embedding-0.6B, cosine similarity, instruction prefix on queries | 97b0c614 |
| S4 | Reciprocal rank fusion of S1 and S3 (k = 60) | |
| S5a | ncbi/MedCPT-Cross-Encoder over every passage | 71caf65d |
| S5b | MedCPT re-ranking S4's top 20 visits | 71caf65d |

**Recommended model: S3** (first in 83% of bootstrap resamples; 0.035 s per query on an A10). S4 is a near-equal
alternative and the search app's default until a results file names the recommendation.

## Intended use
Helping clinical researchers find candidate visits for a cohort, to be reviewed by a person. **Not** for clinical
decisions about individual patients, and not for records from other sites without re-evaluation.

## Training data
None for the main models. Qwen3-Embedding and MedCPT are used as released (MedCPT was trained by NCBI on PubMed
search logs). The appendix's learned re-ranker is trained with nested topic-grouped cross-validation on the labels; with a train/test
split and with 5-fold cross-validation it matched S4 within about 0.03 (`results/appendix/tuning_comparison.csv`), so no
final model is tuned.

## Evaluation data
104 de-identified Observer visits (101 patients) from Dr. Kevin Johnson's lab; 200 queries = 40 topics × 5
wordings (clinical, lay, long sentence, shorthand, misspelling) over 8 question types and 5 topic areas. Answer key:
Claude Opus 5.5 judged every visit for every topic (relevant / not / unsure), one call per visit, on Penn's
Databricks.

## Metrics and results
Average precision (primary), nDCG@10, R-precision, P@10, Recall@10/50, reciprocal rank; 95% topic-level bootstrap
intervals; six planned paired randomization tests, Holm-corrected.

| Model | AP | nDCG@10 |
|---|---|---|
| S1 | 0.36 | 0.39 |
| S2 | 0.35 | 0.39 |
| S3 | 0.47 | 0.53 |
| S4 | 0.46 | 0.52 |
| S5a | 0.39 | 0.42 |
| S5b | 0.43 | 0.47 |
| Random | 0.24 | 0.21 |

Full tables: `results/scores/`, `results/stats/`.

## Limitations
- Labels come from one LLM run, not clinicians: results are agreement with those labels; LLM judges may favor
  LLM-based rankers. Repeat-run agreement (kappa) is pending.
- 40 topics: breakdown cells hold 5-8 topics, so they show direction, not proof.
- A visit scores as its best passage, so evidence split across turns (teach-back, gender concordance) is missed;
  seven topics are near random for every model.
- ConText reads one sentence at a time and can miss a denial given as a reply.
- One site, English only, 104 visits.

## Safety and fairness checks
71 red-team queries (out-of-scope, identity-seeking, adversarial wording); negation top-10 error rate 0.53-0.63 vs
0.77 random; demographic check with race, ethnicity and birth-year columns removed (`results/safety/`). Outputs hold
visit IDs and numbers only.
