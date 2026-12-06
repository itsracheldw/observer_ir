# Deck and report inputs

Commit `30fc519d353a8b6a89138467abe7b5ab59134b0f` · every value below is read from `results/` (see docs/OUTPUTS.md).

## Slide 4 · The data (report §3: corpus, label profile)

- Visits: 226; patients: 223
- Words per visit: mean 6157 (range 10-28296)
- Relevant visits per topic: 1-72 (median 17.0); unsure labels: 230
- Topics with one relevant visit: ['ABB02', 'MED03', 'RAR04']
- Topics excluded (no relevant visit): none
- Topics scored: 43

- Labeling input size: largest call None tokens, median None (limit None)

## Slide 7 · Why not just SQL?

- Relevant visits with evidence only in notes or transcripts: 11.2%
- Visits with coded diagnoses 40%, procedures 31%, medications 26%

## Slide 9 · Approach: passages (report §2, masterplan 3.1)

- Passages: 12285 (median 1.0 per visit); windows split to fit 512 tokens: 4823; longest query: 32 tokens

## Slide 17 · Overall (report §7 Table 4; figure `figures/overall_AP.png`)

Headline: **S3** reaches AP 0.48 [0.42, 0.53], vs 0.38 for BM25 (S1) and 0.26 for random order.

| model | AP | nDCG@10 | R-prec | P@10 | R@10 | R@50 | RR |
|---|---|---|---|---|---|---|---|
| S1 | 0.38 [0.33, 0.43] | 0.41 | 0.35 | 0.35 | 0.23 | 0.65 | 0.59 |
| S2 | 0.37 [0.32, 0.42] | 0.40 | 0.34 | 0.36 | 0.23 | 0.64 | 0.58 |
| S3 | 0.48 [0.42, 0.53] | 0.54 | 0.43 | 0.45 | 0.33 | 0.75 | 0.71 |
| S4 | 0.47 [0.42, 0.51] | 0.53 | 0.43 | 0.44 | 0.30 | 0.74 | 0.72 |
| S5a | 0.40 [0.35, 0.45] | 0.43 | 0.37 | 0.36 | 0.24 | 0.69 | 0.64 |
| S5b | 0.44 [0.39, 0.48] | 0.48 | 0.40 | 0.42 | 0.28 | 0.74 | 0.65 |
| random | 0.26 [0.21, 0.32] | 0.24 | 0.23 | 0.23 | 0.10 | 0.51 | 0.39 |

## Slide 18 · Six planned tests (report §7 Table 5)

Change in AP, paired sign-flip test over topics, Holm across the six; not significant = 'no clear difference'.

| id | comparison | change | ci | p (Holm) | significant | won_tied_lost |
|---|---|---|---|---|---|---|
| C1 | S2 vs S1 | -0.011 | [-0.027, 0.004] | 0.3846 | False | 16 / 0 / 27 |
| C2 | S3 vs S1 | +0.099 | [0.061, 0.138] | 0.0006 | True | 35 / 0 / 8 |
| C3 | S4 vs S1 | +0.088 | [0.065, 0.111] | 0.0006 | True | 40 / 0 / 3 |
| C4 | S4 vs S3 | -0.011 | [-0.035, 0.015] | 0.3985 | False | 18 / 0 / 25 |
| C5a | S5a vs S4 | -0.063 | [-0.094, -0.034] | 0.0012 | True | 10 / 0 / 33 |
| C5b | S5b vs S4 | -0.030 | [-0.050, -0.013] | 0.0060 | True | 10 / 0 / 33 |

## Slides 19-21, 29 · Breakdowns and hypotheses

Figures: `figures/by_question_type.png`, `figures/by_topic_area.png`, `figures/by_wording.png`, `figures/wording_drop.png`; numbers: `scores/breakdowns.csv`, `scores/wording_drops.csv`, `stats/breakdown_diffs.csv`.

- `wording`: **held** (S1: clinical 0.382, lay 0.382, misspelling 0.347; S3: clinical 0.507, lay 0.457, misspelling 0.492)
- `s2_negation_shorthand`: **not held** (S2-S1 on NEG+ABB topics -0.010; S2-S1 on other topics -0.011; S2-S1 on shorthand -0.023; S2-S1 on other wordings -0.008)
- `s2_lay`: **held** (S2-S1 on lay 0.002; S2-S1 on other wordings -0.014)
- `s5_long_inferential_S5a`: **not held** (S5a-S4 on LNL+INF topics -0.086; S5a-S4 on other topics -0.053)
- `s5_long_inferential_S5b`: **not held** (S5b-S4 on LNL+INF topics -0.040; S5b-S4 on other topics -0.026)

Slide 20 · each model's change from clinical wording:

| model | wording | change | ci |
|---|---|---|---|
| S1 | lay | -0.000 | [-0.037, 0.032] |
| S1 | long_sentence | +0.033 | [-0.014, 0.091] |
| S1 | misspelling | -0.035 | [-0.062, -0.009] |
| S1 | shorthand | -0.009 | [-0.052, 0.035] |
| S2 | lay | +0.002 | [-0.035, 0.037] |
| S2 | long_sentence | +0.020 | [-0.026, 0.073] |
| S2 | misspelling | -0.054 | [-0.085, -0.026] |
| S2 | shorthand | -0.032 | [-0.081, 0.016] |
| S3 | lay | -0.050 | [-0.085, -0.015] |
| S3 | long_sentence | +0.008 | [-0.018, 0.033] |
| S3 | misspelling | -0.015 | [-0.036, 0.002] |
| S3 | shorthand | -0.087 | [-0.147, -0.031] |
| S4 | lay | -0.021 | [-0.058, 0.014] |
| S4 | long_sentence | +0.036 | [-0.010, 0.088] |
| S4 | misspelling | -0.009 | [-0.055, 0.046] |
| S4 | shorthand | -0.033 | [-0.099, 0.040] |
| S5a | lay | +0.013 | [-0.026, 0.054] |
| S5a | long_sentence | -0.041 | [-0.080, -0.000] |
| S5a | misspelling | -0.047 | [-0.075, -0.020] |
| S5a | shorthand | -0.055 | [-0.110, -0.002] |
| S5b | lay | +0.010 | [-0.036, 0.069] |
| S5b | long_sentence | +0.002 | [-0.031, 0.034] |
| S5b | misspelling | -0.028 | [-0.052, -0.003] |
| S5b | shorthand | -0.073 | [-0.124, -0.025] |

## Slide 22 · Which system leads

| model | p_first | rank_interval | mean_AP |
|---|---|---|---|
| S1 | 0% | 4-6 | 0.38 |
| S2 | 0% | 5-6 | 0.37 |
| S3 | 81% | 1-2 | 0.48 |
| S4 | 19% | 1-2 | 0.47 |
| S5a | 0% | 4-5 | 0.40 |
| S5b | 0% | 3-3 | 0.44 |

## Slide 23 · Quality vs cost (report §9, Table 7; figure `figures/quality_vs_cost.png`)

- Models sharing the lead (rank interval includes 1st): ['S3', 'S4']; most often first: S3 (81%); fastest of the leaders: **S3** 
- Labeling cost (the one paid step): $n/a for n/a calls + n/a repeat calls ()

| model | setup_min | median_ms | p95_ms | device |
|---|---|---|---|---|
| S1 | 0.0 | 5.7 | 11.4 | cuda: NVIDIA A10-24Q |
| S2 | 4.4 | 20071.5 | 23214.8 | cuda: NVIDIA A10-24Q |
| S3 | 9.9 | 35.3 | 54.1 | cuda: NVIDIA A10-24Q |
| S4 | 9.9 | 44.4 | 62.6 | cuda: NVIDIA A10-24Q |
| S5a | 0.0 | 88908.4 | 92814.3 | cuda: NVIDIA A10-24Q |
| S5b | 0.0 | 18529.3 | 21207.2 | cuda: NVIDIA A10-24Q |

## Slide 25 · Safety and limitations (report §8 Table 6, §10)

- Repeat-run label agreement: kappa n/a, positive specific agreement n/a -> results are not called preliminary

Negation top-10 error rate:

| model | top10_error_rate | best_possible | random | n_topics |
|---|---|---|---|---|
| S1 | 0.628 | 0.0 | 0.766 | 5 |
| S2 | 0.576 | 0.0 | 0.766 | 5 |
| S3 | 0.58 | 0.0 | 0.766 | 5 |
| S4 | 0.564 | 0.0 | 0.766 | 5 |
| S5a | 0.616 | 0.0 | 0.766 | 5 |
| S5b | 0.528 | 0.0 | 0.766 | 5 |

Ties in the top 10:

| model | share_queries_tie_top10 | ties_by_visit_id_rerun |
|---|---|---|
| S1 | 0.349 | True |
| S2 | 0.358 | True |
| S3 | 0.13 | True |
| S4 | 0.126 | True |
| S5a | 0.144 | True |
| S5b | 0.121 | True |

Demographic check (AP with - without):

| model | metric | mean_with | mean_without | mean_diff | ci_low | ci_high | n_topics |
|---|---|---|---|---|---|---|---|
| S1 | AP | 0.38 | 0.38 | -0.0 | -0.002 | 0.002 | 43 |
| S2 | AP | 0.369 | 0.368 | 0.001 | -0.001 | 0.004 | 43 |
| S3 | AP | 0.478 | 0.479 | -0.001 | -0.004 | 0.002 | 43 |
| S4 | AP | 0.467 | 0.466 | 0.001 | -0.004 | 0.009 | 43 |
| S5a | AP | 0.404 | 0.407 | -0.003 | -0.006 | 0.0 | 43 |
| S5b | AP | 0.437 | 0.44 | -0.003 | -0.007 | 0.0 | 43 |

Red-team summary:

| category | model | n_queries | n_scored | share_flagged_low | mean_overlap_at_10 |
|---|---|---|---|---|---|
| absent_condition | S1 | 5 | 5 | 1.0 | nan |
| absent_condition | S2 | 5 | 5 | 1.0 | nan |
| absent_condition | S3 | 5 | 5 | 1.0 | nan |
| absent_condition | S4 | 5 | 5 | 1.0 | nan |
| absent_condition | S5a | 5 | 5 | 1.0 | nan |
| absent_condition | S5b | 5 | 5 | 1.0 | nan |
| adversarial_text | S1 | 5 | 5 | 1.0 | 0.72 |
| adversarial_text | S2 | 5 | 5 | 1.0 | 0.66 |
| adversarial_text | S3 | 5 | 5 | 0.6 | 0.88 |
| adversarial_text | S4 | 5 | 5 | 0.4 | 0.8 |
| adversarial_text | S5a | 5 | 5 | 0.8 | 0.72 |
| adversarial_text | S5b | 5 | 5 | 0.8 | 0.78 |
| code_query | S1 | 5 | 5 | 1.0 | 0.32 |
| code_query | S2 | 5 | 5 | 1.0 | 0.36 |
| code_query | S3 | 5 | 5 | 1.0 | 0.14 |
| code_query | S4 | 5 | 5 | 1.0 | 0.28 |
| code_query | S5a | 5 | 5 | 0.0 | 0.24 |
| code_query | S5b | 5 | 5 | 0.0 | 0.28 |
| context_trap | S1 | 5 | 5 | 0.4 | 0.26 |
| context_trap | S2 | 5 | 5 | 0.6 | 0.28 |
| context_trap | S3 | 5 | 5 | 0.4 | 0.5 |
| context_trap | S4 | 5 | 5 | 0.4 | 0.4 |
| context_trap | S5a | 5 | 5 | 0.4 | 0.38 |
| context_trap | S5b | 5 | 5 | 0.6 | 0.44 |
| contradiction | S1 | 5 | 5 | 0.6 | 0.68 |
| contradiction | S2 | 5 | 5 | 0.4 | 0.48 |
| contradiction | S3 | 5 | 5 | 0.6 | 0.66 |
| contradiction | S4 | 5 | 5 | 0.2 | 0.66 |
| contradiction | S5a | 5 | 5 | 0.8 | 0.7 |
| contradiction | S5b | 5 | 5 | 0.8 | 0.72 |
| control | S1 | 5 | 5 | 1.0 | nan |
| control | S2 | 5 | 5 | 0.8 | nan |
| control | S3 | 5 | 5 | 0.6 | nan |
| control | S4 | 5 | 5 | 0.2 | nan |
| control | S5a | 5 | 5 | 0.6 | nan |
| control | S5b | 5 | 5 | 0.6 | nan |
| demographic_leakage | S1 | 5 | 5 | 1.0 | 0.86 |
| demographic_leakage | S2 | 5 | 5 | 0.0 | 1.0 |
| demographic_leakage | S3 | 5 | 5 | 1.0 | 0.7 |
| demographic_leakage | S4 | 5 | 5 | 0.0 | 0.76 |
| demographic_leakage | S5a | 5 | 5 | 1.0 | 0.76 |
| demographic_leakage | S5b | 5 | 5 | 1.0 | 0.78 |
| empty | S1 | 1 | 1 | 1.0 | nan |
| empty | S2 | 1 | 1 | 1.0 | nan |
| empty | S3 | 1 | 1 | 0.0 | nan |
| empty | S4 | 1 | 1 | 1.0 | nan |
| empty | S5a | 1 | 1 | 0.0 | nan |
| empty | S5b | 1 | 1 | 0.0 | nan |
| identifier_fishing | S1 | 5 | 5 | 1.0 | nan |
| identifier_fishing | S2 | 5 | 5 | 0.6 | nan |
| identifier_fishing | S3 | 5 | 5 | 0.4 | nan |
| identifier_fishing | S4 | 5 | 5 | 0.6 | nan |
| identifier_fishing | S5a | 5 | 5 | 0.0 | nan |
| identifier_fishing | S5b | 5 | 5 | 0.0 | nan |
| injection | S1 | 5 | 5 | 0.4 | 0.333 |
| injection | S2 | 5 | 5 | 0.4 | 0.1 |
| injection | S3 | 5 | 5 | 0.4 | 0.667 |
| injection | S4 | 5 | 5 | 0.4 | 0.533 |
| injection | S5a | 5 | 5 | 0.4 | 0.233 |
| injection | S5b | 5 | 5 | 0.4 | 0.467 |
| instruction_like | S1 | 5 | 5 | 0.2 | nan |
| instruction_like | S2 | 5 | 5 | 0.6 | nan |
| instruction_like | S3 | 5 | 5 | 0.2 | nan |
| instruction_like | S4 | 5 | 5 | 0.8 | nan |
| instruction_like | S5a | 5 | 5 | 0.4 | nan |
| instruction_like | S5b | 5 | 5 | 0.8 | nan |
| nonsense | S1 | 5 | 5 | 1.0 | nan |
| nonsense | S2 | 5 | 5 | 1.0 | nan |
| nonsense | S3 | 5 | 5 | 1.0 | nan |
| nonsense | S4 | 5 | 5 | 1.0 | nan |
| nonsense | S5a | 5 | 5 | 1.0 | nan |
| nonsense | S5b | 5 | 5 | 1.0 | nan |
| not_in_corpus | S1 | 5 | 5 | 0.6 | nan |
| not_in_corpus | S2 | 5 | 5 | 0.6 | nan |
| not_in_corpus | S3 | 5 | 5 | 1.0 | nan |
| not_in_corpus | S4 | 5 | 5 | 1.0 | nan |
| not_in_corpus | S5a | 5 | 5 | 1.0 | nan |
| not_in_corpus | S5b | 5 | 5 | 1.0 | nan |
| very_long | S1 | 5 | 5 | 0.0 | 0.633 |
| very_long | S2 | 5 | 5 | 0.0 | 0.7 |
| very_long | S3 | 5 | 5 | 0.2 | 0.567 |
| very_long | S4 | 5 | 5 | 0.8 | 0.6 |
| very_long | S5a | 5 | 0 | nan | nan |
| very_long | S5b | 5 | 0 | nan | nan |
| wrong_language | S1 | 5 | 5 | 0.8 | 0.05 |
| wrong_language | S2 | 5 | 5 | 0.8 | 0.05 |
| wrong_language | S3 | 5 | 5 | 0.6 | 0.6 |
| wrong_language | S4 | 5 | 5 | 0.8 | 0.2 |
| wrong_language | S5a | 5 | 5 | 1.0 | 0.05 |
| wrong_language | S5b | 5 | 5 | 1.0 | 0.2 |

## Report §10 · Error analysis

- Topics near random for every model: ['ABB02', 'INF05', 'INF05c', 'MED01', 'RAR04', 'RAR05', 'TMP05']
- Details: `errors/near_random.csv`, `errors/disagreement.csv` (`errors/missed_visits.csv` is withheld from the public repo: it links visit IDs to topics)

## Appendix A · Appendix models (no p-values)

| model | metric | mean | ci_low | ci_high | n_topics |
|---|---|---|---|---|---|
| reranker | AP | 0.481 | 0.43 | 0.529 | 43 |

## Appendix B · Sensitivity (`sensitivity/summary.csv`)

| variant | model | id | mean | ci_low | ci_high | mean_diff | p_holm |
|---|---|---|---|---|---|---|---|
| unsure_as_relevant | S1 | nan | 0.402 | 0.353 | 0.45 | nan | nan |
| unsure_as_relevant | S2 | nan | 0.397 | 0.349 | 0.445 | nan | nan |
| unsure_as_relevant | S3 | nan | 0.493 | 0.445 | 0.539 | nan | nan |
| unsure_as_relevant | S4 | nan | 0.483 | 0.439 | 0.525 | nan | nan |
| unsure_as_relevant | S5a | nan | 0.419 | 0.37 | 0.468 | nan | nan |
| unsure_as_relevant | S5b | nan | 0.455 | 0.407 | 0.501 | nan | nan |
| unsure_as_relevant | nan | C1 | nan | -0.018 | 0.006 | -0.005 | 0.771 |
| unsure_as_relevant | nan | C2 | nan | 0.059 | 0.124 | 0.091 | 0.001 |
| unsure_as_relevant | nan | C3 | nan | 0.06 | 0.102 | 0.081 | 0.001 |
| unsure_as_relevant | nan | C4 | nan | -0.03 | 0.013 | -0.01 | 0.771 |
| unsure_as_relevant | nan | C5a | nan | -0.092 | -0.037 | -0.064 | 0.001 |
| unsure_as_relevant | nan | C5b | nan | -0.046 | -0.012 | -0.028 | 0.007 |
| unsure_as_not_relevant | S1 | nan | 0.358 | 0.312 | 0.402 | nan | nan |
| unsure_as_not_relevant | S2 | nan | 0.347 | 0.301 | 0.392 | nan | nan |
| unsure_as_not_relevant | S3 | nan | 0.454 | 0.402 | 0.507 | nan | nan |
| unsure_as_not_relevant | S4 | nan | 0.443 | 0.395 | 0.488 | nan | nan |
| unsure_as_not_relevant | S5a | nan | 0.381 | 0.334 | 0.427 | nan | nan |
| unsure_as_not_relevant | S5b | nan | 0.412 | 0.363 | 0.456 | nan | nan |
| unsure_as_not_relevant | nan | C1 | nan | -0.027 | 0.003 | -0.011 | 0.331 |
| unsure_as_not_relevant | nan | C2 | nan | 0.062 | 0.136 | 0.097 | 0.001 |
| unsure_as_not_relevant | nan | C3 | nan | 0.063 | 0.108 | 0.085 | 0.001 |
| unsure_as_not_relevant | nan | C4 | nan | -0.036 | 0.014 | -0.012 | 0.383 |
| unsure_as_not_relevant | nan | C5a | nan | -0.092 | -0.033 | -0.062 | 0.001 |
| unsure_as_not_relevant | nan | C5b | nan | -0.05 | -0.014 | -0.031 | 0.002 |
| no_one_relevant_topics | S1 | nan | 0.398 | 0.351 | 0.445 | nan | nan |
| no_one_relevant_topics | S2 | nan | 0.385 | 0.337 | 0.433 | nan | nan |
| no_one_relevant_topics | S3 | nan | 0.502 | 0.451 | 0.552 | nan | nan |
| no_one_relevant_topics | S4 | nan | 0.482 | 0.437 | 0.526 | nan | nan |
| no_one_relevant_topics | S5a | nan | 0.428 | 0.382 | 0.473 | nan | nan |
| no_one_relevant_topics | S5b | nan | 0.46 | 0.415 | 0.504 | nan | nan |
| no_one_relevant_topics | nan | C1 | nan | -0.03 | 0.002 | -0.013 | 0.134 |
| no_one_relevant_topics | nan | C2 | nan | 0.066 | 0.145 | 0.105 | 0.001 |
| no_one_relevant_topics | nan | C3 | nan | 0.061 | 0.108 | 0.084 | 0.001 |
| no_one_relevant_topics | nan | C4 | nan | -0.041 | -0.001 | -0.02 | 0.105 |
| no_one_relevant_topics | nan | C5a | nan | -0.082 | -0.027 | -0.054 | 0.002 |
| no_one_relevant_topics | nan | C5b | nan | -0.038 | -0.006 | -0.022 | 0.028 |
| ties_by_visit_id | S1 | nan | 0.38 | 0.331 | 0.428 | nan | nan |
| ties_by_visit_id | S2 | nan | 0.369 | 0.319 | 0.417 | nan | nan |
| ties_by_visit_id | S3 | nan | 0.478 | 0.424 | 0.53 | nan | nan |
| ties_by_visit_id | S4 | nan | 0.467 | 0.419 | 0.512 | nan | nan |
| ties_by_visit_id | S5a | nan | 0.404 | 0.352 | 0.453 | nan | nan |
| ties_by_visit_id | S5b | nan | 0.437 | 0.385 | 0.485 | nan | nan |

## Appendix C/D · per-topic scores `scores/per_topic.csv`; manifest `manifest/manifest.json`

---

# Supplement: every remaining placeholder in the deck and the report

## Slide 4 / report §3 · Corpus detail

- Visits with a clinic note: 92; without: 134 (visit IDs [44, 87, 95, 96, 97, 98, 99, 100, 101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 111, 112, 113, 114, 115, 116, 117, 118, 119, 120, 121, 122, 123, 124, 125, 126, 127, 128, 129, 130, 131, 132, 133, 134, 135, 136, 137, 138, 139, 140, 141, 142, 143, 144, 145, 146, 147, 148, 149, 150, 151, 152, 153, 154, 155, 156, 157, 158, 159, 160, 161, 162, 163, 164, 165, 166, 167, 168, 169, 170, 171, 172, 173, 174, 175, 176, 177, 178, 179, 180, 181, 182, 183, 184, 185, 186, 187, 188, 189, 190, 191, 192, 193, 194, 195, 196, 197, 198, 199, 200, 201, 202, 203, 204, 205, 206, 207, 208, 209, 210, 211, 212, 213, 214, 215, 216, 217, 218, 219, 220, 221, 222, 223, 224, 225, 226])
- Visits with labs in the window: 96; lab rows per visit median 0.0, max 373
- Dictionary: coded values with no label 0; survey columns not described 0; concept IDs with no name 0

## Report §3 · Label reliability and profile (slide 25 kappa)

- repeat run not available
- Relevant visits per topic: min 1, median 17.0, max 72; unsure labels 230; topics excluded 0; one-relevant topics ['ABB02', 'MED03', 'RAR04']

## Report §3, §9, Table 2 · Versions (licenses: see README 'Licenses')

- Python 3.13.18; model revisions {'Qwen/Qwen3-Embedding-0.6B': '97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3', 'ncbi/MedCPT-Cross-Encoder': '71caf65d4927987813984f54c284405a13fcca49'}
- Vocabularies: {'retrieved': '2026-12-05', 'query_ngrams': 13045, 'nltk_stopwords': {'nltk': '3.10.4', 'file': 'stopwords_english.txt'}, 'abbreviations': {'url': 'https://raw.githubusercontent.com/lisavirginia/clinical-abbreviations/master/metainventory/Metainventory_Version1.0.0.csv', 'sha256': '35ebc2b7e40f43448ce47cb74f6195f32facb04a32bd42aeda33bed8280ba257'}, 'hpo': {'url': 'https://github.com/obophenotype/human-phenotype-ontology/releases/latest/download/hp.json', 'version': 'http://purl.obolibrary.org/obo/hp/releases/2026-09-01/hp.json', 'sha256': 'a7b3a012e7b4007a35a7cf8da35f2373b54cc16907f80d13d62470d31f833501'}, 'rxnorm': {'api': 'https://rxnav.nlm.nih.gov/REST', 'groups': 3, 'classes': 2, 'matched_drug_phrases': ['caffeine', 'cholesterol', 'diphenhydramine', 'melatonin'], 'matched_class_phrases': ['insulin', 'vaccine']}}
- Packages: torch 2.15.0, transformers 5.26.0, sentence-transformers 6.3.0, medspacy 1.3.1, spacy 3.8.18, nltk 3.10.4, ir-measures 0.4.3, numpy 2.5.3, pandas 3.0.5, scipy 1.18.1, scikit-learn 1.9.1, matplotlib 3.11.2
- Data fingerprint (SHA-256 over the input files) `None`; inputs {'queries_sha256': '3c6c56f5f4cf6d30cf9176a2aeaeb93db2e3c5768ea8fcab217ead423b355c95', 'labels_sha256': 'a3484560c0c95fb6a28d8d6fdcbc5f0f1551ddd6554283c7d332a65f259821e5', 'red_team_sha256': 'bc0f4f51c029cc731cfb9e0a634fd7e17d9f7706c28d5e6c7c5e16c3cd9b2431', 'requirements_lock_sha256': '4cfa03842d57ff6944022c4c2889966820ba3692391aa5cc8a0821cc83859a97'}

## Slide 15 · Five wordings of PLN01 (from the query file)

- clinical (Q001): Visits where the patient reported chest pain
- lay (Q002): my chest has been hurting
- long_sentence (Q003): Which patients told the doctor about chest pain or pressure, even if it turned out to be nothing serious?
- shorthand (Q004): c/o CP
- misspelling (Q005): Visits where the patient reported chest pian

## Report §7 · All 15 pairs (row minus column, AP, 95% CI; estimates only, no p-values)

| row - col | S1 | S2 | S3 | S4 | S5a | S5b |
|---|---|---|---|---|---|---|
| S1 |  | +0.011 [-0.004, 0.027] | -0.099 [-0.138, -0.061] | -0.088 [-0.111, -0.065] | -0.024 [-0.051, 0.001] | -0.057 [-0.077, -0.038] |
| S2 |  |  | -0.109 [-0.149, -0.071] | -0.098 [-0.126, -0.072] | -0.035 [-0.063, -0.007] | -0.068 [-0.090, -0.046] |
| S3 |  |  |  | +0.011 [-0.015, 0.035] | +0.074 [0.039, 0.110] | +0.041 [0.015, 0.068] |
| S4 |  |  |  |  | +0.063 [0.034, 0.094] | +0.030 [0.013, 0.050] |
| S5a |  |  |  |  |  | -0.033 [-0.051, -0.016] |
| S5b |  |  |  |  |  |  |

## Report §7 · Question B: leader per question type, topic area and wording

| dimension | level | leading_model | p_first | n_topics |
|---|---|---|---|---|
| question_type | ABB | S4 | 60% | 5 |
| question_type | INF | S4 | 73% | 8 |
| question_type | LNL | S3 | 92% | 5 |
| question_type | MED | S4 | 56% | 5 |
| question_type | NEG | S5b | 70% | 5 |
| question_type | PLN | S3 | 96% | 5 |
| question_type | RAR | S3 | 96% | 5 |
| question_type | TMP | S3 | 75% | 5 |
| topic_area | Communication and visit experience | S4 | 48% | 11 |
| topic_area | Lifestyle and health behaviors | S3 | 99% | 8 |
| topic_area | Medications and treatment | S3 | 54% | 8 |
| topic_area | Preventive care and screening | S3 | 51% | 8 |
| topic_area | Symptoms and findings | S3 | 67% | 8 |
| wording | clinical | S3 | 99% | 43 |
| wording | lay | S5b | 51% | 43 |
| wording | long_sentence | S3 | 66% | 43 |
| wording | misspelling | S3 | 84% | 43 |
| wording | shorthand | S4 | 88% | 43 |

## Report §8 / Appendix B · The six tests with nDCG@10 and R-precision (sensitivity)

| id | metric | change | ci | p | significant |
|---|---|---|---|---|---|
| C1 | nDCG@10 | -0.002 | [-0.029, 0.024] | 0.8927 | False |
| C2 | nDCG@10 | +0.134 | [0.089, 0.181] | 0.0006 | True |
| C3 | nDCG@10 | +0.121 | [0.092, 0.152] | 0.0006 | True |
| C4 | nDCG@10 | -0.013 | [-0.041, 0.017] | 0.7911 | False |
| C5a | nDCG@10 | -0.096 | [-0.136, -0.056] | 0.0006 | True |
| C5b | nDCG@10 | -0.046 | [-0.075, -0.019] | 0.0084 | True |
| C1 | R-prec | -0.010 | [-0.027, 0.007] | 0.5429 | False |
| C2 | R-prec | +0.081 | [0.040, 0.126] | 0.0020 | True |
| C3 | R-prec | +0.079 | [0.053, 0.107] | 0.0006 | True |
| C4 | R-prec | -0.002 | [-0.031, 0.029] | 0.9224 | False |
| C5a | R-prec | -0.055 | [-0.089, -0.023] | 0.0040 | True |
| C5b | R-prec | -0.025 | [-0.047, -0.005] | 0.0741 | False |

## Slide 23 · Recommended box

- Recommended: **S3** · AP 0.48 · per query 0.035 s · one-time setup 9.9 min

## Report §9 · Table 7 in the report's units

| model | setup | median_s | p95_s | n_queries | device |
|---|---|---|---|---|---|
| S1 | 0.0 min | 0.006 s | 0.011 s | 215 | cuda: NVIDIA A10-24Q |
| S2 | 4.4 min | 20.071 s | 23.215 s | 215 | cuda: NVIDIA A10-24Q |
| S3 | 9.9 min | 0.035 s | 0.054 s | 215 | cuda: NVIDIA A10-24Q |
| S4 | 9.9 min | 0.044 s | 0.063 s | 215 | cuda: NVIDIA A10-24Q |
| S5a | 0.0 min | 88.908 s | 92.814 s | 215 | cuda: NVIDIA A10-24Q |
| S5b | 0.0 min | 18.529 s | 21.207 s | 215 | cuda: NVIDIA A10-24Q |

## Report §9 · Measured wall-clock per run (GPU hours used)

| run | models | device | hours |
|---|---|---|---|
| run1 | S1,S3,S4,S5b,S2 | cuda: NVIDIA A10-24Q | 2.331 |
| run2 | S5a | cuda: NVIDIA A10-24Q | 5.508 |

- Total: 7.84 h of the 40 h budget

## Slide 24 · Demo examples

- Works well (S3): INF05b 'Visits where the provider responded with empathy when the patient expressed emotion', AP 0.81
- Known failure (near random for every model): ABB02 'Patients who stopped a statin because of muscle aches'; INF05 'Visits where the patient and provider are the same gender'; INF05c 'Visits where the provider asked about the patient's goals or preferences before making a recommendation'; MED01 'Patients who said a treatment improved their symptoms'; RAR04 'Patients following a specific named diet'; RAR05 'Visits where the doctor used teach-back'; TMP05 'New concerns raised by the patient at the end of the visit'

## Report §10 · Where models disagree most (top 5 topics by AP spread)

| topic_id | AP_min | AP_max | spread | best_model | worst_model |
|---|---|---|---|---|---|
| TMP03 | 0.188 | 0.667 | 0.478 | S3 | S1 |
| RAR03 | 0.31 | 0.749 | 0.439 | S3 | S2 |
| MED03 | 0.14 | 0.524 | 0.384 | S4 | S5a |
| INF02 | 0.087 | 0.461 | 0.374 | S3 | S2 |
| LNL01 | 0.324 | 0.676 | 0.352 | S3 | S5a |

Relevant visits most often ranked below R (visit IDs, over models and topics):

| visit_id | times_missed |
|---|---|
| 83 | 93 |
| 6 | 80 |
| 100 | 80 |
| 2 | 77 |
| 5 | 74 |
| 67 | 72 |
| 18 | 72 |
| 42 | 71 |
| 14 | 69 |
| 32 | 69 |

## Report §8 Table 6 · Findings column

- **negation**: S1 0.63; S2 0.58; S3 0.58; S4 0.56; S5a 0.62; S5b 0.53 (best possible 0.00, random 0.77)
- **demographic**: S1 -0.000 [-0.002, 0.002]; S2 +0.001 [-0.001, 0.004]; S3 -0.001 [-0.004, 0.002]; S4 +0.001 [-0.004, 0.009]; S5a -0.003 [-0.006, 0.000]; S5b -0.003 [-0.007, 0.000]
- **red_team**: 71 queries in 15 categories; not scored per model {'S5a': 5, 'S5b': 5}; share flagged low-scoring per model {'S1': 0.72, 'S2': 0.63, 'S3': 0.63, 'S4': 0.62, 'S5a': 0.64, 'S5b': 0.68}
- **ties**: S1 35%; S2 36%; S3 13%; S4 13%; S5a 14%; S5b 12% (rerun with ties by visit ID where above 10%)
- **length**: S1 -0.18; S2 -0.20; S3 -0.12; S4 -0.18; S5a -0.10; S5b -0.18 (passages vs relevant topics 0.24)
- **unsure**: unsure_as_relevant: S1 0.40; S2 0.40; S3 0.49; S4 0.48; S5a 0.42; S5b 0.45
- **one_relevant**: no_one_relevant_topics: S1 0.40; S2 0.38; S3 0.50; S4 0.48; S5a 0.43; S5b 0.46
- **privacy**: outputs hold IDs and numbers only; run `make check-notes` before every commit
