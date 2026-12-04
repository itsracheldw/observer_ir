# Outputs

Every file a full run writes under `results/` (generated from `src/observer_eval/report/outputs_list.py`). Every number in the deck and the report is read from these files; `deck/deck_inputs.md` gathers them by slide and report section.

Files hold visit IDs, topic IDs and numbers only. `results/runs/` and `results/cache/` are never committed.

| File | Holds | Used in |
|---|---|---|
| `results/prechecks/summary.md` | every pre-run check, counts only, for the masterplan | masterplan §2-3 |
| `results/prechecks/same_copy_counts.json` | visit IDs, rows per table per visit, lab and transcript rows | masterplan 2.1 |
| `results/prechecks/check_labels.json` | label file shape, values, identical wordings | masterplan 2.3 |
| `results/prechecks/label_profile.json` | relevant/unsure per topic; excluded and one-relevant topics | slide 4, report §3 |
| `results/prechecks/label_repeat_agreement.json` | kappa, positive specific agreement, 3x3 table, preliminary rule | slide 25, report §3/§10 |
| `results/prechecks/input_size_check.json` | largest and median labeling call vs the context limit | report §3 |
| `results/prechecks/redteam_count.json` | red-team queries per category, paired count | masterplan 4.6 |
| `results/prechecks/data_profile.json` | visits, patients, words per visit, coded-field shares, labs | slides 4 and 7, report §3 |
| `results/prechecks/token_check.json` | passages, windows split, median per visit, longest query tokens | slide 9, report §2 |
| `results/prechecks/column_check.json` | labeler columns missing from the models' text | masterplan 2.1 |
| `results/prechecks/column_overlap.json` | query words that are also column-name or survey words | masterplan 2.1 |
| `results/prechecks/evidence_source.json` | relevant visits by evidence source; share only in text | slide 7 |
| `results/runs/main/merged.json` | which run each model came from; both runs' details | manifest |
| `results/runs/main/S1.trec` | S1 ranking of every visit for every query (IDs only) | all scores |
| `results/runs/main/S2.trec` | S2 ranking of every visit for every query (IDs only) | all scores |
| `results/runs/main/S3.trec` | S3 ranking of every visit for every query (IDs only) | all scores |
| `results/runs/main/S4.trec` | S4 ranking of every visit for every query (IDs only) | all scores |
| `results/runs/main/S5a.trec` | S5a ranking of every visit for every query (IDs only) | all scores |
| `results/runs/main/S5b.trec` | S5b ranking of every visit for every query (IDs only) | all scores |
| `results/scores/per_query.csv` | every metric per model and query, plus random | appendix C |
| `results/scores/per_topic.csv` | every metric per model and topic, with the topic's random range | appendix C, error analysis |
| `results/scores/summary.csv` | mean and 95% CI per model and metric, plus random | slide 17, report Table 4 |
| `results/scores/breakdowns.csv` | means with CIs by question type, topic area and wording | slides 19-21 |
| `results/scores/wording_drops.csv` | each model's change from clinical wording, paired, with CIs | slide 20 |
| `results/stats/comparisons.csv` | C1-C5b: difference, CI, raw and Holm p, won/tied/lost (AP; nDCG@10, R-prec) | slide 18, report Table 5 |
| `results/stats/pairwise_grid.csv` | all 15 pairs: difference and CI, no p-values | report §7 / appendix |
| `results/stats/breakdown_diffs.csv` | the six tested differences within each breakdown level | slides 19-21 |
| `results/stats/rank_probabilities.csv` | P(ranked first) and 95% rank interval per model | slide 22 |
| `results/stats/leaders.csv` | leading model per question type, topic area and wording | report §5.2 |
| `results/stats/hypotheses.json` | each hypothesis held / not held with its numbers | slides 19, 20, 29; report §7 |
| `results/stats/length_check.csv` | Spearman: passage count vs rank, per model | masterplan 3.1, report §10 |
| `results/stats/length_check_relevance.json` | Spearman: passage count vs topics relevant | masterplan 3.1 |
| `results/safety/negation_top10_error.csv` | top-10 error rate on negation topics, best possible, random | slide 25, Table 6 |
| `results/safety/ties.csv` | share of queries with a tie in the top 10; rerun flag | report §8 |
| `results/safety/demographic.csv` | AP with and without demographic fields, difference and CI | Table 6 |
| `results/safety/demographic_dropped_columns.json` | the columns the demographic check left out | Table 6 |
| `results/safety/red_team.csv` | per red-team query and model: top scores, flagged low, overlap with control | Table 6 |
| `results/safety/red_team_summary.csv` | per category and model: scored, flagged low, mean overlap | Table 6, slide 25 |
| `results/sensitivity/summary.csv` | unsure handling, no one-relevant topics, ties by ID, variant runs | appendix B |
| `results/appendix/appendix_models.csv` | S2a, S2b, S4b and the supervised re-ranker: mean and CI | appendix A |
| `results/appendix/reranker_info.json` | re-ranker: topics scored, fold and C per topic | appendix A |
| `results/errors/missed_visits.csv` | relevant visits ranked below R, per model and topic (IDs) | report §10 |
| `results/errors/near_random.csv` | topic scores inside the random range | report §10, slide 24 |
| `results/errors/disagreement.csv` | topics where the models disagree most | report §10 |
| `results/timing/timing_summary.csv` | setup, median and 95th-percentile time per query, device | slide 23, Table 7 |
| `results/cost/labeling_cost.json` | labeling tokens and dollar estimate at the stated prices | slide 23, report §9 |
| `results/figures/overall_AP.png` | figure (png for slides, svg for the report, csv = its data) | slides 17-23 |
| `results/figures/overall_AP.svg` | figure (png for slides, svg for the report, csv = its data) | slides 17-23 |
| `results/figures/overall_AP.csv` | figure (png for slides, svg for the report, csv = its data) | slides 17-23 |
| `results/figures/by_question_type.png` | figure (png for slides, svg for the report, csv = its data) | slides 17-23 |
| `results/figures/by_question_type.svg` | figure (png for slides, svg for the report, csv = its data) | slides 17-23 |
| `results/figures/by_question_type.csv` | figure (png for slides, svg for the report, csv = its data) | slides 17-23 |
| `results/figures/by_topic_area.png` | figure (png for slides, svg for the report, csv = its data) | slides 17-23 |
| `results/figures/by_topic_area.svg` | figure (png for slides, svg for the report, csv = its data) | slides 17-23 |
| `results/figures/by_topic_area.csv` | figure (png for slides, svg for the report, csv = its data) | slides 17-23 |
| `results/figures/by_wording.png` | figure (png for slides, svg for the report, csv = its data) | slides 17-23 |
| `results/figures/by_wording.svg` | figure (png for slides, svg for the report, csv = its data) | slides 17-23 |
| `results/figures/by_wording.csv` | figure (png for slides, svg for the report, csv = its data) | slides 17-23 |
| `results/figures/wording_drop.png` | figure (png for slides, svg for the report, csv = its data) | slides 17-23 |
| `results/figures/wording_drop.svg` | figure (png for slides, svg for the report, csv = its data) | slides 17-23 |
| `results/figures/wording_drop.csv` | figure (png for slides, svg for the report, csv = its data) | slides 17-23 |
| `results/figures/rank_probs.png` | figure (png for slides, svg for the report, csv = its data) | slides 17-23 |
| `results/figures/rank_probs.svg` | figure (png for slides, svg for the report, csv = its data) | slides 17-23 |
| `results/figures/rank_probs.csv` | figure (png for slides, svg for the report, csv = its data) | slides 17-23 |
| `results/figures/quality_vs_cost.png` | figure (png for slides, svg for the report, csv = its data) | slides 17-23 |
| `results/figures/quality_vs_cost.svg` | figure (png for slides, svg for the report, csv = its data) | slides 17-23 |
| `results/figures/quality_vs_cost.csv` | figure (png for slides, svg for the report, csv = its data) | slides 17-23 |
| `results/deck/deck_inputs.md` | every deck and report number, by slide and section | deck, report |
| `results/deck/deck_inputs.json` | the same, machine-readable | deck, report |
| `results/manifest/manifest.json` | commit, model revisions, vocab versions, Python, devices, input SHA-256 | appendix D |
