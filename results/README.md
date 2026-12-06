# Results of the final study (committed)

The outputs of the two A10 runs, scored on the 104 labeled visits (`make results-labeled`). Numbers and IDs only;
no record text. Every figure and table in the report and the deck is read from these files.

| Folder | What it holds |
|---|---|
| `scores/` | Every metric per model, overall (`summary.csv`), per topic, per query, by question type / topic area / wording |
| `stats/` | The six planned comparisons with Holm-corrected p-values (`comparisons.csv`), rank probabilities, hypotheses |
| `figures/` | The report and deck figures (PNG and SVG) with the data behind each (CSV) |
| `timing/` | Setup and per-query time for every model on the NVIDIA A10 (latency) |
| `cost/` | Labeling-cost record (token logs pending; see the report, section 9) |
| `safety/` | Red-team summary (71 queries), negation top-10 error, demographic check, ties |
| `errors/` | Topics near random for every model, and where models disagree most |
| `appendix/`, `sensitivity/` | The learned re-ranker (appendix model), the Milestone 5 tuning check (`tuning_comparison.csv`, `tuning_overfit.json`: train/test and 5-fold re-rankers vs S4) and the sensitivity runs |
| `prechecks/` | Checks run before scoring: labels, data profile, token fit, evidence sources |
| `deck/` | `deck_inputs.md` / `.json`: every number for the deck and report, keyed by slide and section |

**Withheld** (kept on the lab's approved storage): the answer key `data/labels/query_visit_labels.csv`, the ranked
run files `runs/`, and `errors/missed_visits.csv`. They link de-identified visit IDs to clinical topics, so they are
not published. With them in place, `make results-labeled` regenerates every file here (see the main README).
Local paths to the lab workspace are replaced by `<workspace path>`.
