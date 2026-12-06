# System card: Observer IR search app and evaluation pipeline (final)

## System
A local, single-user search tool over de-identified clinic visits, and the pipeline that evaluated its models.

- **Input:** a question in plain words, shorthand or with typos; optional follow-ups ("which of these are female?").
- **Output:** every visit ranked likeliest first, with its best-matching passage; an Insights dashboard (diagnoses,
  medications, timeline, vitals, labs, provider survey summaries); saved cohorts of visit IDs, exportable as CSV.
- **Not included:** generated answers. Earlier milestones produced cited answers with a local LLM; the final system
  returns ranked evidence only (records may not go to a remote LLM without approval, and generated answers would
  need their own evaluation).

## Architecture
Tables + transcripts → one visit document (codes named, surveys labeled) → passages → the chosen model scores each
passage → a visit scores as its best passage → ranked visits. The app (`src/observer_eval/app/`) calls the same code
as the evaluation, so a ranking in the app is the ranking the study measured.

## Deployment
FastAPI on 127.0.0.1 only (trusted-host check); runs on a laptop (Apple GPU or CPU), on a Databricks classic
cluster, or on the made-up fixtures. Start-up 1-3 minutes with the S3 passage cache; searches with S1, S3 and S4
under a second.

## Data handling and privacy
- The Observer data stays on approved storage; nothing from it is committed (`.gitignore`, pre-commit and CI check
  `scripts/check_no_notes.py`).
- The app shows record text, so it is for approved users and machines only; recordings show queries, IDs, scores
  and charts, not record text.
- Logs and results hold visit IDs and numbers only. The answer key and run files, which link visit IDs to clinical
  topics, are withheld from the public repository.
- Labeling ran inside Penn's Databricks; no record was sent to an outside API.

## Risks and mitigations
| Risk | Mitigation |
|---|---|
| A negated or family-history mention ranked as a match | S2's ConText; negation top-10 error measured for every model |
| Over-trust in rankings | Every visit shown with its matching passage; results framed as candidates for review |
| Unequal quality across groups | Demographic check (demographic columns removed and rescored) |
| Identity-seeking or out-of-scope queries | 71 red-team queries scored and flagged |
| Misreading LLM labels as clinical truth | Stated on every results slide and in the report |

## Cost and latency
7.8 GPU hours on one NVIDIA A10 for the full study; per query on the A10: S1 0.006 s, S3 0.035 s, S4 0.044 s, S5b
18.5 s, S2 20.1 s, S5a 88.9 s (`results/timing/`). Labeling cost pending the token logs (`results/cost/`).
