# CLAUDE.md: project context for Claude Code

## Project

**Observer IR**, CIS 5980 AI Capstone (AI Engineering track), University of Pennsylvania.
- **Team:** Rachel Wu (`itsracheldw/observer_ir`) and Trisha Raju (fork `trishar01/observer_ir`). **TA:** Kyle
  Sullivan. **Data owner:** Dr. Kevin Johnson's lab (the Observer project).
- **This repo is only the evaluation study** in `docs/EVAL_PROTOCOL.md`: five retrieval models (S1-S5) compared on
  104 de-identified clinic visits, 200 queries (40 topics x 5 wordings) and LLM-made labels. The protocol is the
  source of truth; follow it, and log any change made after the `eval-protocol-v1` tag in its section 8 (deviations
  log). `docs/OUTPUTS.md` fixes the files and columns one run writes into `results/`; primary metric is AP.
- The earlier chat app, agents and old evaluation code live on the `claude-updates` and `advanced-agent` branches,
  not here.
- **Working branch:** `rachel`.

## Hard rules

1. **Data stays local.** `data/Tables/`, `data/Transcripts/` and `results/runs/` are git-ignored; never commit their
   contents, any spreadsheet, or any notebook (the labeling notebook holds personal workspace paths).
2. **Never look at record content.** Checks print counts, column names, IDs and summary numbers only; never a note,
   transcript line, survey answer or field value. Read notebooks' code cells, not their outputs.
3. **No record text in docs or reports:** visit IDs and numbers only. Run `python scripts/check_no_notes.py` before
   every commit.
4. **Remote models only on the approved endpoint.** Records go only to the lab-approved Databricks endpoint used for
   labeling. Every retrieval model runs locally, except S5 (and S5b) on a GPU in the lab's Databricks workspace
   (protocol 3.5; the lab approved that compute for these data on 2026-12-04). Nothing else leaves the Mac.
5. **No synthetic data.** Colab only with a Penn-managed Google account.
6. **Never write the user's email** into any file or request.
7. **Commits carry no Claude attribution.**

## Data facts

- 104 visits (IDs 1-104) from 101 patients; every visit has a transcript. 92 have a clinic note: the export holds
  none for visits 44, 87 and 95-104 (protocol 2.1). They stay in the corpus; the pre-run check lists them.
- The data owner confirmed that the export tables are de-identified. Every table except `audit_logs` and
  `observation` is used, with every column; the labeler and the models see the same tables and columns (protocol 2.1).
- Labs are keyed by person: each visit gets the patient's labs from 365 days before to 30 days after the visit, latest
  result per test.

## Working conventions

- Plain Python, small functions, docstrings that say what and why. Open text files with `encoding="utf-8"`.
  Python 3.11 and 3.13.
- No setting is tuned on the labels; every model setting is fixed in the protocol.
- Rachel works on an Apple M4 (16 GB, zsh); Trisha on Windows (PowerShell, one command per line).
