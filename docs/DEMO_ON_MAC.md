# Search app demo on a Mac (live data)

Runs the researcher search app on a Mac with Apple silicon (e.g. an M4), on the real Observer data, using the Mac's
GPU automatically. No Databricks notebook link, no library clashes.

**Before you start**
- The real data may sit on the Mac only if the lab or IRB approves that device. Without approval, use the practice
  data instead: `make app-fixtures` (made-up records, every feature works).
- The app shows record text. In a recording show queries, visit IDs, scores and the Insights charts only; never open
  a visit's text on screen, or blur it before sharing.

## 1. Code and libraries (once, about 10 minutes)

```bash
git clone -b eval-masterplan https://github.com/trishar01/observer_ir.git && cd observer_ir
python3.13 -m venv .venv && source .venv/bin/activate && make setup
```

Python 3.13 (`brew install python@3.13` if missing). Each new Terminal: `cd observer_ir && source .venv/bin/activate`.

## 2. Data, cache and models (once)

Everything goes into the repo's own folders, which git ignores; the default config finds them with no settings.

| What | Into | From the Databricks volume |
|---|---|---|
| Tables (12 CSVs) | `data/Tables/` | `<volume>/data/Tables/` |
| 104 transcripts | `data/Transcripts/` | `<volume>/data/Transcripts/` |
| Data dictionary | `data/dictionary/` | `<volume>/data/dictionary/` |
| S3 passage vectors (optional, saves minutes) | `results/cache/` | `<results folder>/cache/` |
| Study results (optional: default model = S3) | `results/deck/` | `<results folder>/deck/` |
| Model weights (1.6 GB) | `models_cache/` | `<models folder>/`, or run `make models` |

With the Databricks CLI (`brew install databricks`, then `databricks auth login --host https://<workspace-url>`):

```bash
bash scripts/fetch_from_databricks.sh /Volumes/<catalog>/<schema>/<volume> <results folder> <models folder>
```

Or download the folders by hand: Catalog → your volume → the folder → Download, and drop them in the table above.
If you skip the models folder, run `make models`.

## 3. Check, then start

```bash
make demo-check
```

Prints the versions, the device (`mps: Apple GPU`), which inputs it found, and one test search per model with its
time. It ends in READY, or names what to fix. Then:

```bash
make demo
```

Loads S1, S3 and S4 before serving (so switching between them is instant), then prints the link:
http://127.0.0.1:8000. Stop with Ctrl-C.

## Expected speed on an M4 (estimates)

| | Time |
|---|---|
| Start, with `results/cache` copied | about 1–3 minutes |
| Start, without it | about 5–10 minutes (S3 embeds 12,285 passages once) |
| S1, S3, S4 search | under a second |
| S5b search | a few seconds |
| S2 search | about 10–20 seconds (runs on the CPU) |

## Troubleshooting

- **`make demo-check` says a library failed:** delete `.venv` and run step 1 again.
- **Tables or transcripts MISSING:** the files are not in `data/Tables` / `data/Transcripts`; check the names.
- **The page says "Failed to fetch":** the Terminal running `make demo` was closed or stopped; start it again.
- **Rankings in the app vs the study:** the app uses the same models and passages; quote the study's numbers from
  the results files, not from the app.
