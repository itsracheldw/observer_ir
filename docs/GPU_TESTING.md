# GPU testing guide (for Rachel)

Trisha's laptop has no usable GPU, so the language-model tests either didn't finish or ran only on a small subset.
This guide runs the full set on a machine with a GPU and sends the results back to Trisha's repository
(`trishar01/observer_ir`, branch `claude-updates`).

**What you do:** set up once (about 30 minutes), start one command, let it run (a few hours), run a privacy check,
then push the reports straight to `claude-updates`. You're already a collaborator, so you have write access.

---

## 0. Before you start

| Need | Notes |
|---|---|
| Write access to `trishar01/observer_ir` | done: you're a collaborator |
| The Observer export (`data/Tables`) | the same files from the Penn Box folder; they stay on your machine and are never committed |
| A GPU Ollama can use | an NVIDIA card on Windows or Linux, or an Apple Silicon Mac (M1–M4) |
| Python 3.11 or newer, Git | `python --version`, `git --version` |
| About 15 GB of free disk | language models (7.5 GB), embedding models (1.5 GB), Python packages |
| Plugged in, sleep turned off | the agent steps take hours |

**Privacy (same rules as always):**
- The data stays on your machine.
- Only `.md` reports (metrics and visit IDs) are committed.
- Use only local models. Don't set `OBSERVER_ALLOW_REMOTE_LLM`.

---

## 1. Get Trisha's branch (a separate folder from your own repository)

Windows (PowerShell) or Mac (Terminal):

```bash
git clone https://github.com/trishar01/observer_ir.git observer_ir_trisha
cd observer_ir_trisha
git checkout claude-updates
```

You work directly on `claude-updates`, Trisha's branch. Don't touch `main`, and never use `git push --force`.

Now copy the export so that the CSVs sit directly in `observer_ir_trisha/data/Tables/`. The path should be
`data/Tables/note.csv`, not `data/Tables/Tables/note.csv`. `git status` must not list `data/Tables`, because it's
ignored.

**Transcripts are required.** Make a folder `data/Tables/transcripts/` and copy the per-visit transcript workbooks
(`<visit number>.xlsx`) from Box into it. Don't put them directly in `data/Tables`. Without them the tests stop with a
message saying the transcripts are missing.

## 2. Python environment

**Windows (PowerShell):**
```powershell
python -m venv .venv
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt -r requirements-dense.txt
```

**Mac:**
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt -r requirements-dense.txt
```

`requirements-dense.txt` adds the embedding models (Qwen3-Embedding and MiniLM). They download from Hugging Face the
first time a test uses them.

## 3. Ollama and the models

1. Install Ollama from https://ollama.com/download. On Windows and Mac it then runs in the background.
2. Download the two models:
   ```bash
   ollama pull qwen2.5:7b
   ollama pull qwen2.5:3b
   ```
3. **Check that it uses the GPU.** This matters most of all.
   ```bash
   ollama run qwen2.5:7b "Reply with OK."
   ollama ps
   ```
   The PROCESSOR column should say `100% GPU`. A split such as `20%/80% CPU/GPU` works but is slower. `100% CPU`
   means the GPU isn't being used:
   - NVIDIA: run `nvidia-smi`. If it fails, install the current driver from nvidia.com, restart, then check again.
   - Mac: Apple Silicon uses the GPU automatically; an Intel Mac can't.

## 4. Check the setup

```bash
python scripts/check_setup.py
```

You should see:
- notes tables fingerprint **`bc3b04e89390`**, transcripts with every file matching a visit, and **104 visits**
- **learned re-ranker matches the data**
- the Ollama model reachable, with tool calling

If the re-ranker line says MISSING ("trained on … data here is …"), your transcripts differ from Trisha's. Run
`git pull`, check again, and if it still differs run `python eval/train_ranker.py --test` and tell Trisha. Don't commit
`models/ltr.json` unless she asks. If the notes fingerprint differs, your export isn't the one her results came from:
note it and run anyway.

## 5. Run everything (one command)

```bash
python scripts/gpu_suite.py
```

It runs these steps in order and prints progress:

| Step | What it measures | Rough time on a GPU |
|---|---|---|
| setup, tests, labels | data, packages, unit tests, answer key | 2 min |
| redteam | 95 safety probes on the default system (learned re-ranker) | 2–5 min |
| retrieval | hand-set weights vs learned re-ranker, dev and test | 2 min |
| bias, cutoff | errors by sex and age; how many results to show | 2 min |
| embeddings | **Qwen3-Embedding vs MiniLM** (search quality, chunk sweep) | 10–40 min (first download) |
| agent | **full agent evaluation** (30 questions, 25 conversation turns): no model, Qwen 7B, Qwen 3B | 30–120 min |
| context | snippets vs full visits for the agent (4 settings) | 30–120 min |
| expansion | the model writes search variants vs synonym rules | 5–15 min |
| latency | time per search and per chat turn with the model | 10–30 min |

The times are guesses; they depend on the GPU. If you need to stop, press **Ctrl+C**. The summary keeps the steps
that finished. You can rerun only some steps later:

```bash
python scripts/gpu_suite.py --only agent context
python scripts/gpu_suite.py --skip embeddings
```

When it finishes, it prints the name of a summary report, `results/<date>_gpu_suite.md`. That report lists each
step's status and time, the GPU it used, and the report files each step wrote.

If a step says "exit code …", its console output is in `logs/gpu_suite/<step>.log`. That folder is never committed
because it can contain error text. Send Trisha the error lines only if they contain no note text.

## 6. Privacy check, then commit

Commit **only the new reports**. They all start with the date of your run. For example, for a run on 22 November 2026:

```bash
git restore results/history.csv models/ltr.json
git add "results/2026-11-22_*.md"
git status
```

If the run went past midnight, add the next day too (`git add "results/2026-11-23_*.md"`).

`git status` should list only new `results/....md` files under "Changes to be committed". If anything else is listed,
unstage it with `git restore --staged <file>`. Then run the check:

```bash
python scripts/check_no_notes.py
```

It must end with **"OK, safe to commit."** It blocks:
- data files
- per-example CSVs, failure sheets and label sheets
- logs
- any report containing 10 or more words copied from a note

Then commit and push straight to Trisha's branch:

```bash
git commit -m "GPU evaluation results (Qwen 2.5 7B/3B, Qwen3 embeddings)"
git pull --rebase origin claude-updates
git push origin claude-updates
```

- `git pull --rebase` first picks up anything Trisha pushed while your tests ran and puts your commit on top (no
  editor opens). Your reports are new files, so there's
  nothing to merge by hand.
- The first push asks you to sign in to GitHub; a browser window opens on Windows and Mac.

## 7. Tell Trisha

Send her the summary table from `results/<date>_gpu_suite.md`, which GPU you used and, if it differed, your data
fingerprint. The reports are already on her branch.

## 8. Later updates

If Trisha changes code and asks for a rerun:

```bash
git checkout claude-updates
git pull origin claude-updates
python scripts/gpu_suite.py --only <steps she names>
```

Then repeat steps 6–7.

---

## Troubleshooting

| Problem | Fix |
|---|---|
| `ollama` is not recognized | Install Ollama, then open a new terminal |
| `ollama ps` shows `100% CPU` | See step 3; on NVIDIA, update the driver and restart. A 7B model needs about 6 GB of GPU memory; use `--model ollama:qwen2.5:3b` if yours has less |
| "no visits to search: data/Tables is missing or empty" | The CSVs aren't directly in `data/Tables/` |
| Notes fingerprint isn't `bc3b04e89390` | Check that no transcript files (`<number>.xlsx`) sit directly in `data/Tables` (they belong in `data/Tables/transcripts/`). If it still differs, the export is different: run anyway and tell Trisha |
| "no visit transcripts in data/Tables/transcripts/" | Copy the transcript workbooks into that folder |
| "RankerMismatch: ltr.json was trained on data …" | `git pull` first; if it persists, `python eval/train_ranker.py --test` (don't commit `models/ltr.json` unless Trisha asks) |
| The embeddings step fails with an import error | `pip install -r requirements-dense.txt` (needs `transformers` 4.51 or newer) |
| The agent step shows many "(fallback)" lines | That's a measurement, not a crash: the model's answer failed a check and the quoted answer was used. The report counts the reasons |
| `check_no_notes.py` says BLOCKED | Unstage that file (`git restore --staged <file>`) and rerun the check. Never commit it |
| The push is rejected (permission) | Sign in to GitHub as the account Trisha added as a collaborator |
| The push is rejected ("fetch first" / non-fast-forward) | Trisha pushed meanwhile: `git pull --rebase origin claude-updates`, then push again. Never `--force` |
