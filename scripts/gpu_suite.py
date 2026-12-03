"""Run the full evaluation on a machine with a GPU, in one command, and summarize it in one report.

    python scripts/gpu_suite.py                         # everything (several hours on a GPU is normal for the agent steps)
    python scripts/gpu_suite.py --only agent context    # just some steps (names below)
    python scripts/gpu_suite.py --skip embeddings       # everything except some steps
    python scripts/gpu_suite.py --model ollama:qwen2.5:7b --small ollama:qwen2.5:3b
    python scripts/gpu_suite.py --per-category 5        # model steps on 5 dev questions per category (40), not all 120

Steps (in order)
    setup       data fingerprint, packages, Ollama model, and whether Ollama runs on the GPU
    tests       unit tests
    labels      the answer key still matches (structured_labels --check)
    ranker      refit the re-ranker first, so every later step uses it: topic-grouped 5-fold CV on dev picks C and the Qwen3 features; test once
                (rewrites models/ltr.json: commit it only when the docs are updated to match)
    redteam     95 safety probes against the default system (learned re-ranker)
    retrieval   harness, dev and test: hand-set weights vs learned re-ranker
    silver      earlier reviewed silver standard (reference only, from before the category query set)
    query_types nDCG@10 by query category (8 categories, plus wording and topic area; 95% intervals) on the held-out
                test questions of the category set: BM25, hand-set weights, the learned re-ranker, the re-ranker +
                MedCPT cross-encoder (weight 0.5), and the agent without / with the model
    bias        miss rate and false positives by sex and age
    cutoff      how many results to show (dynamic_k) with the learned re-ranker
    embeddings  Qwen3-Embedding vs MiniLM (harness, dev and test); needs requirements-dense.txt
    embed_sweep optional, slow: chunk sizes and candidate counts for Qwen3-Embedding; not run unless named
    faithfulness  a local LLM judge checks each cited claim against its visit
    cross_encoder MedCPT / Qwen3-Reranker re-scoring the re-ranker's top 20; weight chosen on dev, test once
    agent       full agent evaluation (all dev questions, all 25 conversation turns), default settings,
                no model vs the main model vs the small model
    context     snippets vs full visits for the agent (context_eval)
    expansion   query expansion written by the model vs synonym rules (expansion_eval)
    latency     time per search and per chat turn with the model

Every step's console output goes to logs/gpu_suite/<step>.log (logs/ is never committed: it can contain error text).
The summary goes to results/<timestamp>_gpu_suite.md: machine, GPU, each step's status and time, and the report
files each step wrote. It holds no note text. A failed step is recorded and the next one runs.
"""
import argparse
import os
import platform
import re
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PY = sys.executable


def steps(model, small, per_category=None, claude=None):
    """(name, description, list of commands). Each command is a list of arguments for python.
    claude: a remote model spec (e.g. databricks:system.ai.claude-opus-5-5) added to query_types as a fifth system
    (Claude grades the re-ranker's top 20, observer_ltr_llm) and as an agent backend; None leaves it out."""
    cap = ["--per-category", str(per_category)] if per_category else []
    cl_sys, cl_llm = (["observer_ltr_llm"], [claude]) if claude else ([], [])
    return [
        ("setup", "setup check", [["scripts/check_setup.py"]]),
        ("tests", "unit tests", [["-m", "pytest", "-q", "tests"]]),
        ("labels", "answer key check", [["eval/structured_labels.py", "--check"]]),
        ("ranker", "re-ranker: topic-grouped CV on dev chooses C, Qwen3 features, feature set and candidate depth; "
                   "final fit on dev, score test",
         [["eval/train_ranker.py", "--dense", "qwen3", "--variants", "base", "context", "context_both", "context+mean",
           "--depths", "50", "100", "--test"]]),
        ("redteam", "red team (learned re-ranker)", [["eval/redteam.py"]]),
        ("retrieval", "retrieval: hand-set weights vs learned re-ranker",
         [["eval/harness.py", "--systems", "bm25", "observer_sparse", "observer_mean", "observer_ltr"],
          ["eval/harness.py", "--split", "test", "--systems", "bm25", "observer_sparse", "observer_mean", "observer_ltr"]]),
        ("silver", "earlier silver standard (reference only)",
         [["eval/silver_eval.py", "--systems", "bm25", "observer_sparse", "observer_mean", "observer_ltr"]]),
        ("query_types", "performance by query category: retrieval systems, then the agent without and with the model",
         [["eval/query_type_eval.py", "--systems", "bm25", "observer_sparse", "observer_ltr", "observer_ltr_ce", *cl_sys,
           "--llm", "none", model, *cl_llm]]),
        ("bias", "bias by sex and age", [["eval/targeted_tests.py"]]),
        ("cutoff", "result count (dynamic_k)", [["eval/dynamic_k.py"]]),
        ("embeddings", "Qwen3-Embedding vs MiniLM",
         [["eval/harness.py", "--systems", "minilm", "qwen3", "hybrid", "hybrid_qwen3", "observer", "observer_qwen3"],
          ["eval/harness.py", "--split", "test", "--systems", "minilm", "qwen3", "hybrid", "hybrid_qwen3", "observer",
           "observer_qwen3"]]),
        ("embed_sweep", "chunk sizes for Qwen3-Embedding (optional, slow)", [["eval/chunk_sweep.py", "--dense", "qwen3"]]),
        ("cross_encoder", "cross-encoder (MedCPT, Qwen3-Reranker) on top of the re-ranker: model and weight on dev, test once",
         [["eval/cross_encoder_eval.py"]]),
        ("agent", "full agent evaluation", [["eval/agent_eval.py", "--llm", "none", model, small, *cap]]),
        ("context", "snippets vs full visits", [["eval/context_eval.py", "--llm", model, *cap]]),
        ("expansion", "query expansion by the model", [["eval/expansion_eval.py", "--llm", model, *cap]]),
        ("latency", "latency with the model", [["eval/latency_cost.py", "--llm", model, "--skip-w3"]]),
        ("faithfulness", "are cited claims supported by their visits (local LLM judge)",
         [["eval/faithfulness_eval.py", "--llm", model, *cap]]),
    ]


def machine():
    """Machine and GPU description for the report (no personal details)."""
    gpu = "unknown"
    if shutil.which("nvidia-smi"):
        r = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
                           capture_output=True, text=True)
        gpu = r.stdout.strip().replace("\n", "; ") or "nvidia-smi found, no GPU listed"
    elif platform.system() == "Darwin" and platform.machine() == "arm64":
        gpu = "Apple Silicon (Ollama uses Metal)"
    return f"{platform.system()} {platform.release()}, {platform.machine()}, Python {platform.python_version()}, GPU: {gpu}"


def ollama_processor(model):
    """Warm the model up with one tiny request, then read `ollama ps` to see whether it runs on the GPU."""
    if not model.startswith("ollama:") or not shutil.which("ollama"):
        return "Ollama not found"
    name = model.split(":", 1)[1]
    try:
        subprocess.run(["ollama", "run", name, "Reply with OK."], capture_output=True, text=True, timeout=600)
        ps = subprocess.run(["ollama", "ps"], capture_output=True, text=True, timeout=30).stdout
    except (subprocess.SubprocessError, OSError) as e:
        return f"could not check ({type(e).__name__})"
    row = next((ln for ln in ps.splitlines() if ln.startswith(name)), "")
    m = re.search(r"\d+%(?:/\d+%)?\s+(?:CPU/GPU|GPU|CPU)", row)  # e.g. "100% GPU" or "30%/70% CPU/GPU"
    return m.group(0) if m else "model not loaded (check `ollama ps`)"


def data_line():
    """Which data the run used: fingerprint, visits, and whether transcripts were included."""
    sys.path.insert(0, str(ROOT))
    try:
        from core.data import fingerprint, load_visits, transcripts_on
        visits = load_visits()
        n_t = sum(1 for v in visits if v.get("has_transcript"))
        state = f"transcripts used for {n_t} visits" if transcripts_on() and n_t else "no transcripts (notes only)"
        return f"data {fingerprint()}, {len(visits)} visits, {state}"
    except Exception as e:  # noqa: BLE001 - the setup step reports the details
        return f"data could not be loaded ({type(e).__name__})"


def results_now():
    return {p.name for p in (ROOT / "results").glob("*.md")}


def git(*args):
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True)


def push(step, reports):
    """Commit this step's reports (plus the re-ranker model and answer key when they changed) and push, with retries.
    Refuses to commit if scripts/check_no_notes.py finds note text."""
    files = [f"results/{f}" for f in reports] + [f for f in ("models/ltr.json", "data/golden_category.jsonl")
                                                  if (ROOT / f).exists()]
    files += [str(p.relative_to(ROOT)) for p in (ROOT / "results").glob("*.png")]
    git("checkout", "--", "results/history.csv")
    git("add", "--", *files)
    if not git("diff", "--cached", "--quiet").returncode:
        print("   nothing new to push", flush=True)
        return
    chk = subprocess.run([PY, "scripts/check_no_notes.py"], cwd=ROOT, capture_output=True, text=True)
    if chk.returncode != 0:  # checks the staged files; unstage everything so no note text is committed
        git("reset", "-q")
        print(f"   NOT pushed: check_no_notes failed:\n{chk.stdout[-1500:]}{chk.stderr[-500:]}", flush=True)
        return
    msg = (f"Full evaluation run: {step} results\n\nCo-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>\n"
           "Claude-Session: https://claude.ai/code/session_01EqsnbqmvotqGcUZALELt7e")
    r = git("commit", "-q", "-m", msg)
    if r.returncode:
        print(f"   commit failed: {r.stderr.strip()}", flush=True)
        return
    branch = git("rev-parse", "--abbrev-ref", "HEAD").stdout.strip()
    for wait in (0, 2, 4, 8, 16):
        time.sleep(wait)
        git("pull", "--rebase", "-q", "origin", branch)
        if not git("push", "-q", "-u", "origin", branch).returncode:
            print(f"   pushed {step} to {branch}", flush=True)
            return
    print("   push failed 5 times; the commit is kept locally, run `git push` later", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="ollama:qwen2.5:7b", help="main agent model")
    p.add_argument("--small", default="ollama:qwen2.5:3b", help="smaller model to compare in the agent step")
    p.add_argument("--only", nargs="+", help="run only these steps")
    p.add_argument("--skip", nargs="+", default=[], help="skip these steps")
    p.add_argument("--per-category", type=int, help="agent, expansion, context, faithfulness: at most N dev questions "
                   "per category (5 = 40 questions, about a third of the time)")
    p.add_argument("--claude", help="remote Claude endpoint scored as a fifth system and agent in query_types, e.g. "
                   "databricks:system.ai.claude-opus-5-5. Needs OBSERVER_ALLOW_REMOTE_LLM=1 (lab/IRB approval).")
    p.add_argument("--push", action="store_true", help="after every step: check for note text, commit the new reports "
                   "and push, so a crash or closed laptop loses at most one step")
    a = p.parse_args()
    if a.claude and os.getenv("OBSERVER_ALLOW_REMOTE_LLM") != "1":
        print(f"NOTE: --claude {a.claude} skipped: OBSERVER_ALLOW_REMOTE_LLM=1 is not set (set it only with approval).")
        a.claude = None
    if a.claude:
        os.environ["OBSERVER_RERANK_LLM"] = a.claude
        os.environ.setdefault("OBSERVER_MAX_COST_USD", "25")
    plan = [s for s in steps(a.model, a.small, a.per_category, a.claude) if (s[0] in a.only if a.only else s[0] != "embed_sweep")
            and s[0] not in a.skip]
    logdir = ROOT / "logs" / "gpu_suite"
    logdir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y-%m-%d_%H%M%S")
    out = ROOT / "results" / f"{stamp}_gpu_suite.md"
    rows, start = [], time.time()
    proc = ollama_processor(a.model) if any(s[0] in ("setup", "agent", "context", "expansion", "latency") for s in plan) else "-"
    data = data_line()
    print(f"Machine: {machine()}\nOllama {a.model}: {proc}\nData: {data}")
    if "CPU" in proc and "GPU" not in proc:
        print("WARNING: Ollama is running on the CPU, not the GPU. The agent steps will be very slow. See docs/GPU_TESTING.md.")

    def write():
        lines = [f"# GPU evaluation suite, {stamp.replace('_', ' ')}\n",
                 f"Machine: {machine()}.  ",
                 f"Ollama `{a.model}` runs on: {proc}.  ",
                 f"Data: {data}.  ",
                 f"Models: main `{a.model}`, small `{a.small}`. Agent steps use the default agent settings.\n",
                 "| Step | What | Status | Minutes | Reports written |", "|---|---|---|---|---|"]
        lines += [f"| {n} | {d} | {st} | {m:.1f} | {', '.join(f'`{f}`' for f in fs) or '-'} |" for n, d, st, m, fs in rows]
        lines.append(f"\nTotal {(time.time() - start) / 60:.0f} minutes. Console output of each step: logs/gpu_suite/ "
                     "(not committed). Reports list visit IDs and metrics only.")
        out.write_text("\n".join(lines) + "\n", encoding="utf-8")

    for name, desc, commands in plan:
        print(f"\n===== {name}: {desc}", flush=True)
        before, t0, status = results_now(), time.time(), "pass"
        with open(logdir / f"{name}.log", "w", encoding="utf-8") as log:
            for cmd in commands:
                print("   python " + " ".join(cmd), flush=True)
                try:
                    r = subprocess.run([PY, *cmd], cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, text=True)
                except KeyboardInterrupt:
                    rows.append((name, desc, "stopped by hand", (time.time() - t0) / 60, sorted(results_now() - before)))
                    write()
                    print(f"\nstopped; summary so far in {out.relative_to(ROOT)}")
                    return
                if r.returncode != 0:
                    status = f"exit code {r.returncode} (see logs/gpu_suite/{name}.log)"
        made = sorted(results_now() - before - {out.name})
        rows.append((name, desc, status, (time.time() - t0) / 60, made))
        print(f"   {status}; {(time.time() - t0) / 60:.1f} min; reports: {', '.join(made) or 'none'}", flush=True)
        write()
        if a.push:
            push(name, made + [out.name])
    print(f"\nDone. Summary: {out.relative_to(ROOT)}\nNext: python scripts/check_no_notes.py, then commit "
          "(docs/GPU_TESTING.md, step 6).")


if __name__ == "__main__":
    main()
