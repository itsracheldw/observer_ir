# Databricks notebook source
# MAGIC %md
# MAGIC # Run a study step (for workspaces without the web terminal)
# MAGIC
# MAGIC Pick a step in the **STEP** box at the top, check the paths, then **Run all**. The notebook runs the same
# MAGIC scripts as the guides' `make` commands (no `make` or terminal needed), prints its output here and saves it to `<RESULTS_ROOT>/logs/<step>.log`.
# MAGIC
# MAGIC - Attach it to a GPU cluster (Connect, top right) for `smoke`, `run1`, `run2` and `sensitivity`;
# MAGIC   any cluster for the rest.
# MAGIC - **Long runs (`run1`, `run2`, `sensitivity`): run this notebook as a Job** (Jobs & Pipelines → Create job →
# MAGIC   Task type Notebook → this notebook → the cluster → Parameters `STEP` = `run1`, plus `VOLUME`, and
# MAGIC   `RESULTS` / `MODELS` if you use those boxes), so closing the browser
# MAGIC   can't stop them. See `docs/DATABRICKS.md`, "No web terminal".
# MAGIC - The first cell installs the packages (`make setup-databricks`) into this notebook's Python; it reruns each
# MAGIC   time the notebook starts, so a restarted cluster is ready again.

# COMMAND ----------

# MAGIC %sh
# MAGIC R=$(pwd); while [ "$R" != / ] && [ ! -f "$R/Makefile" ]; do R=$(dirname "$R"); done; cd "$R"
# MAGIC if [ -f requirements-databricks.lock ]; then cp requirements-databricks.lock /tmp/req_dbx.txt;
# MAGIC else grep -v -i -E '^(torch|triton|nvidia-)' requirements.lock > /tmp/req_dbx.txt; fi
# MAGIC echo "requirements: $(wc -l < /tmp/req_dbx.txt) lines"

# COMMAND ----------

# MAGIC %pip install -q -r /tmp/req_dbx.txt

# COMMAND ----------

dbutils.library.restartPython()  # noqa: F821 - defined on Databricks

# COMMAND ----------

import os
import subprocess
import sys
import time
from pathlib import Path

STEPS = ["layout", "test", "all-fixtures", "models", "prechecks", "smoke", "run1", "run2", "preview", "merge", "appendix",
         "sensitivity", "results", "results-labeled", "check-outputs"]
dbutils.widgets.dropdown("STEP", "layout", STEPS, "1. step")                       # noqa: F821

dbutils.widgets.text("VOLUME", "", "2. your volume folder (/Volumes/<catalog>/<schema>/<volume>)")  # noqa: F821
dbutils.widgets.text("EXTRA", "", "3. extra arguments (optional)")                  # noqa: F821
dbutils.widgets.text("RESULTS", "", "4. results folder (optional; e.g. /Volumes/<catalog>/<schema>/<volume>/results)")  # noqa: F821
dbutils.widgets.text("MODELS", "", "5. models folder (optional; e.g. /Volumes/.../models_cache)")  # noqa: F821
STEP = dbutils.widgets.get("STEP").strip()                                          # noqa: F821
=======
dbutils.widgets.text(“VOLUME”, "”, “2. your volume folder (/Volumes/<catalog>/<schema>/<volume>)“)  # noqa: F821
dbutils.widgets.text(“EXTRA”, “”, “3. extra arguments (optional)“)                  # noqa: F821
dbutils.widgets.text(“RESULTS”, "", “4. results folder (optional; e.g. /Volumes/<catalog>/<schema>/<volume>/results)“)  # noqa: F821
dbutils.widgets.text(“MODELS”, "", “5. models folder (optional; e.g. /Volumes/.../models_cache)“)  # noqa: F821
STEP = dbutils.widgets.get(“STEP”).strip()                                          # noqa: F821

VOLUME = dbutils.widgets.get("VOLUME").strip().rstrip("/")                          # noqa: F821
EXTRA = dbutils.widgets.get("EXTRA").strip()                                        # noqa: F821
RESULTS = dbutils.widgets.get("RESULTS").strip().rstrip("/")                        # noqa: F821
MODELS = dbutils.widgets.get("MODELS").strip().rstrip("/")                          # noqa: F821

REPO = Path(os.getcwd()).resolve()
while REPO != REPO.parent and not (REPO / "Makefile").exists():
    REPO = REPO.parent
assert (REPO / "Makefile").exists(), "open this notebook from the repo's Git folder (databricks/run_step.py)"

env = dict(os.environ)
if VOLUME:                                       # the widget wins over the cluster's environment variables
    env.update(DATA_ROOT=f"{VOLUME}/data", RESULTS_ROOT=f"{VOLUME}/results", MODELS_CACHE=f"{VOLUME}/models_cache")
old_results, old_models = env.get("RESULTS_ROOT", ""), env.get("MODELS_CACHE", "")
if RESULTS:                                      # boxes 4 and 5 override just that one location
    env["RESULTS_ROOT"] = RESULTS
if MODELS:
    env["MODELS_CACHE"] = MODELS


def carry_over(src, dst, what):
    """Copy what earlier steps wrote in the old location (once), so they don't have to be rerun."""
    import shutil
    src, dst = Path(src), Path(dst)
    if not src.exists() or src.resolve() == dst.resolve() or (dst.exists() and any(dst.iterdir())):
        return
    print(f"carrying over {what}: {src} -> {dst}")
    shutil.copytree(src, dst, dirs_exist_ok=True)


if RESULTS and old_results:   # pre-run check results (read later by the results step) and earlier logs
    for sub in ("prechecks", "logs"):
        carry_over(Path(old_results) / sub, Path(RESULTS) / sub, f"results/{sub}")
if MODELS and old_models:     # downloaded weights and the lock they match; no second download
    carry_over(old_models, MODELS, "the downloaded models (about 1.6 GB, a few minutes)")
missing = [k for k in ("DATA_ROOT", "RESULTS_ROOT", "MODELS_CACHE") if not env.get(k)]
if missing:   # the first run only creates the boxes at the top: say what to do instead of failing
    msg = ("The boxes at the top of the notebook are ready. Fill in '2. your volume folder' (e.g. "
           "/Volumes/<catalog>/<schema>/observer; copy it from Catalog -> your volume), pick '1. step', then Run all again.")
    print(msg)
    dbutils.notebook.exit(msg)                                                      # noqa: F821
for k in ("DATA_ROOT", "RESULTS_ROOT", "MODELS_CACHE"):
    print(f"{k} = {env[k]}")
LONG = ("models", "smoke", "run1", "run2", "sensitivity", "appendix")
# results: anywhere except inside the Git folder (a Git folder holds 1 GB at most; a plain Workspace folder is fine)
res = Path(env["RESULTS_ROOT"]).resolve()
if STEP in LONG and (res == REPO or REPO in res.parents):
    raise RuntimeError(f"RESULTS_ROOT = {res} is inside the Git folder, which holds 1 GB at most: use box 4 for a "
                       f"folder outside it, e.g. a volume (/Volumes/.../results) or a Workspace folder next to the repo")
# models: anywhere except inside the Git folder (Git refuses to pull a folder holding the 1.1 GB Qwen3 weights)
mod = Path(env["MODELS_CACHE"]).resolve()
if STEP in LONG and (mod == REPO or REPO in mod.parents):
    raise RuntimeError(f"MODELS_CACHE = {mod} is inside the Git folder, which holds 1 GB at most: use box 5 for a "
                       f"folder outside it, e.g. a Workspace folder next to the repo or a volume (/Volumes/.../models_cache)")
if not Path(env["DATA_ROOT"]).parent.exists():
    raise RuntimeError(f"{Path(env['DATA_ROOT']).parent} does not exist: check the volume folder path (Catalog -> volume)")
py = sys.executable
FIX = {"OBSERVER_CONFIG_OVERRIDE": str(REPO / "tests/fixtures/config_fixture.yaml"), "OBSERVER_FAKE_MODELS": "1",
       "RESULTS_ROOT": str(Path(env["RESULTS_ROOT"]) / "fixture_check")}
PLANS = {   # the same commands as the Makefile targets, run without make
    "layout": [[py, "scripts/check_layout.py", "--copy-from-repo"]],
    "test": [[py, "-m", "pytest", "-q", "-p", "no:cacheprovider", "tests"]],
    "all-fixtures": [[py, *c] for c in (   # the fixtures are committed: nothing is written into the Git folder
        ["scripts/prechecks/run_all.py"], ["scripts/smoke_test.py"],
        ["scripts/run_models.py", "--run", "run1"], ["scripts/run_redteam.py", "--run", "run1"],
        ["scripts/run_demographic.py", "--run", "run1"], ["scripts/run_models.py", "--run", "run2"],
        ["scripts/run_redteam.py", "--run", "run2"], ["scripts/run_demographic.py", "--run", "run2"],
        ["scripts/merge_runs.py"], ["scripts/run_appendix.py"], ["scripts/run_sensitivity.py", "--bm25-grid"],
        ["scripts/make_results.py"], ["scripts/check_outputs.py"])],
    "models": [[py, "scripts/download_models.py"]],
    "prechecks": [[py, "scripts/prechecks/run_all.py"]],
    "smoke": [[py, "scripts/smoke_test.py"]],
    "run1": [[py, "scripts/run_models.py", "--run", "run1"], [py, "scripts/run_redteam.py", "--run", "run1"],
             [py, "scripts/run_demographic.py", "--run", "run1"]],
    "run2": [[py, "scripts/run_models.py", "--run", "run2"], [py, "scripts/run_redteam.py", "--run", "run2"],
             [py, "scripts/run_demographic.py", "--run", "run2"]],
    "preview": [[py, "scripts/preview_run1.py"]],
    "merge": [[py, "scripts/merge_runs.py"]],
    "appendix": [[py, "scripts/run_appendix.py"]],
    "sensitivity": [[py, "scripts/run_sensitivity.py", "--bm25-grid"]],
    "results": [[py, "scripts/make_results.py"], [py, "scripts/check_outputs.py"]],
    "results-labeled": [[py, "scripts/results_on_labeled.py"]],
    "check-outputs": [[py, "scripts/check_outputs.py"]],
}
plan = [c + (EXTRA.split() if EXTRA and i == len(PLANS[STEP]) - 1 else []) for i, c in enumerate(PLANS[STEP])]
env["PYTHONPATH"] = str(REPO / "src") + os.pathsep + env.get("PYTHONPATH", "")
# Workspace (Git folder) files can't hold Python's cache folders (__pycache__): Errno 95. Never write them.
env["PYTHONDONTWRITEBYTECODE"] = "1"
step_env = env
if STEP == "all-fixtures":   # made-up data only: drop the volume paths so nothing reads or writes the real data
    step_env = {k: v for k, v in env.items() if k not in ("DATA_ROOT", "MODELS_CACHE", "CACHE_DIR")}
    step_env.update(FIX)
log = Path(env["RESULTS_ROOT"]) / "logs" / f"{STEP}.log"
log.parent.mkdir(parents=True, exist_ok=True)
print(f"repo {REPO}\nlog: {log}\n" + "\n".join("  " + " ".join(c) for c in plan))

# COMMAND ----------

t0 = time.time()
with open(log, "a", encoding="utf-8") as fh:
    for cmd in plan:
        fh.write(f"\n===== {time.strftime('%Y-%m-%d %H:%M:%S')} {' '.join(cmd)}\n")
        print(f"\n===== {' '.join(cmd)}")
        p = subprocess.Popen(cmd, cwd=REPO, env=step_env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                             text=True, bufsize=1)
        for line in p.stdout:
            print(line, end="")
            fh.write(line)
            fh.flush()
        code = p.wait()
        if code != 0:
            raise RuntimeError(f"{STEP} failed at: {' '.join(cmd)} (exit code {code}); the end of the output says why")
print(f"\n{STEP}: done in {(time.time() - t0) / 60:.1f} min (log: {log})")
