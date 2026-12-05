# Databricks notebook source
# MAGIC %md
# MAGIC # Search app on the real data (no terminal needed)
# MAGIC
# MAGIC 1. Attach to a **classic** cluster (Connect, top right): a GPU cluster is best (S3 and S5b answer in under a
# MAGIC    second); a CPU cluster works but S5b takes longer. Serverless compute can't serve a web page.
# MAGIC 2. Fill in the boxes at the top (the same paths as `run_step.py`), then **Run all**.
# MAGIC 3. The last cell prints a link: open it in a new tab. The app runs until you stop the last cell (■) or the
# MAGIC    cluster stops.
# MAGIC
# MAGIC The app shows record text: open it only yourself, inside the workspace, and keep record text out of
# MAGIC screenshots and recordings.

# COMMAND ----------

# MAGIC %sh
# MAGIC R=$(pwd); while [ "$R" != / ] && [ ! -f "$R/Makefile" ]; do R=$(dirname "$R"); done; cd "$R"
# MAGIC if [ -f requirements-databricks.lock ]; then cp requirements-databricks.lock /tmp/req_dbx.txt;
# MAGIC else grep -v -i -E '^(torch|triton|nvidia-)' requirements.lock > /tmp/req_dbx.txt; fi

# COMMAND ----------

# MAGIC %pip install -q -r /tmp/req_dbx.txt

# COMMAND ----------

dbutils.library.restartPython()  # noqa: F821 - defined on Databricks

# COMMAND ----------

import os
import sys
from pathlib import Path

dbutils.widgets.text("VOLUME", "", "1. data folder parent (the box-2 value in run_step)")      # noqa: F821
dbutils.widgets.text("RESULTS", "", "2. results folder (box 4 in run_step)")                 # noqa: F821
dbutils.widgets.text("MODELS", "", "3. models folder (box 5 in run_step)")                    # noqa: F821
dbutils.widgets.text("PORT", "8000", "4. port")                                               # noqa: F821
VOLUME = dbutils.widgets.get("VOLUME").strip().rstrip("/")                                    # noqa: F821
RESULTS = dbutils.widgets.get("RESULTS").strip().rstrip("/")                                  # noqa: F821
MODELS = dbutils.widgets.get("MODELS").strip().rstrip("/")                                    # noqa: F821
PORT = int(dbutils.widgets.get("PORT").strip() or 8000)                                       # noqa: F821
if not VOLUME:
    dbutils.notebook.exit("Fill in the boxes at the top, then Run all again.")              # noqa: F821

REPO = Path(os.getcwd()).resolve()
while REPO != REPO.parent and not (REPO / "Makefile").exists():
    REPO = REPO.parent
os.environ["DATA_ROOT"] = f"{VOLUME}/data"
os.environ["RESULTS_ROOT"] = RESULTS or f"{VOLUME}/results"
os.environ["MODELS_CACHE"] = MODELS or f"{VOLUME}/models_cache"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
sys.dont_write_bytecode = True
sys.path.insert(0, str(REPO / "src"))
for k in ("DATA_ROOT", "RESULTS_ROOT", "MODELS_CACHE"):
    print(f"{k} = {os.environ[k]}")

# COMMAND ----------

# Load the corpus and models once (a few minutes: passages, then S3's passage vectors from the run's cache).
from observer_eval.app.engine import Engine
from observer_eval.app.server import create_app
from observer_eval.config import load_config

cfg = load_config(overrides={"app": {"allowed_hosts": ["*"]}})   # the driver proxy forwards under its own host name
engine = Engine(cfg)
app = create_app(cfg, engine)
print(engine.health())

# COMMAND ----------

# Serve the app and print its link. Stop this cell (the ■ button) to stop the app.
import uvicorn

ctx = dbutils.notebook.entry_point.getDbutils().notebook().getContext()                     # noqa: F821
host = spark.conf.get("spark.databricks.workspaceUrl")                                       # noqa: F821
cluster = ctx.clusterId().get()
org = ctx.workspaceId().get() if hasattr(ctx, "workspaceId") else spark.conf.get(            # noqa: F821
    "spark.databricks.clusterUsageTags.orgId")
print(f"Open the app: https://{host}/driver-proxy/o/{org}/{cluster}/{PORT}/")
uvicorn.run(app, host="0.0.0.0", port=PORT, log_level="warning")
