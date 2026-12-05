# Running the study on Databricks (Rachel's workspace)

Everything here runs in the Databricks workspace Rachel gave you access to. **The Databricks Git folder is connected to
`itsrachelwu/observer_ir`, branch `main`**: that is the copy every cluster runs. Changes made on `trishar01/observer_ir`
(`eval-masterplan`) reach Databricks only once they are merged into `itsrachelwu/observer_ir` `main` and pulled in the Git folder. Your laptop is only needed to edit
code, check labels and fill in the deck. Commands are run from the repo folder in a cluster's **web terminal**
(cluster page → Apps → Web Terminal) unless the step says otherwise.

## 1. What to ask Rachel for (once)

Being added to the workspace isn't enough on its own. Ask her to confirm each of these:

| Access | Why | Where she sets it |
|---|---|---|
| Workspace user (you can log in at the workspace URL) | Everything else | Settings → Identity and access → Users |
| **Can Restart** (or **Can Manage**) on two single-node GPU clusters, or permission to create them from a GPU policy | The two parallel runs | Compute → cluster → Permissions |
| `USE CATALOG`, `USE SCHEMA`, `READ VOLUME`, `WRITE VOLUME` on the study's volume | Data in, results out | Catalog → volume → Permissions |
| **Can Query** on the endpoint `system.ai.claude-opus-5-5` | The labeling notebook (already done if you ran it) | Serving → endpoint → Permissions |
| Your GitHub account linked in Databricks with access to `itsrachelwu/observer_ir` | The repo as a Git folder | You: Settings → Linked accounts → GitHub |

Agree with her on **one folder of the volume that is yours**, e.g. `/Volumes/<catalog>/<schema>/observer/`,
so your runs never touch her files. Everything below lives under that folder.

## 2. The repo and the volume

1. **Git folder:** Workspace → your user folder → Create → Git folder → `https://github.com/itsrachelwu/observer_ir`,
   branch `main` (or open the Git folder Rachel already connected). Its path looks like `/Workspace/Users/<you>/observer_ir`.
2. **Upload the data** to the volume (Catalog → the volume → Upload to this volume), or from your Mac with the
   Databricks CLI (`databricks auth login --host <workspace URL>` once, then `databricks fs cp -r <local>
   dbfs:/Volumes/...`):

   ```
   /Volumes/<catalog>/<schema>/observer/
     data/Tables/                 one CSV per table (from approved storage)
     data/Transcripts/            104 transcripts
     data/dictionary/             observer_data_dic_tables_and_cols.xlsx
     data/labels/                 query_visit_labels.csv, llm_label_usage.json, and the two _repeat files
     results/                     empty; the runs write here
     models_cache/                only for route B in step 4
   ```

   The query, red-team and vocabulary files are copied in by `make layout` in step 3; don't upload them by hand.

## 3. Two clusters

Create (or ask Rachel for) two identical clusters, named e.g. `observer-run1` and `observer-run2`:

| Setting | Value |
|---|---|
| Policy / mode | Single node |
| Runtime | Latest **ML LTS GPU** runtime |
| Node | **One NVIDIA A10**: AWS `g5.2xlarge`; Azure `Standard_NV36ads_A10_v5`. For an A100, see the estimate in `docs/RUNBOOK.md` |
| Auto-termination | 30 minutes |
| Environment variables (Advanced → Spark) | `DATA_ROOT=/Volumes/<catalog>/<schema>/observer/data` · `RESULTS_ROOT=/Volumes/<catalog>/<schema>/observer/results` · `MODELS_CACHE=/Volumes/<catalog>/<schema>/observer/models_cache` |

Then, on **each** cluster, in the web terminal:

```bash
cd /Workspace/Users/<you>/observer_ir && git checkout main && git pull
make setup-databricks        # installs the pinned packages but keeps the runtime's own torch and CUDA
make layout ARGS=--copy-from-repo   # copies queries, red-team and vocabulary files to the volume; must end READY
```

`make setup-databricks` ends with `GPU visible: True`. If it says `False`, the cluster isn't a GPU runtime; fix
that first. If the install fails on the cluster's Python, run `make lock-databricks`, then `make setup-databricks`.
Packages installed in the web terminal are lost when a cluster restarts: run `make setup-databricks` again after
each start (or ask Rachel to add it as a cluster init script).

## 4. Model weights (pick one route)

The versions are pinned in `config/models_lock.json` (committed). Either route gets exactly those versions.

- **Route A, the cluster downloads them (simplest):** in the web terminal, `make models`. It needs the cluster to
  reach `huggingface.co` and its download hosts. It stores the weights under `MODELS_CACHE` on the volume, so the
  second cluster and later runs reuse them. Check with `python scripts/download_models.py --check`.
- **Route B, no internet on the cluster:** on your Mac, `make models` (about 1.6 GB into `models_cache/`), then
  `databricks fs cp -r models_cache dbfs:/Volumes/<catalog>/<schema>/observer/models_cache`. Add
  `HF_HUB_OFFLINE=1` to both clusters' environment variables.

## 5. Checks, smoke test, tag

On one cluster:

```bash
make prechecks               # counts only; labels must show 215 queries x 104 visits
make smoke                   # one query through S5a and S5b on the GPU; projects the GPU hours; exit 2 = over budget
```

Once the checks are recorded, tag `itsrachelwu/observer_ir` `main` (from a clone of it: `git tag eval-protocol-v1 && git push origin
eval-protocol-v1`, or ask Rachel to). Tag the same commit both clusters will run. On
both clusters: `git fetch --tags && git checkout eval-protocol-v1`.

## 6. The two runs, in parallel

| Cluster `observer-run1` | Cluster `observer-run2` |
|---|---|
| `nohup make run1 > $RESULTS_ROOT/run1.log 2>&1 &` | `nohup make run2 > $RESULTS_ROOT/run2.log 2>&1 &` |
| `tail -f $RESULTS_ROOT/run1.log` | `tail -f $RESULTS_ROOT/run2.log` |

`nohup` keeps a run going if the browser tab closes. If a cluster stops, start it, run `make setup-databricks`,
check out the tag and run the same command again: finished queries come from the cache on the volume.

## 7. Merge and results

When both `results/runs/run1/run1_done.json` and `run2/run2_done.json` exist, on either cluster:

```bash
make merge && make appendix && make results
```

Download `results/` from the volume (except `runs/` and `cache/`) to your Mac, run `make check-notes`, and commit.
Every deck and report number is in `results/deck/deck_inputs.md`.

## 8. The search app on Databricks

The app shows record text, so run it only inside the workspace: on a cluster's web terminal, `make app` serves on
port 8000 of the driver. Open it through the cluster's **Apps → driver proxy** link (or ask Rachel how her
workspace exposes driver ports). Don't publish it anywhere outside the workspace.

## Etiquette in a shared workspace

- Use your own volume folder and your own clusters; never stop or edit Rachel's.
- Clusters bill to the workspace owner: keep auto-termination on and stop a cluster when its run is done.
- Nothing from the volume goes to your laptop except `results/` (IDs and numbers) and the label files.
