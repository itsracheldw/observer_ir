# Running the study on Databricks (Rachel's workspace)

Everything here runs in the Databricks workspace Rachel gave you access to. **The Databricks Git folder is connected to
`itsrachelwu/observer_ir`, branch `main`**: that is the copy every cluster runs. Changes made on `trishar01/observer_ir`
(`eval-masterplan`) reach Databricks only once they are merged into `itsrachelwu/observer_ir` `main` and pulled in the Git folder. Your laptop is only needed to edit
code, check labels and fill in the deck. Commands are run from the repo folder in a cluster's **web terminal**
(cluster page → Apps → Web Terminal) unless the step says otherwise. **No web terminal in your workspace?** Use the
runner notebook instead: see "No web terminal" below; every `make` command has a STEP in it.

## 0. Finding your way around Databricks

Databricks renames menu items now and then; if a label below differs slightly, look for the nearest match. Your
workspace opens in a browser at the URL Rachel gave you (something like `https://<name>.cloud.databricks.com` or
`https://adb-<number>.azuredatabricks.net`).

### The left sidebar (always visible)

| Sidebar item | What it is | What you use it for here |
|---|---|---|
| **Workspace** | A file browser for notebooks and Git folders | Find the repo's Git folder and the labeling notebook |
| **Recents** | Things you opened lately | Get back to the notebook or cluster quickly |
| **Catalog** | Data browser (Unity Catalog): catalogs → schemas → tables and **volumes** | Upload the data files and download results |
| **Compute** | The machines (clusters) | Start the two GPU clusters and open their terminals |
| **Jobs & Pipelines** (or **Workflows**) | Scheduled runs | Not needed |
| **Serving** | Model endpoints | Where `system.ai.claude-opus-5-5` lives (labeling only) |

Your own settings are under your **initials or avatar, top right → Settings**.

### Workspace: where the code lives

- **Workspace → Users → your email** is your home folder. Rachel's Git folder may live in her home folder or in a
  shared folder: ask her for its path, e.g. `/Workspace/Users/rachel@…/observer_ir`.
- A **Git folder** has a small branch badge next to its name (e.g. `main`). Click the badge (or the folder's
  **⋮ → Git…**) to open the Git dialog. **Pull** brings in the latest commits from `itsrachelwu/observer_ir`.
  **Commit & Push** sends edits back, but you won't need it.
- Inside it are the same folders as on GitHub: `labeling/`, `scripts/`, `src/`, `docs/`, `config/`, `data/`.
  Clicking `labeling/llm_labeler.py` opens it as a notebook.
- The same folder is visible from a cluster's terminal at `/Workspace/Users/<owner email>/observer_ir`. That is
  the path you `cd` into before running `make` commands.

### Catalog: where the data lives (volumes)

- **Catalog → (catalog name) → (schema name) → Volumes → (volume name)**. Rachel will tell you which; her
  study volume might be named something like `observer`.
- Inside a volume you see folders and files. Buttons at the top right: **Upload to this volume** (drag files or
  folders in), **Create directory**, and, on a selected file, **Download**.
- Each volume has a path shown at the top, like `/Volumes/<catalog>/<schema>/<volume>/`. That path is what goes
  into the cluster settings (`DATA_ROOT`, `RESULTS_ROOT`, `MODELS_CACHE`) and into the notebook widgets.
- Your layout inside it (step 2): `data/Tables/`, `data/Transcripts/`, `data/dictionary/`, `data/labels/`,
  `results/`, `models_cache/`. Create the folders with **Create directory**, then upload into each.
- **Permissions** tab on the volume: who can read and write. You need both on your folder.

### Compute: the clusters

- **Compute → All-purpose compute** lists the clusters. A green dot means running; grey means stopped.
- **Create compute** (top right) opens the form. The settings that matter:
  - **Policy:** pick the GPU policy Rachel gives you, or leave it unrestricted if allowed.
  - **Single node:** tick it.
  - **Databricks runtime:** choose one with **ML** and **GPU** in its name, e.g. `16.4 LTS ML (GPU)`.
  - **Node type:** the A10 (AWS `g5.2xlarge`, Azure `Standard_NV36ads_A10_v5`).
  - **Terminate after … minutes of inactivity:** 30.
  - **Advanced options → Spark → Environment variables:** paste the three lines from step 3, one per line,
    `NAME=value`.
- Click a cluster's name to open it. Its page has tabs: **Configuration** (the form above; **Edit** to change
  it), **Notebooks**, **Libraries**, **Event log**, **Spark UI**, **Driver logs**, **Metrics** and **Apps**.
- **Start** / **Restart** / **Terminate** buttons are at the top of the cluster page. Terminate stops billing;
  the files on the volume stay.

### The web terminal: where you type the `make` commands

- Open a running cluster → **Apps** tab → **Web Terminal** → **Launch**. A black terminal opens in a new browser
  tab, running on the cluster.
- If there's no Web Terminal button, an admin has to turn it on (Settings → Advanced → Web terminal). Ask Rachel.
  Fallback: in a notebook attached to the cluster, start a cell with `%sh` and put the command after it
  (e.g. `%sh cd /Workspace/Users/<owner>/observer_ir && make layout`). Long runs are safer in the web terminal.
- Closing the browser tab doesn't stop a command started with `nohup … &` (step 6). Plain commands stop.

### Notebooks: running the labeling notebook

- Open `labeling/llm_labeler.py` from the Git folder. Top right is a **Connect** (or compute) dropdown: pick a
  running cluster. Labeling needs no GPU, so a small CPU cluster is fine.
- The **widgets** (the boxes for the paths) appear in a bar across the top once the first cells run. Fill them
  in, then click **Run all** (top of the notebook).
- Each cell's output appears under it. To rerun one cell, hover over it and click its **▶** button.

### Serving: the labeling endpoint

- **Serving** lists the model endpoints. `system.ai.claude-opus-5-5` should be listed with a green "Ready"
  status. Its **Permissions** decide who can query it. The model runs don't use it at all.

### Getting files out (results for the deck)

- **Catalog → your volume → results → deck** → select `deck_inputs.md` → **Download**. Do the same for the PNG and
  SVG files in `results/figures/`. These hold numbers and IDs only.
- Never download `data/` to your laptop: it holds the records, which stay on approved storage. `results/runs/` and
  `results/cache/` are large working files (visit IDs and scores) that the deck doesn't need; leave them on the volume.

## No web terminal? Use the runner notebook (`databricks/run_step.py`)

If a cluster's **Apps** tab has no Web Terminal (an admin setting), run every step from the notebook
`databricks/run_step.py` in the Git folder instead. It runs exactly the same scripts as the `make` commands
below, shows their output, and saves it to `<your volume>/results/logs/<step>.log`. No `make` or terminal needed.

**Each time you run a step:**

1. Workspace → the Git folder → `databricks` → `run_step.py`. It opens as a notebook.
2. **Connect** (top right) → pick the cluster: a GPU cluster for `smoke`, `run1`, `run2`, `sensitivity` and
   `models`; any cluster for the rest.
3. In the boxes along the top: **STEP** = the step; **VOLUME** = your volume folder, e.g.
   `/Volumes/<catalog>/<schema>/observer` (leave it empty if the cluster already has `DATA_ROOT` etc. set).
4. **Run all**. The first two cells install the packages (a minute or two; this replaces `make setup-databricks`).
   The last cell runs the step. It ends with "done" or with an error that names the failing command.

**Steps, in order (STEP box value → what it replaces):**

| STEP | Replaces | Cluster | Time |
|---|---|---|---|
| `test` | `make test` | any | 1 min |
| `all-fixtures` | `make all-fixtures` (made-up data only; writes to `results/fixture_check/`) | any | 2-4 min |
| `layout` | `make layout ARGS=--copy-from-repo` (must end READY) | any | 1 min |
| `models` | `make models` (route A, step 4) | any with internet | 5-10 min |
| `prechecks` | `make prechecks` | any | 2-5 min |
| `smoke` | `make smoke` | GPU | 10-15 min |
| `run1` | `make run1` | GPU cluster 1, **as a Job** | 3-5 h |
| `run2` | `make run2` | GPU cluster 2, **as a Job**, at the same time | 5-11 h |
| `merge` | `make merge` | any | 1 min |
| `appendix` | `make appendix` (optional) | GPU | under 1 h |
| `sensitivity` | `make sensitivity` (optional) | GPU, as a Job | 2-4 h |
| `results` | `make results` | any | 5-15 min |

**Long steps (`run1`, `run2`, `sensitivity`) run as Jobs,** so closing the browser or losing your connection
can't stop them:

1. **Jobs & Pipelines** (left sidebar) → **Create job**.
2. Task name `run1`; **Type** Notebook; **Source** Workspace (or Git provider: `itsrachelwu/observer_ir`, branch
   or tag `eval-protocol-v1`); **Path** `databricks/run_step.py`.
3. **Compute**: the GPU cluster for that run (`observer-run1`).
4. **Parameters** → Add: `STEP` = `run1`, `VOLUME` = your volume folder.
5. **Create**, then **Run now**. Watch it under the job's **Runs** tab; click a run to see the notebook output.
   The log is also on the volume at `results/logs/run1.log`.
6. Do the same for `run2` on `observer-run2`, started at the same time.

If a run stops partway, click **Run now** again: finished queries come from the cache on the volume.

Freezing the code (the tag `eval-protocol-v1`, step 5) without a terminal: create the tag on GitHub (the repo
→ Releases → Draft a new release → tag `eval-protocol-v1` on `main` → Publish). Then point the Git folder at it:
click its branch badge → the branch menu → choose the tag (or set the Job's source to the tag, as above).

The search app (`make app`) needs a terminal to serve its page; without one, use it on your laptop with the
made-up data (`make app-fixtures`), or ask Rachel whether her workspace allows Databricks Apps.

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
make prechecks               # counts only; labels must show 215 rows (the 200 scored queries plus INF05a–c) x 104 visits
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
