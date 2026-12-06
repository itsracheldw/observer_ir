#!/usr/bin/env bash
# Copy what the app needs from the Databricks volume into this repo's ignored folders (never committed).
#   bash scripts/fetch_from_databricks.sh /Volumes/<catalog>/<schema>/<volume> [results folder] [models folder]
# Needs the Databricks CLI, signed in once:  databricks auth login --host https://<workspace-url>
# Only on a machine the lab or IRB has approved for the Observer data.
set -euo pipefail
VOL="${1:?usage: fetch_from_databricks.sh /Volumes/<catalog>/<schema>/<volume> [results] [models]}"
RES="${2:-$VOL/results}"
MOD="${3:-$VOL/models_cache}"
cd "$(dirname "$0")/.."
for d in Tables Transcripts dictionary; do
  echo "data/$d <- $VOL/data/$d"
  databricks fs cp -r --overwrite "dbfs:$VOL/data/$d" "data/$d"
done
echo "results/cache <- $RES/cache   (run 1's S3 passage vectors: skips the slow first load)"
databricks fs cp -r --overwrite "dbfs:$RES/cache" "results/cache" || echo "  no cache found: S3/S4 will embed once on first use"
echo "results/deck <- $RES/deck   (lets the app default to the study's recommended model)"
databricks fs cp -r --overwrite "dbfs:$RES/deck" "results/deck" || true
echo "models_cache <- $MOD   (or run: make models)"
databricks fs cp -r --overwrite "dbfs:$MOD" "models_cache" || echo "  not copied: run make models instead"
echo "done: now run  make demo-check"
