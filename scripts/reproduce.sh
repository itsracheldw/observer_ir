#!/usr/bin/env bash
# Reproduce every Milestone 4 result, in order. Outputs go to results/ with a timestamp.
#
#   bash scripts/reproduce.sh                          # from the repo root (macOS / Linux / Git Bash)
#   docker compose run --rm app bash scripts/reproduce.sh
#   OBSERVER_LLM=ollama:qwen2.5:7b bash scripts/reproduce.sh   # also evaluate the agent with a local model
#
# Retrieval results are deterministic (no training, fixed seed 5980 for the dev/test split). Agent results with a
# language model use temperature 0 and a fixed seed, so they repeat on the same model build and hardware.
set -euo pipefail
cd "$(dirname "$0")/.."
PY="${PYTHON:-python}"
step() { printf '\n========== %s ==========\n' "$1"; }

step "0. setup check";            $PY scripts/check_setup.py
step "1. unit tests";             $PY -m pytest -q tests
step "1a. labels from structured fields (must match the golden set)"; $PY eval/structured_labels.py --check
step "2a. learned re-ranker (train on dev, cross-validated)"; $PY eval/train_ranker.py --test
step "2. retrieval, dev queries"; $PY eval/harness.py
step "3. retrieval, test queries (held out)"; $PY eval/harness.py --split test
step "4. ablations";              $PY eval/ablation.py
step "5. dynamic result count";   $PY eval/dynamic_k.py
step "5a. chunk size x chunk-score aggregation, reranker pool"; $PY eval/chunk_sweep.py
step "5b. query expansion: rules vs model"; $PY eval/expansion_eval.py --llm "${OBSERVER_LLM:-ollama:qwen2.5:7b}"
step "5c. performance by query category (test)"; $PY eval/query_type_eval.py
step "6. targeted tests";         $PY eval/targeted_tests.py
step "7. red team";               $PY eval/redteam.py || echo "red team reported failures: see the newest results/*_redteam.md"
step "8. agent";                  if [ -n "${OBSERVER_LLM:-}" ] && [ "${OBSERVER_LLM}" != "none" ]; then
                                    $PY eval/agent_eval.py --llm none "$OBSERVER_LLM"
                                  else
                                    $PY eval/agent_eval.py --llm none
                                  fi
step "9. latency and cost";       $PY eval/latency_cost.py
step "10. error analysis";        $PY eval/error_analysis.py
printf '\nDone. Reports are in results/ (newest files); history.csv has one row per harness run.\n'
