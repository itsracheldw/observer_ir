# The team's commands (docs/RUNBOOK.md). Real data and models: make prechecks, smoke, run1/run2, merge, results.
PY ?= python3
export PYTHONPATH := $(CURDIR)/src
FIXTURE_ENV = env -u DATA_ROOT -u RESULTS_ROOT -u MODELS_CACHE -u CACHE_DIR OBSERVER_CONFIG_OVERRIDE=$(CURDIR)/tests/fixtures/config_fixture.yaml OBSERVER_FAKE_MODELS=1

PHONY_APP := app app-fixtures
.PHONY: $(PHONY_APP) demo demo-check results-labeled tuning-check layout setup setup-databricks lock-databricks lock fixtures test all-fixtures vocab models prechecks smoke run1 run2 merge appendix sensitivity results check-notes clean-fixtures

setup:
	$(PY) -m pip install -r requirements.lock

setup-databricks:  ## on a Databricks ML GPU cluster: keep the runtime's own torch/CUDA, install the rest
	if [ -f requirements-databricks.lock ]; then cp requirements-databricks.lock /tmp/req_dbx.txt; \
	else grep -v -i -E '^(torch|triton|nvidia-)' requirements.lock > /tmp/req_dbx.txt; fi
	$(PY) -m pip install -r /tmp/req_dbx.txt || (echo 'pinned versions do not fit this Python: run make lock-databricks, then make setup-databricks' && exit 1)
	$(PY) -c "import torch; print('torch', torch.__version__, '| GPU visible:', torch.cuda.is_available())"

lock-databricks:  ## pins for the cluster's Python, without torch (the runtime provides it): requirements-databricks.lock
	$(PY) -m pip install pip-tools && grep -v -E '^torch' requirements.in > /tmp/req_dbx.in && \
	$(PY) -m piptools compile --quiet -o requirements-databricks.lock /tmp/req_dbx.in

lock:  ## regenerate requirements.lock on the run machine's Python
	$(PY) -m pip install pip-tools && $(PY) -m piptools compile --quiet -o requirements.lock requirements.in

fixtures:
	$(PY) scripts/make_fixtures.py

test:
	$(PY) -m pytest -q tests

all-fixtures: fixtures clean-fixtures  ## the "ready" check: the whole pipeline on made-up data with fake models
	$(FIXTURE_ENV) $(PY) scripts/prechecks/run_all.py
	$(FIXTURE_ENV) $(PY) scripts/smoke_test.py
	$(FIXTURE_ENV) $(PY) scripts/run_models.py --run run1
	$(FIXTURE_ENV) $(PY) scripts/run_redteam.py --run run1
	$(FIXTURE_ENV) $(PY) scripts/run_demographic.py --run run1
	$(FIXTURE_ENV) $(PY) scripts/run_models.py --run run2
	$(FIXTURE_ENV) $(PY) scripts/run_redteam.py --run run2
	$(FIXTURE_ENV) $(PY) scripts/run_demographic.py --run run2
	$(FIXTURE_ENV) $(PY) scripts/merge_runs.py
	$(FIXTURE_ENV) $(PY) scripts/run_appendix.py
	$(FIXTURE_ENV) $(PY) scripts/run_sensitivity.py --bm25-grid
	$(FIXTURE_ENV) $(PY) scripts/make_results.py
	$(FIXTURE_ENV) $(PY) scripts/check_outputs.py

clean-fixtures:
	rm -rf results_fixtures

vocab:
	$(PY) scripts/update_vocab.py

models:
	$(PY) scripts/download_models.py

layout:  ## every input where the config expects it (add ARGS=--copy-from-repo on Databricks)
	$(PY) scripts/check_layout.py $(ARGS)

prechecks:
	$(PY) scripts/prechecks/run_all.py

smoke:
	$(PY) scripts/smoke_test.py

run1:  ## A10 cluster 1: S1, S3, S4, S5b, S2; then its red-team and demographic runs
	$(PY) scripts/run_models.py --run run1
	$(PY) scripts/run_redteam.py --run run1
	$(PY) scripts/run_demographic.py --run run1

run2:  ## A10 cluster 2: S5a; then its red-team and demographic runs
	$(PY) scripts/run_models.py --run run2
	$(PY) scripts/run_redteam.py --run run2
	$(PY) scripts/run_demographic.py --run run2

merge:
	$(PY) scripts/merge_runs.py

appendix:
	$(PY) scripts/run_appendix.py

sensitivity:
	$(PY) scripts/run_sensitivity.py --bm25-grid

results-labeled:  ## score only the 104 labeled visits (the study's final results; needs runs/ and the labels)
	$(PY) scripts/results_on_labeled.py

tuning-check:  ## Milestone 5: trained re-rankers (train/test and 5-fold) vs S4; needs runs/ and the labels
	$(PY) scripts/tuning_check.py

results:
	$(PY) scripts/make_results.py
	$(PY) scripts/check_outputs.py

app:  ## the researcher search app on real data (http://127.0.0.1:8000)
	$(PY) scripts/run_app.py

demo-check:  ## before a laptop demo: versions, device, input files, one test search per model
	$(PY) scripts/demo_check.py

demo:  ## the app on real data with S1, S3 and S4 loaded first (instant model switching)
	$(PY) scripts/run_app.py --warm S1,S3,S4

app-fixtures:  ## the app on the made-up fixtures with fake models (to try the page)
	$(FIXTURE_ENV) $(PY) scripts/run_app.py

check-notes:
	$(PY) scripts/check_no_notes.py
