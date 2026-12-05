# The team's commands (docs/RUNBOOK.md). Real data and models: make prechecks, smoke, run1/run2, merge, results.
PY ?= python3
export PYTHONPATH := $(CURDIR)/src
FIXTURE_ENV = OBSERVER_CONFIG_OVERRIDE=$(CURDIR)/tests/fixtures/config_fixture.yaml OBSERVER_FAKE_MODELS=1

PHONY_APP := app app-fixtures
.PHONY: $(PHONY_APP) layout setup lock fixtures test all-fixtures vocab models prechecks smoke run1 run2 merge appendix sensitivity results check-notes clean-fixtures

setup:
	$(PY) -m pip install -r requirements.lock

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

results:
	$(PY) scripts/make_results.py
	$(PY) scripts/check_outputs.py

app:  ## the researcher search app on real data (http://127.0.0.1:8000)
	$(PY) scripts/run_app.py

app-fixtures:  ## the app on the made-up fixtures with fake models (to try the page)
	$(FIXTURE_ENV) $(PY) scripts/run_app.py

check-notes:
	$(PY) scripts/check_no_notes.py
