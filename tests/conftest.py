"""Shared test setup: the synthetic fixtures (scripts/make_fixtures.py) with fake models, results in a temp folder.
No test reads real data."""
import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))


@pytest.fixture(scope="session")
def fx_env(tmp_path_factory):
    if not (ROOT / "tests" / "fixtures" / "data" / "queries_original.csv").exists():
        import make_fixtures
        make_fixtures.main()
    import csv
    fq = ROOT / "tests" / "fixtures" / "data" / "queries_original.csv"
    with open(fq, encoding="utf-8") as fh:
        n = sum(1 for _ in csv.reader(fh)) - 1
    if n != 20:
        pytest.exit(f"tests/fixtures/data/queries_original.csv has {n} queries; the tests need the 20-query made-up "
                    f"file. The real 215-query list belongs in data/queries_original.csv: restore the test copy from "
                    f"git (it was overwritten).", returncode=1)
    results = tmp_path_factory.mktemp("results")
    old = {k: os.environ.get(k) for k in ("OBSERVER_CONFIG_OVERRIDE", "OBSERVER_FAKE_MODELS", "RESULTS_ROOT",
                                          "DATA_ROOT", "MODELS_CACHE", "CACHE_DIR")}
    for k in ("DATA_ROOT", "MODELS_CACHE", "CACHE_DIR"):   # a cluster's volume paths must never reach the tests
        os.environ.pop(k, None)
    os.environ["OBSERVER_CONFIG_OVERRIDE"] = str(ROOT / "tests" / "fixtures" / "config_fixture.yaml")
    os.environ["OBSERVER_FAKE_MODELS"] = "1"
    os.environ["RESULTS_ROOT"] = str(results)
    yield results
    for k, v in old.items():
        if v is None:
            os.environ.pop(k, None)
        else:
            os.environ[k] = v


@pytest.fixture(scope="session")
def cfg(fx_env):
    from observer_eval.config import load_config
    return load_config()


@pytest.fixture(scope="session")
def corpus(cfg):
    from observer_eval.corpus.document_builder import CorpusBuilder
    from observer_eval.io.dictionary import load_dictionary
    from observer_eval.io.tables import load_tables
    from observer_eval.io.transcripts import load_transcripts
    tables = load_tables(cfg)
    transcripts, _ = load_transcripts(cfg)
    b = CorpusBuilder(cfg, tables, transcripts, load_dictionary(cfg))
    return b, b.build()


@pytest.fixture(scope="session")
def pipe(cfg):
    from observer_eval.runner import Pipeline
    return Pipeline(cfg, run_tag="test", log=lambda m: None)


@pytest.fixture(scope="session")
def full_run(cfg):
    """Both runs, red team, demographic, merge and results on the fixtures (fake models)."""
    from observer_eval.merge import merge
    from observer_eval.prechecks import run_all
    from observer_eval.results import run_results
    from observer_eval.runner import Pipeline
    q = lambda m: None  # noqa: E731
    run_all(cfg, log=q)
    for tag in ("run1", "run2"):
        Pipeline(cfg, tag, log=q).run_main()
        Pipeline(cfg, tag, log=q).run_redteam()
        Pipeline(cfg, tag, variant="demographic", log=q).run_variant("nodemo")
    merge(cfg)
    Pipeline(cfg, run_tag="appendix", log=q).run_variant("main", models=list(cfg.runs.appendix_models))
    return run_results(cfg, log=q)
