"""Reproducibility check: is everything in place to run the system and reproduce the reported results?

    python scripts/check_setup.py

Prints a checklist with OK / MISSING / OPTIONAL for: Python version, core packages, the Observer tables and their
fingerprint (compare with the one in the README), the golden set, optional local models, and the Ollama model.
Exit code 1 if anything required is missing.
"""
import importlib
import os
import platform
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

EXPECTED_FINGERPRINT = "bc3b04e89390"   # the notes tables (data/Tables/*.csv) used for the reported results
EXPECTED_VISITS = 104                   # 94 with notes + 10 with only a transcript: the full set (final run, 3 Dec)
EARLIER_VISITS = 101                    # earlier runs accidentally loaded 3 fewer; both counts pass this check
TABLES = ["visit_occurrence", "note", "condition_occurrence", "drug_exposure", "person", "measurement"]
required_ok = True


def line(status, what, detail=""):
    global required_ok
    if status == "MISSING":
        required_ok = False
    print(f"  [{status:^8}] {what}" + (f" - {detail}" if detail else ""))


def main():
    print(f"Observer IR setup check ({platform.system()} {platform.machine()}, Python {platform.python_version()})")
    line("OK" if sys.version_info >= (3, 10) else "MISSING", "Python 3.10 or newer", platform.python_version())
    for mod in ["rank_bm25", "sklearn", "numpy", "fastapi", "uvicorn", "pydantic", "httpx", "pytest", "langchain",
                "langgraph", "langchain_ollama"]:
        try:
            m = importlib.import_module(mod)
            line("OK", f"package {mod}", getattr(m, "__version__", ""))
        except ImportError:
            line("MISSING", f"package {mod}", "pip install -r requirements.txt")
    tables = ROOT / "data" / "Tables"
    missing = [t for t in TABLES if not (tables / f"{t}.csv").exists()]
    if missing:
        line("MISSING", "Observer tables in data/Tables", f"missing {', '.join(missing)} (copy the Box export here)")
    else:
        from core.data import (DataError, content_fingerprint, fingerprint, load_visits, read_table, transcript_files,
                               transcripts_fingerprint, transcripts_on)
        notes_fp = fingerprint(transcripts=False)
        line("OK" if notes_fp == EXPECTED_FINGERPRINT else "DIFFERS", "notes tables fingerprint",
             f"{notes_fp} (reported results: {EXPECTED_FINGERPRINT})")
        files, odd = transcript_files(tables)
        if not transcripts_on():
            line("DIFFERS", "transcripts", "OBSERVER_TRANSCRIPTS=off: notes only, for the comparison table; the system "
                 "runs with transcripts (clear it: set OBSERVER_TRANSCRIPTS=)")
        elif not files:
            line("MISSING", "transcripts in data/Tables/transcripts/", "copy the <visit number>.xlsx files from Box there")
        else:
            known = {r["id"] for r in read_table(tables, "visit_occurrence")}
            unmatched = sorted((v for v in files if v not in known), key=int)
            line("OK" if not unmatched else "DIFFERS", "transcripts",
                 f"{len(files)} files, {len(files) - len(unmatched)} match a visit in visit_occurrence")
            if unmatched:
                line("DIFFERS", "transcript files with no matching visit (skipped)",
                     ", ".join(files[v].name for v in unmatched[:15]) + (" ..." if len(unmatched) > 15 else ""))
        if odd:
            line("DIFFERS", "transcript files not named <visit number>.xlsx (skipped)", ", ".join(odd[:10]))
        visits = []
        try:
            visits = load_visits()
            n = len(visits)
            note = {EXPECTED_VISITS: "full set; earlier runs used 101, so visit counts in the reports go up by 3",
                    EARLIER_VISITS: "earlier subset; the final run should use all 104"}.get(n, f"expected {EXPECTED_VISITS}")
            line("OK" if n in (EXPECTED_VISITS, EARLIER_VISITS) else "DIFFERS", "visits loaded", f"{n} ({note})")
        except DataError as e:
            line("MISSING", "visits", str(e))
        full_fp = fingerprint()
        line("OK", "data fingerprint used by every run", f"{full_fp} (notes + transcripts; reports record it)")
        if files:
            line("OK", "transcripts fingerprint", f"{transcripts_fingerprint(tables)} ({len(files)} files; compare with "
                 f"another machine to see whether the transcripts are identical)")
        known_tables = {f"{t}.csv" for t in TABLES} | {"procedure_occurrence.csv"}
        extra = sorted(p.name for p in tables.glob("*.csv") if p.name not in known_tables and not p.name.startswith("."))
        if extra:
            line("DIFFERS", "extra CSV files in data/Tables (they change the fingerprint; move them out)",
                 ", ".join(extra[:10]))
        content_fp = content_fingerprint(visits) if visits else "-"
        line("OK", "records fingerprint", f"{content_fp} (what the system searches; ignores line endings and unused "
             "files, so it can match another machine even when the file fingerprints differ)")
        model = ROOT / "models" / "ltr.json"
        if not model.exists():
            line("MISSING", "learned re-ranker models/ltr.json", "python eval/train_ranker.py --test")
        else:
            import json
            spec = json.loads(model.read_text(encoding="utf-8"))
            ok = spec.get("data") == full_fp or (spec.get("content") and spec["content"] == content_fp)
            line("OK" if ok or not transcripts_on() else "MISSING", "learned re-ranker matches the data",
                 f"trained on data {spec.get('data')}, records {spec.get('content', 'not recorded')}" +
                 ("" if ok else f"; here: data {full_fp}, records {content_fp}. Pull the retrained model, or "
                                "python eval/train_ranker.py --test"))
    line("OK" if (ROOT / "data" / "golden_set.jsonl").exists() else "MISSING", "golden set data/golden_set.jsonl")
    try:
        importlib.import_module("sentence_transformers")
        line("OK", "sentence-transformers (MiniLM, bge, e5, cross-encoder systems)")
    except ImportError:
        line("OPTIONAL", "sentence-transformers not installed", "dense/cross-encoder systems are skipped; pip install -r requirements-dense.txt")
    from core.llm import LLMUnavailable, make_llm
    spec = os.getenv("OBSERVER_LLM", "ollama:qwen2.5:7b")
    try:
        make_llm(spec).check()
        line("OK", f"language model {spec}")
        if spec.startswith("ollama:"):
            from core.lc_agent import supports_tools
            if supports_tools(spec):
                line("OK", f"{spec} supports tool calling: the LangChain tool agent will be used")
            else:
                line("OPTIONAL", f"{spec} has no tool calling", "the rule agent will be used; try qwen2.5:7b or llama3.1:8b")
    except LLMUnavailable as e:
        line("OPTIONAL", f"language model {spec} not reachable", f"{e} - the agent falls back to rules + extractive answers")
    print("\nAll required items present." if required_ok else "\nSomething required is missing (see above).")
    return 0 if required_ok else 1


if __name__ == "__main__":
    sys.exit(main())
