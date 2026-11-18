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

EXPECTED_FINGERPRINT = "bc3b04e89390"   # data/Tables used for the Milestone 4 results
EXPECTED_VISITS = 94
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
        from core.data import fingerprint, load_visits, read_table, transcript_files, transcripts_on
        visits = load_visits()
        fp, n = fingerprint(), len(visits)
        files, odd = transcript_files(tables)
        used = transcripts_on() and bool(files)
        note = " (includes the transcripts, so it differs from the notes-only results)" if used else ""
        line("OK" if fp == EXPECTED_FINGERPRINT else "DIFFERS", "data fingerprint",
             f"{fp} (reported notes-only results: {EXPECTED_FINGERPRINT}){note}")
        line("OK" if n == EXPECTED_VISITS else "DIFFERS", "visits loaded", f"{n} (reported results: {EXPECTED_VISITS})")
        if not files and not odd:
            line("OPTIONAL", "transcripts", "none in data/Tables/transcripts/ (add <visit number>.xlsx files to use them)")
        elif not transcripts_on():
            line("OK", "transcripts", f"{len(files)} files found but OBSERVER_TRANSCRIPTS=off, so they are not used")
        else:
            known = {r["id"] for r in read_table(tables, "visit_occurrence")}
            matched = sorted((v for v in files if v in known), key=int)
            unmatched = sorted((v for v in files if v not in known), key=int)
            with_text = sum(1 for v in visits if v.get("has_transcript"))
            line("OK" if not unmatched else "DIFFERS", "transcripts",
                 f"{len(files)} files, {len(matched)} match a visit in visit_occurrence, {with_text} added to visits")
            if unmatched:
                line("DIFFERS", "transcript files with no matching visit (skipped)",
                     ", ".join(files[v].name for v in unmatched[:15]) + (" ..." if len(unmatched) > 15 else ""))
        if odd:
            line("DIFFERS", "transcript files not named <visit number>.xlsx (skipped)", ", ".join(odd[:10]))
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
