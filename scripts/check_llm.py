"""Check that a model backend works with this app, WITHOUT sending any visit data: a plain reply, a tool call (the
search agent needs it) and a JSON plan (the research planner needs it).

    python scripts/check_llm.py ollama:qwen2.5:7b
    python scripts/check_llm.py databricks:<serving endpoint name>      # needs DATABRICKS_HOST and DATABRICKS_TOKEN
    python scripts/check_llm.py claude:haiku                            # needs ANTHROPIC_API_KEY

The three prompts are fixed made-up text (no records), so this is safe to run before the lab approves sending
records to a remote model. Running the app on real data with a remote model still needs OBSERVER_ALLOW_REMOTE_LLM=1.
"""
import json
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from core.lc_agent import make_chat_model  # noqa: E402


def text_of(out):
    return out.content if isinstance(out.content, str) else "".join(
        b.get("text", "") for b in out.content if isinstance(b, dict))


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    spec = sys.argv[1]
    model, name, local, price = make_chat_model(spec, max_output=300, timeout=120)
    print(f"{name}: {'local' if local else 'REMOTE'} model; price per million tokens in/out {price}")
    ok = True

    t = time.time()
    try:
        out = model.invoke("Reply with the single word OK.")
        print(f"[1] plain reply  OK  ({time.time() - t:.1f} s): {text_of(out)[:60]!r}")
    except Exception as e:  # noqa: BLE001
        sys.exit(f"[1] plain reply  FAILED: {type(e).__name__}: {str(e)[:300]}\n"
                 "    Check the endpoint name, DATABRICKS_HOST (https://<workspace>...) and the token.")

    from langchain_core.tools import tool

    @tool
    def search_visits(query: str) -> str:
        """Search clinic visits for a concept."""
        return "[V1] made-up result"
    t = time.time()
    try:
        out = model.bind_tools([search_visits]).invoke("Find visits about hypertension. Use the search_visits tool.")
        calls = getattr(out, "tool_calls", []) or []
        good = any(c.get("name") == "search_visits" for c in calls)
        ok &= good
        print(f"[2] tool call    {'OK' if good else 'NO TOOL CALL'}  ({time.time() - t:.1f} s): {calls[:1]}")
        if not good:
            print("    Without tool calling the app uses the rule agent for searches (research planning still works).")
    except Exception as e:  # noqa: BLE001
        ok = False
        print(f"[2] tool call    FAILED: {type(e).__name__}: {str(e)[:200]}")

    t = time.time()
    try:
        out = model.invoke('Reply with ONE JSON object and nothing else: {"intent": "list", "groups": '
                           '[{"name": "A", "concept": "hypertension", "terms": [<3 synonyms>]}]}')
        raw = json.loads(re.search(r"\{.*\}", text_of(out), re.S).group(0))
        good = raw.get("intent") == "list" and isinstance(raw.get("groups"), list)
        ok &= good
        print(f"[3] JSON plan    {'OK' if good else 'UNEXPECTED'}  ({time.time() - t:.1f} s): {json.dumps(raw)[:120]}")
    except Exception as e:  # noqa: BLE001
        ok = False
        print(f"[3] JSON plan    FAILED: {type(e).__name__}: {str(e)[:200]}")

    print("\nAll checks passed." if ok else "\nSome checks failed: see above.")
    if not local:
        print("Remote model: the app refuses it on real data unless OBSERVER_ALLOW_REMOTE_LLM=1 (lab / IRB approval).")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
