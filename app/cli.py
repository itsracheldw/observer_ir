"""Command-line client for the Observer IR service.

    python app/cli.py chat                                   # conversation (follow-ups, "show me more", "reset")
    python app/cli.py "patients on insulin"                  # one-shot extractive answer
    python app/cli.py "former smokers" --search-only --k 3   # ranked visits only

Start the service first: uvicorn app.service:app --port 8000
"""
import argparse
import json
import sys
import urllib.error
import urllib.request


def call(url, payload=None, method="POST"):
    data = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(url, data=data, method=method, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=300) as resp:
        return json.loads(resp.read())


def show_results(results):
    print("\nrank  visit      date        sex age  context                         diagnosis")
    for i, r in enumerate(results, 1):
        ctx = ", ".join(f"{k}={v}" for k, v in (r["context"] or {}).items() if v) or "-"
        print(f"{i:>4}  {r['doc_id']:<10} {r['visit_date']:<11} {r.get('sex', ''):<3} {str(r.get('age', '')):<4} "
              f"{ctx[:30]:<31} {r['diagnosis'][:50]}")


def chat(url):
    health = call(f"{url}/health", method="GET")
    model = health["llm"] if health["llm_status"] == "ok" else f"none ({health['llm_status']})"
    print(f"Observer IR chat · {health['visits']['real']} visits · retrieval {health['system']} · model {model}")
    print("Type a question. Follow-ups: \"only women\", \"those over 60\", \"show me more\". \"reset\" starts over, "
          "\"quit\" exits.\n")
    session = None
    while True:
        try:
            msg = input("you> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not msg:
            continue
        if msg.lower() in ("quit", "exit"):
            break
        if msg.lower() == "reset":
            if session:
                call(f"{url}/chat/{session}", method="DELETE")
            session = None
            print("(new conversation)\n")
            continue
        out = call(f"{url}/chat", {"message": msg, **({"session_id": session} if session else {})})
        session = out["session_id"]
        print(f"\n[{out['action']}] {out['reply']}")
        if out.get("searches"):
            print("searches run: " + " · ".join(s["query"] + (f" {s['filters']}" if s["filters"] else "") for s in out["searches"]))
        for n in out["notes"]:
            print(f"note: {n}")
        t = out["timings"]
        print(f"({out['llm']} · {t['total_ms']} ms" + (f" · fallback: {out['fallback']}" if out["fallback"] else "") + ")")
        if out["results"]:
            show_results(out["results"])
        print()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("query", help='a question, or "chat" for a conversation')
    p.add_argument("--source", default="real", choices=["real"])
    p.add_argument("--k", type=int, default=5)
    p.add_argument("--search-only", action="store_true", help="ranked visits only, no answer")
    p.add_argument("--url", default="http://127.0.0.1:8000")
    a = p.parse_args()
    try:
        if a.query == "chat":
            return chat(a.url)
        out = call(f"{a.url}/{'search' if a.search_only else 'answer'}", {"query": a.query, "source": a.source, "k": a.k})
    except urllib.error.URLError as e:
        sys.exit(f"Could not reach the service at {a.url} ({e.reason}). Start it with: uvicorn app.service:app --port 8000")
    print(f"system: {out['system']} | source: {out['source']} | retrieval: {out['retrieval_ms']} ms", end="")
    if not a.search_only:
        print(f" | answer: {out['latency_s']} s")
        if out.get("note"):
            print(f"note: {out['note']}")
        print(f"\n{out['answer']}\n")
        c = out["checks"]
        print(f"checks: citations={c['citations']} invalid={c['invalid_citations']} abstained={c['abstained']} pii={c['pii_flags']}")
    show_results(out["results"])


if __name__ == "__main__":
    main()
