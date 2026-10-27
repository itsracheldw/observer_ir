"""Command-line client for the Observer IR service.

    python app/cli.py "patients who denied chest pain"
    python app/cli.py "patients on insulin" --mode extractive --k 5
    python app/cli.py "f/u HTN" --search-only

Start the service first: uvicorn app.service:app --port 8000
"""
import argparse
import json
import sys
import urllib.error
import urllib.request


def post(url, payload):
    req = urllib.request.Request(url, data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=120) as resp:
        return json.loads(resp.read())


def main():
    p = argparse.ArgumentParser()
    p.add_argument("query")
    p.add_argument("--source", default="real", choices=["real"])
    p.add_argument("--mode", default="llm", choices=["llm", "extractive"])
    p.add_argument("--k", type=int, default=5)
    p.add_argument("--search-only", action="store_true", help="ranked visits only, no answer")
    p.add_argument("--url", default="http://127.0.0.1:8000")
    a = p.parse_args()

    payload = {"query": a.query, "source": a.source, "k": a.k, "mode": a.mode}
    try:
        out = post(f"{a.url}/{'search' if a.search_only else 'answer'}", payload)
    except urllib.error.URLError as e:
        sys.exit(f"Could not reach the service at {a.url} ({e.reason}). Start it with: uvicorn app.service:app --port 8000")

    print(f"system: {out['system']} | source: {out['source']} | retrieval: {out['retrieval_ms']} ms", end="")
    if not a.search_only:
        print(f" | answer: {out['mode']} {out['latency_s']} s | tokens in/out: {out['input_tokens']}/{out['output_tokens']}"
              f" | cost: ${out['cost_usd']}")
        if out["note"]:
            print(f"note: {out['note']}")
        print(f"\n{out['answer']}\n")
        c = out["checks"]
        print(f"checks: citations={c['citations']} invalid={c['invalid_citations']} abstained={c['abstained']} pii={c['pii_flags']}")
    print("\nrank  visit      date        context                                   diagnosis")
    for i, r in enumerate(out["results"], 1):
        ctx = ", ".join(f"{k}={v}" for k, v in (r["context"] or {}).items() if v) or "-"
        print(f"{i:>4}  {r['doc_id']:<10} {r['visit_date']:<11} {ctx[:40]:<41} {r['diagnosis'][:60]}")


if __name__ == "__main__":
    main()
