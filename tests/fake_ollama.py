"""A stand-in Ollama server for tests: same HTTP API (/api/tags, /api/chat), canned behaviour.

It lets the tests exercise the real OllamaLLM client (HTTP, JSON mode, token counts) without a model download.
Planning: returns a JSON plan built with the agent's own rule planner. Answering: cites the first two passages.
    python tests/fake_ollama.py 11500     # serve on port 11500
"""
import json
import re
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from core import agent as ag  # noqa: E402

MODEL = "fake:latest"


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _send(self, obj, code=200):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/api/tags":
            return self._send({"models": [{"name": MODEL}]})
        self._send({"error": "not found"}, 404)

    def do_POST(self):
        req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if self.path == "/api/show":
            return self._send({"capabilities": ["completion", "tools"], "template": "{{ .Tools }}"})
        if req.get("model") not in (MODEL, MODEL.split(":")[0]):
            return self._send({"error": f"model '{req.get('model')}' not found"}, 404)
        if req.get("tools"):  # tool-calling agent: search once (two phrasings for a known concept), then answer
            msgs = req["messages"]
            last_user = max(i for i, m in enumerate(msgs) if m["role"] == "user")
            tool_msgs = [m for m in msgs[last_user:] if m["role"] == "tool"]
            if not tool_msgs:
                q = ag.rule_plan(msgs[last_user]["content"], {"query": "", "filters": ag._empty_filters()})["query"] or "insulin"
                calls = [{"function": {"name": "search_visits", "arguments": {"query": q}}}]
                return self._send({"message": {"role": "assistant", "content": "", "tool_calls": calls},
                                   "done": True, "prompt_eval_count": 120, "eval_count": 15})
            ids = re.findall(r"^\[(V\d+)\]", tool_msgs[-1]["content"], re.M)[:2]
            text = "\n".join(f"- [{d}] The passage mentions the concept." for d in ids) or ag.generate.ABSTAIN
            return self._send({"message": {"role": "assistant", "content": text}, "done": True,
                               "prompt_eval_count": 300, "eval_count": 25})
        last = req["messages"][-1]["content"]
        if req.get("format") == "json":
            m = re.search(r"Current search: (.*)\nMessage: (.*)", last, re.S)
            cur = json.loads(m.group(1)) if m.group(1) != "none" else {"query": "", "filters": ag._empty_filters()}
            text = json.dumps(ag.rule_plan(m.group(2), cur))
        else:
            ids = re.findall(r"^\[(V\d+)\]", last, re.M)[:2]
            text = "\n".join(f"- [{d}] The passage mentions the concept." for d in ids) or ag.generate.ABSTAIN
        self._send({"message": {"role": "assistant", "content": text},
                    "prompt_eval_count": sum(len(m["content"]) // 4 for m in req["messages"]), "eval_count": len(text) // 4})


def serve(port):
    srv = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv


if __name__ == "__main__":
    serve(int(sys.argv[1]) if len(sys.argv) > 1 else 11500)
    threading.Event().wait()
