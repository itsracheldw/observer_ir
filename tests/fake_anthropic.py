"""A stand-in for the Anthropic Messages API, for tests: same endpoints, canned behaviour, no key or cost.

    GET  /v1/models/<id>   200 for known models, 404 otherwise; 401 for a bad key
    POST /v1/messages      plans: a JSON plan in a ```json fence (as real models sometimes do); answers: cites the
                           first two passages. FAIL_NEXT[0] > 0 makes the next requests return 529 (overloaded).
"""
import json
import re
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from core import agent as ag  # noqa: E402

KEY = "test-key"
MODELS = {"claude-haiku-4-5-20251001"}
FAIL_NEXT = [0]
SEEN = []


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

    def _auth(self):
        if self.headers.get("x-api-key") != KEY or not self.headers.get("anthropic-version"):
            self._send({"type": "error", "error": {"type": "authentication_error"}}, 401)
            return False
        return True

    def do_GET(self):
        if not self._auth():
            return
        model = self.path.rsplit("/", 1)[-1]
        self._send({"id": model, "type": "model"} if model in MODELS else {"type": "error"}, 200 if model in MODELS else 404)

    def do_POST(self):
        if not self._auth():
            return
        req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        SEEN.append(req)
        if FAIL_NEXT[0] > 0:
            FAIL_NEXT[0] -= 1
            return self._send({"type": "error", "error": {"type": "overloaded_error"}}, 529)
        roles = [m["role"] for m in req["messages"]]
        assert roles[0] == "user" and all(a != b for a, b in zip(roles, roles[1:])), roles
        last = req["messages"][-1]["content"]
        m = re.search(r"Current search: (.*)\nMessage: (.*)", last, re.S)
        if m:
            cur = json.loads(m.group(1)) if m.group(1) != "none" else {"query": "", "filters": ag._empty_filters()}
            text = "```json\n" + json.dumps(ag.rule_plan(m.group(2), cur)) + "\n```"
        else:
            ids = re.findall(r"^\[(V\d+)\]", last, re.M)[:2]
            text = "\n".join(f"- [{d}] The passage mentions the concept." for d in ids) or ag.generate.ABSTAIN
        tin = sum(len(x["content"]) for x in req["messages"]) // 4 + len(req.get("system", "")) // 4
        self._send({"content": [{"type": "text", "text": text}], "usage": {"input_tokens": tin, "output_tokens": len(text) // 4}})


def serve(port):
    srv = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv
