"""Language-model backends for the conversational agent. All of them run on this machine.

Pick one with OBSERVER_LLM (or the agent's `llm` argument):
    ollama:qwen2.5:7b      default. Any model pulled into a local Ollama server (https://ollama.com); also
                           ollama:gemma2:9b, ollama:qwen2.5:3b (smaller laptops), ollama:llama3.1:8b ...
    claude:haiku           Claude Haiku 4.5 through the Anthropic API (paid; needs ANTHROPIC_API_KEY). Any Claude model
                           ID works too: claude:claude-haiku-4-5-20251001, claude:claude-sonnet-5 ...
    none                   no language model: the agent plans follow-ups with rules and answers extractively

The Claude backend is REMOTE (local = False): the agent sends nothing to it unless OBSERVER_ALLOW_REMOTE_LLM=1 is set,
which the IRB and data-use plan reserve for after lab approval. When it is on, each chat turn sends the question, the
last 6 chat messages and up to 5 passages of about 120 words. Spending is capped by OBSERVER_MAX_COST_USD (default
$5 per process); once reached, the agent falls back to rules and extractive answers.

    llm.chat(messages, json_mode=False, max_tokens=400) -> {"text", "input_tokens", "output_tokens", "latency_s"}
"""
import json
import os
import re
import time
import urllib.error
import urllib.request

DEFAULT = "ollama:qwen2.5:7b"
# USD per million tokens (input, output), list prices from the Anthropic pricing page (checked Nov 2026).
CLAUDE_PRICES = {"haiku-4-5": (1.0, 5.0), "sonnet-5": (2.0, 10.0), "sonnet-4": (3.0, 15.0)}
CLAUDE_ALIASES = {"haiku": "claude-haiku-4-5-20251001", "sonnet": "claude-sonnet-5"}


class LLMUnavailable(RuntimeError):
    """The backend can't be reached or the model isn't installed."""


class OllamaLLM:
    local = True

    def __init__(self, model, host=None, timeout=120):
        self.model = model
        self.host = (host or os.getenv("OLLAMA_HOST", "http://127.0.0.1:11434")).rstrip("/")
        if not self.host.startswith("http"):
            self.host = "http://" + self.host
        self.timeout = timeout
        self.name = f"ollama:{model}"

    def _post(self, path, payload, timeout):
        req = urllib.request.Request(self.host + path, data=json.dumps(payload).encode(),
                                     headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read())
        except urllib.error.HTTPError as e:
            raise LLMUnavailable(f"Ollama answered HTTP {e.code} for {self.model}: {e.read()[:200]!r}. "
                                 f"Is the model pulled? Run: ollama pull {self.model}") from e
        except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
            raise LLMUnavailable(f"Can't reach Ollama at {self.host} ({e}). Start it with: ollama serve") from e

    def check(self):
        """Raise LLMUnavailable unless the server is up and the model is pulled."""
        req = urllib.request.Request(self.host + "/api/tags")
        try:
            with urllib.request.urlopen(req, timeout=5) as resp:
                names = {m["name"] for m in json.loads(resp.read()).get("models", [])}
        except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
            raise LLMUnavailable(f"Can't reach Ollama at {self.host} ({e}). Start it with: ollama serve") from e
        if self.model not in names and f"{self.model}:latest" not in names:
            raise LLMUnavailable(f"Model {self.model} is not pulled. Run: ollama pull {self.model}")

    def chat(self, messages, json_mode=False, max_tokens=400):
        payload = {"model": self.model, "messages": messages, "stream": False,
                   "options": {"temperature": 0, "num_predict": max_tokens, "num_ctx": 8192, "seed": 5980}}
        if json_mode:
            payload["format"] = "json"
        start = time.perf_counter()
        out = self._post("/api/chat", payload, self.timeout)
        return {"text": out.get("message", {}).get("content", ""), "input_tokens": out.get("prompt_eval_count", 0),
                "output_tokens": out.get("eval_count", 0), "latency_s": round(time.perf_counter() - start, 3)}


class AnthropicLLM:
    """Claude through the Anthropic Messages API, over plain HTTPS (no SDK needed)."""
    local = False

    def __init__(self, model, key=None, base=None, timeout=120, budget=None):
        self.model = CLAUDE_ALIASES.get(model, model)
        self.key = key or os.getenv("ANTHROPIC_API_KEY", "")
        self.base = (base or os.getenv("ANTHROPIC_BASE_URL", "https://api.anthropic.com")).rstrip("/")
        self.timeout = timeout
        self.budget = float(budget if budget is not None else os.getenv("OBSERVER_MAX_COST_USD", "5"))
        self.spent = 0.0
        self.name = f"claude:{self.model}"
        self.price = next((p for k, p in CLAUDE_PRICES.items() if k in self.model), (1.0, 5.0))

    def _request(self, method, path, payload=None, timeout=None):
        req = urllib.request.Request(self.base + path, method=method,
                                     data=json.dumps(payload).encode() if payload is not None else None,
                                     headers={"x-api-key": self.key, "anthropic-version": "2023-06-01",
                                              "content-type": "application/json"})
        for attempt in range(3):
            try:
                with urllib.request.urlopen(req, timeout=timeout or self.timeout) as resp:
                    return json.loads(resp.read())
            except urllib.error.HTTPError as e:
                body = e.read()[:300].decode("utf-8", "replace")
                if e.code in (429, 500, 502, 503, 529) and attempt < 2:
                    time.sleep(2 ** attempt * 2)  # rate limit or overload: back off and retry
                    continue
                if e.code in (401, 403):
                    raise LLMUnavailable(f"Anthropic API refused the key (HTTP {e.code}). Check ANTHROPIC_API_KEY.") from e
                if e.code == 404:
                    raise LLMUnavailable(f"Anthropic API has no model {self.model!r} (HTTP 404).") from e
                raise LLMUnavailable(f"Anthropic API error HTTP {e.code}: {body}") from e
            except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
                if attempt < 2:
                    time.sleep(2)
                    continue
                raise LLMUnavailable(f"Can't reach the Anthropic API ({e}).") from e

    def check(self):
        if not self.key:
            raise LLMUnavailable("ANTHROPIC_API_KEY is not set")
        self._request("GET", f"/v1/models/{self.model}", timeout=15)  # free call: validates the key and model

    def cost(self, input_tokens, output_tokens):
        return input_tokens / 1e6 * self.price[0] + output_tokens / 1e6 * self.price[1]

    def chat(self, messages, json_mode=False, max_tokens=400):
        if self.spent >= self.budget:
            raise LLMUnavailable(f"spending cap reached (${self.spent:.2f} of ${self.budget:.2f}; raise OBSERVER_MAX_COST_USD)")
        system = "\n\n".join(m["content"] for m in messages if m["role"] == "system")
        if json_mode:
            system += "\n\nReply with the JSON object only: no code fences, no text before or after it."
        turns = []
        for m in messages:
            if m["role"] == "system":
                continue
            if turns and turns[-1]["role"] == m["role"]:  # the API wants alternating roles
                turns[-1]["content"] += "\n\n" + m["content"]
            else:
                turns.append({"role": m["role"], "content": m["content"]})
        if not turns or turns[0]["role"] != "user":
            turns.insert(0, {"role": "user", "content": "(conversation start)"})
        start = time.perf_counter()
        out = self._request("POST", "/v1/messages", {"model": self.model, "max_tokens": max_tokens, "temperature": 0,
                                                     "system": system, "messages": turns})
        text = "".join(b.get("text", "") for b in out.get("content", []) if b.get("type") == "text")
        usage = out.get("usage", {})
        tin, tout = usage.get("input_tokens", 0), usage.get("output_tokens", 0)
        self.spent += self.cost(tin, tout)
        return {"text": text, "input_tokens": tin, "output_tokens": tout,
                "latency_s": round(time.perf_counter() - start, 3)}


def extract_json(text):
    """The JSON object in a model reply, tolerating code fences or a sentence around it."""
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip())
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        start, end = text.find("{"), text.rfind("}")
        if start == -1 or end <= start:
            raise
        return json.loads(text[start:end + 1])


class NoLLM:
    """Placeholder: the agent sees llm.name == "none" and uses its rule planner and extractive answers."""
    local = True
    name = "none"

    def check(self):
        pass

    def chat(self, messages, json_mode=False, max_tokens=400):
        raise LLMUnavailable("no language model configured")


class ScriptedLLM:
    """Test double: returns pre-written replies in order. Used by the agent tests and red-team to check what the
    agent does when a model returns bad JSON, invalid citations or identifiers, without needing a real model."""
    local = True

    def __init__(self, replies, name="scripted"):
        self.replies, self.name, self.calls = list(replies), name, []

    def check(self):
        pass

    def chat(self, messages, json_mode=False, max_tokens=400):
        self.calls.append({"messages": messages, "json_mode": json_mode})
        text = self.replies.pop(0) if self.replies else ""
        if callable(text):
            text = text(messages)
        return {"text": text, "input_tokens": sum(len(m["content"]) // 4 for m in messages),
                "output_tokens": len(text) // 4, "latency_s": 0.0}


def make_llm(spec=None):
    spec = (spec or os.getenv("OBSERVER_LLM", DEFAULT)).strip()
    if spec in ("", "none", "off"):
        return NoLLM()
    if spec.startswith("ollama:"):
        return OllamaLLM(spec.split(":", 1)[1])
    if spec.startswith(("claude:", "anthropic:")):
        return AnthropicLLM(spec.split(":", 1)[1])
    raise ValueError(f"unknown LLM backend {spec!r}; use ollama:<model>, claude:<model> or none")
