"""LLM provider abstraction, response cache and factory."""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

Message = dict[str, str]


@dataclass
class LLMResponse:
    text: str
    input_tokens: int = 0
    output_tokens: int = 0
    latency_s: float = 0.0
    cached: bool = False


class LLM(Protocol):
    name: str

    def complete(
        self, messages: list[Message], *, seed: int = 0, temperature: float = 0.0
    ) -> LLMResponse: ...


def load_dotenv(path: str | Path = ".env") -> None:
    """Minimal .env loader: KEY=VALUE lines, existing environment variables win."""
    p = Path(path)
    if not p.exists():
        return
    for line in p.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip("'\""))


class OpenAICompatibleLLM:
    """OpenAI chat completions API (or any OpenAI-compatible server via ``base_url``)."""

    def __init__(
        self,
        model: str,
        base_url: str | None = None,
        api_key_env: str = "OPENAI_API_KEY",
        max_tokens: int = 1024,
        json_mode: bool = True,
        name: str | None = None,
    ) -> None:
        from openai import OpenAI  # optional dependency

        api_key = os.environ.get(api_key_env) or ("ollama" if base_url else None)
        if api_key is None:
            raise RuntimeError(f"set {api_key_env} in the environment or .env")
        self.client = OpenAI(api_key=api_key, base_url=base_url)
        self.model = model
        self.name = name or model
        self.max_tokens = max_tokens
        self.json_mode = json_mode

    def complete(self, messages, *, seed=0, temperature=0.0) -> LLMResponse:
        t0 = time.perf_counter()
        kwargs = {"response_format": {"type": "json_object"}} if self.json_mode else {}
        r = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=temperature,
            seed=seed,
            max_tokens=self.max_tokens,
            **kwargs,
        )
        usage = r.usage
        return LLMResponse(
            text=r.choices[0].message.content or "",
            input_tokens=getattr(usage, "prompt_tokens", 0) or 0,
            output_tokens=getattr(usage, "completion_tokens", 0) or 0,
            latency_s=time.perf_counter() - t0,
        )


class OllamaLLM:
    """Local models through Ollama's native chat API: free, offline, seeded.

    The native API (unlike the OpenAI-compatible one) accepts ``num_ctx``; Ollama's default
    context window can silently truncate the planner prompt.
    """

    def __init__(
        self,
        model: str,
        base_url: str = "http://localhost:11434",
        num_ctx: int = 8192,
        max_tokens: int = 1024,
        json_mode: bool = True,
        think: bool | None = None,
        timeout_s: float = 600.0,
        name: str | None = None,
    ) -> None:
        import httpx

        self.client = httpx.Client(base_url=base_url, timeout=timeout_s)
        self.model = model
        self.name = name or model
        self.num_ctx = num_ctx
        self.max_tokens = max_tokens
        self.json_mode = json_mode
        self.think = think

    def complete(self, messages, *, seed=0, temperature=0.0) -> LLMResponse:
        t0 = time.perf_counter()
        payload: dict = {
            "model": self.model,
            "messages": messages,
            "stream": False,
            "options": {
                "seed": seed,
                "temperature": temperature,
                "num_ctx": self.num_ctx,
                "num_predict": self.max_tokens,
            },
        }
        if self.json_mode:
            payload["format"] = "json"
        if self.think is not None:
            payload["think"] = self.think
        import httpx

        for attempt in range(4):
            try:
                r = self.client.post("/api/chat", json=payload)
            except httpx.TransportError:
                if attempt == 3:
                    raise
                time.sleep(10 * (attempt + 1))
                continue
            # Some runners (e.g. MLX) reject JSON-format mode; fall back to prompt-only JSON.
            if r.status_code == 501 and "format" in payload:
                self.json_mode = False
                payload.pop("format")
                continue
            if r.status_code >= 500 and attempt < 3:
                time.sleep(10 * (attempt + 1))
                continue
            r.raise_for_status()
            break
        data = r.json()
        return LLMResponse(
            text=data["message"]["content"],
            input_tokens=data.get("prompt_eval_count", 0),
            output_tokens=data.get("eval_count", 0),
            latency_s=time.perf_counter() - t0,
        )


class AnthropicLLM:
    def __init__(
        self,
        model: str,
        api_key_env: str = "ANTHROPIC_API_KEY",
        max_tokens: int = 1024,
        name: str | None = None,
    ) -> None:
        import anthropic  # optional dependency

        api_key = os.environ.get(api_key_env)
        if api_key is None:
            raise RuntimeError(f"set {api_key_env} in the environment or .env")
        self.client = anthropic.Anthropic(api_key=api_key)
        self.model = model
        self.name = name or model
        self.max_tokens = max_tokens

    def complete(self, messages, *, seed=0, temperature=0.0) -> LLMResponse:
        # The Anthropic API has no seed parameter; the seed still keys the cache.
        t0 = time.perf_counter()
        system = "\n\n".join(m["content"] for m in messages if m["role"] == "system")
        rest = [m for m in messages if m["role"] != "system"]
        r = self.client.messages.create(
            model=self.model,
            system=system,
            messages=rest,
            max_tokens=self.max_tokens,
            temperature=temperature,
        )
        text = "".join(getattr(b, "text", "") for b in r.content)
        return LLMResponse(
            text=text,
            input_tokens=r.usage.input_tokens,
            output_tokens=r.usage.output_tokens,
            latency_s=time.perf_counter() - t0,
        )


class LLMCache:
    """SQLite cache keyed by (model, prompt hash, seed, temperature)."""

    def __init__(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self.conn = sqlite3.connect(str(path), check_same_thread=False)
        self.conn.execute(
            "CREATE TABLE IF NOT EXISTS responses (key TEXT PRIMARY KEY, model TEXT, payload TEXT)"
        )
        self.conn.commit()

    @staticmethod
    def key(model: str, messages: list[Message], seed: int, temperature: float) -> str:
        blob = json.dumps(
            {"model": model, "messages": messages, "seed": seed, "temperature": temperature},
            sort_keys=True,
        )
        return hashlib.sha256(blob.encode()).hexdigest()

    def get(self, key: str) -> LLMResponse | None:
        with self._lock:
            row = self.conn.execute("SELECT payload FROM responses WHERE key=?", (key,)).fetchone()
        if row is None:
            return None
        d = json.loads(row[0])
        return LLMResponse(d["text"], d["input_tokens"], d["output_tokens"], 0.0, cached=True)

    def put(self, key: str, model: str, resp: LLMResponse) -> None:
        payload = json.dumps(
            {"text": resp.text, "input_tokens": resp.input_tokens, "output_tokens": resp.output_tokens}
        )
        with self._lock:
            self.conn.execute(
                "INSERT OR REPLACE INTO responses VALUES (?, ?, ?)", (key, model, payload)
            )
            self.conn.commit()


class CachedLLM:
    def __init__(self, inner: LLM, cache: LLMCache) -> None:
        self.inner = inner
        self.cache = cache
        self.name = inner.name

    def complete(self, messages, *, seed=0, temperature=0.0) -> LLMResponse:
        key = LLMCache.key(self.name, messages, seed, temperature)
        hit = self.cache.get(key)
        if hit is not None:
            return hit
        resp = self.inner.complete(messages, seed=seed, temperature=temperature)
        self.cache.put(key, self.name, resp)
        return resp


def build_llm(name: str, models: dict[str, dict], cache_path: str | Path | None = None) -> LLM:
    """Create an LLM from an ``agents.yaml`` model entry."""
    if name not in models:
        raise KeyError(f"unknown model {name!r}; known: {sorted(models)}")
    cfg = dict(models[name])
    provider = cfg.pop("provider")
    cfg.pop("pricing", None)
    if provider == "mock":
        from simplex_nav.agents.mock_llm import HeuristicMockLLM

        return HeuristicMockLLM(name=name, **cfg.get("options", {}))
    load_dotenv()
    if provider == "ollama":
        llm: LLM = OllamaLLM(name=name, **cfg)
    elif provider == "openai":
        llm = OpenAICompatibleLLM(name=name, **cfg)
    elif provider == "anthropic":
        llm = AnthropicLLM(name=name, **cfg)
    else:
        raise ValueError(f"unknown provider {provider!r}")
    return CachedLLM(llm, LLMCache(cache_path)) if cache_path else llm
