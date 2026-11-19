"""Provider-agnostic LLM backend for glossary extraction and translation.

The translator is not fixed yet, so the pipeline only talks to `Backend.generate_json`.
Pick a backend with env `TRANSLATOR_BACKEND` (default `openrouter`):

  * `openrouter` — any OpenRouter model (default Gemini 3.8 Flash); needs OPENROUTER_API_KEY.
    The same request body is reused by batch mode (data_prep/batch.py) at half price.
  * `gemini` — Google Gemini via `google-genai`; needs GEMINI_API_KEY and GEMINI_MODEL.

To add a provider: subclass `Backend`, implement `generate_json`, register it in `BACKENDS`.
`generate_json` must return a validated instance of `schema` or raise `BackendError`.
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass
from functools import lru_cache

from pydantic import BaseModel, ValidationError

from .config import (GEMINI_MODEL, GEMINI_PRICE_IN, GEMINI_PRICE_OUT, OPENROUTER_BASE_URL,
                     OPENROUTER_MODEL, OPENROUTER_REASONING)

DEFAULT_BACKEND = "openrouter"


class BackendError(RuntimeError):
    """The model answered, but not with valid JSON for the schema (e.g. truncated output).
    Carries the usage of the failed call so it still counts toward the cost cap."""

    def __init__(self, msg: str, usage: "Usage"):
        super().__init__(msg)
        self.usage = usage


@dataclass
class Usage:
    tokens_in: int = 0
    tokens_out: int = 0
    usd: float = 0.0

    def __iadd__(self, other: "Usage") -> "Usage":
        self.tokens_in += other.tokens_in
        self.tokens_out += other.tokens_out
        self.usd += other.usd
        return self


class Backend:
    name = "base"
    model = ""

    def generate_json(self, system: str, prompt: str, schema: type[BaseModel]) -> tuple[BaseModel, Usage]:
        raise NotImplementedError


class GeminiBackend(Backend):
    name = "gemini"
    max_output_tokens = 65_536  # one author = ~180 strings; the default limit can truncate the JSON

    def __init__(self) -> None:
        from google import genai

        if not os.getenv("GEMINI_API_KEY"):
            raise SystemExit("GEMINI_API_KEY is not set (see .env.example)")
        if not GEMINI_MODEL:
            raise SystemExit("GEMINI_MODEL is not set (see .env.example)")
        if not (GEMINI_PRICE_IN and GEMINI_PRICE_OUT):
            print("warning: GEMINI_PRICE_IN/OUT not set, costs will show as $0 and --max-usd won't stop")
        self.client = genai.Client()
        self.model = GEMINI_MODEL

    def generate_json(self, system, prompt, schema):
        from google.genai import types

        cfg = types.GenerateContentConfig(
            system_instruction=system,
            temperature=0.0,
            max_output_tokens=self.max_output_tokens,
            response_mime_type="application/json",
            response_schema=schema,
        )
        for attempt in range(5):
            try:
                resp = self.client.models.generate_content(model=self.model, contents=prompt, config=cfg)
                break
            except Exception as e:  # rate limits / transient 5xx
                if attempt == 4:
                    raise
                wait = 2 ** attempt * 5
                print(f"  gemini error ({type(e).__name__}: {e}); retry in {wait}s")
                time.sleep(wait)

        meta = resp.usage_metadata
        tin = (meta.prompt_token_count or 0) if meta else 0
        tout = ((meta.candidates_token_count or 0) + (getattr(meta, "thoughts_token_count", 0) or 0)) if meta else 0
        usage = Usage(tin, tout, tin / 1e6 * GEMINI_PRICE_IN + tout / 1e6 * GEMINI_PRICE_OUT)

        finish = resp.candidates[0].finish_reason if resp.candidates else None
        if not resp.text:
            raise BackendError(f"empty response (finish_reason={finish})", usage)
        try:
            return schema.model_validate_json(resp.text), usage
        except ValidationError as e:
            raise BackendError(f"invalid JSON (finish_reason={finish}): {str(e)[:300]}", usage) from e


# ---------------------------------------------------------------- OpenRouter

def strict_schema(schema: type[BaseModel]) -> dict:
    """Pydantic JSON schema in the form strict structured outputs accept: $refs inlined, every
    property required, no extra properties, no defaults/titles."""
    root = schema.model_json_schema()
    defs = root.pop("$defs", {})

    def fix(node):
        if isinstance(node, dict):
            if "$ref" in node:
                return fix(defs[node["$ref"].split("/")[-1]])
            node = {k: fix(v) for k, v in node.items() if k not in ("default", "title")}
            if node.get("type") == "object" and "properties" in node:
                node["required"] = list(node["properties"])
                node["additionalProperties"] = False
            return node
        if isinstance(node, list):
            return [fix(x) for x in node]
        return node

    return fix(root)


def openrouter_headers() -> dict:
    key = os.getenv("OPENROUTER_API_KEY")
    if not key:
        raise SystemExit("OPENROUTER_API_KEY is not set (see .env.example)")
    return {"Authorization": f"Bearer {key}", "X-Title": "tofu-uk"}


@lru_cache(maxsize=None)
def model_prices(model: str) -> tuple[float, float]:
    """USD per token (input, output) from the public model list; (0, 0) if the model is unknown."""
    import httpx

    for m in httpx.get(f"{OPENROUTER_BASE_URL}/models", timeout=60).json().get("data", []):
        if m["id"] == model:
            return float(m["pricing"]["prompt"]), float(m["pricing"]["completion"])
    return 0.0, 0.0


def chat_body(model: str, system: str, prompt: str, schema: type[BaseModel], max_tokens: int) -> dict:
    """Chat-completions request body, shared by sync calls and batch requests."""
    return {
        "model": model,
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": prompt}],
        "response_format": {"type": "json_schema", "json_schema": {
            "name": schema.__name__, "strict": True, "schema": strict_schema(schema)}},
        # temperature stays at the provider default: Gemini 3 models degrade (loop) at temperature 0
        "reasoning": {"effort": OPENROUTER_REASONING},
        "max_tokens": max_tokens,
    }


def parse_chat(body: dict, schema: type[BaseModel], model: str) -> tuple[BaseModel, Usage]:
    """Validate a chat-completions response body (sync or batch) against `schema`."""
    u = body.get("usage") or {}
    tin, tout = u.get("prompt_tokens") or 0, u.get("completion_tokens") or 0  # completion includes reasoning
    usd = u.get("cost")
    if usd is None:
        pin, pout = model_prices(model)
        usd = tin * pin + tout * pout
    usage = Usage(tin, tout, float(usd))
    if body.get("error"):
        raise BackendError(f"provider error: {str(body['error'])[:300]}", usage)
    choices = body.get("choices") or [{}]
    finish = choices[0].get("finish_reason")
    text = ((choices[0].get("message") or {}).get("content") or "").strip()
    if text.startswith("```"):  # tolerate a fenced answer
        text = text.strip("`").removeprefix("json").strip()
    if not text:
        raise BackendError(f"empty response (finish_reason={finish})", usage)
    try:
        return schema.model_validate_json(text), usage
    except ValidationError as e:
        raise BackendError(f"invalid JSON (finish_reason={finish}): {str(e)[:300]}", usage) from e


class OpenRouterBackend(Backend):
    name = "openrouter"
    max_tokens = 32_000  # one author is ~4-8k output tokens; the rest is headroom for reasoning
    RETRY = {408, 429, 500, 502, 503, 504}

    def __init__(self) -> None:
        import httpx

        self.model = OPENROUTER_MODEL
        self.http = httpx.Client(base_url=OPENROUTER_BASE_URL, headers=openrouter_headers(), timeout=900)

    def generate_json(self, system, prompt, schema):
        import httpx

        body = chat_body(self.model, system, prompt, schema, self.max_tokens)
        for attempt in range(5):
            wait = 2 ** attempt * 5
            try:
                r = self.http.post("/chat/completions", json=body)
            except httpx.TransportError as e:
                if attempt == 4:
                    raise
                print(f"  openrouter error ({type(e).__name__}); retry in {wait}s")
                time.sleep(wait)
                continue
            if r.status_code in self.RETRY and attempt < 4:
                print(f"  openrouter HTTP {r.status_code}; retry in {wait}s")
                time.sleep(wait)
                continue
            if r.status_code == 402:
                raise SystemExit("OpenRouter: out of credit or key limit reached (HTTP 402)")
            if r.status_code >= 400:
                raise BackendError(f"HTTP {r.status_code}: {r.text[:300]}", Usage())
            break
        try:
            data = r.json()
        except json.JSONDecodeError as e:
            raise BackendError(f"non-JSON reply: {r.text[:200]}", Usage()) from e
        return parse_chat(data, schema, self.model)


BACKENDS: dict[str, type[Backend]] = {"openrouter": OpenRouterBackend, "gemini": GeminiBackend}


def backend_name(arg: str | None = None) -> str:
    return arg or os.getenv("TRANSLATOR_BACKEND") or DEFAULT_BACKEND


def get_backend(name: str | None = None) -> Backend:
    name = backend_name(name)
    if name not in BACKENDS:
        raise SystemExit(f"unknown backend {name!r}; choose from {sorted(BACKENDS)}")
    return BACKENDS[name]()
