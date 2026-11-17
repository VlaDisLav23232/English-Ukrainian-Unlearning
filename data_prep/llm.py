"""Provider-agnostic LLM backend for glossary extraction and translation.

The translator is not fixed yet, so the pipeline only talks to `Backend.generate_json`.
Pick a backend with env `TRANSLATOR_BACKEND` (default `gemini`):

  * `gemini` — Google Gemini via `google-genai`; needs GEMINI_API_KEY and GEMINI_MODEL.

To add a provider: subclass `Backend`, implement `generate_json`, register it in `BACKENDS`.
`generate_json` must return a validated instance of `schema` or raise `BackendError`.
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass

from pydantic import BaseModel, ValidationError

from .config import GEMINI_MODEL, GEMINI_PRICE_IN, GEMINI_PRICE_OUT

DEFAULT_BACKEND = "gemini"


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


BACKENDS: dict[str, type[Backend]] = {"gemini": GeminiBackend}


def backend_name(arg: str | None = None) -> str:
    return arg or os.getenv("TRANSLATOR_BACKEND") or DEFAULT_BACKEND


def get_backend(name: str | None = None) -> Backend:
    name = backend_name(name)
    if name not in BACKENDS:
        raise SystemExit(f"unknown backend {name!r}; choose from {sorted(BACKENDS)}")
    return BACKENDS[name]()
