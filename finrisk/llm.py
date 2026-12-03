"""Small LLM client that works with OpenAI or Anthropic.

Keys and settings come from environment variables or a local .env file
(see .env.example). The .env file is git-ignored; never commit it.

    LLM_PROVIDER   openai | anthropic   (default: openai if OPENAI_API_KEY is set)
    OPENAI_API_KEY / ANTHROPIC_API_KEY
    FINRISK_MODEL  optional model override
"""
from __future__ import annotations

import os
import random
import time
from pathlib import Path

DEFAULT_MODEL = {"openai": "gpt-6-luna", "anthropic": "claude-haiku-5-5"}


def load_env(path: str | Path | None = None) -> None:
    """Read KEY=VALUE lines from .env without overriding real env vars."""
    p = Path(path) if path else Path(__file__).resolve().parents[1] / ".env"
    if not p.exists():
        return
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def provider() -> str:
    load_env()
    p = os.environ.get("LLM_PROVIDER", "").lower()
    if p:
        return p
    if os.environ.get("OPENAI_API_KEY"):
        return "openai"
    if os.environ.get("ANTHROPIC_API_KEY"):
        return "anthropic"
    raise RuntimeError("No API key found. Copy .env.example to .env and set OPENAI_API_KEY.")


class QuotaExhausted(RuntimeError):
    """Daily / billing quota used up. Retrying won't help until it resets."""


def classify(e: Exception) -> str:
    """'quota', 'fatal' or 'retry'."""
    msg = str(e).lower()
    code = getattr(e, "status_code", None)
    if code == 429:
        return "quota" if any(w in msg for w in ("per day", "insufficient_quota", "billing", "quota")) else "retry"
    if code in (400, 401, 403, 404):
        return "fatal"
    return "retry"


class LLM:
    def __init__(self, model_name: str | None = None):
        self.provider = provider()
        self.model = model_name or os.environ.get("FINRISK_MODEL") or DEFAULT_MODEL[self.provider]
        if self.provider == "openai":
            from openai import OpenAI
            self.client = OpenAI()
        elif self.provider == "anthropic":
            import anthropic
            self.client = anthropic.Anthropic()
        else:
            raise ValueError(f"unknown LLM_PROVIDER {self.provider!r}")

    def complete(self, prompt: str, max_tokens: int = 400, retries: int = 6) -> str:
        for attempt in range(retries):
            try:
                return self._call(prompt, max_tokens)
            except Exception as e:
                kind = classify(e)
                if kind == "quota":
                    raise QuotaExhausted(str(e)) from e
                if kind == "fatal" or attempt == retries - 1:
                    raise
                time.sleep(min(60.0, 2 ** attempt + random.random()))

    def _call(self, prompt: str, max_tokens: int) -> str:
        if self.provider == "openai":
            r = self.client.responses.create(model=self.model, input=prompt, max_output_tokens=max_tokens)
            return r.output_text
        r = self.client.messages.create(model=self.model, max_tokens=max_tokens,
                                        messages=[{"role": "user", "content": prompt}])
        return r.content[0].text
