"""
A thin abstraction over "call an LLM with a system prompt and a user prompt,
get text back." Both the matcher agent and the grounding verifier depend on
this interface, not on any specific provider -- which is what makes swapping
Claude for a local open-weight model a one-line change instead of a rewrite.

Two implementations:
- AnthropicLLMClient  -- Claude via the Anthropic API (needs ANTHROPIC_API_KEY)
- OllamaLLMClient     -- any open-weight model running locally via Ollama
                         (https://ollama.com), free, no API key, no network
                         call leaving your machine

Why this matters for the project's story: the matcher/verifier logic itself
(prompts, validation, citation-integrity checks) is completely unchanged by
which backend answers the prompt. That separation is good architecture on
its own merits, and it's also what lets you honestly say "I benchmarked
Claude against a local open model on this task" later if you want that
comparison.
"""

from __future__ import annotations

import json
import os
from abc import ABC, abstractmethod


class LLMClient(ABC):
    """Common interface every backend must implement."""

    @abstractmethod
    def complete(self, system_prompt: str, user_prompt: str) -> str:
        """Send a system+user prompt, return the raw text response."""
        raise NotImplementedError


class AnthropicLLMClient(LLMClient):
    def __init__(self, model: str = "claude-sonnet-4-5", api_key: str | None = None):
        from anthropic import Anthropic  # imported lazily so Ollama-only users don't need this package

        self.model = model
        self._client = Anthropic(api_key=api_key or os.environ.get("ANTHROPIC_API_KEY"))

    def complete(self, system_prompt: str, user_prompt: str) -> str:
        response = self._client.messages.create(
            model=self.model,
            max_tokens=2000,
            system=system_prompt,
            messages=[{"role": "user", "content": user_prompt}],
        )
        return response.content[0].text


class OllamaLLMClient(LLMClient):
    """
    Talks to a local Ollama server (default: http://localhost:11434).

    Setup, on your own machine (not this sandbox -- Ollama needs to run as
    a local background service):
        1. Install Ollama: https://ollama.com/download
        2. Pull a model:   ollama pull llama3.1:8b   (or mistral, qwen2.5, etc.)
        3. Ollama runs a local server automatically after install --
           no separate "start server" step needed on most platforms.

    Recommended starting models for this task (small enough to run on a
    laptop, strong enough to follow structured-output instructions
    reasonably well):
        - llama3.1:8b       -- good general instruction-following
        - qwen2.5:7b        -- often stronger at structured JSON specifically
        - mistral:7b        -- fast, decent baseline

    Deliberately NOT using Ollama's format="json" grammar-constrained
    decoding here. It guarantees syntactically valid JSON, but empirically
    (tested against llama3:latest on this project) it also made the model
    stop generating after a single JSON object when the task called for a
    multi-item array -- a single object already satisfies "valid JSON," so
    the grammar let the model exit early instead of continuing to the full
    list. Without the constraint, the model reliably produces the complete
    array, at the cost of sometimes wrapping it in a text preamble (e.g.
    "Here are the results:") -- handled by extracting the first balanced
    [...] or {...} substring in `extract_json` below rather than assuming
    the whole response is JSON.
    """

    def __init__(
        self,
        model: str = "llama3.1:8b",
        base_url: str = "http://localhost:11434",
        timeout: float = 600.0,
    ):
        # timeout defaults to 600s, not the more typical 30-60s -- CPU-only
        # Ollama inference on a laptop can take several minutes for a
        # single call with a real prompt (see README benchmark notes).
        # Override via OLLAMA_TIMEOUT if get_default_client() is in use.
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def complete(self, system_prompt: str, user_prompt: str) -> str:
        import httpx

        payload = {
            "model": self.model,
            "system": system_prompt,
            "prompt": user_prompt,
            "stream": False,
            "options": {"temperature": 0.1},  # low temperature: we want consistent structured output, not creativity
        }

        try:
            resp = httpx.post(f"{self.base_url}/api/generate", json=payload, timeout=self.timeout)
            resp.raise_for_status()
        except httpx.ConnectError as e:
            raise RuntimeError(
                f"Could not reach Ollama at {self.base_url}. Is Ollama running? "
                f"(Install: https://ollama.com/download, then `ollama pull {self.model}`)"
            ) from e

        return json.loads(resp.text)["response"]


def extract_json(raw_text: str) -> dict | list:
    """
    Parse a JSON value out of raw model output that may not be pure JSON --
    markdown code fences, or a text preamble/postamble around the actual
    payload (e.g. "Here are the results:\\n\\n[...]"), both of which small
    local models produce more often than Claude does.

    Strategy: strip code fences if present, then find the first '[' or '{'
    and its matching closing bracket by bracket-depth counting (not just
    the last occurrence of the closing char, which would be wrong if the
    model appends trailing commentary containing its own brackets).
    """
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.split("```")[1]
        if cleaned.startswith("json"):
            cleaned = cleaned[4:]
        cleaned = cleaned.strip()

    start = None
    for i, ch in enumerate(cleaned):
        if ch in "[{":
            start = i
            break
    if start is None:
        raise ValueError(f"No JSON array or object found in model output: {raw_text[:500]}")

    open_ch = cleaned[start]
    close_ch = "]" if open_ch == "[" else "}"
    depth = 0
    end = None
    for i in range(start, len(cleaned)):
        if cleaned[i] == open_ch:
            depth += 1
        elif cleaned[i] == close_ch:
            depth -= 1
            if depth == 0:
                end = i
                break
    if end is None:
        raise ValueError(f"Unbalanced JSON brackets in model output: {raw_text[:500]}")

    return json.loads(cleaned[start : end + 1])


def get_default_client() -> LLMClient:
    """
    Picks a backend based on environment:
    - If TRIAL_MATCHER_BACKEND=ollama is set, use Ollama.
    - Otherwise default to Anthropic (requires ANTHROPIC_API_KEY).

    This lets run_demo.py and tests stay backend-agnostic; just set the
    env var to switch, no code changes needed.
    """
    backend = os.environ.get("TRIAL_MATCHER_BACKEND", "anthropic").lower()
    if backend == "ollama":
        model = os.environ.get("OLLAMA_MODEL", "llama3.1:8b")
        base_url = os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434")
        timeout = float(os.environ.get("OLLAMA_TIMEOUT", "600"))
        return OllamaLLMClient(model=model, base_url=base_url, timeout=timeout)
    return AnthropicLLMClient()
