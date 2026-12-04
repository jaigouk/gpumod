"""OpenAI-compatible / llama-server protocol helpers (gpumod-hs69.21).

Neutral home for wire-format helpers shared by the coding runner
(``gpumod.benchmarks.coding.llm_client``) and the AgentWorld runner
(``scripts/run_agentworld_benchmark.py``):

- ``usage_reasoning_tokens``: parse ``usage.completion_tokens_details`` (vLLM).
- ``usage_cached_tokens``: parse ``usage.prompt_tokens_details`` (vLLM).
- ``count_tokens_sync`` and the ``/tokenize`` request/response helpers
  (llama-server), with a short per-request timeout.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import httpx

# Per-request timeout for /tokenize. Tokenizing is cheap; a hung server must
# not stall a benchmark level for the full generate() timeout.
TOKENIZE_TIMEOUT_SECONDS = 30.0


def usage_reasoning_tokens(usage: Mapping[str, Any] | None) -> int | None:
    """Return ``usage.completion_tokens_details.reasoning_tokens`` or ``None``.

    vLLM reports reasoning tokens there; llama-server never does (callers
    fall back to ``LlamaCppClient.count_tokens``). Shared by the coding and
    AgentWorld runners so OpenAI usage parsing lives in one place
    (gpumod-hs69.6). Missing or malformed values yield ``None``.
    """
    if not usage:
        return None
    details = usage.get("completion_tokens_details")
    if not isinstance(details, Mapping):
        return None
    value = details.get("reasoning_tokens")
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    return value


def usage_cached_tokens(usage: Mapping[str, Any] | None) -> int | None:
    """Return ``usage.prompt_tokens_details.cached_tokens`` or ``None``.

    vLLM reports prompt-cache hits there (gpumod-hs69.12). Missing or
    malformed values yield ``None``.
    """
    if not usage:
        return None
    details = usage.get("prompt_tokens_details")
    if not isinstance(details, Mapping):
        return None
    value = details.get("cached_tokens")
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    return value


def _tokenize_url(base_url: str) -> str:
    return f"{base_url.rstrip('/')}/tokenize"


def _tokenize_request_kwargs(text: str) -> dict[str, Any]:
    """Body + per-request timeout for ``POST /tokenize`` (shared by sync and async)."""
    return {"json": {"content": text}, "timeout": TOKENIZE_TIMEOUT_SECONDS}


def _token_count_from_response(response: httpx.Response) -> int | None:
    """Token count from a ``/tokenize`` response, or ``None`` if unusable."""
    if not 200 <= response.status_code < 300:
        return None
    try:
        data = response.json()
    except ValueError:
        return None
    tokens = data.get("tokens") if isinstance(data, dict) else None
    return len(tokens) if isinstance(tokens, list) else None


def count_tokens_sync(base_url: str, text: str, *, http: httpx.Client) -> int | None:
    """Synchronous twin of :meth:`LlamaCppClient.count_tokens` (gpumod-hs69.20).

    For callers without an event loop (the AgentWorld runner uses the sync
    OpenAI SDK). *base_url* is the server root, e.g. ``http://localhost:7112``
    (not the OpenAI ``/v1`` URL). Same request, timeout and ``None``-on-error
    contract as the async method.
    """
    try:
        response = http.post(_tokenize_url(base_url), **_tokenize_request_kwargs(text))
    except httpx.HTTPError:
        return None
    return _token_count_from_response(response)
