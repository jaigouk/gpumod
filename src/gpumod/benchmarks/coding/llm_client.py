"""LlamaCppClient - adapter for llama.cpp OpenAI-compatible API.

Provides a concrete LLMClient implementation that talks to llama.cpp's
OpenAI-compatible API endpoint.

Usage:
    from gpumod.benchmarks.coding.llm_client import LlamaCppClient

    client = LlamaCppClient(base_url="http://localhost:8080")
    response = await client.generate("Write a function", temperature=0.6)
"""

from __future__ import annotations

from typing import Any

import httpx

# gpumod-hs69.21: OpenAI / llama-server protocol helpers live in
# gpumod.benchmarks.llama_server; re-exported here (``X as X``) so existing
# imports from this module keep working.
from gpumod.benchmarks.llama_server import (
    TOKENIZE_TIMEOUT_SECONDS as TOKENIZE_TIMEOUT_SECONDS,
)
from gpumod.benchmarks.llama_server import (
    _token_count_from_response as _token_count_from_response,
)
from gpumod.benchmarks.llama_server import (
    _tokenize_request_kwargs as _tokenize_request_kwargs,
)
from gpumod.benchmarks.llama_server import (
    _tokenize_url as _tokenize_url,
)
from gpumod.benchmarks.llama_server import (
    count_tokens_sync as count_tokens_sync,
)
from gpumod.benchmarks.llama_server import usage_cached_tokens
from gpumod.benchmarks.llama_server import (
    usage_reasoning_tokens as usage_reasoning_tokens,
)


def _evaluated_prompt_tokens(prompt_tokens: Any, cached: int | None) -> Any:
    """``prompt_tokens - cached`` clamped at 0; non-int values pass through as-is."""
    if isinstance(prompt_tokens, int) and not isinstance(prompt_tokens, bool):
        return max(0, prompt_tokens - (cached or 0))
    return prompt_tokens


class LlamaCppClient:
    """Client for llama.cpp OpenAI-compatible API.

    Parameters
    ----------
    base_url:
        Base URL of the llama.cpp server (e.g., "http://localhost:8080").
    timeout:
        Request timeout in seconds. Default 120s for long generations.
    """

    def __init__(self, base_url: str, timeout: float = 120.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self._client: httpx.AsyncClient | None = None
        self.last_timing: dict[str, Any] | None = None
        # Raw OpenAI-style ``usage`` block of the last response (vLLM puts
        # ``completion_tokens_details.reasoning_tokens`` here). Resets per call.
        self.last_usage: dict[str, Any] | None = None
        # Thinking-mode models (Qwen3.6) emit chain-of-thought in
        # `message.reasoning_content`. Resets per call.
        self.last_reasoning_content: str = ""
        # gpumod-dkvl: OpenAI ``finish_reason`` of the last response
        # ("stop" | "length" | ...). "length" means the generation was cut off
        # at the token/context wall, so it is an invalid sample, not a real 0.
        # Resets per call.
        self.last_finish_reason: str | None = None

    async def generate(self, prompt: str, **kwargs: Any) -> str:
        """Generate text from prompt.

        Parameters
        ----------
        prompt:
            The user prompt to send to the model.
        **kwargs:
            Sampler parameters (temperature, top_p, top_k, etc.)

        Returns
        -------
        str:
            The model's text response.

        Raises
        ------
        ConnectionError:
            If the server is not reachable.
        TimeoutError:
            If the request times out.
        """
        # gpumod-hs69.3: reset per-call state BEFORE the request so a failed
        # call never leaves the previous call's timing/usage behind.
        self.last_timing = None
        self.last_usage = None
        self.last_reasoning_content = ""
        self.last_finish_reason = None

        client = self._get_client()
        url = f"{self.base_url}/v1/chat/completions"

        request_body: dict[str, Any] = {
            "messages": [{"role": "user", "content": prompt}],
            **kwargs,
        }

        try:
            response = await client.post(url, json=request_body)
        except httpx.ConnectError as e:
            msg = f"Cannot connect to llama.cpp server at {self.base_url}. Is it running?"
            raise ConnectionError(msg) from e
        except httpx.TimeoutException as e:
            msg = f"Request to {self.base_url} timed out after {self.timeout}s"
            raise TimeoutError(msg) from e

        # Parse response
        data: dict[str, Any] = response.json()

        # Extract timing from response body (preferred) or headers (fallback)
        usage = data.get("usage")
        self.last_usage = usage if isinstance(usage, dict) else None
        self._extract_timing(data, response.headers)

        choices: list[dict[str, Any]] = data.get("choices", [])
        if not choices:
            return ""

        message: dict[str, Any] = choices[0].get("message", {})
        content: str = message.get("content", "") or ""
        self.last_reasoning_content = message.get("reasoning_content", "") or ""
        # gpumod-dkvl: surface finish_reason so callers can flag truncated
        # generations ("length") as invalid samples instead of real 0 scores.
        self.last_finish_reason = choices[0].get("finish_reason")
        return content

    async def get_n_ctx(self) -> int | None:
        """Return the served context window (``n_ctx``) from ``/props``, else None."""
        client = self._get_client()
        try:
            response = await client.get(f"{self.base_url}/props")
            data = response.json()
        except (httpx.HTTPError, ValueError):
            return None
        if not isinstance(data, dict):
            return None
        n_ctx = data.get("n_ctx")
        if n_ctx is None:
            cfg = data.get("config")
            if isinstance(cfg, dict):
                n_ctx = cfg.get("n_ctx")
        return int(n_ctx) if isinstance(n_ctx, int) else None

    async def warn_max_tokens_vs_ctx(self, max_tokens: int) -> str | None:
        """gpumod-dkvl fix #3: warn when ``max_tokens`` meets/exceeds served ``n_ctx``.

        Returns a warning string if the request budget meets/exceeds the served
        context window (a misconfiguration that silently truncates), else None.
        """
        n_ctx = await self.get_n_ctx()
        if n_ctx is None:
            return None
        if max_tokens >= n_ctx:
            return (
                f"max_tokens={max_tokens} >= served n_ctx={n_ctx}: request budget "
                "meets/exceeds the context window - misconfiguration."
            )
        return None

    def _extract_timing(
        self,
        data: dict[str, Any],
        headers: httpx.Headers | dict[str, str],
    ) -> None:
        """Extract timing from response body ``timings``/``usage`` fields.

        Falls back to the ``X-Llama-Timings`` header when the body
        fields are absent (older llama.cpp builds).
        """
        body_timings: dict[str, Any] | None = data.get("timings")
        usage: dict[str, Any] | None = data.get("usage")

        if body_timings:
            # MTP (Multi-Token Prediction) variants emit `draft_n` and
            # `draft_n_accepted` in the timings block. Surface them as None
            # for non-MTP runs so callers can distinguish absence from zero.
            self.last_timing = {
                "prompt_tokens": body_timings.get("prompt_n", 0),
                # Prompt tokens served from the prompt cache; prompt_n
                # excludes them. None when the build does not report it.
                "cached_tokens": body_timings.get("cache_n"),
                "generated_tokens": body_timings.get("predicted_n", 0),
                "prompt_ms": body_timings.get("prompt_ms", 0.0),
                "generation_ms": body_timings.get("predicted_ms", 0.0),
                "draft_n": body_timings.get("draft_n"),
                "draft_n_accepted": body_timings.get("draft_n_accepted"),
            }
            return

        if usage:
            # vLLM: usage.prompt_tokens INCLUDES cache hits; report evaluated
            # tokens like llama-server prompt_n (gpumod-hs69.12).
            cached = usage_cached_tokens(usage)
            self.last_timing = {
                "prompt_tokens": _evaluated_prompt_tokens(usage.get("prompt_tokens", 0), cached),
                "cached_tokens": cached,
                "generated_tokens": usage.get("completion_tokens", 0),
                "prompt_ms": 0.0,
                "generation_ms": 0.0,
            }
            return

        # Legacy header fallback
        timing_header = headers.get("X-Llama-Timings")
        if not timing_header:
            self.last_timing = None
            return

        timing: dict[str, Any] = {}
        for part in timing_header.split(";"):
            if "=" in part:
                key, value = part.split("=", 1)
                key = key.strip()
                value = value.strip()
                if key == "prompt_n":
                    timing["prompt_tokens"] = int(value)
                elif key == "predicted_n":
                    timing["generated_tokens"] = int(value)
                elif key == "prompt_ms":
                    timing["prompt_ms"] = float(value)
                elif key == "predicted_ms":
                    timing["generation_ms"] = float(value)

        self.last_timing = timing or None

    @property
    def last_reasoning_tokens(self) -> int | None:
        """Server-reported reasoning tokens of the last call (vLLM), else None."""
        return usage_reasoning_tokens(self.last_usage)

    async def count_tokens(self, text: str) -> int | None:
        """Count tokens in *text* via llama-server's ``POST /tokenize``.

        llama-server never reports ``reasoning_tokens`` in ``usage``, so the
        benchmark tokenizes ``reasoning_content`` itself. Returns ``None`` on
        any transport error, non-2xx status, or unexpected body (e.g. a vLLM
        endpoint without ``/tokenize``) so callers can record "unknown".
        """
        client = self._get_client()
        try:
            response = await client.post(
                _tokenize_url(self.base_url), **_tokenize_request_kwargs(text)
            )
        except httpx.HTTPError:
            return None
        return _token_count_from_response(response)

    def _get_client(self) -> httpx.AsyncClient:
        if self._client is None:
            self._client = httpx.AsyncClient(timeout=self.timeout)
        return self._client

    async def close(self) -> None:
        """Close the HTTP client."""
        if self._client is not None:
            await self._client.aclose()
            self._client = None
