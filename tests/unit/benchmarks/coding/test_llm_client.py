"""Tests for LlamaCppClient - llama.cpp OpenAI-compatible API adapter.

TDD Phase: RED - Write failing tests first.
"""

from __future__ import annotations

from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest

# ---------------------------------------------------------------------------
# LlamaCppClient initialization tests
# ---------------------------------------------------------------------------


class TestLlamaCppClientInit:
    """Tests for LlamaCppClient initialization."""

    def test_creates_with_base_url(self) -> None:
        """Client accepts base_url for llama.cpp server."""
        from gpumod.benchmarks.coding.llm_client import LlamaCppClient

        client = LlamaCppClient(base_url="http://localhost:8080")
        assert client.base_url == "http://localhost:8080"

    def test_default_timeout_is_120_seconds(self) -> None:
        """Default timeout is 120s for long generations."""
        from gpumod.benchmarks.coding.llm_client import LlamaCppClient

        client = LlamaCppClient(base_url="http://localhost:8080")
        assert client.timeout == 120.0

    def test_accepts_custom_timeout(self) -> None:
        """Client accepts custom timeout."""
        from gpumod.benchmarks.coding.llm_client import LlamaCppClient

        client = LlamaCppClient(base_url="http://localhost:8080", timeout=60.0)
        assert client.timeout == 60.0

    def test_strips_trailing_slash_from_base_url(self) -> None:
        """Base URL is normalized to remove trailing slash."""
        from gpumod.benchmarks.coding.llm_client import LlamaCppClient

        client = LlamaCppClient(base_url="http://localhost:8080/")
        assert client.base_url == "http://localhost:8080"


# ---------------------------------------------------------------------------
# LlamaCppClient.generate() tests
# ---------------------------------------------------------------------------


class TestLlamaCppClientGenerate:
    """Tests for LlamaCppClient.generate() method."""

    @pytest.mark.asyncio
    async def test_generate_returns_string(self) -> None:
        """Generate returns the model's text response."""
        from gpumod.benchmarks.coding.llm_client import LlamaCppClient

        client = LlamaCppClient(base_url="http://localhost:8080")

        # Mock the httpx client
        mock_response = MagicMock()
        mock_response.json.return_value = {
            "choices": [{"message": {"content": "def hello(): pass"}}]
        }
        mock_response.headers = {}

        client._client = AsyncMock()
        client._client.post = AsyncMock(return_value=mock_response)

        result = await client.generate("Write a hello function")
        assert result == "def hello(): pass"

    @pytest.mark.asyncio
    async def test_generate_passes_sampler_kwargs(self) -> None:
        """Generate passes sampler kwargs to API."""
        from gpumod.benchmarks.coding.llm_client import LlamaCppClient

        client = LlamaCppClient(base_url="http://localhost:8080")

        mock_response = MagicMock()
        mock_response.json.return_value = {"choices": [{"message": {"content": "response"}}]}
        mock_response.headers = {}

        client._client = AsyncMock()
        client._client.post = AsyncMock(return_value=mock_response)

        await client.generate(
            "prompt",
            temperature=0.6,
            top_p=0.95,
            top_k=20,
        )

        # Verify the API was called with correct parameters
        call_args = client._client.post.call_args
        fallback = call_args.args[1] if len(call_args.args) > 1 else {}
        request_body = call_args.kwargs.get("json", fallback)
        assert request_body.get("temperature") == 0.6
        assert request_body.get("top_p") == 0.95

    @pytest.mark.asyncio
    async def test_generate_uses_chat_completions_endpoint(self) -> None:
        """Generate calls /v1/chat/completions endpoint."""
        from gpumod.benchmarks.coding.llm_client import LlamaCppClient

        client = LlamaCppClient(base_url="http://localhost:8080")

        mock_response = MagicMock()
        mock_response.json.return_value = {"choices": [{"message": {"content": "response"}}]}
        mock_response.headers = {}

        client._client = AsyncMock()
        client._client.post = AsyncMock(return_value=mock_response)

        await client.generate("prompt")

        call_args = client._client.post.call_args
        url = call_args.args[0] if call_args.args else call_args.kwargs.get("url")
        assert "/v1/chat/completions" in url

    @pytest.mark.asyncio
    async def test_generate_formats_prompt_as_user_message(self) -> None:
        """Generate wraps prompt in chat message format."""
        from gpumod.benchmarks.coding.llm_client import LlamaCppClient

        client = LlamaCppClient(base_url="http://localhost:8080")

        mock_response = MagicMock()
        mock_response.json.return_value = {"choices": [{"message": {"content": "response"}}]}
        mock_response.headers = {}

        client._client = AsyncMock()
        client._client.post = AsyncMock(return_value=mock_response)

        await client.generate("Write code")

        call_args = client._client.post.call_args
        request_body = call_args.kwargs.get("json", {})
        messages = request_body.get("messages", [])
        assert len(messages) == 1
        assert messages[0]["role"] == "user"
        assert messages[0]["content"] == "Write code"


# ---------------------------------------------------------------------------
# LlamaCppClient error handling tests
# ---------------------------------------------------------------------------


class TestLlamaCppClientErrors:
    """Tests for LlamaCppClient error handling."""

    @pytest.mark.asyncio
    async def test_raises_connection_error_when_server_not_running(self) -> None:
        """Raises ConnectionError with helpful message when server unreachable."""
        import httpx

        from gpumod.benchmarks.coding.llm_client import LlamaCppClient

        client = LlamaCppClient(base_url="http://localhost:9999")

        client._client = AsyncMock()
        client._client.post = AsyncMock(side_effect=httpx.ConnectError("Connection refused"))

        with pytest.raises(ConnectionError) as exc_info:
            await client.generate("prompt")

        assert "localhost:9999" in str(exc_info.value)
        error_msg = str(exc_info.value).lower()
        assert "not running" in error_msg or "connect" in error_msg

    @pytest.mark.asyncio
    async def test_raises_timeout_error_on_timeout(self) -> None:
        """Raises TimeoutError when generation times out."""
        import httpx

        from gpumod.benchmarks.coding.llm_client import LlamaCppClient

        client = LlamaCppClient(base_url="http://localhost:8080", timeout=1.0)

        client._client = AsyncMock()
        client._client.post = AsyncMock(side_effect=httpx.TimeoutException("Timeout"))

        with pytest.raises(TimeoutError):
            await client.generate("prompt")

    @pytest.mark.asyncio
    async def test_returns_empty_string_on_empty_response(self) -> None:
        """Returns empty string when model returns no content."""
        from gpumod.benchmarks.coding.llm_client import LlamaCppClient

        client = LlamaCppClient(base_url="http://localhost:8080")

        mock_response = MagicMock()
        mock_response.json.return_value = {"choices": [{"message": {"content": ""}}]}
        mock_response.headers = {}

        client._client = AsyncMock()
        client._client.post = AsyncMock(return_value=mock_response)

        result = await client.generate("prompt")
        assert result == ""


# ---------------------------------------------------------------------------
# LlamaCppClient timing extraction tests
# ---------------------------------------------------------------------------


class TestLlamaCppClientTiming:
    """Tests for timing extraction from llama.cpp responses."""

    @pytest.mark.asyncio
    async def test_extracts_timing_from_headers(self) -> None:
        """Extracts timing info from X-Llama-Timings header."""
        from gpumod.benchmarks.coding.llm_client import LlamaCppClient

        client = LlamaCppClient(base_url="http://localhost:8080")

        mock_response = MagicMock()
        mock_response.json.return_value = {"choices": [{"message": {"content": "response"}}]}
        mock_response.headers = {
            "X-Llama-Timings": "prompt_n=100;prompt_ms=50.5;predicted_n=50;predicted_ms=250.0"
        }

        client._client = AsyncMock()
        client._client.post = AsyncMock(return_value=mock_response)

        await client.generate("prompt")

        assert client.last_timing is not None
        assert client.last_timing.get("prompt_tokens") == 100
        assert client.last_timing.get("generated_tokens") == 50

    @pytest.mark.asyncio
    async def test_timing_is_none_when_header_missing(self) -> None:
        """Timing is None when X-Llama-Timings header not present."""
        from gpumod.benchmarks.coding.llm_client import LlamaCppClient

        client = LlamaCppClient(base_url="http://localhost:8080")

        mock_response = MagicMock()
        mock_response.json.return_value = {"choices": [{"message": {"content": "response"}}]}
        mock_response.headers = {}

        client._client = AsyncMock()
        client._client.post = AsyncMock(return_value=mock_response)

        await client.generate("prompt")

        assert client.last_timing is None

    @pytest.mark.asyncio
    async def test_extracts_mtp_draft_fields_from_body(self) -> None:
        # gpumod-76l.3: MTP (Multi-Token Prediction) variants report
        # `draft_n` and `draft_n_accepted` in the response body's `timings`
        # block. The runner needs these to compute acceptance rate per
        # request without scraping the journal.
        from gpumod.benchmarks.coding.llm_client import LlamaCppClient

        client = LlamaCppClient(base_url="http://localhost:8080")

        mock_response = MagicMock()
        mock_response.json.return_value = {
            "choices": [{"message": {"content": "response"}}],
            "timings": {
                "prompt_n": 21,
                "predicted_n": 64,
                "prompt_ms": 100.0,
                "predicted_ms": 8000.0,
                "draft_n": 44,
                "draft_n_accepted": 41,
            },
        }
        mock_response.headers = {}

        client._client = AsyncMock()
        client._client.post = AsyncMock(return_value=mock_response)

        await client.generate("prompt")

        assert client.last_timing is not None
        assert client.last_timing.get("draft_n") == 44
        assert client.last_timing.get("draft_n_accepted") == 41

    @pytest.mark.asyncio
    async def test_mtp_draft_fields_are_none_for_non_mtp_runs(self) -> None:
        # Non-MTP runs omit draft_n / draft_n_accepted from timings. The
        # extractor must surface them as None (NOT zero) so downstream
        # metrics distinguish "no MTP" from "MTP with zero acceptance".
        from gpumod.benchmarks.coding.llm_client import LlamaCppClient

        client = LlamaCppClient(base_url="http://localhost:8080")

        mock_response = MagicMock()
        mock_response.json.return_value = {
            "choices": [{"message": {"content": "response"}}],
            "timings": {
                "prompt_n": 21,
                "predicted_n": 64,
                "prompt_ms": 100.0,
                "predicted_ms": 8000.0,
            },
        }
        mock_response.headers = {}

        client._client = AsyncMock()
        client._client.post = AsyncMock(return_value=mock_response)

        await client.generate("prompt")

        assert client.last_timing is not None
        assert client.last_timing.get("draft_n") is None
        assert client.last_timing.get("draft_n_accepted") is None

    @pytest.mark.asyncio
    async def test_captures_reasoning_content_when_present(self) -> None:
        # gpumod-76l.3: Qwen3.6 thinking mode emits the chain-of-thought in
        # `message.reasoning_content`. The runner needs this exposed so it
        # can extract code that the model writes inside <think> blocks.
        from gpumod.benchmarks.coding.llm_client import LlamaCppClient

        client = LlamaCppClient(base_url="http://localhost:8080")

        thinking = "<think>I should think about this carefully...</think>"
        mock_response = MagicMock()
        mock_response.json.return_value = {
            "choices": [
                {
                    "message": {
                        "content": "final answer",
                        "reasoning_content": thinking,
                    }
                }
            ]
        }
        mock_response.headers = {}

        client._client = AsyncMock()
        client._client.post = AsyncMock(return_value=mock_response)

        result = await client.generate("prompt")

        assert result == "final answer"
        assert client.last_reasoning_content == thinking

    @pytest.mark.asyncio
    async def test_reasoning_content_defaults_to_empty_when_absent(self) -> None:
        # Non-thinking responses omit reasoning_content. The attribute must
        # be safe to read (empty string, not None) so runners can always
        # concatenate without a None check.
        from gpumod.benchmarks.coding.llm_client import LlamaCppClient

        client = LlamaCppClient(base_url="http://localhost:8080")

        mock_response = MagicMock()
        mock_response.json.return_value = {"choices": [{"message": {"content": "direct answer"}}]}
        mock_response.headers = {}

        client._client = AsyncMock()
        client._client.post = AsyncMock(return_value=mock_response)

        await client.generate("prompt")

        assert client.last_reasoning_content == ""

    @pytest.mark.asyncio
    async def test_reasoning_content_resets_between_calls(self) -> None:
        # State must reset per call so a thinking response followed by a
        # non-thinking response does not carry stale reasoning forward.
        from gpumod.benchmarks.coding.llm_client import LlamaCppClient

        client = LlamaCppClient(base_url="http://localhost:8080")

        # First call: thinking response
        thinking_response = MagicMock()
        thinking_response.json.return_value = {
            "choices": [
                {
                    "message": {
                        "content": "",
                        "reasoning_content": "stale thinking",
                    }
                }
            ]
        }
        thinking_response.headers = {}
        client._client = AsyncMock()
        client._client.post = AsyncMock(return_value=thinking_response)
        await client.generate("first prompt")
        assert client.last_reasoning_content == "stale thinking"

        # Second call: non-thinking response — reasoning must reset
        plain_response = MagicMock()
        plain_response.json.return_value = {"choices": [{"message": {"content": "direct"}}]}
        plain_response.headers = {}
        client._client.post = AsyncMock(return_value=plain_response)
        await client.generate("second prompt")
        assert client.last_reasoning_content == ""

    # gpumod-hs69.12: vLLM usage-only path. usage.prompt_tokens INCLUDES cache
    # hits; LevelArtifact.prompt_tokens means evaluated (llama-server prompt_n).

    @staticmethod
    async def _timing_for(body: dict[str, Any]) -> dict[str, Any] | None:
        from gpumod.benchmarks.coding.llm_client import LlamaCppClient

        client = LlamaCppClient(base_url="http://localhost:8080")
        client._client = AsyncMock()
        client._client.post = AsyncMock(return_value=_mock_response(body))
        await client.generate("prompt")
        return client.last_timing

    @pytest.mark.asyncio
    async def test_usage_only_path_reports_cached_and_evaluated_prompt_tokens(self) -> None:
        timing = await self._timing_for(
            {
                "choices": [{"message": {"content": "x"}}],
                "usage": {
                    "prompt_tokens": 100,
                    "completion_tokens": 7,
                    "prompt_tokens_details": {"cached_tokens": 60},
                },
            }
        )

        assert timing is not None
        assert timing["prompt_tokens"] == 40
        assert timing["cached_tokens"] == 60

    @pytest.mark.asyncio
    async def test_usage_only_path_without_details_keeps_prompt_tokens(self) -> None:
        timing = await self._timing_for(
            {
                "choices": [{"message": {"content": "x"}}],
                "usage": {"prompt_tokens": 100, "completion_tokens": 7},
            }
        )

        assert timing is not None
        assert timing["prompt_tokens"] == 100
        assert "cached_tokens" in timing
        assert timing["cached_tokens"] is None

    @pytest.mark.asyncio
    async def test_usage_only_path_clamps_when_cached_exceeds_prompt(self) -> None:
        timing = await self._timing_for(
            {
                "choices": [{"message": {"content": "x"}}],
                "usage": {
                    "prompt_tokens": 10,
                    "completion_tokens": 7,
                    "prompt_tokens_details": {"cached_tokens": 12},
                },
            }
        )

        assert timing is not None
        assert timing["prompt_tokens"] == 0
        assert timing["cached_tokens"] == 12

    @pytest.mark.asyncio
    @pytest.mark.parametrize("raw", [None, "100"])
    async def test_usage_only_path_tolerates_malformed_prompt_tokens(self, raw: Any) -> None:
        timing = await self._timing_for(
            {
                "choices": [{"message": {"content": "x"}}],
                "usage": {
                    "prompt_tokens": raw,
                    "completion_tokens": 7,
                    "prompt_tokens_details": {"cached_tokens": 60},
                },
            }
        )

        assert timing is not None
        assert timing["prompt_tokens"] == raw

    @pytest.mark.asyncio
    async def test_timings_path_ignores_usage_cached_tokens(self) -> None:
        # Regression guard: the timings branch is unchanged by hs69.12 (passes pre-fix).
        timing = await self._timing_for(
            {
                "choices": [{"message": {"content": "x"}}],
                "timings": {"prompt_n": 21, "cache_n": 300, "predicted_n": 64},
                "usage": {
                    "prompt_tokens": 321,
                    "completion_tokens": 64,
                    "prompt_tokens_details": {"cached_tokens": 5},
                },
            }
        )

        assert timing is not None
        assert timing["prompt_tokens"] == 21
        assert timing["cached_tokens"] == 300


# ---------------------------------------------------------------------------
# gpumod-hs69.3: usage capture, per-call reset, cache_n, /tokenize
# ---------------------------------------------------------------------------


def _mock_response(body: dict[str, Any], status_code: int = 200) -> MagicMock:
    response = MagicMock()
    response.json.return_value = body
    response.headers = {}
    response.status_code = status_code
    return response


class TestLlamaCppClientUsageAndReset:
    """last_usage capture, cache_n capture, and per-call state reset."""

    @pytest.mark.asyncio
    async def test_last_usage_captured_alongside_timings(self) -> None:
        # llama-server emits BOTH `timings` and `usage`; the timings branch
        # used to return early so usage was dropped. vLLM's
        # completion_tokens_details.reasoning_tokens lives only in usage.
        from gpumod.benchmarks.coding.llm_client import LlamaCppClient

        client = LlamaCppClient(base_url="http://localhost:8080")
        usage = {
            "prompt_tokens": 50,
            "completion_tokens": 64,
            "completion_tokens_details": {"reasoning_tokens": 40},
        }
        client._client = AsyncMock()
        client._client.post = AsyncMock(
            return_value=_mock_response(
                {
                    "choices": [{"message": {"content": "x"}}],
                    "timings": {"prompt_n": 21, "predicted_n": 64},
                    "usage": usage,
                }
            )
        )

        await client.generate("prompt")

        assert client.last_usage == usage
        assert client.last_timing is not None
        assert client.last_timing.get("generated_tokens") == 64

    @pytest.mark.asyncio
    async def test_captures_cache_n_as_cached_tokens(self) -> None:
        # timings.prompt_n excludes prompt-cache hits; cache_n carries them.
        from gpumod.benchmarks.coding.llm_client import LlamaCppClient

        client = LlamaCppClient(base_url="http://localhost:8080")
        client._client = AsyncMock()
        client._client.post = AsyncMock(
            return_value=_mock_response(
                {
                    "choices": [{"message": {"content": "x"}}],
                    "timings": {"prompt_n": 21, "cache_n": 300, "predicted_n": 64},
                }
            )
        )

        await client.generate("prompt")

        assert client.last_timing is not None
        assert client.last_timing.get("cached_tokens") == 300

    @pytest.mark.asyncio
    async def test_last_timing_reset_each_call(self) -> None:
        # Bug: on a failed call, last_timing still held the PREVIOUS call's
        # values and the runner re-recorded them for the errored level.
        import httpx

        from gpumod.benchmarks.coding.llm_client import LlamaCppClient

        client = LlamaCppClient(base_url="http://localhost:8080")
        client._client = AsyncMock()
        client._client.post = AsyncMock(
            return_value=_mock_response(
                {
                    "choices": [{"message": {"content": "x", "reasoning_content": "r"}}],
                    "timings": {"prompt_n": 21, "predicted_n": 64},
                    "usage": {"prompt_tokens": 21, "completion_tokens": 64},
                }
            )
        )
        await client.generate("first")
        assert client.last_timing is not None
        assert client.last_usage is not None

        client._client.post = AsyncMock(side_effect=httpx.ReadTimeout("slow"))
        with pytest.raises(TimeoutError):
            await client.generate("second")

        assert client.last_timing is None
        assert client.last_usage is None
        assert client.last_reasoning_content == ""


class TestLlamaCppClientReasoningTokens:
    """gpumod-hs69.6: OpenAI usage parsing shared by coding + AgentWorld runners."""

    @pytest.mark.asyncio
    async def test_last_reasoning_tokens_from_usage_details(self) -> None:
        # vLLM reports reasoning tokens in usage.completion_tokens_details.
        from gpumod.benchmarks.coding.llm_client import LlamaCppClient

        client = LlamaCppClient(base_url="http://localhost:8080")
        client._client = AsyncMock()
        client._client.post = AsyncMock(
            return_value=_mock_response(
                {
                    "choices": [{"message": {"content": "x"}}],
                    "usage": {
                        "prompt_tokens": 10,
                        "completion_tokens": 900,
                        "completion_tokens_details": {"reasoning_tokens": 700},
                    },
                }
            )
        )

        await client.generate("prompt")

        assert client.last_reasoning_tokens == 700

    @pytest.mark.asyncio
    async def test_last_reasoning_tokens_none_without_details(self) -> None:
        # llama-server's usage has no completion_tokens_details.
        from gpumod.benchmarks.coding.llm_client import LlamaCppClient

        client = LlamaCppClient(base_url="http://localhost:8080")
        client._client = AsyncMock()
        client._client.post = AsyncMock(
            return_value=_mock_response(
                {
                    "choices": [{"message": {"content": "x"}}],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 900},
                }
            )
        )

        await client.generate("prompt")

        assert client.last_reasoning_tokens is None

    def test_last_reasoning_tokens_none_before_any_call(self) -> None:
        from gpumod.benchmarks.coding.llm_client import LlamaCppClient

        assert LlamaCppClient(base_url="http://localhost:8080").last_reasoning_tokens is None

    @pytest.mark.parametrize(
        "usage",
        [
            None,
            {},
            {"completion_tokens_details": None},
            {"completion_tokens_details": {}},
            {"completion_tokens_details": {"reasoning_tokens": "7"}},
            {"completion_tokens_details": {"reasoning_tokens": True}},
        ],
    )
    def test_usage_reasoning_tokens_none_on_missing_or_malformed(
        self, usage: dict[str, Any] | None
    ) -> None:
        from gpumod.benchmarks.coding.llm_client import usage_reasoning_tokens

        assert usage_reasoning_tokens(usage) is None

    def test_usage_reasoning_tokens_reads_details(self) -> None:
        from gpumod.benchmarks.coding.llm_client import usage_reasoning_tokens

        usage = {"completion_tokens_details": {"reasoning_tokens": 0}}
        assert usage_reasoning_tokens(usage) == 0


class TestLlamaCppClientCountTokens:
    """count_tokens() via llama-server's /tokenize endpoint."""

    @pytest.mark.asyncio
    async def test_count_tokens_posts_content_to_tokenize(self) -> None:
        from gpumod.benchmarks.coding.llm_client import LlamaCppClient

        client = LlamaCppClient(base_url="http://localhost:8080/")
        client._client = AsyncMock()
        client._client.post = AsyncMock(return_value=_mock_response({"tokens": [1, 2, 3, 4]}))

        count = await client.count_tokens("some reasoning")

        assert count == 4
        client._client.post.assert_awaited_once()
        args, kwargs = client._client.post.await_args
        assert args == ("http://localhost:8080/tokenize",)
        assert kwargs["json"] == {"content": "some reasoning"}

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "outcome",
        ["status_404", "connect_error", "timeout"],
    )
    async def test_count_tokens_none_on_http_error(self, outcome: str) -> None:
        import httpx

        from gpumod.benchmarks.coding.llm_client import LlamaCppClient

        client = LlamaCppClient(base_url="http://localhost:8080")
        client._client = AsyncMock()
        if outcome == "status_404":
            # e.g. vLLM has no /tokenize at this path.
            client._client.post = AsyncMock(
                return_value=_mock_response({"error": "not found"}, status_code=404)
            )
        elif outcome == "connect_error":
            client._client.post = AsyncMock(side_effect=httpx.ConnectError("refused"))
        else:
            client._client.post = AsyncMock(side_effect=httpx.ReadTimeout("hung"))

        assert await client.count_tokens("text") is None

    @pytest.mark.asyncio
    async def test_count_tokens_uses_short_request_timeout(self) -> None:
        # A hung server must not stall a level for the full generate()
        # timeout (900 s in the coding runner).
        from gpumod.benchmarks.coding.llm_client import (
            TOKENIZE_TIMEOUT_SECONDS,
            LlamaCppClient,
        )

        client = LlamaCppClient(base_url="http://localhost:8080", timeout=900.0)
        client._client = AsyncMock()
        client._client.post = AsyncMock(return_value=_mock_response({"tokens": [1]}))

        await client.count_tokens("text")

        assert TOKENIZE_TIMEOUT_SECONDS <= 30.0
        assert client._client.post.await_args.kwargs["timeout"] == TOKENIZE_TIMEOUT_SECONDS

    @pytest.mark.asyncio
    async def test_count_tokens_none_on_malformed_body(self) -> None:
        from gpumod.benchmarks.coding.llm_client import LlamaCppClient

        client = LlamaCppClient(base_url="http://localhost:8080")
        client._client = AsyncMock()
        client._client.post = AsyncMock(return_value=_mock_response({"unexpected": True}))

        assert await client.count_tokens("text") is None


# ---------------------------------------------------------------------------
# LlamaCppClient protocol compliance tests
# ---------------------------------------------------------------------------


class TestLlamaCppClientProtocol:
    """Tests that LlamaCppClient implements LLMClient protocol."""

    def test_implements_llm_client_protocol(self) -> None:
        """LlamaCppClient satisfies LLMClient protocol."""
        from gpumod.benchmarks.coding.llm_client import LlamaCppClient
        from gpumod.benchmarks.coding.runner import LLMClient  # noqa: TC001

        client = LlamaCppClient(base_url="http://localhost:8080")

        # Protocol check - client should be usable where LLMClient is expected
        def accepts_llm_client(c: LLMClient) -> None:
            pass

        # This should not raise - if it does, protocol is not satisfied
        accepts_llm_client(client)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# gpumod-hs69.20: synchronous /tokenize helper shared with the AgentWorld runner
# ---------------------------------------------------------------------------


class TestCountTokensSync:
    """count_tokens_sync() shares /tokenize handling with LlamaCppClient.count_tokens.

    Uses ``httpx.MockTransport``; nothing leaves the process.
    """

    @staticmethod
    def _client(handler: Any) -> Any:
        import httpx

        return httpx.Client(transport=httpx.MockTransport(handler))

    def test_posts_content_to_tokenize_with_short_timeout(self) -> None:
        import json

        import httpx

        from gpumod.benchmarks.coding.llm_client import (
            TOKENIZE_TIMEOUT_SECONDS,
            count_tokens_sync,
        )

        seen: list[httpx.Request] = []

        def handler(request: httpx.Request) -> httpx.Response:
            seen.append(request)
            return httpx.Response(200, json={"tokens": [1, 2, 3]})

        with self._client(handler) as http:
            count = count_tokens_sync("http://localhost:7112/", "some reasoning", http=http)

        assert count == 3
        assert len(seen) == 1
        assert seen[0].method == "POST"
        assert str(seen[0].url) == "http://localhost:7112/tokenize"
        assert json.loads(seen[0].content) == {"content": "some reasoning"}
        assert seen[0].extensions["timeout"]["read"] == TOKENIZE_TIMEOUT_SECONDS

    @pytest.mark.parametrize(
        "outcome",
        ["status_404", "connect_error", "timeout", "malformed", "json_list", "no_tokens_key"],
    )
    def test_none_on_any_error(self, outcome: str) -> None:
        import httpx

        from gpumod.benchmarks.coding.llm_client import count_tokens_sync

        def handler(request: httpx.Request) -> httpx.Response:
            if outcome == "status_404":
                return httpx.Response(404, json={"error": "not found"})
            if outcome == "connect_error":
                raise httpx.ConnectError("refused", request=request)
            if outcome == "timeout":
                raise httpx.ReadTimeout("hung", request=request)
            if outcome == "json_list":
                return httpx.Response(200, json=[1, 2])
            if outcome == "no_tokens_key":
                return httpx.Response(200, json={"n_tokens": 2})
            return httpx.Response(200, text="not json")

        with self._client(handler) as http:
            assert count_tokens_sync("http://localhost:7112", "text", http=http) is None

    def test_sync_and_async_share_request_shape(self) -> None:
        # Review fix: one helper builds the /tokenize body + timeout for both paths.
        from gpumod.benchmarks.coding.llm_client import (
            TOKENIZE_TIMEOUT_SECONDS,
            _tokenize_request_kwargs,
        )

        assert _tokenize_request_kwargs("abc") == {
            "json": {"content": "abc"},
            "timeout": TOKENIZE_TIMEOUT_SECONDS,
        }


# ---------------------------------------------------------------------------
# gpumod-bqt2.3 item 5: no `model` field / request_model (ABANDONed by data)
# ---------------------------------------------------------------------------


class TestNoModelFieldPinned:
    """Pins the item-5 decision: the coding client sends no ``model`` field.

    The C2 Strata smoke answered the trigger question:
    docs/benchmarks/20261205_qwen4_retune_vs_qwen38pi/smoke/strata.md, section
    "Answers to the API questions" - a request with no ``model`` field returns
    HTTP 200, and any ``model`` string is accepted and ignored. The runner's exact
    body (with repetition_penalty, without ``model``) also returns 200. So no
    ``ModelSpec.request_model`` / client ``model`` arg is added. Revisit only if a
    future engine rejects model-less requests.
    """

    @pytest.mark.asyncio
    async def test_request_body_has_no_model_field(self) -> None:
        from gpumod.benchmarks.coding.llm_client import LlamaCppClient

        client = LlamaCppClient(base_url="http://localhost:7130")
        mock_response = MagicMock()
        mock_response.json.return_value = {"choices": [{"message": {"content": "ok"}}]}
        mock_response.headers = {}
        client._client = AsyncMock()
        client._client.post = AsyncMock(return_value=mock_response)

        await client.generate("prompt", temperature=1.0, repetition_penalty=1.05)

        body = client._client.post.call_args.kwargs["json"]
        assert "model" not in body
        assert body["repetition_penalty"] == 1.05

    def test_model_spec_has_no_request_model(self) -> None:
        import dataclasses

        from gpumod.benchmarks.model_registry import ModelSpec

        assert "request_model" not in {f.name for f in dataclasses.fields(ModelSpec)}


class TestLlamaCppClientFinishReason:
    """gpumod-dkvl: finish_reason surfaced for truncation detection."""

    @pytest.mark.asyncio
    async def test_generate_surfaces_finish_reason(self) -> None:
        from gpumod.benchmarks.coding.llm_client import LlamaCppClient

        client = LlamaCppClient(base_url="http://localhost:8080")
        mock_response = MagicMock()
        mock_response.json.return_value = {
            "choices": [{"message": {"content": "x"}, "finish_reason": "length"}]
        }
        mock_response.headers = {}
        client._client = AsyncMock()
        client._client.post = AsyncMock(return_value=mock_response)
        await client.generate("p")
        assert client.last_finish_reason == "length"

    @pytest.mark.asyncio
    async def test_finish_reason_none_when_absent(self) -> None:
        from gpumod.benchmarks.coding.llm_client import LlamaCppClient

        client = LlamaCppClient(base_url="http://localhost:8080")
        mock_response = MagicMock()
        mock_response.json.return_value = {"choices": [{"message": {"content": "x"}}]}
        mock_response.headers = {}
        client._client = AsyncMock()
        client._client.post = AsyncMock(return_value=mock_response)
        await client.generate("p")
        assert client.last_finish_reason is None


class TestWarnMaxTokensVsCtx:
    """gpumod-dkvl fix #3: warn when max_tokens meets/exceeds served n_ctx."""

    @pytest.mark.asyncio
    async def test_warns_when_max_tokens_ge_n_ctx(self) -> None:
        from gpumod.benchmarks.coding.llm_client import LlamaCppClient

        client = LlamaCppClient(base_url="http://localhost:8080")
        props = MagicMock()
        props.json.return_value = {"n_ctx": 24576}
        client._client = AsyncMock()
        client._client.get = AsyncMock(return_value=props)
        msg = await client.warn_max_tokens_vs_ctx(32768)
        assert msg is not None
        assert "24576" in msg

    @pytest.mark.asyncio
    async def test_no_warn_when_under_n_ctx(self) -> None:
        from gpumod.benchmarks.coding.llm_client import LlamaCppClient

        client = LlamaCppClient(base_url="http://localhost:8080")
        props = MagicMock()
        props.json.return_value = {"n_ctx": 32768}
        client._client = AsyncMock()
        client._client.get = AsyncMock(return_value=props)
        msg = await client.warn_max_tokens_vs_ctx(16384)
        assert msg is None
