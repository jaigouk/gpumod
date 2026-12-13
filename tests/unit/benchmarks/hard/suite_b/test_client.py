"""Live llama-server ToolChatClient over a mocked transport (gpumod-evnw)."""

from __future__ import annotations

import json
from typing import Any

import httpx
import pytest

from gpumod.benchmarks.hard.suite_b.agent import (
    LlamaServerToolClient,
    ToolChatClient,
    TurnRejected,
)
from gpumod.benchmarks.hard.suite_b.tools import TOOL_SCHEMAS

_REPLY: dict[str, Any] = {
    "choices": [
        {
            "message": {
                "role": "assistant",
                "content": None,
                "reasoning_content": "thinking",
                "tool_calls": [
                    {
                        "id": "call_0",
                        "type": "function",
                        "function": {"name": "read", "arguments": '{"path": "a.py"}'},
                    }
                ],
            }
        }
    ],
    "timings": {"prompt_n": 50, "cache_n": 900, "predicted_n": 12},
}


async def test_chat_posts_tools_and_parses_tool_calls() -> None:
    seen: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(json.loads(request.content))
        assert request.url.path == "/v1/chat/completions"
        return httpx.Response(200, json=_REPLY)

    client = LlamaServerToolClient("http://x:1", transport=httpx.MockTransport(handler))
    assert isinstance(client, ToolChatClient)
    msgs = [{"role": "user", "content": "hi"}]
    out = await client.chat(msgs, TOOL_SCHEMAS, temperature=0.6)
    await client.close()
    assert seen[0]["tools"] == list(TOOL_SCHEMAS)
    assert seen[0]["messages"] == msgs
    assert seen[0]["temperature"] == 0.6
    assert out.content == ""
    assert out.reasoning == "thinking"
    assert [(c.id, c.name, c.arguments) for c in out.tool_calls] == [
        ("call_0", "read", '{"path": "a.py"}')
    ]
    assert out.timing == {"prompt_tokens": 50, "cached_tokens": 900, "generated_tokens": 12}


async def test_dict_arguments_are_serialised() -> None:
    reply = json.loads(json.dumps(_REPLY))
    reply["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"] = {"path": "b.py"}
    client = LlamaServerToolClient(
        "http://x:1", transport=httpx.MockTransport(lambda _r: httpx.Response(200, json=reply))
    )
    out = await client.chat([], TOOL_SCHEMAS)
    assert json.loads(out.tool_calls[0].arguments) == {"path": "b.py"}


async def test_connect_error_is_connection_error_and_timeout_is_timeout() -> None:
    def refuse(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused", request=request)

    def slow(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("slow", request=request)

    with pytest.raises(ConnectionError):
        await LlamaServerToolClient("http://x:1", transport=httpx.MockTransport(refuse)).chat(
            [], TOOL_SCHEMAS
        )
    with pytest.raises(TimeoutError):
        await LlamaServerToolClient("http://x:1", transport=httpx.MockTransport(slow)).chat(
            [], TOOL_SCHEMAS
        )


async def test_server_error_status_is_connection_error() -> None:
    client = LlamaServerToolClient(
        "http://x:1", transport=httpx.MockTransport(lambda _r: httpx.Response(503, text="busy"))
    )
    with pytest.raises(ConnectionError, match="503"):
        await client.chat([], TOOL_SCHEMAS)


@pytest.mark.parametrize("status", [400, 500])
async def test_rejected_turn_is_a_model_failure_signal(status: int) -> None:
    # llama-server answers 500 when it cannot parse the model's tool call and 400
    # when the conversation outgrew the context: both are the model's doing.
    client = LlamaServerToolClient(
        "http://x:1",
        transport=httpx.MockTransport(lambda _r: httpx.Response(status, text="bad tool call")),
    )
    with pytest.raises(TurnRejected, match=str(status)):
        await client.chat([], TOOL_SCHEMAS)
