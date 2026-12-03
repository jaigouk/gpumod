"""gpumod-hs69.21: OpenAI / llama-server protocol helpers live in a neutral module.

Behaviour is covered by tests/unit/benchmarks/coding/test_llm_client.py (via the
compatibility re-exports); this pins the new home and that the re-exports are
the very same objects, not copies.
"""

from __future__ import annotations

import pytest

_NAMES = (
    "TOKENIZE_TIMEOUT_SECONDS",
    "usage_reasoning_tokens",
    "count_tokens_sync",
    "_tokenize_url",
    "_tokenize_request_kwargs",
    "_token_count_from_response",
)


@pytest.mark.parametrize("name", _NAMES)
def test_helper_defined_in_llama_server_module(name: str) -> None:
    from gpumod.benchmarks import llama_server

    obj = getattr(llama_server, name)
    if callable(obj):
        assert obj.__module__ == "gpumod.benchmarks.llama_server"


@pytest.mark.parametrize("name", _NAMES)
def test_llm_client_reexports_same_object(name: str) -> None:
    from gpumod.benchmarks import llama_server
    from gpumod.benchmarks.coding import llm_client

    assert getattr(llm_client, name) is getattr(llama_server, name)


def test_usage_reasoning_tokens_smoke() -> None:
    from gpumod.benchmarks.llama_server import usage_reasoning_tokens

    assert usage_reasoning_tokens({"completion_tokens_details": {"reasoning_tokens": 5}}) == 5


def test_agentworld_script_imports_from_neutral_module() -> None:
    from pathlib import Path

    script = Path(__file__).resolve().parents[3] / "scripts" / "run_agentworld_benchmark.py"
    source = script.read_text()

    assert "from gpumod.benchmarks.llama_server import" in source
    assert "gpumod.benchmarks.coding.llm_client" not in source
