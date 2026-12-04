"""Tests for split-GGUF shard path resolution (gpumod-ixs1)."""

from __future__ import annotations

from pathlib import Path

import pytest

from gpumod.preflight.gguf_shards import split_shard_paths


def test_non_split_name_returns_none() -> None:
    assert split_shard_paths(Path("/models/Qwen3-8B-Q4_K_M.gguf")) is None


def test_split_returns_all_shards_in_order() -> None:
    shards = split_shard_paths(Path("/models/q/Model-IQ4_XS-00001-of-00003.gguf"))
    assert shards == [
        Path("/models/q/Model-IQ4_XS-00001-of-00003.gguf"),
        Path("/models/q/Model-IQ4_XS-00002-of-00003.gguf"),
        Path("/models/q/Model-IQ4_XS-00003-of-00003.gguf"),
    ]


def test_split_from_later_shard_returns_all() -> None:
    shards = split_shard_paths(Path("/models/Model-00002-of-00002.gguf"))
    assert shards == [
        Path("/models/Model-00001-of-00002.gguf"),
        Path("/models/Model-00002-of-00002.gguf"),
    ]


@pytest.mark.parametrize(
    "name",
    [
        "Model-00000-of-00002.gguf",
        "Model-00003-of-00002.gguf",
        "Model-00001-of-00000.gguf",
    ],
)
def test_malformed_index_zero_or_gt_total_returns_none(name: str) -> None:
    assert split_shard_paths(Path("/models") / name) is None
