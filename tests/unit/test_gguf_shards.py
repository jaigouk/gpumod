"""Tests for split-GGUF shard path resolution (gpumod-ixs1)."""

from __future__ import annotations

import struct
from pathlib import Path

import pytest

from gpumod.preflight.gguf_shards import (
    effective_model_files,
    extra_shard_paths,
    gguf_is_ple_only,
    split_shard_paths,
)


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


# ---------------------------------------------------------------------------
# gpumod-8dk2: llama.cpp --ple / --shard extra files
# ---------------------------------------------------------------------------

_PLE_TENSOR = "per_layer_token_embd.weight"


def _gguf_str(s: str) -> bytes:
    raw = s.encode()
    return struct.pack("<Q", len(raw)) + raw


def _write_gguf(path: Path, tensor_names: list[str], *, magic: bytes = b"GGUF") -> Path:
    """Write a minimal GGUF v3 header: typed KVs (u32, string, string array,
    u32 array) followed by the tensor infos. No tensor data is needed."""
    kvs = [
        _gguf_str("general.architecture") + struct.pack("<I", 8) + _gguf_str("qwen4"),
        _gguf_str("split.count") + struct.pack("<IH", 2, 2),
        _gguf_str("tokenizer.tokens")
        + struct.pack("<IIQ", 9, 8, 2)
        + _gguf_str("a")
        + _gguf_str("bc"),
        _gguf_str("layer.sizes") + struct.pack("<IIQ", 9, 4, 3) + struct.pack("<3I", 1, 2, 3),
    ]
    out = magic + struct.pack("<IQQ", 3, len(tensor_names), len(kvs)) + b"".join(kvs)
    for name in tensor_names:
        out += _gguf_str(name) + struct.pack("<IQQIQ", 2, 4, 8, 8, 0)
    path.write_bytes(out)
    return path


def test_extra_shard_paths_parses_ple_and_shard_forms(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("HOME", "/home/user")
    args = (
        "--load-mode mmap --ple /m/a.gguf_file -ot per_layer_token_embd=CPU "
        "--shard=/m/b.gguf --ple /m/c.gguf,$HOME/d.gguf --ple ~/e.gguf --ple /m/a.gguf_file"
    )
    assert extra_shard_paths(args) == [
        Path("/m/a.gguf_file"),
        Path("/m/b.gguf"),
        Path("/m/c.gguf"),
        Path("/home/user/d.gguf"),
        Path("/home/user/e.gguf"),
    ]


def test_extra_shard_paths_none_or_no_flag_returns_empty() -> None:
    assert extra_shard_paths(None) == []
    assert extra_shard_paths("") == []
    assert extra_shard_paths("--load-mode mmap -ot per_layer_token_embd=CPU --ple") == []


def test_gguf_is_ple_only_true_for_single_ple_tensor(tmp_path: Path) -> None:
    assert gguf_is_ple_only(_write_gguf(tmp_path / "e.gguf_file", [_PLE_TENSOR])) is True


def test_gguf_is_ple_only_false_for_multi_tensor_wrong_name_bad_magic_missing(
    tmp_path: Path,
) -> None:
    multi = _write_gguf(tmp_path / "multi.gguf", [_PLE_TENSOR, "output.weight"])
    wrong = _write_gguf(tmp_path / "wrong.gguf", ["token_embd.weight"])
    bad = _write_gguf(tmp_path / "bad.gguf", [_PLE_TENSOR], magic=b"GGML")
    truncated = tmp_path / "trunc.gguf"
    truncated.write_bytes(_write_gguf(tmp_path / "full.gguf", [_PLE_TENSOR]).read_bytes()[:40])
    assert gguf_is_ple_only(multi) is False
    assert gguf_is_ple_only(wrong) is False
    assert gguf_is_ple_only(bad) is False
    assert gguf_is_ple_only(truncated) is False
    assert gguf_is_ple_only(tmp_path / "missing.gguf") is False


def test_effective_files_skips_present_ple_only_shard2(tmp_path: Path) -> None:
    shard1 = _write_gguf(tmp_path / "M-00001-of-00002.gguf", ["token_embd.weight", "x"])
    shard2 = _write_gguf(tmp_path / "M-00002-of-00002.gguf", [_PLE_TENSOR])
    ple = _write_gguf(tmp_path / "engram.gguf_file", [_PLE_TENSOR])
    assert effective_model_files(shard1, [ple]) == ([shard1, ple], [shard2])


def test_effective_files_skips_absent_shard2_when_extra_is_ple_only(tmp_path: Path) -> None:
    shard1 = _write_gguf(tmp_path / "M-00001-of-00002.gguf", ["token_embd.weight", "x"])
    ple = _write_gguf(tmp_path / "engram.gguf_file", [_PLE_TENSOR])
    shard2 = tmp_path / "M-00002-of-00002.gguf"
    assert effective_model_files(shard1, [ple]) == ([shard1, ple], [shard2])


def test_effective_files_keeps_shard2_when_extra_not_ple_only(tmp_path: Path) -> None:
    shard1 = _write_gguf(tmp_path / "M-00001-of-00002.gguf", ["token_embd.weight", "x"])
    shard2 = _write_gguf(tmp_path / "M-00002-of-00002.gguf", [_PLE_TENSOR])
    extra = _write_gguf(tmp_path / "extra.gguf", ["blk.0.ffn.weight", "blk.1.ffn.weight"])
    plain = tmp_path / "plain.gguf"
    assert effective_model_files(shard1, [extra]) == ([shard1, shard2, extra], [])
    assert effective_model_files(plain, [extra]) == ([plain, extra], [])


def test_extra_shard_paths_unbalanced_quote_returns_empty() -> None:
    """Unparseable extra_args must not raise out of preflight (AC4)."""
    assert extra_shard_paths("--alias 'unterminated --ple /m/a.gguf_file") == []


def test_gguf_is_ple_only_false_when_header_exceeds_cap(tmp_path: Path) -> None:
    """A KV string declared longer than the 64 MiB header cap aborts the probe."""
    path = tmp_path / "huge.gguf"
    path.write_bytes(
        b"GGUF"
        + struct.pack("<IQQ", 3, 1, 1)
        + _gguf_str("k")
        + struct.pack("<IQ", 8, 65 * 1024 * 1024)
    )
    assert gguf_is_ple_only(path) is False


def test_gguf_is_ple_only_skips_nested_array_of_strings(tmp_path: Path) -> None:
    nested = (
        _gguf_str("nested")
        + struct.pack("<IIQ", 9, 9, 2)
        + struct.pack("<IQ", 8, 2)
        + _gguf_str("x")
        + _gguf_str("yz")
        + struct.pack("<IQ", 8, 1)
        + _gguf_str("w")
    )
    name = _gguf_str(_PLE_TENSOR) + struct.pack("<IQQIQ", 2, 4, 8, 8, 0)
    path = tmp_path / "nested.gguf_file"
    path.write_bytes(b"GGUF" + struct.pack("<IQQ", 3, 1, 1) + nested + name)
    assert gguf_is_ple_only(path) is True
