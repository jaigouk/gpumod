"""Split-GGUF shard path resolution (gpumod-ixs1).

llama.cpp's ``gguf-split`` names shards ``<prefix>-NNNNN-of-MMMMM.gguf``;
``--model`` points at shard 1 and llama-server opens the rest from the same
directory. Pure path logic, no I/O.

gpumod-8dk2: llama.cpp ``--ple``/``--shard`` attach extra GGUF files. When any
of them is PLE-only (exactly one tensor, ``per_layer_token_embd.weight``),
llama.cpp skips each backbone shard k >= 2 that is absent or itself PLE-only
(``src/llama-model-loader.cpp``, v1.1.1). ``effective_model_files`` mirrors that
rule; ``gguf_is_ple_only`` is the one function here that reads a file (the
GGUF header only, bounded).
"""

from __future__ import annotations

import os
import re
import shlex
import struct
from pathlib import Path
from typing import TYPE_CHECKING, BinaryIO

if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence

SPLIT_GGUF_RE = re.compile(r"-(\d{5})-of-(\d{5})\.gguf$")


def split_shard_paths(model_path: Path) -> list[Path] | None:
    """Return every shard path of a split GGUF, shard 1 first.

    ``model_path`` may name any shard k of N. Returns None for a non-split
    name or a malformed one (index 0, index > total, total 0).
    """
    match = SPLIT_GGUF_RE.search(model_path.name)
    if match is None:
        return None
    index, total = int(match.group(1)), int(match.group(2))
    if total == 0 or index == 0 or index > total:
        return None
    prefix = model_path.name[: match.start()]
    return [
        model_path.parent / f"{prefix}-{i:05d}-of-{total:05d}.gguf" for i in range(1, total + 1)
    ]


_EXTRA_SHARD_FLAGS = ("--ple", "--shard")
_PLE_TENSOR_NAME = "per_layer_token_embd.weight"
_GGUF_MAGIC = b"GGUF"
_MAX_HEADER_BYTES = 64 * 1024 * 1024
# GGUF metadata value types -> fixed byte width (8 = string, 9 = array).
_GGUF_SCALAR_SIZES = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
_GGUF_STRING = 8
_GGUF_ARRAY = 9


def _flag_values(tokens: list[str], flags: Iterable[str]) -> list[str]:
    """Raw values of the given flags (``FLAG X`` or ``FLAG=X``) in order."""
    values: list[str] = []
    for i, token in enumerate(tokens):
        flag, eq, inline = token.partition("=")
        if flag not in flags:
            continue
        if eq:
            values.append(inline)
        elif i + 1 < len(tokens):
            values.append(tokens[i + 1])
    return values


def extra_shard_paths(extra_args: str | None) -> list[Path]:
    """Return the files named by ``--ple``/``--shard`` in ``extra_args``.

    Accepts ``--ple X`` and ``--ple=X``, comma lists, and repeats; expands
    ``~`` and ``$VARS``; keeps first-seen order and drops duplicates.
    Unparseable ``extra_args`` (unbalanced quotes) yield ``[]`` rather than
    raising, so preflight behaves as before for presets without ``--ple``.
    """
    if not extra_args:
        return []
    try:
        tokens = shlex.split(extra_args)
    except ValueError:  # unbalanced quotes: unparseable, so no extra files
        return []
    paths: list[Path] = []
    for value in _flag_values(tokens, _EXTRA_SHARD_FLAGS):
        for item in value.split(","):
            if not item:
                continue
            path = Path(os.path.expandvars(os.path.expanduser(item)))
            if path not in paths:
                paths.append(path)
    return paths


class _HeaderTooLargeError(Exception):
    """The GGUF header runs past ``_MAX_HEADER_BYTES``."""


def _read(f: BinaryIO, n: int) -> bytes:
    if f.tell() + n > _MAX_HEADER_BYTES:
        raise _HeaderTooLargeError
    data = f.read(n)
    if len(data) != n:
        raise struct.error("truncated GGUF header")
    return data


def _read_u32(f: BinaryIO) -> int:
    value: int = struct.unpack("<I", _read(f, 4))[0]
    return value


def _read_u64(f: BinaryIO) -> int:
    value: int = struct.unpack("<Q", _read(f, 8))[0]
    return value


def _read_string(f: BinaryIO) -> bytes:
    return _read(f, _read_u64(f))


def _skip(f: BinaryIO, n: int) -> None:
    if f.tell() + n > _MAX_HEADER_BYTES:
        raise _HeaderTooLargeError
    f.seek(n, os.SEEK_CUR)


def _skip_value(f: BinaryIO, value_type: int) -> None:
    if value_type in _GGUF_SCALAR_SIZES:
        _skip(f, _GGUF_SCALAR_SIZES[value_type])
    elif value_type == _GGUF_STRING:
        _skip(f, _read_u64(f))
    elif value_type == _GGUF_ARRAY:
        elem_type, count = _read_u32(f), _read_u64(f)
        if elem_type in _GGUF_SCALAR_SIZES:
            _skip(f, _GGUF_SCALAR_SIZES[elem_type] * count)
        else:
            for _ in range(count):
                _skip_value(f, elem_type)
    else:
        raise struct.error(f"unknown GGUF value type {value_type}")


def gguf_is_ple_only(path: Path) -> bool:
    """True iff ``path`` is a GGUF holding exactly one tensor, the per-layer
    embedding table (llama.cpp's ``is_ple_only``).

    Reads the header only (KVs skipped, first tensor name read). Any I/O
    error, bad magic, unsupported version, truncation, or a header past 64 MiB
    returns False, as llama.cpp's failed probe skips nothing.
    """
    try:
        with path.open("rb") as f:
            if _read(f, 4) != _GGUF_MAGIC or _read_u32(f) not in (2, 3):
                return False
            n_tensors, n_kv = _read_u64(f), _read_u64(f)
            if n_tensors != 1:
                return False
            for _ in range(n_kv):
                _skip(f, _read_u64(f))
                _skip_value(f, _read_u32(f))
            return _read_string(f) == _PLE_TENSOR_NAME.encode()
    except (OSError, struct.error, _HeaderTooLargeError, RecursionError):
        return False


# gpumod-hs69.1: llama-server flags that declare a separate draft-model file.
# Add new drafter flags here (Open/Closed) rather than in the detection logic.
# --spec-draft-model is the canonical name in llama.cpp v1.1.0; -md and
# --model-draft are its aliases. Moved here from vram_check (gpumod-3ha8) so
# both vram_check and model_file can share the vocabulary.
DRAFT_MODEL_FLAGS = frozenset({"-md", "--model-draft", "--spec-draft-model"})


def draft_model_paths(extra_args: str | None) -> list[Path]:
    """Return the drafter files named by ``DRAFT_MODEL_FLAGS`` in ``extra_args``.

    Same expand/dedupe/unparseable-to-[] semantics as ``extra_shard_paths``.
    Drafter files never participate in ``effective_model_files`` — llama.cpp
    maps them separately from the backbone.
    """
    if not extra_args:
        return []
    try:
        tokens = shlex.split(extra_args)
    except ValueError:  # unbalanced quotes: unparseable, so no drafter files
        return []
    paths: list[Path] = []
    for value in _flag_values(tokens, DRAFT_MODEL_FLAGS):
        for item in value.split(","):
            if not item:
                continue
            path = Path(os.path.expandvars(os.path.expanduser(item)))
            if path not in paths:
                paths.append(path)
    return paths


def effective_model_files(
    model_path: Path, extra: Sequence[Path]
) -> tuple[list[Path], list[Path]]:
    """Return ``(files_llama_maps, skipped_backbone_shards)``.

    A non-split ``model_path`` maps itself plus the extras. For a split GGUF,
    when any extra is PLE-only, each backbone shard k >= 2 that is absent or
    PLE-only is skipped; otherwise every shard is mapped. Extras follow the
    backbone files, without duplicates.
    """
    shards = split_shard_paths(model_path)
    if shards is None:
        backbone = [model_path]
        skipped: list[Path] = []
    else:
        ple_given = any(gguf_is_ple_only(p) for p in extra)
        backbone = [shards[0]]
        skipped = []
        for shard in shards[1:]:
            if ple_given and (not shard.exists() or gguf_is_ple_only(shard)):
                skipped.append(shard)
            else:
                backbone.append(shard)
    mapped = backbone + [p for p in extra if p not in backbone]
    return mapped, skipped
