"""Split-GGUF shard path resolution (gpumod-ixs1).

llama.cpp's ``gguf-split`` names shards ``<prefix>-NNNNN-of-MMMMM.gguf``;
``--model`` points at shard 1 and llama-server opens the rest from the same
directory. Pure path logic, no I/O.
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from pathlib import Path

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
