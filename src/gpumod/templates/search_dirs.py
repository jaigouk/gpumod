"""Built-in + extra search directories for presets and modes (gpumod-hs69.17/18).

One rule shared by :func:`gpumod.templates.presets.build_preset_dirs` and
:func:`gpumod.templates.modes.build_mode_dirs`, so the CLI and the MCP server
resolve both kinds of directory the same way.
"""

from __future__ import annotations

import logging
import os
import stat
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Iterable
    from pathlib import Path

logger = logging.getLogger(__name__)


@dataclass
class SearchDirs:
    """Resolved search dirs.

    ``dirs`` are the existing dirs to search; ``missing`` are configured extra
    dirs that do not exist right now (unmounted disk, typo). Loaders carry
    ``missing`` so a sync does not delete what it can no longer see.
    """

    dirs: list[Path] = field(default_factory=list)
    missing: list[Path] = field(default_factory=list)


def _warn_if_untrusted(directory: Path, kind: str) -> None:
    """Warn when an extra dir could be written by someone else.

    Presets become systemd units that run as this user, and modes choose which
    of them start, so a dir that is world-writable or owned by another uid is
    a privilege risk.
    """
    st = directory.stat()
    if st.st_mode & stat.S_IWOTH:
        logger.warning(
            "Extra %s directory is world-writable; anyone can add %ss that gpumod will act on: %s",
            kind,
            kind,
            directory,
        )
    if st.st_uid != os.getuid():
        logger.warning(
            "Extra %s directory is not owned by the current user (uid %d): %s",
            kind,
            st.st_uid,
            directory,
        )


def build_search_dirs(builtin: Path, extra: Iterable[Path], *, kind: str) -> SearchDirs:
    """The built-in dir, then the extra dirs.

    A missing dir, built-in or extra, is skipped with a warning and reported
    in ``SearchDirs.missing`` (gpumod-hs69.25 review: so a sync keeps its
    items as "missing" and prune never offers them). Existing extra dirs that
    are world-writable or owned by another user are used but warned about.
    *kind* (``"preset"`` / ``"mode"``) only shapes the log messages.
    """
    result = SearchDirs()
    if builtin.is_dir():
        result.dirs.append(builtin)
    else:
        logger.warning("Built-in %s directory not found, skipping: %s", kind, builtin)
        result.missing.append(builtin)
    for directory in extra:
        if directory.is_dir():
            _warn_if_untrusted(directory, kind)
            result.dirs.append(directory)
        else:
            logger.warning("Extra %s directory not found, skipping: %s", kind, directory)
            result.missing.append(directory)
    return result
