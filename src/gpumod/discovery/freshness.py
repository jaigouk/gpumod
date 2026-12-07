"""Model freshness check (gpumod-n40t.6): local sha256 vs the HF LFS oid.

Compares every pinned file's local sha256 with its LFS oid at the pinned
revision and, when the repo's head commit moved past the pin, flags files
whose oid changed upstream. A missing local file is a **failure**, not a
skip — the /tmp heredoc this replaces only checked files that existed
locally, so a missing shard passed silently.

SOLID: this module compares; ``cli_doctor`` formats and sets exit codes.
Network I/O lives behind :class:`HubClient`, hashing behind :class:`Hasher`.
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Literal, Protocol

if TYPE_CHECKING:
    from collections.abc import Sequence

FileStatus = Literal["ok", "mismatch", "missing_local", "not_lfs", "missing_upstream"]

# A path found upstream but not stored in LFS is encoded as sha256 "" (the
# LFS oid does not exist for it; get_paths_info leaves ``lfs`` None).
NOT_LFS_SHA = ""

_EXIT_FAILURE = 1
_EXIT_STALE = 3


@dataclass(frozen=True)
class PinnedModel:
    """One pinned HF model: repo, 40-hex revision, local dir and its files."""

    repo: str
    revision: str
    local_dir: Path
    files: tuple[str, ...]


@dataclass(frozen=True)
class LfsInfo:
    """The LFS oid of one upstream path (sha256 "" when not LFS)."""

    path: str
    sha256: str
    size: int


class HubClient(Protocol):
    """Upstream metadata: per-path LFS info at any revision, head sha, listing."""

    def lfs_info(
        self, repo: str, revision: str, paths: Sequence[str]
    ) -> dict[str, LfsInfo | None]:
        """Map every requested path to its LFS info (None = not in the repo)."""
        ...

    def head_revision(self, repo: str) -> str:
        """Current sha of the repo's default branch."""
        ...

    def lfs_paths(self, repo: str, revision: str, prefix: str) -> tuple[str, ...]:
        """Every LFS path under ``prefix`` at ``revision``."""
        ...


class Hasher(Protocol):
    def sha256(self, path: Path) -> str: ...


class UncachedSha256:
    """Straight-through Hasher (``--no-cache``)."""

    def sha256(self, path: Path) -> str:
        return _digest(path)


class CachedSha256:
    """sha256 with a JSON cache keyed by (st_dev, st_ino, size, mtime_ns).

    Keying on the inode makes hard links (the bqt2 UD-IQ4_NL/UD-IQ4_XS shard 2
    case) share one cache entry: the file is hashed once per inode, not per
    path. Cache lives at ``$XDG_CACHE_HOME/gpumod/sha256.json``.
    """

    def __init__(self, cache_path: Path | None = None) -> None:
        if cache_path is None:
            xdg = os.environ.get("XDG_CACHE_HOME")
            base = Path(xdg) if xdg else Path.home() / ".cache"
            cache_path = base / "gpumod" / "sha256.json"
        self._path = cache_path
        self._cache: dict[str, str] = {}
        if cache_path.is_file():
            try:
                loaded = json.loads(cache_path.read_text())
            except (OSError, ValueError):
                self._cache = {}
            else:
                self._cache = {str(k): str(v) for k, v in loaded.items() if isinstance(v, str)}

    @staticmethod
    def _key(st: os.stat_result) -> str:
        return f"{st.st_dev}:{st.st_ino}:{st.st_size}:{st.st_mtime_ns}"

    def sha256(self, path: Path) -> str:
        key = self._key(path.stat())
        cached = self._cache.get(key)
        if cached is not None:
            return cached
        digest = _digest(path)
        self._cache[key] = digest
        self._save()
        return digest

    def _save(self) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self._path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(self._cache, sort_keys=True))
        os.replace(tmp, self._path)


class HfHubClient:
    """Thin HubClient over huggingface_hub's HfApi (gpumod-n40t.6).

    Network behaviour is covered by the manual live gate, not unit tests.
    """

    def __init__(self) -> None:
        from huggingface_hub import HfApi

        self._api = HfApi()

    def lfs_info(
        self, repo: str, revision: str, paths: Sequence[str]
    ) -> dict[str, LfsInfo | None]:
        from huggingface_hub.hf_api import RepoFile

        out: dict[str, LfsInfo | None] = {}
        for info in self._api.get_paths_info(repo, list(paths), revision=revision):
            if not isinstance(info, RepoFile):
                continue
            lfs = info.lfs
            out[info.rfilename] = (
                LfsInfo(info.rfilename, lfs.sha256, lfs.size)
                if lfs is not None
                else LfsInfo(info.rfilename, NOT_LFS_SHA, info.size or 0)
            )
        return out

    def head_revision(self, repo: str) -> str:
        from typing import cast

        sha = self._api.model_info(repo).sha
        return cast("str", sha)

    def lfs_paths(self, repo: str, revision: str, prefix: str) -> tuple[str, ...]:
        from huggingface_hub.hf_api import RepoFile

        return tuple(
            item.rfilename
            for item in self._api.list_repo_tree(repo, revision=revision, recursive=True)
            if isinstance(item, RepoFile)
            and item.rfilename.startswith(prefix)
            and item.lfs is not None
        )


def _digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


@dataclass(frozen=True)
class FileVerdict:
    """Per-file outcome; paths are repo/dir-relative, never absolute."""

    path: str
    status: FileStatus
    upstream_changed: bool


@dataclass(frozen=True)
class FreshnessReport:
    """Result for one :class:`PinnedModel`."""

    repo: str
    pinned: str
    head: str
    files: tuple[FileVerdict, ...]

    @property
    def exit_code(self) -> int:
        # 1 beats 3: a local failure matters more than a newer upstream.
        if any(f.status != "ok" for f in self.files):
            return _EXIT_FAILURE
        if any(f.upstream_changed for f in self.files):
            return _EXIT_STALE
        return 0

    @property
    def upstream_changed_files(self) -> tuple[str, ...]:
        return tuple(f.path for f in self.files if f.upstream_changed)


def check_freshness(pin: PinnedModel, hub: HubClient, hasher: Hasher) -> FreshnessReport:
    """Compare local digests with the pinned LFS oids; flag newer upstream.

    Upstream-changed detection runs only when the head revision differs from
    the pin; a newer commit that touched none of the pinned files keeps the
    pin fresh.
    """
    pinned = hub.lfs_info(pin.repo, pin.revision, pin.files)
    head = hub.head_revision(pin.repo)
    head_infos = hub.lfs_info(pin.repo, head, pin.files) if head != pin.revision else None

    verdicts: list[FileVerdict] = []
    for path in pin.files:
        info = pinned.get(path)
        if info is None:
            verdicts.append(FileVerdict(path, "missing_upstream", False))
            continue
        if info.sha256 == NOT_LFS_SHA:
            verdicts.append(FileVerdict(path, "not_lfs", False))
            continue
        local = pin.local_dir / path
        if not local.is_file():
            verdicts.append(FileVerdict(path, "missing_local", False))
            continue
        status: FileStatus = "ok" if hasher.sha256(local) == info.sha256 else "mismatch"
        changed = False
        if head_infos is not None:
            head_info = head_infos.get(path)
            changed = head_info is None or head_info.sha256 != info.sha256
        verdicts.append(FileVerdict(path, status, changed))

    return FreshnessReport(repo=pin.repo, pinned=pin.revision, head=head, files=tuple(verdicts))


def resolve_pinned_files(pin: PinnedModel, hub: HubClient) -> PinnedModel:
    """Fill ``files`` from upstream LFS listing when the pin lists none."""
    if pin.files:
        return pin
    return PinnedModel(
        repo=pin.repo,
        revision=pin.revision,
        local_dir=pin.local_dir,
        files=hub.lfs_paths(pin.repo, pin.revision, ""),
    )
