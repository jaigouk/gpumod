"""Unit tests for the freshness core (gpumod-n40t.6): check_freshness + CachedSha256."""

from __future__ import annotations

import json
import os
from typing import TYPE_CHECKING

from gpumod.discovery.freshness import (
    CachedSha256,
    LfsInfo,
    PinnedModel,
    check_freshness,
)

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

    import pytest

    from gpumod.discovery.freshness import FreshnessReport, HubClient

SHA_A = "a" * 64
SHA_B = "b" * 64
SHA_C = "c" * 64


class FakeHub:
    """In-memory HubClient fake: per-revision LFS info plus a head revision."""

    def __init__(
        self,
        pinned: dict[str, str | None],
        head_revision: str,
        head: dict[str, str | None] | None = None,
    ) -> None:
        self._pinned = pinned
        self._head_revision = head_revision
        self._head = head
        self.lfs_info_calls: list[tuple[str, Sequence[str]]] = []

    def _infos(
        self, mapping: dict[str, str | None], paths: Sequence[str]
    ) -> dict[str, LfsInfo | None]:
        out: dict[str, LfsInfo | None] = {}
        for p in paths:
            sha = mapping.get(p)
            # Absent from the mapping -> path not in the repo; "" -> non-LFS.
            out[p] = None if sha is None else LfsInfo(path=p, sha256=sha, size=10)
        return out

    def lfs_info(
        self, repo: str, revision: str, paths: Sequence[str]
    ) -> dict[str, LfsInfo | None]:
        self.lfs_info_calls.append((revision, tuple(paths)))
        if revision == self._head_revision and self._head is not None:
            return self._infos(self._head, paths)
        return self._infos(self._pinned, paths)

    def head_revision(self, repo: str) -> str:
        return self._head_revision

    def lfs_paths(self, repo: str, revision: str, prefix: str) -> tuple[str, ...]:
        return tuple(self._pinned)


class FakeHasher:
    """Hasher fake returning per-path digests; counts hash calls."""

    def __init__(self, digests: dict[str, str]) -> None:
        self._digests = digests
        self.calls: list[Path] = []

    def sha256(self, path: Path) -> str:
        self.calls.append(path)
        return self._digests.get(path.name, "0" * 64)


def _pin(tmp_path: Path, files: tuple[str, ...] = ("model.gguf",)) -> PinnedModel:
    return PinnedModel(
        repo="org/model-GGUF",
        revision=SHA_B[:40],
        local_dir=tmp_path,
        files=files,
    )


def _run(
    pin: PinnedModel,
    hub: HubClient,
    hasher: FakeHasher,
) -> FreshnessReport:
    return check_freshness(pin, hub, hasher)


def test_all_ok_exit_0(tmp_path: Path) -> None:
    (tmp_path / "model.gguf").write_bytes(b"data")
    hub = FakeHub(pinned={"model.gguf": SHA_A}, head_revision=SHA_B[:40])
    report = _run(_pin(tmp_path), hub, FakeHasher({"model.gguf": SHA_A}))
    assert report.files[0].status == "ok"
    assert report.files[0].upstream_changed is False
    assert report.exit_code == 0


def test_local_hash_mismatch_exit_1(tmp_path: Path) -> None:
    (tmp_path / "model.gguf").write_bytes(b"data")
    hub = FakeHub(pinned={"model.gguf": SHA_A}, head_revision=SHA_B[:40])
    report = _run(_pin(tmp_path), hub, FakeHasher({"model.gguf": SHA_C}))
    assert report.files[0].status == "mismatch"
    assert report.exit_code == 1


def test_missing_local_file_is_failure_not_skip(tmp_path: Path) -> None:
    # Regression for the heredoc bug: the /tmp script only checked files that
    # existed locally, so a missing shard passed silently. It must fail.
    hub = FakeHub(pinned={"model.gguf": SHA_A}, head_revision=SHA_B[:40])
    report = _run(_pin(tmp_path), hub, FakeHasher({}))
    assert report.files[0].status == "missing_local"
    assert report.exit_code == 1


def test_upstream_changed_file_exit_3(tmp_path: Path) -> None:
    (tmp_path / "model.gguf").write_bytes(b"data")
    hub = FakeHub(
        pinned={"model.gguf": SHA_A},
        head_revision=SHA_C[:40],
        head={"model.gguf": SHA_B},
    )
    report = _run(_pin(tmp_path), hub, FakeHasher({"model.gguf": SHA_A}))
    assert report.files[0].status == "ok"
    assert report.files[0].upstream_changed is True
    assert report.exit_code == 3


def test_upstream_new_revision_untouched_files_exit_0(tmp_path: Path) -> None:
    # A newer upstream commit that did not touch the pinned files stays fresh.
    (tmp_path / "model.gguf").write_bytes(b"data")
    hub = FakeHub(
        pinned={"model.gguf": SHA_A},
        head_revision=SHA_C[:40],
        head={"model.gguf": SHA_A},
    )
    report = _run(_pin(tmp_path), hub, FakeHasher({"model.gguf": SHA_A}))
    assert report.exit_code == 0
    assert report.files[0].upstream_changed is False


def test_upstream_removed_file_counts_as_changed(tmp_path: Path) -> None:
    (tmp_path / "model.gguf").write_bytes(b"data")
    hub = FakeHub(
        pinned={"model.gguf": SHA_A},
        head_revision=SHA_C[:40],
        head={},  # the path disappeared at head
    )
    report = _run(_pin(tmp_path), hub, FakeHasher({"model.gguf": SHA_A}))
    assert report.files[0].upstream_changed is True
    assert report.exit_code == 3


def test_not_lfs_file_reported(tmp_path: Path) -> None:
    (tmp_path / "model.gguf").write_bytes(b"data")
    hub = FakeHub(pinned={"model.gguf": ""}, head_revision=SHA_B[:40])
    report = _run(_pin(tmp_path), hub, FakeHasher({"model.gguf": SHA_A}))
    assert report.files[0].status == "not_lfs"
    assert report.exit_code == 1


def test_missing_upstream_file_reported(tmp_path: Path) -> None:
    hub = FakeHub(pinned={}, head_revision=SHA_B[:40])
    report = _run(_pin(tmp_path), hub, FakeHasher({}))
    assert report.files[0].status == "missing_upstream"
    assert report.exit_code == 1


def test_no_head_lookup_when_head_equals_pinned(tmp_path: Path) -> None:
    (tmp_path / "model.gguf").write_bytes(b"data")
    hub = FakeHub(
        pinned={"model.gguf": SHA_A}, head_revision=SHA_B[:40], head={"model.gguf": SHA_B}
    )
    _run(_pin(tmp_path), hub, FakeHasher({"model.gguf": SHA_A}))
    # Upstream detection only runs when head != pinned.
    assert hub.lfs_info_calls == [(SHA_B[:40], ("model.gguf",))]


def test_verdict_paths_are_repo_relative(tmp_path: Path) -> None:
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "model.gguf").write_bytes(b"data")
    files = ("sub/model.gguf",)
    hub = FakeHub(pinned={"sub/model.gguf": SHA_A}, head_revision=SHA_B[:40])
    report = _run(_pin(tmp_path, files), hub, FakeHasher({"model.gguf": SHA_A}))
    assert report.files[0].path == "sub/model.gguf"


def _cache_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    cache = tmp_path / "cache" / "gpumod" / "sha256.json"
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    return cache


def test_cache_hit_skips_rehash_of_same_stat(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cache = _cache_env(monkeypatch, tmp_path)
    target = tmp_path / "f.bin"
    target.write_bytes(b"aaaa")
    mtime_ns = target.stat().st_mtime_ns
    hasher = CachedSha256()
    first = hasher.sha256(target)
    # Same stat key, different content: the cached digest must come back.
    target.write_bytes(b"bbbb")
    os.utime(target, ns=(mtime_ns, mtime_ns))
    assert len(b"bbbb") == len(b"aaaa")
    assert hasher.sha256(target) == first
    assert json.loads(cache.read_text())


def test_cache_invalidated_on_mtime_change(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _cache_env(monkeypatch, tmp_path)
    target = tmp_path / "f.bin"
    target.write_bytes(b"aaaa")
    hasher = CachedSha256()
    first = hasher.sha256(target)
    target.write_bytes(b"cccc")
    second = hasher.sha256(target)
    assert first != second


def test_hard_link_shares_cache_entry(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cache = _cache_env(monkeypatch, tmp_path)
    a = tmp_path / "a.bin"
    a.write_bytes(b"hardlinked")
    b = tmp_path / "b.bin"
    os.link(a, b)
    other = tmp_path / "c.bin"
    other.write_bytes(b"separate")
    hasher = CachedSha256()
    hasher.sha256(a)
    hasher.sha256(b)
    hasher.sha256(other)
    entries = json.loads(cache.read_text())
    # a and b share one inode key; only two entries exist for three paths.
    assert len(entries) == 2


def test_cache_reused_across_instances(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _cache_env(monkeypatch, tmp_path)
    target = tmp_path / "f.bin"
    target.write_bytes(b"data")
    first = CachedSha256().sha256(target)
    # A new instance reads the persisted cache instead of rehashing.

    def _boom(path: Path) -> str:
        raise AssertionError("rehashed despite persisted cache")

    monkeypatch.setattr("gpumod.discovery.freshness._digest", _boom)
    assert CachedSha256().sha256(target) == first
