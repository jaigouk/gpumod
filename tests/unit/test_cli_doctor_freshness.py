"""CLI tests for `gpumod doctor model-freshness` (gpumod-n40t.6)."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

from typer.testing import CliRunner

from gpumod.benchmarks.protocol import ArmProtocol, ModelPin
from gpumod.cli import app
from gpumod.discovery import freshness
from gpumod.discovery.freshness import LfsInfo

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

    import pytest
    from click.testing import Result

    from gpumod.discovery.freshness import HubClient

SHA_OK = "a" * 64
SHA_OTHER = "b" * 64
PIN_REV = "0" * 38 + "ab"  # 40-hex pin
HEAD_REV = "1" * 38 + "cd"  # 40-hex head


class FakeHub:
    """HubClient fake injected in place of HfHubClient."""

    def __init__(
        self,
        pinned: dict[str, str],
        head_revision: str = PIN_REV,
        head: dict[str, str] | None = None,
    ) -> None:
        self._pinned = pinned
        self._head_revision = head_revision
        self._head = head

    def lfs_info(
        self, repo: str, revision: str, paths: Sequence[str]
    ) -> dict[str, LfsInfo | None]:
        mapping = self._head if revision == self._head_revision and self._head else self._pinned
        return {p: LfsInfo(p, mapping[p], 10) for p in paths if p in mapping}

    def head_revision(self, repo: str) -> str:
        return self._head_revision

    def lfs_paths(self, repo: str, revision: str, prefix: str) -> tuple[str, ...]:
        return tuple(self._pinned)


class FakeHasher:
    """Hasher fake keyed by file name."""

    def __init__(self, digests: dict[str, str]) -> None:
        self._digests = digests

    def sha256(self, path: Path) -> str:
        return self._digests.get(path.name, "0" * 64)


def _inject(
    monkeypatch: pytest.MonkeyPatch,
    hub: HubClient | type[Exception],
    hasher: Any = None,
) -> None:
    """Swap HfHubClient/CachedSha256 in the freshness module for fakes."""
    if isinstance(hub, type) and issubclass(hub, Exception):
        error = hub

        class _RaisingHub:
            def __init__(self) -> None:
                raise error("network down")

        monkeypatch.setattr(freshness, "HfHubClient", _RaisingHub)
    else:
        monkeypatch.setattr(freshness, "HfHubClient", lambda: hub)  # type: ignore[arg-type,return-value]
    if hasher is not None:
        monkeypatch.setattr(freshness, "CachedSha256", lambda: hasher)


def _invoke(*args: str) -> Result:
    return CliRunner().invoke(app, ["doctor", "model-freshness", *args])


def test_cli_explicit_args_ok(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (tmp_path / "model.gguf").write_bytes(b"data")
    _inject(
        monkeypatch, FakeHub(pinned={"model.gguf": SHA_OK}), FakeHasher({"model.gguf": SHA_OK})
    )
    result = _invoke(
        "--repo",
        "org/model-GGUF",
        "--revision",
        PIN_REV,
        "--dir",
        str(tmp_path),
        "--file",
        "model.gguf",
    )
    assert result.exit_code == 0, result.output
    assert "OK              model.gguf" in result.output
    assert f"{PIN_REV[:12]}: exit 0" in result.output


def test_cli_mismatch_exits_1(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (tmp_path / "model.gguf").write_bytes(b"data")
    _inject(
        monkeypatch, FakeHub(pinned={"model.gguf": SHA_OK}), FakeHasher({"model.gguf": SHA_OTHER})
    )
    result = _invoke(
        "--repo",
        "org/model-GGUF",
        "--revision",
        PIN_REV,
        "--dir",
        str(tmp_path),
        "--file",
        "model.gguf",
    )
    assert result.exit_code == 1, result.output
    assert "MISMATCH        model.gguf" in result.output


def test_cli_branch_revision_refused_exit_2(monkeypatch: pytest.MonkeyPatch) -> None:
    # A branch name is not a pin; refused before any network call.
    class _Never:
        def __init__(self) -> None:
            raise AssertionError("network must not be touched for a bad revision")

    monkeypatch.setattr(freshness, "HfHubClient", _Never)
    result = _invoke("--repo", "org/model-GGUF", "--revision", "main", "--dir", "/somewhere")
    assert result.exit_code == 2, result.output
    assert "40-hex" in result.output


def test_cli_usage_without_args_exit_2() -> None:
    result = _invoke()
    assert result.exit_code == 2
    assert "--repo" in result.output


def test_cli_network_error_exit_2(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (tmp_path / "model.gguf").write_bytes(b"data")
    _inject(monkeypatch, RuntimeError)
    result = _invoke(
        "--repo",
        "org/model-GGUF",
        "--revision",
        PIN_REV,
        "--dir",
        str(tmp_path),
        "--file",
        "model.gguf",
    )
    assert result.exit_code == 2, result.output
    assert "cannot verify" in result.output
    assert "exit 0" not in result.output


def test_cli_allow_stale_turns_3_into_0_with_warning(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "model.gguf").write_bytes(b"data")
    hub = FakeHub(
        pinned={"model.gguf": SHA_OK},
        head_revision=HEAD_REV,
        head={"model.gguf": SHA_OTHER},
    )
    _inject(monkeypatch, hub, FakeHasher({"model.gguf": SHA_OK}))
    argv = [
        "--repo",
        "org/model-GGUF",
        "--revision",
        PIN_REV,
        "--dir",
        str(tmp_path),
        "--file",
        "model.gguf",
    ]
    assert _invoke(*argv).exit_code == 3
    result = _invoke(*argv, "--allow-stale")
    assert result.exit_code == 0, result.output
    assert "[upstream-changed] model.gguf" in result.output


def test_cli_output_has_no_absolute_paths(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (tmp_path / "model.gguf").write_bytes(b"data")
    _inject(
        monkeypatch, FakeHub(pinned={"model.gguf": SHA_OTHER}), FakeHasher({"model.gguf": SHA_OK})
    )
    result = _invoke(
        "--repo",
        "org/model-GGUF",
        "--revision",
        PIN_REV,
        "--dir",
        str(tmp_path),
        "--file",
        "model.gguf",
    )
    assert result.exit_code == 1
    assert str(tmp_path) not in result.output
    assert "/home/" not in result.output


def test_cli_json_shape(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (tmp_path / "model.gguf").write_bytes(b"data")
    _inject(
        monkeypatch, FakeHub(pinned={"model.gguf": SHA_OK}), FakeHasher({"model.gguf": SHA_OK})
    )
    result = _invoke(
        "--repo",
        "org/model-GGUF",
        "--revision",
        PIN_REV,
        "--dir",
        str(tmp_path),
        "--file",
        "model.gguf",
        "--json",
    )
    assert result.exit_code == 0, result.output
    data = json.loads(result.output)
    assert data["warnings"] == []
    pin = data["pins"][0]
    assert pin["repo"] == "org/model-GGUF"
    assert pin["pinned"] == PIN_REV
    assert pin["exit_code"] == 0
    assert pin["files"] == [{"path": "model.gguf", "status": "ok", "upstream_changed": False}]


def test_cli_protocol_iterates_model_pins(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from tests.unit.benchmarks.protocol_factory import write_protocol

    model_dir = tmp_path / "models"
    model_dir.mkdir()
    (model_dir / "model.gguf").write_bytes(b"data")
    protocol = write_protocol(
        tmp_path / "protocol.yaml",
        arms=(
            # usages below
            ArmProtocol(
                id="qwen36-27b",
                engine="llamacpp",
                sampler="thinking_coding",
                models=(
                    ModelPin(
                        repo="org/model-GGUF",
                        revision=PIN_REV,
                        local_dir="~/models",
                        files=("model.gguf",),
                    ),
                ),
            ),
            # usages below
            ArmProtocol(id="qwen4-35b-a3b-strata-bal", engine="strata", sampler="qwen4_thinking"),
        ),
    )
    # Point ~ at the tmp model dir so the pin resolves without real files.
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    _inject(
        monkeypatch, FakeHub(pinned={"model.gguf": SHA_OK}), FakeHasher({"model.gguf": SHA_OK})
    )
    result = _invoke("--protocol", str(protocol), "--json")
    assert result.exit_code == 0, result.output
    data = json.loads(result.output)
    # The factory strata arm carries no model pin and is warned, not failed.
    assert data["warnings"] == ["qwen4-35b-a3b-strata-bal: no pin (not checked)"]
    assert [p["repo"] for p in data["pins"]] == ["org/model-GGUF"]


def test_cli_protocol_unpinned_arm_warns_no_pin_exit_unchanged(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tests.unit.benchmarks.protocol_factory import write_protocol

    model_dir = tmp_path / "models"
    model_dir.mkdir()
    (model_dir / "model.gguf").write_bytes(b"data")
    protocol = write_protocol(
        tmp_path / "protocol.yaml",
        arms=(
            # usages below
            ArmProtocol(
                id="qwen36-27b",
                engine="llamacpp",
                sampler="thinking_coding",
                models=(
                    ModelPin(
                        repo="org/model-GGUF",
                        revision=PIN_REV,
                        local_dir=str(model_dir),
                        files=("model.gguf",),
                    ),
                ),
            ),
            # usages below
            ArmProtocol(id="qwen4-35b-a3b-strata-bal", engine="strata", sampler="qwen4_thinking"),
        ),
    )
    _inject(
        monkeypatch, FakeHub(pinned={"model.gguf": SHA_OK}), FakeHasher({"model.gguf": SHA_OK})
    )
    result = _invoke("--protocol", str(protocol))
    assert result.exit_code == 0, result.output
    assert "qwen4-35b-a3b-strata-bal: no pin (not checked)" in result.output


def test_cli_protocol_no_pin_at_all_exits_0(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tests.unit.benchmarks.protocol_factory import write_protocol

    protocol = write_protocol(tmp_path / "protocol.yaml")
    _inject(monkeypatch, RuntimeError)  # network must not be touched
    result = _invoke("--protocol", str(protocol))
    assert result.exit_code == 0, result.output
    assert "qwen36-27b: no pin (not checked)" in result.output
    assert "qwen4-35b-a3b-strata-bal: no pin (not checked)" in result.output


def test_cli_discovery_without_file_flag(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (tmp_path / "model.gguf").write_bytes(b"data")
    _inject(
        monkeypatch, FakeHub(pinned={"model.gguf": SHA_OK}), FakeHasher({"model.gguf": SHA_OK})
    )
    result = _invoke(
        "--repo",
        "org/model-GGUF",
        "--revision",
        PIN_REV,
        "--dir",
        str(tmp_path),
    )
    assert result.exit_code == 0, result.output
    assert "OK              model.gguf" in result.output


def test_cli_protocol_network_error_exit_2(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tests.unit.benchmarks.protocol_factory import write_protocol

    model_dir = tmp_path / "models"
    model_dir.mkdir()
    (model_dir / "model.gguf").write_bytes(b"data")
    protocol = write_protocol(
        tmp_path / "protocol.yaml",
        arms=(
            # usages below
            ArmProtocol(
                id="qwen36-27b",
                engine="llamacpp",
                sampler="thinking_coding",
                models=(
                    ModelPin(
                        repo="org/model-GGUF",
                        revision=PIN_REV,
                        local_dir=str(model_dir),
                        files=("model.gguf",),
                    ),
                ),
            ),
            # usages below
            ArmProtocol(id="qwen4-35b-a3b-strata-bal", engine="strata", sampler="qwen4_thinking"),
        ),
    )
    _inject(monkeypatch, RuntimeError)
    result = _invoke("--protocol", str(protocol))
    assert result.exit_code == 2, result.output
    assert "cannot verify" in result.output
