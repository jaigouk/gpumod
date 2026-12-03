"""Unit-file ownership marker and shadow detection (gpumod-hs69.26).

gpumod only overwrites unit files it can prove it wrote: the first line is the
``# Managed by gpumod (service: <id>)`` marker for *the service being written*,
or the file is byte-identical to what gpumod renders now minus that line (a
pre-marker gpumod file), or the caller adopts it explicitly (with a backup).
It also refuses to install ``<id>.service`` when a unit of that name exists in
another systemd user unit directory (it would shadow it).
"""

from __future__ import annotations

import subprocess
from typing import TYPE_CHECKING
from unittest.mock import MagicMock, patch

import pytest

from gpumod.services import unit_ownership
from gpumod.services.unit_ownership import (
    MARKER_PREFIX,
    UnitOwnershipError,
    UnitShadowError,
    WriteDecision,
    backup_unit_file,
    check_can_write,
    check_not_shadowing,
    is_gpumod_managed,
    marker_service_id,
    strip_marker,
    unit_search_dirs,
    user_unit_dir,
)

if TYPE_CHECKING:
    from pathlib import Path


def _marker(service_id: str) -> str:
    return f"{MARKER_PREFIX} (service: {service_id}). Changes are overwritten by gpumod."


_MARKER = _marker("svc-a")
_BODY = "[Unit]\nDescription=svc-a\n\n[Service]\nExecStart=/usr/bin/true\n"
_RENDERED = f"{_MARKER}\n{_BODY}"


class TestMarker:
    def test_marked_text_is_managed(self) -> None:
        assert is_gpumod_managed(_RENDERED)
        assert marker_service_id(_RENDERED) == "svc-a"

    def test_mention_of_gpumod_is_not_a_marker(self) -> None:
        paseo_like = "[Unit]\nDescription=paseo\n# talks to the gpumod MCP server\n"
        assert not is_gpumod_managed(paseo_like)

    def test_marker_must_be_first_line(self) -> None:
        assert not is_gpumod_managed(f"[Unit]\n{_MARKER}\n")

    @pytest.mark.parametrize(
        "line",
        [
            "# Managed by gpumod",  # no service id
            "# Managed by gpumod (service: ).",  # empty id
            "#  Managed by gpumod (service: svc-a).",  # not the exact prefix
            " # Managed by gpumod (service: svc-a).",
        ],
    )
    def test_strict_marker_parsing(self, line: str) -> None:
        assert marker_service_id(f"{line}\n[Unit]\n") is None
        assert not is_gpumod_managed(f"{line}\n[Unit]\n")

    def test_strip_marker(self) -> None:
        assert strip_marker(_RENDERED) == _BODY
        assert strip_marker(_BODY) == _BODY


class TestCheckCanWrite:
    def test_new_file(self, tmp_path: Path) -> None:
        decision = check_can_write(tmp_path / "svc-a.service", _RENDERED, adopt=False)
        assert decision is WriteDecision.NEW

    def test_own_marked_file(self, tmp_path: Path) -> None:
        target = tmp_path / "svc-a.service"
        target.write_text(f"{_MARKER}\n[Unit]\nDescription=old\n")
        assert check_can_write(target, _RENDERED, adopt=False) is WriteDecision.OWNED

    def test_file_marked_for_another_service_refused(self, tmp_path: Path) -> None:
        # The marker is bound to the service id: another service's file is not ours.
        target = tmp_path / "svc-a.service"
        target.write_text(f"{_marker('svc-b')}\n[Unit]\n")
        with pytest.raises(UnitOwnershipError, match="--adopt"):
            check_can_write(target, _RENDERED, adopt=False)
        assert check_can_write(target, _RENDERED, adopt=True) is WriteDecision.ADOPTED

    def test_identical_minus_marker_auto_adopted(self, tmp_path: Path) -> None:
        target = tmp_path / "svc-a.service"
        target.write_text(_BODY)
        assert check_can_write(target, _RENDERED, adopt=False) is WriteDecision.AUTO_ADOPTED

    def test_crlf_variant_is_not_byte_identical(self, tmp_path: Path) -> None:
        target = tmp_path / "svc-a.service"
        target.write_bytes(_BODY.replace("\n", "\r\n").encode())
        with pytest.raises(UnitOwnershipError):
            check_can_write(target, _RENDERED, adopt=False)

    def test_one_byte_difference_refused(self, tmp_path: Path) -> None:
        target = tmp_path / "svc-a.service"
        target.write_text(_BODY.replace("true", "truE"))
        with pytest.raises(UnitOwnershipError, match="--adopt"):
            check_can_write(target, _RENDERED, adopt=False)

    def test_paseo_like_content_mentioning_gpumod_refused(self, tmp_path: Path) -> None:
        target = tmp_path / "svc-a.service"
        target.write_text("[Unit]\nDescription=paseo daemon (uses gpumod)\n")
        with pytest.raises(UnitOwnershipError, match="not managed by gpumod"):
            check_can_write(target, _RENDERED, adopt=False)

    def test_error_suggests_only_single_service_adopt(self, tmp_path: Path) -> None:
        target = tmp_path / "svc-a.service"
        target.write_text("[Unit]\n")
        with pytest.raises(UnitOwnershipError) as exc:
            check_can_write(target, _RENDERED, adopt=False)
        assert "gpumod template install svc-a --yes --adopt" in str(exc.value)
        assert "install-all" not in str(exc.value)

    def test_adopt_returns_adopted(self, tmp_path: Path) -> None:
        target = tmp_path / "svc-a.service"
        target.write_text("[Unit]\nDescription=hand written\n")
        assert check_can_write(target, _RENDERED, adopt=True) is WriteDecision.ADOPTED

    def test_adopt_on_own_file_is_still_owned(self, tmp_path: Path) -> None:
        target = tmp_path / "svc-a.service"
        target.write_text(_RENDERED)
        assert check_can_write(target, _RENDERED, adopt=True) is WriteDecision.OWNED

    def test_symlink_refused_without_adopt(self, tmp_path: Path) -> None:
        outside = tmp_path / "outside.service"
        outside.write_text(_RENDERED)  # even a marked target: the link is not ours
        link = tmp_path / "svc-a.service"
        link.symlink_to(outside)
        with pytest.raises(UnitOwnershipError):
            check_can_write(link, _RENDERED, adopt=False)

    def test_dangling_symlink_refused_without_adopt(self, tmp_path: Path) -> None:
        link = tmp_path / "svc-a.service"
        link.symlink_to(tmp_path / "missing.service")
        with pytest.raises(UnitOwnershipError):
            check_can_write(link, _RENDERED, adopt=False)

    def test_ownership_error_is_value_error(self) -> None:
        assert issubclass(UnitOwnershipError, ValueError)


class TestBackup:
    def test_backup_copies_old_file(self, tmp_path: Path) -> None:
        target = tmp_path / "svc-a.service"
        target.write_text("old")
        bak = backup_unit_file(target)
        assert bak == tmp_path / "svc-a.service.gpumod-bak"
        assert bak.read_text() == "old"
        assert target.read_text() == "old"

    def test_existing_backup_never_overwritten(self, tmp_path: Path) -> None:
        target = tmp_path / "svc-a.service"
        (tmp_path / "svc-a.service.gpumod-bak").write_text("first")
        target.write_text("second")
        bak = backup_unit_file(target)
        assert bak == tmp_path / "svc-a.service.gpumod-bak.1"
        assert (tmp_path / "svc-a.service.gpumod-bak").read_text() == "first"
        assert bak.read_text() == "second"

    def test_symlink_backed_up_as_link(self, tmp_path: Path) -> None:
        link = tmp_path / "svc-a.service"
        link.symlink_to(tmp_path / "missing.service")
        bak = backup_unit_file(link)
        assert bak.is_symlink()


class TestUserUnitDir:
    def test_default(self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
        monkeypatch.delenv("XDG_CONFIG_HOME", raising=False)
        monkeypatch.setenv("HOME", str(tmp_path))
        assert user_unit_dir() == tmp_path / ".config" / "systemd" / "user"

    def test_absolute_xdg_config_home(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "cfg"))
        assert user_unit_dir() == tmp_path / "cfg" / "systemd" / "user"

    def test_relative_xdg_config_home_ignored(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        monkeypatch.setenv("XDG_CONFIG_HOME", "relative/cfg")
        monkeypatch.setenv("HOME", str(tmp_path))
        assert user_unit_dir() == tmp_path / ".config" / "systemd" / "user"


class TestUnitSearchDirs:
    def test_parses_systemd_analyze(self, tmp_path: Path) -> None:
        out = f"{tmp_path}/a\n{tmp_path}/b\n"
        done = subprocess.CompletedProcess(args=[], returncode=0, stdout=out, stderr="")
        with patch.object(unit_ownership.subprocess, "run", return_value=done) as run:
            dirs = unit_search_dirs()
        assert dirs is not None
        assert [str(d) for d in dirs] == [f"{tmp_path}/a", f"{tmp_path}/b"]
        assert run.call_args.args[0] == ["systemd-analyze", "--user", "unit-paths"]
        assert 0 < run.call_args.kwargs["timeout"] <= 5

    def test_success_cached_once_per_process(self) -> None:
        done = subprocess.CompletedProcess(args=[], returncode=0, stdout="/x\n", stderr="")
        with patch.object(unit_ownership.subprocess, "run", return_value=done) as run:
            unit_search_dirs()
            unit_search_dirs()
        run.assert_called_once()

    def test_failure_not_cached(self) -> None:
        done = subprocess.CompletedProcess(args=[], returncode=0, stdout="/x\n", stderr="")
        with patch.object(
            unit_ownership.subprocess, "run", side_effect=[OSError("boom"), done]
        ) as run:
            first = unit_search_dirs()
            second = unit_search_dirs()
        assert run.call_count == 2
        assert first is not None
        assert second is not None
        assert [str(d) for d in second] == ["/x"]

    def test_empty_output_falls_back(self) -> None:
        done = subprocess.CompletedProcess(args=[], returncode=0, stdout="\n", stderr="")
        with patch.object(unit_ownership.subprocess, "run", return_value=done):
            dirs = unit_search_dirs()
        assert dirs is not None
        assert {str(d) for d in dirs} >= {"/usr/lib/systemd/user"}

    @pytest.mark.parametrize(
        "failure",
        [
            subprocess.TimeoutExpired(cmd="systemd-analyze", timeout=5),
            FileNotFoundError("systemd-analyze"),
            subprocess.CalledProcessError(1, "systemd-analyze"),
        ],
    )
    def test_falls_back_to_static_and_xdg(
        self, monkeypatch: pytest.MonkeyPatch, failure: Exception
    ) -> None:
        monkeypatch.setenv("XDG_DATA_DIRS", "/opt/xdg-a:/opt/xdg-b")
        monkeypatch.delenv("XDG_CONFIG_DIRS", raising=False)
        monkeypatch.setenv("XDG_RUNTIME_DIR", "/run/user/4242")
        with patch.object(unit_ownership.subprocess, "run", side_effect=failure):
            dirs = unit_search_dirs()
        assert dirs is not None
        assert {
            "/etc/systemd/user",
            "/usr/lib/systemd/user",
            "/opt/xdg-a/systemd/user",
            "/opt/xdg-b/systemd/user",
            "/etc/xdg/systemd/user",  # $XDG_CONFIG_DIRS default
            "/run/user/4242/systemd/user",
            "/run/user/4242/systemd/transient",
            "/run/user/4242/systemd/generator",
            "/run/user/4242/systemd/generator.early",
            "/run/user/4242/systemd/generator.late",
        } <= {str(d) for d in dirs}

    def test_xdg_config_dirs_honoured(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("XDG_CONFIG_DIRS", "/opt/cfg-a:/opt/cfg-b")
        with patch.object(unit_ownership.subprocess, "run", side_effect=OSError("x")):
            dirs = unit_search_dirs()
        assert dirs is not None
        assert {"/opt/cfg-a/systemd/user", "/opt/cfg-b/systemd/user"} <= {str(d) for d in dirs}

    def test_both_sources_fail_skips_check_with_warning(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        with (
            patch.object(unit_ownership.subprocess, "run", side_effect=OSError("boom")),
            patch.object(unit_ownership, "_static_search_dirs", side_effect=OSError("boom")),
        ):
            assert unit_search_dirs() is None
        with patch.object(unit_ownership, "unit_search_dirs", return_value=None):
            check_not_shadowing("pipewire.service", own_dir=tmp_path)  # does not raise
        assert "shadow check skipped" in caplog.text


class TestCheckNotShadowing:
    @staticmethod
    def _dirs(*dirs: Path) -> MagicMock:
        return MagicMock(return_value=tuple(dirs))

    def test_vendor_unit_is_shadowed(self, tmp_path: Path) -> None:
        own, vendor = tmp_path / "own", tmp_path / "vendor"
        own.mkdir()
        vendor.mkdir()
        (vendor / "pipewire.service").write_text("[Unit]\n")
        with (
            patch.object(unit_ownership, "unit_search_dirs", self._dirs(own, vendor)),
            pytest.raises(UnitShadowError, match="would shadow"),
        ):
            check_not_shadowing("pipewire.service", own_dir=own)

    def test_existing_own_unit_message_says_it_overrides(self, tmp_path: Path) -> None:
        own, vendor = tmp_path / "own", tmp_path / "vendor"
        own.mkdir()
        vendor.mkdir()
        (vendor / "pipewire.service").write_text("[Unit]\n")
        (own / "pipewire.service").write_text(f"{_marker('pipewire')}\n[Unit]\n")
        with (
            patch.object(unit_ownership, "unit_search_dirs", self._dirs(own, vendor)),
            pytest.raises(UnitShadowError, match="currently overrides") as exc,
        ):
            check_not_shadowing("pipewire.service", own_dir=own)
        assert "remove it or rename the preset" in str(exc.value)

    def test_own_dir_and_control_dir_ignored(self, tmp_path: Path) -> None:
        own = tmp_path / "user"
        control = tmp_path / "user.control"
        own.mkdir()
        control.mkdir()
        (own / "svc-a.service").write_text("x")
        (control / "svc-a.service").write_text("x")
        with patch.object(unit_ownership, "unit_search_dirs", self._dirs(own, control)):
            check_not_shadowing("svc-a.service", own_dir=own)

    def test_only_own_dir_is_ignored(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # The ignore list comes from own_dir alone, not from $XDG_CONFIG_HOME.
        cfg = tmp_path / "cfg"
        user_dir = cfg / "systemd" / "user"
        user_dir.mkdir(parents=True)
        (user_dir / "svc-a.service").write_text("x")
        monkeypatch.setenv("XDG_CONFIG_HOME", str(cfg))
        with (
            patch.object(unit_ownership, "unit_search_dirs", self._dirs(user_dir)),
            pytest.raises(UnitShadowError),
        ):
            check_not_shadowing("svc-a.service", own_dir=tmp_path / "elsewhere")

    def test_no_match_ok(self, tmp_path: Path) -> None:
        with patch.object(unit_ownership, "unit_search_dirs", self._dirs(tmp_path)):
            check_not_shadowing("svc-a.service", own_dir=tmp_path / "own")

    def test_conftest_isolates_host_dirs(self, tmp_path: Path) -> None:
        # tests/unit/conftest.py: the shadow check sees no host directories.
        assert unit_ownership.unit_search_dirs() == ()

    def test_shadow_error_is_value_error(self) -> None:
        assert issubclass(UnitShadowError, ValueError)
