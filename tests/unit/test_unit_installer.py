"""Tests for gpumod.services.unit_installer — auto-install systemd unit files."""

from __future__ import annotations

import os
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from gpumod.models import Service
from gpumod.services.unit_installer import UnitFileInstaller
from gpumod.templates.engine import TemplateEngine
from gpumod.templates.presets import PresetLoader

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


def _make_service(
    service_id: str = "vllm-chat",
    unit_name: str = "vllm-chat.service",
    driver: str = "vllm",
    port: int = 7071,
    vram_mb: int = 7000,
) -> Service:
    return Service(
        id=service_id,
        name=f"Test {service_id}",
        driver=driver,
        port=port,
        vram_mb=vram_mb,
        unit_name=unit_name,
        extra_config={"unit_vars": {"gpu_mem_util": 0.35}},
    )


def _files_under(root: Path) -> list[Path]:
    """All regular files below *root* (sync helper for async tests)."""
    return [p for p in root.rglob("*") if p.is_file()]


def _make_installer(tmp_path: Path) -> tuple[UnitFileInstaller, MagicMock, AsyncMock]:
    """Create a UnitFileInstaller with mocked DB and template engine."""
    mock_db = AsyncMock()
    mock_db.get_setting = AsyncMock(return_value=None)

    mock_engine = MagicMock()
    mock_engine.render_service_unit = MagicMock(
        return_value="[Unit]\nDescription=Test\n[Service]\nExecStart=/usr/bin/test\n"
    )

    installer = UnitFileInstaller(
        db=mock_db,
        template_engine=mock_engine,
        unit_dir=tmp_path,
    )
    return installer, mock_engine, mock_db


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class TestUnitFileInstaller:
    """Tests for UnitFileInstaller.ensure_unit_file."""

    @pytest.mark.asyncio
    async def test_installs_missing_unit_file(self, tmp_path: Path) -> None:
        """When unit file does not exist, it should be created."""
        installer, mock_engine, _ = _make_installer(tmp_path)
        service = _make_service()

        await installer.ensure_unit_file(service)

        unit_path = tmp_path / "vllm-chat.service"
        assert unit_path.exists()
        content = unit_path.read_text()
        assert "[Unit]" in content
        mock_engine.render_service_unit.assert_called_once()

    @pytest.mark.asyncio
    async def test_skips_unchanged_unit_file(self, tmp_path: Path) -> None:
        """When unit file exists with same content, it should not be rewritten."""
        installer, mock_engine, _ = _make_installer(tmp_path)
        service = _make_service()

        # Pre-create the file with SAME content as what template will render
        expected_content = "[Unit]\nDescription=Test\n[Service]\nExecStart=/usr/bin/test\n"
        unit_path = tmp_path / "vllm-chat.service"
        unit_path.write_text(expected_content)

        await installer.ensure_unit_file(service)

        # Content should remain unchanged
        assert unit_path.read_text() == expected_content
        # Template should be rendered to compare, but file not rewritten
        mock_engine.render_service_unit.assert_called_once()
        # No daemon reload needed since file unchanged
        assert not installer._daemon_reload_needed

    @pytest.mark.asyncio
    async def test_regenerates_unit_file_when_content_changed(self, tmp_path: Path) -> None:
        """When unit file exists but config changed, it should be regenerated."""
        installer, mock_engine, _ = _make_installer(tmp_path)
        # gpumod-hs69.26: the render carries this service's marker, and an
        # existing file is only rewritten if its marker names the same service.
        mock_engine.render_service_unit = MagicMock(
            return_value="# Managed by gpumod (service: vllm-chat). x\n[Unit]\nDescription=NEW\n"
        )
        service = _make_service()

        # Pre-create the file with DIFFERENT content (old config)
        unit_path = tmp_path / "vllm-chat.service"
        unit_path.write_text(
            "# Managed by gpumod (service: vllm-chat).\n[Unit]\nDescription=OLD\n"
        )

        await installer.ensure_unit_file(service)

        # Should be overwritten with new rendered content
        new_content = unit_path.read_text()
        assert "[Unit]" in new_content
        assert "OLD" not in new_content
        mock_engine.render_service_unit.assert_called_once()
        # Daemon reload needed since file changed
        assert installer._daemon_reload_needed

    @pytest.mark.asyncio
    async def test_skips_service_without_unit_name(self, tmp_path: Path) -> None:
        """Services without a unit_name should be skipped."""
        installer, mock_engine, _ = _make_installer(tmp_path)
        service = _make_service(unit_name="")
        service.unit_name = None

        await installer.ensure_unit_file(service)

        mock_engine.render_service_unit.assert_not_called()

    @pytest.mark.asyncio
    async def test_marks_daemon_reload_needed(self, tmp_path: Path) -> None:
        """After installing a unit file, daemon_reload_needed should be True."""
        installer, _, _ = _make_installer(tmp_path)
        service = _make_service()

        assert not installer._daemon_reload_needed
        await installer.ensure_unit_file(service)
        assert installer._daemon_reload_needed

    @pytest.mark.asyncio
    async def test_no_reload_when_file_unchanged(self, tmp_path: Path) -> None:
        """No reload flag when unit file exists with same content."""
        installer, _, _ = _make_installer(tmp_path)
        service = _make_service()

        # Pre-create with SAME content as rendered
        expected_content = "[Unit]\nDescription=Test\n[Service]\nExecStart=/usr/bin/test\n"
        (tmp_path / "vllm-chat.service").write_text(expected_content)

        await installer.ensure_unit_file(service)
        assert not installer._daemon_reload_needed

    @pytest.mark.asyncio
    async def test_passes_unit_vars_to_template(self, tmp_path: Path) -> None:
        """unit_vars from service.extra_config should be passed to the template engine."""
        installer, mock_engine, _ = _make_installer(tmp_path)
        service = _make_service()

        await installer.ensure_unit_file(service)

        call_kwargs = mock_engine.render_service_unit.call_args
        assert call_kwargs[1].get("unit_vars") == {"gpu_mem_util": 0.35} or call_kwargs[0][2] == {
            "gpu_mem_util": 0.35
        }

    @pytest.mark.asyncio
    async def test_handles_template_render_error(self, tmp_path: Path) -> None:
        """Template render errors should be logged, not raised."""
        installer, mock_engine, _ = _make_installer(tmp_path)
        mock_engine.render_service_unit.side_effect = ValueError("bad template")
        service = _make_service()

        # Should not raise
        await installer.ensure_unit_file(service)

        # File should not be created
        assert not (tmp_path / "vllm-chat.service").exists()

    @pytest.mark.asyncio
    async def test_installs_multiple_services(self, tmp_path: Path) -> None:
        """Multiple services should each get their own unit file."""
        installer, _, _ = _make_installer(tmp_path)

        svc1 = _make_service("svc-a", "svc-a.service")
        svc2 = _make_service("svc-b", "svc-b.service")

        await installer.ensure_unit_file(svc1)
        await installer.ensure_unit_file(svc2)

        assert (tmp_path / "svc-a.service").exists()
        assert (tmp_path / "svc-b.service").exists()

    # gpumod-hs69.16(a): same name-safety rule as `gpumod template install`.
    @pytest.mark.asyncio
    async def test_installs_dotted_unit_name(self, tmp_path: Path) -> None:
        installer, _, _ = _make_installer(tmp_path)
        svc = _make_service("laguna-s-2.1-q2kxl", "laguna-s-2.1-q2kxl.service")

        await installer.ensure_unit_file(svc)

        assert (tmp_path / "laguna-s-2.1-q2kxl.service").exists()

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "unit_name", ["../evil.service", "sub/evil.service", ".hidden.service", "a..b.service"]
    )
    async def test_rejects_unsafe_unit_name_without_writing(
        self, tmp_path: Path, unit_name: str
    ) -> None:
        unit_dir = tmp_path / "units"
        installer = UnitFileInstaller(
            db=AsyncMock(get_setting=AsyncMock(return_value=None)),
            template_engine=MagicMock(render_service_unit=MagicMock(return_value="[Unit]\n")),
            unit_dir=unit_dir,
        )
        svc = _make_service("svc-a", unit_name)

        with pytest.raises(ValueError, match="Unsafe unit name"):
            await installer.ensure_unit_file(svc)

        assert _files_under(tmp_path) == []
        assert installer._daemon_reload_needed is False


class TestHs6924InstallerHardening:
    """gpumod-hs69.24 items 3-5: file name from the validated stem, atomic writes."""

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("unit_name", "expected_file"),
        [("svc-a", "svc-a.service"), ("laguna-s-2.1-q2kxl.service", "laguna-s-2.1-q2kxl.service")],
    )
    async def test_writes_stem_dot_service(
        self, tmp_path: Path, unit_name: str, expected_file: str
    ) -> None:
        installer, _, _ = _make_installer(tmp_path)
        await installer.ensure_unit_file(_make_service("svc-a", unit_name))
        assert sorted(p.name for p in _files_under(tmp_path)) == [expected_file]

    def test_atomic_write_text_replaces_content(self, tmp_path: Path) -> None:
        from gpumod.services.unit_installer import atomic_write_text

        target = tmp_path / "x.service"
        target.write_text("old")
        atomic_write_text(target, "new")
        assert target.read_text() == "new"
        assert [p.name for p in tmp_path.iterdir()] == ["x.service"]

    @pytest.mark.asyncio
    @pytest.mark.parametrize("unit_name", ["default.target", "default.target.service"])
    async def test_rejects_other_unit_type_suffix(self, tmp_path: Path, unit_name: str) -> None:
        # hs69.24 review MINOR-1: writing default.target.service while drivers
        # start/stop the real default.target must be impossible.
        installer, _, _ = _make_installer(tmp_path)
        with pytest.raises(ValueError, match="Unsafe unit name"):
            await installer.ensure_unit_file(_make_service("svc-a", unit_name))
        assert _files_under(tmp_path) == []

    # hs69.24 review MINOR-2: unit files can carry tokens in Environment= lines,
    # so they are never made more readable than the umask (or existing file) allows.
    @pytest.mark.parametrize(("umask", "expected"), [(0o022, 0o644), (0o077, 0o600)])
    def test_new_file_mode_follows_umask(self, tmp_path: Path, umask: int, expected: int) -> None:
        from gpumod.services.unit_installer import atomic_write_text

        target = tmp_path / "x.service"
        old = os.umask(umask)
        try:
            atomic_write_text(target, "new")
        finally:
            os.umask(old)
        assert target.stat().st_mode & 0o777 == expected

    def test_existing_file_mode_preserved(self, tmp_path: Path) -> None:
        from gpumod.services.unit_installer import atomic_write_text

        target = tmp_path / "x.service"
        target.write_text("old")
        target.chmod(0o600)
        old = os.umask(0o022)
        try:
            atomic_write_text(target, "new")
        finally:
            os.umask(old)
        assert target.read_text() == "new"
        assert target.stat().st_mode & 0o777 == 0o600

    def test_max_length_stem_can_be_written(self, tmp_path: Path) -> None:
        # MINOR-3: any stem UNIT_NAME_RE accepts (245 chars) must be writable;
        # a temp name derived from the target name would exceed NAME_MAX.
        from gpumod.services.unit_installer import atomic_write_text
        from gpumod.validation import safe_unit_stem

        stem = safe_unit_stem("x" * 245 + ".service")
        target = tmp_path / f"{stem}.service"
        atomic_write_text(target, "new")
        assert target.read_text() == "new"
        assert [p.name for p in tmp_path.iterdir()] == [target.name]

    def test_fdopen_failure_closes_fd_and_removes_temp(self, tmp_path: Path) -> None:
        # NIT: the mkstemp fd must not leak if os.fdopen raises.
        from gpumod.services import unit_installer

        real_close = os.close
        with (
            patch.object(unit_installer.os, "fdopen", side_effect=OSError("fdopen")),
            patch.object(unit_installer.os, "close", side_effect=real_close) as mock_close,
            pytest.raises(OSError, match="fdopen"),
        ):
            unit_installer.atomic_write_text(tmp_path / "x.service", "new")
        mock_close.assert_called_once()
        assert list(tmp_path.iterdir()) == []

    def test_symlinked_target_link_replaced_outside_untouched(self, tmp_path: Path) -> None:
        # The symlink itself is replaced by a regular file; the file it pointed
        # to (possibly outside the unit dir) is never written.
        from gpumod.services.unit_installer import atomic_write_text

        unit_dir = tmp_path / "units"
        outside = tmp_path / "outside.service"
        unit_dir.mkdir()
        outside.write_text("outside")
        outside.chmod(0o644)
        link = unit_dir / "x.service"
        link.symlink_to(outside)
        old = os.umask(0o077)
        try:
            atomic_write_text(link, "new")
        finally:
            os.umask(old)
        assert not link.is_symlink()
        assert link.read_text() == "new"
        assert outside.read_text() == "outside"
        # A symlink's target mode is not inherited; the umask default applies.
        assert link.stat().st_mode & 0o777 == 0o600

    def test_atomic_write_text_failure_keeps_old_file(self, tmp_path: Path) -> None:
        from gpumod.services.unit_installer import atomic_write_text

        target = tmp_path / "x.service"
        target.write_text("old")
        with (
            patch("gpumod.services.unit_installer.os.replace", side_effect=OSError("boom")),
            pytest.raises(OSError, match="boom"),
        ):
            atomic_write_text(target, "new")
        assert target.read_text() == "old"
        assert [p.name for p in tmp_path.iterdir()] == ["x.service"]  # no temp left

    def test_atomic_write_text_fsyncs_before_replace(self, tmp_path: Path) -> None:
        """gpumod-t90k item 3: the temp file's data is durable before the swap."""
        from gpumod.services.unit_installer import atomic_write_text

        calls: list[str] = []
        real_replace = os.replace

        def rec_fsync(fd: int) -> None:
            calls.append("fsync")

        def rec_replace(src: str, dst: Path) -> None:
            calls.append("replace")
            real_replace(src, dst)

        target = tmp_path / "x.service"
        with (
            patch("gpumod.services.unit_installer.os.fsync", side_effect=rec_fsync),
            patch("gpumod.services.unit_installer.os.replace", side_effect=rec_replace),
        ):
            atomic_write_text(target, "new")
        assert "replace" in calls
        assert calls.index("fsync") < calls.index("replace")
        assert target.read_text() == "new"

    def test_atomic_write_text_fsyncs_directory(self, tmp_path: Path) -> None:
        """After the replace the parent directory entry is fsynced too."""
        from gpumod.services.unit_installer import atomic_write_text

        synced: list[str] = []
        real_fsync = os.fsync

        def rec_fsync(fd: int) -> None:
            synced.append("dir" if os.path.isdir(f"/proc/self/fd/{fd}") else "file")
            real_fsync(fd)

        target = tmp_path / "x.service"
        with patch("gpumod.services.unit_installer.os.fsync", side_effect=rec_fsync):
            atomic_write_text(target, "new")
        assert synced == ["file", "dir"]

    def test_atomic_write_text_ignores_directory_fsync_oserror(self, tmp_path: Path) -> None:
        """A filesystem that refuses a directory fsync does not fail the write."""
        from gpumod.services.unit_installer import atomic_write_text

        real_fsync = os.fsync

        def picky_fsync(fd: int) -> None:
            if os.path.isdir(f"/proc/self/fd/{fd}"):
                raise OSError("EINVAL")
            real_fsync(fd)

        target = tmp_path / "x.service"
        with patch("gpumod.services.unit_installer.os.fsync", side_effect=picky_fsync):
            atomic_write_text(target, "new")
        assert target.read_text() == "new"

    @pytest.mark.asyncio
    async def test_installer_writes_atomically(self, tmp_path: Path) -> None:
        installer, _, _ = _make_installer(tmp_path)
        with patch("gpumod.services.unit_installer.atomic_write_text") as mock_write:
            await installer.ensure_unit_file(_make_service())
        mock_write.assert_called_once()
        assert mock_write.call_args[0][0] == tmp_path / "vllm-chat.service"


class TestDaemonReload:
    """Tests for daemon_reload_if_needed."""

    @pytest.mark.asyncio
    @patch("asyncio.create_subprocess_exec")
    async def test_reloads_when_needed(self, mock_exec: MagicMock, tmp_path: Path) -> None:
        """daemon_reload_if_needed should call systemctl when units were installed."""
        proc = AsyncMock()
        proc.communicate = AsyncMock(return_value=(b"", b""))
        mock_exec.return_value = proc

        installer, _, _ = _make_installer(tmp_path)
        installer._daemon_reload_needed = True

        await installer.daemon_reload_if_needed()

        mock_exec.assert_called_once()
        args = mock_exec.call_args[0]
        assert args == ("systemctl", "--user", "daemon-reload")
        assert not installer._daemon_reload_needed

    @pytest.mark.asyncio
    @patch("asyncio.create_subprocess_exec")
    async def test_skips_reload_when_not_needed(
        self, mock_exec: MagicMock, tmp_path: Path
    ) -> None:
        """daemon_reload_if_needed should not call systemctl when no units were installed."""
        installer, _, _ = _make_installer(tmp_path)
        installer._daemon_reload_needed = False

        await installer.daemon_reload_if_needed()

        mock_exec.assert_not_called()


class TestOwnershipAndShadowing:
    """gpumod-hs69.26: the auto-installer never adopts unowned files and never
    installs a unit that shadows one in another systemd user unit directory.
    """

    _MARKED = "# Managed by gpumod (service: vllm-chat). x\n"
    _BODY = "[Unit]\nDescription=Test\n[Service]\nExecStart=/usr/bin/test\n"

    def _installer(self, tmp_path: Path) -> tuple[UnitFileInstaller, MagicMock]:
        installer, mock_engine, _ = _make_installer(tmp_path)
        mock_engine.render_service_unit = MagicMock(return_value=self._MARKED + self._BODY)
        return installer, mock_engine

    @pytest.mark.asyncio
    async def test_hand_written_file_refused(self, tmp_path: Path) -> None:
        from gpumod.services.unit_ownership import UnitOwnershipError

        installer, _ = self._installer(tmp_path)
        unit_path = tmp_path / "vllm-chat.service"
        unit_path.write_text("[Unit]\nDescription=mine, mentions gpumod\n")
        with pytest.raises(UnitOwnershipError, match="--adopt"):
            await installer.ensure_unit_file(_make_service())
        assert unit_path.read_text() == "[Unit]\nDescription=mine, mentions gpumod\n"
        assert installer._daemon_reload_needed is False

    @pytest.mark.asyncio
    async def test_pre_marker_gpumod_file_auto_adopted(self, tmp_path: Path) -> None:
        installer, _ = self._installer(tmp_path)
        unit_path = tmp_path / "vllm-chat.service"
        unit_path.write_text(self._BODY)  # identical to the render minus the marker
        await installer.ensure_unit_file(_make_service())
        assert unit_path.read_text() == self._MARKED + self._BODY
        assert installer._daemon_reload_needed is True

    @pytest.mark.asyncio
    async def test_dangling_symlink_refused(self, tmp_path: Path) -> None:
        from gpumod.services.unit_ownership import UnitOwnershipError

        installer, _ = self._installer(tmp_path)
        link = tmp_path / "vllm-chat.service"
        link.symlink_to(tmp_path / "gone.service")
        with pytest.raises(UnitOwnershipError):
            await installer.ensure_unit_file(_make_service())
        assert link.is_symlink()
        assert installer._daemon_reload_needed is False

    @pytest.mark.asyncio
    async def test_file_marked_for_other_service_refused(self, tmp_path: Path) -> None:
        from gpumod.services.unit_ownership import UnitOwnershipError

        installer, _ = self._installer(tmp_path)
        unit_path = tmp_path / "vllm-chat.service"
        unit_path.write_text("# Managed by gpumod (service: other). x\n[Unit]\n")
        with pytest.raises(UnitOwnershipError):
            await installer.ensure_unit_file(_make_service())

    @pytest.mark.asyncio
    async def test_shadowing_unit_refused(self, tmp_path: Path) -> None:
        from gpumod.services import unit_ownership
        from gpumod.services.unit_ownership import UnitShadowError

        own, vendor = tmp_path / "own", tmp_path / "vendor"
        vendor.mkdir()
        (vendor / "vllm-chat.service").write_text("[Unit]\n")
        installer, _ = self._installer(own)
        with (
            patch.object(unit_ownership, "unit_search_dirs", return_value=(own, vendor)),
            pytest.raises(UnitShadowError, match="would shadow"),
        ):
            await installer.ensure_unit_file(_make_service())
        assert not (own / "vllm-chat.service").exists()


class TestDaemonReloadHardening:
    """hs69.24 review MINOR-5: daemon-reload uses the systemd env and logs failures."""

    @pytest.mark.asyncio
    async def test_reload_passes_systemd_env(self, tmp_path: Path) -> None:
        proc = AsyncMock(returncode=0)
        proc.communicate = AsyncMock(return_value=(b"", b""))
        env = {"XDG_RUNTIME_DIR": "/run/user/1000", "DBUS_SESSION_BUS_ADDRESS": "x"}
        installer, _, _ = _make_installer(tmp_path)
        installer._daemon_reload_needed = True
        with (
            patch("asyncio.create_subprocess_exec", AsyncMock(return_value=proc)) as mock_exec,
            patch("gpumod.services.unit_installer.get_systemd_env", return_value=env),
        ):
            await installer.daemon_reload_if_needed()
        assert mock_exec.call_args.kwargs["env"] == env

    @pytest.mark.asyncio
    async def test_reload_logs_nonzero_return_code(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        proc = AsyncMock(returncode=1)
        proc.communicate = AsyncMock(return_value=(b"", b"Failed to connect to bus"))
        installer, _, _ = _make_installer(tmp_path)
        installer._daemon_reload_needed = True
        with patch("asyncio.create_subprocess_exec", AsyncMock(return_value=proc)):
            await installer.daemon_reload_if_needed()
        assert "daemon-reload failed" in caplog.text
        assert "Failed to connect to bus" in caplog.text


class TestLifecycleIntegration:
    """Tests that LifecycleManager calls UnitFileInstaller before starting services."""

    @pytest.fixture(autouse=True)
    def _no_host_systemctl(self) -> object:
        """start() reads the raw unit state (gpumod-l3i4); never ask the host's systemctl."""
        with patch(
            "gpumod.services.lifecycle.get_unit_state",
            AsyncMock(return_value="inactive"),
        ) as mocked:
            yield mocked

    @pytest.mark.asyncio
    async def test_lifecycle_calls_ensure_unit_file(self) -> None:
        """LifecycleManager.start should call ensure_unit_file for each service."""
        from gpumod.models import ServiceState, ServiceStatus
        from gpumod.services.lifecycle import LifecycleManager

        # Mock registry
        service = _make_service()
        mock_registry = AsyncMock()
        mock_registry.get = AsyncMock(return_value=service)

        mock_driver = AsyncMock()
        mock_driver.supports_sleep = False
        mock_driver.status = AsyncMock(return_value=ServiceStatus(state=ServiceState.STOPPED))
        mock_driver.start = AsyncMock()
        mock_driver.health_check = AsyncMock(return_value=True)
        mock_registry.get_driver = MagicMock(return_value=mock_driver)

        # Mock unit installer
        mock_installer = AsyncMock()
        mock_installer.ensure_unit_file = AsyncMock()
        mock_installer.daemon_reload_if_needed = AsyncMock()

        mock_db = AsyncMock()
        mock_db.get_setting = AsyncMock(return_value=None)
        lifecycle = LifecycleManager(mock_registry, unit_installer=mock_installer, db=mock_db)
        # Mock preflight to skip VRAM check
        with patch("gpumod.preflight.run_preflight", AsyncMock(return_value=([], False))):
            await lifecycle.start("vllm-chat")

        mock_installer.ensure_unit_file.assert_called_once_with(service)
        mock_installer.daemon_reload_if_needed.assert_called_once()

    @pytest.mark.asyncio
    async def test_lifecycle_reloads_even_when_ensure_unit_file_raises(self) -> None:
        """gpumod-hs69.24 item 4: units already written still get daemon-reload."""
        from gpumod.services.lifecycle import LifecycleManager

        service = _make_service()
        mock_registry = AsyncMock()
        mock_registry.get = AsyncMock(return_value=service)
        mock_installer = AsyncMock()
        mock_installer.ensure_unit_file = AsyncMock(side_effect=ValueError("Unsafe unit name"))
        mock_installer.daemon_reload_if_needed = AsyncMock()
        lifecycle = LifecycleManager(mock_registry, unit_installer=mock_installer, db=AsyncMock())

        with pytest.raises(ValueError, match="Unsafe unit name"):
            await lifecycle.start("vllm-chat")

        mock_installer.daemon_reload_if_needed.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_reload_failure_does_not_mask_original_error(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        """MINOR-5: a failing reload in the cleanup path is logged, not raised."""
        from gpumod.services.lifecycle import LifecycleManager

        mock_registry = AsyncMock()
        mock_registry.get = AsyncMock(return_value=_make_service())
        mock_installer = AsyncMock()
        mock_installer.ensure_unit_file = AsyncMock(side_effect=ValueError("Unsafe unit name"))
        mock_installer.daemon_reload_if_needed = AsyncMock(side_effect=RuntimeError("no bus"))
        lifecycle = LifecycleManager(mock_registry, unit_installer=mock_installer, db=AsyncMock())

        with pytest.raises(ValueError, match="Unsafe unit name"):
            await lifecycle.start("vllm-chat")
        assert "no bus" in caplog.text

    @pytest.mark.asyncio
    async def test_reload_failure_on_success_path_still_raises(self) -> None:
        """Without an in-flight error, a reload failure keeps its old behaviour."""
        from gpumod.services.lifecycle import LifecycleManager

        mock_registry = AsyncMock()
        mock_registry.get = AsyncMock(return_value=_make_service())
        mock_installer = AsyncMock()
        mock_installer.ensure_unit_file = AsyncMock()
        mock_installer.daemon_reload_if_needed = AsyncMock(side_effect=RuntimeError("no bus"))
        lifecycle = LifecycleManager(mock_registry, unit_installer=mock_installer, db=AsyncMock())

        with pytest.raises(RuntimeError, match="no bus"):
            await lifecycle.start("vllm-chat")

    @pytest.mark.asyncio
    async def test_lifecycle_works_without_installer(self) -> None:
        """LifecycleManager.start should work when no installer is provided."""
        from gpumod.models import ServiceState, ServiceStatus
        from gpumod.services.lifecycle import LifecycleManager

        service = _make_service()
        mock_registry = AsyncMock()
        mock_registry.get = AsyncMock(return_value=service)

        mock_driver = AsyncMock()
        mock_driver.supports_sleep = False
        mock_driver.status = AsyncMock(return_value=ServiceStatus(state=ServiceState.STOPPED))
        mock_driver.start = AsyncMock()
        mock_driver.health_check = AsyncMock(return_value=True)
        mock_registry.get_driver = MagicMock(return_value=mock_driver)

        mock_db = AsyncMock()
        mock_db.get_setting = AsyncMock(return_value=None)
        lifecycle = LifecycleManager(mock_registry, db=mock_db)
        # Mock preflight to skip VRAM check
        with patch("gpumod.preflight.run_preflight", AsyncMock(return_value=([], False))):
            await lifecycle.start("vllm-chat")

        # Should not raise — just skips the installer step
        mock_driver.start.assert_called_once()


# ---------------------------------------------------------------------------
# Vulkan binary resolution (gpumod-7gna regression)
# ---------------------------------------------------------------------------

_PRESETS_DIR = Path(__file__).resolve().parents[2] / "presets"
_VULKAN_BIN = "/opt/vulkan-llama/build/bin/llama-server"
_CUDA_BIN = "/usr/local/cuda/llama-server"


def _settings_db(values: dict[str, str]) -> AsyncMock:
    """Mock Database whose ``get_setting`` resolves from *values*."""
    db = AsyncMock()

    async def _get(key: str, default: str | None = None) -> str | None:
        return values.get(key, default)

    db.get_setting = AsyncMock(side_effect=_get)
    return db


async def _render_reranker_unit(db: AsyncMock, tmp_path: Path) -> str:
    """Auto-install the vulkan-backend reranker unit and return its content.

    Exercises the full auto-install path (UnitFileInstaller._build_settings →
    shared binary resolution → real llamacpp.service.j2 render) so a drift in
    the settings builder shows up as a wrong ExecStart.
    """
    loader = PresetLoader(preset_dirs=[_PRESETS_DIR])
    preset = next(p for p in loader.discover_presets() if p.id == "bge-reranker-v2-m3")
    assert preset.unit_vars.get("backend") == "vulkan"
    service = loader.to_service(preset)

    installer = UnitFileInstaller(db=db, template_engine=TemplateEngine(), unit_dir=tmp_path)
    with patch("shutil.which", return_value=None):
        await installer.ensure_unit_file(service)
    return (tmp_path / "bge-reranker-v2-m3.service").read_text()


class TestVulkanBinaryResolution:
    """gpumod-7gna: a vulkan-backend service must render the Vulkan binary.

    Before the fix, ``unit_installer._build_settings`` carried a stale copy of
    the binary-resolution logic that dropped ``llamacpp_vulkan_bin`` and the
    ``GPUMOD_<KEY>`` env precedence, so the auto-installed unit silently fell
    back to the CUDA-only ``llamacpp_bin`` and crash-looped with
    ``invalid device: Vulkan0``.
    """

    @pytest.fixture(autouse=True)
    def _clear_binary_env_vars(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Isolate from an ambient environment that exports GPUMOD_*_BIN."""
        for key in ("GPUMOD_LLAMACPP_BIN", "GPUMOD_LLAMACPP_VULKAN_BIN"):
            monkeypatch.delenv(key, raising=False)

    async def test_env_var_renders_vulkan_execstart(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """GPUMOD_LLAMACPP_VULKAN_BIN wins over the CUDA fallback."""
        monkeypatch.setenv("GPUMOD_LLAMACPP_VULKAN_BIN", _VULKAN_BIN)
        content = await _render_reranker_unit(_settings_db({"llamacpp_bin": _CUDA_BIN}), tmp_path)
        assert f"ExecStart={_VULKAN_BIN}" in content
        assert _CUDA_BIN not in content

    async def test_db_setting_renders_vulkan_execstart(self, tmp_path: Path) -> None:
        """DB ``llamacpp_vulkan_bin`` (env unset) wins over the CUDA fallback."""
        db = _settings_db({"llamacpp_vulkan_bin": _VULKAN_BIN, "llamacpp_bin": _CUDA_BIN})
        content = await _render_reranker_unit(db, tmp_path)
        assert f"ExecStart={_VULKAN_BIN}" in content
        assert _CUDA_BIN not in content

    async def test_vulkan_unset_degrades_to_llamacpp_bin(self, tmp_path: Path) -> None:
        """No vulkan binary anywhere → template falls back to ``llamacpp_bin``.

        This is the DEGRADED path (a CUDA-only binary under a vulkan backend);
        it is documented here, not desired. Guarding it keeps the fallback
        explicit rather than accidental.
        """
        content = await _render_reranker_unit(_settings_db({"llamacpp_bin": _CUDA_BIN}), tmp_path)
        assert f"ExecStart={_CUDA_BIN}" in content
