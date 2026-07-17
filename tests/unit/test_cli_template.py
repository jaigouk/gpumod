"""Tests for gpumod.cli_template -- Template CLI commands."""

from __future__ import annotations

import json
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
import typer.testing

from gpumod.cli import app
from gpumod.cli_template import _build_settings
from gpumod.models import DriverType, Service

runner = typer.testing.CliRunner()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_service(
    *,
    id: str = "svc-1",
    name: str = "Test vLLM",
    driver: DriverType = DriverType.VLLM,
    port: int | None = 8000,
    vram_mb: int = 4096,
    unit_name: str | None = None,
) -> Service:
    return Service(
        id=id, name=name, driver=driver, port=port, vram_mb=vram_mb, unit_name=unit_name
    )


def _make_mock_context() -> MagicMock:
    ctx = MagicMock()
    ctx.template_engine = MagicMock()
    ctx.template_engine.available_templates = MagicMock(return_value=[])
    ctx.template_engine.render = MagicMock(return_value="")
    ctx.template_engine.render_service_unit = MagicMock(return_value="")
    ctx.db = MagicMock()
    ctx.db.get_service = AsyncMock(return_value=None)
    ctx.db.get_setting = AsyncMock(return_value=None)
    ctx.db.close = AsyncMock()
    ctx.preset_loader = MagicMock()
    ctx.preset_loader.discover_presets = MagicMock(return_value=[])
    return ctx


# ---------------------------------------------------------------------------
# template list tests
# ---------------------------------------------------------------------------


class TestTemplateList:
    """Tests for `gpumod template list` command."""

    def test_template_list_shows_available_templates(self) -> None:
        mock_ctx = _make_mock_context()
        mock_ctx.template_engine.available_templates = MagicMock(
            return_value=["vllm.service.j2", "llamacpp.service.j2"]
        )

        with patch("gpumod.cli.create_context", new=AsyncMock(return_value=mock_ctx)):
            result = runner.invoke(app, ["template", "list"])

        assert result.exit_code == 0
        assert "vllm.service.j2" in result.output
        assert "llamacpp.service.j2" in result.output

    def test_template_list_json_flag(self) -> None:
        mock_ctx = _make_mock_context()
        mock_ctx.template_engine.available_templates = MagicMock(
            return_value=["vllm.service.j2", "llamacpp.service.j2"]
        )

        with patch("gpumod.cli.create_context", new=AsyncMock(return_value=mock_ctx)):
            result = runner.invoke(app, ["template", "list", "--json"])

        assert result.exit_code == 0
        parsed = json.loads(result.output)
        assert isinstance(parsed, list)
        assert "vllm.service.j2" in parsed
        assert "llamacpp.service.j2" in parsed

    def test_template_list_empty_shows_message(self) -> None:
        mock_ctx = _make_mock_context()
        mock_ctx.template_engine.available_templates = MagicMock(return_value=[])

        with patch("gpumod.cli.create_context", new=AsyncMock(return_value=mock_ctx)):
            result = runner.invoke(app, ["template", "list"])

        assert result.exit_code == 0
        assert "no templates" in result.output.lower()


# ---------------------------------------------------------------------------
# template show tests
# ---------------------------------------------------------------------------


class TestTemplateShow:
    """Tests for `gpumod template show <template_name>` command."""

    def test_template_show_renders_named_template(self) -> None:
        mock_ctx = _make_mock_context()
        mock_ctx.template_engine.render = MagicMock(return_value="[Unit]\nDescription=Test Unit\n")

        with patch("gpumod.cli.create_context", new=AsyncMock(return_value=mock_ctx)):
            result = runner.invoke(app, ["template", "show", "vllm.service.j2"])

        assert result.exit_code == 0
        mock_ctx.template_engine.render.assert_called_once()
        assert "vllm.service.j2" in str(mock_ctx.template_engine.render.call_args)

    def test_template_show_not_found_shows_error(self) -> None:
        from jinja2.exceptions import TemplateNotFound

        mock_ctx = _make_mock_context()
        mock_ctx.template_engine.render = MagicMock(side_effect=TemplateNotFound("nonexistent.j2"))

        with patch("gpumod.cli.create_context", new=AsyncMock(return_value=mock_ctx)):
            result = runner.invoke(app, ["template", "show", "nonexistent.j2"])

        assert result.exit_code != 0  # gpumod-p2gj: error_handler propagates exit code 1
        assert "error" in result.output.lower() or "not found" in result.output.lower()

    def test_template_show_json_flag(self) -> None:
        mock_ctx = _make_mock_context()
        mock_ctx.template_engine.render = MagicMock(return_value="[Unit]\nDescription=Test\n")

        with patch("gpumod.cli.create_context", new=AsyncMock(return_value=mock_ctx)):
            result = runner.invoke(app, ["template", "show", "vllm.service.j2", "--json"])

        assert result.exit_code == 0
        parsed = json.loads(result.output)
        assert "template_name" in parsed
        assert "rendered" in parsed
        assert parsed["template_name"] == "vllm.service.j2"


# ---------------------------------------------------------------------------
# template generate tests
# ---------------------------------------------------------------------------


class TestTemplateGenerate:
    """Tests for `gpumod template generate <service_id>` command."""

    def test_template_generate_renders_service_unit(self) -> None:
        svc = _make_service(id="svc-1", name="Test vLLM", port=8000)
        mock_ctx = _make_mock_context()
        mock_ctx.db.get_service = AsyncMock(return_value=svc)
        mock_ctx.template_engine.render_service_unit = MagicMock(
            return_value="[Unit]\nDescription=svc-1\n[Service]\nExecStart=/usr/bin/vllm\n"
        )

        with patch("gpumod.cli.create_context", new=AsyncMock(return_value=mock_ctx)):
            result = runner.invoke(app, ["template", "generate", "svc-1"])

        assert result.exit_code == 0
        mock_ctx.template_engine.render_service_unit.assert_called_once()
        assert "[Unit]" in result.output or "svc-1" in result.output

    def test_template_generate_for_service_id(self) -> None:
        svc = _make_service(id="my-vllm", name="My vLLM Service")
        mock_ctx = _make_mock_context()
        mock_ctx.db.get_service = AsyncMock(return_value=svc)
        mock_ctx.template_engine.render_service_unit = MagicMock(
            return_value="[Unit]\nDescription=my-vllm\n"
        )

        with patch("gpumod.cli.create_context", new=AsyncMock(return_value=mock_ctx)):
            result = runner.invoke(app, ["template", "generate", "my-vllm"])

        assert result.exit_code == 0
        # Verify the service was looked up from DB
        mock_ctx.db.get_service.assert_awaited_once_with("my-vllm")
        # Verify the engine was called with the looked-up service
        call_args = mock_ctx.template_engine.render_service_unit.call_args
        assert call_args[0][0] == svc or call_args[1].get("service") == svc

    def test_template_generate_json_flag(self) -> None:
        svc = _make_service(id="svc-1")
        mock_ctx = _make_mock_context()
        mock_ctx.db.get_service = AsyncMock(return_value=svc)
        mock_ctx.template_engine.render_service_unit = MagicMock(
            return_value="[Unit]\nDescription=svc-1\n"
        )

        with patch("gpumod.cli.create_context", new=AsyncMock(return_value=mock_ctx)):
            result = runner.invoke(app, ["template", "generate", "svc-1", "--json"])

        assert result.exit_code == 0
        parsed = json.loads(result.output)
        assert "service_id" in parsed
        assert "rendered" in parsed
        assert parsed["service_id"] == "svc-1"

    def test_template_generate_service_not_found(self) -> None:
        mock_ctx = _make_mock_context()
        mock_ctx.db.get_service = AsyncMock(return_value=None)

        with patch("gpumod.cli.create_context", new=AsyncMock(return_value=mock_ctx)):
            result = runner.invoke(app, ["template", "generate", "missing"])

        assert result.exit_code != 0  # gpumod-p2gj: error_handler propagates exit code 1
        assert "error" in result.output.lower() or "not found" in result.output.lower()

    def test_template_generate_with_output_file(self, tmp_path: object) -> None:
        """--output writes rendered unit to a file."""
        import tempfile
        from pathlib import Path

        svc = _make_service(id="svc-1")
        mock_ctx = _make_mock_context()
        mock_ctx.db.get_service = AsyncMock(return_value=svc)
        rendered = "[Unit]\nDescription=svc-1\n[Service]\nExecStart=/usr/bin/vllm\n"
        mock_ctx.template_engine.render_service_unit = MagicMock(return_value=rendered)

        with tempfile.TemporaryDirectory() as td:
            outfile = Path(td) / "test.service"
            with patch("gpumod.cli.create_context", new=AsyncMock(return_value=mock_ctx)):
                result = runner.invoke(
                    app, ["template", "generate", "svc-1", "--output", str(outfile)]
                )

            assert result.exit_code == 0
            assert outfile.exists()
            assert outfile.read_text() == rendered


# ---------------------------------------------------------------------------
# template install tests
# ---------------------------------------------------------------------------


class TestTemplateInstall:
    """Tests for `gpumod template install <service_id>` command."""

    def test_template_install_writes_unit_file(self) -> None:
        import tempfile
        from pathlib import Path

        svc = _make_service(id="svc-1", unit_name="gpumod-svc-1")
        mock_ctx = _make_mock_context()
        mock_ctx.db.get_service = AsyncMock(return_value=svc)
        rendered = "[Unit]\nDescription=svc-1\n[Service]\nExecStart=/usr/bin/vllm\n"
        mock_ctx.template_engine.render_service_unit = MagicMock(return_value=rendered)

        with tempfile.TemporaryDirectory() as td:
            install_dir = Path(td)
            with (
                patch("gpumod.cli.create_context", new=AsyncMock(return_value=mock_ctx)),
                patch(
                    "gpumod.cli_template._SYSTEMD_UNIT_DIR",
                    install_dir,
                ),
            ):
                result = runner.invoke(app, ["template", "install", "svc-1", "--yes"])

            assert result.exit_code == 0
            unit_file = install_dir / "gpumod-svc-1.service"
            assert unit_file.exists()
            assert unit_file.read_text() == rendered

    def test_template_install_requires_confirmation(self) -> None:
        svc = _make_service(id="svc-1", unit_name="gpumod-svc-1")
        mock_ctx = _make_mock_context()
        mock_ctx.db.get_service = AsyncMock(return_value=svc)
        rendered = "[Unit]\nDescription=svc-1\n"
        mock_ctx.template_engine.render_service_unit = MagicMock(return_value=rendered)

        with patch("gpumod.cli.create_context", new=AsyncMock(return_value=mock_ctx)):
            # Without --yes flag: shows rendered but does NOT write
            result = runner.invoke(app, ["template", "install", "svc-1"])

        assert result.exit_code == 0
        # Should show the rendered unit in preview
        assert "[Unit]" in result.output or "rendered" in result.output.lower()
        # Should indicate confirmation is needed
        assert "yes" in result.output.lower() or "confirm" in result.output.lower()

    def test_template_install_rejects_unsafe_paths(self) -> None:
        svc = _make_service(id="svc-1", unit_name="../../../tmp/evil")
        mock_ctx = _make_mock_context()
        mock_ctx.db.get_service = AsyncMock(return_value=svc)
        rendered = "[Unit]\nDescription=svc-1\n"
        mock_ctx.template_engine.render_service_unit = MagicMock(return_value=rendered)

        with patch("gpumod.cli.create_context", new=AsyncMock(return_value=mock_ctx)):
            result = runner.invoke(app, ["template", "install", "svc-1", "--yes"])

        assert result.exit_code != 0  # gpumod-p2gj: error_handler propagates exit code 1
        # Should show a security error
        assert "error" in result.output.lower() or "unsafe" in result.output.lower()

    def test_template_install_service_not_found(self) -> None:
        mock_ctx = _make_mock_context()
        mock_ctx.db.get_service = AsyncMock(return_value=None)

        with patch("gpumod.cli.create_context", new=AsyncMock(return_value=mock_ctx)):
            result = runner.invoke(app, ["template", "install", "missing", "--yes"])

        assert result.exit_code != 0  # gpumod-p2gj: error_handler propagates exit code 1
        assert "error" in result.output.lower() or "not found" in result.output.lower()

    def test_template_install_strips_service_suffix_from_unit_name(self) -> None:
        """When unit_name includes .service suffix, strip it to avoid duplication."""
        import tempfile
        from pathlib import Path

        svc = _make_service(id="svc-1", unit_name="devstral-small-2.service")
        mock_ctx = _make_mock_context()
        mock_ctx.db.get_service = AsyncMock(return_value=svc)
        rendered = "[Unit]\nDescription=Devstral\n"
        mock_ctx.template_engine.render_service_unit = MagicMock(return_value=rendered)

        with tempfile.TemporaryDirectory() as td:
            install_dir = Path(td)
            with (
                patch("gpumod.cli.create_context", new=AsyncMock(return_value=mock_ctx)),
                patch(
                    "gpumod.cli_template._SYSTEMD_UNIT_DIR",
                    install_dir,
                ),
            ):
                result = runner.invoke(app, ["template", "install", "svc-1", "--yes"])

            assert result.exit_code == 0
            # Should be devstral-small-2.service, NOT devstral-small-2.service.service
            unit_file = install_dir / "devstral-small-2.service"
            assert unit_file.exists()
            assert not (install_dir / "devstral-small-2.service.service").exists()

    def test_template_install_user_level_unit_dir(self) -> None:
        """Unit files should be installed to ~/.config/systemd/user/ by default."""
        from pathlib import Path

        from gpumod.cli_template import _SYSTEMD_UNIT_DIR

        assert Path.home() / ".config" / "systemd" / "user" == _SYSTEMD_UNIT_DIR

    def test_template_install_default_unit_name(self) -> None:
        """When service has no unit_name, use gpumod-{service_id} as default."""
        import tempfile
        from pathlib import Path

        svc = _make_service(id="svc-1", unit_name=None)
        mock_ctx = _make_mock_context()
        mock_ctx.db.get_service = AsyncMock(return_value=svc)
        rendered = "[Unit]\nDescription=svc-1\n"
        mock_ctx.template_engine.render_service_unit = MagicMock(return_value=rendered)

        with tempfile.TemporaryDirectory() as td:
            install_dir = Path(td)
            with (
                patch("gpumod.cli.create_context", new=AsyncMock(return_value=mock_ctx)),
                patch(
                    "gpumod.cli_template._SYSTEMD_UNIT_DIR",
                    install_dir,
                ),
            ):
                result = runner.invoke(app, ["template", "install", "svc-1", "--yes"])

            assert result.exit_code == 0
            unit_file = install_dir / "gpumod-svc-1.service"
            assert unit_file.exists()


# ---------------------------------------------------------------------------
# template install-all tests
# ---------------------------------------------------------------------------


class TestTemplateInstallAll:
    """Tests for `gpumod template install-all` command."""

    def test_install_all_dry_run_without_yes(self) -> None:
        """Without --yes: prints dry-run summary listing services, does not write."""
        svc1 = _make_service(id="svc-1", unit_name="gpumod-svc-1")
        svc2 = _make_service(id="svc-2", unit_name="gpumod-svc-2", driver=DriverType.LLAMACPP)
        mock_ctx = _make_mock_context()
        mock_ctx.registry = MagicMock()
        mock_ctx.registry.list_all = AsyncMock(return_value=[svc1, svc2])

        with patch("gpumod.cli.create_context", new=AsyncMock(return_value=mock_ctx)):
            result = runner.invoke(app, ["template", "install-all"])

        assert result.exit_code == 0
        # Should show the services that would be installed
        assert "svc-1" in result.output
        assert "svc-2" in result.output

    def test_install_all_with_yes_writes_files(self) -> None:
        """With --yes: renders all services, writes unit files, daemon-reloads."""
        import tempfile
        from pathlib import Path

        svc1 = _make_service(id="svc-1", unit_name="gpumod-svc-1")
        svc2 = _make_service(id="svc-2", unit_name="gpumod-svc-2", driver=DriverType.LLAMACPP)
        mock_ctx = _make_mock_context()
        mock_ctx.registry = MagicMock()
        mock_ctx.registry.list_all = AsyncMock(return_value=[svc1, svc2])
        mock_ctx.template_engine.render_service_unit = MagicMock(
            return_value="[Unit]\nDescription=Test\n"
        )

        with tempfile.TemporaryDirectory() as td:
            install_dir = Path(td)
            with (
                patch("gpumod.cli.create_context", new=AsyncMock(return_value=mock_ctx)),
                patch("gpumod.cli_template._SYSTEMD_UNIT_DIR", install_dir),
                patch("gpumod.cli_template._daemon_reload") as mock_reload,
            ):
                result = runner.invoke(app, ["template", "install-all", "--yes"])

            assert result.exit_code == 0
            assert (install_dir / "gpumod-svc-1.service").exists()
            assert (install_dir / "gpumod-svc-2.service").exists()
            mock_reload.assert_called_once()

    def test_install_all_json_output(self) -> None:
        """With --json: outputs structured JSON."""
        svc1 = _make_service(id="svc-1", unit_name="gpumod-svc-1")
        mock_ctx = _make_mock_context()
        mock_ctx.registry = MagicMock()
        mock_ctx.registry.list_all = AsyncMock(return_value=[svc1])

        with patch("gpumod.cli.create_context", new=AsyncMock(return_value=mock_ctx)):
            result = runner.invoke(app, ["template", "install-all", "--json"])

        assert result.exit_code == 0
        parsed = json.loads(result.output)
        assert isinstance(parsed, list)
        assert any("svc-1" in str(item) for item in parsed)

    def test_install_all_empty_registry(self) -> None:
        """When no services are registered, install-all reports nothing to do."""
        mock_ctx = _make_mock_context()
        mock_ctx.registry = MagicMock()
        mock_ctx.registry.list_all = AsyncMock(return_value=[])

        with patch("gpumod.cli.create_context", new=AsyncMock(return_value=mock_ctx)):
            result = runner.invoke(app, ["template", "install-all", "--yes"])

        assert result.exit_code == 0
        assert "no services" in result.output.lower() or result.output.strip() == ""


# ---------------------------------------------------------------------------
# _build_settings tests
# ---------------------------------------------------------------------------


class TestBuildSettings:
    """Tests for _build_settings binary auto-detection."""

    @pytest.fixture(autouse=True)
    def _clear_binary_env_vars(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Isolate from the ambient environment.

        _build_settings now honours GPUMOD_<KEY> env vars at top precedence, so a
        machine that exports one (e.g. GPUMOD_LLAMACPP_BIN — exactly this feature's
        users) would otherwise leak into the auto-detect/DB tests. Tests that need
        an env var set it explicitly via monkeypatch after this clears the slate.
        """
        for key in (
            "GPUMOD_VLLM_BIN",
            "GPUMOD_LLAMACPP_BIN",
            "GPUMOD_LLAMACPP_VULKAN_BIN",
            "GPUMOD_UVICORN_BIN",
            "GPUMOD_GPUMOD_BIN",
        ):
            monkeypatch.delenv(key, raising=False)

    @pytest.fixture
    def mock_ctx(self) -> MagicMock:
        ctx = MagicMock()
        ctx.db = MagicMock()
        ctx.db.get_setting = AsyncMock(return_value=None)
        return ctx

    async def test_auto_detects_vllm_binary(self, mock_ctx: MagicMock) -> None:
        """When vllm_bin is not configured, resolve it via shutil.which."""
        with patch("shutil.which", return_value="/usr/local/bin/vllm"):
            settings = await _build_settings(mock_ctx)
        assert settings["vllm_bin"] == "/usr/local/bin/vllm"

    async def test_auto_detects_llamacpp_binary(self, mock_ctx: MagicMock) -> None:
        """When llamacpp_bin is not configured, resolve it via shutil.which."""
        with patch(
            "shutil.which",
            side_effect=lambda name: "/usr/bin/llama-server" if name == "llama-server" else None,
        ):
            settings = await _build_settings(mock_ctx)
        assert settings["llamacpp_bin"] == "/usr/bin/llama-server"

    async def test_auto_detects_uvicorn_binary(self, mock_ctx: MagicMock) -> None:
        """When uvicorn_bin is not configured, resolve it via shutil.which."""
        with patch(
            "shutil.which",
            side_effect=lambda name: "/opt/venv/bin/uvicorn" if name == "uvicorn" else None,
        ):
            settings = await _build_settings(mock_ctx)
        assert settings["uvicorn_bin"] == "/opt/venv/bin/uvicorn"

    async def test_explicit_setting_overrides_auto_detection(self, mock_ctx: MagicMock) -> None:
        """Explicit DB settings take precedence over shutil.which."""

        async def _get_setting(key: str) -> str | None:
            if key == "vllm_bin":
                return "/custom/path/vllm"
            return None

        mock_ctx.db.get_setting = AsyncMock(side_effect=_get_setting)
        with patch("shutil.which", return_value="/wrong/path/vllm"):
            settings = await _build_settings(mock_ctx)
        assert settings["vllm_bin"] == "/custom/path/vllm"

    async def test_missing_binary_omitted_from_settings(self, mock_ctx: MagicMock) -> None:
        """When a binary is not found, it should not appear in settings."""
        with patch("shutil.which", return_value=None):
            settings = await _build_settings(mock_ctx)
        assert "vllm_bin" not in settings
        assert "llamacpp_bin" not in settings
        assert "uvicorn_bin" not in settings

    async def test_env_var_overrides_llamacpp_bin(
        self, mock_ctx: MagicMock, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """GPUMOD_LLAMACPP_BIN env var takes precedence over shutil.which.

        NVIDIA and AMD/Vulkan builds live at different, host-specific paths that
        cannot be committed to a public preset — the operator points at them via
        env var (gpumod-u4u0).
        """
        monkeypatch.setenv("GPUMOD_LLAMACPP_BIN", "/opt/cuda-llama/llama-server")
        with patch("shutil.which", return_value="/usr/bin/llama-server"):
            settings = await _build_settings(mock_ctx)
        assert settings["llamacpp_bin"] == "/opt/cuda-llama/llama-server"

    async def test_env_var_sets_llamacpp_vulkan_bin(
        self, mock_ctx: MagicMock, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """GPUMOD_LLAMACPP_VULKAN_BIN provides the Vulkan/AMD build path.

        There is no PATH fallback for the Vulkan build (it is a separate build
        dir, not a distinctly-named binary), so it comes only from env or DB.
        """
        monkeypatch.setenv(
            "GPUMOD_LLAMACPP_VULKAN_BIN", "/opt/vulkan-llama/build/bin/llama-server"
        )
        with patch("shutil.which", return_value=None):
            settings = await _build_settings(mock_ctx)
        assert settings["llamacpp_vulkan_bin"] == "/opt/vulkan-llama/build/bin/llama-server"

    async def test_env_var_beats_db_setting(
        self, mock_ctx: MagicMock, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Env var wins over an explicit DB setting for the same key."""

        async def _get_setting(key: str) -> str | None:
            if key == "llamacpp_bin":
                return "/db/path/llama-server"
            return None

        mock_ctx.db.get_setting = AsyncMock(side_effect=_get_setting)
        monkeypatch.setenv("GPUMOD_LLAMACPP_BIN", "/env/path/llama-server")
        with patch("shutil.which", return_value=None):
            settings = await _build_settings(mock_ctx)
        assert settings["llamacpp_bin"] == "/env/path/llama-server"

    async def test_llamacpp_vulkan_bin_omitted_when_unset(self, mock_ctx: MagicMock) -> None:
        """No env var, no DB setting, no PATH fallback → key absent (not 'llama-server')."""
        with patch("shutil.which", return_value=None):
            settings = await _build_settings(mock_ctx)
        assert "llamacpp_vulkan_bin" not in settings
