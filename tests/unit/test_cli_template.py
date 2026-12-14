"""Tests for gpumod.cli_template -- Template CLI commands."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
import typer.testing

from gpumod.cli import app
from gpumod.cli_template import _build_settings, _get_unit_name
from gpumod.models import DriverType, Service

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path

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

    @pytest.fixture(autouse=True)
    def _no_real_systemctl(self) -> Iterator[None]:
        """gpumod-qgh9: never shell out to the host's systemd from these tests.

        Simulates a host without ``systemctl`` (a container, a CI runner without a
        user bus): a test that forgets to stub ``_daemon_reload`` fails everywhere,
        instead of passing on a dev box by running a real ``daemon-reload``.
        """
        with patch(
            "gpumod.cli_template.subprocess.run",
            side_effect=FileNotFoundError(2, "No such file or directory", "systemctl"),
        ):
            yield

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
                patch("gpumod.cli_template._daemon_reload"),
            ):
                result = runner.invoke(app, ["template", "install", "svc-1", "--yes"])

            assert result.exit_code == 0
            unit_file = install_dir / "gpumod-svc-1.service"
            assert unit_file.exists()
            assert unit_file.read_text() == rendered

    def test_template_install_runs_daemon_reload(self) -> None:
        """gpumod-kdz5: writing the file is not installing it.

        systemd executes its CACHED copy of a unit until `systemctl --user daemon-reload`
        runs, and nothing warns. Measured cost 2026-08-22: a preset revision (ctx
        24576->49152, vision removed, -ngl -1 -> 999) was installed and verified correct on
        disk, then the benchmark the next morning still loaded mmproj at n_ctx 24576 — a
        ~30 minute run plus a cluster-mutation window spent measuring the OLD config.
        install-all already reloads; the single-service path silently did not.
        """
        import tempfile
        from pathlib import Path

        svc = _make_service(id="svc-1", unit_name="gpumod-svc-1")
        mock_ctx = _make_mock_context()
        mock_ctx.db.get_service = AsyncMock(return_value=svc)
        rendered = "[Unit]\nDescription=svc-1\n"
        mock_ctx.template_engine.render_service_unit = MagicMock(return_value=rendered)

        with tempfile.TemporaryDirectory() as td:
            with (
                patch("gpumod.cli.create_context", new=AsyncMock(return_value=mock_ctx)),
                patch("gpumod.cli_template._SYSTEMD_UNIT_DIR", Path(td)),
                patch("gpumod.cli_template._daemon_reload") as mock_reload,
            ):
                result = runner.invoke(app, ["template", "install", "svc-1", "--yes"])

            assert result.exit_code == 0
            mock_reload.assert_called_once()

    def test_template_install_without_yes_does_not_daemon_reload(self) -> None:
        """A preview must not touch the user manager — nothing was written to pick up."""
        svc = _make_service(id="svc-1", unit_name="gpumod-svc-1")
        mock_ctx = _make_mock_context()
        mock_ctx.db.get_service = AsyncMock(return_value=svc)
        mock_ctx.template_engine.render_service_unit = MagicMock(
            return_value="[Unit]\nDescription=svc-1\n"
        )

        with (
            patch("gpumod.cli.create_context", new=AsyncMock(return_value=mock_ctx)),
            patch("gpumod.cli_template._daemon_reload") as mock_reload,
        ):
            result = runner.invoke(app, ["template", "install", "svc-1"])

        assert result.exit_code == 0
        mock_reload.assert_not_called()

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
                patch("gpumod.cli_template._daemon_reload"),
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
                patch("gpumod.cli_template._daemon_reload"),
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
# gpumod-hs69.9: unit-name safety (dots allowed, traversal rejected)
# ---------------------------------------------------------------------------


class TestGetUnitNameSafety:
    """systemd unit names permit dots (e.g. preset id ``laguna-s-2.1-q2kxl``),
    but the derived name is also a filename, so path-unsafe forms are rejected.
    """

    @pytest.mark.parametrize(
        ("unit_name", "expected"),
        [
            ("laguna-s-2.1-q2kxl.service", "laguna-s-2.1-q2kxl"),
            ("laguna-s-2.1-q2kxl", "laguna-s-2.1-q2kxl"),
            ("gpumod-svc_1", "gpumod-svc_1"),
            ("model-v1.0.2", "model-v1.0.2"),
        ],
    )
    def test_dotted_names_accepted(self, unit_name: str, expected: str) -> None:
        svc = _make_service(id="svc-1", unit_name=unit_name)
        assert _get_unit_name(svc) == expected

    def test_dotted_service_id_default_accepted(self) -> None:
        svc = _make_service(id="laguna-s-2.1-q2kxl", unit_name=None)
        assert _get_unit_name(svc) == "gpumod-laguna-s-2.1-q2kxl"

    @pytest.mark.parametrize(
        "unit_name",
        [
            ".hidden",
            ".",
            "..",
            "a..b",
            "../evil",
            "a/b",
            "/abs",
            "a\\b",
            "a b",
            "a\nb",
            "trailing-newline\n",
            "a;b",
            "$HOME",
            "a*b",
            ".service",
            # gpumod-hs69.16 review minors
            "trailing-dot.",
            "trailing-dot..service",
            "a\r",
            "a\x00b",
        ],
    )
    def test_unsafe_names_rejected(self, unit_name: str) -> None:
        svc = _make_service(id="svc-1", unit_name=unit_name)
        with pytest.raises(ValueError, match="Unsafe unit name"):
            _get_unit_name(svc)

    def test_install_all_writes_dotted_unit(self) -> None:
        import tempfile
        from pathlib import Path

        svc = _make_service(
            id="laguna-s-2.1-q2kxl",
            unit_name="laguna-s-2.1-q2kxl.service",
            driver=DriverType.LLAMACPP,
        )
        mock_ctx = _make_mock_context()
        mock_ctx.registry = MagicMock()
        mock_ctx.registry.list_all = AsyncMock(return_value=[svc])
        mock_ctx.template_engine.render_service_unit = MagicMock(
            return_value="[Unit]\nDescription=Test\n"
        )

        with tempfile.TemporaryDirectory() as td:
            install_dir = Path(td)
            with (
                patch("gpumod.cli.create_context", new=AsyncMock(return_value=mock_ctx)),
                patch("gpumod.cli_template._SYSTEMD_UNIT_DIR", install_dir),
                patch("gpumod.cli_template._daemon_reload"),
            ):
                result = runner.invoke(app, ["template", "install-all", "--yes"])

            assert result.exit_code == 0, result.output
            assert (install_dir / "laguna-s-2.1-q2kxl.service").exists()


class TestInstallAllSkipsBadServices:
    """gpumod-hs69.16(c): one bad service is reported and skipped, the rest are
    installed, and the command exits non-zero at the end.
    """

    @staticmethod
    def _ctx(services: list[Service]) -> MagicMock:
        mock_ctx = _make_mock_context()
        mock_ctx.registry = MagicMock()
        mock_ctx.registry.list_all = AsyncMock(return_value=services)
        mock_ctx.template_engine.render_service_unit = MagicMock(
            return_value="[Unit]\nDescription=Test\n"
        )
        return mock_ctx

    def _invoke(self, mock_ctx: MagicMock, install_dir: Path, *args: str) -> typer.testing.Result:
        with (
            patch("gpumod.cli.create_context", new=AsyncMock(return_value=mock_ctx)),
            patch("gpumod.cli_template._SYSTEMD_UNIT_DIR", install_dir),
            patch("gpumod.cli_template._daemon_reload") as mock_reload,
        ):
            result = runner.invoke(app, ["template", "install-all", *args])
        self.reload_calls = mock_reload.call_count
        return result

    def test_unsafe_unit_name_skipped_others_installed(self, tmp_path: Path) -> None:
        good1 = _make_service(id="svc-a", unit_name="svc-a.service")
        bad = _make_service(id="svc-bad", unit_name="../evil.service")
        good2 = _make_service(id="svc-b", unit_name="svc-b.service")
        install_dir = tmp_path / "units"

        result = self._invoke(self._ctx([good1, bad, good2]), install_dir, "--yes")

        assert result.exit_code == 1, result.output
        assert (install_dir / "svc-a.service").exists()
        assert (install_dir / "svc-b.service").exists()
        assert not (tmp_path / "evil.service").exists()
        assert "svc-bad" in result.output
        assert "skipped" in result.output.lower()
        assert self.reload_calls == 1  # installed units still get reloaded

    def test_render_failure_skipped_others_installed(self, tmp_path: Path) -> None:
        good = _make_service(id="svc-a", unit_name="svc-a.service")
        broken = _make_service(id="svc-broken", unit_name="svc-broken.service")
        mock_ctx = self._ctx([broken, good])

        def _render(service: Service, *_: object, **__: object) -> str:
            if service.id == "svc-broken":
                msg = "missing unit_vars.model_path"
                raise ValueError(msg)
            return "[Unit]\nDescription=Test\n"

        mock_ctx.template_engine.render_service_unit = MagicMock(side_effect=_render)

        result = self._invoke(mock_ctx, tmp_path, "--yes")

        assert result.exit_code == 1, result.output
        assert (tmp_path / "svc-a.service").exists()
        assert not (tmp_path / "svc-broken.service").exists()
        assert "svc-broken" in result.output
        assert "missing unit_vars.model_path" in result.output

    def test_all_good_exits_zero(self, tmp_path: Path) -> None:
        good = _make_service(id="svc-a", unit_name="svc-a.service")
        result = self._invoke(self._ctx([good]), tmp_path, "--yes")
        assert result.exit_code == 0, result.output
        assert "skipped" not in result.output.lower()

    def test_dry_run_reports_bad_service_and_exits_nonzero(self, tmp_path: Path) -> None:
        good = _make_service(id="svc-a", unit_name="svc-a.service")
        bad = _make_service(id="svc-bad", unit_name="../evil.service")

        result = self._invoke(self._ctx([good, bad]), tmp_path)

        assert result.exit_code == 1, result.output
        assert "svc-a" in result.output
        assert "svc-bad" in result.output
        assert not list(tmp_path.iterdir())  # dry-run writes nothing

    def test_all_skipped_does_not_claim_reload(self, tmp_path: Path) -> None:
        # gpumod-hs69.24 item 5: no "daemon-reload done" when nothing was installed.
        bad = _make_service(id="svc-bad", unit_name="../evil.service")
        result = self._invoke(self._ctx([bad]), tmp_path, "--yes")
        assert result.exit_code == 1
        assert "daemon-reload done" not in result.output
        assert "no unit files installed" in result.output.lower()
        assert self.reload_calls == 0

    def test_install_all_writes_atomically(self, tmp_path: Path) -> None:
        good = _make_service(id="svc-a", unit_name="svc-a.service")
        with patch("gpumod.cli_template.atomic_write_text") as mock_write:
            result = self._invoke(self._ctx([good]), tmp_path, "--yes")
        assert result.exit_code == 0, result.output
        mock_write.assert_called_once()
        assert mock_write.call_args[0][0] == tmp_path / "svc-a.service"

    def test_json_marks_skipped_service(self, tmp_path: Path) -> None:
        good = _make_service(id="svc-a", unit_name="svc-a.service")
        bad = _make_service(id="svc-bad", unit_name="../evil.service")

        result = self._invoke(self._ctx([good, bad]), tmp_path, "--yes", "--json")

        assert result.exit_code == 1, result.output
        parsed = json.loads(result.output)
        by_id = {item["service_id"]: item for item in parsed}
        assert "path" in by_id["svc-a"]
        assert by_id["svc-bad"]["skipped"] is True
        assert "Unsafe unit name" in by_id["svc-bad"]["error"]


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


class TestInstallOwnershipAndShadowing:
    """gpumod-hs69.26: install / install-all overwrite only gpumod's own unit
    files (marker for the same service, or identical to the render minus the
    marker); taking over anything else needs an explicit, per-service --adopt
    (or --adopt-all), is reported as "Adopted" and backs up the old file.
    Units that would shadow another unit are never installed.
    """

    _BODY = "[Unit]\nDescription=Test\n"

    @classmethod
    def _rendered(cls, service_id: str) -> str:
        return f"# Managed by gpumod (service: {service_id}). x\n{cls._BODY}"

    def _ctx(self, services: list[Service]) -> MagicMock:
        mock_ctx = _make_mock_context()
        mock_ctx.registry = MagicMock()
        mock_ctx.registry.list_all = AsyncMock(return_value=services)
        mock_ctx.db.get_service = AsyncMock(return_value=services[0])
        mock_ctx.template_engine.render_service_unit = MagicMock(
            side_effect=lambda svc, *_a, **_k: self._rendered(svc.id)
        )
        return mock_ctx

    def _invoke(self, mock_ctx: MagicMock, install_dir: Path, *args: str) -> typer.testing.Result:
        with (
            patch("gpumod.cli.create_context", new=AsyncMock(return_value=mock_ctx)),
            patch("gpumod.cli_template._SYSTEMD_UNIT_DIR", install_dir),
            patch("gpumod.cli_template._daemon_reload"),
        ):
            return runner.invoke(app, ["template", *args])

    @staticmethod
    def _svcs(*ids: str) -> list[Service]:
        return [_make_service(id=i, unit_name=f"{i}.service") for i in ids]

    def test_install_all_refuses_hand_written_file(self, tmp_path: Path) -> None:
        (tmp_path / "svc-a.service").write_text("[Unit]\nDescription=mine\n")
        result = self._invoke(self._ctx(self._svcs("svc-a")), tmp_path, "install-all", "--yes")
        assert result.exit_code == 1, result.output
        assert "gpumod template install svc-a --yes --adopt" in result.output
        assert "install-all --adopt" not in result.output
        assert (tmp_path / "svc-a.service").read_text() == "[Unit]\nDescription=mine\n"

    def test_install_all_adopt_is_per_service(self, tmp_path: Path) -> None:
        (tmp_path / "svc-a.service").write_text("[Unit]\nDescription=mine-a\n")
        (tmp_path / "code-server.service").write_text("[Unit]\nDescription=keep me\n")
        ctx = self._ctx(self._svcs("svc-a", "code-server"))
        result = self._invoke(ctx, tmp_path, "install-all", "--yes", "--adopt", "svc-a")
        assert result.exit_code == 1, result.output  # code-server still refused
        assert (tmp_path / "svc-a.service").read_text() == self._rendered("svc-a")
        assert (tmp_path / "code-server.service").read_text() == "[Unit]\nDescription=keep me\n"
        assert f"Adopted (overwrote unmarked file): {tmp_path / 'svc-a.service'}" in result.output
        assert (
            tmp_path / "svc-a.service.gpumod-bak"
        ).read_text() == "[Unit]\nDescription=mine-a\n"

    def test_install_all_adopt_repeatable(self, tmp_path: Path) -> None:
        for i in ("svc-a", "svc-b"):
            (tmp_path / f"{i}.service").write_text(f"[Unit]\nDescription={i}\n")
        ctx = self._ctx(self._svcs("svc-a", "svc-b"))
        result = self._invoke(
            ctx, tmp_path, "install-all", "--yes", "--adopt", "svc-a", "--adopt", "svc-b"
        )
        assert result.exit_code == 0, result.output
        assert (tmp_path / "svc-b.service.gpumod-bak").exists()

    def test_install_all_adopt_unknown_id_is_an_error(self, tmp_path: Path) -> None:
        ctx = self._ctx(self._svcs("svc-a"))
        result = self._invoke(ctx, tmp_path, "install-all", "--yes", "--adopt", "nope")
        assert result.exit_code == 1, result.output
        assert "nope" in result.output
        assert list(tmp_path.iterdir()) == []

    def test_install_all_json_marks_adopted(self, tmp_path: Path) -> None:
        (tmp_path / "svc-a.service").write_text("[Unit]\nDescription=mine\n")
        ctx = self._ctx(self._svcs("svc-a"))
        result = self._invoke(ctx, tmp_path, "install-all", "--yes", "--json", "--adopt", "svc-a")
        assert result.exit_code == 0, result.output
        item = json.loads(result.output)[0]
        assert item["adopted"] is True
        assert item["backup"].endswith("svc-a.service.gpumod-bak")

    def test_adopt_all_dry_run_lists_files_and_writes_nothing(self, tmp_path: Path) -> None:
        (tmp_path / "svc-a.service").write_text("[Unit]\nDescription=mine\n")
        (tmp_path / "svc-b.service").write_text(self._rendered("svc-b"))  # already ours
        result = self._invoke(
            self._ctx(self._svcs("svc-a", "svc-b")), tmp_path, "install-all", "--adopt-all"
        )
        assert result.exit_code == 0, result.output
        assert "Will adopt" in result.output
        assert str(tmp_path / "svc-a.service") in result.output
        assert str(tmp_path / "svc-b.service") not in result.output.split("Will adopt", 1)[1]
        assert (tmp_path / "svc-a.service").read_text() == "[Unit]\nDescription=mine\n"
        assert not (tmp_path / "svc-a.service.gpumod-bak").exists()

    def test_adopt_all_with_yes_adopts_and_backs_up(self, tmp_path: Path) -> None:
        for i in ("svc-a", "svc-b"):
            (tmp_path / f"{i}.service").write_text(f"[Unit]\nDescription={i}\n")
        result = self._invoke(
            self._ctx(self._svcs("svc-a", "svc-b")),
            tmp_path,
            "install-all",
            "--yes",
            "--adopt-all",
        )
        assert result.exit_code == 0, result.output
        assert "Will adopt" in result.output
        for i in ("svc-a", "svc-b"):
            assert (tmp_path / f"{i}.service").read_text() == self._rendered(i)
            assert (tmp_path / f"{i}.service.gpumod-bak").exists()

    def test_install_all_auto_adopts_pre_marker_gpumod_file(self, tmp_path: Path) -> None:
        (tmp_path / "svc-a.service").write_text(self._BODY)
        result = self._invoke(self._ctx(self._svcs("svc-a")), tmp_path, "install-all", "--yes")
        assert result.exit_code == 0, result.output
        assert (tmp_path / "svc-a.service").read_text() == self._rendered("svc-a")
        assert "Adopted" not in result.output  # provably ours: no explicit adoption
        assert not (tmp_path / "svc-a.service.gpumod-bak").exists()

    def test_install_all_refuses_file_marked_for_other_service(self, tmp_path: Path) -> None:
        (tmp_path / "svc-a.service").write_text(self._rendered("svc-b"))
        result = self._invoke(self._ctx(self._svcs("svc-a")), tmp_path, "install-all", "--yes")
        assert result.exit_code == 1, result.output
        assert (tmp_path / "svc-a.service").read_text() == self._rendered("svc-b")

    def test_install_single_refuses_then_adopts_with_backup(self, tmp_path: Path) -> None:
        (tmp_path / "svc-a.service").write_text("[Unit]\nDescription=mine\n")
        ctx = self._ctx(self._svcs("svc-a"))
        refused = self._invoke(ctx, tmp_path, "install", "svc-a", "--yes")
        assert refused.exit_code == 1
        assert "gpumod template install svc-a --yes --adopt" in refused.output
        adopted = self._invoke(
            self._ctx(self._svcs("svc-a")), tmp_path, "install", "svc-a", "--yes", "--adopt"
        )
        assert adopted.exit_code == 0, adopted.output
        assert "Adopted (overwrote unmarked file)" in adopted.output
        assert (tmp_path / "svc-a.service").read_text() == self._rendered("svc-a")
        assert (tmp_path / "svc-a.service.gpumod-bak").read_text() == "[Unit]\nDescription=mine\n"

    def test_install_all_skips_shadowing_unit(self, tmp_path: Path) -> None:
        from gpumod.services import unit_ownership

        own, vendor = tmp_path / "own", tmp_path / "vendor"
        own.mkdir()
        vendor.mkdir()
        (vendor / "pipewire.service").write_text("[Unit]\n")
        with patch.object(unit_ownership, "unit_search_dirs", return_value=(own, vendor)):
            result = self._invoke(self._ctx(self._svcs("pipewire")), own, "install-all", "--yes")
        assert result.exit_code == 1, result.output
        assert "would shadow" in result.output
        assert not (own / "pipewire.service").exists()


class TestEveryShippedIdIsInstallable:
    """Guard: no preset or REGISTRY id may be un-installable (gpumod-7jl1).

    install-all is the mandatory acceptance gate for template-touching
    tickets. An id that cannot become a unit name silently voids that gate.
    """

    def test_every_preset_id_yields_a_valid_unit_name(self) -> None:
        from pathlib import Path

        import yaml

        from gpumod.cli_template import _get_unit_name

        presets_dir = Path(__file__).resolve().parents[2] / "presets"
        ids = [
            yaml.safe_load(p.read_text())["id"]
            for p in sorted(presets_dir.rglob("*.yaml"))
            if yaml.safe_load(p.read_text()) and "id" in yaml.safe_load(p.read_text())
        ]
        assert ids, "no presets found — the guard would be vacuous"
        for preset_id in ids:
            _get_unit_name(_make_service(id=preset_id, unit_name=None))

    def test_every_registry_id_yields_a_valid_unit_name(self) -> None:
        from gpumod.benchmarks.model_registry import REGISTRY
        from gpumod.cli_template import _get_unit_name

        for spec in REGISTRY.values():
            _get_unit_name(_make_service(id=spec.service_id, unit_name=None))


class TestInstallAllResilience:
    """install-all must report EVERY failure, not abort on the first.

    An acceptance gate that stops at the first bad entry renders no later
    service and therefore provides zero coverage — the exact latent-preset-bug
    class it exists to catch.
    """

    def test_one_bad_service_does_not_stop_the_others(self) -> None:
        import tempfile
        from pathlib import Path

        good1 = _make_service(id="good-1", unit_name="gpumod-good-1")
        bad = _make_service(id="bad", unit_name="../../../tmp/evil")
        good2 = _make_service(id="good-2", unit_name="gpumod-good-2")
        mock_ctx = _make_mock_context()
        mock_ctx.registry = MagicMock()
        mock_ctx.registry.list_all = AsyncMock(return_value=[good1, bad, good2])
        mock_ctx.template_engine.render_service_unit = MagicMock(return_value="[Unit]\n")

        with tempfile.TemporaryDirectory() as td:
            install_dir = Path(td)
            with (
                patch("gpumod.cli.create_context", new=AsyncMock(return_value=mock_ctx)),
                patch("gpumod.cli_template._SYSTEMD_UNIT_DIR", install_dir),
                patch("gpumod.cli_template._daemon_reload"),
            ):
                result = runner.invoke(app, ["template", "install-all", "--yes"])

            # The service AFTER the bad one must still have been written.
            assert (install_dir / "gpumod-good-1.service").exists()
            assert (install_dir / "gpumod-good-2.service").exists()
        assert result.exit_code != 0, "any failure must make install-all exit non-zero"
        assert "bad" in result.output

    def test_render_failure_is_collected_not_raised(self) -> None:
        import tempfile
        from pathlib import Path

        good = _make_service(id="good-1", unit_name="gpumod-good-1")
        boom = _make_service(id="boom", unit_name="gpumod-boom")
        mock_ctx = _make_mock_context()
        mock_ctx.registry = MagicMock()
        mock_ctx.registry.list_all = AsyncMock(return_value=[boom, good])

        def _render(service: object, *a: object, **k: object) -> str:
            if getattr(service, "id", "") == "boom":
                raise RuntimeError("missing unit_vars.model_path")
            return "[Unit]\n"

        mock_ctx.template_engine.render_service_unit = MagicMock(side_effect=_render)

        with tempfile.TemporaryDirectory() as td:
            install_dir = Path(td)
            with (
                patch("gpumod.cli.create_context", new=AsyncMock(return_value=mock_ctx)),
                patch("gpumod.cli_template._SYSTEMD_UNIT_DIR", install_dir),
                patch("gpumod.cli_template._daemon_reload"),
            ):
                result = runner.invoke(app, ["template", "install-all", "--yes"])

            assert (install_dir / "gpumod-good-1.service").exists()
        assert result.exit_code != 0
        assert "boom" in result.output

    def test_dry_run_reports_bad_name_instead_of_aborting(self) -> None:
        good = _make_service(id="good-1", unit_name="gpumod-good-1")
        bad = _make_service(id="bad", unit_name="foo/bar")
        mock_ctx = _make_mock_context()
        mock_ctx.registry = MagicMock()
        mock_ctx.registry.list_all = AsyncMock(return_value=[bad, good])

        with patch("gpumod.cli.create_context", new=AsyncMock(return_value=mock_ctx)):
            result = runner.invoke(app, ["template", "install-all"])

        assert "good-1" in result.output
        assert "bad" in result.output
        assert result.exit_code != 0
