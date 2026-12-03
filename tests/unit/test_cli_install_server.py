"""gpumod-hs69.29 (CLI half): ``gpumod install-server --adopt`` + clean refusals.

The library side (``install_server_unit(adopt=...)``, ownership/shadow checks)
is tested in tests/unit/test_mcp_installer.py. Here the installer is patched:
nothing is written and systemctl is never run (``--no-reload``).
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
import typer.testing

from gpumod.cli import app
from gpumod.services.unit_ownership import UnitOwnershipError, UnitShadowError

runner = typer.testing.CliRunner()

_PATHS = {
    "python_bin": "/opt/gpumod/bin/python",
    "venv_bin": "/opt/gpumod/bin",
    "working_dir": "/opt/gpumod",
}


def _invoke(args: list[str], install: MagicMock) -> typer.testing.Result:
    with (
        patch("gpumod.services.mcp_installer.detect_server_paths", return_value=_PATHS),
        patch("gpumod.services.mcp_installer.install_server_unit", new=install),
    ):
        return runner.invoke(app, ["install-server", "--no-reload", *args])


def test_adopt_defaults_to_false() -> None:
    install = MagicMock(return_value=Path("/opt/gpumod/unit/gpumod-mcp.service"))

    result = _invoke([], install)

    assert result.exit_code == 0, result.output
    assert install.call_args.kwargs["adopt"] is False


def test_adopt_flag_is_passed_through() -> None:
    install = MagicMock(return_value=Path("/opt/gpumod/unit/gpumod-mcp.service"))

    result = _invoke(["--adopt"], install)

    assert result.exit_code == 0, result.output
    assert install.call_args.kwargs["adopt"] is True


@pytest.mark.parametrize(
    "error",
    [
        UnitOwnershipError("existing gpumod-mcp.service is not gpumod's; use --adopt"),
        UnitShadowError("would shadow /etc/systemd/user/gpumod-mcp.service"),
    ],
)
def test_refusal_is_a_clean_error_with_exit_1(error: Exception) -> None:
    result = _invoke([], MagicMock(side_effect=error))

    assert result.exit_code == 1
    assert result.exception is None or isinstance(result.exception, SystemExit)
    out = " ".join(result.output.split())
    assert "Error:" in out
    assert str(error) in out
    assert "Traceback" not in result.output
