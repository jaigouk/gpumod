"""MCP server systemd unit self-installer (gpumod-xbx).

Provides functions to auto-detect the gpumod installation paths,
render a systemd user unit file for the MCP server, and install it.

Usage::

    gpumod install-server          # install to ~/.config/systemd/user/
    gpumod install-server --dry-run  # print rendered unit without writing
"""

from __future__ import annotations

import sys
from pathlib import Path

from jinja2 import Environment, FileSystemLoader

from gpumod.services.unit_installer import atomic_write_text
from gpumod.services.unit_ownership import (
    WriteDecision,
    backup_unit_file,
    check_can_write,
    check_not_shadowing,
    user_unit_dir,
)

_TEMPLATES_DIR = Path(__file__).parent.parent / "templates" / "systemd"
_UNIT_NAME = "gpumod-mcp.service"
# gpumod-hs69.26: one shared helper for every unit writer.
_SYSTEMD_UNIT_DIR = user_unit_dir()


def detect_server_paths() -> dict[str, str]:
    """Auto-detect python binary, venv bin dir, and project working directory.

    Returns
    -------
    dict
        Keys: ``python_bin``, ``venv_bin``, ``working_dir``.
    """
    python_bin = sys.executable
    venv_bin = str(Path(python_bin).parent)

    # Walk up from this file to find the project root (contains pyproject.toml).
    current = Path(__file__).resolve().parent
    for ancestor in [current, *current.parents]:
        if (ancestor / "pyproject.toml").exists():
            working_dir = str(ancestor)
            break
    else:
        # Fallback: use the venv's parent (common layout: project/.venv/bin/python)
        working_dir = str(Path(venv_bin).parent.parent)

    return {
        "python_bin": python_bin,
        "venv_bin": venv_bin,
        "working_dir": working_dir,
    }


def render_mcp_unit(
    *,
    python_bin: str,
    venv_bin: str,
    working_dir: str,
    transport: str | None = None,
    host: str | None = None,
    port: int | None = None,
) -> str:
    """Render the MCP server systemd unit file from the Jinja2 template.

    Parameters
    ----------
    python_bin:
        Absolute path to the Python interpreter.
    venv_bin:
        Absolute path to the venv bin directory.
    working_dir:
        Absolute path to the project working directory.
    transport:
        MCP transport protocol. Defaults to "streamable-http" via
        the Jinja2 template default.
    host:
        Host to bind to. Defaults to "127.0.0.1" via template default.
    port:
        Port to bind to. Defaults to 8808 via template default.

    Returns
    -------
    str
        The rendered systemd unit file content.
    """
    env = Environment(  # noqa: S701 — not user-facing, trusted templates only
        loader=FileSystemLoader(str(_TEMPLATES_DIR)),
        keep_trailing_newline=True,
    )
    template = env.get_template("mcp-server.service.j2")

    context: dict[str, str | int] = {
        "python_bin": python_bin,
        "venv_bin": venv_bin,
        "working_dir": working_dir,
    }
    if transport is not None:
        context["transport"] = transport
    if host is not None:
        context["host"] = host
    if port is not None:
        context["port"] = port

    return template.render(**context)


def install_server_unit(  # noqa: PLR0913
    *,
    python_bin: str,
    venv_bin: str,
    working_dir: str,
    transport: str | None = None,
    host: str | None = None,
    port: int | None = None,
    unit_dir: Path | None = None,
    dry_run: bool = False,
    adopt: bool = False,
) -> Path | None:
    """Render and install the MCP server systemd unit file.

    Parameters
    ----------
    python_bin, venv_bin, working_dir, transport, host, port:
        Forwarded to :func:`render_mcp_unit`.
    unit_dir:
        Target directory for the unit file. Defaults to
        ``~/.config/systemd/user/``.
    dry_run:
        If True, render but do not write the file (no checks run).
    adopt:
        Take over an existing ``gpumod-mcp.service`` that gpumod cannot prove
        it wrote (no marker, and not identical to the current render minus the
        marker). Maps to ``gpumod install-server --adopt``.

    Raises
    ------
    UnitShadowError
        A ``gpumod-mcp.service`` exists in another systemd user unit directory.
    UnitOwnershipError
        The existing unit file is not gpumod's and *adopt* is False.

    Returns
    -------
    Path or None
        The path to the written unit file, or None if dry_run.
    """
    rendered = render_mcp_unit(
        python_bin=python_bin,
        venv_bin=venv_bin,
        working_dir=working_dir,
        transport=transport,
        host=host,
        port=port,
    )

    if dry_run:
        return None

    target_dir = unit_dir or _SYSTEMD_UNIT_DIR
    unit_path = target_dir / _UNIT_NAME
    # gpumod-hs69.29: same rules as the service unit writers (hs69.26).
    check_not_shadowing(_UNIT_NAME, own_dir=target_dir)
    decision = check_can_write(
        unit_path, rendered, adopt=adopt, adopt_command="gpumod install-server --adopt"
    )
    target_dir.mkdir(parents=True, exist_ok=True)
    if decision is WriteDecision.ADOPTED:
        backup_unit_file(unit_path)
    atomic_write_text(unit_path, rendered)
    return unit_path
