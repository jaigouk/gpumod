"""Unit-file ownership and shadow checks (gpumod-hs69.26).

Two rules keep gpumod from clobbering units it does not own:

1. **Ownership.** Every unit template's first line is the marker
   ``# Managed by gpumod (service: <id>) ...``. gpumod overwrites an existing
   unit file only if it can prove it wrote it *for this service*: the file's
   marker names the same service id as the render; or the file is
   byte-identical to the current render with the marker line removed (a gpumod
   file written before the marker existed; adopted automatically). Anything
   else needs explicit adoption (``gpumod template install <id> --adopt``,
   ``install-all --adopt <id>`` or ``install-all --adopt-all``), which backs up
   the old file to ``<name>.gpumod-bak`` first. systemd ignores that suffix.
2. **Shadowing.** A unit in the user config dir takes precedence over a
   same-named unit in any other user unit directory (``/usr/lib/systemd/user``
   and friends), so gpumod refuses to install ``<id>.service`` when such a unit
   exists. A preset id like ``pipewire`` would otherwise silently replace the
   real ``pipewire.service``.
"""

from __future__ import annotations

import enum
import functools
import logging
import os
import re
import shutil
import subprocess
from pathlib import Path

from gpumod.services.systemd import get_systemd_env

logger = logging.getLogger(__name__)

MARKER_PREFIX = "# Managed by gpumod"
# Strict: the exact prefix, then the service id the file belongs to.
_MARKER_RE = re.compile(r"^# Managed by gpumod \(service: (?P<id>[^)]+)\)")

BACKUP_SUFFIX = ".gpumod-bak"

_SYSTEMD_ANALYZE_TIMEOUT_S = 3.0
# Fallback when `systemd-analyze --user unit-paths` is unavailable; mirrors
# systemd's user unit search path. $XDG_CONFIG_DIRS, $XDG_DATA_DIRS and
# $XDG_RUNTIME_DIR entries are added at runtime.
_STATIC_USER_UNIT_DIRS: tuple[str, ...] = (
    "/etc/systemd/user",
    "/run/systemd/user",
    "~/.local/share/systemd/user",
    "/usr/local/share/systemd/user",
    "/usr/share/systemd/user",
    "/usr/local/lib/systemd/user",
    "/usr/lib/systemd/user",
    "/lib/systemd/user",
)
_RUNTIME_UNIT_SUBDIRS: tuple[str, ...] = (
    "user",
    "transient",
    "generator",
    "generator.early",
    "generator.late",
)


class UnitOwnershipError(ValueError):
    """An existing unit file is not provably gpumod's; refuse to overwrite it."""


class UnitShadowError(ValueError):
    """Installing the unit would shadow a unit in another systemd directory."""


class WriteDecision(enum.StrEnum):
    """Why a unit file may be written (returned by :func:`check_can_write`)."""

    NEW = "new"  # no file yet
    OWNED = "owned"  # marker names this service
    AUTO_ADOPTED = "auto-adopted"  # identical to the render minus the marker
    ADOPTED = "adopted"  # explicit adoption: back the old file up first


# ---------------------------------------------------------------------------
# Unit directory
# ---------------------------------------------------------------------------


def user_unit_dir() -> Path:
    """The systemd user config unit dir gpumod writes to.

    ``$XDG_CONFIG_HOME/systemd/user`` when ``XDG_CONFIG_HOME`` is an absolute
    path (as systemd itself requires), otherwise ``~/.config/systemd/user``.
    Shared by every unit writer.
    """
    config_home = os.environ.get("XDG_CONFIG_HOME", "")
    base = Path(config_home) if os.path.isabs(config_home) else Path.home() / ".config"
    return base / "systemd" / "user"


# ---------------------------------------------------------------------------
# Ownership
# ---------------------------------------------------------------------------


def marker_service_id(text: str) -> str | None:
    """Service id from the first-line marker, or None if *text* is unmarked."""
    match = _MARKER_RE.match(text.split("\n", 1)[0])
    return match.group("id") if match else None


def is_gpumod_managed(text: str) -> bool:
    """True if *text* starts with a well-formed gpumod marker line."""
    return marker_service_id(text) is not None


def strip_marker(text: str) -> str:
    """Return *text* without its leading marker line (unchanged if unmarked)."""
    if is_gpumod_managed(text):
        return text.split("\n", 1)[1] if "\n" in text else ""
    return text


def _read_exact(path: Path) -> str:
    """Read without newline translation, so comparisons are byte-exact."""
    with open(path, encoding="utf-8", errors="surrogateescape", newline="") as fh:
        return fh.read()


def check_can_write(
    path: Path, rendered: str, *, adopt: bool, adopt_command: str | None = None
) -> WriteDecision:
    """Decide whether gpumod may write *rendered* to *path*.

    Returns the :class:`WriteDecision`; on ``ADOPTED`` the caller must back the
    old file up (:func:`backup_unit_file`) before writing. A symlink (dangling
    or not) is never gpumod's, so it needs *adopt*.

    *adopt_command* is the command suggested in the refusal (default:
    ``gpumod template install <id> --yes --adopt``).

    Raises:
        UnitOwnershipError: The file is not provably gpumod's for this
            service and *adopt* is False.
    """
    if not os.path.lexists(path):
        return WriteDecision.NEW
    service_id = marker_service_id(rendered)
    if not path.is_symlink():
        existing = _read_exact(path)
        existing_id = marker_service_id(existing)
        if existing_id is not None and existing_id == service_id:
            return WriteDecision.OWNED
        if existing == strip_marker(rendered):
            return WriteDecision.AUTO_ADOPTED
    if adopt:
        return WriteDecision.ADOPTED
    hint = service_id or "<service-id>"
    command = adopt_command or f"gpumod template install {hint} --yes --adopt"
    msg = (
        f"Refusing to overwrite {path}: it is not managed by gpumod for this "
        f"service (no '{MARKER_PREFIX} (service: {hint})' marker line and it "
        "does not match the current template). If gpumod wrote it with an older "
        "template, or you want gpumod to take it over (the old file is backed up "
        f"to *{BACKUP_SUFFIX}), run `{command}`."
    )
    raise UnitOwnershipError(msg)


def backup_unit_file(path: Path) -> Path:
    """Copy *path* to ``<name>.gpumod-bak`` (never overwriting an older backup).

    The first free name of ``.gpumod-bak``, ``.gpumod-bak.1``, ... is used. A
    symlink is copied as a symlink. systemd ignores these suffixes, so a
    backup is never loaded as a unit.
    """
    candidate = path.with_name(path.name + BACKUP_SUFFIX)
    n = 0
    while os.path.lexists(candidate):
        n += 1
        candidate = path.with_name(f"{path.name}{BACKUP_SUFFIX}.{n}")
    if path.is_symlink():
        candidate.symlink_to(os.readlink(path))
    else:
        shutil.copy2(path, candidate)
    return candidate


# ---------------------------------------------------------------------------
# Shadowing
# ---------------------------------------------------------------------------


def _env_dirs(var: str, default: str, suffix: str) -> list[str]:
    value = os.environ.get(var) or default
    return [f"{d}/{suffix}" for d in value.split(":") if d]


def _static_search_dirs() -> tuple[Path, ...]:
    dirs = [
        *_env_dirs("XDG_CONFIG_DIRS", "/etc/xdg", "systemd/user"),
        *_STATIC_USER_UNIT_DIRS,
        *_env_dirs("XDG_DATA_DIRS", "/usr/local/share:/usr/share", "systemd/user"),
    ]
    runtime = os.environ.get("XDG_RUNTIME_DIR", "")
    if os.path.isabs(runtime):
        dirs.extend(f"{runtime}/systemd/{sub}" for sub in _RUNTIME_UNIT_SUBDIRS)
    return tuple(dict.fromkeys(Path(d).expanduser() for d in dirs))


@functools.cache
def _systemd_analyze_dirs() -> tuple[Path, ...]:
    """``systemd-analyze --user unit-paths``, cached only on success.

    ``functools.cache`` does not cache exceptions, so a failure (or empty
    output, raised as ``ValueError``) is retried on the next call.
    """
    proc = subprocess.run(
        ["systemd-analyze", "--user", "unit-paths"],  # noqa: S607 - resolved via PATH
        capture_output=True,
        text=True,
        timeout=_SYSTEMD_ANALYZE_TIMEOUT_S,
        check=True,
        env=get_systemd_env(),
    )
    dirs = tuple(Path(line.strip()) for line in proc.stdout.splitlines() if line.strip())
    if not dirs:
        msg = "systemd-analyze returned no unit paths"
        raise ValueError(msg)
    return dirs


def unit_search_dirs() -> tuple[Path, ...] | None:
    """User unit search directories.

    Prefers ``systemd-analyze --user unit-paths`` (short timeout; a successful
    result is cached once per process); falls back to a static list plus
    ``$XDG_CONFIG_DIRS``, ``$XDG_DATA_DIRS`` and ``$XDG_RUNTIME_DIR`` entries.
    Returns None if both fail.
    """
    try:
        return _systemd_analyze_dirs()
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        logger.debug("systemd-analyze --user unit-paths failed: %s", exc)
    try:
        return _static_search_dirs()
    except Exception:
        logger.warning("Could not determine systemd user unit directories", exc_info=True)
        return None


def check_not_shadowing(unit_name: str, *, own_dir: Path) -> None:
    """Raise :class:`UnitShadowError` if *unit_name* exists in another user unit dir.

    Only *own_dir* (where gpumod writes) and its ``.control`` sibling are
    ignored. If the search directories cannot be determined, log a warning and
    skip the check.
    """
    dirs = unit_search_dirs()
    if dirs is None:
        logger.warning("shadow check skipped for %s: unit directories unknown", unit_name)
        return
    own = own_dir.expanduser().resolve()
    ignored = {own, own.with_name(own.name + ".control")}
    for directory in dirs:
        if directory.expanduser().resolve() in ignored:
            continue
        candidate = directory / unit_name
        if not os.path.lexists(candidate):
            continue
        ours = own_dir / unit_name
        if ours.is_file() and not ours.is_symlink() and is_gpumod_managed(_read_exact(ours)):
            msg = f"{ours} currently overrides {candidate}; remove it or rename the preset."
        else:
            msg = (
                f"Refusing to install {unit_name}: it would shadow {candidate}. "
                "Rename the preset id."
            )
        raise UnitShadowError(msg)
