"""UnitFileInstaller — auto-installs systemd user unit files before service start.

When the lifecycle manager starts a service, the unit file must exist under
``~/.config/systemd/user/``.  This class checks for the file and renders it
from the template engine if it is missing, removing the need for a manual
``gpumod template install`` step.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import os
import stat
import tempfile
from typing import TYPE_CHECKING, Any

from gpumod.services.systemd import get_systemd_env
from gpumod.services.unit_ownership import (
    _read_exact,
    check_can_write,
    check_not_shadowing,
    user_unit_dir,
)
from gpumod.validation import safe_unit_stem

if TYPE_CHECKING:
    from pathlib import Path

    from gpumod.db import Database
    from gpumod.models import Service
    from gpumod.templates.engine import TemplateEngine

logger = logging.getLogger(__name__)

_SYSTEMD_UNIT_DIR = user_unit_dir()


def _current_umask() -> int:
    """Return the process umask without changing it.

    Reads ``/proc/self/status`` (Linux): the ``os.umask`` set-and-restore
    fallback briefly changes the process-wide umask, which is racy because
    this module writes from worker threads.
    """
    try:
        with open("/proc/self/status", encoding="ascii") as status:
            for line in status:
                if line.startswith("Umask:"):
                    return int(line.split()[1], 8)
    except (OSError, ValueError, IndexError):
        pass
    mask = os.umask(0o077)
    os.umask(mask)
    return mask


def _target_mode(path: Path) -> int:
    """Mode for a (re)written unit file.

    An existing regular file keeps its current mode, so a 0600 unit holding a
    token in an ``Environment=`` line stays 0600. Otherwise (new file, or a
    symlink, which is replaced rather than followed) use ``0o666 & ~umask``.
    """
    try:
        st = path.lstat()
    except FileNotFoundError:
        st = None
    if st is not None and stat.S_ISREG(st.st_mode):
        return stat.S_IMODE(st.st_mode)
    return 0o666 & ~_current_umask()


def atomic_write_text(path: Path, text: str) -> None:
    """Write *text* to *path* atomically (gpumod-hs69.24).

    Writes a temp file in the same directory, then ``os.replace`` swaps it in,
    so systemd (or a concurrent reader) never sees a half-written unit file.

    - Mode: see :func:`_target_mode` (never wider than the existing file or
      the umask allows); applied with ``fchmod`` before the file is closed.
    - Symlinks: if *path* is a symlink, the link itself is replaced by a
      regular file; the file it pointed to is never written.
    - The temp name uses a short fixed prefix, so any name that fits the
      directory (e.g. a 245-char unit stem + ``.service``) can be written.
    - On any failure the temp file is removed and an existing *path* is left
      untouched.
    - Durability (gpumod-t90k): the temp file is fsynced before the replace
      and the directory after it, so a host crash cannot leave a zero-length
      file in place of the old one.
    """
    mode = _target_mode(path)
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=".gpumod-", suffix=".tmp")
    try:
        try:
            fh = os.fdopen(fd, "w", encoding="utf-8")
        except BaseException:
            os.close(fd)
            raise
        with fh:
            os.fchmod(fh.fileno(), mode)
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_name, path)
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(tmp_name)
        raise
    _fsync_dir(path.parent)


def _fsync_dir(directory: Path) -> None:
    """Make a rename in *directory* durable; filesystems that refuse are ignored."""
    try:
        dir_fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
    except OSError:
        return
    try:
        with contextlib.suppress(OSError):
            os.fsync(dir_fd)
    finally:
        os.close(dir_fd)


async def _build_settings(db: Database) -> dict[str, str]:
    """Build a settings dict from DB settings for template rendering.

    Delegates binary resolution to the shared
    :func:`gpumod.binary_settings.resolve_binary_settings` so auto-installed
    units get the same content as manually installed ones and the two render
    paths cannot drift (gpumod-7gna).
    """
    from gpumod.binary_settings import resolve_binary_settings

    settings: dict[str, str] = {}
    for key in ("user", "cuda_devices", "working_dir"):
        val: str | None = await db.get_setting(key)
        if val is not None:
            settings[key] = val

    settings.update(await resolve_binary_settings(db))
    return settings


class UnitFileInstaller:
    """Checks for and auto-installs systemd user unit files.

    Parameters
    ----------
    db:
        Database for reading settings.
    template_engine:
        Template engine for rendering unit files.
    unit_dir:
        Target directory for unit files.  Defaults to
        ``~/.config/systemd/user/``.
    """

    def __init__(
        self,
        db: Database,
        template_engine: TemplateEngine,
        *,
        unit_dir: Path | None = None,
    ) -> None:
        self._db = db
        self._template_engine = template_engine
        self._unit_dir = unit_dir or _SYSTEMD_UNIT_DIR
        self._daemon_reload_needed = False

    async def ensure_unit_file(self, service: Service) -> None:
        """Install or update the unit file for *service*.

        Compares the existing unit file content (if any) with the newly
        rendered content. Only writes if the file is missing or changed.

        After installing or updating, marks that a ``systemctl --user daemon-reload``
        is needed (batched until :meth:`daemon_reload_if_needed`).
        """
        if not service.unit_name:
            return

        # gpumod-hs69.16: same name-safety rule as `gpumod template install`;
        # raises ValueError before anything is rendered or written.
        # gpumod-hs69.24: the file name is always "<validated stem>.service", so
        # a unit_name like "default.target" can never overwrite a real target.
        unit_path = self._unit_dir / f"{safe_unit_stem(service.unit_name)}.service"

        # Always render to compare content
        settings = await _build_settings(self._db)
        unit_vars: dict[str, Any] | None = service.extra_config.get("unit_vars")

        try:
            rendered = self._template_engine.render_service_unit(
                service,
                settings,
                unit_vars=unit_vars,
            )
        except Exception:
            logger.exception(
                "Failed to render unit file for service %r",
                service.id,
            )
            return

        # gpumod-hs69.26: never install a unit that would shadow a same-named
        # unit in another systemd user directory (checked on every start, so
        # a vendor unit installed later is caught too).
        await asyncio.to_thread(
            check_not_shadowing, f"{unit_path.stem}.service", own_dir=self._unit_dir
        )

        # Check if file exists and compare content. lexists, not exists: a
        # dangling symlink must reach check_can_write and be refused.
        if await asyncio.to_thread(os.path.lexists, unit_path):
            if not unit_path.is_symlink():
                existing = await asyncio.to_thread(_read_exact, unit_path)
                if existing == rendered:
                    # Content unchanged, no action needed
                    return
            # gpumod-hs69.26: only overwrite a file gpumod provably wrote; the
            # auto-installer never adopts (that needs `template install --adopt`).
            await asyncio.to_thread(check_can_write, unit_path, rendered, adopt=False)
            logger.info(
                "Unit file %s changed, regenerating for service %r",
                unit_path,
                service.id,
            )
        else:
            logger.info(
                "Unit file %s missing, auto-installing for service %r",
                unit_path,
                service.id,
            )

        # Write new or updated content
        await asyncio.to_thread(self._unit_dir.mkdir, parents=True, exist_ok=True)
        await asyncio.to_thread(atomic_write_text, unit_path, rendered)
        self._daemon_reload_needed = True
        logger.info("Installed unit file: %s", unit_path)

    async def daemon_reload_if_needed(self) -> None:
        """Run ``systemctl --user daemon-reload`` if any units were installed."""
        if not self._daemon_reload_needed:
            return

        proc = await asyncio.create_subprocess_exec(
            "systemctl",
            "--user",
            "daemon-reload",
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            env=get_systemd_env(),
        )
        _, stderr_bytes = await proc.communicate()
        self._daemon_reload_needed = False
        if proc.returncode:
            logger.warning(
                "systemctl --user daemon-reload failed (exit %s): %s",
                proc.returncode,
                (stderr_bytes or b"").decode(errors="replace").strip(),
            )
            return
        logger.info("Ran systemctl --user daemon-reload")
