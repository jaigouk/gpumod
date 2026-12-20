"""Shared binary-path resolution for systemd unit rendering (gpumod-7gna).

Both the manual installer (``cli_template._build_settings``) and the
auto-installer (``services.unit_installer._build_settings``) resolve binary
paths through :func:`resolve_binary_settings` so the two render paths cannot
drift. Before this existed the auto-installer carried its own stale copy that
dropped ``llamacpp_vulkan_bin``/``whisper_bin`` and the ``GPUMOD_<KEY>`` env
precedence, silently reverting Vulkan sidecars to the CUDA-only binary.
"""

from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from gpumod.db import Database

# DB/env setting key -> PATH name to auto-detect. ``None`` means there is no
# PATH fallback: the build is a host-specific build dir, not a distinctly-named
# binary, so the value comes only from env or DB (gpumod-u4u0). This keeps host
# paths out of committed public presets.
_BINARY_KEYS: dict[str, str | None] = {
    "vllm_bin": "vllm",
    "llamacpp_bin": "llama-server",
    "llamacpp_vulkan_bin": None,
    "whisper_bin": "whisper-server",
    "uvicorn_bin": "uvicorn",
    # gpumod-ecr: needed by systemd ExecStartPre hooks to call back into
    # `gpumod preflight ram --service-id <id>` for direct-start safety.
    "gpumod_bin": "gpumod",
}


class BinaryResolutionError(RuntimeError):
    """A command a generated unit must exec cannot be resolved to an absolute path."""


def absolutize_binary(value: str, *, setting_key: str) -> str:
    """Return an ABSOLUTE path for a command a generated unit will exec.

    k3s-setup-4zva: systemd USER units must carry absolute ExecStart /
    ExecStartPre paths. A bare command name resolves against the user
    manager's PATH at START time, and the D-Bus-activated manager does not
    inherit the login shell's PATH (~/.local/bin) — so bare names fail with
    203/EXEC "Unable to locate executable" after a reboot. Values that are
    already absolute pass through unchanged; bare names go through
    ``shutil.which``. An unresolvable binary raises BinaryResolutionError
    (fail loud) instead of silently emitting a name that breaks later.
    """
    if os.path.isabs(value):
        return value
    resolved = shutil.which(value)
    if resolved:
        if not os.path.isabs(resolved):
            # k3s-setup-4zva WH hardening: ``shutil.which('./vllm')`` returns
            # ``'./vllm'`` unchanged — a relative path with a slash passes the
            # ``resolved`` check above and would be written into ExecStart
            # verbatim, breaking at unit-load/manager-start time (and baking
            # the generation-time CWD into the unit). Fail loud; never
            # silently ``Path.resolve()`` — the unit must not depend on the
            # CWD the generator happened to run from.
            raise BinaryResolutionError(
                f"cannot use {setting_key}={value!r}: shutil.which returned the RELATIVE "
                f"path {resolved!r}. Relative paths (even ./-style) fail at unit-load — "
                "the D-Bus-activated user manager has no CWD to resolve them against, so "
                "the unit's ExecStart would break. Fix: set "
                f"GPUMOD_{setting_key.upper()}=/full/path/to/{value} or an absolute path "
                f"in the preset's unit_vars.{setting_key}."
            )
        return resolved
    raise BinaryResolutionError(
        f"cannot resolve {setting_key}={value!r}: not found on PATH and not an absolute path. "
        "Generated systemd user units need absolute ExecStart/ExecStartPre paths — a bare "
        "command name fails with 203/EXEC after a reboot because the D-Bus-activated user "
        f"manager does not inherit the login PATH. Fix: install {value!r} on PATH, set "
        f"GPUMOD_{setting_key.upper()}=/full/path/to/{value}, or use an absolute path in "
        f"the preset's unit_vars.{setting_key}."
    )


def gpumod_self_path() -> str | None:
    """Absolute path of the running ``gpumod`` console script, if present.

    The console script lives in the same scripts directory as the running
    interpreter (``sys.executable``'s parent) — that is where pip/uv installs
    it — so this works even when PATH is minimal (k3s-setup-4zva).
    """
    candidate = Path(sys.executable).parent / "gpumod"
    if candidate.is_file() and os.access(candidate, os.X_OK):
        return str(candidate)
    return None


async def resolve_binary_settings(db: Database) -> dict[str, Any]:
    """Resolve binary paths for template rendering.

    Precedence, highest first:
      1. ``GPUMOD_<KEY>`` environment variable (host-specific override; e.g.
         NVIDIA and AMD/Vulkan llama.cpp builds live at different,
         non-committable paths)
      2. explicit DB setting
      3. ``shutil.which(<PATH name>)`` auto-detection (only when a PATH name
         exists)
    """
    settings: dict[str, Any] = {}
    for setting_key, binary_name in _BINARY_KEYS.items():
        env_val = os.environ.get(f"GPUMOD_{setting_key.upper()}")
        if env_val:
            settings[setting_key] = env_val
            continue
        val = await db.get_setting(setting_key)
        if val is not None:
            settings[setting_key] = val
        elif binary_name is not None:
            resolved = shutil.which(binary_name)
            if resolved:
                settings[setting_key] = resolved

    # gpumod-jvzz: expose the per-host llama.cpp build-tag map (and its file
    # path, for the loud unknown-tag error) to the llamacpp template so the
    # tag lookup in unit_vars.llamacpp_bin_tag happens at the single shared
    # resolution point both render paths already delegate to (gpumod-7gna
    # anti-drift). An empty map means a tagged preset fails LOUDLY at render
    # naming the map file — never a silent fallback to a different binary.
    from gpumod.config import get_settings, load_llamacpp_bin_map

    settings["llamacpp_bin_map"] = load_llamacpp_bin_map()
    settings["llamacpp_bin_map_path"] = str(get_settings().llamacpp_bin_map_path)
    return settings
