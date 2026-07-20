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
from typing import TYPE_CHECKING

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


async def resolve_binary_settings(db: Database) -> dict[str, str]:
    """Resolve binary paths for template rendering.

    Precedence, highest first:
      1. ``GPUMOD_<KEY>`` environment variable (host-specific override; e.g.
         NVIDIA and AMD/Vulkan llama.cpp builds live at different,
         non-committable paths)
      2. explicit DB setting
      3. ``shutil.which(<PATH name>)`` auto-detection (only when a PATH name
         exists)
    """
    settings: dict[str, str] = {}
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
    return settings
