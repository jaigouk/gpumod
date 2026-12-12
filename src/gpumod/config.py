"""Centralized configuration for gpumod.

All settings are configurable via environment variables with the ``GPUMOD_``
prefix.  For example, ``GPUMOD_DB_PATH`` overrides the default database path.

Environment Variables
---------------------
GPUMOD_DB_PATH : str
    Path to the SQLite database file.
    Default: ``~/.config/gpumod/gpumod.db``
GPUMOD_PRESETS_DIR : str
    Path to the built-in presets directory.
    Default: auto-resolved via ``importlib.resources`` or relative path fallback.
GPUMOD_EXTRA_MODE_DIRS : str
    Additional mode directories, same format and rules as
    ``GPUMOD_EXTRA_PRESET_DIRS``. Mode ids must be unique across all
    directories.
    Default: empty
GPUMOD_EXTRA_PRESET_DIRS : str
    Additional preset directories, separated by ``os.pathsep`` (``:`` on
    Linux). Read by every CLI command, ``gpumod watch``, the TUI and the MCP
    server, so presets from them persist across syncs. Preset ids must be
    unique across all directories.
    Default: empty
GPUMOD_SLOT_WATCHDOG_STATE_DIR : str
    Slot-progress watchdog state and evidence (``wedges.jsonl``) directory
    (gpumod-4vcz). Default: ``~/.local/state/gpumod/slot-watchdog``. Must
    resolve under ``$HOME`` or ``/tmp``.
GPUMOD_LLAMA_SWAP_BIN : str
    The pinned llama-swap binary (gpumod-no7z.1, release v282).
    Default: ``~/bin/llama-swap/llama-swap``
GPUMOD_LLAMA_SWAP_CONFIG : str
    Where ``gpumod llama-swap install`` writes the rendered llama-swap config.
    Default: ``~/.config/gpumod/llama-swap.yaml``. Must resolve under
    ``$HOME`` or ``/tmp``.
GPUMOD_LLAMA_SWAP_ROUTING : str
    The tracked routing file the config is rendered from. Default:
    ``routing/llama-swap.yaml`` beside the built-in ``presets/`` dir (outside
    it, so the preset loader never reads it).
GPUMOD_LOG_LEVEL : str
    Logging level. One of: DEBUG, INFO, WARNING, ERROR, CRITICAL.
    Default: ``INFO``
GPUMOD_LLM_BACKEND : str
    LLM provider backend name (e.g. openai, anthropic, ollama).
    Default: ``openai``
GPUMOD_LLM_API_KEY : str
    API key for the LLM backend. Stored as SecretStr — never appears in
    logs or repr output.
    Default: None
GPUMOD_LLM_MODEL : str
    LLM model identifier.
    Default: ``gpt-4o-mini``
GPUMOD_LLM_BASE_URL : str
    Custom base URL for the LLM API (e.g. for Ollama or proxy).
    Default: None
GPUMOD_MCP_RATE_LIMIT : int
    Maximum MCP requests per minute. Must be >= 1.
    Default: 10
GPUMOD_RAM_MIN_FREE_MB : int
    Minimum free RAM (MB) before blocking service start.
    Default: 1024
GPUMOD_RAM_WARN_FREE_MB : int
    Free RAM warning threshold (MB). Logs warning below this.
    Default: 4096
GPUMOD_VRAM_SAFETY_MARGIN_MB : int
    Extra VRAM buffer (MB) required beyond service allocation.
    Default: 512
"""

from __future__ import annotations

import importlib.resources
import os
from pathlib import Path
from typing import Annotated, Any, Literal

from pydantic import Field, SecretStr, ValidationInfo, field_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict

# ---------------------------------------------------------------------------
# Directory resolution
# ---------------------------------------------------------------------------

_VALID_LOG_LEVELS = frozenset({"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"})


def _resolve_default_dir(name: str) -> Path:
    """Resolve a default directory relative to the project root.

    Attempts ``importlib.resources`` first (installed packages), then
    falls back to a relative path from this file (src-layout development).
    """
    try:
        ref = importlib.resources.files("gpumod") / ".." / ".." / name
        resolved = Path(str(ref)).resolve()
        if resolved.is_dir():
            return resolved
    except (TypeError, ModuleNotFoundError):
        pass

    fallback = Path(__file__).parent.parent.parent / name
    return fallback.resolve()


def _resolve_default_presets_dir() -> Path:
    """Resolve the default presets directory."""
    return _resolve_default_dir("presets")


def _resolve_default_modes_dir() -> Path:
    """Resolve the default modes directory."""
    return _resolve_default_dir("modes")


def _resolve_default_llama_swap_routing() -> Path:
    """Resolve ``routing/llama-swap.yaml`` beside the built-in presets dir."""
    return _resolve_default_dir("routing") / "llama-swap.yaml"


def validate_home_or_tmp_path(path: Path, name: str) -> Path:
    """Return *path* if it resolves under ``$HOME`` or ``/tmp``, else raise ValueError.

    Shared by ``db_path``, ``slot_watchdog_state_dir`` and the
    ``gpumod watchdog slots --state-dir`` option (SEC-V4).
    """
    resolved = path.resolve()
    home = Path.home().resolve()
    tmp = Path("/tmp").resolve()  # noqa: S108 -- validating paths under /tmp is intentional
    if not (str(resolved).startswith(str(home) + "/") or str(resolved).startswith(str(tmp) + "/")):
        msg = f"{name} must resolve under $HOME or /tmp, got {resolved}"
        raise ValueError(msg)
    return path


# ---------------------------------------------------------------------------
# Settings model
# ---------------------------------------------------------------------------


class GpumodSettings(BaseSettings):
    """Centralized settings for the gpumod application.

    All fields can be overridden via environment variables prefixed with
    ``GPUMOD_``.  See module docstring for the full list.
    """

    model_config = SettingsConfigDict(
        env_prefix="GPUMOD_",
    )

    # Database
    db_path: Path = Field(default_factory=lambda: Path.home() / ".config" / "gpumod" / "gpumod.db")

    # Presets & Modes
    presets_dir: Path = Field(default_factory=_resolve_default_presets_dir)
    modes_dir: Path = Field(default_factory=_resolve_default_modes_dir)
    # gpumod-hs69.17: persisted extra preset dirs. NoDecode: the env value is
    # an os.pathsep-separated string, not JSON.
    extra_preset_dirs: Annotated[list[Path], NoDecode] = Field(default_factory=list)
    # gpumod-hs69.18: same mechanism for mode dirs (GPUMOD_EXTRA_MODE_DIRS).
    extra_mode_dirs: Annotated[list[Path], NoDecode] = Field(default_factory=list)

    # gpumod-4vcz: slot-progress watchdog state + evidence (outside the repo).
    slot_watchdog_state_dir: Path = Field(
        default_factory=lambda: Path.home() / ".local" / "state" / "gpumod" / "slot-watchdog"
    )

    # gpumod-no7z.1: llama-swap router in front of gpumod units.
    llama_swap_bin: Path = Field(
        default_factory=lambda: Path.home() / "bin" / "llama-swap" / "llama-swap"
    )
    llama_swap_config: Path = Field(
        default_factory=lambda: Path.home() / ".config" / "gpumod" / "llama-swap.yaml"
    )
    llama_swap_routing: Path = Field(default_factory=_resolve_default_llama_swap_routing)

    # Logging
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = "INFO"

    # LLM settings
    llm_backend: str = "openai"
    llm_api_key: SecretStr | None = None
    llm_model: str = "gpt-4o-mini"
    llm_base_url: str | None = None

    # MCP settings
    mcp_rate_limit: int = Field(default=10, ge=1)

    # Preflight thresholds
    ram_min_free_mb: int = Field(default=1024, ge=0)
    ram_warn_free_mb: int = Field(default=4096, ge=0)
    vram_safety_margin_mb: int = Field(default=512, ge=0)

    # Quiesce gate
    quiesce_seconds: float = Field(
        default=10.0,
        ge=0.0,
        le=300.0,
        description="Seconds to wait after heavy stop before allowing new heavy start.",
    )

    @field_validator("extra_preset_dirs", "extra_mode_dirs", mode="before")
    @classmethod
    def _split_extra_dirs(cls, v: Any) -> Any:
        """Split an ``os.pathsep``-separated string; ignore blank entries."""
        if isinstance(v, str):
            return [part.strip() for part in v.split(os.pathsep) if part.strip()]
        return v

    @field_validator("extra_preset_dirs", "extra_mode_dirs", mode="after")
    @classmethod
    def _expand_extra_dirs(cls, v: list[Path], info: ValidationInfo) -> list[Path]:
        """Expand ``~`` (so a quoted env value still works); require absolute paths.

        A relative entry would resolve against whatever directory each
        command happens to run from, so different commands would see
        different preset sets.
        """
        expanded = [p.expanduser() for p in v]
        relative = [str(p) for p in expanded if not p.is_absolute()]
        if relative:
            env_name = f"GPUMOD_{(info.field_name or '').upper()}"
            msg = (
                f"{env_name} entries must be absolute paths "
                f"(use $HOME/... or ~/...); got relative: {', '.join(relative)}"
            )
            raise ValueError(msg)
        return expanded

    @field_validator("log_level", mode="before")
    @classmethod
    def _normalize_log_level(cls, v: str) -> str:
        """Normalize log level to uppercase and validate."""
        return v.upper() if isinstance(v, str) else v

    @field_validator("llm_base_url", mode="before")
    @classmethod
    def _validate_llm_base_url(cls, v: str | None) -> str | None:
        """Validate llm_base_url: http/https only, block metadata IPs (SEC-V3)."""
        if v is None:
            return v
        from urllib.parse import urlparse

        parsed = urlparse(v)
        # Only allow http and https schemes
        if parsed.scheme not in ("http", "https"):
            msg = f"llm_base_url must use http or https scheme, got {parsed.scheme!r}"
            raise ValueError(msg)
        # Block cloud metadata IP ranges (SSRF)
        hostname = parsed.hostname or ""
        _blocked_hosts = frozenset(
            {
                "169.254.169.254",  # AWS/GCP metadata
                "metadata.google.internal",  # GCP metadata
                "100.100.100.200",  # Alibaba metadata
            }
        )
        if hostname in _blocked_hosts:
            msg = "llm_base_url must not point to cloud metadata endpoints"
            raise ValueError(msg)
        # Block link-local range 169.254.0.0/16
        if hostname.startswith("169.254."):
            msg = "llm_base_url must not point to link-local addresses"
            raise ValueError(msg)
        return v

    @field_validator("db_path", mode="after")
    @classmethod
    def _validate_db_path(cls, v: Path) -> Path:
        """Validate db_path resolves under $HOME or /tmp (SEC-V4)."""
        return validate_home_or_tmp_path(v, "db_path")

    @field_validator("llama_swap_bin", "llama_swap_routing", mode="after")
    @classmethod
    def _expand_llama_swap_paths(cls, v: Path) -> Path:
        """Expand a leading ``~`` (gpumod-no7z.1)."""
        return v.expanduser()

    @field_validator("llama_swap_config", mode="after")
    @classmethod
    def _validate_llama_swap_config(cls, v: Path) -> Path:
        """Same rule as db_path (gpumod-no7z.1); a leading ``~`` is expanded."""
        return validate_home_or_tmp_path(v.expanduser(), "llama_swap_config")

    @field_validator("slot_watchdog_state_dir", mode="after")
    @classmethod
    def _validate_slot_watchdog_state_dir(cls, v: Path) -> Path:
        """Same rule as db_path (gpumod-4vcz); a leading ``~`` is expanded."""
        return validate_home_or_tmp_path(v.expanduser(), "slot_watchdog_state_dir")


# ---------------------------------------------------------------------------
# Singleton / cached accessor
# ---------------------------------------------------------------------------

_settings_instance: GpumodSettings | None = None


def get_settings() -> GpumodSettings:
    """Return the cached GpumodSettings singleton.

    Creates the instance on first call, then returns the same object
    on subsequent calls.  Use :func:`_clear_settings_cache` in tests
    to reset.

    Returns
    -------
    GpumodSettings
        The application settings instance.
    """
    global _settings_instance
    if _settings_instance is None:
        _settings_instance = GpumodSettings()
    return _settings_instance


def _clear_settings_cache() -> None:
    """Clear the settings singleton cache.

    Intended for test teardown so each test can start with fresh settings.
    """
    global _settings_instance
    _settings_instance = None
