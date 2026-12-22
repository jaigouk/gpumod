"""Tests for the fastapi.service.j2 unit_vars.env branch (gpumod-njtb).

The auto-installer never passes extra_env (unit_installer.py:196-199), so
unit_vars is the only channel a preset has into the unit body today. This
adds a generic optional env map rendering as Environment= lines, placed
after the extra_env loop and BEFORE the compat/preflight ExecStartPre hooks.
"""

from __future__ import annotations

from typing import Any

import pytest

from gpumod.models import DriverType, Service
from gpumod.templates.engine import TemplateEngine

_SETTINGS: dict[str, str] = {
    "user": "gpumod",
    "cuda_devices": "0",
    "gpumod_bin": "/opt/test-env/bin/gpumod",
    "uvicorn_bin": "/opt/test-env/bin/uvicorn",
}


def _service() -> Service:
    return Service(
        id="transcribe-cohere-2.0",
        name="Cohere Transcribe 2.0 (ASR)",
        driver=DriverType.FASTAPI,
        port=8205,
        vram_mb=3200,
        preflight_required=True,
    )


def _render(unit_vars: dict[str, Any]) -> str:
    return TemplateEngine().render_service_unit(_service(), _SETTINGS, unit_vars=unit_vars)


def test_env_lines_rendered_when_unit_vars_env_present() -> None:
    unit_vars: dict[str, Any] = {
        "app_module": "gpumod.audio_apps.transcribe_asr:app",
        "env": {
            "TRANSCRIBE_BIN": "/x/bin/transcribe-cli",
            "TRANSCRIBE_MODEL": "/x/m.gguf",
        },
    }
    result = _render(unit_vars)
    assert 'Environment="TRANSCRIBE_BIN=/x/bin/transcribe-cli"' in result
    assert 'Environment="TRANSCRIBE_MODEL=/x/m.gguf"' in result


def test_no_env_lines_when_unit_vars_env_absent() -> None:
    """Existing fastapi presets (no env key) render without Environment= noise
    from the new branch."""
    unit_vars: dict[str, Any] = {"app_module": "main:app"}
    result = _render(unit_vars)
    assert "TRANSCRIBE_BIN" not in result
    assert "TRANSCRIBE_MODEL" not in result


def test_env_lines_come_before_execstartpre() -> None:
    """Anchor placement: env block after extra_env, before the preflight hook."""
    unit_vars: dict[str, Any] = {
        "app_module": "gpumod.audio_apps.transcribe_asr:app",
        "env": {"TRANSCRIBE_BIN": "/x/bin"},
    }
    result = _render(unit_vars)
    env_idx = result.index('Environment="TRANSCRIBE_BIN=/x/bin"')
    preflight_idx = result.index("preflight all --service-id transcribe-cohere-2.0")
    execstart_idx = result.index("ExecStart=")
    assert env_idx < preflight_idx < execstart_idx


@pytest.mark.parametrize(
    "value",
    [
        "simple",
        "with-dash_and.dots",
        "path/with/slashes.bin",
        "$HOME/bin/models/model.gguf",
        "$HOME/bin/transcribe.cpp/build/bin/transcribe-cli",
    ],
)
def test_env_lines_are_systemd_safe(value: str) -> None:
    """systemd quote-parses Environment= values: no embedded quotes, no
    surviving literal $ EXCEPT the leading literal-$HOME/ prefix (which the
    consuming app's resolvers expand at read time — the transcribe-asr
    convention), and no newline. A hostile value would silently corrupt the
    unit."""
    import re

    unit_vars: dict[str, Any] = {
        "app_module": "gpumod.audio_apps.transcribe_asr:app",
        "env": {"MY_KEY": value},
    }
    result = _render(unit_vars)
    rendered = re.findall(r'^Environment="(MY_KEY=[^"]*)"$', result, re.MULTILINE)
    assert rendered == [f"MY_KEY={value}"]
    for line in re.findall(r'^Environment=".*$', result, re.MULTILINE):
        assert re.match(r'^Environment="[A-Z_][A-Z0-9_]*=(\$HOME)?[^"$\n]*"$', line), (
            f"unsafe Environment line: {line!r}"
        )
