"""Tests for the Cohere Transcribe 2.0 ASR preset (gpumod-njtb).

Mirrors tests/unit/test_preset_igpu_embedding.py. Covers: preset parses via
PresetConfig, fastapi driver + app_module wiring, port 8205 uniqueness across
ALL presets, the literal-$HOME nested env dict (the loader expands only
TOP-LEVEL unit_vars strings — the wrapper resolvers compensate), the
pre-registered vram budget, and the model-file-aware RAMCheck requirement.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import pytest

from gpumod.models import DriverType
from gpumod.templates.presets import PresetLoader

_REPO_ROOT = Path(__file__).resolve().parents[2]
_PRESETS_DIR = _REPO_ROOT / "presets"
_PRESET_ID = "transcribe-cohere-2.0"
_PRESET_FILE = _PRESETS_DIR / "speech" / "transcribe-cohere-2.0.yaml"

# Groom fix F1: unit_vars.model_path is REQUIRED — ModelFileCheck and RAMCheck
# read ONLY extra_config['unit_vars']['model_path'] (model_file.py:304-308,
# ram_check.py:231-233), and to_service copies only preset.unit_vars into
# extra_config (presets.py:300-302).
_UNIT_MODEL_PATH = "$HOME/bin/models/cohere-transcribe-2.0/cohere-transcribe-2.0-Q8_0.gguf"
_UNIT_BIN = "$HOME/bin/transcribe.cpp/build/bin/transcribe-cli"
_VRAM_MB_BUDGET = 3200


def _load_preset_file() -> Any:
    loader = PresetLoader(preset_dirs=[_PRESETS_DIR])
    return loader.load_file(_PRESET_FILE)


def _service(preset_id: str = _PRESET_ID) -> Any:
    loader = PresetLoader(preset_dirs=[_PRESETS_DIR])
    presets = loader.discover_presets()
    preset = next((p for p in presets if p.id == preset_id), None)
    assert preset is not None, f"Preset {preset_id!r} not found in {_PRESETS_DIR}"
    return loader.to_service(preset)


def test_preset_parses_via_presetconfig() -> None:
    preset = _load_preset_file()
    assert preset.id == _PRESET_ID
    assert preset.driver == DriverType.FASTAPI
    assert preset.unit_vars["app_module"] == "gpumod.audio_apps.transcribe_asr:app"


def test_driver_is_fastapi_and_app_module_wired() -> None:
    service = _service()
    assert service.driver == DriverType.FASTAPI
    unit_vars = service.extra_config["unit_vars"]
    assert unit_vars["app_module"] == "gpumod.audio_apps.transcribe_asr:app"


def test_port_8205_is_in_the_speech_block_and_unique_across_presets() -> None:
    """Speech block: 8203 qwen3-asr, 8204 vllm-tts, 8220-8223 whisper/kokoro/
    piper/moonshine — 8205 was free; assert exactly THIS preset owns it.

    (Scoped to 8205 rather than a repo-wide uniqueness sweep: unrelated preset
    churn elsewhere is not this ticket's contract.)
    """
    loader = PresetLoader(preset_dirs=[_PRESETS_DIR])
    assert _service().port == 8205
    owners = [p.id for p in loader.discover_presets() if p.port == 8205]
    assert owners == [_PRESET_ID], owners


def test_unit_vars_env_stays_home_literal_after_load() -> None:
    """Loader expands $HOME only in TOP-LEVEL unit_vars strings; the nested
    env dict stays literal — pinned here, the resolvers compensate for it."""
    preset = _load_preset_file()
    env = preset.unit_vars["env"]
    assert env["TRANSCRIBE_BIN"] == _UNIT_BIN
    assert env["TRANSCRIBE_MODEL"] == _UNIT_MODEL_PATH
    # Sanity: the top-level expansion DID happen for sibling strings.
    top_model = preset.unit_vars["model_path"]
    assert top_model == os.path.expandvars(_UNIT_MODEL_PATH)


def test_resolve_bin_and_model_expand_home(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Resolver seam: env value $HOME/bin/x resolves to an expanded absolute
    path under a monkeypatched HOME."""
    import gpumod.audio_apps.transcribe_asr as asr_mod

    monkeypatch.setenv("HOME", str(tmp_path))
    bin_path = tmp_path / "bin" / "transcribe-cli"
    bin_path.parent.mkdir(parents=True)
    bin_path.write_text("#!/bin/sh\n")
    bin_path.chmod(0o755)
    model_path = tmp_path / "models" / "cohere-transcribe-2.0-Q8_0.gguf"
    model_path.parent.mkdir(parents=True)
    model_path.write_bytes(b"ggml")
    monkeypatch.setenv("TRANSCRIBE_BIN", "$HOME/bin/transcribe-cli")
    monkeypatch.setenv("TRANSCRIBE_MODEL", "$HOME/models/cohere-transcribe-2.0-Q8_0.gguf")
    assert asr_mod._resolve_bin() == str(bin_path)
    assert asr_mod._resolve_model() == str(model_path)


def test_vram_mb_matches_pre_registered_budget() -> None:
    """2243 MiB Q8_0 weights + CUDA ctx + encoder graph + decode KV."""
    assert _load_preset_file().vram_mb == _VRAM_MB_BUDGET
    assert _service().vram_mb == _VRAM_MB_BUDGET


def test_ramcheck_requirement_is_model_file_aware() -> None:
    """RAMCheck requirement = size*factor + host_ram_mb + min_free
    (2243*0.9 + 200 + 1024 = 3243 MB MemAvailable required)."""
    from gpumod.preflight.ram_check import RAMCheck

    raw_path = os.path.expandvars(os.path.expanduser(_UNIT_MODEL_PATH))
    if not Path(raw_path).is_file():
        pytest.skip(f"model file not present on this machine: {_UNIT_MODEL_PATH}")
    preset = _load_preset_file()
    service = PresetLoader(preset_dirs=[_PRESETS_DIR]).to_service(preset)
    check = RAMCheck()
    resolved, size_mb = check._get_model_file_size_mb(service)
    if size_mb is None:
        pytest.skip("model file not resolvable through RAMCheck on this machine")
    assert resolved is not None
    assert resolved.endswith("cohere-transcribe-2.0-Q8_0.gguf")
    factor = check._resolve_overhead_factor(service)
    host_rss = check._extract_unit_var_int(service, "host_ram_mb", default=0)
    required = int(size_mb * factor) + host_rss + check._min_free_mb
    assert required == int(size_mb * 0.9) + 200 + 1024
    assert required > size_mb, "model-file-aware bound must exceed the raw file size"
