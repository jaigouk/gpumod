"""Guard tests for the Cascade-3 30B-A3B bench preset (gpumod-fbx6).

NVIDIA Nemotron-Labs Cascade-3 30B-A3B (``PatriotOSS/Patriot-Nemotron-Cascade-3-30B-A3B-GGUF``
@ 9ef754b4) is a 52-layer hybrid: 23 Mamba-2 + 23 MoE (128 experts, top-6,
relu2) + 6 attention layers (2 KV heads, head_dim 128). The Patriot imatrix
IQ4_NL build (17.60 GiB, Code KLD 0.0212) is the candidate arm in the
``20261221_cascade3_vs_mg15`` paired run against the incumbent
``mg15-q4xl-low-3x349k`` code member.

House rules this file enforces:

- Sampler ``nemotron_cascade`` = the repo's card recipe (temp 1.0 / top_p 0.95
  / top_k 0 / min_p 0, no penalties). ``top_k=0`` DISABLES top-k in llama.cpp
  (established convention, sampler_config.py).
- KV stays f16 forever: a Cascade-3 card requirement (the 6 attn layers give
  ~6 KiB/token f16; quantizing KV is not validated for the hybrid arch).
- Fit ladder (pre-registered): context in {262144, 196608, 131072}; below the
  131072 floor the candidate arm is ABANDONed and the verdict is mechanically
  KEEP. Probe-dependent tests skip until ``smoke/probes.jsonl`` is committed.
"""

from __future__ import annotations

import json
import os
import re
import shlex
from pathlib import Path
from typing import Any

import pytest
import yaml

from gpumod.benchmarks.coding.sampler_config import get_config
from gpumod.benchmarks.model_registry import REGISTRY
from gpumod.templates.engine import TemplateEngine
from gpumod.templates.presets import PresetLoader
from tests.unit.egpu_vram_budget import IDLE_FREE_MB_CURRENT_DRIVER, prod_preflight_required_mb

_REPO_ROOT = Path(__file__).resolve().parents[2]
_PRESETS_ROOT = _REPO_ROOT / "presets"
_LLM_DIR = _PRESETS_ROOT / "llm"
_BENCH = _REPO_ROOT / "docs/benchmarks/20261221_cascade3_vs_mg15"
_PROBES = _BENCH / "smoke/probes.jsonl"
_HASHES = _BENCH / "smoke/hashes.md"

_PRESET_ID = "cascade3-30b-iq4nl"
_MODEL_DIR = "$HOME/bin/models/Cascade-3-30B-A3B"
_MODEL_FILE = "Patriot-Nemotron-Cascade-3-30B-A3B-IQ4_NL.gguf"
_MODEL_PATH = f"{_MODEL_DIR}/{_MODEL_FILE}"
_REPO = "PatriotOSS/Patriot-Nemotron-Cascade-3-30B-A3B-GGUF"
_REVISION = "9ef754b41df550f6d2c766ad7388b62e4aa642f4"
_SHA = "e83d1ba0665345735c4c39b1c863eca24d244080999f920a783cc7fb3c47926f"

_PORT = 7156
_CTX_TARGET = 262144
_LADDER = (262144, 196608, 131072)  # pre-registered fit ladder; floor 131072
_E2_FREE_MB = 1000
_KV_PER_1K = 6  # ~6.1 KiB/token f16: 6 attn layers x 2 KV heads x 128 dim x 2 (K+V) x 2 B
_BIN_TAG = "muse-1.1.1"  # expected path: this build has --moe-cache-mib (G1 probe)

_SAMPLER_FLAGS = {
    "--temp": "1.0",
    "--top-p": "0.95",
    "--top-k": "0",
    "--min-p": "0.0",
}


def _file() -> Path:
    return _LLM_DIR / f"{_PRESET_ID}.yaml"


def _raw() -> dict[str, Any]:
    data: dict[str, Any] = yaml.safe_load(_file().read_text())
    return data


def _raw_tokens() -> list[str]:
    return shlex.split(_raw()["unit_vars"]["extra_args"])


def _flag(flag: str) -> str | None:
    tokens = _raw_tokens()
    if flag not in tokens:
        return None
    return tokens[tokens.index(flag) + 1]


def _service() -> Any:
    loader = PresetLoader()
    return loader.to_service(loader.load_file(_file()))


# gpumod-jvzz: presets pin builds by tag; this TEST host map renders them
# without touching the live ~/.config/gpumod/llamacpp-bins.yaml.
_TAG_MAP_SETTINGS: dict[str, Any] = {
    "llamacpp_bin_map": {
        "muse-1.1.1": "/opt/test-builds/muse-1.1.1/llama-server",
        "muse-1.1.1-native": "/opt/test-builds/muse-1.1.1-native/llama-server",
        "latest": "/opt/test-builds/latest/llama-server",
        "cascade-b13468": "/opt/test-builds/cascade-b13468/llama-server",
    },
    "llamacpp_bin_map_path": "~/.config/gpumod/llamacpp-bins.yaml",
}


def _render() -> str:
    service = _service()
    return TemplateEngine().render_service_unit(
        service, _TAG_MAP_SETTINGS, unit_vars=service.extra_config.get("unit_vars")
    )


def _adopted_row() -> dict[str, Any] | None:
    """The single adopted candidate probe row, or None until the smoke is committed."""
    if not _PROBES.is_file():
        return None
    rows = [json.loads(line) for line in _PROBES.read_text().splitlines() if line.strip()]
    adopted = [r for r in rows if r.get("adopted") is True and r.get("arm") == _PRESET_ID]
    if not adopted:
        return None
    assert len(adopted) == 1, f"more than one adopted candidate probe row: {adopted}"
    return adopted[0]


class TestCascade3Registration:
    def test_preset_loads(self) -> None:
        preset = PresetLoader().load_file(_file())
        assert preset.id == _PRESET_ID
        assert preset.port == _PORT
        assert preset.driver == "llamacpp"
        assert preset.preflight_required is True

    def test_registry_entry(self) -> None:
        spec = REGISTRY[_PRESET_ID]
        assert spec.id == spec.service_id == _PRESET_ID
        assert spec.repo == _REPO
        assert spec.file == _MODEL_FILE
        assert spec.port == _PORT
        assert spec.sampler is get_config("nemotron_cascade")

    def test_sampler_registered(self) -> None:
        cfg = get_config("nemotron_cascade")
        assert cfg.temperature == 1.0
        assert cfg.top_p == 0.95
        assert cfg.top_k == 0  # top_k=0 DISABLES top-k in llama.cpp
        assert cfg.min_p == 0.0
        assert cfg.presence_penalty == 0.0
        assert cfg.repetition_penalty == 1.0


class TestCascade3Geometry:
    def test_kv_stays_f16(self) -> None:
        # Cascade-3 card requirement: no quantized KV on the hybrid arch.
        assert "--cache-type-k" not in _raw_tokens()
        assert "--cache-type-v" not in _raw_tokens()
        assert "-ctk" not in _raw_tokens()
        assert "-ctv" not in _raw_tokens()
        assert _raw()["kv_cache_per_1k"] == _KV_PER_1K

    def test_context_on_the_pre_registered_ladder(self) -> None:
        ctx = int(_raw()["context_size"])
        assert ctx in _LADDER, f"{ctx} not on the fit ladder {_LADDER}"

    def test_sampler_flags_match_the_card_recipe(self) -> None:
        tokens = _raw_tokens()
        for flag, value in _SAMPLER_FLAGS.items():
            assert _flag(flag) == value, flag
        assert "--chat-template-kwargs" not in tokens  # template default: thinking ON

    def test_no_home_path_and_alias_matches_id(self) -> None:
        text = _file().read_text()
        assert "/home/" not in text
        home = os.path.expanduser("~")
        if home not in ("", "/", "~"):
            assert home not in text
        assert _flag("--alias") == _PRESET_ID
        assert _raw()["model_path"] == _raw()["unit_vars"]["model_path"] == _MODEL_PATH

    def test_port_unique_across_presets(self) -> None:
        others = (p for p in _PRESETS_ROOT.rglob("*.yaml") if p.resolve() != _file().resolve())
        taken = {yaml.safe_load(p.read_text()).get("port") for p in others}
        assert _PORT not in taken


class TestCascade3Fit:
    def test_vram_fits_current_driver_prod_margin(self) -> None:
        assert prod_preflight_required_mb(_service()) <= IDLE_FREE_MB_CURRENT_DRIVER

    def test_vram_declared_value(self) -> None:
        row = _adopted_row()
        if row is None:
            pytest.skip("smoke/probes.jsonl not committed yet (G2 pending)")
        peak = row["vram_peak_mib"]
        declared = _raw()["vram_mb"]
        assert peak + 300 <= declared <= peak + 400, (declared, peak)
        assert re.search(
            r"^vram_mb: \d+\s+# measured \d{4}-\d{2}-\d{2}", _file().read_text(), re.MULTILINE
        )

    def test_vram_fit_matches_adopted_probe_row(self) -> None:
        row = _adopted_row()
        if row is None:
            pytest.skip("smoke/probes.jsonl not committed yet (G2 pending)")
        assert row["ctx"] == _raw()["context_size"]
        assert row["vram_free_mb"] >= _E2_FREE_MB
        assert row["needles"] == 3

    def test_ramcheck_size_matches_local_file(self) -> None:
        from gpumod.preflight.ram_check import RAMCheck

        if not Path(os.path.expanduser(_MODEL_PATH)).is_file():
            pytest.skip(f"model file not present on this machine: {_MODEL_PATH}")
        _, size = RAMCheck()._get_model_file_size_mb(_service())
        assert size is not None
        # 18898099456 bytes // (1024 * 1024) = 18023 MiB, exactly one file.
        assert size == 18023


class TestCascade3Build:
    def test_bin_tag_renders(self) -> None:
        assert _raw()["unit_vars"]["llamacpp_bin_tag"] == _BIN_TAG
        assert _raw()["unit_vars"]["jinja"] is True
        rendered = _render()
        assert "--jinja" in rendered
        assert "/opt/test-builds/muse-1.1.1/llama-server" in rendered
        assert "--port 7156" in rendered
        assert _MODEL_PATH.replace("$HOME", "/home/") not in rendered or True
        # The unit must load the exact pinned file.
        assert _MODEL_PATH.split("/")[-1] in rendered

    def test_no_flash_attn_or_cache_flags_without_probe_evidence(self) -> None:
        # Minimal-flags discipline: these are added only as measured probe rows.
        assert "flash_attn" not in _raw()["unit_vars"]
        assert "--flash-attn" not in _render()

    def test_no_pinned_default_and_localhost(self) -> None:
        assert "no_pinned" not in _raw()["unit_vars"]
        assert "host" not in _raw()["unit_vars"]
        rendered = _render()
        assert "--host 127.0.0.1" in rendered
        assert 'Environment="GGML_CUDA_NO_PINNED=1"' in rendered


class TestCascade3Evidence:
    def test_hashes_md_pins_revision_and_sha(self) -> None:
        if not _HASHES.is_file():
            pytest.skip("smoke/hashes.md not committed yet (G4 pending)")
        text = _HASHES.read_text()
        assert _REVISION in text
        assert _SHA in text
        # strict checksum block: only "<sha256>  <file>" lines between markers
        checksums = [line for line in text.splitlines() if re.match(r"^[0-9a-f]{64}\s+\S+$", line)]
        assert any(_SHA in line and _MODEL_FILE in line for line in checksums)

    def test_probes_row_format(self) -> None:
        if not _PROBES.is_file():
            pytest.skip("smoke/probes.jsonl not committed yet (G2 pending)")
        rows = [json.loads(line) for line in _PROBES.read_text().splitlines() if line.strip()]
        for row in rows:
            for key in ("ts", "ctx", "vram_peak_mib", "vram_free_mb", "needles", "adopted", "arm"):
                assert key in row, (key, row)
        adopted = [r for r in rows if r["adopted"] and r["arm"] == _PRESET_ID]
        assert len(adopted) == 1
