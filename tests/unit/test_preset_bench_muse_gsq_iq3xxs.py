"""Guard tests for the Muse GSQ-RCO IQ3_XXS bench preset (gpumod-4eip).

Meta Muse-Glimmer-1.5-30B, GSQ-RCO **IQ3_XXS** build (``ISTA-DASLab/
Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF``, 3.00 bpw, 12.63 GB file) is the
candidate arm in the ``20261222_mg15_gsq_vs_mg15`` paired run against the
incumbent ``mg15-q4xl-low-3x349k`` code member. Same base model, same chat
template, same sampler recipe (``muse_default``: temp 1.0 / top_p 0.95 /
top_k 64 / min_p 0.0, no penalties), same reasoning effort ``low`` — the only
variable is the weights quant.

House rules this file enforces:

- Sampler flags in the preset mirror the card recipe (identical to the
  incumbent arm); reasoning effort ``low`` is a server-side kwarg.
- ``--ubatch-size 256`` is MANDATORY on this arch (gpumod-ztvm: the default
  ubatch OOMs the ~2.1 GiB pp buffer).
- KV is q8_0 K/V, same as the incumbent (measured 7 MiB/1k, ``kv_cache_per_1k``).
- Fit ladder (pre-registered, per-slot at ``--parallel 3``): context in
  {524288, 349696, 262144}; below the 262144 floor the candidate arm is
  ABANDONed and the verdict is mechanically KEEP. Probe-dependent tests skip
  until ``smoke/probes.jsonl`` / ``smoke/hashes.md`` are committed.
"""

from __future__ import annotations

import json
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
_BENCH = _REPO_ROOT / "docs/benchmarks/20261222_mg15_gsq_vs_mg15"
_PROBES = _BENCH / "smoke/probes.jsonl"
_HASHES = _BENCH / "smoke/hashes.md"
_PREREG = _BENCH / "PREREG.md"

_PRESET_ID = "mg15-gsq-rco-iq3xxs"
_MODEL_DIR = "$HOME/bin/models/Muse-Glimmer-1.5-30B-GSQ-RCO"
_MODEL_FILE = "Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS.gguf"
_MODEL_PATH = f"{_MODEL_DIR}/{_MODEL_FILE}"
_REPO = "ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF"
_SHA = "744d7b43e7b256047920671588dc3e6ad6fb23b99f5cc68e512cfc856c620762"

_PORT = 7157
# Per-slot fit ladder (pre-registered) and the pool = preset `context_size`
# each rung maps to (the middle rung is the exact incumbent pool 1048576,
# 3 x 349696 rounds down to it — llama.cpp derives the per-request ceiling
# from the pool).
_LADDER = (524288, 349696, 262144)
_POOLS = {524288: 1572864, 349696: 1048576, 262144: 786432}
_MEASURED_VRAM_MB = 18978  # G2 r1_349696 measured peak 18668 + 310 (gpumod-4eip, 2026-12-22)
_E2_FREE_MB = 1000
_KV_PER_1K = 7  # same arch + q8_0 K/V as the incumbent's measured 7 MiB/1k
_BIN_TAG = "muse-1.1.1"

_SAMPLER_FLAGS = {
    "--temp": "1.0",
    "--top-p": "0.95",
    "--top-k": "64",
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


def test_muse_gsq_preset_exists_and_declares_bench_shape() -> None:
    preset = PresetLoader().load_file(_file())
    assert preset.id == _PRESET_ID
    assert preset.driver == "llamacpp"
    assert preset.port == _PORT
    assert preset.preflight_required is True
    ctx = int(_raw()["context_size"])
    assert ctx in set(_POOLS.values()), f"{ctx} not on the pool set {sorted(_POOLS.values())}"
    assert _raw()["kv_cache_per_1k"] == _KV_PER_1K


def test_muse_gsq_preset_sampler_flags_are_muse_card_defaults() -> None:
    tokens = _raw_tokens()
    for flag, value in _SAMPLER_FLAGS.items():
        assert _flag(flag) == value, flag
    assert _flag("--parallel") == "3"
    # Mandatory on this arch: the default ubatch OOMs the pp buffer (gpumod-ztvm).
    assert _flag("--ubatch-size") == "256"
    assert _flag("--batch-size") == "2048"
    assert _flag("--cache-type-k") == "q8_0"
    assert _flag("--cache-type-v") == "q8_0"
    assert "--chat-template-kwargs" in tokens
    assert '{"reasoning_effort":"low"}' in tokens
    assert _flag("--alias") == _PRESET_ID
    assert _flag("--load-mode") == "mmap"
    assert "--lazy-mode" in tokens


def test_the_muse_gsq_arm_is_in_the_registry() -> None:
    spec = REGISTRY[_PRESET_ID]
    assert spec.id == spec.service_id == _PRESET_ID
    assert spec.repo == _REPO
    assert spec.quant == "IQ3_XXS"
    assert spec.file == _MODEL_FILE
    assert spec.port == _PORT
    assert spec.sampler is get_config("muse_default")
    assert spec.max_tokens == 32768


def test_no_other_muse_gsq_arm_exists() -> None:
    arms = [k for k in REGISTRY if k.startswith("mg15-gsq-")]
    assert arms == [_PRESET_ID]


def test_muse_gsq_preset_fit_respects_egpu_budget() -> None:
    service = _service()
    assert int(_raw()["vram_mb"]) == _MEASURED_VRAM_MB  # G2-measured (peak+310 convention)
    assert prod_preflight_required_mb(service) <= IDLE_FREE_MB_CURRENT_DRIVER


class TestMuseGsqBuild:
    def test_bin_tag_renders(self) -> None:
        assert _raw()["unit_vars"]["llamacpp_bin_tag"] == _BIN_TAG
        assert _raw()["unit_vars"]["jinja"] is True
        assert _raw()["unit_vars"]["n_gpu_layers"] == 999
        assert (
            _raw()["unit_vars"]["mmap_overhead_factor"] == 0.88
        )  # G2-measured (memavail drop / KV)
        assert _raw()["model_path"] == _raw()["unit_vars"]["model_path"] == _MODEL_PATH
        rendered = _render()
        assert "--jinja" in rendered
        assert "/opt/test-builds/muse-1.1.1/llama-server" in rendered
        assert "--port 7157" in rendered
        # The unit must load the exact pinned file.
        assert _MODEL_FILE in rendered


def test_adopted_rung_declared() -> None:
    row = _adopted_row()
    if row is None:
        pytest.skip("smoke/probes.jsonl not committed yet (G2 pending)")
    assert row["ctx"] in _LADDER, f"{row['ctx']} not on the per-slot ladder {_LADDER}"
    assert row["ctx"] >= 262144
    assert row["vram_free_mb"] >= _E2_FREE_MB
    assert row["needles"] == 3
    assert row["concurrent_ok"] == 3
    assert int(_raw()["context_size"]) == _POOLS[row["ctx"]]
    peak = row["vram_peak_mib"]
    declared = int(_raw()["vram_mb"])
    assert peak + 300 <= declared <= peak + 400, (declared, peak)
    assert re.search(
        r"^vram_mb: \d+\s+# measured \d{4}-\d{2}-\d{2}", _file().read_text(), re.MULTILINE
    )


def test_hashes_recorded() -> None:
    if not _HASHES.is_file():
        pytest.skip("smoke/hashes.md not committed yet (G4 pending)")
    text = _HASHES.read_text()
    # Line format `sha256: <64-hex>` — NOT the cascade3 sha256sum fence format
    # (G4's CHECK extracts the `sha256:` prefix line; an empty pattern would
    # make `grep -q ""` match anything).
    lines = re.findall(r"^sha256: ([0-9a-f]{64})$", text, re.MULTILINE)
    assert lines, "hashes.md must carry a `sha256: <64-hex>` line"
    assert _SHA in lines
    assert _MODEL_FILE in text or _REPO in text


def test_prereg_freezes_ladder_and_rule() -> None:
    if not _PREREG.is_file():
        pytest.skip("PREREG.md not committed yet (G3 pending)")
    prereg = _PREREG.read_text()
    for token in (
        _PRESET_ID,
        "524288",
        "349696",
        "262144",
        "2.0",
        "73/75",
        "1000 MiB",
        "3/3",
        "Holm",
    ):
        assert token in prereg, token
