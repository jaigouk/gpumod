"""Guard tests for the SmolSwarm-9B benchmark arm (gpumod-38l2.1).

One declared arm, frozen in `docs/benchmarks/20261221_smolswarm_vs_gemma4_16gb/`
PREREG.md: Q8_0 weights, pool 524288 (4 x 131072), q4_0 K/V, model card sampler
(temp 1.0 / top_p 1.0 / top_k 40 / min_p 0.0), thinking off server-side.
"""

from __future__ import annotations

from pathlib import Path

from gpumod.benchmarks.coding import sampler_config
from gpumod.benchmarks.model_registry import REGISTRY

_REPO_ROOT = Path(__file__).resolve().parents[2]
_BENCH_DIR = _REPO_ROOT / "docs" / "benchmarks" / "20261221_smolswarm_vs_gemma4_16gb"
_PRESET_ID = "smolswarm-9b-q8-4x131072-kv4"
_GGUF_DIR = "SmolSwarm-9B-Q8_0.gguf"


def test_smolswarm_coding_sampler_is_the_model_card_sampler() -> None:
    cfg = sampler_config.SMOLSWARM_CODING
    assert cfg.temperature == 1.0
    assert cfg.top_p == 1.0
    assert cfg.top_k == 40
    assert cfg.min_p == 0.0
    assert cfg.presence_penalty == 0.0
    assert cfg.repetition_penalty == 1.0


def test_smolswarm_coding_is_registered_under_its_name() -> None:
    assert sampler_config.get_config("smolswarm_coding") is (sampler_config.SMOLSWARM_CODING)


def test_the_one_smolswarm_arm_is_in_the_registry() -> None:
    spec = REGISTRY[_PRESET_ID]
    assert spec.id == _PRESET_ID
    assert spec.service_id == _PRESET_ID
    assert spec.repo == "HuggingFaceSwarms/SmolSwarm-9B-GGUF"
    assert spec.file == _GGUF_DIR
    assert spec.quant == "Q8_0"
    assert spec.port == 7155
    assert spec.sampler is sampler_config.SMOLSWARM_CODING
    assert spec.max_tokens == 32768


def test_no_other_smolswarm_arm_exists() -> None:
    arms = [k for k in REGISTRY if k.startswith("smolswarm-")]
    assert arms == [_PRESET_ID]


def test_prereg_freezes_the_declared_arm() -> None:
    prereg = (_BENCH_DIR / "PREREG.md").read_text()
    for token in (
        _PRESET_ID,
        "524288",
        "131072",
        "q4_0",
        "1048576",
        "10240",
        "15380",
        "--reasoning off",
    ):
        assert token in prereg, token
