"""Tests for the adapter-based benchmark model registry (gpumod-nor9).

RED-first: pins the migrated REGISTRY, the frozen ModelSpec contract, the
CLI-choices-from-registry property, and the result-JSON identity schema.
"""

from __future__ import annotations

import dataclasses
import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

import pytest
import yaml

from gpumod.benchmarks.coding.sampler_config import (
    GEMMA_CODING,
    NON_THINKING,
    ORNITH_CODING,
    QWEN4_THINKING,
    THINKING_CODING,
    VIBETHINKER_CODING,
)
from gpumod.benchmarks.model_registry import REGISTRY, STRATA_SERVED_MODEL_ID, ModelSpec
from gpumod.benchmarks.normalizers import CodeAnswerNormalizer

_REPO_ROOT = Path(__file__).resolve().parents[3]


def _load_runner_module() -> Any:
    """Import scripts/run_qwen36_benchmark.py as a module (not a package)."""
    script_path = _REPO_ROOT / "scripts" / "run_qwen36_benchmark.py"
    # The script does sys.path.insert(0, <repo>/src) at import time; gpumod is
    # already importable so this is a no-op for us, but it must not error.
    sys.path.insert(0, str(_REPO_ROOT / "src"))
    spec = importlib.util.spec_from_file_location("_run_qwen36_benchmark", script_path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    # Register before exec so the script's @dataclass decorators can resolve
    # their own annotations via sys.modules[cls.__module__] (Python 3.12).
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


EXPECTED_IDS = {
    "qwen36-27b",
    "qwen36-35b-a3b",
    "qwen36-35b-a3b-iq4xs",
    "qwen36-27b-mtp-q4",
    "qwen36-35b-a3b-mtp-iq4xs",
    "qwen36-35b-a3b-mtp-iq4xs-preserve",
    "qwen35-35b-a3b-heretic-mtp-q3kl-preserve",
    "gemma4-e4b",
    "gemma4-e2b-qat-q2",
    "gemma4-e2b-qat-q4",
    "gemma4-12b-q4",
    "gemma4-12b-q5",
    "gemma4-12b-qat-mtp-q4",
    "gemma4-12b-q8",
    "gemma4-26b-a4b-q4",
    "gemma4-26b-a4b-qat-q4",
    "gemma4-26b-a4b-qat-mtp-q4",
    "gemma4-31b-qat-q4",
    "siq1-35b-q4km",
    "agentworld-35b-a3b-q4",
    "vibethinker-3b-q8",
    "ornith1-9b-q8",
    "ornith1-35b-q4km",
    "laguna-xs-2.1-q4km",
    # gpumod-hs69.7 bench arms
    "qwen36-27b-mtp-q4-b96k",
    "qwen38-27b-pi-q4xl-mtp",
    "inkling2-mini-q4xl-dspark",
    "caveling2-mini-nvfp4-dspark",
    "inkling2-mini-nvfp4-dspark",
    # gpumod-q545.3 bench arms
    "qwen38-27b-pi-q4xl-mtp-nb",
    "qwen4-35b-a3b-iq4xs",
    "qwen4-35b-a3b-iq4xs-nothink",
    # gpumod-w9of bench arm
    "qwen38-27b-iq3xxs",
    # gpumod-bqt2.3 retune arms (S4 = -e8: the C1 ladder kept the Q8_0 engram)
    "qwen4-35b-a3b-iq4xs-low",
    "qwen4-35b-a3b-iq4xs-t06",
    "qwen4-35b-a3b-iq4xs-e8",
    "qwen4-35b-a3b-iq4nl-e8",
    "qwen4-35b-a3b-strata-bal",
    "qwen4-35b-a3b-strata-bal-loop",
    # gpumod-95i6 GSQ-RCO IQ3_XXS bench arms
    "qwen4-35b-gsq-iq3xxs",
    "qwen4-35b-gsq-iq3xxs-low",
    "qwen4-35b-gsq-iq3xxs-xhigh",
    # gpumod-ru5q pi options arms (q6xl: smoke-rejected, registry-only)
    "qwen38-27b-pi-q4xl-mtp-sampler08",
    "qwen38-27b-pi-q4xl-mtp-xhigh",
    "qwen38-27b-pi-q4xl-mtp-q5xl",
    "qwen38-27b-pi-q4xl-mtp-q6xl",
    # gpumod-n34r Swift GSQ-RCO IQ3_XXS bench arms
    "swift-qwen4-35b-gsq-iq3xxs",
    "swift-qwen4-35b-gsq-iq3xxs-xhigh",
    "qwen4-35b-gsq-iq3xxs-xhigh-mtp",
    # gpumod-t7rl hard-suite pilot: the prod code-mode preset as an evaluated arm
    "swift-qwen4-35b-gsq-iq3xxs-xhigh-code",
    # gpumod-9gci Muse-Glimmer-1.5-30B screen arms (UD-Q4_K_XL, effort xhigh/low)
    "mg15-q4xl-xhigh",
    "mg15-q4xl-low",
    # gpumod-6npq bench arms (20261216): Strata Compact + Swift GSQ bench arms
    "qwen4-35b-a3b-strata-compact",
    "swift-qwen4-35b-gsq-iq2s-xhigh",
    "swift-qwen4-35b-gsq-iq3xxs-xhigh-moe",
    # gpumod-38l2.1 SmolSwarm-9B declared arm (Q8_0, 4 x 131072, q4_0 KV)
    "smolswarm-9b-q8-4x131072-kv4",
    # gpumod-fbx6 challenger arm (20261221_cascade3_vs_mg15 paired run)
    "cascade3-30b-iq4nl",
    # gpumod-4eip challenger arm (20261222_mg15_gsq_vs_mg15 paired run)
    "mg15-gsq-rco-iq3xxs",
}


class TestRegistryShape:
    def test_registry_non_empty(self) -> None:
        assert len(REGISTRY) > 0

    def test_every_value_is_modelspec(self) -> None:
        assert all(isinstance(v, ModelSpec) for v in REGISTRY.values())

    def test_every_key_matches_spec_id(self) -> None:
        for key, spec in REGISTRY.items():
            assert key == spec.id

    def test_all_expected_ids_present(self) -> None:
        assert set(REGISTRY) == EXPECTED_IDS

    def test_key_models_present(self) -> None:
        for key in (
            "qwen36-27b",
            "gemma4-26b-a4b-qat-mtp-q4",
            "vibethinker-3b-q8",
            "agentworld-35b-a3b-q4",
            "siq1-35b-q4km",
        ):
            assert key in REGISTRY


class TestModelSpecContract:
    def test_modelspec_is_frozen(self) -> None:
        spec = REGISTRY["qwen36-27b"]
        with pytest.raises(dataclasses.FrozenInstanceError):
            spec.id = "mutated"  # type: ignore[misc]

    def test_default_entry_defaults(self) -> None:
        spec = REGISTRY["qwen36-27b"]
        assert spec.normalizer is None
        assert spec.max_tokens == 32768
        assert spec.sampler == THINKING_CODING

    def test_gemma_entries_use_gemma_sampler(self) -> None:
        assert REGISTRY["gemma4-26b-a4b-qat-mtp-q4"].sampler == GEMMA_CODING
        assert REGISTRY["gemma4-12b-q4"].sampler == GEMMA_CODING

    def test_vibethinker_uses_vibethinker_sampler(self) -> None:
        assert REGISTRY["vibethinker-3b-q8"].sampler == VIBETHINKER_CODING

    def test_ornith_entries_use_ornith_sampler(self) -> None:
        assert REGISTRY["ornith1-9b-q8"].sampler == ORNITH_CODING
        assert REGISTRY["ornith1-35b-q4km"].sampler == ORNITH_CODING

    def test_qwen4_thinking_uses_qwen4_sampler(self) -> None:
        assert REGISTRY["qwen4-35b-a3b-iq4xs"].sampler == QWEN4_THINKING

    def test_qwen4_nothink_uses_non_thinking(self) -> None:
        assert REGISTRY["qwen4-35b-a3b-iq4xs-nothink"].sampler == NON_THINKING

    def test_qwen4_entries_identity(self) -> None:
        for key in ("qwen4-35b-a3b-iq4xs", "qwen4-35b-a3b-iq4xs-nothink"):
            spec = REGISTRY[key]
            assert spec.repo == "unsloth/Qwen4-35B-A3B-GGUF"
            assert spec.quant == "UD-IQ4_XS"
            assert spec.file == "Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf"
            assert spec.architecture == "moe-35B-A3B+engram"

    def test_pi_newbuild_twin_mirrors_pi(self) -> None:
        pi = REGISTRY["qwen38-27b-pi-q4xl-mtp"]
        twin = REGISTRY["qwen38-27b-pi-q4xl-mtp-nb"]
        for field in ("repo", "quant", "file", "architecture", "sampler", "normalizer"):
            assert getattr(twin, field) == getattr(pi, field), field
        assert twin.port != pi.port
        assert twin.service_id == twin.id

    def test_all_current_models_have_no_normalizer(self) -> None:
        assert all(spec.normalizer is None for spec in REGISTRY.values())

    def test_migrated_identity_fields(self) -> None:
        spec = REGISTRY["gemma4-26b-a4b-qat-mtp-q4"]
        assert spec.name == "Gemma 4 26B-A4B IT QAT UD-Q4_K_XL + MTP"
        assert spec.architecture == "moe-26B-A4B+mtp"
        assert spec.repo == "unsloth/gemma-4-26B-A4B-it-qat-GGUF"
        assert spec.quant == "QAT UD-Q4_K_XL"
        assert spec.file == "gemma-4-26B-A4B-it-qat-UD-Q4_K_XL.gguf"
        assert spec.port == 7110
        assert spec.service_id == "gemma4-26b-a4b-qat-mtp-q4"

    def test_gemma4_31b_qat_entry_present(self) -> None:
        # gpumod-clvg: dense 31B QAT arm for the 15-iter coding bench.
        assert "gemma4-31b-qat-q4" in REGISTRY
        spec = REGISTRY["gemma4-31b-qat-q4"]
        assert spec.port == 7111
        assert spec.architecture == "dense-31B"
        assert spec.sampler is GEMMA_CODING


class TestChoicesDeriveFromRegistry:
    """Add a known-arch model = one data entry, ZERO runner edits."""

    def test_choices_include_new_registry_entry(self) -> None:
        spec = ModelSpec(
            id="zzz-new",
            name="ZZZ New Model",
            architecture="dense-1B",
            repo="org/zzz-new-GGUF",
            quant="Q4_K_M",
            file="zzz-new-Q4_K_M.gguf",
            port=9999,
            service_id="zzz-new",
        )
        choices = [*sorted({**REGISTRY, "zzz-new": spec}), "all"]
        assert "zzz-new" in choices
        assert choices[-1] == "all"
        # No runner code changed: the choice came purely from the registry dict.


class TestModelJsonSchemaUnchanged:
    """`_model_identity` emits the exact 9-key schema of the baseline JSON."""

    def test_model_json_schema_unchanged(self) -> None:
        runner = _load_runner_module()
        spec = ModelSpec(
            id="schema-test",
            name="Schema Test",
            architecture="dense-1B",
            repo="org/schema-GGUF",
            quant="Q4_K_M",
            file="schema-Q4_K_M.gguf",
            port=1234,
            service_id="schema-test",
            sampler=GEMMA_CODING,
            normalizer=CodeAnswerNormalizer(),  # non-None: must NOT leak into JSON
            max_tokens=1024,
        )
        identity = runner._model_identity(spec)
        # json.dumps must not raise on the normalizer object.
        loaded = json.loads(json.dumps(identity))
        assert set(loaded.keys()) == {
            "id",
            "name",
            "architecture",
            "repo",
            "quant",
            "file",
            "port",
            "service_id",
            "sampler",
        }
        # sampler is the full 6-key to_dict()
        assert set(loaded["sampler"].keys()) == {
            "temperature",
            "top_p",
            "top_k",
            "min_p",
            "presence_penalty",
            "repetition_penalty",
        }

    def test_matches_committed_baseline_keys(self) -> None:
        baseline_path = (
            _REPO_ROOT
            / "docs"
            / "benchmarks"
            / "20260625_unified"
            / "result_gemma4-26b-a4b-qat-mtp-q4.json"
        )
        baseline = json.loads(baseline_path.read_text())
        runner = _load_runner_module()
        spec = REGISTRY["gemma4-26b-a4b-qat-mtp-q4"]
        identity = runner._model_identity(spec)
        assert set(identity.keys()) == set(baseline["model"].keys())
        assert set(identity["sampler"].keys()) == set(baseline["model"]["sampler"].keys())


class TestGsqIq3xxsEntries:
    """gpumod-95i6 GSQ-RCO IQ3_XXS arms (3-bit-class sibling of the retune epic)."""

    GSQ = ("qwen4-35b-gsq-iq3xxs", "qwen4-35b-gsq-iq3xxs-low")

    def test_gsq_entries_samplers(self) -> None:
        # Card thinking defaults (temp 1.0 / top-p 0.95 / top-k 20) = QWEN4_THINKING,
        # resolved by identity via config_names()/get_config (run_screen.sh:90 pattern).
        for key in self.GSQ:
            assert REGISTRY[key].sampler == QWEN4_THINKING, key

    def test_gsq_ports_unique_among_registry_and_presets(self) -> None:
        ports = {"qwen4-35b-gsq-iq3xxs": 7134, "qwen4-35b-gsq-iq3xxs-low": 7135}
        others = {k: s.port for k, s in REGISTRY.items() if k not in self.GSQ}
        assert not (set(ports.values()) & set(others.values()))
        preset_ports = {
            yaml.safe_load(p.read_text()).get("port")
            for p in (_REPO_ROOT / "presets").rglob("*.yaml")
            if p.name not in ("qwen4-35b-gsq-iq3xxs.yaml", "qwen4-35b-gsq-iq3xxs-low.yaml")
        }
        assert not (set(ports.values()) & preset_ports)

    def test_gsq_repo_and_file(self) -> None:
        for key in self.GSQ:
            spec = REGISTRY[key]
            assert spec.repo == "ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF"
            assert spec.file == "Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf"
            assert spec.service_id == spec.id
            assert spec.quant == "IQ3_XXS + ngram Q8_0"
            assert spec.architecture == "moe-35B-A3B+engram-ngram"


class TestSwiftGsqEntries:
    """gpumod-n34r Swift GSQ-RCO IQ3_XXS arms (ukisai post-train on the ISTA allocation)."""

    SWIFT = {"swift-qwen4-35b-gsq-iq3xxs": 7142, "swift-qwen4-35b-gsq-iq3xxs-xhigh": 7141}

    def test_swift_entries_sampler_is_qwen4_thinking(self) -> None:
        # The card's embedded sampler (temp 1.0 / top-p 0.95 / top-k 20) = QWEN4_THINKING.
        for key in self.SWIFT:
            assert REGISTRY[key].sampler is QWEN4_THINKING, key

    def test_swift_ports_unique_among_registry_and_presets(self) -> None:
        for key, port in self.SWIFT.items():
            assert REGISTRY[key].port == port, key
        others = {s.port for k, s in REGISTRY.items() if k not in self.SWIFT}
        assert not (set(self.SWIFT.values()) & others)
        preset_ports = {
            yaml.safe_load(p.read_text()).get("port")
            for p in (_REPO_ROOT / "presets").rglob("*.yaml")
            if p.stem not in self.SWIFT
        }
        assert not (set(self.SWIFT.values()) & preset_ports)

    def test_swift_repo_file_and_quant(self) -> None:
        for key in self.SWIFT:
            spec = REGISTRY[key]
            assert spec.repo == "ukisai/Swift-Qwen4-35B-A3B-GSQ-RCO-GGUF"
            assert spec.file == "Swift-Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf"
            assert spec.service_id == spec.id
            assert spec.quant == "IQ3_XXS + ngram Q8_0"
            assert spec.architecture == "moe-35B-A3B+engram-ngram"


class TestSwiftCodeModeEntry:
    """gpumod-t7rl: the prod code-mode preset (modes/code.yaml) as a hard-suite pilot arm."""

    CODE = "swift-qwen4-35b-gsq-iq3xxs-xhigh-code"

    def test_code_entry_is_the_prod_preset_endpoint(self) -> None:
        spec = REGISTRY[self.CODE]
        preset = yaml.safe_load((_REPO_ROOT / "presets" / "llm" / f"{self.CODE}.yaml").read_text())
        assert spec.service_id == preset["id"] == self.CODE
        assert spec.port == preset["port"] == 7145

    def test_code_entry_mirrors_the_measured_bench_arm(self) -> None:
        code, bench = REGISTRY[self.CODE], REGISTRY["swift-qwen4-35b-gsq-iq3xxs-xhigh"]
        assert code.sampler is QWEN4_THINKING
        for field in ("repo", "quant", "file", "architecture", "max_tokens"):
            assert getattr(code, field) == getattr(bench, field), field


class TestQwen4RetuneEntries:
    """gpumod-bqt2.3 arms S1, S2, S3, S5, S6 (epic arms table)."""

    LLAMACPP = ("qwen4-35b-a3b-iq4xs-low", "qwen4-35b-a3b-iq4xs-e8", "qwen4-35b-a3b-iq4nl-e8")
    STRATA = ("qwen4-35b-a3b-strata-bal", "qwen4-35b-a3b-strata-bal-loop")
    T06 = "qwen4-35b-a3b-iq4xs-t06"
    # Arms from before this epic; their ports/services are already taken by design.
    PRE_EXISTING = frozenset({"qwen4-35b-a3b-iq4xs", "qwen4-35b-a3b-iq4xs-nothink"})

    def test_qwen4_retune_samplers(self) -> None:
        for key in (*self.LLAMACPP, *self.STRATA):
            assert REGISTRY[key].sampler == QWEN4_THINKING, key
        assert REGISTRY[self.T06].sampler == THINKING_CODING

    def test_t06_entry_reuses_q545_service(self) -> None:
        t06, q545 = REGISTRY[self.T06], REGISTRY["qwen4-35b-a3b-iq4xs"]
        assert t06.service_id == "qwen4-35b-a3b-iq4xs"
        assert t06.port == 7126
        for field in ("repo", "quant", "file", "architecture"):
            assert getattr(t06, field) == getattr(q545, field), field

    def test_llamacpp_entries_identity(self) -> None:
        ports = {
            "qwen4-35b-a3b-iq4xs-low": (7131, "UD-IQ4_XS"),
            "qwen4-35b-a3b-iq4xs-e8": (7132, "UD-IQ4_XS"),
            "qwen4-35b-a3b-iq4nl-e8": (7133, "UD-IQ4_NL"),
        }
        for key, (port, quant) in ports.items():
            spec = REGISTRY[key]
            assert spec.service_id == key
            assert spec.port == port
            assert spec.repo == "unsloth/Qwen4-35B-A3B-GGUF"
            assert spec.file == f"Qwen4-35B-A3B-{quant}-00001-of-00002.gguf"
            assert spec.quant.startswith(quant)
            assert spec.architecture.startswith("moe-35B-A3B+engram")

    def test_strata_entries_identity(self) -> None:
        # 7130 was taken by the iq2s-bench preset; registry-only arms get unique ports.
        ports = {"qwen4-35b-a3b-strata-bal": 7153, "qwen4-35b-a3b-strata-bal-loop": 7136}
        for key, port in ports.items():
            spec = REGISTRY[key]
            assert spec.port == port
            assert spec.service_id == key  # transient systemd-run unit name
            assert spec.repo == "strata-engine/Qwen4-35B-A3B-Strata"
            assert spec.file == "Qwen4-35B-A3B-Balanced.strata"
            assert spec.quant == "Strata-Balanced"

    def test_strata_served_model_id(self) -> None:
        # /v1/models on the hand smoke (2026-12-06); the registry ids stay -strata-bal*.
        assert STRATA_SERVED_MODEL_ID == "qwen4-35b-a3b-balanced"
        assert STRATA_SERVED_MODEL_ID not in REGISTRY

    def test_retune_ports_unique_among_registry_and_presets(self) -> None:
        # gpumod-us6p: the post-hoc GSQ xhigh arm took port 7136, which the ABANDONED
        # strata-bal-loop arm (bqt2 C2: no adopted row, never started) also holds.
        # Abandoned strata arms are exempt from the uniqueness demand.
        abandoned = {"qwen4-35b-a3b-strata-bal-loop"}
        presets = {}
        for path in (_REPO_ROOT / "presets").rglob("*.yaml"):
            raw = yaml.safe_load(path.read_text())
            if isinstance(raw, dict) and "id" in raw:
                presets[raw["id"]] = raw.get("port")
        retune = [
            spec
            for key, spec in REGISTRY.items()
            if key.startswith("qwen4-35b-a3b-") and key not in self.PRE_EXISTING
        ]
        assert len(retune) >= 5
        checked = []
        for spec in retune:
            if spec.id in abandoned:
                continue
            # S2 deliberately reuses an existing preset (service + port 7126): exempt.
            if spec.service_id != spec.id and spec.service_id in presets:
                assert presets[spec.service_id] == spec.port, spec.id
                continue
            others = [s.port for k, s in REGISTRY.items() if k != spec.id and k not in abandoned]
            assert spec.port not in others, spec.id
            # The arm's own preset (Part B) may carry the same port.
            preset_ports = [p for pid, p in presets.items() if pid != spec.service_id]
            assert spec.port not in preset_ports, spec.id
            checked.append(spec.port)
        # 7136 (strata-bal-loop) is abandoned, hence skipped above.
        # 7130 went to the iq2s-bench preset; strata-bal/strata-compact take 7153/7154.
        assert sorted(checked) == [7131, 7132, 7133, 7153, 7154]
