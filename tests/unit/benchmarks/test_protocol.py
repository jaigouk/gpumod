"""Unit tests for the versioned bench protocol (gpumod-n40t.1).

Every protocol is built through ``protocol_factory`` — no test hard-codes a
grader version or a committed protocol fixture.
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

import pytest
from pydantic import ValidationError

if TYPE_CHECKING:
    from pathlib import Path

from gpumod.benchmarks.coding.grading import GRADER_VERSION
from gpumod.benchmarks.coding.sampler_config import get_config
from gpumod.benchmarks.protocol import (
    ArmProtocol,
    BenchProtocol,
    MixedProtocolError,
    ModelPin,
    ProtocolCheck,
    VramFloorPolicy,
    arm,
    check_uniform,
    load_protocol,
    protocol_hash,
    result_stamp,
    stamp,
)
from tests.unit.benchmarks.protocol_factory import make_protocol, write_protocol

# --- load / hash ------------------------------------------------------------


def test_load_roundtrip_via_tmp_yaml(tmp_path: Path) -> None:
    path = write_protocol(tmp_path / "p.yaml")
    assert load_protocol(path) == make_protocol()


def test_hash_is_stable_across_key_order_and_whitespace(tmp_path: Path) -> None:
    base = make_protocol()
    reordered = {
        k: base.model_dump(mode="json")[k] for k in reversed(list(base.model_dump(mode="json")))
    }
    p2 = tmp_path / "reordered.yaml"
    p2.write_text(json.dumps(reordered, indent=4) + "\n\n")
    assert protocol_hash(load_protocol(p2)) == protocol_hash(base)


def test_hash_ignores_notes(tmp_path: Path) -> None:
    a = make_protocol()
    b = make_protocol(notes="operator decided something on 2026-12-07")
    assert a.notes != b.notes
    assert protocol_hash(a) == protocol_hash(b)


def test_hash_changes_when_sampler_changes() -> None:
    llm = ArmProtocol(id="qwen36-27b", engine="llamacpp", sampler="non_thinking")
    strata = ArmProtocol(id="qwen4-35b-a3b-strata-bal", engine="strata", sampler="qwen4_thinking")
    changed = make_protocol(arms=(llm, strata))
    assert protocol_hash(changed) != protocol_hash(make_protocol())
    # The changed arm really uses a different sampler recipe than the default.
    assert get_config("non_thinking") != get_config("thinking_coding")


# --- schema validation ------------------------------------------------------


def test_unknown_key_rejected() -> None:
    with pytest.raises(ValidationError):
        make_protocol(scheme_version=1)


def test_incumbent_must_be_an_arm() -> None:
    with pytest.raises(ValidationError, match="incumbent"):
        make_protocol(incumbent="gemma4-e4b")


def test_duplicate_arm_ids_rejected() -> None:
    a = ArmProtocol(id="qwen36-27b", engine="llamacpp", sampler="thinking_coding")
    b = ArmProtocol(id="qwen36-27b", engine="vllm", sampler="thinking_coding")
    with pytest.raises(ValidationError, match="duplicate"):
        make_protocol(arms=(a, b))


def test_unknown_registry_id_rejected() -> None:
    bad = ArmProtocol(id="no-such-model", engine="llamacpp", sampler="thinking_coding")
    with pytest.raises(ValidationError, match="REGISTRY"):
        make_protocol(arms=(bad,))


def test_unknown_sampler_name_rejected() -> None:
    bad = ArmProtocol(id="qwen36-27b", engine="llamacpp", sampler="greedy")
    with pytest.raises(ValidationError, match="sampler"):
        make_protocol(arms=(bad,))


# --- model pins -------------------------------------------------------------


def _pin(**overrides: Any) -> ModelPin:
    fields: dict[str, Any] = {
        "repo": "unsloth/Qwen3.6-27B-GGUF",
        "revision": "a" * 40,
        "local_dir": "~/models/Qwen3.6-27B",
        "files": ("Qwen3.6-27B-Q4_K_M.gguf",),
    }
    fields.update(overrides)
    return ModelPin.model_validate(fields)


def test_model_pin_rejects_branch_revision() -> None:
    with pytest.raises(ValidationError, match="40-hex"):
        _pin(revision="main")


def test_model_pin_rejects_home_path() -> None:
    with pytest.raises(ValidationError, match="home path"):
        _pin(local_dir="/home/operator/models/Qwen3.6-27B")


def test_model_pin_rejects_relative_file_prefix() -> None:
    with pytest.raises(ValidationError, match="'./'"):
        _pin(files=("./shard-1.gguf",))


# --- safety policies --------------------------------------------------------


def test_default_safety_is_vram_floor_1000_for_every_engine() -> None:
    for engine in ("llamacpp", "strata", "vllm"):
        a = ArmProtocol(id="qwen36-27b", engine=engine, sampler="thinking_coding")  # type: ignore[arg-type]
        assert a.safety == VramFloorPolicy(policy="vram_floor", min_free_mib=1000)


def test_safety_policy_discriminator_roundtrip(tmp_path: Path) -> None:
    from gpumod.benchmarks.protocol import StressProbePolicy

    a = ArmProtocol(
        id="qwen36-27b",
        engine="llamacpp",
        sampler="thinking_coding",
        safety=StressProbePolicy(
            policy="stress_probe", max_pinned_host_mib=2048, min_memavail_mib=4096
        ),
    )
    p = make_protocol(
        arms=(
            a,
            ArmProtocol(id="qwen4-35b-a3b-strata-bal", engine="strata", sampler="qwen4_thinking"),
        )
    )
    dumped = p.model_dump(mode="json")
    assert dumped["arms"][0]["safety"]["policy"] == "stress_probe"
    assert BenchProtocol.model_validate(dumped) == p


# --- AgentWorld sampling ----------------------------------------------------


def test_fixed_temperature_requires_temperature() -> None:
    with pytest.raises(ValidationError, match="requires temperature"):
        make_protocol(agentworld={"sampling": "fixed_temperature"})


def test_arm_sampler_forbids_temperature() -> None:
    with pytest.raises(ValidationError, match="forbids temperature"):
        make_protocol(agentworld={"sampling": "arm_sampler", "temperature": 0.6})


def test_domains_are_reordered_into_dataset_order() -> None:
    p = make_protocol(agentworld={"domains": ("web", "mcp")})
    assert p.agentworld.domains == ("mcp", "web")


def test_unknown_domain_rejected() -> None:
    with pytest.raises(ValidationError, match="domains"):
        make_protocol(agentworld={"domains": ("mars",)})


# --- stage rules ------------------------------------------------------------


def test_secondary_stage_allows_no_coding_and_no_decision() -> None:
    p = make_protocol(stage="secondary", coding=None, decision=None)
    assert p.coding is None
    assert p.decision is None


def test_final_stage_requires_coding_and_decision() -> None:
    with pytest.raises(ValidationError, match="requires coding"):
        make_protocol(coding=None)
    with pytest.raises(ValidationError, match="requires decision"):
        # The factory does not set decision by default either.
        make_protocol(decision=None)


# --- arm lookup / stamp -----------------------------------------------------


def test_arm_lookup_and_miss() -> None:
    p = make_protocol()
    assert arm(p, "qwen36-27b") is p.arms[0]
    with pytest.raises(ValueError, match="not one of the protocol arms"):
        arm(p, "gemma4-e4b")


def test_stamp_carries_hash_path_arm_grader_version(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    p = make_protocol()
    s = stamp(p, tmp_path / "p.yaml", "qwen36-27b")
    assert s == {
        "hash": protocol_hash(p),
        "path": "p.yaml",
        "arm": "qwen36-27b",
        "grader_version": GRADER_VERSION,
    }


# --- uniformity -------------------------------------------------------------


def test_check_uniform_all_same_hash() -> None:
    pc = check_uniform({"a.json": "h1", "b.json": "h1"})
    assert pc == ProtocolCheck("h1", None)


def test_check_uniform_all_legacy_is_allowed() -> None:
    assert check_uniform({"a.json": None, "b.json": None}) == ProtocolCheck(None, None)


def test_check_uniform_mixed_raises_listing_files() -> None:
    with pytest.raises(MixedProtocolError) as excinfo:
        check_uniform({"a.json": "h1", "b.json": "h2"})
    assert "a.json" in str(excinfo.value)
    assert "b.json" in str(excinfo.value)


def test_check_uniform_legacy_plus_stamped_raises() -> None:
    with pytest.raises(MixedProtocolError):
        check_uniform({"a.json": None, "b.json": "h1"})


def test_check_uniform_override_records_reason_and_hashes() -> None:
    pc = check_uniform({"a.json": "h1", "b.json": None}, allow_mixed="operator ruled")
    assert pc.hash is None
    assert pc.override == {"reason": "operator ruled", "hashes": {"a.json": "h1", "b.json": None}}


# --- result stamp reading ---------------------------------------------------


def test_result_stamp_reads_hash_or_legacy() -> None:
    assert result_stamp({"protocol": {"hash": "h1"}}) == "h1"
    assert result_stamp({"protocol": {"hash": None}}) is None
    assert result_stamp({}) is None
    assert result_stamp({"protocol": "not-a-dict"}) is None


# --- factory ----------------------------------------------------------------


def test_factory_uses_grader_version_constant() -> None:
    # No literal grader version anywhere: the factory injects GRADER_VERSION,
    # and a bump in grading.py flows through (both calls read the constant).
    assert make_protocol().grader_version == GRADER_VERSION
    assert GRADER_VERSION in json.dumps(make_protocol().model_dump(mode="json", exclude={"notes"}))


def test_factory_overrides_replace_top_level_fields(tmp_path: Path) -> None:
    p = make_protocol(
        name="renamed",
        stage="secondary",
        coding=None,
        decision=None,
        coding_iterations=3,
        aw_sample_per_domain=2,
    )
    assert p.name == "renamed"
    assert p.coding is None
    assert p.decision is None
    assert p.agentworld.sample_per_domain == 2
    # coding_iterations applied before the explicit coding=None dropped it.
    path = write_protocol(tmp_path / "p.yaml", coding_iterations=7)
    loaded = load_protocol(path)
    assert loaded.coding is not None
    assert loaded.coding.iterations == 7
