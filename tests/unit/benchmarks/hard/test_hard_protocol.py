"""Tests for the companion hard-suite protocol (gpumod-z8t1, E1).

The hard protocol is a *separate* hashed file that points at the main
``BenchProtocol`` by ``parent_protocol_hash``; ``BenchProtocol`` and its hash
stay byte-identical (FINDINGS Q5 option 1).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import yaml
from pydantic import ValidationError

from gpumod.benchmarks.hard.protocol import (
    HardSuiteProtocol,
    hard_protocol_hash,
    item_set_sha256,
    load_hard_protocol,
    suite_spec,
    verify_parent,
)
from gpumod.benchmarks.protocol import BenchProtocol, load_protocol, protocol_hash

REPO = Path(__file__).resolve().parents[4]
E2E_PROTOCOL = REPO / "tests/fixtures/bench_protocol/e2e/protocol.yaml"
HARD_FIXTURE = REPO / "tests/fixtures/hard_protocol/hard_protocol.yaml"

E2E_HASH = "sha256:fc6a33f7d1f019b30e05cfdc53b8a1f8970012572c566a117b5dea8392757757"
# Recorded once at GREEN (gpumod-z8t1); never edit — a change means the fixture moved.
HARD_FIXTURE_HASH = "sha256:2167e7f305ceb338fb4950fb4bd91f1aa81b78517715be94fa5879ddde592a81"

_SHA_A = "sha256:" + "a" * 64
_SHA_C = "sha256:" + "c" * 64


def _suite(**overrides: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "id": "A",
        "item_set_sha256": _SHA_A,
        "seeds": [1, 2, 3],
        "max_tokens": 32768,
        "timeout_s": 1800.0,
        "ctx_tiers": [],
        "grader_version": "multifile-v1",
    }
    base.update(overrides)
    return base


def _raw(**overrides: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "schema_version": 1,
        "name": "hard-test",
        "suite_version": 1,
        "parent_protocol_hash": E2E_HASH,
        "arms": ["qwen36-27b", "qwen4-35b-a3b-strata-bal"],
        "suites": [
            _suite(),
            _suite(
                id="C",
                item_set_sha256=_SHA_C,
                seeds=[1042, 1043],
                ctx_tiers=[65536, 131072],
                grader_version="exact-int-v1",
            ),
        ],
        "notes": "",
    }
    base.update(overrides)
    return base


def _make_hard(**overrides: Any) -> HardSuiteProtocol:
    """A valid two-arm, two-suite hard protocol with flat overrides."""
    return HardSuiteProtocol.model_validate(_raw(**overrides))


# --- the frozen parent ----------------------------------------------------------


def test_e2e_bench_protocol_hash_is_pinned() -> None:
    assert protocol_hash(load_protocol(E2E_PROTOCOL)) == (
        "sha256:fc6a33f7d1f019b30e05cfdc53b8a1f8970012572c566a117b5dea8392757757"
    )


def test_bench_protocol_has_no_hard_field() -> None:
    assert "hard" not in BenchProtocol.model_fields


def test_fixture_loads_and_parent_is_e2e_protocol() -> None:
    p = load_hard_protocol(HARD_FIXTURE)
    assert p.parent_protocol_hash == E2E_HASH
    verify_parent(p, load_protocol(E2E_PROTOCOL))


def test_hard_fixture_hash_is_pinned() -> None:
    assert hard_protocol_hash(load_hard_protocol(HARD_FIXTURE)) == HARD_FIXTURE_HASH


# --- hashing --------------------------------------------------------------------


def test_hard_hash_stable_across_key_order_and_whitespace(tmp_path: Path) -> None:
    raw = _raw()
    reordered = {k: raw[k] for k in reversed(list(raw))}
    reordered["suites"] = [{k: s[k] for k in reversed(list(s))} for s in raw["suites"]]
    a = tmp_path / "a.yaml"
    b = tmp_path / "b.yaml"
    a.write_text(yaml.safe_dump(raw, sort_keys=True))
    b.write_text("\n\n" + yaml.safe_dump(reordered, sort_keys=False, indent=4) + "\n\n")
    assert hard_protocol_hash(load_hard_protocol(a)) == hard_protocol_hash(load_hard_protocol(b))


def test_hard_hash_ignores_notes() -> None:
    assert hard_protocol_hash(_make_hard(notes="x")) == hard_protocol_hash(_make_hard(notes="y"))


@pytest.mark.parametrize(
    ("field", "change"),
    [
        ("suite_version", {"suite_version": 2}),
        ("parent_protocol_hash", {"parent_protocol_hash": "sha256:" + "0" * 64}),
        ("seeds", {"suites": [_suite(seeds=[1, 2, 4])]}),
        ("max_tokens", {"suites": [_suite(max_tokens=16384)]}),
        ("item_set_sha256", {"suites": [_suite(item_set_sha256="sha256:" + "b" * 64)]}),
    ],
)
def test_hard_hash_changes_when_field_changes(field: str, change: dict[str, Any]) -> None:
    base = _make_hard(suites=[_suite()])
    changed = _make_hard(**{"suites": [_suite()], **change})
    assert hard_protocol_hash(base) != hard_protocol_hash(changed), field


# --- validation -----------------------------------------------------------------


def test_unknown_key_rejected() -> None:
    with pytest.raises(ValidationError):
        _make_hard(extra_field=1)
    with pytest.raises(ValidationError):
        _make_hard(suites=[_suite(bogus=True)])


@pytest.mark.parametrize(
    "bad",
    [
        "a" * 64,  # missing prefix
        "sha256:" + "A" * 64,  # upper-case hex
        "sha256:" + "a" * 63,  # 63 hex
    ],
)
def test_sha256_fields_validated(bad: str) -> None:
    with pytest.raises(ValidationError):
        _make_hard(parent_protocol_hash=bad)
    with pytest.raises(ValidationError):
        _make_hard(suites=[_suite(item_set_sha256=bad)])


def test_duplicate_suite_ids_rejected() -> None:
    with pytest.raises(ValidationError, match="duplicate"):
        _make_hard(suites=[_suite(), _suite()])


@pytest.mark.parametrize(
    "arms",
    [
        ["qwen36-27b", "qwen36-27b"],
        ["qwen36-27b", "not-a-registry-id"],
        [],
    ],
)
def test_arms_validated(arms: list[str]) -> None:
    with pytest.raises(ValidationError):
        _make_hard(arms=arms)


@pytest.mark.parametrize(
    "suite",
    [
        _suite(seeds=[]),
        _suite(seeds=[1, 1]),
        _suite(ctx_tiers=[131072, 65536]),
        _suite(ctx_tiers=[65536, 65536]),
        _suite(ctx_tiers=[0, 65536]),
    ],
)
def test_seeds_and_ctx_tiers_validated(suite: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        _make_hard(suites=[suite])


def test_suites_must_be_non_empty() -> None:
    with pytest.raises(ValidationError):
        _make_hard(suites=[])


# --- lookups --------------------------------------------------------------------


def test_suite_spec_lookup_and_miss() -> None:
    p = _make_hard()
    assert suite_spec(p, "A").id == "A"
    assert suite_spec(p, "C").ctx_tiers == (65536, 131072)
    with pytest.raises(ValueError, match="B"):
        suite_spec(p, "B")


def test_verify_parent_rejects_hash_mismatch() -> None:
    p = _make_hard(parent_protocol_hash="sha256:" + "0" * 64)
    with pytest.raises(ValueError, match="parent_protocol_hash"):
        verify_parent(p, load_protocol(E2E_PROTOCOL))


def test_verify_parent_rejects_arm_not_in_parent() -> None:
    # a REGISTRY id that is not one of the e2e parent's two arms
    from gpumod.benchmarks.model_registry import REGISTRY

    parent = load_protocol(E2E_PROTOCOL)
    parent_ids = {a.id for a in parent.arms}
    outsider = next(k for k in REGISTRY if k not in parent_ids)
    p = _make_hard(arms=["qwen36-27b", outsider])
    with pytest.raises(ValueError, match=outsider):
        verify_parent(p, parent)


def test_item_set_sha256_is_order_insensitive_and_content_sensitive() -> None:
    items = [{"family": "H1", "variant": "v01", "n": 3}, {"family": "H2", "variant": "v02"}]
    h = item_set_sha256(items)
    assert h.startswith("sha256:")
    assert len(h) == len("sha256:") + 64
    assert item_set_sha256(list(reversed(items))) == h
    assert item_set_sha256([{"n": 3, "variant": "v01", "family": "H1"}, items[1]]) == h
    assert item_set_sha256([{**items[0], "n": 4}, items[1]]) != h
    assert item_set_sha256(items[:1]) != h
