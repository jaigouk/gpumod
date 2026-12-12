"""Suite A item model, seeded generation and registry (gpumod-qui4, Design 1 + 5)."""

from __future__ import annotations

import os
import re
import subprocess
import sys

import pytest

from gpumod.benchmarks.hard.protocol import item_set_sha256
from gpumod.benchmarks.hard.suite_a import FAMILIES
from gpumod.benchmarks.hard.suite_a.family import (
    DEFAULT_VARIANTS,
    SUITE_A_VERSION,
    build_family_items,
    build_registry,
    declared_test_names,
    item_sha256,
    variant_rng,
)
from tests.unit.benchmarks.hard.suite_a.fakes import FakeFamily


def test_same_seed_builds_identical_items() -> None:
    a = build_family_items(FakeFamily(), seed=3, count=5)
    b = build_family_items(FakeFamily(), seed=3, count=5)
    assert a == b
    assert [i.variant for i in a] == [0, 1, 2, 3, 4]
    assert all(i.seed == 3 and i.suite_version == SUITE_A_VERSION for i in a)


def test_different_seed_changes_items() -> None:
    a = build_family_items(FakeFamily(), seed=0, count=5)
    b = build_family_items(FakeFamily(), seed=1, count=5)
    assert item_set_sha256(i.model_dump(mode="json") for i in a) != item_set_sha256(
        i.model_dump(mode="json") for i in b
    )


def test_variant_rng_is_keyed_by_family_variant_and_seed() -> None:
    draws = {
        (f, v, s): variant_rng(f, v, s).random()
        for f in ("H1", "H2")
        for v in (0, 1)
        for s in (0, 1)
    }
    assert len(set(draws.values())) == len(draws)
    assert variant_rng("H2", 1, 0).random() == draws[("H2", 1, 0)]


def test_item_set_hash_stable_across_hashseed_subprocesses() -> None:
    assert FAMILIES, "at least one family must be registered"
    code = (
        "from gpumod.benchmarks.hard.protocol import item_set_sha256\n"
        "from gpumod.benchmarks.hard.suite_a import FAMILIES, build_items\n"
        "for f in sorted(FAMILIES):\n"
        "    items = build_items(f, seed=0, count=4)\n"
        "    print(f, item_set_sha256(i.model_dump(mode='json') for i in items))\n"
    )
    outs = []
    for hashseed in ("1", "2"):
        env = {**os.environ, "PYTHONHASHSEED": hashseed}
        proc = subprocess.run(  # noqa: S603
            [sys.executable, "-c", code], capture_output=True, text=True, check=True, env=env
        )
        outs.append(proc.stdout)
    assert outs[0] == outs[1]
    assert outs[0].count("sha256:") == len(FAMILIES)


def test_item_sha256_changes_when_one_field_changes() -> None:
    item = build_family_items(FakeFamily(), seed=0, count=1)[0]
    base = item_sha256(item)
    assert base == item_sha256(item.model_copy())
    assert base.startswith("sha256:")
    assert item_sha256(item.model_copy(update={"prompt": item.prompt + " "})) != base
    assert item_sha256(item.model_copy(update={"variant": 5})) != base
    assert item_sha256(item.model_copy(update={"params": {"k": -1}})) != base


def test_build_items_rejects_declared_name_mismatch() -> None:
    with pytest.raises(ValueError, match="declared"):
        build_family_items(FakeFamily(mismatch_names=True), seed=0, count=2)


@pytest.mark.parametrize("n", [5, 13])
def test_build_items_rejects_test_count_outside_6_to_12(n: int) -> None:
    with pytest.raises(ValueError, match="6..12"):
        build_family_items(FakeFamily(test_count=n), seed=0, count=1)


def test_build_items_accepts_6_and_12_tests() -> None:
    assert len(build_family_items(FakeFamily(test_count=12), seed=0, count=1)[0].test_names) == 12
    assert len(build_family_items(FakeFamily(test_count=6), seed=0, count=1)[0].test_names) == 6


def test_build_items_rejects_colliding_variants() -> None:
    # Two variants whose content differs only by the variant index are a collision.
    with pytest.raises(ValueError, match="collid"):
        build_family_items(FakeFamily(constant_k=True), seed=0, count=3)


def test_build_items_rejects_wrong_answer_format() -> None:
    fam = FakeFamily(answer_format="multifile")
    with pytest.raises(ValueError, match="answer_format"):
        build_family_items(fam, seed=0, count=1)


def test_default_variant_count() -> None:
    assert 20 <= DEFAULT_VARIANTS <= 30
    assert len(build_family_items(FakeFamily(), seed=0)) == DEFAULT_VARIANTS


def test_declared_test_names_top_level_source_order() -> None:
    code = (
        "import x\n\ndef test_b():\n    pass\n\ndef helper():\n    def test_inner():\n"
        "        pass\n\nclass TestC:\n    def test_m(self):\n        pass\n\n"
        "def test_a():\n    pass\n"
    )
    assert declared_test_names(code) == ("test_b", "test_a")


def test_registry_ids_unique_and_match_H_pattern() -> None:  # noqa: N802
    assert FAMILIES
    for fid, fam in FAMILIES.items():
        assert re.fullmatch(r"H[1-5]", fid)
        assert fam.family_id == fid
    with pytest.raises(ValueError, match="duplicate"):
        build_registry((FakeFamily(family_id="H1"), FakeFamily(family_id="H1")))
    assert set(build_registry((FakeFamily(family_id="H1"),))) == {"H1"}


def test_item_rejects_bad_family_id_and_unsorted_paths() -> None:
    item = build_family_items(FakeFamily(), seed=0, count=1)[0]
    data = item.model_dump()
    with pytest.raises(ValueError, match="family_id"):
        type(item).model_validate({**data, "family_id": "X1"})
    with pytest.raises(ValueError, match="sorted"):
        type(item).model_validate(
            {**data, "answer_format": "multifile", "allowed_paths": ("b.py", "a.py")}
        )
    with pytest.raises(ValueError, match="single-file"):
        type(item).model_validate({**data, "allowed_paths": ("other.py",)})
