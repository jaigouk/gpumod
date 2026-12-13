"""Offline suite B selftest through the full agent path (gpumod-evnw, G5)."""

from __future__ import annotations

from typing import TYPE_CHECKING

from gpumod.benchmarks.hard.suite_b import selftest

if TYPE_CHECKING:
    import pytest


def test_selftest_one_variant_per_family_passes(capsys: pytest.CaptureFixture[str]) -> None:
    assert selftest.main(["--count", "1"]) == 0
    out = capsys.readouterr().out
    for fid in ("B1", "B2", "B3", "B4"):
        assert f"{fid} selftest: 1/1 reference=1.0, 1/1 noop=0.0" in out
    assert "selftest ok" in out


def test_selftest_unknown_family_fails(capsys: pytest.CaptureFixture[str]) -> None:
    assert selftest.main(["--families", "B7", "--count", "1"]) == 1
    assert "unknown suite B family" in capsys.readouterr().out
