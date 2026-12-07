"""Reference-value tests for the pure stats used by quality-first-v1 (gpumod-n40t.2).

Every expected number is the pre-registered reference from the ticket (computed
independently of the implementation): t table values, Wilson, Newcombe method
10, Holm, and the two power n formulas.
"""

from __future__ import annotations

import math

import pytest

from gpumod.benchmarks.stats import (
    PairedDiff,
    holm,
    mean_ci,
    n_binomial_ni,
    n_paired_ni,
    newcombe_diff_ci,
    newcombe_ni_p,
    paired_ci,
    paired_diff,
    paired_ni_p,
    t_ppf,
    t_sf,
    wilson_ci,
)


def test_t_ppf_matches_table() -> None:
    # Exact t table values (tolerance 1e-3): df1 12.706, df13 2.160, df73 1.666.
    assert t_ppf(0.975, 1) == pytest.approx(12.706, abs=1e-3)
    assert t_ppf(0.975, 13) == pytest.approx(2.160, abs=1e-3)
    assert t_ppf(0.95, 73) == pytest.approx(1.666, abs=1e-3)


def test_t_sf_inverts_t_ppf() -> None:
    for df in (1, 5, 13, 30, 200):
        for q in (0.05, 0.025, 0.0125, 0.9):
            t = t_ppf(1.0 - q, df)
            assert t_sf(t, df) == pytest.approx(q, abs=1e-9)
        # q = 0.5 lands on t ~ -3e-8, where float x = df/(df+t^2) rounds to 1.0;
        # a 1e-7 tolerance is all float64 can promise there.
        assert t_sf(t_ppf(0.5, df), df) == pytest.approx(0.5, abs=1e-7)


def test_mean_ci_reference() -> None:
    m, lo, hi = mean_ci([60.0, 55.0, 70.0])
    assert m == pytest.approx(61.6666666667)
    assert hi - m == pytest.approx(m - lo, abs=1e-12)
    # t(0.975, 2) = 4.303, sd = 7.6378 -> half = 4.303 * 7.6378/sqrt(3) = 18.97
    assert hi - m == pytest.approx(18.97, abs=1e-2)


def test_paired_diff_shared_keys_only_and_reports_missing() -> None:
    a = {"x": 10.0, "y": 20.0, "z": 30.0}
    b = {"x": 14.0, "y": 16.0, "w": 99.0}
    d = paired_diff(a, b)
    assert d.n == 2
    assert d.mean == 0.0  # (14-10) + (16-20) = 4 - 4
    assert d.missing_in_a == 1  # "w" only in b
    assert d.missing_in_b == 1  # "z" only in a
    assert d.sd == pytest.approx(math.sqrt(((4 - 0) ** 2 + (-4 - 0) ** 2) / 1))


def test_wilson_ci_reference() -> None:
    lo, hi = wilson_ci(74, 75)
    assert lo == pytest.approx(0.9283, abs=1e-4)
    assert hi == pytest.approx(0.9976, abs=1e-4)
    # Degenerate ends stay inside [0, 1].
    assert wilson_ci(0, 75)[0] == 0.0
    assert wilson_ci(75, 75)[1] == 1.0


def test_newcombe_reference_values() -> None:
    # Pre-registered Newcombe method-10 lower bounds (4 dp).
    assert newcombe_diff_ci(75, 75, 75, 75)[0] == pytest.approx(-0.0487, abs=1e-4)
    assert newcombe_diff_ci(75, 75, 74, 75)[0] == pytest.approx(-0.0717, abs=1e-4)
    assert newcombe_diff_ci(74, 75, 74, 75)[0] == pytest.approx(-0.0594, abs=1e-4)


def test_newcombe_ni_p_consistent_with_ci() -> None:
    # p < 0.025 iff the 95% lower bound clears -margin.
    for s1, s2, margin in ((75, 75, 0.05), (75, 74, 0.05), (74, 74, 0.05), (75, 74, 0.10)):
        p = newcombe_ni_p(s1, 75, s2, 75, margin)
        clear = newcombe_diff_ci(s1, 75, s2, 75)[0] > -margin
        assert (p < 0.025) == clear, (s1, s2, margin, p)


def test_paired_ni_p_consistent_with_ci() -> None:
    # A paired diff whose 95% lower bound clears the margin has p < 0.025.
    d = PairedDiff(n=14, mean=-10.36, sd=34.6, missing_in_a=0, missing_in_b=0)
    lo, _ = paired_ci(d)
    assert paired_ni_p(d, 10.0) < 0.025 if lo > -10.0 else paired_ni_p(d, 10.0) >= 0.025
    assert lo == pytest.approx(-10.36 - t_ppf(0.975, 13) * 34.6 / math.sqrt(14), abs=1e-9)


def test_paired_ni_p_zero_sd_edges() -> None:

    def _sd0(mean: float, n: int) -> PairedDiff:
        return PairedDiff(n=n, mean=mean, sd=0.0, missing_in_a=0, missing_in_b=0)

    one = PairedDiff(n=1, mean=50.0, sd=None, missing_in_a=0, missing_in_b=0)
    zero = PairedDiff(n=0, mean=0.0, sd=None, missing_in_a=2, missing_in_b=3)
    assert paired_ni_p(_sd0(-5.0, 3), 10.0) == 0.0
    assert paired_ni_p(_sd0(-15.0, 3), 10.0) == 1.0
    assert paired_ni_p(one, 10.0) == 1.0
    assert paired_ni_p(zero, 10.0) == 1.0


def test_holm_reference() -> None:
    adjusted = holm({"a": 0.01, "b": 0.04, "c": 0.03})
    assert adjusted == {"a": 0.03, "b": 0.06, "c": 0.06}


def test_n_paired_ni_reference() -> None:
    assert n_paired_ni(34.6, 10.0, alpha_one_sided=0.025, power=0.8) == 94
    assert n_paired_ni(34.6, 10.0, alpha_one_sided=0.0125, power=0.8) == 114


def test_n_binomial_ni_reference() -> None:
    assert n_binomial_ni(0.97, 0.05, alpha_one_sided=0.025, power=0.8) == 183
    assert n_binomial_ni(0.97, 0.10, alpha_one_sided=0.025, power=0.8) == 46
