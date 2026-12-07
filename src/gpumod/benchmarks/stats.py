"""Pure statistics for CI-based bench decisions (gpumod-n40t.2, rule quality-first-v1).

No scipy: everything is ``math`` + ``statistics.NormalDist``. Two building
blocks drive the rule:

- **Newcombe hybrid-score CI** (method 10, Newcombe 1998) for the difference of
  two binomial pass rates — the coding non-inferiority test. With
  ``s1, n1`` = incumbent and ``s2, n2`` = challenger, the interval is for
  ``p2 - p1`` (challenger minus incumbent):
  ``L = d - sqrt((p2-l2)^2 + (u1-p1)^2)``, ``U = d + sqrt((u2-p2)^2 + (p1-l1)^2)``
  where ``(l1, u1)`` / ``(l2, u2)`` are the arms' Wilson intervals.
- **paired-t CI / one-sided test** for the AgentWorld score difference over
  shared sample keys — diffs are ``b - a`` (challenger minus incumbent).

``t_sf`` uses the regularized incomplete beta (continued fraction), which also
gives an exact ``t_ppf`` by bisection — no coarse table, no Cornish-Fisher.
"""

from __future__ import annotations

import math
from collections.abc import Hashable, Mapping, Sequence
from dataclasses import dataclass
from statistics import NormalDist
from statistics import mean as _mean
from typing import TypeVar

K = TypeVar("K", bound=Hashable)

_NORM = NormalDist()
_MAXIT = 200
_EPS = 3e-12
_FPMIN = 1e-300


def _betacf(a: float, b: float, x: float) -> float:
    """Continued fraction for the regularized incomplete beta (NR 6.4)."""
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c, d = 1.0, 1.0 - qab * x / qap
    if abs(d) < _FPMIN:
        d = _FPMIN
    d = 1.0 / d
    h = d
    for m in range(1, _MAXIT + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < _FPMIN:
            d = _FPMIN
        c = 1.0 + aa / c
        if abs(c) < _FPMIN:
            c = _FPMIN
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < _FPMIN:
            d = _FPMIN
        c = 1.0 + aa / c
        if abs(c) < _FPMIN:
            c = _FPMIN
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < _EPS:
            break
    else:
        raise ValueError("betacf did not converge")
    return h


def _betai(a: float, b: float, x: float) -> float:
    """Regularized incomplete beta I_x(a, b)."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    bt = math.exp(
        math.lgamma(a + b)
        - math.lgamma(a)
        - math.lgamma(b)
        + a * math.log(x)
        + b * math.log(1.0 - x)
    )
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * _betacf(a, b, x) / a
    return 1.0 - bt * _betacf(b, a, 1.0 - x) / b


def t_sf(t: float, df: int) -> float:
    """Upper-tail probability of Student's t at ``t`` with ``df`` degrees of freedom."""
    if df < 1:
        raise ValueError("df must be >= 1")
    x = df / (df + t * t)
    p = 0.5 * _betai(df / 2.0, 0.5, x)
    return p if t > 0 else 1.0 - p


def t_ppf(q: float, df: int) -> float:
    """Quantile of Student's t (exact, by bisection on the exact upper tail)."""
    if not 0.0 < q < 1.0:
        raise ValueError("q must be in (0, 1)")
    if df < 1:
        raise ValueError("df must be >= 1")
    lo, hi = -1e4, 1e4
    target = 1.0 - q  # upper-tail probability at the q-quantile
    for _ in range(200):
        mid = (lo + hi) / 2
        if t_sf(mid, df) > target:
            lo = mid
        else:
            hi = mid
        if hi - lo < 1e-10:
            break
    return (lo + hi) / 2


def _z(confidence: float) -> float:
    """Two-sided z: the (1+confidence)/2 quantile of the standard normal."""
    return _NORM.inv_cdf((1.0 + confidence) / 2.0)


def mean_ci(xs: Sequence[float], *, confidence: float = 0.95) -> tuple[float, float, float]:
    """(mean, lower, upper) t interval. Degenerate when sd == 0 or n == 1."""
    n = len(xs)
    if n == 0:
        raise ValueError("mean_ci needs at least one sample")
    m = _mean(xs)
    if n == 1:
        return m, m, m
    sd = (sum((x - m) ** 2 for x in xs) / (n - 1)) ** 0.5
    if sd == 0.0:
        return m, m, m
    half = t_ppf((1.0 + confidence) / 2.0, n - 1) * sd / math.sqrt(n)
    return m, m - half, m + half


@dataclass(frozen=True)
class PairedDiff:
    """Paired differences ``b - a`` over the keys both mappings share."""

    n: int
    mean: float
    sd: float | None  # None when n < 2
    missing_in_a: int
    missing_in_b: int


def _sample_sd(xs: Sequence[float]) -> float | None:
    """Sample stdev; None when n < 2."""
    if len(xs) < 2:
        return None
    m = _mean(xs)
    return math.sqrt(sum((x - m) ** 2 for x in xs) / (len(xs) - 1))


def paired_diff(a: Mapping[K, float], b: Mapping[K, float]) -> PairedDiff:
    """Diff ``b - a`` over shared keys only; missing keys are counted, never imputed."""
    shared = [k for k in a if k in b]
    diffs = [b[k] - a[k] for k in shared]
    return PairedDiff(
        n=len(diffs),
        mean=_mean(diffs) if diffs else 0.0,
        sd=_sample_sd(diffs),
        missing_in_a=len(b) - len(shared),
        missing_in_b=len(a) - len(shared),
    )


def paired_ci(d: PairedDiff, *, confidence: float = 0.95) -> tuple[float, float]:
    """t CI of the paired mean. Degenerate bounds when sd is 0 or n < 2."""
    if d.sd is None or d.sd == 0.0:
        return d.mean, d.mean
    half = t_ppf((1.0 + confidence) / 2.0, d.n - 1) * d.sd / math.sqrt(d.n)
    return d.mean - half, d.mean + half


def paired_ni_p(d: PairedDiff, margin: float) -> float:
    """One-sided p for H0: mean paired diff <= -margin (t test).

    0 when sd == 0 and mean > -margin, 1 when sd == 0 otherwise; 1 when n < 2
    (a single pair can never demonstrate non-inferiority).
    """
    if d.n < 2:
        return 1.0
    if d.sd is None or d.sd == 0.0:
        return 0.0 if d.mean > -margin else 1.0
    t = (d.mean + margin) / (d.sd / math.sqrt(d.n))
    return t_sf(t, d.n - 1)


def wilson_ci(s: int, n: int, *, confidence: float = 0.95) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion s/n."""
    if n < 1:
        raise ValueError("wilson_ci needs n >= 1")
    if not 0 <= s <= n:
        raise ValueError(f"s={s} out of range for n={n}")
    z = _z(confidence)
    z2 = z * z
    p = s / n
    denom = 1.0 + z2 / n
    center = (p + z2 / (2 * n)) / denom
    half = z * math.sqrt(z2 / (4 * n * n) + p * (1.0 - p) / n) / denom
    return max(0.0, center - half), min(1.0, center + half)


def newcombe_diff_ci(
    s1: int, n1: int, s2: int, n2: int, *, confidence: float = 0.95
) -> tuple[float, float]:
    """Newcombe hybrid-score CI (method 10) for ``p2 - p1`` (2 minus 1).

    Arm 1 is the incumbent, arm 2 the challenger, matching the NI direction.
    """
    p1, p2 = s1 / n1, s2 / n2
    (l1, u1), (l2, u2) = (
        wilson_ci(s1, n1, confidence=confidence),
        wilson_ci(s2, n2, confidence=confidence),
    )
    d = p2 - p1
    low = d - math.sqrt((p2 - l2) ** 2 + (u1 - p1) ** 2)
    high = d + math.sqrt((u2 - p2) ** 2 + (p1 - l1) ** 2)
    return low, high


def newcombe_ni_p(s1: int, n1: int, s2: int, n2: int, margin: float) -> float:
    """One-sided p by CI inversion: the smallest alpha1 at which the
    (1 - 2*alpha1) Newcombe lower bound still clears ``-margin``.

    ``p < 0.025`` iff the 95% lower bound is above ``-margin``.
    """
    tol = 1e-6
    lo, hi = 1e-9, 0.5 - tol

    def lower(alpha1: float) -> float:
        return newcombe_diff_ci(s1, n1, s2, n2, confidence=1.0 - 2.0 * alpha1)[0]

    if lower(lo) > -margin:
        return 0.0
    if lower(hi) <= -margin:
        return 1.0
    while hi - lo > tol:
        mid = (lo + hi) / 2
        if lower(mid) > -margin:
            hi = mid
        else:
            lo = mid
    return (lo + hi) / 2


def holm(pvalues: Mapping[str, float]) -> dict[str, float]:
    """Holm step-down adjusted p-values (monotone, capped at 1)."""
    ordered = sorted(pvalues.items(), key=lambda kv: kv[1])
    m = len(ordered)
    adjusted: dict[str, float] = {}
    running = 0.0
    for i, (key, p) in enumerate(ordered):
        running = max(running, (m - i) * p)
        adjusted[key] = min(1.0, running)
    return adjusted


def n_paired_ni(sd: float, margin: float, *, alpha_one_sided: float, power: float) -> int:
    """Normal-approximation paired-sample n for a one-sided NI test."""
    if margin <= 0:
        raise ValueError("margin must be positive")
    z_a = _NORM.inv_cdf(1.0 - alpha_one_sided)
    z_b = _NORM.inv_cdf(power)
    return math.ceil(((z_a + z_b) * sd / margin) ** 2)


def n_binomial_ni(p: float, margin: float, *, alpha_one_sided: float, power: float) -> int:
    """Normal-approximation per-arm n for a binomial NI test (equal rates under H1)."""
    if not 0 < p < 1:
        raise ValueError("p must be in (0, 1)")
    if margin <= 0:
        raise ValueError("margin must be positive")
    z_a = _NORM.inv_cdf(1.0 - alpha_one_sided)
    z_b = _NORM.inv_cdf(power)
    # The difference of two independent proportions has sd sqrt(2 p(1-p) / n).
    return math.ceil(2.0 * ((z_a + z_b) * math.sqrt(p * (1.0 - p)) / margin) ** 2)
