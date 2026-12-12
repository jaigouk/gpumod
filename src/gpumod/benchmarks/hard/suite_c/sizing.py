"""Size suite C haystacks to a token tier and freeze them as item specs (gpumod-zuxw.6, E3b).

A haystack's size is set by its module count. :func:`fit_item` bisects that
count against a pluggable :class:`TokenCounter` until the first sub-question's
prompt lands in ``[tier * (1 - tolerance), tier]``, then freezes the result as
a :class:`SuiteCItem`. The item is sized once, with one counter, and is then
identical for every arm (arms have different tokenizers; their live prompt
token counts are only recorded at run time, never used to re-size).

Seed choice across tiers: a chain's names, values and answers depend only on
the seed, so ``(seed, "64k")`` and ``(seed, "128k")`` ask the same three
questions with different filler and depths. :func:`build_item_set` crosses
seeds with tiers and therefore yields correlated items across tiers;
:func:`seeds_per_tier` + :func:`build_item_set_per_tier` draw disjoint seeds
per tier, which keeps tiers independent and is the recommended layout.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any, Final, Protocol

from pydantic import BaseModel, ConfigDict, Field, field_validator

from gpumod.benchmarks.hard.suite_c.generator import (
    GENERATOR_VERSION,
    MIN_MODULES,
    SuiteCError,
    build_prompt,
    generate_haystack,
    haystack_sha256,
)

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Mapping, Sequence

TIERS: Final[Mapping[str, int]] = {"64k": 65_536, "128k": 131_072, "200k": 204_800}
DEFAULT_TOLERANCE: Final = 0.03
DEFAULT_CHARS_PER_TOKEN: Final = 3.5
DEFAULT_MAX_CALLS: Final = 24


class TokenCountError(SuiteCError):
    """The token counter could not count a prompt (infrastructure failure)."""


class SizingError(SuiteCError):
    """No module count puts the prompt inside the tier window."""


class TokenCounter(Protocol):
    """Counts the tokens of a prompt."""

    async def count(self, text: str) -> int: ...


class CharRatioCounter:
    """Offline estimator: ``ceil(len(text) / chars_per_token)``."""

    def __init__(self, chars_per_token: float = DEFAULT_CHARS_PER_TOKEN) -> None:
        if chars_per_token <= 0:
            raise ValueError(f"chars_per_token must be > 0, got {chars_per_token}")
        self.chars_per_token = chars_per_token
        self.label = f"char-ratio-{chars_per_token:g}"

    async def count(self, text: str) -> int:
        return math.ceil(len(text) / self.chars_per_token)


class _CountsTokens(Protocol):
    async def count_tokens(self, text: str) -> int | None: ...


class ServerTokenCounter:
    """Live counter: wraps a client's ``/tokenize``-backed ``count_tokens``."""

    label: Final = "server"

    def __init__(self, client: _CountsTokens) -> None:
        self._client = client

    async def count(self, text: str) -> int:
        n = await self._client.count_tokens(text)
        if n is None:
            raise TokenCountError(f"server could not count a {len(text)}-char prompt")
        return n


def _counter_label(counter: TokenCounter) -> str:
    label = getattr(counter, "label", None)
    return label if isinstance(label, str) else type(counter).__name__


class SuiteCItem(BaseModel):
    """One frozen suite C item: the row of the item set, identical for every arm."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    haystack_seed: int
    tier: str
    n_modules: int = Field(ge=MIN_MODULES)
    generator_version: str
    prompt_sha256: str  # haystack_sha256 at sizing time
    sized_tokens: int = Field(ge=0)  # counter's count of build_prompt(h, 0)
    counter: str  # e.g. "char-ratio-3.5" | "server"

    @field_validator("tier")
    @classmethod
    def _known_tier(cls, value: str) -> str:
        tier_tokens(value)
        return value


def tier_tokens(tier: str) -> int:
    """Token budget of ``tier``; ``ValueError`` listing :data:`TIERS` if unknown."""
    try:
        return TIERS[tier]
    except KeyError:
        raise ValueError(f"unknown tier {tier!r}; expected one of {sorted(TIERS)}") from None


def tier_fits(tier: str, ctx_size: int, max_tokens: int) -> bool:
    """Whether a ``tier`` prompt plus ``max_tokens`` of output fits ``ctx_size``."""
    return tier_tokens(tier) + max_tokens <= ctx_size


async def fit_item(
    seed: int,
    tier: str,
    counter: TokenCounter,
    *,
    tolerance: float = DEFAULT_TOLERANCE,
    max_calls: int = DEFAULT_MAX_CALLS,
) -> SuiteCItem:
    """Size the ``seed`` haystack to ``tier`` and freeze it.

    Returns the largest module count whose first-question prompt counts within
    ``[tier * (1 - tolerance), tier]``; never a prompt above the tier.

    Raises:
        ValueError: unknown tier.
        SizingError: no module count lands in the window within ``max_calls``
            counter calls.
        TokenCountError: the counter failed.
    """
    budget = tier_tokens(tier)
    floor = budget * (1 - tolerance)
    calls = 0
    counts: dict[int, int] = {}

    def fail(reason: str, n: int) -> SizingError:
        return SizingError(
            f"seed {seed}, tier {tier}: {reason} (last n_modules {n}, "
            f"count {counts.get(n)}, window [{math.ceil(floor)}, {budget}], calls {calls})"
        )

    async def count(n: int) -> int:
        nonlocal calls
        if n not in counts:
            if calls >= max_calls:
                raise fail(f"max_calls {max_calls} exhausted", n)
            calls += 1
            counts[n] = await counter.count(build_prompt(generate_haystack(seed, n), 0))
        return counts[n]

    if await count(MIN_MODULES) > budget:
        raise fail("the smallest haystack is above the tier", MIN_MODULES)
    lo = await _largest_within(count, budget, counts[MIN_MODULES])
    if counts[lo] < floor:
        raise fail("the largest haystack under the tier is below the window", lo)
    return SuiteCItem(
        haystack_seed=seed,
        tier=tier,
        n_modules=lo,
        generator_version=GENERATOR_VERSION,
        prompt_sha256=haystack_sha256(generate_haystack(seed, lo)),
        sized_tokens=counts[lo],
        counter=_counter_label(counter),
    )


async def _largest_within(
    count: Callable[[int], Awaitable[int]], budget: int, smallest: int
) -> int:
    """Largest module count whose prompt counts ``<= budget``.

    Requires ``count(MIN_MODULES) == smallest <= budget``. Doubles an estimate
    until it overshoots, then bisects; valid because the rendered length
    strictly increases with the module count.
    """
    # Invariant: count(lo) <= budget < count(hi); hi is None until found.
    lo = MIN_MODULES
    probe = max(MIN_MODULES + 1, math.floor(MIN_MODULES * budget / max(smallest, 1)))
    hi: int | None = None
    while hi is None:
        if await count(probe) > budget:
            hi = probe
        else:
            lo, probe = probe, probe * 2
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if await count(mid) > budget:
            hi = mid
        else:
            lo = mid
    return lo


async def build_item_set(
    seeds: Sequence[int], tiers: Sequence[str], counter: TokenCounter
) -> list[SuiteCItem]:
    """Every ``(seed, tier)`` pair, seeds outer. Tiers of one seed are correlated."""
    return [await fit_item(seed, tier, counter) for seed in seeds for tier in tiers]


def seeds_per_tier(
    tiers: Sequence[str], per_tier: int, *, first_seed: int = 0
) -> dict[str, tuple[int, ...]]:
    """Disjoint contiguous seed blocks, one per tier, in ``tiers`` order."""
    if per_tier < 1:
        raise ValueError(f"per_tier must be >= 1, got {per_tier}")
    plan: dict[str, tuple[int, ...]] = {}
    for pos, tier in enumerate(tiers):
        tier_tokens(tier)
        start = first_seed + pos * per_tier
        plan[tier] = tuple(range(start, start + per_tier))
    return plan


async def build_item_set_per_tier(
    plan: Mapping[str, Sequence[int]], counter: TokenCounter
) -> list[SuiteCItem]:
    """Items for a tier -> seeds plan (see :func:`seeds_per_tier`), tiers outer."""
    return [await fit_item(seed, tier, counter) for tier, seeds in plan.items() for seed in seeds]


def item_spec(item: SuiteCItem) -> dict[str, Any]:
    """JSON row for E1 ``item_set_sha256`` (covers ``prompt_sha256``)."""
    return item.model_dump(mode="json")
