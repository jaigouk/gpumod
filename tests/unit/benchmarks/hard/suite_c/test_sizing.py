"""Tests for suite C token-tier sizing and the frozen item spec (gpumod-zuxw.6, E3b)."""

from __future__ import annotations

import math

import pytest
from pydantic import ValidationError

from gpumod.benchmarks.hard.protocol import item_set_sha256
from gpumod.benchmarks.hard.suite_c.generator import (
    GENERATOR_VERSION,
    MIN_MODULES,
    SuiteCError,
    build_prompt,
    generate_haystack,
    haystack_sha256,
)
from gpumod.benchmarks.hard.suite_c.sizing import (
    DEFAULT_TOLERANCE,
    TIERS,
    CharRatioCounter,
    ServerTokenCounter,
    SizingError,
    SuiteCItem,
    TokenCountError,
    build_item_set,
    build_item_set_per_tier,
    fit_item,
    item_spec,
    seeds_per_tier,
    tier_fits,
    tier_tokens,
)


class _FakeTokenizeClient:
    def __init__(self, result: int | None) -> None:
        self.result = result
        self.texts: list[str] = []

    async def count_tokens(self, text: str) -> int | None:
        self.texts.append(text)
        return self.result


class _ConstantCounter:
    def __init__(self, value: int) -> None:
        self.value = value
        self.calls = 0

    async def count(self, text: str) -> int:
        self.calls += 1
        return self.value


class _CallCountingCounter:
    def __init__(self) -> None:
        self.inner = CharRatioCounter()
        self.calls = 0

    async def count(self, text: str) -> int:
        self.calls += 1
        return await self.inner.count(text)


# --- counters ------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "ratio", "expected"),
    [("", 3.5, 0), ("a", 3.5, 1), ("abcdefg", 3.5, 2), ("abcdefgh", 3.5, 3), ("x" * 10, 2.0, 5)],
)
async def test_char_ratio_counter_counts_ceil_len_over_ratio(
    text: str, ratio: float, expected: int
) -> None:
    assert await CharRatioCounter(ratio).count(text) == expected
    assert expected == math.ceil(len(text) / ratio)


@pytest.mark.parametrize("ratio", [0, -1])
def test_char_ratio_counter_rejects_nonpositive_ratio(ratio: float) -> None:
    with pytest.raises(ValueError, match="chars_per_token"):
        CharRatioCounter(ratio)


def test_char_ratio_counter_label_names_ratio() -> None:
    assert CharRatioCounter().label == "char-ratio-3.5"
    assert CharRatioCounter(4.0).label == "char-ratio-4"


async def test_server_token_counter_returns_client_count() -> None:
    client = _FakeTokenizeClient(1234)
    counter = ServerTokenCounter(client)
    assert await counter.count("hello") == 1234
    assert client.texts == ["hello"]
    assert counter.label == "server"


async def test_server_token_counter_raises_token_count_error_on_none() -> None:
    counter = ServerTokenCounter(_FakeTokenizeClient(None))
    with pytest.raises(TokenCountError):
        await counter.count("hello")
    assert issubclass(TokenCountError, SuiteCError)


# --- tiers ---------------------------------------------------------------------


def test_tiers_are_the_three_documented_sizes() -> None:
    assert dict(TIERS) == {"64k": 65_536, "128k": 131_072, "200k": 204_800}


def test_unknown_tier_raises_value_error() -> None:
    with pytest.raises(ValueError, match="64k"):
        tier_tokens("32k")
    with pytest.raises(ValueError, match="32k"):
        tier_fits("32k", 262_144, 8192)


@pytest.mark.parametrize(
    ("tier", "ctx", "max_tokens", "fits"),
    [
        ("200k", 163_840, 8192, False),
        ("128k", 163_840, 8192, True),
        ("200k", 262_144, 8192, True),
        ("64k", 65_536, 1, False),
        ("64k", 65_536 + 8192, 8192, True),
    ],
)
def test_tier_fits_accounts_for_max_tokens(
    tier: str, ctx: int, max_tokens: int, fits: bool
) -> None:
    assert tier_fits(tier, ctx, max_tokens) is fits


# --- fit_item ------------------------------------------------------------------


@pytest.mark.parametrize("tier", ["64k", "128k", "200k"])
async def test_fit_item_lands_within_tolerance_and_never_above_tier(tier: str) -> None:
    counter = CharRatioCounter()
    item = await fit_item(7, tier, counter)
    budget = TIERS[tier]
    assert budget * (1 - DEFAULT_TOLERANCE) <= item.sized_tokens <= budget
    h = generate_haystack(7, item.n_modules)
    assert await counter.count(build_prompt(h, 0)) == item.sized_tokens
    # Largest n in the window: one more module overshoots the tier.
    bigger = generate_haystack(7, item.n_modules + 1)
    assert await counter.count(build_prompt(bigger, 0)) > budget
    assert item.haystack_seed == 7
    assert item.tier == tier
    assert item.generator_version == GENERATOR_VERSION
    assert item.counter == "char-ratio-3.5"
    assert item.n_modules >= MIN_MODULES


async def test_fit_item_raises_sizing_error_when_window_unreachable() -> None:
    with pytest.raises(SizingError, match="64k") as exc:
        await fit_item(3, "64k", _ConstantCounter(10**9))
    assert "seed 3" in str(exc.value)


async def test_fit_item_raises_sizing_error_when_window_too_narrow() -> None:
    # A zero tolerance window cannot be hit by whole-module steps.
    with pytest.raises(SizingError):
        await fit_item(3, "64k", CharRatioCounter(), tolerance=0.0)


async def test_fit_item_respects_max_calls() -> None:
    counter = _CallCountingCounter()
    with pytest.raises(SizingError, match="max_calls"):
        await fit_item(1, "128k", counter, max_calls=3)
    assert counter.calls <= 3
    unlimited = _CallCountingCounter()
    await fit_item(1, "128k", unlimited)
    assert 3 < unlimited.calls <= 24


async def test_fit_item_prompt_sha256_regenerates_identically() -> None:
    item = await fit_item(5, "64k", CharRatioCounter())
    assert item.prompt_sha256 == haystack_sha256(generate_haystack(5, item.n_modules))
    again = await fit_item(5, "64k", CharRatioCounter())
    assert again == item


def test_suite_c_item_is_frozen_and_strict() -> None:
    item = SuiteCItem(
        haystack_seed=1,
        tier="64k",
        n_modules=MIN_MODULES,
        generator_version=GENERATOR_VERSION,
        prompt_sha256="sha256:00",
        sized_tokens=10,
        counter="server",
    )
    with pytest.raises(ValidationError):
        item.n_modules = 99  # type: ignore[misc]
    with pytest.raises(ValidationError):
        SuiteCItem(**{**item.model_dump(), "tier": "32k"})
    with pytest.raises(ValidationError):
        SuiteCItem(**{**item.model_dump(), "n_modules": MIN_MODULES - 1})
    with pytest.raises(ValidationError):
        SuiteCItem(**{**item.model_dump(), "extra": 1})


# --- item set --------------------------------------------------------------------


async def test_item_spec_feeds_e1_item_set_sha256_order_insensitively() -> None:
    items = await build_item_set([0, 1], ["64k"], CharRatioCounter())
    assert [(i.haystack_seed, i.tier) for i in items] == [(0, "64k"), (1, "64k")]
    specs = [item_spec(i) for i in items]
    assert specs[0] == items[0].model_dump(mode="json")
    assert item_set_sha256(specs) == item_set_sha256(list(reversed(specs)))
    changed = {**specs[0], "prompt_sha256": "sha256:other"}
    assert item_set_sha256([changed, specs[1]]) != item_set_sha256(specs)


def test_seeds_per_tier_draws_disjoint_seeds() -> None:
    plan = seeds_per_tier(["64k", "128k", "200k"], 2, first_seed=10)
    assert plan == {"64k": (10, 11), "128k": (12, 13), "200k": (14, 15)}
    with pytest.raises(ValueError, match="per_tier"):
        seeds_per_tier(["64k"], 0)
    with pytest.raises(ValueError, match="32k"):
        seeds_per_tier(["32k"], 1)


async def test_build_item_set_per_tier_uses_each_tiers_own_seeds() -> None:
    items = await build_item_set_per_tier({"64k": (3,), "128k": (4,)}, CharRatioCounter())
    assert [(i.haystack_seed, i.tier) for i in items] == [(3, "64k"), (4, "128k")]
