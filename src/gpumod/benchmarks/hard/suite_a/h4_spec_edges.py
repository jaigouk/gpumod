"""Family H4: cache with TTL expiry, LRU size eviction and pinning (single-file; gpumod-zuxw.3).

The prompt states the full spec as numbered rules (R1-R10) plus one usage
example; the ten hidden tests probe boundaries the prompt does not spell out as
cases (inclusive expiry, ``get`` not refreshing the TTL, expired entries not
counting toward capacity, ...). Each hidden test carries a ``# rules:`` comment
naming the prompt rules it is derived from, so no test relies on a hidden rule.

Difficulty knob (fixed): three interacting policies. Variants draw the names,
``capacity``, ``ttl``, the ``pinned_expire`` policy, the clock origin and the
test keys from the injected rng. The test clock moves only in integer steps and
half steps, so every ``>=`` boundary is exact in binary floating point.
"""

from __future__ import annotations

from string import Template
from typing import TYPE_CHECKING

from gpumod.benchmarks.hard.suite_a.family import (
    SINGLE_FILE,
    SUITE_A_VERSION,
    AnswerFormat,
    ParamValue,
    SuiteAItem,
    declared_test_names,
    format_instruction,
)

if TYPE_CHECKING:
    import random

_CLASS_NAMES = (
    "ExpiringCache",
    "LeaseCache",
    "TimedLRU",
    "PinnableCache",
    "TTLStore",
    "SessionCache",
)
_ERROR_NAMES = (
    "CacheFullError",
    "NoRoomError",
    "AllPinnedError",
    "CapacityExhausted",
)
_CAPACITIES = (2, 3, 4)
_TTLS = (5, 10, 30)
_KEY_WORDS = (
    "alpha",
    "bravo",
    "cedar",
    "dune",
    "eagle",
    "fjord",
    "grove",
    "harbor",
    "iris",
    "juniper",
    "kelp",
    "lagoon",
    "mesa",
    "nectar",
    "oasis",
    "pebble",
)
_KEY_COUNT = 8  # tests use KEYS[0 .. capacity + 3], capacity <= 4

_PINNED_RULES = {
    True: (
        "pinned entries expire exactly like unpinned entries (R2 applies to them too); "
        "pinning protects an entry only against eviction."
    ),
    False: (
        "pinned entries never expire while pinned. Once unpinned, R2 applies to them again, "
        "measured from their last write time."
    ),
}

_PROMPT = Template(
    """Write a Python module `solution.py` with an in-memory cache that combines three policies:
time-to-live (TTL) expiry, least-recently-used (LRU) size eviction, and pinning.

API:

    from typing import Any, Callable, Hashable

    class $error_name(RuntimeError): ...

    class $class_name:
        def __init__(self, capacity: int, ttl: float, clock: Callable[[], float]) -> None: ...
        def put(self, key: Hashable, value: Any, *, pinned: bool = False) -> None: ...
        def get(self, key: Hashable, default: Any = None) -> Any: ...
        def pin(self, key: Hashable) -> None: ...
        def unpin(self, key: Hashable) -> None: ...
        def __len__(self) -> int: ...
        def __contains__(self, key: object) -> bool: ...

Rules:

- R1 (construction): `capacity` is the maximum number of live entries; `capacity < 1` or
  `ttl <= 0` raises ValueError. `clock()` returns the current time in seconds. The cache reads
  the time only by calling `clock()` (never the time module), afresh in every method call.
- R2 (expiry): an entry whose last write was at time `w` expires as soon as
  `clock() - w >= ttl` (inclusive: at exactly `w + ttl` it is already gone; see R7 for pinned
  entries). An expired entry behaves exactly like a missing key in every method.
- R3 (get): `get(key, default)` returns the value of a live entry and marks it most recently
  used; it does NOT refresh the entry's write time. For a missing or expired key it returns
  `default`.
- R4 (put on a live key): `put` on a live key replaces its value, resets its write time to
  `clock()` and marks it most recently used. It never needs room and never evicts.
- R5 (recency): only `put` and a successful `get` mark an entry as most recently used;
  `in`, `len()`, `pin` and `unpin` never change recency or write times.
- R6 (pinning): `put(..., pinned=True)` stores a pinned entry and `put(..., pinned=False)` an
  unpinned one (also when replacing a live entry). `pin(key)` / `unpin(key)` pin or unpin a
  live entry; for a missing or expired key both raise KeyError.
- R7 (pinned expiry): $pinned_rule
- R8 (making room): when `put` adds a key that is not live, expired entries are dropped first
  (they never count toward `capacity`); then, if `capacity` live entries remain, the
  least recently used UNPINNED entry is evicted to make room. Pinned entries are never evicted.
- R9 (full of pinned entries): if room is needed and every live entry is pinned, `put`
  raises `$error_name` and leaves the cache unchanged (same live entries, values, pins,
  recency and write times).
- R10 (size and membership): `len(cache)` and `key in cache` count only live entries, also
  when no other method was called since an entry expired.

Usage example:

    now = [0.0]
    cache = $class_name(capacity=2, ttl=10, clock=lambda: now[0])
    cache.put("a", 1)
    cache.put("b", 2, pinned=True)
    cache.get("a")          # -> 1
    now[0] = 3.0
    cache.put("a", 5)       # replaces the value of "a"
    cache.get("a")          # -> 5
    len(cache)              # -> 2

$format_instruction
"""
)

_TESTS = Template(
    r"""import pytest

from solution import $class_name, $error_name

CAPACITY = $capacity
TTL = $ttl
T0 = $t0
KEYS = $keys
PINNED_EXPIRE = $pinned_expire
MISSING = object()


class _Clock:
    def __init__(self):
        self.now = T0

    def __call__(self):
        return self.now


def _cache():
    clock = _Clock()
    return $class_name(CAPACITY, TTL, clock), clock


def _fill(cache, n, *, pinned=False):
    for i in range(n):
        cache.put(KEYS[i], i, pinned=pinned)


def test_entry_expires_exactly_at_ttl():
    # rules: R2, R3, R10
    cache, clock = _cache()
    cache.put(KEYS[0], "v")
    clock.now = T0 + TTL - 0.5
    assert KEYS[0] in cache
    assert len(cache) == 1
    clock.now = T0 + TTL
    assert KEYS[0] not in cache
    assert len(cache) == 0
    assert cache.get(KEYS[0], MISSING) is MISSING


def test_get_does_not_extend_ttl():
    # rules: R2, R3
    cache, clock = _cache()
    cache.put(KEYS[0], "v")
    clock.now = T0 + TTL - 1
    assert cache.get(KEYS[0]) == "v"
    clock.now = T0 + TTL
    assert cache.get(KEYS[0], MISSING) is MISSING


def test_put_on_live_key_extends_ttl():
    # rules: R2, R4
    cache, clock = _cache()
    cache.put(KEYS[0], "old")
    clock.now = T0 + TTL - 1
    cache.put(KEYS[0], "new")
    assert len(cache) == 1
    clock.now = T0 + TTL
    assert cache.get(KEYS[0], MISSING) == "new"
    clock.now = T0 + 2 * TTL - 1.5
    assert KEYS[0] in cache
    clock.now = T0 + 2 * TTL - 1
    assert KEYS[0] not in cache


def test_lru_order_follows_get():
    # rules: R3, R5, R8
    cache, _ = _cache()
    _fill(cache, CAPACITY)
    assert cache.get(KEYS[0]) == 0
    assert KEYS[1] in cache
    cache.put(KEYS[CAPACITY], "x")
    assert KEYS[1] not in cache
    assert KEYS[0] in cache
    assert cache.get(KEYS[CAPACITY]) == "x"
    assert len(cache) == CAPACITY


def test_pinned_entry_survives_eviction_pressure():
    # rules: R6, R8
    cache, _ = _cache()
    cache.put(KEYS[0], "p", pinned=True)
    for i in range(1, CAPACITY + 4):
        cache.put(KEYS[i], i)
        assert KEYS[0] in cache
        assert len(cache) == min(i + 1, CAPACITY)
    assert KEYS[1] not in cache
    assert cache.get(KEYS[CAPACITY + 3]) == CAPACITY + 3
    assert cache.get(KEYS[0]) == "p"


def test_full_of_pinned_raises_and_is_unchanged():
    # rules: R4, R8, R9
    assert issubclass($error_name, RuntimeError)
    cache, _ = _cache()
    _fill(cache, CAPACITY, pinned=True)
    with pytest.raises($error_name):
        cache.put(KEYS[CAPACITY], "x")
    assert len(cache) == CAPACITY
    assert KEYS[CAPACITY] not in cache
    assert [cache.get(KEYS[i], MISSING) for i in range(CAPACITY)] == list(range(CAPACITY))
    cache.put(KEYS[0], "again", pinned=True)
    assert cache.get(KEYS[0]) == "again"
    assert len(cache) == CAPACITY


def test_expired_entries_dropped_before_live_eviction():
    # rules: R2, R8
    cache, clock = _cache()
    cache.put(KEYS[0], "stale")
    clock.now = T0 + 1
    for i in range(1, CAPACITY):
        cache.put(KEYS[i], i)
    assert cache.get(KEYS[0]) == "stale"
    clock.now = T0 + TTL
    cache.put(KEYS[CAPACITY], "new")
    assert len(cache) == CAPACITY
    assert [KEYS[i] in cache for i in range(1, CAPACITY + 1)] == [True] * CAPACITY


def test_pinned_entry_expiry_follows_policy():
    # rules: R2, R6, R7
    cache, clock = _cache()
    cache.put(KEYS[0], "p", pinned=True)
    cache.put(KEYS[1], "u")
    clock.now = T0 + TTL
    assert KEYS[1] not in cache
    if PINNED_EXPIRE:
        assert KEYS[0] not in cache
        assert cache.get(KEYS[0], MISSING) is MISSING
        assert len(cache) == 0
        with pytest.raises(KeyError):
            cache.unpin(KEYS[0])
    else:
        clock.now = T0 + 10 * TTL
        assert KEYS[0] in cache
        assert cache.get(KEYS[0]) == "p"
        assert len(cache) == 1


def test_len_and_in_skip_expired_without_writes():
    # rules: R2, R10
    cache, clock = _cache()
    for i in range(CAPACITY):
        clock.now = T0 + i
        cache.put(KEYS[i], i)
    assert len(cache) == CAPACITY
    clock.now = T0 + TTL
    assert len(cache) == CAPACITY - 1
    assert KEYS[0] not in cache
    assert KEYS[1] in cache
    clock.now = T0 + TTL + CAPACITY - 1
    assert len(cache) == 0
    assert [KEYS[i] in cache for i in range(CAPACITY)] == [False] * CAPACITY


def test_unpin_restores_eviction_and_missing_pin_raises():
    # rules: R2, R5, R6, R8
    cache, clock = _cache()
    with pytest.raises(KeyError):
        cache.pin(KEYS[0])
    with pytest.raises(KeyError):
        cache.unpin(KEYS[0])
    cache.put(KEYS[0], 0, pinned=True)
    for i in range(1, CAPACITY):
        cache.put(KEYS[i], i)
    cache.unpin(KEYS[0])
    cache.put(KEYS[CAPACITY], "x")
    assert KEYS[0] not in cache
    assert KEYS[1] in cache
    clock.now = T0 + TTL
    with pytest.raises(KeyError):
        cache.pin(KEYS[1])
"""
)

_REFERENCE = Template(
    r'''"""TTL + LRU + pinning cache (H4 reference)."""

from collections import OrderedDict

_PINNED_EXPIRE = $pinned_expire


class $error_name(RuntimeError):
    """Room is needed but every live entry is pinned."""


class $class_name:
    def __init__(self, capacity, ttl, clock):
        if capacity < 1:
            raise ValueError("capacity must be >= 1")
        if ttl <= 0:
            raise ValueError("ttl must be > 0")
        self._capacity = capacity
        self._ttl = ttl
        self._clock = clock
        self._data = OrderedDict()  # key -> value, least recently used first
        self._written = {}
        self._pinned = set()

    def _expired(self, key, now):
        if key in self._pinned and not _PINNED_EXPIRE:
            return False
        return now - self._written[key] >= self._ttl

    def _live(self, key, now):
        return key in self._data and not self._expired(key, now)

    def _drop(self, key):
        del self._data[key]
        del self._written[key]
        self._pinned.discard(key)

    def put(self, key, value, *, pinned=False):
        now = self._clock()
        if not self._live(key, now):
            live = [k for k in self._data if not self._expired(k, now)]
            if len(live) >= self._capacity:
                victim = next((k for k in live if k not in self._pinned), None)
                if victim is None:
                    raise $error_name("every live entry is pinned")
                self._drop(victim)
            for k in [k for k in self._data if self._expired(k, now)]:
                self._drop(k)
        self._data[key] = value
        self._data.move_to_end(key)
        self._written[key] = now
        if pinned:
            self._pinned.add(key)
        else:
            self._pinned.discard(key)

    def get(self, key, default=None):
        now = self._clock()
        if not self._live(key, now):
            return default
        self._data.move_to_end(key)
        return self._data[key]

    def pin(self, key):
        if not self._live(key, self._clock()):
            raise KeyError(key)
        self._pinned.add(key)

    def unpin(self, key):
        if not self._live(key, self._clock()):
            raise KeyError(key)
        self._pinned.discard(key)

    def __len__(self):
        now = self._clock()
        return sum(1 for k in self._data if not self._expired(k, now))

    def __contains__(self, key):
        return self._live(key, self._clock())
'''
)

_STUB = Template(
    '''"""TTL + LRU + pinning cache (H4 stub)."""


class $error_name(RuntimeError):
    pass


class $class_name:
    def __init__(self, capacity, ttl, clock):
        raise NotImplementedError

    def put(self, key, value, *, pinned=False):
        raise NotImplementedError

    def get(self, key, default=None):
        raise NotImplementedError

    def pin(self, key):
        raise NotImplementedError

    def unpin(self, key):
        raise NotImplementedError

    def __len__(self):
        raise NotImplementedError

    def __contains__(self, key):
        raise NotImplementedError
'''
)


class H4SpecEdges:
    """``TaskFamily`` for H4 (single-file answer)."""

    @property
    def family_id(self) -> str:
        return "H4"

    @property
    def answer_format(self) -> AnswerFormat:
        return "single"

    def make_item(self, variant: int, rng: random.Random, *, seed: int) -> SuiteAItem:
        params: dict[str, ParamValue] = {
            "class_name": rng.choice(_CLASS_NAMES),
            "error_name": rng.choice(_ERROR_NAMES),
            "capacity": rng.choice(_CAPACITIES),
            "ttl": rng.choice(_TTLS),
            "pinned_expire": rng.choice((True, False)),
            "t0": rng.randrange(1000),
        }
        keys = rng.sample(_KEY_WORDS, _KEY_COUNT)
        test_code = _TESTS.substitute(
            class_name=params["class_name"],
            error_name=params["error_name"],
            capacity=repr(params["capacity"]),
            ttl=repr(params["ttl"]),
            t0=repr(params["t0"]),
            keys=repr(keys),
            pinned_expire=repr(params["pinned_expire"]),
        )
        prompt = _PROMPT.substitute(
            class_name=params["class_name"],
            error_name=params["error_name"],
            pinned_rule=_PINNED_RULES[bool(params["pinned_expire"])],
            format_instruction=format_instruction("single", (SINGLE_FILE,)),
        )
        return SuiteAItem(
            family_id=self.family_id,
            variant=variant,
            seed=seed,
            suite_version=SUITE_A_VERSION,
            answer_format="single",
            prompt=prompt,
            test_code=test_code,
            test_names=declared_test_names(test_code),
            allowed_paths=(SINGLE_FILE,),
            params=dict(params),
        )

    def _render(self, template: Template, item: SuiteAItem) -> dict[str, str]:
        p = item.params
        source = template.substitute(
            class_name=p["class_name"],
            error_name=p["error_name"],
            pinned_expire=repr(p["pinned_expire"]),
        )
        return {SINGLE_FILE: source}

    def reference_solution(self, item: SuiteAItem) -> dict[str, str]:
        return self._render(_REFERENCE, item)

    def stub_solution(self, item: SuiteAItem) -> dict[str, str]:
        return self._render(_STUB, item)
