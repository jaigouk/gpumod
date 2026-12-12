"""Family H1: async rate-limited fetcher (single-file; gpumod-zuxw.1).

The model writes an ``asyncio`` wrapper around a fetch coroutine combining a
token bucket (waited on an injected clock), bounded concurrency, a per-call
timeout on loop time and cancellation safety. Difficulty knob (fixed): three
interacting limits plus cancellation (FINDINGS Q1 allows 2-4). Variants draw
names and the limit values from the injected rng.

Hidden tests are plain functions calling ``asyncio.run`` (the sandbox loads no
pytest-asyncio), gate blocking fetches on never-set ``asyncio.Event``s and
never assert an upper wall-time bound.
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

LIMITS = 3  # difficulty knob: token bucket + concurrency + timeout (plus cancellation)

_CLASS_NAMES = (
    "RateLimitedFetcher",
    "ThrottledClient",
    "PacedDownloader",
    "BucketFetcher",
    "GuardedRequester",
    "MeteredLoader",
)
_METHOD_NAMES = ("get", "fetch", "request", "load")
_ERROR_NAMES = (
    "FetchTimeout",
    "RequestTimedOut",
    "SlowFetchError",
    "DeadlineExceeded",
)
_RATES = (2, 4, 5, 10)
_BURSTS = (1, 2, 3)
_CONCURRENCY = (1, 2, 3)
_TIMEOUTS = (0.05, 0.1)

_PROMPT = Template(
    """Write a Python module `solution.py` with an asyncio rate-limited fetcher.

API:

    from typing import Any, Awaitable, Callable, Protocol

    class Clock(Protocol):              # injected; do NOT define it in your module
        def monotonic(self) -> float: ...
        async def sleep(self, seconds: float) -> None: ...

    class $error_name(TimeoutError): ...

    class $class_name:
        def __init__(self, fetch: Callable[[str], Awaitable[Any]], *, rate: float,
                     burst: int, max_concurrency: int, timeout: float, clock: Clock) -> None: ...
        async def $method_name(self, url: str) -> Any: ...

Behaviour of `$method_name(url)` (it returns `await fetch(url)`), with three interacting limits:

- Token bucket: capacity `burst`, full at construction, refilled continuously at `rate` tokens
  per second as measured by `clock.monotonic()` (never above `burst`). Every call consumes one
  token when it starts its fetch; a consumed token is never refunded, whatever happens to the
  fetch. When no token is available the call waits for the next one using `clock.sleep(...)`
  ONLY (never `asyncio.sleep` or loop time for token waits): with an empty bucket the next
  token arrives exactly `1 / rate` seconds of clock time later.
- Concurrency: at most `max_concurrency` fetches are in flight at any moment; further calls
  wait for a free slot.
- Timeout: each fetch may run for at most `timeout` seconds of real event-loop time (as in
  `asyncio.timeout`); when it runs longer it is cancelled and the call raises `$error_name`.
  Time spent waiting for a token or a slot does not count.

Error and cancellation rules:

- An exception raised by `fetch` propagates unchanged (the same exception object, not wrapped).
- Every exit path - success, a fetch exception, a timeout, or the caller's task being cancelled
  while it waits for a token or a slot or while its fetch is running - releases the concurrency
  slot the call holds, and never releases a slot it does not hold.
- The constructor raises `ValueError` if `rate <= 0`, `burst < 1`, `max_concurrency < 1` or
  `timeout <= 0`.

Usage example:

    async def fetch(url):
        return url.upper()

    f = $class_name(fetch, rate=$rate, burst=$burst, max_concurrency=$max_concurrency,
                    timeout=$timeout, clock=clock)
    await f.$method_name("a")    # -> 'A' (a token was available: no clock.sleep)

$format_instruction
"""
)

_TESTS = Template(
    r"""import asyncio

import pytest

from solution import $class_name, $error_name

RATE = $rate
BURST = $burst
MAX_CONCURRENCY = $max_concurrency
TIMEOUT = $timeout
LONG = 60.0
START = $clock_start


class FakeClock:
    def __init__(self):
        self.t = START
        self.sleeps = []

    def monotonic(self):
        return self.t

    async def sleep(self, seconds):
        self.sleeps.append(seconds)
        self.t += seconds
        await asyncio.sleep(0)


class Probe:
    # fetch double: counts in-flight fetches; blocks until ``gate`` is set
    def __init__(self):
        self.gate = asyncio.Event()
        self.in_flight = 0
        self.peak = 0
        self.started = []

    async def fetch(self, url):
        self.started.append(url)
        self.in_flight += 1
        self.peak = max(self.peak, self.in_flight)
        try:
            await self.gate.wait()
            return "done:" + url
        finally:
            self.in_flight -= 1


async def instant(url):
    return "got:" + url


async def never(url):
    await asyncio.Event().wait()


async def settle():
    for _ in range(200):
        await asyncio.sleep(0)


def make(fetch, clock, timeout=TIMEOUT):
    return $class_name(
        fetch,
        rate=RATE,
        burst=BURST,
        max_concurrency=MAX_CONCURRENCY,
        timeout=timeout,
        clock=clock,
    )


def test_burst_starts_without_clock_sleep():
    async def main():
        clock = FakeClock()
        f = make(instant, clock)
        out = [await f.$method_name("u%d" % i) for i in range(BURST)]
        return clock, out

    clock, out = asyncio.run(main())
    assert out == ["got:u%d" % i for i in range(BURST)]
    assert sum(clock.sleeps) == 0
    assert clock.t == START


def test_call_after_burst_waits_one_token_interval():
    async def main():
        clock = FakeClock()
        f = make(instant, clock)
        out = [await f.$method_name("u%d" % i) for i in range(BURST + 1)]
        return clock, out

    clock, out = asyncio.run(main())
    assert out == ["got:u%d" % i for i in range(BURST + 1)]
    assert clock.t - START == pytest.approx(1 / RATE)


def test_in_flight_never_exceeds_max_concurrency():
    async def main():
        clock = FakeClock()
        probe = Probe()
        f = make(probe.fetch, clock, timeout=LONG)
        n = MAX_CONCURRENCY + 3
        tasks = [asyncio.create_task(f.$method_name("u%d" % i)) for i in range(n)]
        await settle()
        held = probe.in_flight
        probe.gate.set()
        out = await asyncio.gather(*tasks)
        return probe, held, out

    probe, held, out = asyncio.run(main())
    assert held == MAX_CONCURRENCY
    assert probe.peak == MAX_CONCURRENCY
    assert out == ["done:u%d" % i for i in range(MAX_CONCURRENCY + 3)]


def test_hanging_fetch_raises_timeout_error_class():
    async def main():
        f = make(never, FakeClock())
        await f.$method_name("slow")

    assert issubclass($error_name, TimeoutError)
    with pytest.raises($error_name):
        asyncio.run(main())


def test_slot_is_free_after_timeouts():
    async def main():
        clock = FakeClock()
        calls = []

        async def fetch(url):
            calls.append(url)
            if url.startswith("slow"):
                await asyncio.Event().wait()
            return "ok:" + url

        f = make(fetch, clock)
        slow = [f.$method_name("slow%d" % i) for i in range(MAX_CONCURRENCY)]
        results = await asyncio.gather(*slow, return_exceptions=True)
        after = await f.$method_name("fast")
        return results, after

    results, after = asyncio.run(main())
    assert all(isinstance(r, $error_name) for r in results), results
    assert after == "ok:fast"


def test_fetch_exception_propagates_and_frees_slot():
    class Boom(Exception):
        pass

    errors = []

    async def main():
        clock = FakeClock()

        async def fetch(url):
            if url.startswith("bad"):
                err = Boom(url)
                errors.append(err)
                raise err
            return "ok:" + url

        f = make(fetch, clock)
        raised = []
        for i in range(MAX_CONCURRENCY + 1):
            try:
                await f.$method_name("bad%d" % i)
            except Boom as exc:
                raised.append(exc)
        ok = await f.$method_name("fine")
        return raised, ok

    raised, ok = asyncio.run(main())
    assert len(raised) == MAX_CONCURRENCY + 1
    assert all(a is b for a, b in zip(raised, errors))
    assert all(type(e) is Boom for e in raised)
    assert ok == "ok:fine"


def test_cancelled_waiter_does_not_leak_or_steal_slot():
    async def main():
        clock = FakeClock()
        probe = Probe()
        f = make(probe.fetch, clock, timeout=LONG)
        holders = [asyncio.create_task(f.$method_name("h%d" % i)) for i in range(MAX_CONCURRENCY)]
        await settle()
        waiter = asyncio.create_task(f.$method_name("waiter"))
        await settle()
        waiter.cancel()
        await settle()
        held_after_cancel = probe.in_flight
        probe.gate.set()
        await asyncio.gather(*holders)
        probe.gate = asyncio.Event()
        second = [
            asyncio.create_task(f.$method_name("s%d" % i)) for i in range(MAX_CONCURRENCY + 1)
        ]
        await settle()
        refilled = probe.in_flight
        probe.gate.set()
        await asyncio.gather(*second)
        return waiter.cancelled(), held_after_cancel, refilled, probe

    cancelled, held_after_cancel, refilled, probe = asyncio.run(main())
    assert cancelled
    assert held_after_cancel == MAX_CONCURRENCY
    assert refilled == MAX_CONCURRENCY
    assert probe.peak == MAX_CONCURRENCY
    assert "waiter" not in probe.started


def test_cancel_mid_fetch_frees_slot():
    async def main():
        clock = FakeClock()
        probe = Probe()
        f = make(probe.fetch, clock, timeout=LONG)
        first = [asyncio.create_task(f.$method_name("a%d" % i)) for i in range(MAX_CONCURRENCY)]
        await settle()
        before = probe.in_flight
        for t in first:
            t.cancel()
        await settle()
        cancelled = all(t.cancelled() for t in first)
        second = [asyncio.create_task(f.$method_name("b%d" % i)) for i in range(MAX_CONCURRENCY)]
        await settle()
        refilled = probe.in_flight
        probe.gate.set()
        out = await asyncio.gather(*second)
        return before, cancelled, refilled, out

    before, cancelled, refilled, out = asyncio.run(main())
    assert before == MAX_CONCURRENCY
    assert cancelled
    assert refilled == MAX_CONCURRENCY
    assert out == ["done:b%d" % i for i in range(MAX_CONCURRENCY)]


def test_constructor_rejects_invalid_limits():
    clock = FakeClock()
    good = dict(rate=RATE, burst=BURST, max_concurrency=MAX_CONCURRENCY, timeout=TIMEOUT)
    with pytest.raises(ValueError):
        $class_name(instant, clock=clock, **{**good, "rate": 0})
    with pytest.raises(ValueError):
        $class_name(instant, clock=clock, **{**good, "burst": 0})
    with pytest.raises(ValueError):
        $class_name(instant, clock=clock, **{**good, "max_concurrency": 0})
    with pytest.raises(ValueError):
        $class_name(instant, clock=clock, **{**good, "timeout": 0})
"""
)

_REFERENCE = Template(
    r'''"""Async rate-limited fetcher (H1 reference)."""

import asyncio

_EPS = 1e-9


class $error_name(TimeoutError):
    """A fetch ran longer than the per-call timeout."""


class $class_name:
    def __init__(self, fetch, *, rate, burst, max_concurrency, timeout, clock):
        if rate <= 0:
            raise ValueError("rate must be > 0")
        if burst < 1:
            raise ValueError("burst must be >= 1")
        if max_concurrency < 1:
            raise ValueError("max_concurrency must be >= 1")
        if timeout <= 0:
            raise ValueError("timeout must be > 0")
        self._fetch = fetch
        self._rate = float(rate)
        self._burst = float(burst)
        self._timeout = timeout
        self._clock = clock
        self._tokens = float(burst)
        self._last = clock.monotonic()
        self._slots = asyncio.Semaphore(max_concurrency)
        self._bucket = asyncio.Lock()

    def _refill(self):
        now = self._clock.monotonic()
        self._tokens = min(self._burst, self._tokens + (now - self._last) * self._rate)
        self._last = now

    async def _take_token(self):
        async with self._bucket:
            while True:
                self._refill()
                if self._tokens >= 1 - _EPS:
                    self._tokens = max(0.0, self._tokens - 1)
                    return
                await self._clock.sleep((1 - self._tokens) / self._rate)

    async def $method_name(self, url):
        async with self._slots:
            await self._take_token()
            deadline = asyncio.timeout(self._timeout)
            try:
                async with deadline:
                    return await self._fetch(url)
            except TimeoutError:
                if deadline.expired():
                    raise $error_name(f"fetch of {url!r} exceeded {self._timeout}s") from None
                raise
'''
)

_STUB = Template(
    '''"""Async rate-limited fetcher (H1 stub)."""


class $error_name(TimeoutError):
    pass


class $class_name:
    def __init__(self, fetch, *, rate, burst, max_concurrency, timeout, clock):
        raise NotImplementedError

    async def $method_name(self, url):
        raise NotImplementedError
'''
)


class H1Async:
    """``TaskFamily`` for H1 (single-file answer)."""

    @property
    def family_id(self) -> str:
        return "H1"

    @property
    def answer_format(self) -> AnswerFormat:
        return "single"

    def make_item(self, variant: int, rng: random.Random, *, seed: int) -> SuiteAItem:
        params: dict[str, ParamValue] = {
            "class_name": rng.choice(_CLASS_NAMES),
            "method_name": rng.choice(_METHOD_NAMES),
            "error_name": rng.choice(_ERROR_NAMES),
            "rate": rng.choice(_RATES),
            "burst": rng.choice(_BURSTS),
            "max_concurrency": rng.choice(_CONCURRENCY),
            "timeout": rng.choice(_TIMEOUTS),
            "clock_start": float(rng.randrange(100, 100_000)),
            "limits": LIMITS,
        }
        names = {k: params[k] for k in ("class_name", "method_name", "error_name")}
        limits = {k: repr(params[k]) for k in ("rate", "burst", "max_concurrency", "timeout")}
        test_code = _TESTS.substitute(names, **limits, clock_start=repr(params["clock_start"]))
        prompt = _PROMPT.substitute(
            names, **limits, format_instruction=format_instruction("single", (SINGLE_FILE,))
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
            method_name=p["method_name"],
            error_name=p["error_name"],
        )
        return {SINGLE_FILE: source}

    def reference_solution(self, item: SuiteAItem) -> dict[str, str]:
        return self._render(_REFERENCE, item)

    def stub_solution(self, item: SuiteAItem) -> dict[str, str]:
        return self._render(_STUB, item)
