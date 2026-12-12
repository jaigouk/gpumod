"""Family H3: concurrency fix in a three-module package (multifile; gpumod-zuxw.2).

The prompt shows a small seeded package inline: ``accounts.py`` (an account
with a per-instance ``lock``), ``transfer.py`` (takes ``src.lock`` then
``dst.lock``: opposite transfers deadlock, a self-transfer self-deadlocks) and
``audit.py`` (an unlocked read-modify-write counter: lost updates). The model
returns the fixed modules in the multifile-v1 format; modules it does not
return keep their base content (the run overlay).

Difficulty knob (fixed): 2 locks per transfer, 2 shared structures (account
balances, audit counter). Variants draw names, balances, the transfer amount
and the iteration count from the injected rng.

Hidden tests force interleavings deterministically: the module-level no-op
``_interleave_hook()`` seams are replaced by a rendezvous, and account locks
are wrapped so a thread blocked on a lock counts as having arrived. So the
unmodified base deadlocks / loses updates on every run (it scores 0), while a
correct fix never waits on a timeout except in the audit test (one bounded
barrier timeout). Every thread is a daemon joined against one bounded deadline.
"""

from __future__ import annotations

from string import Template
from typing import TYPE_CHECKING

from gpumod.benchmarks.hard.suite_a.family import (
    SUITE_A_VERSION,
    AnswerFormat,
    ParamValue,
    SuiteAItem,
    declared_test_names,
    format_instruction,
    render_files,
)

if TYPE_CHECKING:
    import random

_PACKAGES = ("ledger", "bankcore", "vault", "coinbox", "treasury", "fundhub")
_ACCOUNT_CLASSES = ("Account", "Wallet", "Purse", "Holding", "Pocket")
_TRANSFER_NAMES = ("transfer", "move_funds", "send_money", "shift_balance")
_ERROR_NAMES = ("InsufficientFunds", "NotEnoughFunds", "OverdraftError", "BalanceTooLow")
_AUDIT_CLASSES = ("Audit", "AuditLog", "Journal", "Tally")
_ITERATIONS = (100, 200)
_MODULES = ("__init__", "accounts", "audit", "transfer")

_BASE_INIT = Template(
    '''"""$package: a tiny in-memory ledger."""

from $package.accounts import $account_class
from $package.audit import $audit_class
from $package.transfer import $error_name, $transfer_name

__all__ = $base_all
'''
)

_BASE_ACCOUNTS = Template(
    '''"""Accounts with a per-instance lock."""

import threading


class $account_class:
    def __init__(self, balance):
        self.balance = balance
        self.lock = threading.Lock()
'''
)

_STUB_ACCOUNTS = Template(
    '''"""Accounts with a per-instance lock."""

import threading


class $account_class:
    def __init__(self, balance):
        raise NotImplementedError
'''
)

_TRANSFER_HEAD = '''"""Moving money between accounts."""


class $error_name(Exception):
    """The source account cannot cover the amount."""


def _interleave_hook():
    """Scheduling seam: called while the first account lock is held."""

'''

_BASE_TRANSFER = Template(
    _TRANSFER_HEAD
    + '''
def $transfer_name(src, dst, amount):
    """Move ``amount`` from ``src`` to ``dst``; raise $error_name before any debit."""
    with src.lock:
        _interleave_hook()
        with dst.lock:
            if src.balance < amount:
                raise $error_name(f"balance {src.balance} < {amount}")
            src.balance -= amount
            dst.balance += amount
'''
)

_REFERENCE_TRANSFER = Template(
    _TRANSFER_HEAD
    + '''
def _check(src, amount):
    if src.balance < amount:
        raise $error_name(f"balance {src.balance} < {amount}")


def $transfer_name(src, dst, amount):
    """Move ``amount`` from ``src`` to ``dst``; raise $error_name before any debit."""
    if src is dst:
        with src.lock:
            _check(src, amount)
        return
    # One global acquisition order (by id) makes a lock cycle impossible.
    first, second = (src, dst) if id(src) < id(dst) else (dst, src)
    with first.lock:
        _interleave_hook()
        with second.lock:
            _check(src, amount)
            src.balance -= amount
            dst.balance += amount
'''
)

_STUB_TRANSFER = Template(
    _TRANSFER_HEAD
    + """
def $transfer_name(src, dst, amount):
    raise NotImplementedError
"""
)

_AUDIT_HEAD = '''"""Counting audited events."""

import threading


def _interleave_hook():
    """Scheduling seam: called between reading and writing the counter."""

'''

_BASE_AUDIT = Template(
    _AUDIT_HEAD
    + """
class $audit_class:
    def __init__(self):
        self.count = 0

    def record(self):
        current = self.count
        _interleave_hook()
        self.count = current + 1
"""
)

_REFERENCE_AUDIT = Template(
    _AUDIT_HEAD
    + """
class $audit_class:
    def __init__(self):
        self.count = 0
        self._lock = threading.Lock()

    def record(self):
        with self._lock:
            current = self.count
            _interleave_hook()
            self.count = current + 1
"""
)

_STUB_AUDIT = Template(
    _AUDIT_HEAD
    + """
class $audit_class:
    def __init__(self):
        raise NotImplementedError

    def record(self):
        raise NotImplementedError
"""
)

_PROMPT = Template(
    """The Python package `$package` below has two concurrency bugs. Fix both.

Current package (four files):

$base_listing
Bugs:

1. `$transfer_name(src, dst, amount)` can deadlock: two threads transferring in opposite
   directions between the same accounts (or around any cycle of accounts) can block forever,
   and a transfer from an account to itself blocks forever.
2. `$audit_class.record()` loses updates when several threads call it at once: the final
   `count` can be lower than the number of calls.

Requirements:

- A transfer from an account to itself must not deadlock; it leaves the balance unchanged.
- `$transfer_name` still raises `$error_name` before any balance changes when the source
  cannot cover the amount, and it holds the `lock` of both accounts while it checks and moves
  the money. Every `$account_class` keeps its own per-instance `lock` and its `balance`; do not
  replace the per-account locking with a lock-free rewrite.
- Do not add a module-level (global) lock to any module. Per-instance locks are fine.
- Keep the public API: the names in `$package.__all__`, their signatures and their behaviour.
- Keep every `_interleave_hook()` call where it is and keep calling it through the module
  global: it is a scheduling seam used to exercise thread interleavings.
- Return only the modules you change; modules you do not return keep their current content.

Usage example:

    from $package import $account_class, $audit_class, $transfer_name

    a, b = $account_class($initial), $account_class($initial)
    $transfer_name(a, b, $amount)    # a.balance == $after_src, b.balance == $after_dst
    log = $audit_class()
    log.record()                     # log.count == 1

$format_instruction
"""
)

_TESTS = Template(
    r'''import importlib
import random
import threading
import time

import pytest

PACKAGE = $package
ACCOUNT = $account_class
AUDIT = $audit_class
TRANSFER = $transfer_name
ERROR = $error_name
BASE_ALL = $base_all
INITIAL = $initial
AMOUNT = $amount
ITERATIONS = $iterations
RNG_SEED = $rng_seed
RECORDS = 3
JOIN_S = 4.0  # one deadline for all threads of a test, below the per-test timeout
GATE_S = 1.0  # rendezvous fallback when a party never arrives
BARRIER_S = 2.0
_MISSING = object()


def _mod(name=""):
    return importlib.import_module(PACKAGE + ("." + name if name else ""))


class _Patched:
    """Temporarily replace a module global (the ``_interleave_hook`` seams)."""

    def __init__(self, module, name, value):
        self.module, self.name, self.value = module, name, value

    def __enter__(self):
        self.old = getattr(self.module, self.name, _MISSING)
        setattr(self.module, self.name, self.value)

    def __exit__(self, *exc):
        if self.old is _MISSING:
            delattr(self.module, self.name)
        else:
            setattr(self.module, self.name, self.old)


class _Gate:
    """One-shot rendezvous: opens once every party is at the hook or blocked on a lock."""

    def __init__(self, parties):
        self.parties = parties
        self.cond = threading.Condition()
        self.where = {}
        self.opened = False

    def _note(self, what):
        with self.cond:
            if not self.opened:
                self.where[threading.get_ident()] = what
                if len(self.where) >= self.parties:
                    self.opened = True
                    self.cond.notify_all()

    def blocked(self):
        self._note("blocked")

    def hook(self):
        self._note("hook")
        with self.cond:
            self.cond.wait_for(lambda: self.opened, timeout=GATE_S)
            self.opened = True
            self.cond.notify_all()


class _Held:
    """Locks held per thread; ``episodes`` = peak held count per critical section."""

    def __init__(self):
        self.lock = threading.Lock()
        self.now = {}
        self.peak = {}
        self.episodes = []

    def enter(self):
        me = threading.get_ident()
        with self.lock:
            self.now[me] = self.now.get(me, 0) + 1
            self.peak[me] = max(self.peak.get(me, 0), self.now[me])

    def leave(self):
        me = threading.get_ident()
        with self.lock:
            self.now[me] = self.now.get(me, 0) - 1
            if self.now[me] <= 0:
                self.episodes.append(self.peak.pop(me, 0))
                self.now[me] = 0


class _Spy:
    """Wraps an account lock: reports blocking to the gate, tracks locks held."""

    def __init__(self, inner, gate, held):
        self.inner, self.gate, self.held = inner, gate, held

    def acquire(self, blocking=True, timeout=-1):
        got = self.inner.acquire(False)
        if not got and blocking:
            self.gate.blocked()
            got = self.inner.acquire(True, timeout)
        if got:
            self.held.enter()
        return got

    def release(self):
        self.held.leave()
        self.inner.release()

    def locked(self):
        return self.inner.locked()

    def __enter__(self):
        return self.acquire()

    def __exit__(self, *exc):
        self.release()


def _accounts(n, gate, held=None):
    account = getattr(_mod(), ACCOUNT)
    held = held if held is not None else _Held()
    accts = [account(INITIAL) for _ in range(n)]
    for acct in accts:
        acct.lock = _Spy(acct.lock, gate, held)
    return accts


def _run(*targets):
    """Run each target in a daemon thread; join all against one deadline."""
    errors = []

    def wrap(fn):
        def run():
            try:
                fn()
            except BaseException as exc:
                errors.append(exc)

        return run

    threads = [threading.Thread(target=wrap(fn), daemon=True) for fn in targets]
    for t in threads:
        t.start()
    deadline = time.monotonic() + JOIN_S
    for t in threads:
        t.join(timeout=max(0.0, deadline - time.monotonic()))
    alive = [t for t in threads if t.is_alive()]
    return alive, errors


def _gated(gate):
    return _Patched(_mod("transfer"), "_interleave_hook", gate.hook)


def test_opposite_transfers_finish():
    transfer = getattr(_mod(), TRANSFER)
    gate = _Gate(2)
    a, b = _accounts(2, gate)

    def forward():
        for _ in range(ITERATIONS):
            transfer(a, b, AMOUNT)

    def backward():
        for _ in range(ITERATIONS):
            transfer(b, a, AMOUNT)

    with _gated(gate):
        alive, errors = _run(forward, backward)
    assert not alive, "opposite transfers deadlocked"
    assert errors == []
    assert (a.balance, b.balance) == (INITIAL, INITIAL)


def test_total_balance_conserved():
    pkg = _mod()
    transfer, error = getattr(pkg, TRANSFER), getattr(pkg, ERROR)
    gate = _Gate(4)
    accts = _accounts(4, gate)

    def worker(i):
        def run():
            rng = random.Random(RNG_SEED + i)
            transfer(accts[i], accts[(i + 1) % 4], AMOUNT)
            for _ in range(ITERATIONS):
                src, dst = rng.sample(accts, 2)
                try:
                    transfer(src, dst, rng.randint(1, 3 * AMOUNT))
                except error:
                    pass

        return run

    with _gated(gate):
        alive, errors = _run(*(worker(i) for i in range(4)))
    assert not alive, "transfers around a cycle deadlocked"
    assert errors == []
    assert sum(acct.balance for acct in accts) == 4 * INITIAL


def test_audit_count_exact():
    log = getattr(_mod(), AUDIT)()
    barrier = threading.Barrier(2, timeout=BARRIER_S)

    def hook():
        try:
            barrier.wait()
        except threading.BrokenBarrierError:
            pass

    def worker():
        for _ in range(RECORDS):
            log.record()

    with _Patched(_mod("audit"), "_interleave_hook", hook):
        alive, errors = _run(worker, worker)
    assert not alive
    assert errors == []
    assert log.count == 2 * RECORDS


def test_self_transfer():
    pkg = _mod()
    transfer = getattr(pkg, TRANSFER)
    a = getattr(pkg, ACCOUNT)(INITIAL)
    alive, errors = _run(lambda: transfer(a, a, AMOUNT))
    assert not alive, "self-transfer deadlocked"
    assert errors == []
    assert a.balance == INITIAL


def test_insufficient_funds_no_partial_debit():
    pkg = _mod()
    transfer, error = getattr(pkg, TRANSFER), getattr(pkg, ERROR)
    gate = _Gate(2)
    a, b, c = _accounts(3, gate)
    too_much = 4 * INITIAL + 1
    with pytest.raises(error):
        transfer(a, c, too_much)
    assert (a.balance, c.balance) == (INITIAL, INITIAL)
    caught = []

    def forward():
        transfer(a, b, AMOUNT)

    def backward():
        try:
            transfer(b, a, too_much)
        except error as exc:
            caught.append(exc)

    with _gated(gate):
        alive, errors = _run(forward, backward)
    assert not alive, "contended transfers deadlocked"
    assert errors == []
    assert len(caught) == 1
    assert (a.balance, b.balance, c.balance) == (INITIAL - AMOUNT, INITIAL + AMOUNT, INITIAL)


def test_no_module_level_lock():
    transfer = getattr(_mod(), TRANSFER)
    gate = _Gate(3)
    x, y, z = _accounts(3, gate)
    with _gated(gate):
        alive, errors = _run(
            lambda: transfer(x, y, AMOUNT),
            lambda: transfer(y, z, AMOUNT),
            lambda: transfer(z, x, AMOUNT),
        )
    assert not alive, "three-account cycle deadlocked"
    assert errors == []
    assert [x.balance, y.balance, z.balance] == [INITIAL] * 3
    lock_types = (type(threading.Lock()), type(threading.RLock()))
    for name in ("", "accounts", "transfer", "audit"):
        module = _mod(name)
        found = [k for k, v in vars(module).items() if isinstance(v, lock_types)]
        assert found == [], (module.__name__, found)


def test_public_api_unchanged():
    pkg = _mod()
    assert sorted(pkg.__all__) == sorted(BASE_ALL)
    for name in BASE_ALL:
        assert getattr(pkg, name, None) is not None, name
    transfer = getattr(pkg, TRANSFER)
    a, b = getattr(pkg, ACCOUNT)(INITIAL), getattr(pkg, ACCOUNT)(INITIAL)
    log = getattr(pkg, AUDIT)()

    def session():
        transfer(a, b, AMOUNT)
        log.record()
        transfer(b, b, AMOUNT)
        log.record()

    alive, errors = _run(session)
    assert not alive, "public API session deadlocked"
    assert errors == []
    assert (a.balance, b.balance, log.count) == (INITIAL - AMOUNT, INITIAL + AMOUNT, 2)


def test_transfer_holds_both_locks():
    pkg = _mod()
    account, transfer = getattr(pkg, ACCOUNT), getattr(pkg, TRANSFER)
    p, q = account(INITIAL), account(INITIAL)
    assert p.lock is not q.lock
    for lock in (p.lock, q.lock):
        assert callable(getattr(lock, "acquire", None))
        assert callable(getattr(lock, "release", None))
    gate = _Gate(2)
    held = _Held()
    a, b = _accounts(2, gate, held)
    with _gated(gate):
        alive, errors = _run(
            lambda: transfer(a, b, AMOUNT),
            lambda: transfer(b, a, 2 * AMOUNT),
        )
    assert not alive, "opposite transfers deadlocked"
    assert errors == []
    assert (a.balance, b.balance) == (INITIAL + AMOUNT, INITIAL - AMOUNT)
    assert len(held.episodes) == 2, held.episodes
    assert min(held.episodes) >= 2, held.episodes
'''
)


class H3Concurrency:
    """``TaskFamily`` for H3 (multi-file answer)."""

    @property
    def family_id(self) -> str:
        return "H3"

    @property
    def answer_format(self) -> AnswerFormat:
        return "multifile"

    def make_item(self, variant: int, rng: random.Random, *, seed: int) -> SuiteAItem:
        params: dict[str, ParamValue] = {
            "package": rng.choice(_PACKAGES),
            "account_class": rng.choice(_ACCOUNT_CLASSES),
            "transfer_name": rng.choice(_TRANSFER_NAMES),
            "error_name": rng.choice(_ERROR_NAMES),
            "audit_class": rng.choice(_AUDIT_CLASSES),
            "initial": rng.randint(2000, 5000),  # > iterations * amount: no overdraft
            "amount": rng.randint(1, 9),
            "iterations": rng.choice(_ITERATIONS),
            "rng_seed": rng.randrange(2**31),
        }
        base = _files(params, _BASE_ACCOUNTS, _BASE_TRANSFER, _BASE_AUDIT)
        allowed = tuple(sorted(base))
        names = _names(params)
        initial, amount = int(params["initial"]), int(params["amount"])
        prompt = _PROMPT.substitute(
            names,
            base_listing=render_files("multifile", base),
            initial=initial,
            amount=amount,
            after_src=initial - amount,
            after_dst=initial + amount,
            format_instruction=format_instruction("multifile", allowed),
        )
        test_code = _TESTS.substitute(
            {k: repr(v) for k, v in names.items()},
            base_all=repr(_base_all(params)),
            initial=repr(initial),
            amount=repr(amount),
            iterations=repr(params["iterations"]),
            rng_seed=repr(params["rng_seed"]),
        )
        return SuiteAItem(
            family_id=self.family_id,
            variant=variant,
            seed=seed,
            suite_version=SUITE_A_VERSION,
            answer_format="multifile",
            prompt=prompt,
            test_code=test_code,
            test_names=declared_test_names(test_code),
            base_files=base,
            allowed_paths=allowed,
            params=params,
        )

    def reference_solution(self, item: SuiteAItem) -> dict[str, str]:
        return _files(item.params, _BASE_ACCOUNTS, _REFERENCE_TRANSFER, _REFERENCE_AUDIT)

    def stub_solution(self, item: SuiteAItem) -> dict[str, str]:
        return _files(item.params, _STUB_ACCOUNTS, _STUB_TRANSFER, _STUB_AUDIT)


def _names(params: dict[str, ParamValue]) -> dict[str, str]:
    keys = ("package", "account_class", "transfer_name", "error_name", "audit_class")
    return {k: str(params[k]) for k in keys}


def _base_all(params: dict[str, ParamValue]) -> list[str]:
    keys = ("account_class", "audit_class", "error_name", "transfer_name")
    return sorted(str(params[k]) for k in keys)


def _files(
    params: dict[str, ParamValue], accounts: Template, transfer: Template, audit: Template
) -> dict[str, str]:
    """The four package files, rendering each module from its template."""
    names = _names(params)
    pkg = names["package"]
    sources = {
        "__init__": _BASE_INIT.substitute(names, base_all=repr(_base_all(params))),
        "accounts": accounts.substitute(names),
        "audit": audit.substitute(names),
        "transfer": transfer.substitute(names),
    }
    return {f"{pkg}/{module}.py": sources[module] for module in _MODULES}
