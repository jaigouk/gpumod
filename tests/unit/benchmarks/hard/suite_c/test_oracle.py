"""Tests for the suite C execution oracle (gpumod-1p96, E3a)."""

from __future__ import annotations

import dataclasses
import tempfile
from typing import TYPE_CHECKING

import pytest

from gpumod.benchmarks.hard.suite_c.generator import (
    Chain,
    Haystack,
    Hop,
    ModuleSource,
    SuiteCError,
    generate_haystack,
)
from gpumod.benchmarks.hard.suite_c.oracle import (
    ORACLE_TIMEOUT_S,
    OracleError,
    VerifiedHaystack,
    execute_chains,
    verify_haystack,
)

if TYPE_CHECKING:
    from pathlib import Path

_GOOD = '"""Good module."""\n\n\ndef lift_value(x: int) -> int:\n    return x + 1\n'


def _chain(module: str, function: str = "lift_value", arg: int = 4) -> Chain:
    return Chain(
        module=module,
        function=function,
        arg=arg,
        const_name="BASE_VALUE",
        const_value=11,
        override_key=None,
        override_value=None,
        transform="linear",
        params=(1, 1, 0),
        hops=(
            Hop(role="const", module=module, index=0, depth=0.0),
            Hop(role="transform", module=module, index=0, depth=0.0),
        ),
        decoy_module=module,
        decoy_value=12,
        decoy_kind="unimported",
        expected=arg + 1,
        decoy_answers=(-1,),
    )


def _haystack(*modules: tuple[str, str], chain_module: str = "good_mod") -> Haystack:
    chain = _chain(chain_module)
    return Haystack(
        seed=0,
        n_modules=len(modules),
        package="handbuiltkit",
        modules=tuple(ModuleSource(name, src) for name, src in modules),
        chains=(chain, chain, chain),
    )


def test_oracle_constants_and_error_hierarchy() -> None:
    assert ORACLE_TIMEOUT_S == 60.0
    assert issubclass(OracleError, SuiteCError)


@pytest.mark.parametrize("seed", [0, 1, 2, 3, 4])
def test_execute_chains_matches_generator_model(seed: int) -> None:
    h = generate_haystack(seed, 20)
    assert execute_chains(h) == tuple(c.expected for c in h.chains)


def test_execute_chains_handles_the_hand_built_haystack() -> None:
    assert execute_chains(_haystack(("good_mod", _GOOD))) == (5, 5, 5)


def test_execute_imports_every_module() -> None:
    bad = '"""Never referenced by a chain."""\n\nraise RuntimeError("boom at import")\n'
    h = _haystack(("good_mod", _GOOD), ("lonely_mod", bad))
    with pytest.raises(OracleError, match="boom at import"):
        execute_chains(h)


def test_execute_raises_oracle_error_on_syntax_error() -> None:
    h = _haystack(("good_mod", "def lift_value(x: int) -> int\n    return x\n"))
    with pytest.raises(OracleError, match="SyntaxError"):
        execute_chains(h)


def test_execute_raises_oracle_error_on_timeout() -> None:
    slow = "import time\n\ntime.sleep(5)\n"
    h = _haystack(("good_mod", _GOOD), ("slow_mod", slow))
    with pytest.raises(OracleError, match="timed out"):
        execute_chains(h, timeout_s=0.5)


@pytest.mark.parametrize("value", ['"abc"', "True", "1.5", "None"])
def test_execute_rejects_non_int_result(value: str) -> None:
    src = f"def lift_value(x: int) -> int:\n    return {value}  # type: ignore\n"
    with pytest.raises(OracleError, match="non-int"):
        execute_chains(_haystack(("good_mod", src)))


def test_execute_parses_only_the_last_stdout_line() -> None:
    src = 'print("{not json")\n\n\ndef lift_value(x: int) -> int:\n    return x\n'
    assert execute_chains(_haystack(("good_mod", src))) == (4, 4, 4)


def test_execute_rejects_non_json_stdout() -> None:
    src = (
        "import atexit\n\natexit.register(print, 'trailing noise')\n\n\n"
        "def lift_value(x: int) -> int:\n    return x\n"
    )
    with pytest.raises(OracleError, match="JSON"):
        execute_chains(_haystack(("good_mod", src)))


def test_execute_rejects_wrong_result_count() -> None:
    src = (
        "import atexit\n\natexit.register(print, '[1, 2]')\n\n\n"
        "def lift_value(x: int) -> int:\n    return x\n"
    )
    with pytest.raises(OracleError, match="expected 3"):
        execute_chains(_haystack(("good_mod", src)))


def test_execute_leaves_no_temp_package_behind(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    execute_chains(generate_haystack(0, 16))
    assert list(tmp_path.iterdir()) == []


def test_execute_leaves_no_temp_package_behind_on_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    with pytest.raises(OracleError):
        execute_chains(_haystack(("good_mod", "raise SystemExit(3)\n")))
    assert list(tmp_path.iterdir()) == []


def test_verify_haystack_returns_executed_answers() -> None:
    h = generate_haystack(5, 20)
    v = verify_haystack(h)
    assert isinstance(v, VerifiedHaystack)
    assert v.haystack is h
    assert v.answers == tuple(c.expected for c in h.chains)
    for chain, answer in zip(h.chains, v.answers, strict=True):
        assert answer not in chain.decoy_answers


def test_verify_haystack_rejects_decoy_collision() -> None:
    h = generate_haystack(0, 20)
    first = h.chains[0]
    bad = dataclasses.replace(first, decoy_answers=(*first.decoy_answers, first.expected))
    tampered = dataclasses.replace(h, chains=(bad, h.chains[1], h.chains[2]))
    with pytest.raises(OracleError, match="decoy"):
        verify_haystack(tampered)


def test_verify_haystack_rejects_model_execution_mismatch() -> None:
    h = generate_haystack(0, 20)
    second = h.chains[1]
    wrong = second.expected + 1
    while wrong in second.decoy_answers:
        wrong += 1
    bad = dataclasses.replace(second, expected=wrong)
    tampered = dataclasses.replace(h, chains=(h.chains[0], bad, h.chains[2]))
    with pytest.raises(OracleError, match="disagree"):
        verify_haystack(tampered)
