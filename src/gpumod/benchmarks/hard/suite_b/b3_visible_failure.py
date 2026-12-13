"""Family B3: one failing visible test, plus hidden edge tests (gpumod-evnw).

Written from scratch. A tiny version-constraint library: a parser module and a
constraint module that uses it. The repository ships a visible test file in
which one test fails, because versions compare as strings. The issue gives
the full constraint grammar; hidden tests check the edges the visible test
does not (padding, a leading ``v``, invalid input, comma-separated clauses,
``>``, ``<=`` and ``!=``). The fix spans both modules (2 files). Variants draw
the package, module and function names and the version numbers.
"""

from __future__ import annotations

from string import Template
from typing import TYPE_CHECKING

from gpumod.benchmarks.hard.suite_b.task import SuiteBTask, new_task

if TYPE_CHECKING:
    import random

_PACKAGES = ("verkit", "pinning", "relspec", "depcheck", "vertools", "compat", "gatekeep")
_VERSION_MODS = ("version", "versions", "vparse")
_RANGE_MODS = ("ranges", "constraints", "specifiers")
_PARSE_FNS = ("parse_version", "to_version", "version_tuple")
_MATCH_FNS = ("satisfies", "matches", "allows")

_README = Template(
    """# $pkg

Version constraints for a small plugin loader.

Run the tests with `python -m pytest -q tests`.
"""
)

_INIT = Template(
    '''"""$pkg: version constraints."""

from .$range_mod import $match_fn
from .$version_mod import $parse_fn

__all__ = ["$match_fn", "$parse_fn"]
'''
)

_VERSION_BROKEN = Template(
    '''"""Version parsing."""

from __future__ import annotations


def $parse_fn(text: str) -> tuple[str, ...]:
    """Parse a ``MAJOR.MINOR.PATCH`` version."""
    return tuple(text.strip().split("."))
'''
)

_VERSION_FIXED = Template(
    '''"""Version parsing."""

from __future__ import annotations

import re

_VERSION = re.compile(r"v?(\\d+)(?:\\.(\\d+))?(?:\\.(\\d+))?")


def $parse_fn(text: str) -> tuple[int, int, int]:
    """Parse ``[v]MAJOR[.MINOR[.PATCH]]``; missing parts are 0."""
    match = _VERSION.fullmatch(text.strip())
    if match is None:
        raise ValueError(f"invalid version: {text!r}")
    major, minor, patch = (int(g) if g is not None else 0 for g in match.groups())
    return (major, minor, patch)
'''
)

_RANGE_BROKEN = Template(
    '''"""Version constraints such as ``>=1.2, <2``."""

from __future__ import annotations

from .$version_mod import $parse_fn


def $match_fn(version: str, spec: str) -> bool:
    """True if ``version`` meets the constraint ``spec``."""
    v = $parse_fn(version)
    clause = spec.strip()
    if clause.startswith(">="):
        return v >= $parse_fn(clause[2:])
    if clause.startswith("<"):
        return v < $parse_fn(clause[1:])
    if clause.startswith("=="):
        return v == $parse_fn(clause[2:])
    raise ValueError(f"unsupported clause: {clause!r}")
'''
)

_RANGE_FIXED = Template(
    '''"""Version constraints such as ``>=1.2, <2``."""

from __future__ import annotations

import operator

from .$version_mod import $parse_fn

_OPERATORS = (
    (">=", operator.ge),
    ("<=", operator.le),
    ("==", operator.eq),
    ("!=", operator.ne),
    (">", operator.gt),
    ("<", operator.lt),
)


def $match_fn(version: str, spec: str) -> bool:
    """True if ``version`` meets every comma-separated clause of ``spec``."""
    v = $parse_fn(version)
    for raw in spec.split(","):
        clause = raw.strip()
        for symbol, compare in _OPERATORS:
            if clause.startswith(symbol):
                if not compare(v, $parse_fn(clause[len(symbol) :])):
                    return False
                break
        else:
            raise ValueError(f"unsupported clause: {clause!r}")
    return True
'''
)

_VISIBLE = Template(
    """from $pkg.$range_mod import $match_fn


def test_lower_bound():
    assert $match_fn("$vis_a", ">=$vis_a_floor")


def test_upper_bound():
    assert not $match_fn("$vis_b", "<$vis_b")


def test_two_digit_minor():
    assert $match_fn("$vis_major.$vis_minor.0", ">=$vis_major.9.0")
"""
)

_TESTS = Template(
    """import pytest

from $pkg.$range_mod import $match_fn
from $pkg.$version_mod import $parse_fn


def test_parse_returns_integers():
    assert $parse_fn("$a.$b.$c") == ($a, $b, $c)


def test_parse_pads_missing_parts():
    assert $parse_fn("$a") == ($a, 0, 0)
    assert $parse_fn("$a.$b") == ($a, $b, 0)


def test_parse_accepts_leading_v():
    assert $parse_fn("v$a.$b.$c") == ($a, $b, $c)


def test_parse_rejects_garbage():
    for bad in ("$a.x", "", "$a..$b", "$a.$b.$c.4"):
        with pytest.raises(ValueError, match="invalid version"):
            $parse_fn(bad)


def test_numeric_not_lexicographic():
    assert $match_fn("$m.$mm.0", ">=$m.9.0")


def test_comma_clauses_inside_range():
    assert $match_fn("$m.$mm.$c", ">= $m.9 , < $m1")


def test_comma_clauses_outside_range():
    assert not $match_fn("$m1.0.0", ">=$m.9, <$m1")


def test_not_equal_clause():
    assert not $match_fn("$a.$b.$c", "!=$a.$b.$c")
    assert $match_fn("$a.$b.$c1", ">=$a, !=$a.$b.$c")


def test_greater_than_clause():
    assert $match_fn("$a.$b.1", ">$a.$b")
    assert not $match_fn("$a.$b.0", ">$a.$b")


def test_equal_pads_missing_parts():
    assert $match_fn("$a.$b.0", "==$a.$b")
    assert $match_fn("$a.$b.0", "<=$a.$b")
"""
)

_ISSUE = Template(
    """`tests/test_$range_mod.py` has a failing test: `$match_fn` compares versions as
text, so `$vis_major.$vis_minor.0` is treated as older than `$vis_major.9.0`. Fix the
library so that test passes and the module follows this specification.

Versions (`$pkg.$version_mod.$parse_fn(text)`):

- The form is `[v]MAJOR[.MINOR[.PATCH]]`, surrounding whitespace allowed.
- The result is a tuple of three ints; missing parts are 0 (`"2"` gives `(2, 0, 0)`).
- Anything else raises `ValueError` with a message containing `invalid version`.

Constraints (`$pkg.$range_mod.$match_fn(version, spec)`):

- `spec` is one or more clauses separated by commas; whitespace around clauses and
  operators is allowed. The version must meet every clause.
- Operators: `>=`, `<=`, `==`, `!=`, `>`, `<`. A clause without one raises `ValueError`.
- Versions in clauses follow the rules above, so `==1.2` matches `1.2.0`.

Example:

```python
>>> $match_fn("1.12.0", ">=1.9, <2")
True
```

Run the visible tests with `python -m pytest -q tests`.
"""
)


class B3VisibleFailure:
    """B3: make a failing visible test pass, scored on hidden edge tests."""

    family_id = "B3"

    def make_task(self, variant: int, rng: random.Random, *, seed: int) -> SuiteBTask:
        p: dict[str, str] = {
            "pkg": rng.choice(_PACKAGES),
            "version_mod": rng.choice(_VERSION_MODS),
            "range_mod": rng.choice(_RANGE_MODS),
            "parse_fn": rng.choice(_PARSE_FNS),
            "match_fn": rng.choice(_MATCH_FNS),
        }
        a, b, c = rng.randint(1, 9), rng.randint(10, 40), rng.randint(2, 30)
        m = rng.randint(1, 7)  # m + 1 stays one digit, so the text comparison is wrong
        data = {
            "a": str(a),
            "b": str(b),
            "c": str(c),
            "c1": str(c + 1),
            "m": str(m),
            "m1": str(m + 1),
            "mm": str(rng.randint(10, 19)),
        }
        vis = {
            "vis_a": f"{rng.randint(1, 8)}.{rng.randint(5, 9)}.0",
            "vis_b": f"{rng.randint(2, 9)}.{rng.randint(0, 9)}.{rng.randint(0, 9)}",
            "vis_major": str(rng.randint(1, 9)),
            "vis_minor": str(rng.randint(10, 29)),
        }
        vis["vis_a_floor"] = vis["vis_a"].split(".")[0] + ".1.0"
        repo = self._repo(p, fixed=False)
        repo[f"tests/test_{p['range_mod']}.py"] = _VISIBLE.substitute(p, **vis)
        return new_task(
            self.family_id,
            variant,
            seed,
            repo_files=repo,
            issue=_ISSUE.substitute(p, **vis),
            hidden_tests=_TESTS.substitute(p, **data),
            allowed_paths=self._changed(p),
            params=p,
        )

    @staticmethod
    def _changed(p: dict[str, str]) -> tuple[str, str]:
        return (f"{p['pkg']}/{p['range_mod']}.py", f"{p['pkg']}/{p['version_mod']}.py")

    @staticmethod
    def _repo(p: dict[str, str], *, fixed: bool) -> dict[str, str]:
        pkg = p["pkg"]
        return {
            "README.md": _README.substitute(p),
            f"{pkg}/__init__.py": _INIT.substitute(p),
            f"{pkg}/{p['version_mod']}.py": (
                _VERSION_FIXED if fixed else _VERSION_BROKEN
            ).substitute(p),
            f"{pkg}/{p['range_mod']}.py": (_RANGE_FIXED if fixed else _RANGE_BROKEN).substitute(p),
        }

    def reference_patch(self, task: SuiteBTask) -> dict[str, str]:
        p = {k: str(v) for k, v in task.params.items()}
        fixed = self._repo(p, fixed=True)
        return {path: fixed[path] for path in self._changed(p)}

    def noop_patch(self, task: SuiteBTask) -> dict[str, str]:
        return {}
