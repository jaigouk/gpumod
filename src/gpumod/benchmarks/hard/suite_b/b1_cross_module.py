"""Family B1: a cross-module bug reported with a traceback (gpumod-evnw).

Written from scratch. A small stock-valuation package: a row parser and a
summary module that calls it. The summary still unpacks rows as tuples after
the parser started returning a dataclass (the traceback in the issue), and
the parser truncates the decimal unit price instead of converting it to
cents. The fix spans the parser and its caller (2 files). Variants draw the
package, module, class, function and field names, the separator and the data.
"""

from __future__ import annotations

from decimal import Decimal
from string import Template
from typing import TYPE_CHECKING

from gpumod.benchmarks.hard.suite_b.task import SuiteBTask, new_task

if TYPE_CHECKING:
    import random

_PACKAGES = (
    "pantry",
    "depot",
    "catalog",
    "shipments",
    "supplies",
    "canteen",
    "workshop",
    "larder",
)
_RECORDS = ("Item", "Line", "Entry", "Article", "Product")
_ROWS_MODS = ("rows", "records", "parsing")
_SUMMARY_MODS = ("summary", "totals", "valuation")
_PARSE_FNS = ("parse_row", "parse_line", "read_row", "decode_line")
_TOTAL_FNS = ("total_value", "grand_total", "stock_value", "inventory_value")
_TOP_FNS = ("top_items", "most_valuable", "leaders", "top_by_value")
_QTY_FIELDS = ("qty", "count", "units", "quantity")
_PRICE_FIELDS = ("price_cents", "unit_cents", "cents_each")
_SEPS = (",", ";", "|")
_WORDS = (
    "bolt", "nut", "washer", "hinge", "spring", "valve", "gasket", "rivet",
    "bracket", "pulley", "clamp", "spindle", "sprocket", "bearing", "flange",
)  # fmt: skip
# Decimal prices where int(float(p) * 100) is off by one cent.
_TRICKY = ("0.29", "0.57", "1.13", "1.15", "2.3", "4.35")

_README = Template(
    """# $pkg

Stock valuation helpers.

Each input line is `name${sep}quantity${sep}unit price`, where the unit price is a
decimal amount such as `4.25`. Whitespace around fields is ignored. Blank lines
and lines starting with `#` are skipped by the summary functions.

All amounts are handled as integer cents.
"""
)

_INIT = Template(
    '''"""$pkg: stock valuation helpers."""

from .$rows_mod import $rec, $parse_fn
from .$summary_mod import $top_fn, $total_fn

__all__ = ["$rec", "$parse_fn", "$top_fn", "$total_fn"]
'''
)

_ROWS_HEAD = Template(
    '''"""Parsing of $pkg rows."""

from __future__ import annotations

from dataclasses import dataclass
$extra_import
SEP = "$sep"


@dataclass(frozen=True)
class $rec:
    name: str
    $qty: int
    $price: int  # unit price in cents

'''
)

_ROWS_BROKEN = Template(
    '''
def $parse_fn(line: str) -> $rec:
    """Parse one ``name${sep}quantity${sep}unit price`` row."""
    name, qty, price = (part.strip() for part in line.split(SEP))
    return $rec(name=name, $qty=int(qty), $price=int(float(price)))
'''
)

_ROWS_FIXED = Template(
    '''
def $parse_fn(line: str) -> $rec:
    """Parse one ``name${sep}quantity${sep}unit price`` row."""
    parts = [part.strip() for part in line.split(SEP)]
    if len(parts) != 3:
        raise ValueError(f"expected 3 fields: {line!r}")
    name, qty, price = parts
    cents = Decimal(price) * 100
    return $rec(name=name, $qty=int(qty), $price=int(cents))
'''
)

_SUMMARY_HEAD = Template(
    '''"""Valuation of $pkg stock lines."""

from __future__ import annotations

from typing import TYPE_CHECKING

from .$rows_mod import $parse_fn

if TYPE_CHECKING:
    from collections.abc import Iterable, Iterator

    from .$rows_mod import $rec


def _rows(lines: Iterable[str]) -> Iterator[$rec]:
    for line in lines:
        text = line.strip()
        if not text or text.startswith("#"):
            continue
        yield $parse_fn(text)

'''
)

_SUMMARY_BROKEN = Template(
    '''
def $total_fn(lines: Iterable[str]) -> int:
    """Total value in cents: the sum of quantity * unit price."""
    total = 0
    for name, qty, price in _rows(lines):
        total += qty * price
    return total


def $top_fn(lines: Iterable[str], n: int = 3) -> list[str]:
    """Names of the ``n`` most valuable rows, highest first; ties by name."""
    ranked = [(qty * price, name) for name, qty, price in _rows(lines)]
    ranked.sort(key=lambda pair: (-pair[0], pair[1]))
    return [name for _, name in ranked[:n]]
'''
)

_SUMMARY_FIXED = Template(
    '''
def $total_fn(lines: Iterable[str]) -> int:
    """Total value in cents: the sum of quantity * unit price."""
    return sum(row.$qty * row.$price for row in _rows(lines))


def $top_fn(lines: Iterable[str], n: int = 3) -> list[str]:
    """Names of the ``n`` most valuable rows, highest first; ties by name."""
    ranked = [(row.$qty * row.$price, row.name) for row in _rows(lines)]
    ranked.sort(key=lambda pair: (-pair[0], pair[1]))
    return [name for _, name in ranked[:n]]
'''
)

_MONEY = '''"""Formatting of cent amounts."""

from __future__ import annotations


def format_cents(cents: int) -> str:
    """``1234`` -> ``"$12.34"``."""
    sign = "-" if cents < 0 else ""
    cents = abs(cents)
    return f"{sign}${cents // 100}.{cents % 100:02d}"
'''

_CLI = Template(
    '''"""Plain-text report over stock lines."""

from __future__ import annotations

from .money import format_cents
from .$summary_mod import $top_fn, $total_fn


def main(lines: list[str]) -> str:
    """Two-line report: the total value and the most valuable item."""
    best = $top_fn(lines, 1)
    return f"Total: {format_cents($total_fn(lines))}\\nTop: {best[0] if best else '-'}"
'''
)

_TESTS = Template(
    """from $pkg.cli import main
from $pkg.$rows_mod import $parse_fn
from $pkg.$summary_mod import $top_fn, $total_fn

SEP = "$sep"


def _row(name, qty, price):
    return SEP.join([name, str(qty), price])


def test_price_is_converted_to_cents():
    assert $parse_fn(_row("$w0", $q0, "$p0")).$price == $c0


def test_whole_number_price():
    assert $parse_fn(_row("$w1", $q1, "$p1")).$price == $c1


def test_conversion_is_exact():
    assert $parse_fn(_row("$w2", 1, "$tricky")).$price == $tricky_cents


def test_fields_are_stripped():
    row = $parse_fn(" $w3 $sep $q3 $sep $p3 ")
    assert (row.name, row.$qty, row.$price) == ("$w3", $q3, $c3)


def test_total_value():
    lines = [_row("$w0", $q0, "$p0"), _row("$w1", $q1, "$p1"), _row("$w3", $q3, "$p3")]
    assert $total_fn(lines) == $total


def test_total_skips_blank_and_comment_lines():
    lines = ["# header", "", _row("$w0", $q0, "$p0"), "   ", _row("$w1", $q1, "$p1")]
    assert $total_fn(lines) == $total01


def test_top_orders_by_value():
    lines = [_row("$w0", $q0, "$p0"), _row("$w1", $q1, "$p1"), _row("$w3", $q3, "$p3")]
    assert $top_fn(lines, 2) == $top2


def test_top_breaks_ties_by_name():
    lines = [_row("$tb", 3, "1.00"), _row("$big", 9, "9.99"), _row("$ta", 2, "1.50")]
    assert $top_fn(lines, 3) == ["$big", "$tie_first", "$tie_second"]


def test_report():
    lines = [_row("$w0", $q0, "$p0"), _row("$w1", $q1, "$p1")]
    assert main(lines) == "Total: $$$total01_text\\nTop: $top1"
"""
)

_ISSUE = Template(
    """The stock report crashes. Calling `$pkg.cli.main(...)` on any input with at least one
row fails like this:

```
Traceback (most recent call last):
  File "report.py", line 4, in <module>
    print(main(lines))
  File "$pkg/cli.py", line 11, in main
    best = $top_fn(lines, 1)
  File "$pkg/$summary_mod.py", line $tb_line, in $top_fn
    ranked = [(qty * price, name) for name, qty, price in _rows(lines)]
TypeError: cannot unpack non-iterable $rec object
```

Once that is fixed, the totals are still wrong: unit prices lose their cents.

Expected behaviour (row format in README.md):

- `$pkg.$rows_mod.$parse_fn(line)` returns an object of class `$rec` whose `$price`
  is the unit price in whole cents, converted exactly from the decimal amount (`4.35`
  gives 435, `3` gives 300).
- `$pkg.$summary_mod.$total_fn(lines)` returns the total value in cents (sum of quantity
  times unit price), skipping blank and `#` lines.
- `$pkg.$summary_mod.$top_fn(lines, n)` returns the names of the `n` most valuable rows,
  highest value first, ties broken by name.
- `$pkg.cli.main(lines)` keeps its two-line output format.

Example:

```python
>>> from $pkg.$summary_mod import $total_fn
>>> $total_fn(["$ex_a${sep}4${sep}0.25", "$ex_b${sep}10${sep}0.05"])
150
```
"""
)


def _price(rng: random.Random, *, whole: bool) -> str:
    if whole:
        return str(rng.randint(2, 40))
    return f"{rng.randint(1, 60)}.{rng.randint(1, 99):02d}"


def _cents(price: str) -> int:
    return int(Decimal(price) * 100)


class B1CrossModule:
    """B1: traceback-driven fix across a parser and its caller."""

    family_id = "B1"

    def make_task(self, variant: int, rng: random.Random, *, seed: int) -> SuiteBTask:
        p: dict[str, str] = {
            "pkg": rng.choice(_PACKAGES),
            "rec": rng.choice(_RECORDS),
            "rows_mod": rng.choice(_ROWS_MODS),
            "summary_mod": rng.choice(_SUMMARY_MODS),
            "parse_fn": rng.choice(_PARSE_FNS),
            "total_fn": rng.choice(_TOTAL_FNS),
            "top_fn": rng.choice(_TOP_FNS),
            "qty": rng.choice(_QTY_FIELDS),
            "price": rng.choice(_PRICE_FIELDS),
            "sep": rng.choice(_SEPS),
        }
        repo = self._repo(p, fixed=False)
        words = rng.sample(_WORDS, 9)
        data = self._data(rng, words)
        tb_line = next(
            n
            for n, line in enumerate(repo[f"{p['pkg']}/{p['summary_mod']}.py"].splitlines(), 1)
            if "ranked = [(qty * price" in line
        )
        issue = _ISSUE.substitute(p, tb_line=tb_line, ex_a=words[7], ex_b=words[8])
        tests = _TESTS.substitute(p, **data)
        return new_task(
            self.family_id,
            variant,
            seed,
            repo_files=repo,
            issue=issue,
            hidden_tests=tests,
            allowed_paths=self._changed(p),
            params=p,
        )

    @staticmethod
    def _data(rng: random.Random, words: list[str]) -> dict[str, str]:
        q = [rng.randint(2, 30) for _ in range(4)]
        prices = [_price(rng, whole=False), _price(rng, whole=True), "", _price(rng, whole=False)]
        cents = [_cents(x) if x else 0 for x in prices]
        tricky = rng.choice(_TRICKY)
        values = {words[i]: q[i] * cents[i] for i in (0, 1, 3)}
        while len(set(values.values())) < 3:  # distinct values keep the ranking unambiguous
            q[3] += 1
            values[words[3]] = q[3] * cents[3]
        ranked = sorted(values, key=lambda w: (-values[w], w))
        total01 = values[words[0]] + values[words[1]]
        best01 = min((words[0], words[1]), key=lambda w: (-values[w], w))
        ta, tb = sorted((words[4], words[5]))
        return {
            **{f"w{i}": words[i] for i in range(4)},
            **{f"q{i}": str(q[i]) for i in range(4)},
            **{f"p{i}": prices[i] for i in (0, 1, 3)},
            **{f"c{i}": str(cents[i]) for i in (0, 1, 3)},
            "tricky": tricky,
            "tricky_cents": str(_cents(tricky)),
            "total": str(sum(values.values())),
            "total01": str(total01),
            "total01_text": f"{total01 // 100}.{total01 % 100:02d}",
            "top2": repr(ranked[:2]),
            "top1": best01,
            "tb": words[5],
            "ta": words[4],
            "tie_first": ta,
            "tie_second": tb,
            "big": words[6],
        }

    @staticmethod
    def _changed(p: dict[str, str]) -> tuple[str, str]:
        return (f"{p['pkg']}/{p['rows_mod']}.py", f"{p['pkg']}/{p['summary_mod']}.py")

    @staticmethod
    def _repo(p: dict[str, str], *, fixed: bool) -> dict[str, str]:
        rows = _ROWS_HEAD.substitute(
            p, extra_import="from decimal import Decimal\n" if fixed else ""
        ) + (_ROWS_FIXED if fixed else _ROWS_BROKEN).substitute(p)
        summary = _SUMMARY_HEAD.substitute(p) + (
            _SUMMARY_FIXED if fixed else _SUMMARY_BROKEN
        ).substitute(p)
        pkg = p["pkg"]
        return {
            "README.md": _README.substitute(p),
            f"{pkg}/__init__.py": _INIT.substitute(p),
            f"{pkg}/{p['rows_mod']}.py": rows,
            f"{pkg}/{p['summary_mod']}.py": summary,
            f"{pkg}/money.py": _MONEY,
            f"{pkg}/cli.py": _CLI.substitute(p),
        }

    def reference_patch(self, task: SuiteBTask) -> dict[str, str]:
        p = {k: str(v) for k, v in task.params.items()}
        fixed = self._repo(p, fixed=True)
        return {path: fixed[path] for path in self._changed(p)}

    def noop_patch(self, task: SuiteBTask) -> dict[str, str]:
        return {}
