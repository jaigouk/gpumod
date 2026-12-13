"""Family B2: thread a new setting through config, service and CLI (gpumod-evnw).

Written from scratch. A small item-normalising tool has three layers: a
validated settings loader, a service that strips, lower-cases and
de-duplicates items, and an argparse CLI. The issue asks for an optional
integer limit on the number of items returned, which must be validated in the
config layer, applied after de-duplication in the service and exposed as a
CLI option (3 files). Variants draw the package, class, method, function and
setting names and the test data.
"""

from __future__ import annotations

from string import Template
from typing import TYPE_CHECKING

from gpumod.benchmarks.hard.suite_b.task import SuiteBTask, new_task

if TYPE_CHECKING:
    import random

_PACKAGES = ("tagger", "mailer", "indexer", "digest", "harvest", "roster", "gleaner", "sieve")
_LIMITS = ("max_items", "limit", "cap", "max_results", "max_count")
_SERVICES = ("Normalizer", "Cleaner", "Collector", "Deduper")
_METHODS = ("process", "run", "apply", "clean")
_SETTINGS = ("Settings", "Options", "Config")
_LOADERS = ("load_settings", "parse_settings", "settings_from")
_WORDS = (
    "apple", "birch", "coral", "dune", "ember", "fern", "grove", "heron", "iris",
    "juniper", "kelp", "lotus", "maple", "nectar", "onyx", "pine", "quartz", "reed",
)  # fmt: skip
_PREFIXES = ("tag:", "id-", "x_", "key/")

_README = Template(
    """# $pkg

Normalises a list of items: strips whitespace and an optional prefix, lower-cases,
drops empty items and removes duplicates (first occurrence wins).

```
python -c "from $pkg.cli import main; print(main(['--strip-prefix', 'tag:', 'tag:A', 'b', 'a']))"
```

Layers: `$pkg/config.py` (validated settings), `$pkg/service.py` (the work),
`$pkg/cli.py` (argument parsing).
"""
)

_INIT = Template(
    '''"""$pkg: item normalisation."""

from .config import $settings, $loader
from .service import $service

__all__ = ["$service", "$settings", "$loader"]
'''
)

_CONFIG_BROKEN = Template(
    '''"""Settings for $pkg, validated once at the edge."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Mapping

_KNOWN = ("verbose", "strip_prefix")


@dataclass(frozen=True)
class $settings:
    verbose: bool = False
    strip_prefix: str = ""


def $loader(raw: Mapping[str, object]) -> $settings:
    """Build validated settings from a plain mapping (unknown keys are errors)."""
    unknown = sorted(set(raw) - set(_KNOWN))
    if unknown:
        raise ValueError(f"unknown setting(s): {', '.join(unknown)}")
    verbose = raw.get("verbose", False)
    if not isinstance(verbose, bool):
        raise ValueError("verbose must be a bool")
    prefix = raw.get("strip_prefix", "")
    if not isinstance(prefix, str):
        raise ValueError("strip_prefix must be a string")
    return $settings(verbose=verbose, strip_prefix=prefix)
'''
)

_CONFIG_FIXED = Template(
    '''"""Settings for $pkg, validated once at the edge."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Mapping

_KNOWN = ("verbose", "strip_prefix", "$limit")


@dataclass(frozen=True)
class $settings:
    verbose: bool = False
    strip_prefix: str = ""
    $limit: int | None = None


def $loader(raw: Mapping[str, object]) -> $settings:
    """Build validated settings from a plain mapping (unknown keys are errors)."""
    unknown = sorted(set(raw) - set(_KNOWN))
    if unknown:
        raise ValueError(f"unknown setting(s): {', '.join(unknown)}")
    verbose = raw.get("verbose", False)
    if not isinstance(verbose, bool):
        raise ValueError("verbose must be a bool")
    prefix = raw.get("strip_prefix", "")
    if not isinstance(prefix, str):
        raise ValueError("strip_prefix must be a string")
    limit = raw.get("$limit")
    if limit is not None and (not isinstance(limit, int) or isinstance(limit, bool) or limit < 1):
        raise ValueError("$limit must be an integer >= 1")
    return $settings(verbose=verbose, strip_prefix=prefix, $limit=limit)
'''
)

_SERVICE_BROKEN = Template(
    '''"""The $pkg normalisation service."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Iterable

    from .config import $settings


class $service:
    def __init__(self, settings: $settings) -> None:
        self.settings = settings

    def _normalise(self, item: str) -> str:
        text = item.strip()
        prefix = self.settings.strip_prefix
        if prefix and text.startswith(prefix):
            text = text[len(prefix) :]
        return text.strip().lower()

    def $method(self, items: Iterable[str]) -> list[str]:
        """Normalised, de-duplicated items in first-seen order."""
        seen: set[str] = set()
        out: list[str] = []
        for item in items:
            key = self._normalise(item)
            if not key or key in seen:
                continue
            seen.add(key)
            out.append(key)
        return out
'''
)

_SERVICE_FIXED = Template(
    '''"""The $pkg normalisation service."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Iterable

    from .config import $settings


class $service:
    def __init__(self, settings: $settings) -> None:
        self.settings = settings

    def _normalise(self, item: str) -> str:
        text = item.strip()
        prefix = self.settings.strip_prefix
        if prefix and text.startswith(prefix):
            text = text[len(prefix) :]
        return text.strip().lower()

    def $method(self, items: Iterable[str]) -> list[str]:
        """Normalised, de-duplicated items in first-seen order, at most ``$limit``."""
        seen: set[str] = set()
        out: list[str] = []
        for item in items:
            key = self._normalise(item)
            if not key or key in seen:
                continue
            seen.add(key)
            out.append(key)
        limit = self.settings.$limit
        return out if limit is None else out[:limit]
'''
)

_CLI_BROKEN = Template(
    '''"""Command line for $pkg."""

from __future__ import annotations

import argparse
from typing import TYPE_CHECKING

from .config import $loader
from .service import $service

if TYPE_CHECKING:
    from collections.abc import Sequence


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="$pkg")
    parser.add_argument("--verbose", action="store_true")
    parser.add_argument("--strip-prefix", default="")
    parser.add_argument("items", nargs="*")
    return parser


def main(argv: Sequence[str]) -> str:
    """Run on ``argv`` and return the output text (one item per line)."""
    args = build_parser().parse_args(list(argv))
    settings = $loader({"verbose": args.verbose, "strip_prefix": args.strip_prefix})
    result = $service(settings).$method(args.items)
    lines = list(result)
    if settings.verbose:
        lines.insert(0, f"{len(result)} item(s)")
    return "\\n".join(lines)
'''
)

_CLI_FIXED = Template(
    '''"""Command line for $pkg."""

from __future__ import annotations

import argparse
from typing import TYPE_CHECKING

from .config import $loader
from .service import $service

if TYPE_CHECKING:
    from collections.abc import Sequence


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="$pkg")
    parser.add_argument("--verbose", action="store_true")
    parser.add_argument("--strip-prefix", default="")
    parser.add_argument("--$option", dest="$limit", type=int, default=None)
    parser.add_argument("items", nargs="*")
    return parser


def main(argv: Sequence[str]) -> str:
    """Run on ``argv`` and return the output text (one item per line)."""
    args = build_parser().parse_args(list(argv))
    raw: dict[str, object] = {"verbose": args.verbose, "strip_prefix": args.strip_prefix}
    if args.$limit is not None:
        raw["$limit"] = args.$limit
    settings = $loader(raw)
    result = $service(settings).$method(args.items)
    lines = list(result)
    if settings.verbose:
        lines.insert(0, f"{len(result)} item(s)")
    return "\\n".join(lines)
'''
)

_TESTS = Template(
    """import pytest

from $pkg.cli import main
from $pkg.config import $settings, $loader
from $pkg.service import $service

ITEMS = $items
MESSAGE = "$limit must be an integer >= 1"


def test_default_has_no_limit():
    assert $settings().$limit is None


def test_loader_accepts_limit():
    assert $loader({"$limit": $k}).$limit == $k


def test_loader_rejects_zero():
    with pytest.raises(ValueError, match=MESSAGE):
        $loader({"$limit": 0})


def test_loader_rejects_non_integers():
    for bad in ("$k", True, 1.5):
        with pytest.raises(ValueError, match=MESSAGE):
            $loader({"$limit": bad})


def test_service_applies_limit_after_dedupe():
    assert $service($settings($limit=$k)).$method(ITEMS) == $limited


def test_service_without_limit_keeps_all():
    assert $service($settings($limit=None)).$method(ITEMS) == $all_items


def test_cli_limit_option():
    assert main(["--$option", "$k", *ITEMS]) == "\\n".join($limited)


def test_cli_limit_with_verbose_counts_limited_items():
    assert main(["--verbose", "--$option", "1", *ITEMS]) == "1 item(s)\\n" + $all_items[0]


def test_cli_rejects_invalid_limit():
    with pytest.raises(ValueError, match=MESSAGE):
        main(["--$option", "0", *ITEMS])


def test_cli_limit_and_prefix_combined():
    out = main(["--strip-prefix", "$prefix", "--$option", "2", *$prefixed])
    assert out == "\\n".join($prefixed_expected)
"""
)

_ISSUE = Template(
    """Feature request: limit the number of items `$pkg` returns.

Add an optional setting `$limit` (an integer, default `None` meaning no limit) and thread
it through all three layers:

- `$pkg.config`: `$settings` gets a `$limit` field (default `None`), and `$loader`
  accepts the `$limit` key. Anything other than an integer of at least 1 (including
  booleans, strings and floats) raises `ValueError` with a message containing
  `$limit must be an integer >= 1`.
- `$pkg.service`: `$service.$method` returns at most `$limit` items. The limit applies
  after normalisation and de-duplication, keeping the first items in order.
- `$pkg.cli`: a new option `--$option N` sets the limit. An invalid value such as `0`
  must surface the same `ValueError` from `main`. With `--verbose`, the count line
  reports the number of items actually returned.

Existing behaviour without the option must not change.

Example:

```python
>>> from $pkg.cli import main
>>> print(main(["--$option", "2", "$ex0", "$ex1", "$ex0_upper", "$ex2"]))
$ex0
$ex1
```
"""
)


def _dedupe(items: list[str]) -> list[str]:
    out: list[str] = []
    for item in items:
        key = item.strip().lower()
        if key and key not in out:
            out.append(key)
    return out


class B2FeatureFlag:
    """B2: a validated config flag threaded through config -> service -> CLI."""

    family_id = "B2"

    def make_task(self, variant: int, rng: random.Random, *, seed: int) -> SuiteBTask:
        limit = rng.choice(_LIMITS)
        p: dict[str, str] = {
            "pkg": rng.choice(_PACKAGES),
            "limit": limit,
            "option": limit.replace("_", "-"),
            "settings": rng.choice(_SETTINGS),
            "loader": rng.choice(_LOADERS),
            "service": rng.choice(_SERVICES),
            "method": rng.choice(_METHODS),
        }
        words = rng.sample(_WORDS, 10)
        distinct = words[:6]
        items = [
            distinct[0],
            distinct[1].upper(),
            f"  {distinct[0]}  ",
            distinct[2],
            "",
            distinct[1],
        ]
        items += [distinct[3], distinct[4].title(), distinct[5]]
        all_items = _dedupe(items)
        k = rng.randint(2, len(all_items) - 1)
        prefix = rng.choice(_PREFIXES)
        prefixed = [
            f"{prefix}{words[6]}",
            words[7],
            f"{prefix}{words[6].upper()}",
            f"{prefix}{words[8]}",
        ]
        data = {
            "items": repr(items),
            "k": str(k),
            "limited": repr(all_items[:k]),
            "all_items": repr(all_items),
            "prefix": prefix,
            "prefixed": repr(prefixed),
            "prefixed_expected": repr([words[6], words[7]]),
        }
        issue = _ISSUE.substitute(
            p, ex0=words[9], ex1=words[8], ex0_upper=words[9].upper(), ex2=words[7]
        )
        return new_task(
            self.family_id,
            variant,
            seed,
            repo_files=self._repo(p, fixed=False),
            issue=issue,
            hidden_tests=_TESTS.substitute(p, **data),
            allowed_paths=self._changed(p),
            params=p,
        )

    @staticmethod
    def _changed(p: dict[str, str]) -> tuple[str, ...]:
        return tuple(f"{p['pkg']}/{m}.py" for m in ("cli", "config", "service"))

    @staticmethod
    def _repo(p: dict[str, str], *, fixed: bool) -> dict[str, str]:
        pkg = p["pkg"]
        return {
            "README.md": _README.substitute(p),
            f"{pkg}/__init__.py": _INIT.substitute(p),
            f"{pkg}/config.py": (_CONFIG_FIXED if fixed else _CONFIG_BROKEN).substitute(p),
            f"{pkg}/service.py": (_SERVICE_FIXED if fixed else _SERVICE_BROKEN).substitute(p),
            f"{pkg}/cli.py": (_CLI_FIXED if fixed else _CLI_BROKEN).substitute(p),
        }

    def reference_patch(self, task: SuiteBTask) -> dict[str, str]:
        p = {k: str(v) for k, v in task.params.items()}
        fixed = self._repo(p, fixed=True)
        return {path: fixed[path] for path in self._changed(p)}

    def noop_patch(self, task: SuiteBTask) -> dict[str, str]:
        return {}
