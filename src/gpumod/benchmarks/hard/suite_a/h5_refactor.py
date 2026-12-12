"""Family H5: multi-file refactor (multifile-v1 answer; gpumod-zuxw.4).

A five-file package is shown inline. The model extracts a storage interface
into a new module ``<pkg>/ports.py`` (a runtime-checkable ``typing.Protocol``),
injects it into the service instead of constructing the concrete store, and
renames a summary function across every module without leaving an alias,
keeping the public API otherwise unchanged. Difficulty knob (fixed): four
files touched (ports, service, report, ``__init__``). Variants draw the
package, class, method, function and field names plus the sample data from
the injected rng.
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
    from collections.abc import Mapping

FILES_TOUCHED = 4  # ports, service, report, __init__ (fixed knob)

_PACKAGES = ("inventory", "ledger", "timesheet", "stockroom", "billing", "warehouse", "payroll")
_RECORDS = ("Record", "Entry", "LineItem", "Booking", "Row")
_FILE_STORES = ("FileStore", "DiskStore", "JsonStore", "LocalStore")
_SERVICES = ("Service", "Tracker", "Registry", "Coordinator")
_STORES = ("Store", "RecordStore", "Repository", "StoragePort")
_OLD_NAMES = ("summarize", "tally", "aggregate", "rollup", "crunch")
_NEW_NAMES = ("summarize_totals", "totals_by_key", "aggregate_totals", "group_totals")
_KEY_FIELDS = ("sku", "region", "team", "account", "label", "category")
_QTY_FIELDS = ("qty", "units", "hours", "amount", "quantity")
_ADD_METHODS = ("add", "record", "register", "put")
_LIST_METHODS = ("all", "entries", "rows", "list_all")
_SUMMARY_METHODS = ("summary", "totals", "breakdown")
_REPORT_FNS = ("render_report", "format_report", "build_report")
_WORDS = ("north", "south", "alpha", "bravo", "cedar", "delta", "ember", "frost", "gamma")
_SAMPLE_SIZE = 6

# Hidden tests the unmodified base must fail (the refactor itself).
REFACTOR_TESTS = (
    "test_ports_module_defines_store_protocol",
    "test_concrete_store_satisfies_protocol",
    "test_service_module_does_not_import_storage",
    "test_renamed_function_exported_and_correct",
    "test_old_function_name_fully_removed",
    "test_package_exports_renamed_api",
)

# ---------------------------------------------------------------- base package

_BASE_INIT = Template(
    '''"""The $package package."""

from .models import $record
from .report import $report_fn
from .service import $service, $old_name
from .storage import $file_store

__all__ = [$base_all]
'''
)

_MODELS = Template(
    '''"""Domain model."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class $record:
    $key_field: str
    $qty_field: int
'''
)

_STORAGE = Template(
    '''"""Concrete storage (in-memory backing dict standing in for a file)."""

from __future__ import annotations

from .models import $record


class $file_store:
    def __init__(self, path: str = "records.db") -> None:
        self.path = path
        self._backing: dict[str, list[$record]] = {}

    def load(self) -> list[$record]:
        return list(self._backing.get(self.path, []))

    def save(self, records: list[$record]) -> None:
        self._backing[self.path] = list(records)
'''
)

_BASE_SERVICE = Template(
    '''"""Application service."""

from __future__ import annotations

from .models import $record
from .storage import $file_store


class $service:
    def __init__(self) -> None:
        self._store = $file_store()

    def $add_method(self, $key_field: str, $qty_field: int) -> $record:
        records = self._store.load()
        rec = $record($key_field, $qty_field)
        records.append(rec)
        self._store.save(records)
        return rec

    def $list_method(self) -> list[$record]:
        return self._store.load()

    def $summary_method(self) -> dict[str, int]:
        return $old_name(self._store.load())


def $old_name(records: list[$record]) -> dict[str, int]:
    """Total $qty_field per $key_field, keys sorted."""
    totals: dict[str, int] = {}
    for rec in records:
        totals[rec.$key_field] = totals.get(rec.$key_field, 0) + rec.$qty_field
    return dict(sorted(totals.items()))
'''
)

_BASE_REPORT = Template(
    '''"""Plain-text report."""

from __future__ import annotations

from . import service


def $report_fn(svc: service.$service) -> str:
    totals = service.$old_name(svc.$list_method())
    lines = ["$package report"]
    lines += [f"{key}: {total}" for key, total in totals.items()]
    lines.append(f"TOTAL: {sum(totals.values())}")
    return "\\n".join(lines) + "\\n"
'''
)

# ------------------------------------------------------------ reference package

_REF_INIT = Template(
    '''"""The $package package."""

from .models import $record
from .ports import $store
from .report import $report_fn
from .service import $service, $new_name
from .storage import $file_store

__all__ = [$ref_all]
'''
)

_REF_PORTS = Template(
    '''"""Storage interface."""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from .models import $record


@runtime_checkable
class $store(Protocol):
    def load(self) -> list[$record]: ...

    def save(self, records: list[$record]) -> None: ...
'''
)

_REF_SERVICE = Template(
    '''"""Application service."""

from __future__ import annotations

from .models import $record
from .ports import $store


class $service:
    def __init__(self, store: $store) -> None:
        self._store = store

    def $add_method(self, $key_field: str, $qty_field: int) -> $record:
        records = self._store.load()
        rec = $record($key_field, $qty_field)
        records.append(rec)
        self._store.save(records)
        return rec

    def $list_method(self) -> list[$record]:
        return self._store.load()

    def $summary_method(self) -> dict[str, int]:
        return $new_name(self._store.load())


def $new_name(records: list[$record]) -> dict[str, int]:
    """Total $qty_field per $key_field, keys sorted."""
    totals: dict[str, int] = {}
    for rec in records:
        totals[rec.$key_field] = totals.get(rec.$key_field, 0) + rec.$qty_field
    return dict(sorted(totals.items()))
'''
)

_REF_REPORT = Template(
    '''"""Plain-text report."""

from __future__ import annotations

from . import service


def $report_fn(svc: service.$service) -> str:
    totals = service.$new_name(svc.$list_method())
    lines = ["$package report"]
    lines += [f"{key}: {total}" for key, total in totals.items()]
    lines.append(f"TOTAL: {sum(totals.values())}")
    return "\\n".join(lines) + "\\n"
'''
)

# ------------------------------------------------------------------ stub package

_STUB_SERVICE = Template(
    '''"""Application service (stub)."""

from __future__ import annotations

from .models import $record
from .storage import $file_store


class $service:
    def __init__(self) -> None:
        raise NotImplementedError

    def $add_method(self, $key_field: str, $qty_field: int) -> $record:
        raise NotImplementedError

    def $list_method(self) -> list[$record]:
        raise NotImplementedError

    def $summary_method(self) -> dict[str, int]:
        raise NotImplementedError


def $old_name(records: list[$record]) -> dict[str, int]:
    raise NotImplementedError
'''
)

_STUB_STORAGE = Template(
    '''"""Concrete storage (stub)."""

from __future__ import annotations

from .models import $record


class $file_store:
    def __init__(self, path: str = "records.db") -> None:
        raise NotImplementedError

    def load(self) -> list[$record]:
        raise NotImplementedError

    def save(self, records: list[$record]) -> None:
        raise NotImplementedError
'''
)

_STUB_REPORT = Template(
    '''"""Plain-text report (stub)."""

from __future__ import annotations

from . import service


def $report_fn(svc: service.$service) -> str:
    raise NotImplementedError
'''
)

# ------------------------------------------------------------------ visible tests

_VISIBLE_TESTS = Template(
    """from $package import $service, $report_fn


def test_added_records_are_listed():
    svc = $service()
    svc.$add_method("a", 2)
    assert [rec.$key_field for rec in svc.$list_method()] == ["a"]


def test_summary_totals_per_key():
    svc = $service()
    svc.$add_method("b", 3)
    svc.$add_method("a", 2)
    svc.$add_method("b", 4)
    assert svc.$summary_method() == {"a": 2, "b": 7}


def test_report_ends_with_grand_total():
    svc = $service()
    svc.$add_method("a", 5)
    assert $report_fn(svc).endswith("TOTAL: 5\\n")
"""
)

# ------------------------------------------------------------------- hidden tests

_TESTS = Template(
    r"""import ast
import importlib
import pathlib
import sys

PKG = $package
PKG_DIR = pathlib.Path(__file__).parent / PKG
MODULES = [PKG + "." + m for m in ("models", "storage", "ports", "service", "report")]
KEYS = $sample_keys
QTYS = $sample_qtys
SUMMARY = $summary
REPORT = $report_expected
EXPECTED_ALL = $expected_all


class _MemStore:
    def __init__(self):
        self.data = []
        self.saves = 0

    def load(self):
        return list(self.data)

    def save(self, records):
        self.data = list(records)
        self.saves += 1


def _pkg():
    return importlib.import_module(PKG)


def _filled_service(store):
    svc = getattr(_pkg(), $service)(store)
    for key, qty in zip(KEYS, QTYS):
        getattr(svc, $add_method)(key, qty)
    return svc


def test_ports_module_defines_store_protocol():
    ports = importlib.import_module(PKG + ".ports")
    store = getattr(ports, $store)
    assert getattr(store, "_is_protocol", False) is True
    assert callable(getattr(store, "load", None))
    assert callable(getattr(store, "save", None))


def test_concrete_store_satisfies_protocol():
    store = getattr(importlib.import_module(PKG + ".ports"), $store)
    file_store = getattr(importlib.import_module(PKG + ".storage"), $file_store)
    assert isinstance(file_store(), store)
    assert not isinstance(object(), store)


def test_service_module_does_not_import_storage():
    tree = ast.parse((PKG_DIR / "service.py").read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            module = (node.module or "").split(".")
            assert "storage" not in module, ast.dump(node)
            assert "storage" not in [a.name for a in node.names], ast.dump(node)
        elif isinstance(node, ast.Import):
            for alias in node.names:
                assert "storage" not in alias.name.split("."), ast.dump(node)


def test_service_uses_injected_store():
    store = _MemStore()
    svc = _filled_service(store)
    assert len(store.data) == len(KEYS)
    assert store.saves == len(KEYS)
    assert [getattr(r, $key_field) for r in getattr(svc, $list_method)()] == KEYS
    assert getattr(svc, $summary_method)() == SUMMARY


def test_renamed_function_exported_and_correct():
    pkg = _pkg()
    record = getattr(pkg, $record)
    records = [record(k, q) for k, q in zip(KEYS, QTYS)]
    result = getattr(pkg, $new_name)(records)
    assert result == SUMMARY
    assert list(result) == sorted(SUMMARY)


def test_old_function_name_fully_removed():
    files = sorted(PKG_DIR.rglob("*.py"))
    assert files
    for path in files:
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            names = []
            if isinstance(node, ast.Name):
                names.append(node.id)
            elif isinstance(node, ast.Attribute):
                names.append(node.attr)
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                names.append(node.name)
            elif isinstance(node, ast.alias):
                names += [node.name.split(".")[-1], node.asname or ""]
            elif isinstance(node, ast.Constant) and isinstance(node.value, str):
                names.append(node.value)
            assert $old_name not in names, (path.name, ast.dump(node))
    assert not hasattr(_pkg(), $old_name)


def test_package_exports_renamed_api():
    pkg = _pkg()
    assert sorted(pkg.__all__) == EXPECTED_ALL
    for name in EXPECTED_ALL:
        assert hasattr(pkg, name), name


def test_report_output_unchanged():
    svc = _filled_service(_MemStore())
    assert getattr(_pkg(), $report_fn)(svc) == REPORT


def test_every_module_imports_cleanly():
    for target in [PKG, *MODULES]:
        for name in [n for n in sys.modules if n == PKG or n.startswith(PKG + ".")]:
            del sys.modules[name]
        importlib.import_module(target)


def test_existing_behaviour_preserved():
    pkg = _pkg()
    file_store = getattr(pkg, $file_store)
    service = getattr(pkg, $service)
    svc = service(file_store())
    getattr(svc, $add_method)("a", 2)
    assert [getattr(r, $key_field) for r in getattr(svc, $list_method)()] == ["a"]
    svc = service(file_store())
    getattr(svc, $add_method)("b", 3)
    getattr(svc, $add_method)("a", 2)
    getattr(svc, $add_method)("b", 4)
    assert getattr(svc, $summary_method)() == {"a": 2, "b": 7}
    svc = service(file_store())
    getattr(svc, $add_method)("a", 5)
    assert getattr(pkg, $report_fn)(svc).endswith("TOTAL: 5\n")
"""
)

# ------------------------------------------------------------------------ prompt

_PROMPT = Template(
    """You are given the Python package `$package` (five files, shown below) and its tests.
Refactor it as follows, keeping every behaviour unchanged:

1. Create the new module `$package/ports.py` holding a `typing.Protocol` named `$store`,
   decorated with `@runtime_checkable`, that declares the two storage methods
   `load(self) -> list[$record]` and `save(self, records: list[$record]) -> None`.
2. Inject the store: `$service.__init__(self, store: $store)` takes the store as its only
   argument and uses it instead of constructing `$file_store` itself. `$package/service.py`
   must not import the `storage` module at all (depend on the protocol in `ports`).
3. Rename the function `$old_name` to `$new_name` in every module that defines or uses it.
   Leave no alias, re-export or other reference to the old name anywhere in the package.
4. `$package/__init__.py` keeps exporting the same public API with the rename applied and
   additionally exports `$store`; `__all__` lists exactly the exported names.

Report output, summary results and storage behaviour must stay byte-for-byte identical.

Current package:

$base_package
Existing tests (`tests/test_existing.py`, written against the current API; shown for
reference only, do not return it - after the refactor the same behaviour must hold with the
store passed in explicitly):

```python
$visible_tests```

Usage example (after the refactor):

    from $package import $file_store, $service, $new_name
    svc = $service($file_store())
    svc.$add_method("a", 2)
    $new_name(svc.$list_method())    # -> {'a': 2}

$format_instruction
"""
)


def _quoted_list(names: list[str]) -> str:
    return ", ".join(repr(n) for n in sorted(names))


def _summary(keys: list[str], qtys: list[int]) -> dict[str, int]:
    totals: dict[str, int] = {}
    for key, qty in zip(keys, qtys, strict=True):
        totals[key] = totals.get(key, 0) + qty
    return dict(sorted(totals.items()))


def _report(package: str, summary: Mapping[str, int]) -> str:
    lines = [f"{package} report"]
    lines += [f"{key}: {total}" for key, total in summary.items()]
    lines.append(f"TOTAL: {sum(summary.values())}")
    return "\n".join(lines) + "\n"


def _base_all(p: Mapping[str, ParamValue]) -> list[str]:
    return [str(p[k]) for k in ("record", "report_fn", "service", "old_name", "file_store")]


def _ref_all(p: Mapping[str, ParamValue]) -> list[str]:
    names = [str(p[k]) for k in ("record", "store", "report_fn", "service", "new_name")]
    return [*names, str(p["file_store"])]


def _paths(package: str) -> dict[str, str]:
    return {
        "init": f"{package}/__init__.py",
        "models": f"{package}/models.py",
        "storage": f"{package}/storage.py",
        "service": f"{package}/service.py",
        "report": f"{package}/report.py",
        "ports": f"{package}/ports.py",
    }


def _sub(template: Template, p: Mapping[str, ParamValue]) -> str:
    return template.substitute(
        {k: str(v) for k, v in p.items()},
        base_all=_quoted_list(_base_all(p)),
        ref_all=_quoted_list(_ref_all(p)),
    )


def _base_files(p: Mapping[str, ParamValue]) -> dict[str, str]:
    paths = _paths(str(p["package"]))
    return {
        paths["init"]: _sub(_BASE_INIT, p),
        paths["models"]: _sub(_MODELS, p),
        paths["storage"]: _sub(_STORAGE, p),
        paths["service"]: _sub(_BASE_SERVICE, p),
        paths["report"]: _sub(_BASE_REPORT, p),
    }


class H5Refactor:
    """``TaskFamily`` for H5 (multi-file answer)."""

    @property
    def family_id(self) -> str:
        return "H5"

    @property
    def answer_format(self) -> AnswerFormat:
        return "multifile"

    def make_item(self, variant: int, rng: random.Random, *, seed: int) -> SuiteAItem:
        words = rng.sample(_WORDS, 3)
        keys = [rng.choice(words) for _ in range(_SAMPLE_SIZE)]
        qtys = [rng.randint(1, 40) for _ in range(_SAMPLE_SIZE)]
        package = rng.choice(_PACKAGES)
        summary = _summary(keys, qtys)
        params: dict[str, ParamValue] = {
            "package": package,
            "record": rng.choice(_RECORDS),
            "file_store": rng.choice(_FILE_STORES),
            "service": rng.choice(_SERVICES),
            "store": rng.choice(_STORES),
            "old_name": rng.choice(_OLD_NAMES),
            "new_name": rng.choice(_NEW_NAMES),
            "key_field": rng.choice(_KEY_FIELDS),
            "qty_field": rng.choice(_QTY_FIELDS),
            "add_method": rng.choice(_ADD_METHODS),
            "list_method": rng.choice(_LIST_METHODS),
            "summary_method": rng.choice(_SUMMARY_METHODS),
            "report_fn": rng.choice(_REPORT_FNS),
            "sample_keys": ",".join(keys),
            "sample_qtys": ",".join(str(q) for q in qtys),
            "report_expected": _report(package, summary),
            "files_touched": FILES_TOUCHED,
        }
        base_files = _base_files(params)
        allowed = tuple(sorted({*base_files, _paths(package)["ports"]}))
        names = {
            k: repr(params[k])
            for k in (
                "package",
                "record",
                "file_store",
                "service",
                "store",
                "old_name",
                "new_name",
                "key_field",
                "add_method",
                "list_method",
                "summary_method",
                "report_fn",
            )
        }
        test_code = _TESTS.substitute(
            names,
            sample_keys=repr(keys),
            sample_qtys=repr(qtys),
            summary=repr(summary),
            report_expected=repr(params["report_expected"]),
            expected_all=repr(sorted(_ref_all(params))),
        )
        prompt = _PROMPT.substitute(
            {k: str(v) for k, v in params.items()},
            base_package=render_files("multifile", base_files),
            visible_tests=_sub(_VISIBLE_TESTS, params),
            format_instruction=format_instruction("multifile", allowed),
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
            base_files=base_files,
            allowed_paths=allowed,
            params=params,
        )

    def reference_solution(self, item: SuiteAItem) -> dict[str, str]:
        p = item.params
        paths = _paths(str(p["package"]))
        return {
            paths["init"]: _sub(_REF_INIT, p),
            paths["ports"]: _sub(_REF_PORTS, p),
            paths["service"]: _sub(_REF_SERVICE, p),
            paths["report"]: _sub(_REF_REPORT, p),
        }

    def stub_solution(self, item: SuiteAItem) -> dict[str, str]:
        p = item.params
        paths = _paths(str(p["package"]))
        return {
            paths["storage"]: _sub(_STUB_STORAGE, p),
            paths["service"]: _sub(_STUB_SERVICE, p),
            paths["report"]: _sub(_STUB_REPORT, p),
        }
