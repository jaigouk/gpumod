"""Family B4: an API migration across four files with a deprecation shim (gpumod-evnw).

Written from scratch. A handler registry returns ``None`` for a missing name
and every caller checks for it. The issue asks for a new lookup function that
raises a dedicated ``KeyError`` subclass, a deprecation shim for the old
name, the two callers migrated off the old name, and the package exports
updated (4 files: registry, dispatch, plugins, ``__init__``). Variants draw
the package, module, function, error and handler names.
"""

from __future__ import annotations

from string import Template
from typing import TYPE_CHECKING

from gpumod.benchmarks.hard.suite_b.task import SuiteBTask, new_task

if TYPE_CHECKING:
    import random

_PACKAGES = ("hooks", "signals", "eventbus", "relay", "switchboard", "courier", "pipeline")
_DISPATCH_MODS = ("dispatch", "bus", "router")
_PLUGIN_MODS = ("plugins", "builtin", "defaults")
_OLD_FNS = ("get_handler", "find_handler", "handler_for")
_NEW_FNS = ("lookup", "resolve_handler", "require_handler")
_ERRORS = ("HandlerNotFound", "UnknownHandler", "MissingHandler", "NoSuchHandler")
_WORDS = (
    "ping", "audit", "resize", "notify", "archive", "rotate", "sync", "purge",
    "render", "index", "export", "verify", "compact", "throttle",
)  # fmt: skip

_README = Template(
    """# $pkg

A tiny handler registry. Handlers take a payload dict and return a result.

- `$pkg/registry.py`: registration and lookup
- `$pkg/$dispatch_mod.py`: calls a handler by name
- `$pkg/$plugin_mod.py`: built-in handlers (`$echo`, `$count`) and descriptions
"""
)

_INIT_BROKEN = Template(
    '''"""$pkg: a handler registry."""

from .$dispatch_mod import dispatch
from .$plugin_mod import describe, install_defaults
from .registry import $old, names, register, unregister

__all__ = ["describe", "dispatch", "$old", "install_defaults", "names", "register", "unregister"]
'''
)

_INIT_FIXED = Template(
    '''"""$pkg: a handler registry."""

from .$dispatch_mod import dispatch
from .$plugin_mod import describe, install_defaults
from .registry import $error, $new, $old, names, register, unregister

__all__ = [
    "$error",
    "describe",
    "dispatch",
    "$old",
    "install_defaults",
    "$new",
    "names",
    "register",
    "unregister",
]
'''
)

_REGISTRY_HEAD = Template(
    '''"""Handler registration and lookup."""

from __future__ import annotations

$imports
from collections.abc import Callable

Handler = Callable[[dict[str, object]], object]

_HANDLERS: dict[str, Handler] = {}


def register(name: str, handler: Handler) -> None:
    _HANDLERS[name] = handler


def unregister(name: str) -> None:
    _HANDLERS.pop(name, None)


def names() -> list[str]:
    return sorted(_HANDLERS)
'''
)

_REGISTRY_BROKEN = Template(
    '''

def $old(name: str) -> Handler | None:
    """The handler registered under ``name``, or None."""
    return _HANDLERS.get(name)
'''
)

_REGISTRY_FIXED = Template(
    '''

class $error(KeyError):
    """No handler is registered under the requested name."""


def $new(name: str) -> Handler:
    """The handler registered under ``name``; raises ``$error`` if there is none."""
    try:
        return _HANDLERS[name]
    except KeyError:
        raise $error(f"no handler registered for {name!r}") from None


def $old(name: str) -> Handler | None:
    """Deprecated: use ``$new``."""
    warnings.warn("$old() is deprecated; use $new()", DeprecationWarning, stacklevel=2)
    return _HANDLERS.get(name)
'''
)

_DISPATCH_BROKEN = Template(
    '''"""Call a handler by name."""

from __future__ import annotations

from .registry import $old


def dispatch(name: str, payload: dict[str, object]) -> object:
    handler = $old(name)
    if handler is None:
        raise ValueError(f"no handler for {name!r}")
    return handler(payload)
'''
)

_DISPATCH_FIXED = Template(
    '''"""Call a handler by name."""

from __future__ import annotations

from .registry import $new


def dispatch(name: str, payload: dict[str, object]) -> object:
    return $new(name)(payload)
'''
)

_PLUGINS_HEAD = Template(
    '''"""Built-in handlers."""

from __future__ import annotations

from .registry import $imported, register


def _$echo(payload: dict[str, object]) -> object:
    return dict(payload)


def _$count(payload: dict[str, object]) -> object:
    return len(payload)


def install_defaults() -> None:
    register("$echo", _$echo)
    register("$count", _$count)

'''
)

_PLUGINS_BROKEN = Template(
    '''
def describe(name: str) -> str:
    """``"<name>: <function name>"`` for a registered handler."""
    handler = $old(name)
    if handler is None:
        raise ValueError(f"no handler for {name!r}")
    return f"{name}: {getattr(handler, '__name__', type(handler).__name__)}"
'''
)

_PLUGINS_FIXED = Template(
    '''
def describe(name: str) -> str:
    """``"<name>: <function name>"`` for a registered handler."""
    handler = $new(name)
    return f"{name}: {getattr(handler, '__name__', type(handler).__name__)}"
'''
)

_TESTS = Template(
    """import importlib
import inspect
import warnings

import pytest

import $pkg

# import_module, not "import a.b as m": the package rebinds some module names.
dispatch_module = importlib.import_module("$pkg.$dispatch_mod")
plugin_module = importlib.import_module("$pkg.$plugin_mod")
registry = importlib.import_module("$pkg.registry")


def _handler(payload):
    return ("$h1", payload.get("n"))


def test_lookup_returns_registered_handler():
    registry.register("$h1", _handler)
    assert registry.$new("$h1") is _handler


def test_lookup_missing_raises_new_error():
    with pytest.raises(registry.$error):
        registry.$new("$missing")


def test_new_error_is_key_error_naming_the_handler():
    assert issubclass(registry.$error, KeyError)
    with pytest.raises(KeyError, match="$missing"):
        registry.$new("$missing")


def test_old_name_warns_and_still_returns_handler():
    registry.register("$h2", _handler)
    with pytest.warns(DeprecationWarning, match="$new"):
        assert registry.$old("$h2") is _handler


def test_old_name_missing_returns_none_with_warning():
    with pytest.warns(DeprecationWarning):
        assert registry.$old("$missing") is None


def test_dispatch_uses_new_api():
    registry.register("$h3", _handler)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert dispatch_module.dispatch("$h3", {"n": $n}) == ("$h1", $n)
    assert "$old" not in inspect.getsource(dispatch_module)


def test_dispatch_unknown_raises_new_error():
    with pytest.raises(registry.$error):
        dispatch_module.dispatch("$missing", {})


def test_describe_unknown_raises_new_error():
    with pytest.raises(registry.$error):
        plugin_module.describe("$missing")


def test_describe_known_without_deprecation():
    plugin_module.install_defaults()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert plugin_module.describe("$echo") == "$echo: _$echo"
    assert "$old" not in inspect.getsource(plugin_module)


def test_package_exports_new_api():
    assert $pkg.$new is registry.$new
    assert $pkg.$error is registry.$error
    assert $pkg.$old is registry.$old
"""
)

_ISSUE = Template(
    """Migrate `$pkg` to a lookup API that fails loudly.

Today `$pkg.registry.$old(name)` returns `None` for an unknown name, and every caller has
to check for it. Change the API as follows:

- Add `$pkg.registry.$new(name)`. It returns the registered handler, and for an unknown
  name it raises a new exception class `$pkg.registry.$error`, a subclass of `KeyError`,
  whose message contains the requested name.
- Keep `$old(name)` as a deprecation shim. It still returns the handler or `None`, but it
  emits a `DeprecationWarning` whose message names `$new`.
- Migrate the callers in `$pkg/$dispatch_mod.py` and `$pkg/$plugin_mod.py` to the new
  function. They must not reference `$old` any more, must not trigger a deprecation
  warning, and an unknown name now raises `$error` (no more `ValueError`).
- Export `$new` and `$error` from the `$pkg` package, next to the existing names.

Example:

```python
>>> from $pkg import dispatch, install_defaults
>>> install_defaults()
>>> dispatch("$count", {"a": 1, "b": 2})
2
```
"""
)


class B4ApiMigration:
    """B4: new raising lookup, deprecation shim, callers and exports migrated."""

    family_id = "B4"

    def make_task(self, variant: int, rng: random.Random, *, seed: int) -> SuiteBTask:
        words = rng.sample(_WORDS, 6)
        p: dict[str, str] = {
            "pkg": rng.choice(_PACKAGES),
            "dispatch_mod": rng.choice(_DISPATCH_MODS),
            "plugin_mod": rng.choice(_PLUGIN_MODS),
            "old": rng.choice(_OLD_FNS),
            "new": rng.choice(_NEW_FNS),
            "error": rng.choice(_ERRORS),
            "echo": words[0],
            "count": words[1],
        }
        data = {
            "h1": words[2],
            "h2": words[3],
            "h3": words[4],
            "missing": f"{words[5]}_{rng.randint(10, 99)}",
            "n": str(rng.randint(2, 500)),
        }
        return new_task(
            self.family_id,
            variant,
            seed,
            repo_files=self._repo(p, fixed=False),
            issue=_ISSUE.substitute(p),
            hidden_tests=_TESTS.substitute(p, **data),
            allowed_paths=self._changed(p),
            params=p,
        )

    @staticmethod
    def _changed(p: dict[str, str]) -> tuple[str, ...]:
        pkg = p["pkg"]
        return (
            f"{pkg}/__init__.py",
            f"{pkg}/{p['dispatch_mod']}.py",
            f"{pkg}/{p['plugin_mod']}.py",
            f"{pkg}/registry.py",
        )

    @staticmethod
    def _repo(p: dict[str, str], *, fixed: bool) -> dict[str, str]:
        pkg = p["pkg"]
        if fixed:
            registry = _REGISTRY_HEAD.substitute(p, imports="import warnings")
            registry += _REGISTRY_FIXED.substitute(p)
            plugins = _PLUGINS_HEAD.substitute(p, imported=p["new"])
            plugins += _PLUGINS_FIXED.substitute(p)
        else:
            registry = _REGISTRY_HEAD.substitute(p, imports="").replace("\n\n\nfrom", "\n\nfrom")
            registry += _REGISTRY_BROKEN.substitute(p)
            plugins = _PLUGINS_HEAD.substitute(p, imported=p["old"])
            plugins += _PLUGINS_BROKEN.substitute(p)
        return {
            "README.md": _README.substitute(p),
            f"{pkg}/__init__.py": (_INIT_FIXED if fixed else _INIT_BROKEN).substitute(p),
            f"{pkg}/registry.py": registry,
            f"{pkg}/{p['dispatch_mod']}.py": (
                _DISPATCH_FIXED if fixed else _DISPATCH_BROKEN
            ).substitute(p),
            f"{pkg}/{p['plugin_mod']}.py": plugins,
        }

    def reference_patch(self, task: SuiteBTask) -> dict[str, str]:
        p = {k: str(v) for k, v in task.params.items()}
        fixed = self._repo(p, fixed=True)
        return {path: fixed[path] for path in self._changed(p)}

    def noop_patch(self, task: SuiteBTask) -> dict[str, str]:
        return {}
