"""Seeded generator of the suite C code-graph haystack (gpumod-1p96, E3a).

A haystack is a plausible synthetic Python package. Three 2-3 hop chains are
planted in it: a constant in module *a*, optionally overridden by a config
entry in module *c*, transformed by a function in module *b*. A same-name
decoy constant lives in module *d*, which *b* either never imports or uses
only from a sibling function that is never asked about.

Determinism rules:

* Every draw goes through ``rng.random()`` (the only ``random`` method whose
  output Python guarantees across versions) via :func:`_pick` / :func:`_int`.
* Sub-streams are seeded from SHA-256 of ``GENERATOR_VERSION:seed:label``;
  the builtin string hash is never used, and sets are never iterated.
* Filler module *i* depends only on ``(seed, i)``, never on ``n_modules``, so
  the rendered text grows with ``n_modules``.
"""

from __future__ import annotations

import builtins
import hashlib
import keyword
import math
import random
import sys
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Final, Literal

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

GENERATOR_VERSION: Final = "suite-c-gen-v1"
MIN_MODULES: Final = 16
DEPTH_BANDS: Final = {"early": (0.05, 0.30), "middle": (0.35, 0.65), "late": (0.70, 0.95)}

TransformKind = Literal["linear", "branch", "loop"]
DecoyKind = Literal["unimported", "sibling-use"]
HopRole = Literal["const", "override", "transform"]


class SuiteCError(Exception):
    """Base error for suite C (an infrastructure failure, never scored)."""


class GenerationError(SuiteCError):
    """A bounded redraw was exhausted while generating a haystack."""


@dataclass(frozen=True)
class Hop:
    """One planted hop: which role it plays and where it sits in the prompt."""

    role: HopRole
    module: str
    index: int
    depth: float


@dataclass(frozen=True)
class Chain:
    """One planted chain and the model-side answers derived from it."""

    module: str
    function: str
    arg: int
    const_name: str
    const_value: int
    override_key: str | None
    override_value: int | None
    transform: TransformKind
    params: tuple[int, ...]
    hops: tuple[Hop, ...]
    decoy_module: str
    decoy_value: int
    decoy_kind: DecoyKind
    expected: int
    decoy_answers: tuple[int, ...]


@dataclass(frozen=True)
class ModuleSource:
    """One generated module file (``<package>/<name>.py``)."""

    name: str
    source: str


@dataclass(frozen=True)
class Haystack:
    """A generated package plus the model of its three planted chains."""

    seed: int
    n_modules: int
    package: str
    modules: tuple[ModuleSource, ...]
    chains: tuple[Chain, Chain, Chain]


# --- vocabulary --------------------------------------------------------------
# Three disjoint word classes, so identifier shapes never collide:
# module names start with an adjective or noun, functions with a verb,
# constants are upper case.

_ADJECTIVES: Final = (
    "active", "atomic", "binary", "bounded", "cached", "cold", "compact", "dense",
    "dirty", "durable", "eager", "empty", "fixed", "frozen", "global", "hidden",
    "idle", "initial", "inner", "lazy", "linear", "local", "lossy", "manual",
    "mutable", "nested", "offline", "online", "outer", "partial", "pending",
    "primary", "private", "public", "raw", "remote", "scaled", "shared", "silent",
    "sparse", "stable", "static", "strict", "temporal", "upper", "warm", "brisk",
    "steady",
)  # fmt: skip
_NOUNS: Final = (
    "anchor", "archive", "batch", "beacon", "bitmap", "block", "bucket", "buffer",
    "bundle", "cache", "channel", "chunk", "cluster", "cursor", "digest", "domain",
    "engine", "event", "fiber", "frame", "gateway", "graph", "handle", "header",
    "journal", "kernel", "ledger", "lease", "matrix", "mesh", "metric", "mirror",
    "node", "offset", "packet", "page", "parcel", "pipeline", "pivot", "pool",
    "port", "quota", "region", "replica", "router", "schema", "segment",
    "shard", "slot", "socket", "span", "stream", "tensor", "tracker", "vector",
    "window", "worker", "lattice", "spool", "tablet", "volume", "ticket",
)  # fmt: skip
_VERBS: Final = (
    "align", "allocate", "apply", "assemble", "attach", "balance", "bind", "build",
    "clamp", "collect", "compose", "compute", "convert", "derive", "detach",
    "dispatch", "drain", "emit", "evict", "expand", "fetch", "flush", "fold",
    "gather", "inflate", "load", "merge", "migrate", "normalize", "pack",
    "parse", "probe", "prune", "publish", "reduce", "refresh", "resolve", "route",
    "scan", "seal", "settle", "shift", "split", "stage", "tally", "trim", "unpack",
    "update", "validate", "weigh",
)  # fmt: skip
_VOCABULARY: Final = (*_ADJECTIVES, *_NOUNS, *_VERBS)
_DICT_SUFFIXES: Final = ("DEFAULTS", "LIMITS", "SETTINGS", "WEIGHTS", "PROFILE", "OVERRIDES")
_PACKAGE_SUFFIXES: Final = ("kit", "lib", "core")
_TRANSFORMS: Final[tuple[TransformKind, ...]] = ("linear", "branch", "loop")
_DECOY_KINDS: Final[tuple[DecoyKind, ...]] = ("unimported", "sibling-use")
_BAND_ORDER: Final = ("early", "middle", "late")
_HOP_PATTERNS: Final = ((2, 2, 3), (2, 3, 2), (3, 2, 2), (2, 3, 3), (3, 2, 3), (3, 3, 2))
_BAND_PERMUTATIONS: Final = ((0, 1, 2), (0, 2, 1), (1, 0, 2), (1, 2, 0), (2, 0, 1), (2, 1, 0))
_BUILTIN_NAMES: Final = frozenset(dir(builtins))
_NAME_TRIES: Final = 200
_PARAM_TRIES: Final = 100


# --- seeded draws (rng.random() only) ----------------------------------------


def _stream(seed: int, label: str) -> random.Random:
    digest = hashlib.sha256(f"{GENERATOR_VERSION}:{seed}:{label}".encode()).digest()
    return random.Random(int.from_bytes(digest[:8], "big"))  # noqa: S311 (test data)


def _pick[T](rng: random.Random, seq: Sequence[T]) -> T:
    return seq[min(int(rng.random() * len(seq)), len(seq) - 1)]


def _int(rng: random.Random, lo: int, hi: int) -> int:
    """Uniform integer in ``[lo, hi]`` (inclusive)."""
    return lo + min(int(rng.random() * (hi - lo + 1)), hi - lo)


def _usable(name: str) -> bool:
    return (
        name.isidentifier()
        and not keyword.iskeyword(name)
        and name not in _BUILTIN_NAMES
        and name not in sys.stdlib_module_names
    )


def _fresh(rng: random.Random, used: set[str], make: Callable[[random.Random], str]) -> str:
    for _ in range(_NAME_TRIES):
        name = make(rng)
        if name not in used and _usable(name):
            used.add(name)
            return name
    raise GenerationError("identifier space exhausted")


# Identifier shapes. Word classes are disjoint, so module names (adjective or
# noun first), function names (verb first) and constants (upper case) never
# collide with each other.


def _module_name(rng: random.Random) -> str:
    roll = rng.random()
    if roll < 0.6:
        return f"{_pick(rng, _ADJECTIVES)}_{_pick(rng, _NOUNS)}"
    if roll < 0.85:
        return f"{_pick(rng, _NOUNS)}_{_pick(rng, _NOUNS)}"
    return f"{_pick(rng, _ADJECTIVES)}_{_pick(rng, _NOUNS)}_{_pick(rng, _NOUNS)}"


def _function_name(rng: random.Random) -> str:
    if rng.random() < 0.7:
        return f"{_pick(rng, _VERBS)}_{_pick(rng, _NOUNS)}"
    return f"{_pick(rng, _VERBS)}_{_pick(rng, _ADJECTIVES)}_{_pick(rng, _NOUNS)}"


def _const_name(rng: random.Random) -> str:
    roll = rng.random()
    if roll < 0.5:
        words = [_pick(rng, _ADJECTIVES), _pick(rng, _NOUNS)]
    elif roll < 0.8:
        words = [_pick(rng, _NOUNS), _pick(rng, _NOUNS)]
    else:
        words = [_pick(rng, _ADJECTIVES), _pick(rng, _NOUNS), _pick(rng, _NOUNS)]
    return "_".join(words).upper()


def _dict_name(rng: random.Random) -> str:
    if rng.random() < 0.5:
        return f"{_pick(rng, _NOUNS).upper()}_{_pick(rng, _DICT_SUFFIXES)}"
    stem = f"{_pick(rng, _ADJECTIVES)}_{_pick(rng, _NOUNS)}".upper()
    return f"{stem}_{_pick(rng, _DICT_SUFFIXES)}"


def _key(rng: random.Random) -> str:
    return f"{_pick(rng, _NOUNS)}_{_pick(rng, _NOUNS)}"


# --- transforms ---------------------------------------------------------------


def apply_transform(kind: TransformKind, params: tuple[int, ...], base: int, x: int) -> int:
    """Compute what the planted transform function returns for ``base`` and ``x``.

    * ``linear`` ``(m, k, o)``: ``base * m + x * k - o``
    * ``branch`` ``(t, m, k)``: ``base * m - x`` if ``x > t`` else ``base + x * k``
    * ``loop`` ``(r, q)``: ``base + sum((x + i) % q for i in range(r))``
    """
    if kind == "linear":
        m, k, o = params
        return base * m + x * k - o
    if kind == "branch":
        t, m, k = params
        return base * m - x if x > t else base + x * k
    r, q = params
    total = base
    for i in range(r):
        total += (x + i) % q
    return total


def _draw_params(rng: random.Random, kind: TransformKind) -> tuple[int, ...]:
    if kind == "linear":
        return (_int(rng, 2, 9), _int(rng, 2, 9), _int(rng, 0, 50))
    if kind == "branch":
        return (_int(rng, 5, 35), _int(rng, 2, 9), _int(rng, 2, 9))
    return (_int(rng, 3, 12), _int(rng, 5, 17))


def _transform_body(kind: TransformKind, params: tuple[int, ...]) -> list[str]:
    if kind == "linear":
        m, k, o = params
        return [f"    return base * {m} + x * {k} - {o}"]
    if kind == "branch":
        t, m, k = params
        return [
            f"    if x > {t}:",
            f"        return base * {m} - x",
            f"    return base + x * {k}",
        ]
    r, q = params
    return [
        "    total = base",
        f"    for i in range({r}):",
        f"        total += (x + i) % {q}",
        "    return total",
    ]


# --- filler modules ------------------------------------------------------------


@dataclass
class _Parts:
    """Mutable build state of one module before rendering."""

    name: str
    docstring: str
    imports: list[str]
    constants: list[str]
    functions: list[str]
    function_names: list[str]
    extra_constants: list[str] = field(default_factory=list)
    extra_functions: list[str] = field(default_factory=list)

    def render(self) -> str:
        lines = [f'"""{self.docstring}"""', ""]
        if self.imports:
            lines.extend(f"from . import {mod}" for mod in self.imports)
            lines.append("")
        lines.extend(self.constants)
        lines.extend(self.extra_constants)
        for block in (*self.functions, *self.extra_functions):
            lines.extend(["", "", block])
        return "\n".join(lines) + "\n"


_DOCSTRINGS: Final = (
    "{Adj} {noun} helpers.",
    "Routines that {verb} {noun} values.",
    "{Noun} bookkeeping for the {adj} path.",
    "Small {adj} {noun} utilities.",
    "Integer helpers around {noun} and {noun2} sizes.",
    "Shared {noun} arithmetic used by the {adj} {noun2} layer.",
)


def _docstring(rng: random.Random) -> str:
    adj, noun, noun2, verb = (
        _pick(rng, _ADJECTIVES),
        _pick(rng, _NOUNS),
        _pick(rng, _NOUNS),
        _pick(rng, _VERBS),
    )
    return _pick(rng, _DOCSTRINGS).format(
        Adj=adj.capitalize(), adj=adj, Noun=noun.capitalize(), noun=noun, noun2=noun2, verb=verb
    )


# Filler function bodies: ``{c1}``/``{c2}`` are module constants, ``{call}``
# a function of an imported module, ``{dict}``/``{key}`` a module dict entry.
_FILLER_SHAPES: Final = (
    ("    return x * {c1} + {c2}",),
    ("    if x > {c1}:", "        return x - {c2}", "    return x + {c2}"),
    (
        "    total = {c1}",
        "    for step in range({c2} % 7 + 1):",
        "        total += x * step",
        "    return total",
    ),
    ("    value = {call}(x + {c1})", "    return value % ({c2} + 1)"),
    ("    return max({c1}, x) - min({c2}, x)",),
    ('    return {dict}.get("{key}", {c1}) + x',),
    ("    return (x + {c1}) // ({c2} % 9 + 1)",),
    ("    return {call}(x) * {c1} - {c2}",),
    ("    steps = [x + {c1}, x * {c2}, {c1} - x]", "    return sum(steps) // len(steps)"),
)


def _filler_function(
    rng: random.Random,
    name: str,
    consts: Sequence[str],
    dict_name: str | None,
    dict_keys: Sequence[str],
    callees: Sequence[str],
) -> str:
    c1, c2 = _pick(rng, consts), _pick(rng, consts)
    shape = "\n".join(_pick(rng, _FILLER_SHAPES))
    if "{call}" in shape and not callees:
        shape = "\n".join(_FILLER_SHAPES[0])
    if "{dict}" in shape and dict_name is None:
        shape = "\n".join(_FILLER_SHAPES[4])
    lines = [f"def {name}(x: int) -> int:"]
    if rng.random() < 0.3:
        lines.append(
            f'    """{_pick(rng, _VERBS).capitalize()} the {_pick(rng, _NOUNS)} value."""'
        )
    call = _pick(rng, callees) if "{call}" in shape else ""
    key = _pick(rng, dict_keys) if "{dict}" in shape else ""
    lines.append(shape.format(c1=c1, c2=c2, call=call, dict=dict_name, key=key))
    return "\n".join(lines)


def _filler_module(seed: int, index: int, used: set[str], previous: Sequence[_Parts]) -> _Parts:
    rng = _stream(seed, f"module:{index}")
    name = _fresh(rng, used, _module_name)
    docstring = _docstring(rng)
    imports: list[str] = []
    callees: list[str] = []
    for _ in range(min(_int(rng, 0, 3), index)):
        start = int(rng.random() * index)
        for step in range(index):
            target = previous[(start + step) % index]
            if target.name not in imports:
                imports.append(target.name)
                callees.extend(f"{target.name}.{fn}" for fn in target.function_names)
                break
    consts = [_fresh(rng, used, _const_name) for _ in range(_int(rng, 2, 5))]
    constants = [f"{c} = {_int(rng, 1, 999)}" for c in consts]
    dict_name: str | None = None
    dict_keys: list[str] = []
    if rng.random() < 0.4:
        dict_name = _fresh(rng, used, _dict_name)
        for _ in range(_int(rng, 2, 4)):
            key = _key(rng)
            if key not in dict_keys:
                dict_keys.append(key)
        items = ", ".join(f'"{k}": {_int(rng, 1, 500)}' for k in dict_keys)
        constants.append(f"{dict_name}: dict[str, int] = {{{items}}}")
    function_names = [_fresh(rng, used, _function_name) for _ in range(_int(rng, 2, 4))]
    functions = [
        _filler_function(rng, fn, consts, dict_name, dict_keys, callees) for fn in function_names
    ]
    return _Parts(name, docstring, imports, constants, functions, function_names)


# --- chains -----------------------------------------------------------------------


@dataclass
class _ChainDraft:
    """The n-independent part of a chain plus its (later) placement."""

    rng: random.Random
    hops: int
    function: str
    sibling: str
    const_name: str
    config_name: str
    override_key: str
    config_extra: list[tuple[str, int]]
    const_value: int
    override_value: int
    decoy_value: int
    decoy_kind: DecoyKind
    transform: TransformKind
    params: tuple[int, ...]
    arg: int
    roles: list[tuple[HopRole, int]] = field(default_factory=list)
    decoy_index: int = -1

    @property
    def base(self) -> int:
        return self.override_value if self.hops == 3 else self.const_value

    def decoy_answers(self) -> tuple[int, ...]:
        answers = [apply_transform(self.transform, self.params, self.decoy_value, self.arg)]
        if self.hops == 3:
            answers.append(
                apply_transform(self.transform, self.params, self.const_value, self.arg)
            )
        return tuple(answers)


def _distinct_value(rng: random.Random, avoid: Sequence[int]) -> int:
    for _ in range(_PARAM_TRIES):
        value = _int(rng, 11, 97)
        if value not in avoid:
            return value
    raise GenerationError("could not draw a distinct chain value")


def _draft_chain(seed: int, k: int, hops: int, used: set[str]) -> _ChainDraft:
    rng = _stream(seed, f"chain:{k}")
    function = _fresh(rng, used, _function_name)
    sibling = _fresh(rng, used, _function_name)
    const_name = _fresh(rng, used, _const_name)
    config_name = _fresh(rng, used, _dict_name)
    override_key = _key(rng)
    extra: list[tuple[str, int]] = []
    for _ in range(_int(rng, 1, 3)):
        key = _key(rng)
        if key != override_key and key not in (e[0] for e in extra):
            extra.append((key, _int(rng, 11, 97)))
    const_value = _int(rng, 11, 97)
    override_value = _distinct_value(rng, [const_value])
    decoy_value = _distinct_value(rng, [const_value, override_value])
    decoy_kind = _pick(rng, _DECOY_KINDS)
    transform = _pick(rng, _TRANSFORMS)
    arg = _int(rng, 2, 40)
    draft = _ChainDraft(
        rng=rng,
        hops=hops,
        function=function,
        sibling=sibling,
        const_name=const_name,
        config_name=config_name,
        override_key=override_key,
        config_extra=extra,
        const_value=const_value,
        override_value=override_value,
        decoy_value=decoy_value,
        decoy_kind=decoy_kind,
        transform=transform,
        params=(),
        arg=arg,
    )
    for _ in range(_PARAM_TRIES):
        draft.params = _draw_params(rng, transform)
        expected = apply_transform(transform, draft.params, draft.base, arg)
        answers = draft.decoy_answers()
        if expected not in answers and all(abs(v) <= 9999 for v in (expected, *answers)):
            return draft
    raise GenerationError(f"chain {k}: decoy answer collides with the true answer")


def _band_indexes(band: str, n_modules: int) -> list[int]:
    lo, hi = DEPTH_BANDS[band]
    return [i for i in range(n_modules) if lo <= i / n_modules <= hi]


def _probe(start: int, candidates: Sequence[int], taken: set[int]) -> int:
    for step in range(len(candidates)):
        index = candidates[(start + step) % len(candidates)]
        if index not in taken:
            taken.add(index)
            return index
    raise GenerationError("no free module index for a planted hop")


def _place_hops(draft: _ChainDraft, n_modules: int, taken: set[int]) -> None:
    roles: list[HopRole] = (
        ["const", "override", "transform"] if draft.hops == 3 else ["const", "transform"]
    )
    perm = _pick(draft.rng, _BAND_PERMUTATIONS)
    for role, band_pos in zip(roles, perm, strict=False):
        band = _BAND_ORDER[band_pos]
        lo, hi = DEPTH_BANDS[band]
        candidates = _band_indexes(band, n_modules)
        target = math.floor((lo + draft.rng.random() * (hi - lo)) * n_modules)
        start = min(range(len(candidates)), key=lambda j: abs(candidates[j] - target))
        draft.roles.append((role, _probe(start, candidates, taken)))


def _place_decoy(
    draft: _ChainDraft, n_modules: int, taken: set[int], parts: Sequence[_Parts]
) -> None:
    transform_index = draft.roles[-1][1]
    forbidden = set(parts[transform_index].imports) if draft.decoy_kind == "unimported" else set()
    start = int(draft.rng.random() * n_modules)
    for step in range(n_modules):
        index = (start + step) % n_modules
        if index not in taken and parts[index].name not in forbidden:
            taken.add(index)
            draft.decoy_index = index
            return
    raise GenerationError("no free module index for a decoy")


def _plant(draft: _ChainDraft, parts: Sequence[_Parts]) -> None:
    index = dict(draft.roles)
    a = parts[index["const"]]
    b = parts[index["transform"]]
    d = parts[draft.decoy_index]
    a.extra_constants.append(f"{draft.const_name} = {draft.const_value}")
    d.extra_constants.append(f"{draft.const_name} = {draft.decoy_value}")
    needed = [a.name]
    if draft.hops == 3:
        c = parts[index["override"]]
        entries = [(key, value) for key, value in draft.config_extra]
        entries.insert(len(entries) // 2, (draft.override_key, draft.override_value))
        items = ", ".join(f'"{key}": {value}' for key, value in entries)
        c.extra_constants.append(f"{draft.config_name}: dict[str, int] = {{{items}}}")
        needed.append(c.name)
        base = (
            f'    base = {c.name}.{draft.config_name}.get("{draft.override_key}", '
            f"{a.name}.{draft.const_name})"
        )
    else:
        base = f"    base = {a.name}.{draft.const_name}"
    if draft.decoy_kind == "sibling-use":
        needed.append(d.name)
    for mod in needed:
        if mod not in b.imports:
            b.imports.append(mod)
    b.extra_functions.append(
        "\n".join(
            [
                f"def {draft.function}(x: int) -> int:",
                base,
                *_transform_body(draft.transform, draft.params),
            ]
        )
    )
    if draft.decoy_kind == "sibling-use":
        b.extra_functions.append(
            f"def {draft.sibling}(x: int) -> int:\n    return {d.name}.{draft.const_name} + x"
        )


def _to_chain(draft: _ChainDraft, parts: Sequence[_Parts], n_modules: int) -> Chain:
    hops = tuple(
        Hop(role=role, module=parts[i].name, index=i, depth=i / n_modules)
        for role, i in draft.roles
    )
    three = draft.hops == 3
    return Chain(
        module=hops[-1].module,
        function=draft.function,
        arg=draft.arg,
        const_name=draft.const_name,
        const_value=draft.const_value,
        override_key=draft.override_key if three else None,
        override_value=draft.override_value if three else None,
        transform=draft.transform,
        params=draft.params,
        hops=hops,
        decoy_module=parts[draft.decoy_index].name,
        decoy_value=draft.decoy_value,
        decoy_kind=draft.decoy_kind,
        expected=apply_transform(draft.transform, draft.params, draft.base, draft.arg),
        decoy_answers=draft.decoy_answers(),
    )


# --- public API -----------------------------------------------------------------


def _package_name(seed: int) -> tuple[random.Random, str]:
    rng = _stream(seed, "pkg")
    for _ in range(_NAME_TRIES):
        name = f"{_pick(rng, _NOUNS)}{_pick(rng, _PACKAGE_SUFFIXES)}"
        if _usable(name):
            return rng, name
    raise GenerationError("could not draw a package name")


def generate_haystack(seed: int, n_modules: int) -> Haystack:
    """Generate the deterministic haystack for ``(seed, n_modules)``.

    Raises:
        ValueError: ``n_modules`` is below :data:`MIN_MODULES`.
        GenerationError: a bounded redraw was exhausted.
    """
    if n_modules < MIN_MODULES:
        raise ValueError(f"n_modules must be >= {MIN_MODULES}, got {n_modules}")
    pkg_rng, package = _package_name(seed)
    pattern = _pick(pkg_rng, _HOP_PATTERNS)
    used: set[str] = {package}
    drafts = [_draft_chain(seed, k, pattern[k], used) for k in range(3)]
    parts: list[_Parts] = []
    for i in range(n_modules):
        parts.append(_filler_module(seed, i, used, parts))
    taken: set[int] = set()
    for draft in drafts:
        _place_hops(draft, n_modules, taken)
    for draft in drafts:
        _place_decoy(draft, n_modules, taken, parts)
    for draft in drafts:
        _plant(draft, parts)
    chains = tuple(_to_chain(draft, parts, n_modules) for draft in drafts)
    return Haystack(
        seed=seed,
        n_modules=n_modules,
        package=package,
        modules=tuple(ModuleSource(p.name, p.render()) for p in parts),
        chains=(chains[0], chains[1], chains[2]),
    )


def render_haystack(h: Haystack) -> str:
    """Render the package as prompt text: a preamble, then one block per module."""
    preamble = (
        f"The following is the complete source of the Python package `{h.package}` "
        f"({h.n_modules} modules plus an empty `__init__.py`). "
        "Each file starts with a `# file:` line.\n\n"
    )
    blocks = [f"# file: {h.package}/{m.name}.py\n{m.source}\n" for m in h.modules]
    return preamble + "".join(blocks)


def question_text(h: Haystack, chain_index: int) -> str:
    """The sub-question for chain ``chain_index`` (0, 1 or 2)."""
    if not 0 <= chain_index < len(h.chains):
        raise IndexError(f"chain_index must be in 0..2, got {chain_index}")
    chain = h.chains[chain_index]
    call = f"{h.package}.{chain.module}.{chain.function}({chain.arg})"
    return (
        f"\n\n---\nQuestion {chain_index + 1} of 3 about the package above: "
        f"what integer does `{call}` return when the package is imported exactly as shown? "
        "Work it out from the source. "
        "End your reply with a final line of the form `ANSWER: <integer>`.\n"
    )


def build_prompt(h: Haystack, chain_index: int) -> str:
    """The full prompt for one sub-question: the haystack, then the question."""
    return render_haystack(h) + question_text(h, chain_index)


def haystack_sha256(h: Haystack) -> str:
    """``"sha256:" + hex`` of :func:`render_haystack` (UTF-8)."""
    return "sha256:" + hashlib.sha256(render_haystack(h).encode("utf-8")).hexdigest()
