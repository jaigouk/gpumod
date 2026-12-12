"""Companion protocol for the hard suites (gpumod-z8t1, FINDINGS Q5 option 1).

A ``HardSuiteProtocol`` YAML is a separate file with its own
:func:`hard_protocol_hash`; it links to the main ``BenchProtocol`` by
``parent_protocol_hash`` instead of adding a field to it, so every existing
``protocol_hash`` stays byte-identical.

I/O lives only in :func:`load_hard_protocol`; schema and hashing are pure.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import re
from typing import TYPE_CHECKING, Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from gpumod.benchmarks.model_registry import REGISTRY
from gpumod.benchmarks.protocol import BenchProtocol, protocol_hash

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping
    from pathlib import Path

SuiteId = Literal["A", "B", "C"]  # B is interface-only (E6 deferred)

_SHA256 = re.compile(r"^sha256:[0-9a-f]{64}$")


def _check_sha256(v: str) -> str:
    if not _SHA256.fullmatch(v):
        raise ValueError(f"{v!r} is not 'sha256:' + 64 lower-case hex digits")
    return v


def _duplicates(xs: Iterable[Any]) -> list[Any]:
    seen: set[Any] = set()
    dups: list[Any] = []
    for x in xs:
        if x in seen and x not in dups:
            dups.append(x)
        seen.add(x)
    return dups


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class HardSuiteSpec(_Strict):
    id: SuiteId
    item_set_sha256: str
    seeds: tuple[int, ...]
    max_tokens: int = Field(ge=1)
    timeout_s: float = Field(gt=0)
    # Each >= 1, strictly increasing; () = not applicable (suite A).
    ctx_tiers: tuple[int, ...] = ()
    # Suite-specific grader (A: multi-file rule, C: exact-int).
    grader_version: str = Field(min_length=1)

    _sha = field_validator("item_set_sha256")(_check_sha256)

    @field_validator("seeds")
    @classmethod
    def _seeds(cls, v: tuple[int, ...]) -> tuple[int, ...]:
        if not v:
            raise ValueError("seeds must be non-empty")
        if dups := _duplicates(v):
            raise ValueError(f"duplicate seeds: {dups}")
        return v

    @field_validator("ctx_tiers")
    @classmethod
    def _tiers(cls, v: tuple[int, ...]) -> tuple[int, ...]:
        if any(t < 1 for t in v):
            raise ValueError(f"ctx_tiers must be >= 1: {list(v)}")
        if any(b <= a for a, b in itertools.pairwise(v)):
            raise ValueError(f"ctx_tiers must be strictly increasing: {list(v)}")
        return v


class HardSuiteProtocol(_Strict):
    schema_version: Literal[1]
    name: str
    # Bump when variants rotate (contamination).
    suite_version: int = Field(ge=1)
    # == protocol_hash(main BenchProtocol)
    parent_protocol_hash: str
    # REGISTRY ids
    arms: tuple[str, ...]
    suites: tuple[HardSuiteSpec, ...]
    notes: str = ""  # not hashed

    _sha = field_validator("parent_protocol_hash")(_check_sha256)

    @model_validator(mode="after")
    def _cross_field(self) -> HardSuiteProtocol:
        if not self.arms:
            raise ValueError("arms must be non-empty")
        if dups := _duplicates(self.arms):
            raise ValueError(f"duplicate arm ids: {dups}")
        for a in self.arms:
            if a not in REGISTRY:
                raise ValueError(f"arm {a!r} is not a REGISTRY id")
        if not self.suites:
            raise ValueError("suites must be non-empty")
        if dups := _duplicates(s.id for s in self.suites):
            raise ValueError(f"duplicate suite ids: {dups}")
        return self


def _canonical(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"))


def hard_protocol_hash(p: HardSuiteProtocol) -> str:
    """``"sha256:"`` of the canonical JSON of the hard protocol, notes excluded."""
    canonical = _canonical(p.model_dump(mode="json", exclude={"notes"}))
    return "sha256:" + hashlib.sha256(canonical.encode()).hexdigest()


def load_hard_protocol(path: Path) -> HardSuiteProtocol:
    """Load and validate a hard protocol YAML (the only file I/O here)."""
    data = yaml.safe_load(path.read_text())
    return HardSuiteProtocol.model_validate(data)


def suite_spec(p: HardSuiteProtocol, suite: SuiteId) -> HardSuiteSpec:
    """The spec of ``suite``; ValueError if the protocol does not run it."""
    for s in p.suites:
        if s.id == suite:
            return s
    raise ValueError(
        f"suite {suite!r} is not one of the protocol suites {[s.id for s in p.suites]}"
    )


def verify_parent(p: HardSuiteProtocol, parent: BenchProtocol) -> None:
    """Check that ``parent`` is the main protocol ``p`` points at, and covers its arms."""
    actual = protocol_hash(parent)
    if actual != p.parent_protocol_hash:
        raise ValueError(
            f"parent_protocol_hash {p.parent_protocol_hash} != protocol_hash(parent) {actual}"
        )
    parent_ids = {a.id for a in parent.arms}
    missing = [a for a in p.arms if a not in parent_ids]
    if missing:
        raise ValueError(f"hard arms not in the parent protocol: {missing}")


def item_set_sha256(items: Iterable[Mapping[str, Any]]) -> str:
    """Order-insensitive, content-sensitive hash of a generated item set."""
    lines = sorted(_canonical(dict(item)) for item in items)
    return "sha256:" + hashlib.sha256("\n".join(lines).encode()).hexdigest()
