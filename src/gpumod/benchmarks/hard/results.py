"""Per-item hard-suite records and the ``<bench_dir>/hard/`` results layout (gpumod-z8t1).

Every file in ``hard/`` is ``hard_<suite>_<arm>.json`` and carries a
``"hard_protocol"`` stamp with both the hard and the parent protocol hash.
Files are deliberately not named ``result_*`` and have no top-level
``"protocol"`` key, so the existing readers (``result_stamp``, the
``--appendix`` dir reader, ``decision._collect_stamps``) never see them
(FINDINGS Q5 R2).

Missing keys are never imputed: an infrastructure failure writes no record;
a model failure writes a record with ``error`` set and ``passed == 0``.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from pydantic import BaseModel, ConfigDict, Field, model_validator

from gpumod.benchmarks.hard.protocol import HardSuiteProtocol, SuiteId, hard_protocol_hash
from gpumod.benchmarks.protocol import MixedProtocolError, check_uniform

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

HARD_SUBDIR = "hard"  # convention: <bench_dir>/hard/

# Paired-key fields per suite. Every element is a str (C stringifies seeds: str(int)).
SUITE_KEY_FIELDS: Mapping[SuiteId, tuple[str, ...]] = {
    "A": ("family", "variant"),  # e.g. ("H3", "v07")
    "B": ("task_id",),
    "C": ("haystack_seed", "tier"),  # e.g. ("1042", "128k")
}

_FILENAME = re.compile(r"^hard_([ABC])_(.+)\.json$")
_SCORE_TOL = 1e-9

# All-str so JSON round-trips exactly; hashable for stats.paired_diff.
PairedKey = tuple[str, ...]


class MixedHardProtocolError(MixedProtocolError):
    """``hard/`` files stamped with different hard or parent protocol hashes."""


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class HardItemResult(_Strict):
    suite: SuiteId
    key: PairedKey
    score: float = Field(ge=0.0, le=1.0)  # == passed / total
    passed: int = Field(ge=0)  # A/B: hidden tests passed; C: sub-answers correct
    total: int = Field(ge=1)
    duration_s: float | None = Field(default=None, ge=0)
    # Model-side failure (timeout, no extractable answer): scored, passed == 0.
    error: str | None = None
    meta: dict[str, str | int | float | bool | None] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _consistent(self) -> HardItemResult:
        fields = SUITE_KEY_FIELDS[self.suite]
        if len(self.key) != len(fields):
            raise ValueError(f"suite {self.suite} key must be {fields}, got {self.key}")
        if any(not k for k in self.key):
            raise ValueError(f"key elements must be non-empty: {self.key}")
        if self.passed > self.total:
            raise ValueError(f"passed {self.passed} > total {self.total}")
        if abs(self.score - self.passed / self.total) > _SCORE_TOL:
            raise ValueError(f"score {self.score} != passed / total ({self.passed}/{self.total})")
        return self


class HardStamp(_Strict):
    hash: str  # hard_protocol_hash
    parent_protocol_hash: str
    path: str  # cwd-relative path of the hard protocol YAML
    arm: str
    suite: SuiteId


class HardResultFile(_Strict):
    # Deliberately NOT "protocol": result_stamp() must return None for these files.
    hard_protocol: HardStamp
    items: tuple[HardItemResult, ...]

    @model_validator(mode="after")
    def _consistent(self) -> HardResultFile:
        wrong = [i.key for i in self.items if i.suite != self.hard_protocol.suite]
        if wrong:
            raise ValueError(
                f"items of another suite in a suite {self.hard_protocol.suite} file: {wrong}"
            )
        seen: set[PairedKey] = set()
        dups: list[PairedKey] = []
        for i in self.items:
            if i.key in seen:
                dups.append(i.key)
            seen.add(i.key)
        if dups:
            raise ValueError(f"duplicate keys: {dups}")
        return self


@dataclass(frozen=True)
class HardResults:
    """A loaded, uniformly stamped ``hard/`` directory."""

    hard_protocol_hash: str
    parent_protocol_hash: str
    files: Mapping[tuple[SuiteId, str], HardResultFile]  # (suite, arm) -> file

    def suites(self) -> tuple[SuiteId, ...]:
        return tuple(sorted({s for s, _ in self.files}))

    def arms(self, suite: SuiteId) -> tuple[str, ...]:
        return tuple(sorted(a for s, a in self.files if s == suite))

    def scores(self, suite: SuiteId, arm: str) -> dict[PairedKey, float]:
        f = self.files.get((suite, arm))
        if f is None:
            raise ValueError(f"no hard results for suite {suite!r}, arm {arm!r}")
        return {i.key: i.score for i in f.items}


def _cwd_relative(path: Path) -> str:
    # Same rule and message as gpumod.benchmarks.protocol.stamp.
    try:
        return path.resolve().relative_to(Path.cwd().resolve()).as_posix()
    except ValueError:
        msg = f"{path} is outside the cwd; run from the repo root with a relative path"
        raise ValueError(msg) from None


def hard_stamp(p: HardSuiteProtocol, path: Path, arm_id: str, suite: SuiteId) -> HardStamp:
    """The ``"hard_protocol"`` block for one (arm, suite) file."""
    if arm_id not in p.arms:
        raise ValueError(f"arm {arm_id!r} is not one of the hard protocol arms {list(p.arms)}")
    suite_ids = [s.id for s in p.suites]
    if suite not in suite_ids:
        raise ValueError(f"suite {suite!r} is not one of the hard protocol suites {suite_ids}")
    return HardStamp(
        hash=hard_protocol_hash(p),
        parent_protocol_hash=p.parent_protocol_hash,
        path=_cwd_relative(path),
        arm=arm_id,
        suite=suite,
    )


def result_filename(suite: SuiteId, arm_id: str) -> str:
    return f"hard_{suite}_{arm_id}.json"


def _result_paths(hard_dir: Path) -> list[Path]:
    return sorted(p for p in hard_dir.iterdir() if _FILENAME.fullmatch(p.name) and p.is_file())


def _read(path: Path) -> HardResultFile:
    return HardResultFile.model_validate(json.loads(path.read_text()))


def _check_uniform_stamps(stamps: Mapping[str, HardStamp]) -> None:
    """MixedHardProtocolError when the stamps disagree on either hash."""
    for label, attr in (
        ("hard_protocol_hash", "hash"),
        ("parent_protocol_hash", "parent_protocol_hash"),
    ):
        try:
            check_uniform({name: getattr(s, attr) for name, s in stamps.items()})
        except MixedProtocolError as e:
            raise MixedHardProtocolError(f"{label}: {e}") from None


def write_hard_results(
    hard_dir: Path,
    stamp: HardStamp,
    items: Sequence[HardItemResult],
    *,
    overwrite: bool = False,
) -> Path:
    """Write one ``hard_<suite>_<arm>.json`` atomically; refuse a mixed stamp."""
    f = HardResultFile(hard_protocol=stamp, items=tuple(items))
    hard_dir.mkdir(parents=True, exist_ok=True)
    name = result_filename(stamp.suite, stamp.arm)
    stamps = {p.name: _read(p).hard_protocol for p in _result_paths(hard_dir)}
    stamps[f"{name} (new)"] = stamp
    _check_uniform_stamps(stamps)
    target = hard_dir / name
    if target.exists() and not overwrite:
        raise FileExistsError(f"{target} exists; pass overwrite=True to replace it")
    tmp = hard_dir / f"{name}.tmp"
    tmp.write_text(json.dumps(f.model_dump(mode="json"), indent=2, sort_keys=True) + "\n")
    tmp.replace(target)
    return target


def load_hard_results(
    hard_dir: Path,
    *,
    expected_hard_hash: str | None = None,
    expected_parent_hash: str | None = None,
) -> HardResults:
    """Read every ``hard_<suite>_<arm>.json`` in ``hard_dir`` (other entries ignored)."""
    paths = _result_paths(hard_dir)
    if not paths:
        raise ValueError(f"no hard result files (hard_<suite>_<arm>.json) in {hard_dir}")
    loaded: dict[str, HardResultFile] = {}
    files: dict[tuple[SuiteId, str], HardResultFile] = {}
    for p in paths:
        f = _read(p)
        s = f.hard_protocol
        if p.name != result_filename(s.suite, s.arm):
            raise ValueError(
                f"{p.name}: filename does not match its stamp (suite {s.suite}, arm {s.arm})"
            )
        loaded[p.name] = f
        files[(s.suite, s.arm)] = f
    _check_uniform_stamps({name: f.hard_protocol for name, f in loaded.items()})
    first = next(iter(loaded.values())).hard_protocol
    _expect("hard_protocol_hash", expected_hard_hash, first.hash)
    _expect("parent_protocol_hash", expected_parent_hash, first.parent_protocol_hash)
    return HardResults(
        hard_protocol_hash=first.hash,
        parent_protocol_hash=first.parent_protocol_hash,
        files=dict(sorted(files.items())),
    )


def _expect(label: str, expected: str | None, actual: str) -> None:
    if expected is not None and expected != actual:
        raise ValueError(f"{label} {actual} != expected {expected}")
