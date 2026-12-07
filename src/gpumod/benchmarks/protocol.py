"""Versioned bench protocol: one hashed file per run purpose (gpumod-n40t.1).

A ``BenchProtocol`` YAML records *which* settings produced a benchmark number —
the arms (registry id, engine, sampler, safety policy, model pins), the coding
and AgentWorld suite parameters, and the decision rule. Its ``protocol_hash``
is stamped into every result JSON by the runners; the comparing tools
(:mod:`gpumod.benchmarks.verdict`, ``scripts/run_benchmarks.py``) refuse to mix
stamps unless an explicit override is given, so a mixed-protocol comparison can
only ever happen on the record.

A secondary protocol (q545-style single-temperature AgentWorld) is a separate
file with ``stage: secondary``; its results live in their own subdirectory and
are never merged into deciding numbers. The refusal in the comparing tools is
what enforces that convention.

I/O lives only in :func:`load_protocol` / :func:`stamp` (the runners) — the
schema, hashing and uniformity check are pure.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from gpumod.benchmarks.agentworld.dataset import DOMAINS
from gpumod.benchmarks.coding.sampler_config import config_names
from gpumod.benchmarks.model_registry import REGISTRY

if TYPE_CHECKING:
    from collections.abc import Mapping


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class CodingProtocol(_Strict):
    iterations: int = Field(ge=1)
    max_tokens: int = Field(ge=1)
    levels: tuple[int, ...] = (1, 2, 3, 4, 5)


class AgentWorldProtocol(_Strict):
    sampling: Literal["arm_sampler", "fixed_temperature"] = "arm_sampler"
    # Required iff sampling == "fixed_temperature", forbidden otherwise.
    temperature: float | None = None
    sample_per_domain: int | None = Field(default=None, ge=1)
    # Subset of agentworld.dataset.DOMAINS, stored in DOMAINS order.
    domains: tuple[str, ...] | None = None
    gen_max_tokens: int = 32768
    gen_timeout_s: float = 1800.0
    judge_model: str = "opus"

    @field_validator("domains")
    @classmethod
    def _domains_subset_in_order(cls, value: tuple[str, ...] | None) -> tuple[str, ...] | None:
        if value is None:
            return None
        unknown = [d for d in value if d not in DOMAINS]
        if unknown:
            raise ValueError(f"unknown AgentWorld domains {unknown}; valid: {DOMAINS}")
        return tuple(d for d in DOMAINS if d in value)

    @model_validator(mode="after")
    def _temperature_matches_sampling(self) -> AgentWorldProtocol:
        if self.sampling == "fixed_temperature" and self.temperature is None:
            raise ValueError("sampling=fixed_temperature requires temperature")
        if self.sampling == "arm_sampler" and self.temperature is not None:
            raise ValueError("sampling=arm_sampler forbids temperature")
        return self


class VramFloorPolicy(_Strict):
    policy: Literal["vram_floor"]
    min_free_mib: int = 1000


class StressProbePolicy(_Strict):
    policy: Literal["stress_probe"]
    max_pinned_host_mib: int = Field(ge=0)
    min_memavail_mib: int = Field(ge=0)


SafetyPolicy = Annotated[VramFloorPolicy | StressProbePolicy, Field(discriminator="policy")]


class ModelPin(_Strict):
    """One pinned model source (base / LoRA / MTP drafter each get their own)."""

    repo: str
    revision: str  # 40-hex commit; branch names are rejected
    local_dir: str  # "~/..." or repo-relative; anything under /home/ is rejected
    files: tuple[str, ...]

    @field_validator("revision")
    @classmethod
    def _revision_is_commit(cls, value: str) -> str:
        if len(value) != 40 or any(c not in "0123456789abcdef" for c in value.lower()):
            raise ValueError(f"revision must be a 40-hex commit, got {value!r}")
        return value.lower()

    @field_validator("local_dir")
    @classmethod
    def _no_home_path(cls, value: str) -> str:
        if "/home/" in value:
            raise ValueError(f"local_dir must not carry a home path: {value!r}")
        return value

    @field_validator("files")
    @classmethod
    def _no_relative_prefix(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        for f in value:
            if f.startswith("./"):
                raise ValueError(f"files entries must not start with './': {f!r}")
        return value


class ArmProtocol(_Strict):
    """One benchmark arm: what is served, how, and under which safety policy."""

    id: str  # REGISTRY key
    engine: Literal["llamacpp", "strata", "vllm"]
    sampler: str  # sampler_config name
    expected_flags: tuple[str, ...] = ()  # R4
    safety: SafetyPolicy = VramFloorPolicy(policy="vram_floor")
    models: tuple[ModelPin, ...] = ()  # empty = no HF pin (e.g. Strata packs)


class DecisionSpec(_Strict):
    """Decision-rule parameters (shape only; R2 implements the rule)."""

    rule: str  # "quality-first-v1"
    alpha: float = 0.05  # two-sided CI level 1-alpha; NI tests one-sided at alpha/2
    power: float = 0.8
    aw_mde: float = 10.0
    aw_ni_margin: float = 10.0
    aw_pilot_sd: float = 34.6
    coding_ni_margin: float = 0.05
    coding_pilot_pass_rate: float = 0.97
    tc_cap: float = 2.0
    ta_cap: float = 2.0
    ctx_floor: int = 131072
    multiplicity: Literal["holm", "none"] = "holm"
    allow_underpowered: str | None = None


class BenchProtocol(_Strict):
    schema_version: Literal[1]
    name: str
    stage: Literal["final", "secondary"]
    incumbent: str
    arms: tuple[ArmProtocol, ...]
    # None allowed only for stage "secondary" (AW-only).
    coding: CodingProtocol | None = None
    agentworld: AgentWorldProtocol
    grader_version: str
    # None allowed only for stage "secondary".
    decision: DecisionSpec | None = None
    notes: str = ""  # not hashed

    @model_validator(mode="after")
    def _cross_field(self) -> BenchProtocol:
        ids = [a.id for a in self.arms]
        if len(ids) != len(set(ids)):
            raise ValueError(f"duplicate arm ids: {[i for i in ids if ids.count(i) > 1]}")
        for a in self.arms:
            if a.id not in REGISTRY:
                raise ValueError(f"arm {a.id!r} is not a REGISTRY id")
            if a.sampler not in config_names():
                raise ValueError(f"arm {a.id}: unknown sampler {a.sampler!r}")
        if self.incumbent not in ids:
            raise ValueError(f"incumbent {self.incumbent!r} is not one of the arms {ids}")
        if self.stage == "final":
            if self.coding is None:
                raise ValueError("stage=final requires coding")
            if self.decision is None:
                raise ValueError("stage=final requires decision")
        return self


def protocol_hash(p: BenchProtocol) -> str:
    """``"sha256:"`` of the canonical JSON of the protocol, notes excluded."""
    canonical = json.dumps(
        p.model_dump(mode="json", exclude={"notes"}), sort_keys=True, separators=(",", ":")
    )
    return "sha256:" + hashlib.sha256(canonical.encode()).hexdigest()


def load_protocol(path: Path) -> BenchProtocol:
    """Load and validate a protocol YAML (the only file I/O here)."""
    data = yaml.safe_load(path.read_text())
    return BenchProtocol.model_validate(data)


def arm(p: BenchProtocol, arm_id: str) -> ArmProtocol:
    """The arm with id ``arm_id``."""
    for a in p.arms:
        if a.id == arm_id:
            return a
    raise ValueError(f"arm {arm_id!r} is not one of the protocol arms {[a.id for a in p.arms]}")


def _cwd_relative(path: Path) -> str:
    try:
        return path.resolve().relative_to(Path.cwd().resolve()).as_posix()
    except ValueError:
        msg = f"{path} is outside the cwd; run from the repo root with a relative path"
        raise ValueError(msg) from None


def stamp(p: BenchProtocol, path: Path, arm_id: str) -> dict[str, str]:
    """The ``"protocol"`` block a runner writes into a result JSON."""
    return {
        "hash": protocol_hash(p),
        "path": _cwd_relative(path),
        "arm": arm_id,
        "grader_version": p.grader_version,
    }


class MixedProtocolError(ValueError):
    """Result JSONs from different (or partly un-stamped) protocols."""


@dataclass(frozen=True)
class ProtocolCheck:
    """The uniformity outcome: one hash, or an override record when mixed."""

    hash: str | None
    override: dict[str, Any] | None


def check_uniform(
    stamps: Mapping[str, str | None], *, allow_mixed: str | None = None
) -> ProtocolCheck:
    """Check that every result stamp is the same protocol hash.

    Legacy results (``protocol`` absent) stamp ``None``. All-legacy is allowed
    and yields ``ProtocolCheck(None, None)``. Anything else must be one hash;
    a mix of hashes, or of hashes with legacy ``None`` s, raises
    :class:`MixedProtocolError` naming the files — unless ``allow_mixed`` gives
    the recorded reason, in which case the outcome carries an override dict
    with the reason and every file's stamp.
    """
    hashes = {v for v in stamps.values() if v is not None}
    if not hashes:
        return ProtocolCheck(None, None)
    if len(hashes) == 1 and None not in stamps.values():
        return ProtocolCheck(next(iter(hashes)), None)
    if allow_mixed is None:
        listing = "\n".join(f"  {k}: {v or 'legacy (no stamp)'}" for k, v in stamps.items())
        raise MixedProtocolError(f"mixed protocol stamps:\n{listing}")
    return ProtocolCheck(None, {"reason": allow_mixed, "hashes": dict(stamps)})


def result_stamp(data: Mapping[str, Any]) -> str | None:
    """The protocol hash recorded in a result JSON, or None when legacy."""
    p = data.get("protocol")
    if isinstance(p, dict):
        h = p.get("hash")
        return h if isinstance(h, str) else None
    return None
