"""Guard tests for the 16 GB dGPU host's llama-swap routing file (gpumod-jhz8).

routing/llama-swap-16gb.yaml gives the 16 GB host the same one-port coding
endpoint the 24 GB host has had since gpumod-f57c: llama-swap (pinned v282)
owns LAN :7140, clients send ``model: "code"``, and the adopted member is
gemma4-12b-qat-mtp-q4 (ONE slot at the full 131072 context; gpumod-njtb
downshifted from the 2-slot multi2 preset to free VRAM for the co-resident
ASR burst — multi2 stays reserved for modes/hermes-vibe-2x). Concurrency
lives INSIDE the member, llama-swap only routes and swaps.
routing/llama-swap.yaml is the OTHER host's file and is intentionally
untouched here.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import pytest
import yaml

from gpumod.services.llama_swap import (
    _bound_host,
    load_routing,
    render_llama_swap_config,
)
from gpumod.templates.presets import PresetLoader, build_preset_dirs

if TYPE_CHECKING:
    from gpumod.models import Service
    from gpumod.services.llama_swap import LlamaSwapRouting

_REPO_ROOT = Path(__file__).resolve().parents[2]
_ROUTING_FILE = _REPO_ROOT / "routing" / "llama-swap-16gb.yaml"
_PRESETS_DIR = _REPO_ROOT / "presets"
_MEMBER_PRESET_ID = "gemma4-12b-qat-mtp-q4"
# gpumod-38l2.2: the SmolSwarm swarm joins as an OPT-IN member — reachable by
# its preset id only, NO alias (the "code" alias stays on the incumbent until
# an explicit ADOPT cutover, which did NOT happen: gpumod-38l2.1 closed KEEP).
_SMOLSWARM_PRESET_ID = "smolswarm-9b-q8-4x131072-kv4"
_SMOLSWARM_PORT = 7155
_ROUTER_PORT = 7140
_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})


@pytest.fixture(scope="module")
def routing_16gb() -> LlamaSwapRouting:
    """The tracked 16 GB routing file, parsed and validated."""
    return load_routing(_ROUTING_FILE)


@pytest.fixture(scope="module")
def preset_services() -> dict[str, Service]:
    """The repo-shared presets the renderer resolves members against."""
    found = build_preset_dirs(_PRESETS_DIR, ())
    loader = PresetLoader(preset_dirs=found.dirs, missing_dirs=found.missing)
    return {p.id: loader.to_service(p) for p in loader.discover_presets()}


def test_routing_16gb_parses_with_the_f57c_shape(routing_16gb: LlamaSwapRouting) -> None:
    """listen LAN :7140, one swap group, preload = a member (warm default)."""
    assert routing_16gb.listen == "0.0.0.0:7140"
    assert routing_16gb.listen_port == _ROUTER_PORT
    assert routing_16gb.swap_group is True
    assert routing_16gb.preload == _MEMBER_PRESET_ID


def test_exactly_one_code_alias(routing_16gb: LlamaSwapRouting) -> None:
    """Exactly one alias 'code' across ALL members (alias moves at cutover)."""
    all_aliases = [a for m in routing_16gb.members for a in m.aliases]
    assert all_aliases == ["code"]


def test_preload_member_carries_the_code_alias(routing_16gb: LlamaSwapRouting) -> None:
    """The member clients reach as 'code' is the warm preloaded default."""
    by_preset = {m.preset: m for m in routing_16gb.members}
    assert "code" in by_preset[routing_16gb.preload].aliases


def test_member_ports_are_loopback_presets_and_not_the_router_port(
    routing_16gb: LlamaSwapRouting, preset_services: dict[str, Service]
) -> None:
    """Members sit on loopback behind llama-swap; none collides with :7140.

    ``render_llama_swap_config`` is the enforced contract: it refuses a member
    that binds a non-loopback host or reuses the listen port.
    """
    for member in routing_16gb.members:
        service = preset_services[member.preset]
        assert service.port is not None, member.preset
        assert service.port != _ROUTER_PORT, member.preset
        assert _bound_host(service) in _LOOPBACK_HOSTS, member.preset
    render_llama_swap_config(routing_16gb, list(preset_services.values()))


def test_routing_file_is_ignored_by_the_preset_loader() -> None:
    """Loader-ignoring is positional: routing/ lives outside presets/.

    Operator ruling L3 (same as routing/llama-swap.yaml): the preset loader
    must never read the routing file, so it must not sit under the preset
    search dirs and must not surface as a preset id.
    """
    assert not _ROUTING_FILE.is_relative_to(_PRESETS_DIR)
    found = build_preset_dirs(_PRESETS_DIR, ())
    loader = PresetLoader(preset_dirs=found.dirs, missing_dirs=found.missing)
    preset_ids = {p.id for p in loader.discover_presets()}
    assert _MEMBER_PRESET_ID in preset_ids
    assert _ROUTING_FILE.stem not in preset_ids
    # And the routing file is not itself a loadable preset (no ``id`` field).
    # Narrowed per QA Finding 3 (gpumod-jhz8 review): match only the required-field
    # fragment a pydantic ConfigError emits for a missing id/driver, instead of a
    # near-universal 'mapping|id' alternative.
    with pytest.raises(Exception, match="field required|missing"):
        loader.load_file(_ROUTING_FILE)


def test_rendered_16gb_config_routes_code_to_the_single_slot_member(
    routing_16gb: LlamaSwapRouting, preset_services: dict[str, Service]
) -> None:
    """The rendered v282 config carries the alias and the preloaded member."""
    # The listen port goes to the unit's --listen flag, not the config file.
    assert routing_16gb.listen == "0.0.0.0:7140"
    services = list(preset_services.values())
    rendered = yaml.safe_load(render_llama_swap_config(routing_16gb, services))
    member = rendered["models"][_MEMBER_PRESET_ID]
    assert member["aliases"] == ["code"]
    assert rendered["hooks"]["on_startup"]["preload"] == [_MEMBER_PRESET_ID]


def test_smolswarm_member_present_without_alias(routing_16gb: LlamaSwapRouting) -> None:
    """gpumod-38l2.2: exactly two members; the swarm carries NO alias.

    KEEP outcome (gpumod-38l2.1): ``code`` stays on the incumbent. The swarm
    is reachable only by its preset id through :7140 — an opt-in member, not
    a default.
    """
    by_preset = {m.preset: m for m in routing_16gb.members}
    assert set(by_preset) == {_MEMBER_PRESET_ID, _SMOLSWARM_PRESET_ID}, set(by_preset)
    assert by_preset[_SMOLSWARM_PRESET_ID].aliases == []
    # Preload unchanged: the incumbent is still the warm default.
    assert routing_16gb.preload == _MEMBER_PRESET_ID


def test_rendered_16gb_config_routes_smolswarm_by_preset_id(
    routing_16gb: LlamaSwapRouting, preset_services: dict[str, Service]
) -> None:
    """The rendered config maps the swarm to loopback :7155, no alias key."""
    services = list(preset_services.values())
    rendered = yaml.safe_load(render_llama_swap_config(routing_16gb, services))
    entry = rendered["models"][_SMOLSWARM_PRESET_ID]
    # The renderer omits empty alias lists — the swarm must be alias-free.
    assert "aliases" not in entry or not entry["aliases"], entry.get("aliases")
    assert entry["proxy"] == f"http://127.0.0.1:{_SMOLSWARM_PORT}", entry["proxy"]
    # The incumbent's route is untouched.
    assert rendered["models"][_MEMBER_PRESET_ID]["proxy"] == "http://127.0.0.1:7107"
    assert rendered["hooks"]["on_startup"]["preload"] == [_MEMBER_PRESET_ID]
