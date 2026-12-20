"""Pin the gpumod-r1av ``--parallel 2`` arms to the production code unit (gpumod-r1av).

Operator ruling 2026-12-12: do not change the model name or the port. Every arm runs
the code-mode unit's own ExecStart on :7140 with the prod ``--alias``; only the flags
under test change, plus ``--host 127.0.0.1`` for the exclusive window. The base unit is
rendered from the checked-in prod preset, so these tests need no installed unit.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from typing import TYPE_CHECKING

import pytest

from gpumod.templates.engine import TemplateEngine
from gpumod.templates.presets import PresetLoader

if TYPE_CHECKING:
    from types import ModuleType

_REPO_ROOT = Path(__file__).resolve().parents[1].parent
_ARMS_PY = _REPO_ROOT / "docs/benchmarks/20261212_swift_parallel2/arms.py"
_CODE_ID = "swift-qwen4-35b-gsq-iq3xxs-xhigh-code"


def _load_arms() -> ModuleType:
    spec = importlib.util.spec_from_file_location("r1av_arms", _ARMS_PY)
    assert spec is not None
    assert spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["r1av_arms"] = mod
    spec.loader.exec_module(mod)
    return mod


arms = _load_arms()


@pytest.fixture(scope="module")
def unit_text() -> str:
    loader = PresetLoader()
    service = loader.to_service(loader.load_file(_REPO_ROOT / f"presets/llm/{_CODE_ID}.yaml"))
    # gpumod-jvzz: the preset pins its build by tag; this TEST host map renders it
    # without touching the live ~/.config/gpumod/llamacpp-bins.yaml.
    tag_map_settings = {
        "llamacpp_bin_map": {
            "muse-1.1.1": "/opt/test-builds/muse-1.1.1/llama-server",
            "muse-1.1.1-native": "/opt/test-builds/muse-1.1.1-native/llama-server",
            "v1.1.0": "/opt/test-builds/v1.1.0/llama-server",
            "v1.2.0": "/opt/test-builds/v1.2.0/llama-server",
            "reasoning-5839ba3": "/opt/test-builds/reasoning-5839ba3/llama-server",
            "latest": "/opt/test-builds/latest/llama-server",
        },
        "llamacpp_bin_map_path": "~/.config/gpumod/llamacpp-bins.yaml",
    }
    return TemplateEngine().render_service_unit(
        service, tag_map_settings, unit_vars=service.extra_config.get("unit_vars")
    )


def _opt(argv: list[str], flag: str) -> str | None:
    return argv[argv.index(flag) + 1] if flag in argv else None


def _strip(argv: list[str], *flags_with_value: str) -> list[str]:
    out: list[str] = []
    skip = False
    for tok in argv:
        if skip:
            skip = False
            continue
        if tok in flags_with_value:
            skip = True
            continue
        out.append(tok)
    return out


def test_parse_unit_reads_prod_execstart_and_env(unit_text: str) -> None:
    env, argv = arms.parse_unit(unit_text)
    assert argv[0].endswith("llama-server")
    # gpumod-no7z.2: the prod code unit is a loopback llama-swap member on :7145.
    assert _opt(argv, "--port") == "7145"
    assert _opt(argv, "--alias") == _CODE_ID
    assert _opt(argv, "--parallel") == "2"
    assert "-kvu" in argv
    assert env["GGML_CUDA_NO_PINNED"] == "1"


def test_arm_names_are_the_preregistered_four() -> None:
    assert list(arms.ARMS) == ["0", "a", "b", "c"]


@pytest.mark.parametrize("arm", ["0", "a", "b", "c"])
def test_every_arm_keeps_port_alias_model_and_ctx(unit_text: str, arm: str) -> None:
    _, prod = arms.parse_unit(unit_text)
    _, argv = arms.arm_command(unit_text, arm)
    for flag in ("--port", "--alias", "--model", "--ctx-size"):
        assert _opt(argv, flag) == _opt(prod, flag), flag
    assert _opt(argv, "--host") == "127.0.0.1"


@pytest.mark.parametrize("arm", ["0", "a", "b", "c"])
def test_every_arm_keeps_no_pinned_env(unit_text: str, arm: str) -> None:
    env, _ = arms.arm_command(unit_text, arm)
    assert env["GGML_CUDA_NO_PINNED"] == "1"


def _one_slot(argv: list[str]) -> list[str]:
    """Prod argv as the r1av 1-slot reference: no -kvu, --parallel 1."""
    out = [t for t in argv if t != "-kvu"]
    out[out.index("--parallel") + 1] = "1"
    return out


def test_arm0_forces_one_slot_without_kvu(unit_text: str) -> None:
    # gpumod-7ggy.2: prod is now --parallel 2 -kvu; arm 0 must stay the 1-slot reference.
    _, prod = arms.parse_unit(unit_text)
    _, argv = arms.arm_command(unit_text, "0")
    assert _opt(argv, "--parallel") == "1"
    assert "-kvu" not in argv
    assert _strip(argv, "--host") == _strip(_one_slot(prod), "--host")


@pytest.mark.parametrize("arm", ["0", "a", "b", "c"])
def test_arms_carry_kvu_at_most_once(unit_text: str, arm: str) -> None:
    _, argv = arms.arm_command(unit_text, arm)
    assert argv.count("-kvu") <= 1
    assert argv.count("--kv-unified-per-slot") <= 1


def test_arm_a_changes_only_parallel(unit_text: str) -> None:
    _, prod = arms.parse_unit(unit_text)
    _, argv = arms.arm_command(unit_text, "a")
    assert _opt(argv, "--parallel") == "2"
    assert "-kvu" not in argv
    assert _strip(argv, "--host", "--parallel") == _strip(_one_slot(prod), "--host", "--parallel")


def test_arm_b_adds_kv_unified(unit_text: str) -> None:
    _, a = arms.arm_command(unit_text, "a")
    _, b = arms.arm_command(unit_text, "b")
    assert b == [*a, "-kvu"]


def test_arm_c_adds_per_slot_cap(unit_text: str) -> None:
    _, b = arms.arm_command(unit_text, "b")
    _, c = arms.arm_command(unit_text, "c")
    assert c == [*b, "--kv-unified-per-slot", "196608"]


def test_unknown_arm_rejected(unit_text: str) -> None:
    with pytest.raises(KeyError):
        arms.arm_command(unit_text, "z")


def test_parse_unit_rejects_missing_execstart() -> None:
    with pytest.raises(ValueError, match="ExecStart"):
        arms.parse_unit("[Service]\nType=simple\n")
