"""Pin the pure parts of the gpumod-m8gu cache-ram measurement script.

The window script runs each arm as the installed code unit's own ExecStart with only
``--cache-ram N`` set, drives a fixed 4-conversation / 2-slot workload and applies the
pre-registered decision rule (PREREG.md). These tests need no GPU and no installed unit:
the base unit is rendered from the checked-in prod preset.
"""

from __future__ import annotations

import importlib.util
import itertools
import json
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pytest

from gpumod.templates.engine import TemplateEngine
from gpumod.templates.presets import PresetLoader

if TYPE_CHECKING:
    from types import ModuleType

_REPO_ROOT = Path(__file__).resolve().parents[2]
_MEASURE_PY = _REPO_ROOT / "docs/benchmarks/20261213_code_cache_ram/measure.py"
_CODE_ID = "swift-qwen4-35b-gsq-iq3xxs-xhigh-code"


def _load() -> ModuleType:
    spec = importlib.util.spec_from_file_location("m8gu_measure", _MEASURE_PY)
    assert spec is not None
    assert spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["m8gu_measure"] = mod
    spec.loader.exec_module(mod)
    return mod


m = _load()


def _prod_unit() -> str:
    loader = PresetLoader()
    service = loader.to_service(loader.load_file(_REPO_ROOT / "presets/llm" / f"{_CODE_ID}.yaml"))
    # gpumod-jvzz: presets pin builds by tag; this TEST host map renders them
    # without touching the live ~/.config/gpumod/llamacpp-bins.yaml.
    tag_map_settings: dict[str, Any] = {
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


class TestArmArgv:
    def test_appends_cache_ram_when_absent(self) -> None:
        assert m.set_cache_ram(["llama-server", "--port", "7145"], 4096) == [
            "llama-server",
            "--port",
            "7145",
            "--cache-ram",
            "4096",
        ]

    def test_replaces_existing_long_and_short_forms(self) -> None:
        argv = ["x", "--cache-ram", "8192", "-cram", "100", "--parallel", "2"]
        out = m.set_cache_ram(argv, 0)
        assert out == ["x", "--parallel", "2", "--cache-ram", "0"]

    @pytest.mark.parametrize("mib", [8192, 4096, 0])
    def test_arm_differs_from_prod_only_by_cache_ram(self, mib: int) -> None:
        unit = _prod_unit()
        _, prod = m.parse_unit(unit)
        env, argv = m.arm_command(unit, mib)
        assert argv.count("--cache-ram") == 1
        assert argv[argv.index("--cache-ram") + 1] == str(mib)
        assert m.set_cache_ram(prod, mib) == argv
        assert [t for t in argv if t not in ("--cache-ram", str(mib))][:3] == prod[:3]
        assert env["GGML_CUDA_NO_PINNED"] == "1"

    def test_arm_keeps_prod_port_alias_and_loopback(self) -> None:
        _, argv = m.arm_command(_prod_unit(), 4096)
        assert argv[argv.index("--port") + 1] == "7145"
        assert argv[argv.index("--host") + 1] == "127.0.0.1"
        assert argv[argv.index("--alias") + 1] == _CODE_ID

    def test_refuses_a_lan_bound_unit(self) -> None:
        unit = _prod_unit().replace("--host 127.0.0.1", "--host 0.0.0.0")
        with pytest.raises(ValueError, match="loopback"):
            m.arm_command(unit, 0)

    def test_systemd_run_names_the_arm_unit_and_stop_timeout(self) -> None:
        cmd = m.systemd_run_argv(0, {"A": "1"}, ["llama-server"])
        assert cmd[:3] == ["systemd-run", "--user", "--unit=m8gu-arm-0"]
        assert cmd[3] == "--property=TimeoutStopSec=60"
        assert "--setenv=A=1" in cmd
        assert cmd[-1] == "llama-server"


class TestWorkload:
    def test_schedule_rotates_four_conversations_over_two_slots(self) -> None:
        sched = m.schedule()
        assert sched == [
            [("A", 1), ("B", 1)],
            [("C", 1), ("D", 1)],
            [("A", 2), ("B", 2)],
            [("C", 2), ("D", 2)],
            [("A", 3), ("B", 3)],
            [("C", 3), ("D", 3)],
        ]

    def test_every_resume_follows_another_pair_on_the_slots(self) -> None:
        # Between two turns of one conversation, the other pair ran: its slot was taken.
        sched = m.schedule()
        for conv in m.CONVERSATIONS:
            steps = [i for i, pair in enumerate(sched) for c, _ in pair if c == conv]
            assert all(b - a == 2 for a, b in itertools.pairwise(steps))

    def test_contexts_are_deterministic_and_distinct_per_conversation(self) -> None:
        assert m.code_context("A", 30) == m.code_context("A", 30)
        a, b = m.code_context("A", 30), m.code_context("B", 30)
        assert a != b
        # No shared prefix beyond the module docstring's first characters.
        common = next((i for i, (x, y) in enumerate(zip(a, b, strict=False)) if x != y), 0)
        assert common < 20

    def test_context_is_valid_python(self) -> None:
        compile(m.code_context("C", 50), "<ctx>", "exec")

    def test_turn_prompt_keeps_context_prefix_and_varies_question(self) -> None:
        ctx = m.code_context("D", 5)
        p1, p2 = m.turn_prompt(ctx, 1), m.turn_prompt(ctx, 2)
        assert p1.startswith(ctx)
        assert p2.startswith(ctx)
        assert p1 != p2


class TestStats:
    def test_percentile_nearest_rank(self) -> None:
        vals = [5.0, 1.0, 3.0, 2.0, 4.0, 8.0, 7.0, 6.0]
        assert m.percentile(vals, 50) == 4.0
        assert m.percentile(vals, 90) == 8.0
        assert m.percentile([], 50) is None
        assert m.percentile([2.5], 90) == 2.5

    def test_parse_kb(self) -> None:
        text = "Name:\tllama-server\nRssAnon:\t  123456 kB\nMemAvailable:   9999 kB\n"
        assert m.parse_kb(text, "RssAnon") == 123456
        assert m.parse_kb(text, "MemAvailable") == 9999
        assert m.parse_kb(text, "SwapFree") is None

    def test_summary_uses_resumed_turns_only(self) -> None:
        rows: list[dict[str, Any]] = [
            {"conv": "A", "turn": 1, "status": 200, "ttft_s": 20.0, "prompt_n": 35000},
            {"conv": "A", "turn": 2, "status": 200, "ttft_s": 1.0, "prompt_n": 30},
            {"conv": "A", "turn": 3, "status": 200, "ttft_s": 3.0, "prompt_n": 30},
        ]
        s = m.summarize_arm(rows, {"mem_available_min_mib": 9000})
        assert s["resumed_ttft_p50_s"] == 1.0
        assert s["resumed_ttft_p90_s"] == 3.0
        assert s["cold_ttft_p50_s"] == 20.0
        assert s["turns_ok"] == s["turns_total"] == 3
        assert s["mem_available_min_mib"] == 9000


def _arm(
    p50: float, mem: int, *, ok: bool = True, xid: int = 0, cc: bool = True, stop: bool = False
) -> dict[str, Any]:
    return {
        "mem_stop": stop,
        "resumed_ttft_p50_s": p50,
        "mem_available_min_mib": mem,
        "turns_ok": 12 if ok else 11,
        "turns_total": 12,
        "xid_delta": xid,
        "cc16_pass": cc,
    }


class TestDecisionRule:
    def test_smallest_qualifying_arm_wins(self) -> None:
        d = m.decide({8192: _arm(2.0, 6000), 4096: _arm(2.4, 7000), 0: _arm(9.0, 9000)})
        assert d["decision_cache_ram"] == 4096
        assert d["verdicts"] == {8192: "qualifies", 4096: "qualifies", 0: "too-slow"}

    def test_zero_wins_when_it_is_fast_enough(self) -> None:
        d = m.decide({8192: _arm(2.0, 6000), 4096: _arm(2.1, 7000), 0: _arm(2.5, 9000)})
        assert d["decision_cache_ram"] == 0  # 2.5 / 2.0 = 1.25, inclusive bound

    def test_floor_excludes_an_arm(self) -> None:
        d = m.decide({8192: _arm(2.0, 3000), 4096: _arm(2.2, 5000), 0: _arm(9.0, 9000)})
        assert d["decision_cache_ram"] == 4096
        assert d["verdicts"][8192] == "below-floor"

    def test_no_arm_meets_floor_means_zero(self) -> None:
        d = m.decide({8192: _arm(2.0, 3000), 4096: _arm(2.2, 3500), 0: _arm(9.0, 3900)})
        assert d["decision_cache_ram"] == 0
        assert "floor" in d["why"]

    def test_floor_met_but_none_fast_enough_picks_lowest_ttft(self) -> None:
        d = m.decide({8192: _arm(2.0, 3000), 4096: _arm(3.0, 5000), 0: _arm(9.0, 9000)})
        assert d["decision_cache_ram"] == 4096

    @pytest.mark.parametrize("bad", [{"ok": False}, {"xid": 1}, {"cc": False}, {"stop": True}])
    def test_invalid_arm_never_wins(self, bad: dict[str, Any]) -> None:
        d = m.decide({8192: _arm(2.0, 6000), 4096: _arm(2.0, 7000), 0: _arm(2.0, 9000, **bad)})
        assert d["verdicts"][0] == "invalid"
        assert d["decision_cache_ram"] == 4096

    def test_results_rows_merge_per_arm(self, tmp_path: Path) -> None:
        rows = []
        for mib, p50 in ((8192, 2.0), (4096, 2.2), (0, 9.0)):
            rows += [
                {"arm": mib, "cmd": "workload", "ts": 0, "summary": _arm(p50, 6000)},
                {"arm": mib, "cmd": "cc16", "ts": 0, "cc16_pass": True, "cc16_summary": "PASS"},
                {"arm": mib, "cmd": "flags", "ts": 0, "xid_delta": 0, "mem_stop": False},
            ]
        f = tmp_path / "results.jsonl"
        f.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
        assert m.cmd_decide(f)["decision_cache_ram"] == 4096

    def test_constants_match_prereg(self) -> None:
        assert m.TTFT_RATIO_MAX == 1.25
        assert m.MEM_FLOOR_MIB == 4096
        assert m.ARMS == (8192, 4096, 0)
