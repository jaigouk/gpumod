"""Guard tests for the Swift GSQ-RCO IQ3_XXS bench presets (gpumod-n34r).

Swift (``ukisai/Swift-Qwen4-35B-A3B-GSQ-RCO-GGUF`` @ a8525bde) is a reasoning-efficient
post-train of Qwen4-35B-A3B on the **exact ISTA per-tensor allocation**: only the weights
differ; the n-gram table is byte-identical to ISTA's and is shared via ``--ple``.

- S-h ``swift-qwen4-35b-gsq-iq3xxs``: twin of ``qwen4-35b-gsq-iq3xxs`` (template default high).
- S-x ``swift-qwen4-35b-gsq-iq3xxs-xhigh``: twin of ``qwen4-35b-gsq-iq3xxs-xhigh``.
- K ``qwen4-35b-gsq-iq3xxs-xhigh-mtp``: the ISTA xhigh knowledge arm on the same block.

Adopted block (2026-12-12): Edge case 1 fired (Swift r0 at 524288 left 827 MiB VRAM free
on nvidia_rs 580.196.07), then the operator chose ctx 262144 + MTP n1 (q8_0 draft KV) for
every arm from probe M (n1 at 262144: 3259 MiB free, decode +18% Swift / +15% K). The
ISTA presets stay untouched; K is a 262144 + MTP n1 copy of the ISTA xhigh preset.
``ARMS`` holds the adopted rows of ``smoke/probes.jsonl``, and
``test_arms_match_adopted_probe_rows`` re-reads that file.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shlex
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest
import yaml

from gpumod.benchmarks.coding.sampler_config import QWEN4_THINKING
from gpumod.benchmarks.model_registry import REGISTRY
from gpumod.preflight.vram_check import DEFAULT_SAFETY_MARGIN_MB, VRAMCheck
from gpumod.templates.engine import TemplateEngine
from gpumod.templates.presets import PresetLoader

_REPO_ROOT = Path(__file__).resolve().parents[2]
_PRESETS_ROOT = _REPO_ROOT / "presets"
_LLM_DIR = _PRESETS_ROOT / "llm"
_BENCH = _REPO_ROOT / "docs/benchmarks/20261212_swift_gsq_iq3xxs_vs_qwen38pi"
_PROBES = _BENCH / "smoke/probes.jsonl"
_HASHES = _BENCH / "smoke/hashes.md"

_GSQ_DIR = "$HOME/bin/models/Qwen4-35B-A3B/GSQ-RCO"
_SWIFT_DIR = "$HOME/bin/models/Qwen4-35B-A3B/Swift-GSQ-RCO"
_ISTA_SHARD_1 = f"{_GSQ_DIR}/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf"
_SWIFT_SHARD_1 = f"{_SWIFT_DIR}/Swift-Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf"
_NGRAM_Q8 = f"{_GSQ_DIR}/ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf"
_SWIFT_REPO = "ukisai/Swift-Qwen4-35B-A3B-GSQ-RCO-GGUF"
_SWIFT_REVISION = "a8525bde2c99870b6a82ea348268cd88faad8403"
_SWIFT_SHA = "f16bc2bd2fec98d1b9157920e7d02cd7aa7aa5f6d7fa950d97e5a02ca3ec1a8c"

_ADOPTED_CTX = 262144  # Edge case 1, then the operator's 262144 + MTP n1 block
_MTP_FLAGS = [
    "--spec-type",
    "draft-mtp",
    "--spec-draft-n-max",
    "1",
    "-ctkd",
    "q8_0",
    "-ctvd",
    "q8_0",
]
_CTX_FLOOR = 163840  # E2 under README amendment A1 (operator: >= 160K)
_MIN_FREE_MB = 1024  # RAMCheck's fixed floor
_E2_FREE_MB = 1000
_PROMPT_CACHE_CAP_MB = 8192  # llama-server --cache-ram default (e8 rung d)
_RAMCHECK_MB = 35570  # (shard 1 + ngram Q8_0) // 1 MiB; Swift and ISTA both floor to it
_FACTOR = 0.35


@dataclass(frozen=True)
class Arm:
    port: int
    model_path: str
    effort: str | None  # reasoning_effort kwarg; None = template default (high)
    twin: str  # the ISTA preset this one copies
    peak_mb: int  # vram_peak_mb of the adopted probe row
    free_mb: int  # vram_free_mb of the adopted probe row
    peak_delta_mb: int  # memavail_before - memavail_min (adopted row)
    rss_8k_mib: int  # server VmRSS after the 8K smoke (adopted row)
    label: str  # adopted probe row label
    needles: tuple[float, ...]  # depths whose needle was found at the adopted ctx


ARMS: dict[str, Arm] = {
    "swift-qwen4-35b-gsq-iq3xxs": Arm(
        7142, _SWIFT_SHARD_1, None, "qwen4-35b-gsq-iq3xxs",
        20422, 3241, 24320 - 15042, 1178, "adopt_mtp1_262144", (0.1, 0.5, 0.9),
    ),
    "swift-qwen4-35b-gsq-iq3xxs-xhigh": Arm(
        7141, _SWIFT_SHARD_1, "xhigh", "qwen4-35b-gsq-iq3xxs-xhigh",
        20422, 3241, 24579 - 15561, 2338, "adopt_xhigh_mtp1_262144", (0.1, 0.5, 0.9),
    ),
    "qwen4-35b-gsq-iq3xxs-xhigh-mtp": Arm(
        7144, _ISTA_SHARD_1, "xhigh", "qwen4-35b-gsq-iq3xxs-xhigh",
        # K missed the 0.1-depth needle (answer degenerated to "3333..."): a measured
        # knowledge-arm result, not retried (E2 gates challengers only).
        20422, 3241, 24478 - 14758, 2204, "adopt_xhigh_mtp1_262144", (0.5, 0.9),
    ),
}  # fmt: skip
_IDS = sorted(ARMS)
_SWIFT_IDS = [i for i in _IDS if i.startswith("swift-")]
_K_ID = "qwen4-35b-gsq-iq3xxs-xhigh-mtp"


def _file(preset_id: str) -> Path:
    return _LLM_DIR / f"{preset_id}.yaml"


def _raw(preset_id: str) -> dict[str, Any]:
    data: dict[str, Any] = yaml.safe_load(_file(preset_id).read_text())
    return data


def _raw_tokens(preset_id: str) -> list[str]:
    return shlex.split(_raw(preset_id)["unit_vars"]["extra_args"])


def _flag(tokens: list[str], flag: str) -> str | None:
    if flag not in tokens:
        return None
    return tokens[tokens.index(flag) + 1]


def _without(tokens: list[str], *flags: str) -> list[str]:
    out: list[str] = []
    skip = False
    for tok in tokens:
        if skip:
            skip = False
            continue
        if tok in flags:
            skip = True
            continue
        out.append(tok)
    return out


def _service(preset_id: str) -> Any:
    loader = PresetLoader()
    return loader.to_service(loader.load_file(_file(preset_id)))


def _render(preset_id: str) -> str:
    service = _service(preset_id)
    return TemplateEngine().render_service_unit(
        service, {}, unit_vars=service.extra_config.get("unit_vars")
    )


def _rows() -> list[dict[str, Any]]:
    return [json.loads(line) for line in _PROBES.read_text().splitlines() if line.strip()]


def _adopted_rows() -> dict[str, dict[str, Any]]:
    adopted = [r for r in _rows() if r.get("adopted") is True]
    ids = [r["arm_id"] for r in adopted]
    dupes = sorted({i for i in ids if ids.count(i) > 1})
    assert not dupes, f"more than one adopted probe row for {dupes} (verdict.py refuses this)"
    return {r["arm_id"]: r for r in adopted}


def _r0_row() -> dict[str, Any]:
    (row,) = [r for r in _rows() if r["label"] == "r0_load_524288"]
    return row


def _idle_memavail_min_mb() -> int:
    """Lowest MemAvailable measured before any probe on the blank host (this smoke)."""
    return min(r["memavail_before_mb"] for r in _rows())


def _found_depths(row: dict[str, Any], ctx: int) -> list[float]:
    return sorted(n["depth"] for n in row["needles"] if n["found"] and n["ctx"] == ctx)


@pytest.mark.parametrize("preset_id", _IDS)
class TestSwiftCommonBlock:
    def test_preset_loads_via_loader(self, preset_id: str) -> None:
        preset = PresetLoader().load_file(_file(preset_id))
        assert preset.id == preset_id
        assert preset.port == ARMS[preset_id].port
        assert preset.driver == "llamacpp"
        assert preset.preflight_required is True

    def test_load_directory_does_not_silently_skip(self, preset_id: str) -> None:
        presets = PresetLoader().load_directory(_PRESETS_ROOT)
        assert preset_id in [p.id for p in presets]

    def test_model_path_is_swift_shard_1(self, preset_id: str) -> None:
        # Swift arms load the Swift shard 1; K keeps the ISTA shard 1.
        raw = _raw(preset_id)
        expected = ARMS[preset_id].model_path
        assert raw["model_path"] == raw["unit_vars"]["model_path"] == expected
        assert (expected == _SWIFT_SHARD_1) == preset_id.startswith("swift-")

    def test_ple_reuses_ista_q8_ngram_table(self, preset_id: str) -> None:
        assert _flag(_raw_tokens(preset_id), "--ple") == _NGRAM_Q8

    def test_port_unique_across_presets(self, preset_id: str) -> None:
        port = ARMS[preset_id].port
        others = (
            p for p in _PRESETS_ROOT.rglob("*.yaml") if p.resolve() != _file(preset_id).resolve()
        )
        taken = {yaml.safe_load(p.read_text()).get("port") for p in others}
        assert port not in taken

    def test_alias_matches_id(self, preset_id: str) -> None:
        assert _flag(_raw_tokens(preset_id), "--alias") == preset_id

    def test_raw_yaml_has_no_home_path(self, preset_id: str) -> None:
        text = _file(preset_id).read_text()
        assert "/home/" not in text
        home = os.path.expanduser("~")
        if home not in ("", "/", "~"):
            assert home not in text
        for path in re.findall(r"\S*/bin/\S*", text):
            assert path.lstrip("'\"").startswith("$HOME/"), path

    def test_no_placeholder_vram_values(self, preset_id: str) -> None:
        text = _file(preset_id).read_text()
        assert not re.search(r"#\s*estimate|\bTODO\b|\bTBD\b", text, re.IGNORECASE)
        assert re.search(r"^vram_mb: \d+\s+# measured \d{4}-\d{2}-\d{2}", text, re.MULTILINE)

    def test_vram_mb_matches_measured_peak(self, preset_id: str) -> None:
        peak = ARMS[preset_id].peak_mb
        assert peak + 300 <= _raw(preset_id)["vram_mb"] <= peak + 400

    def test_vram_fits_with_margin_and_no_mtp_overhead(self, preset_id: str) -> None:
        # The embedded MTP head is inside the measured peak (mtp_vram_included), so no
        # flat MTP overhead is charged on top. Usable VRAM on this driver = used + free on
        # the r0 row (nvidia_rs 580.196.07 exposes ~400 MiB less than 580.159.03 did).
        service = _service(preset_id)
        assert _raw(preset_id)["unit_vars"]["mtp_vram_included"] is True
        assert VRAMCheck()._compute_mtp_overhead(service) == 0
        r0 = _r0_row()
        usable = r0["vram_peak_mb"] + r0["vram_free_mb"]
        assert service.vram_mb + DEFAULT_SAFETY_MARGIN_MB <= usable

    def test_registry_entry_matches_preset(self, preset_id: str) -> None:
        spec = REGISTRY[preset_id]
        preset = PresetLoader().load_file(_file(preset_id))
        assert spec.id == spec.service_id == preset.id
        assert spec.port == preset.port
        assert spec.file == Path(ARMS[preset_id].model_path).name
        assert spec.sampler is QWEN4_THINKING

    def test_mtp_n1_flags_match_adopted_row(self, preset_id: str) -> None:
        # Embedded head (blk.40): no separate draft model file.
        row = _adopted_rows()[preset_id]
        assert (row["nmax"], row["kvd"]) == (1, "q8_0")
        tokens = _raw_tokens(preset_id)
        start = tokens.index("--spec-type")
        assert tokens[start : start + len(_MTP_FLAGS)] == _MTP_FLAGS
        for flag in ("-md", "--model-draft"):
            assert flag not in tokens, flag

    def test_no_flash_attn_flag(self, preset_id: str) -> None:
        assert "flash_attn" not in _raw(preset_id)["unit_vars"]
        assert "--flash-attn" not in _render(preset_id)

    def test_no_pinned_default_and_localhost(self, preset_id: str) -> None:
        uv = _raw(preset_id)["unit_vars"]
        assert "no_pinned" not in uv
        assert "host" not in uv
        rendered = _render(preset_id)
        assert "--host 127.0.0.1" in rendered
        assert 'Environment="GGML_CUDA_NO_PINNED=1"' in rendered

    def test_arms_match_adopted_probe_rows(self, preset_id: str) -> None:
        arm = ARMS[preset_id]
        row = _adopted_rows()[preset_id]
        assert row["label"] == arm.label
        assert row["status"] == "ok"
        assert row["engine"] == "llamacpp"
        assert row["arm"] == ("swift" if preset_id.startswith("swift-") else "gsq")
        assert row["ctx"] == _raw(preset_id)["context_size"] == _ADOPTED_CTX
        assert (row["vram_peak_mb"], row["vram_free_mb"]) == (arm.peak_mb, arm.free_mb)
        assert row["vram_free_mb"] >= _E2_FREE_MB
        assert row["memavail_before_mb"] - row["memavail_min_mb"] == arm.peak_delta_mb
        assert row["rss_8k_mib"] == arm.rss_8k_mib
        assert (row["effort"] or None) == arm.effort
        assert row["ple"] == _NGRAM_Q8.replace("$HOME", "~")
        assert _found_depths(row, _ADOPTED_CTX) == list(arm.needles)

    def test_mmap_factor_covers_measured_engram_drop(self, preset_id: str) -> None:
        arm = ARMS[preset_id]
        assert _raw(preset_id)["unit_vars"]["mmap_overhead_factor"] == _FACTOR
        required = _FACTOR * _RAMCHECK_MB + _MIN_FREE_MB
        assert required >= arm.peak_delta_mb + _MIN_FREE_MB
        assert required >= _PROMPT_CACHE_CAP_MB + arm.rss_8k_mib + _MIN_FREE_MB
        assert required < _idle_memavail_min_mb()

    def test_ramcheck_size_is_the_ple_aware_size(self, preset_id: str) -> None:
        from gpumod.preflight.ram_check import RAMCheck

        _, size = RAMCheck()._get_model_file_size_mb(_service(preset_id))
        if size is None:
            pytest.skip("model files not present on this machine")
        assert size == _RAMCHECK_MB

    def test_differs_from_ista_twin_only_in_weights_and_alias(self, preset_id: str) -> None:
        # Besides the weights, only the adopted block differs: ctx and the MTP n1 flags.
        twin = ARMS[preset_id].twin
        mine_tokens = _without(_raw_tokens(preset_id), "--alias")
        start = mine_tokens.index("--spec-type")
        del mine_tokens[start : start + len(_MTP_FLAGS)]
        assert mine_tokens == _without(_raw_tokens(twin), "--alias")
        skip = {"model_path", "extra_args", "context_size", "mtp_vram_included"}
        mine, theirs = _raw(preset_id)["unit_vars"], _raw(twin)["unit_vars"]
        assert {k: v for k, v in mine.items() if k not in skip} == {
            k: v for k, v in theirs.items() if k not in skip
        }
        assert mine["context_size"] == _adopted_rows()[preset_id]["ctx"]
        assert _raw(preset_id)["kv_cache_per_1k"] == _raw(twin)["kv_cache_per_1k"]


class TestSwiftArmSpecific:
    def test_effort_kwargs_only_where_declared(self) -> None:
        for preset_id, arm in ARMS.items():
            kwargs = _flag(_raw_tokens(preset_id), "--chat-template-kwargs")
            if arm.effort is None:
                assert kwargs is None, preset_id
            else:
                assert json.loads(kwargs or "{}") == {"reasoning_effort": arm.effort}

    def test_reasoning_effort_off_never_stands_alone(self) -> None:
        for path in _LLM_DIR.glob("swift-qwen4-35b-gsq-*.yaml"):
            tokens = shlex.split(yaml.safe_load(path.read_text())["unit_vars"]["extra_args"])
            kwargs = json.loads(_flag(tokens, "--chat-template-kwargs") or "{}")
            if kwargs.get("reasoning_effort") == "off":
                assert kwargs.get("enable_thinking") is False, path.name

    def test_control_arm_has_adopted_row_in_this_bench(self) -> None:
        # K must be runnable in the screen on the same block as S-x. Its needle result is
        # pinned as measured (0.1 missed), not required: K is never adoptable.
        row = _adopted_rows()[_K_ID]
        assert row["status"] == "ok"
        assert row["ctx"] == _ADOPTED_CTX >= _CTX_FLOOR
        assert row["vram_free_mb"] >= _E2_FREE_MB
        assert _found_depths(row, row["ctx"]) == [0.5, 0.9]

    @pytest.mark.parametrize("arm_id", _SWIFT_IDS)
    def test_challengers_pass_e2(self, arm_id: str) -> None:
        row = _adopted_rows()[arm_id]
        assert row["ctx"] >= _CTX_FLOOR
        assert row["vram_free_mb"] >= _E2_FREE_MB
        assert _found_depths(row, row["ctx"]) == [0.1, 0.5, 0.9]

    def test_k_copy_differs_from_ista_xhigh_only_in_id_port_ctx_vram_mtp(self) -> None:
        mine, theirs = _raw(_K_ID), _raw("qwen4-35b-gsq-iq3xxs-xhigh")
        differ = {k for k in mine.keys() | theirs.keys() if mine.get(k) != theirs.get(k)}
        assert differ <= {"id", "name", "port", "vram_mb", "context_size", "unit_vars"}
        assert mine["context_size"] == _ADOPTED_CTX
        assert mine["model_id"] == "ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF"

    def test_swift_model_id_is_the_swift_repo(self) -> None:
        for preset_id in _SWIFT_IDS:
            assert _raw(preset_id)["model_id"] == _SWIFT_REPO
            assert _SWIFT_REVISION in _file(preset_id).read_text()

    def test_hashes_md_pins_swift_revision_and_sha(self) -> None:
        text = _HASHES.read_text()
        assert _SWIFT_REVISION in text
        assert _SWIFT_SHA in text

    def test_prior_bench_presets_untouched(self) -> None:
        # gpumod-n34r must not modify pi, the pi twin or the three ISTA GSQ presets
        # (sha256 pinned 2026-12-11 at BASE e536031). Re-pinned once on purpose:
        # gpumod-no7z.2 (2026-12-12) moved pi to loopback behind llama-swap (dropped
        # unit_vars.host 0.0.0.0 + header note); the measured values are unchanged.
        # Re-pinned again with the -nb twin 2026-12-12 for gpumod-ubji: vram_mb 23400 -> 23330
        # from a peak re-measured on driver 580.196.07; args unchanged.
        pinned = {
            "qwen38-27b-pi-q4xl-mtp.yaml": (
                "10e32a3ef6ce7b26f6160b64898bd3bc4bd2395f89c719866522cb70fcedb33c"
            ),
            "qwen38-27b-pi-q4xl-mtp-nb.yaml": (
                "e57b16bfbb2914b28566078abc1b9375221d282ffb696150a683de2ca7ac934a"
            ),
            "qwen4-35b-gsq-iq3xxs.yaml": (
                "8d719fa05ab445257ebc3cc8bf57cefc50c0fae91a167e114d3b92830d77e36a"
            ),
            "qwen4-35b-gsq-iq3xxs-low.yaml": (
                "25b7aa711fff6e9ef44bf6db935a33c36de6ac73df37b5999a7ada6aaed0d84e"
            ),
            "qwen4-35b-gsq-iq3xxs-xhigh.yaml": (
                "d02213b8d626767680953109b903224d1f5e06956e0955ab916127dcddbf93a2"
            ),
        }
        for name, digest in pinned.items():
            path = _LLM_DIR / name
            assert hashlib.sha256(path.read_bytes()).hexdigest() == digest, name
