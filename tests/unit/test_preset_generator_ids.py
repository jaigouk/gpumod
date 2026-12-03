"""gpumod-hs69.23: generated preset ids must always pass validate_service_id.

`gpumod discover` refuses ids that fail the shared rule (gpumod-hs69.22), so
PresetGenerator must cap ids at 64 characters: truncate cleanly (no trailing
'-' or '.') and add a short deterministic hash suffix so two long repo names
that share a prefix do not collide.
"""

from __future__ import annotations

import re

import pytest
import yaml

from gpumod.discovery.gguf_metadata import GGUFFile
from gpumod.discovery.preset_generator import PresetGenerator, PresetRequest
from gpumod.discovery.system_info import SystemInfo
from gpumod.validation import validate_service_id

_GGUF = GGUFFile(
    filename="model-Q4_K_M.gguf",
    size_bytes=5_000_000_000,
    quant_type="Q4_K_M",
    estimated_vram_mb=6000,
    is_split=False,
    split_parts=1,
)

_LONG_A = "Extremely-Long-Experimental-Model-Name-" + "A" * 61  # 100 chars
_LONG_B = "Extremely-Long-Experimental-Model-Name-" + "A" * 60 + "B"  # same 99-char prefix


def _derive(repo_name: str) -> str:
    return PresetGenerator()._derive_service_id(f"someorg/{repo_name}-GGUF", _GGUF)


class TestDerivedServiceIdLength:
    def test_fixture_is_100_chars(self) -> None:
        assert len(_LONG_A) == 100

    def test_long_name_capped_and_valid(self) -> None:
        service_id = _derive(_LONG_A)
        assert len(service_id) <= 64
        assert validate_service_id(service_id) == service_id

    def test_truncation_keeps_prefix_and_adds_hash(self) -> None:
        service_id = _derive(_LONG_A)
        assert service_id.startswith("extremely-long-experimental-model-name-")
        assert re.fullmatch(r".+-[0-9a-f]{8}", service_id)

    def test_deterministic(self) -> None:
        assert _derive(_LONG_A) == _derive(_LONG_A)

    def test_shared_long_prefix_does_not_collide(self) -> None:
        assert _derive(_LONG_A) != _derive(_LONG_B)

    @pytest.mark.parametrize(
        "repo_name",
        [
            # A hyphen lands right at the cut point; it must not become trailing.
            "x" * 54 + "-" + "y" * 45,
            "a-" * 50,
            "Model_" * 20,
        ],
    )
    def test_no_trailing_separator(self, repo_name: str) -> None:
        service_id = _derive(repo_name)
        assert len(service_id) <= 64
        assert not service_id.endswith(("-", "."))
        assert "--" not in service_id
        validate_service_id(service_id)

    @pytest.mark.parametrize(
        ("repo_name", "expected"),
        [
            ("Qwen3-Coder-30B", "qwen3-coder-30b"),
            ("x" * 64, "x" * 64),  # exactly at the limit: unchanged, no hash
        ],
    )
    def test_short_ids_unchanged(self, repo_name: str, expected: str) -> None:
        assert _derive(repo_name) == expected

    def test_generate_end_to_end_yields_valid_id(self) -> None:
        system = SystemInfo(
            gpu_total_mb=24576,
            gpu_used_mb=0,
            gpu_available_mb=24576,
            gpu_name="test GPU",
            ram_total_mb=65536,
            ram_available_mb=60000,
            swap_available_mb=8192,
            current_mode=None,
            running_services=(),
        )
        request = PresetRequest(
            repo_id=f"someorg/{_LONG_A}-GGUF", gguf_file=_GGUF, system_info=system
        )
        parsed = yaml.safe_load(PresetGenerator().generate(request))
        assert validate_service_id(parsed["id"]) == parsed["id"]
