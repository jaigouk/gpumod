"""Shared name-safety rules for service ids and systemd unit names (gpumod-hs69.16).

Both allow non-leading dots (preset ids like ``laguna-s-2.1-q2kxl``) but reject
a leading or trailing dot, ``..``, path separators, whitespace/control
characters and shell metacharacters, so a name is always safe as a filename,
a URI segment and a single shell/systemctl argument.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from gpumod.templates.presets import PresetLoader
from gpumod.validation import safe_unit_stem, validate_service_id, validate_unit_name

_PRESETS_DIR = Path(__file__).resolve().parents[2] / "presets"

# Rejected by BOTH validators.
_COMMON_UNSAFE = [
    "",
    ".",
    "..",
    ".hidden",
    "trailing.",
    "a..b",
    "../evil",
    "a/b",
    "/abs",
    "a\\b",
    "a b",
    "a\nb",
    "trailing-newline\n",
    "a\r",
    "a\x00b",
    "a;b",
    "$HOME",
    "$(whoami)",
    "`whoami`",
    "a*b",
    'a"b',
    "a'b",
    "{{7*7}}",
]


class TestValidateServiceId:
    @pytest.mark.parametrize(
        "value",
        ["vllm-chat-01", "laguna-s-2.1-q2kxl", "laguna-xs-2.1-q4km", "a.b", "a", "a" * 64],
    )
    def test_accepts(self, value: str) -> None:
        assert validate_service_id(value) == value

    @pytest.mark.parametrize("value", [*_COMMON_UNSAFE, "-leading-dash", "_lead", "a" * 65])
    def test_rejects(self, value: str) -> None:
        with pytest.raises(ValueError, match="Invalid service_id"):
            validate_service_id(value)

    def test_every_shipped_preset_id_is_valid(self) -> None:
        # Guard: MCP tools validate ids, so every preset must be reachable.
        for preset in PresetLoader().load_directory(_PRESETS_DIR):
            validate_service_id(preset.id)


class TestValidateUnitName:
    @pytest.mark.parametrize(
        "value", ["gpumod-svc_1", "laguna-s-2.1-q2kxl", "model-v1.0.2", "gpumod-laguna-s-2.1"]
    )
    def test_accepts(self, value: str) -> None:
        assert validate_unit_name(value) == value

    @pytest.mark.parametrize("value", _COMMON_UNSAFE)
    def test_rejects(self, value: str) -> None:
        with pytest.raises(ValueError, match="Unsafe unit name"):
            validate_unit_name(value)


class TestSafeUnitStem:
    @pytest.mark.parametrize(
        ("unit_name", "stem"),
        [
            ("laguna-s-2.1-q2kxl.service", "laguna-s-2.1-q2kxl"),
            ("gpumod-svc-1", "gpumod-svc-1"),
        ],
    )
    def test_strips_service_suffix_and_validates(self, unit_name: str, stem: str) -> None:
        assert safe_unit_stem(unit_name) == stem

    @pytest.mark.parametrize("unit_name", [".service", "trailing..service", "../evil.service"])
    def test_rejects_unsafe_stem(self, unit_name: str) -> None:
        with pytest.raises(ValueError, match="Unsafe unit name"):
            safe_unit_stem(unit_name)

    def test_every_shipped_preset_unit_name_is_safe(self) -> None:
        loader = PresetLoader()
        for preset in loader.load_directory(_PRESETS_DIR):
            unit_name = loader.to_service(preset).unit_name
            assert unit_name is not None
            safe_unit_stem(unit_name)


class TestPresetConfigIdValidated:
    """gpumod-hs69.24 item 1: PresetConfig.id is validated at load, so an unsafe
    id can never be rendered into ExecStartPre ``--service-id`` or a unit name.
    """

    @pytest.mark.parametrize("bad_id", ["-Mfoo", "../evil", "a b", "a;b", "x" * 65, "a..b"])
    def test_unsafe_id_rejected(self, bad_id: str) -> None:
        from pydantic import ValidationError

        from gpumod.models import PresetConfig

        with pytest.raises(ValidationError, match="Invalid service_id"):
            PresetConfig(id=bad_id, name="n", driver="llamacpp", vram_mb=1)

    def test_dotted_id_accepted(self) -> None:
        from gpumod.models import PresetConfig

        preset = PresetConfig(id="laguna-s-2.1-q2kxl", name="n", driver="llamacpp", vram_mb=1)
        assert preset.id == "laguna-s-2.1-q2kxl"

    def test_load_directory_skips_unsafe_preset(self, tmp_path: Path) -> None:
        (tmp_path / "ok.yaml").write_text("id: ok-1\nname: ok\ndriver: llamacpp\nvram_mb: 1\n")
        (tmp_path / "bad.yaml").write_text(
            "id: '-Mfoo'\nname: bad\ndriver: llamacpp\nvram_mb: 1\n"
        )
        ids = [p.id for p in PresetLoader().load_directory(tmp_path)]
        assert ids == ["ok-1"]


class TestUnitNameHardening:
    """gpumod-hs69.24 item 2: alphanumeric first char (a leading '-' is parsed
    as a systemctl option) and a stem bound of 245 (255 incl. ".service").
    """

    @pytest.mark.parametrize("value", ["-Mfoo", "--help", "_lead", "x" * 246])
    def test_rejects(self, value: str) -> None:
        with pytest.raises(ValueError, match="Unsafe unit name"):
            validate_unit_name(value)

    def test_accepts_max_length(self) -> None:
        assert validate_unit_name("x" * 245) == "x" * 245


class TestSafeUnitStemOtherUnitTypes:
    """hs69.24 review MINOR-1: a stem ending in another unit type's suffix would
    write "<x>.target.service" while drivers act on the real "<x>.target".
    """

    @pytest.mark.parametrize(
        "suffix",
        [
            ".target",
            ".socket",
            ".timer",
            ".mount",
            ".path",
            ".slice",
            ".scope",
            ".device",
            ".swap",
            ".automount",
        ],
    )
    @pytest.mark.parametrize("with_service", [False, True])
    def test_rejected(self, suffix: str, with_service: bool) -> None:
        name = f"default{suffix}" + (".service" if with_service else "")
        with pytest.raises(ValueError, match="Unsafe unit name"):
            safe_unit_stem(name)

    @pytest.mark.parametrize("name", ["model-v1.0.2.service", "pathfinder-7b", "x.targets"])
    def test_similar_names_still_accepted(self, name: str) -> None:
        safe_unit_stem(name)


class TestReservedMcpNames:
    """gpumod-hs69.26 review: the MCP unit's names are reserved, so no preset
    can claim ``gpumod-mcp.service`` or the ``mcp-server`` marker id.
    """

    @pytest.mark.parametrize("unit_name", ["gpumod-mcp", "gpumod-mcp.service"])
    def test_gpumod_mcp_unit_reserved(self, unit_name: str) -> None:
        with pytest.raises(ValueError, match="reserved"):
            safe_unit_stem(unit_name)

    def test_mcp_server_service_id_reserved(self) -> None:
        with pytest.raises(ValueError, match="reserved"):
            validate_service_id("mcp-server")

    def test_preset_cannot_use_reserved_id(self) -> None:
        from pydantic import ValidationError

        from gpumod.models import PresetConfig

        with pytest.raises(ValidationError, match="reserved"):
            PresetConfig(id="mcp-server", name="n", driver="llamacpp", vram_mb=1)

    def test_default_unit_name_for_id_mcp_rejected(self) -> None:
        # `gpumod template install` defaults to gpumod-<id> when unit_name is unset.
        from gpumod.cli_template import _get_unit_name
        from gpumod.models import DriverType, Service

        svc = Service(id="mcp", name="n", driver=DriverType.LLAMACPP, vram_mb=1)
        with pytest.raises(ValueError, match="reserved"):
            _get_unit_name(svc)


class TestReservedSlotWatchdogNames:
    """gpumod-ht3l: the slot watchdog's names are reserved like the MCP server's,
    and the error names the owner of the reserved name.
    """

    @pytest.mark.parametrize("unit_name", ["gpumod-slot-watchdog", "gpumod-slot-watchdog.service"])
    def test_slot_watchdog_unit_reserved(self, unit_name: str) -> None:
        with pytest.raises(ValueError, match="reserved for gpumod's slot watchdog"):
            safe_unit_stem(unit_name)

    def test_slot_watchdog_service_id_reserved(self) -> None:
        with pytest.raises(ValueError, match="reserved for gpumod's slot watchdog"):
            validate_service_id("slot-watchdog")

    def test_preset_cannot_use_slot_watchdog_id(self) -> None:
        from pydantic import ValidationError

        from gpumod.models import PresetConfig

        with pytest.raises(ValidationError, match="reserved"):
            PresetConfig(id="slot-watchdog", name="n", driver="llamacpp", vram_mb=1)

    def test_default_unit_name_for_id_slot_watchdog_rejected(self) -> None:
        from gpumod.cli_template import _get_unit_name
        from gpumod.models import DriverType, Service

        svc = Service(id="slot-watchdog", name="n", driver=DriverType.LLAMACPP, vram_mb=1)
        with pytest.raises(ValueError, match="reserved"):
            _get_unit_name(svc)

    def test_mcp_error_still_names_mcp_owner(self) -> None:
        with pytest.raises(ValueError, match="reserved for gpumod's MCP server unit"):
            validate_service_id("mcp-server")


class TestReservedLlamaSwapNames:
    """gpumod-no7z.1: the llama-swap router unit's names are reserved like the
    slot watchdog's, and the error names the owner.
    """

    @pytest.mark.parametrize("unit_name", ["gpumod-llama-swap", "gpumod-llama-swap.service"])
    def test_llama_swap_names_reserved(self, unit_name: str) -> None:
        with pytest.raises(ValueError, match="reserved for gpumod's llama-swap router unit"):
            safe_unit_stem(unit_name)
        with pytest.raises(ValueError, match="reserved for gpumod's llama-swap router unit"):
            validate_service_id("llama-swap")

    def test_preset_cannot_use_llama_swap_id(self) -> None:
        from pydantic import ValidationError

        from gpumod.models import PresetConfig

        with pytest.raises(ValidationError, match="reserved"):
            PresetConfig(id="llama-swap", name="n", driver="llamacpp", vram_mb=1)

    def test_default_unit_name_for_id_llama_swap_rejected(self) -> None:
        from gpumod.cli_template import _get_unit_name
        from gpumod.models import DriverType, Service

        svc = Service(id="llama-swap", name="n", driver=DriverType.LLAMACPP, vram_mb=1)
        with pytest.raises(ValueError, match="reserved"):
            _get_unit_name(svc)
