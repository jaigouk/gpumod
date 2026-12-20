"""Tests for the llamacpp template's build-tag resolution chain (gpumod-jvzz).

Resolution order (PLAN.md contract, extending gpumod-u4u0):

    unit_vars.llamacpp_bin          (absolute-path escape hatch, wins)
    -> unit_vars.llamacpp_bin_tag   (looked up in the per-host map
                                    settings['llamacpp_bin_map'])
    -> settings.llamacpp_bin / llamacpp_vulkan_bin
    -> 'llama-server' (PATH)

An unknown tag must fail the render LOUDLY naming the tag and the host map
file — a preset naming a build the host does not have must never silently
fall back to a different binary (gpumod-ako5 SIGILL class).
"""

from __future__ import annotations

import os
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import yaml

from gpumod.templates.engine import TemplateEngine

# ---------------------------------------------------------------------------
# Fixtures / helpers
# ---------------------------------------------------------------------------

TEMPLATE_NAME = "llamacpp.service.j2"


def make_context(settings: dict[str, Any], unit_vars: dict[str, Any]) -> dict[str, Any]:
    """Build the render context the engine/instllers assemble (minimal fields)."""
    service = SimpleNamespace(
        id="test-svc",
        name="Test Service",
        port=7107,
        compat=None,
        preflight_required=False,
    )
    return {
        "service": service,
        "settings": settings,
        "unit_vars": unit_vars,
        "extra_env": {},
    }


def render(engine: TemplateEngine, settings: dict[str, Any], unit_vars: dict[str, Any]) -> str:
    return engine.render(TEMPLATE_NAME, make_context(settings, unit_vars))


@pytest.fixture
def engine() -> TemplateEngine:
    return TemplateEngine()


@pytest.fixture
def example_maps() -> dict[str, dict[str, str]]:
    """The committed two-host example map (fixture file, NOT the live map)."""
    path = Path(__file__).resolve().parents[2] / "docs" / "examples" / "llamacpp-bins.example.yaml"
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    assert isinstance(raw, dict)
    hosts = raw["hosts"]
    assert isinstance(hosts, dict)
    return hosts


# ---------------------------------------------------------------------------
# Tag resolution
# ---------------------------------------------------------------------------


class TestTagResolution:
    def test_tag_resolves_via_host_map(self, engine: TemplateEngine) -> None:
        settings = {
            "llamacpp_bin_map": {"muse-1.1.1": "/opt/llama/1.1.1/llama-server"},
            "cuda_devices": "0",
        }
        unit_vars = {"llamacpp_bin_tag": "muse-1.1.1", "model_path": "/models/m.gguf"}
        rendered = render(engine, settings, unit_vars)
        assert "ExecStart=/opt/llama/1.1.1/llama-server " in rendered

    def test_unknown_tag_fails_loudly_naming_tag_and_map(self, engine: TemplateEngine) -> None:
        settings = {
            "llamacpp_bin_map": {"muse-1.1.1": "/opt/llama/1.1.1/llama-server"},
            "cuda_devices": "0",
        }
        unit_vars = {"llamacpp_bin_tag": "muse-9.9.9", "model_path": "/models/m.gguf"}
        with pytest.raises(Exception, match="muse-9.9.9") as excinfo:
            render(engine, settings, unit_vars)
        assert "llamacpp-bins.yaml" in str(excinfo.value)

    def test_missing_map_key_fails_loudly_naming_map_file(self, engine: TemplateEngine) -> None:
        """No host map at all (key absent): a tagged preset must not fall back."""
        settings = {"cuda_devices": "0"}
        unit_vars = {"llamacpp_bin_tag": "muse-1.1.1", "model_path": "/models/m.gguf"}
        with pytest.raises(Exception, match="muse-1.1.1") as excinfo:
            render(engine, settings, unit_vars)
        assert "llamacpp-bins.yaml" in str(excinfo.value)

    def test_escape_hatch_absolute_bin_wins_over_tag(self, engine: TemplateEngine) -> None:
        """unit_vars.llamacpp_bin stays the documented absolute-path escape hatch."""
        settings = {
            "llamacpp_bin_map": {"muse-1.1.1": "/opt/llama/1.1.1/llama-server"},
            "cuda_devices": "0",
        }
        unit_vars = {
            "llamacpp_bin": "/opt/explicit/llama-server",
            "llamacpp_bin_tag": "muse-1.1.1",
            "model_path": "/models/m.gguf",
        }
        rendered = render(engine, settings, unit_vars)
        assert "ExecStart=/opt/explicit/llama-server " in rendered
        assert "/opt/llama/1.1.1/llama-server" not in rendered

    def test_no_tag_no_bin_falls_back_to_settings_then_path(self, engine: TemplateEngine) -> None:
        settings = {"llamacpp_bin": "/opt/settings-bin/llama-server", "cuda_devices": "0"}
        unit_vars = {"model_path": "/models/m.gguf"}
        rendered = render(engine, settings, unit_vars)
        assert "ExecStart=/opt/settings-bin/llama-server " in rendered

    def test_path_fallback_when_nothing_set(self, engine: TemplateEngine) -> None:
        settings = {"cuda_devices": "0"}
        unit_vars = {"model_path": "/models/m.gguf"}
        rendered = render(engine, settings, unit_vars)
        assert "ExecStart=llama-server " in rendered


# ---------------------------------------------------------------------------
# Both hosts' committed example maps resolve every tag
# ---------------------------------------------------------------------------


class TestExampleMaps:
    def test_example_file_declares_both_hosts(
        self, example_maps: dict[str, dict[str, str]]
    ) -> None:
        assert set(example_maps) == {"benchmark-host", "egpu-host"}

    @pytest.mark.parametrize(
        "tag",
        [
            "muse-1.1.1",
            "muse-1.1.1-native",
            "v1.1.0",
            "v1.2.0",
            "reasoning-5839ba3",
            "latest",
        ],
    )
    def test_every_documented_tag_resolves_on_both_hosts(
        self,
        engine: TemplateEngine,
        example_maps: dict[str, dict[str, str]],
        tag: str,
        tmp_path: Path,
    ) -> None:
        """Each host's example map must resolve every documented tag."""
        fake_bin = tmp_path / "llama-server-stand-in"
        fake_bin.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
        fake_bin.chmod(0o755)
        for tag_map in example_maps.values():
            assert tag in tag_map, f"tag {tag!r} missing from a host's example map"
            # Expand ~ like load_llamacpp_bin_map does before rendering.
            expanded = {t: os.path.expandvars(os.path.expanduser(p)) for t, p in tag_map.items()}
            expanded[tag] = str(fake_bin)  # template only needs a renderable path
            settings = {"llamacpp_bin_map": expanded, "cuda_devices": "0"}
            unit_vars = {"llamacpp_bin_tag": tag, "model_path": "/models/m.gguf"}
            rendered = render(engine, settings, unit_vars)
            assert f"ExecStart={fake_bin} " in rendered


# ---------------------------------------------------------------------------
# Engine render path (render_service_unit): tag-only presets must render on
# hosts with NO llama-server on PATH (QA MAJOR-1 / gate F1)
# ---------------------------------------------------------------------------


class TestTagOnlyRenderWithoutPathBinary:
    """The engine must NOT absolutize its bare 'llama-server' PATH fallback for a
    tag-only preset: absolutize_binary raises BinaryResolutionError on a host
    without a PATH binary — before the template's tag branch is ever reached.
    """

    @pytest.fixture(autouse=True)
    def _no_path_binary(self, monkeypatch: Any) -> None:
        """Host with no llama-server resolvable on PATH (and no env fallback)."""
        import shutil

        monkeypatch.setattr(shutil, "which", lambda name: None)

    def _render(
        self, engine: TemplateEngine, settings: dict[str, Any], unit_vars: dict[str, Any]
    ) -> str:
        service = SimpleNamespace(
            id="tag-svc",
            name="Tag Svc",
            port=7107,
            driver="llamacpp",
            compat=None,
            preflight_required=False,
        )
        return engine.render_service_unit(service, settings, unit_vars=unit_vars)

    def test_tag_only_preset_renders_via_host_map(self, engine: TemplateEngine) -> None:
        settings = {
            "llamacpp_bin_map": {"muse-1.1.1": "/opt/host-map/llama-server"},
            "llamacpp_bin_map_path": "~/.config/gpumod/llamacpp-bins.yaml",
            # deliberately NO llamacpp_bin: no env/DB/PATH fallback on this host
        }
        unit_vars = {"llamacpp_bin_tag": "muse-1.1.1", "model_path": "/m/gguf"}
        rendered = self._render(engine, settings, unit_vars)
        assert "ExecStart=/opt/host-map/llama-server " in rendered

    def test_tag_branch_owns_value_over_resolved_settings_bin(
        self, engine: TemplateEngine
    ) -> None:
        """Even when the host HAS a settings.llamacpp_bin fallback, a tagged
        preset's binary comes from the map, not the generic fallback."""
        settings = {
            "llamacpp_bin_map": {"muse-1.1.1": "/opt/host-map/llama-server"},
            "llamacpp_bin_map_path": "~/.config/gpumod/llamacpp-bins.yaml",
            "llamacpp_bin": "/opt/settings-bin/llama-server",
        }
        unit_vars = {"llamacpp_bin_tag": "muse-1.1.1", "model_path": "/m/gguf"}
        rendered = self._render(engine, settings, unit_vars)
        assert "ExecStart=/opt/host-map/llama-server " in rendered
        assert "/opt/settings-bin/llama-server" not in rendered


# ---------------------------------------------------------------------------
# Guard: no committed preset pins a host-specific absolute binary path
# ---------------------------------------------------------------------------


class TestPresetGuard:
    """No preset may pin an absolute llamacpp_bin (gpumod-jvzz).

    Presets are repo-shared; binaries are per-host. A preset names its build
    by tag (``unit_vars.llamacpp_bin_tag``) and each host resolves the tag via
    its own map. ``unit_vars.llamacpp_bin`` stays the documented absolute-path
    escape hatch — the allowlist below is for preset ids that demonstrably
    need it, and starts EMPTY.
    """

    ESCAPE_HATCH_ALLOWLIST: frozenset[str] = frozenset()

    def test_no_preset_pins_absolute_llamacpp_bin(self) -> None:
        presets_root = Path(__file__).resolve().parents[2] / "presets"
        offenders: list[str] = []
        for path in sorted(presets_root.rglob("*.yaml")):
            text = path.read_text(encoding="utf-8")
            for line in text.splitlines():
                stripped = line.strip()
                if not stripped.startswith("llamacpp_bin:"):
                    continue
                value = stripped[len("llamacpp_bin:") :].strip()
                pinned_absolute = value.startswith(("$HOME", "~", "/"))
                if pinned_absolute and path.stem not in self.ESCAPE_HATCH_ALLOWLIST:
                    offenders.append(f"{path}: {stripped}")
        assert offenders == []
