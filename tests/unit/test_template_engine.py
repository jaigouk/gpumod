"""Tests for the gpumod template engine and Jinja2 systemd unit templates."""

from __future__ import annotations

import re
import shutil
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest
from jinja2 import TemplateNotFound, UndefinedError
from jinja2.exceptions import SecurityError

from gpumod.models import DriverType, Service

# ── Helper fixtures ─────────────────────────────────────────────────────


@pytest.fixture
def vllm_service() -> Service:
    """A vLLM service for testing."""
    return Service(
        id="vllm-chat",
        name="vLLM Chat Service",
        driver=DriverType.VLLM,
        port=8000,
        vram_mb=8000,
        model_id="mistralai/Devstral-Small-2505",
    )


@pytest.fixture
def llamacpp_service() -> Service:
    """A llama.cpp service for testing."""
    return Service(
        id="llama-code",
        name="llama.cpp Code",
        driver=DriverType.LLAMACPP,
        port=8080,
        vram_mb=6000,
    )


@pytest.fixture
def fastapi_service() -> Service:
    """A FastAPI service for testing."""
    return Service(
        id="proxy-api",
        name="FastAPI Proxy",
        driver=DriverType.FASTAPI,
        port=9000,
        vram_mb=0,
    )


@pytest.fixture
def default_settings() -> dict[str, str]:
    """Default settings dict for rendering."""
    return {
        "user": "gpumod",
        "cuda_devices": "0",
        "hf_home": "/data/.cache/huggingface",
        # k3s-setup-4zva: renders must be host-independent, so every binary the
        # templates exec is pinned here to a fake absolute path. Renders that
        # exercise resolution-from-PATH build their own settings dict.
        "vllm_bin": "/opt/test-env/bin/vllm",
        "llamacpp_bin": "/opt/test-env/bin/llama-server",
        "gpumod_bin": "/opt/test-env/bin/gpumod",
    }


# ── TemplateEngine initialization ───────────────────────────────────────


class TestTemplateEngineInit:
    def test_creates_sandboxed_environment(self) -> None:
        from gpumod.templates.engine import TemplateEngine

        engine = TemplateEngine()
        # Should use SandboxedEnvironment internally
        assert engine is not None

    def test_strict_undefined(self) -> None:
        from gpumod.templates.engine import TemplateEngine

        engine = TemplateEngine()
        # Rendering a template with missing required variables should raise
        with pytest.raises(UndefinedError):
            engine.render_string("{{ missing_var }}", {})


# ── available_templates ─────────────────────────────────────────────────


class TestAvailableTemplates:
    def test_lists_builtin_templates(self) -> None:
        from gpumod.templates.engine import TemplateEngine

        engine = TemplateEngine()
        templates = engine.available_templates()
        assert "vllm.service.j2" in templates
        assert "llamacpp.service.j2" in templates
        assert "fastapi.service.j2" in templates
        assert "whisper.service.j2" in templates


# ── render_service_unit for vllm ────────────────────────────────────────


class TestRenderVllmUnit:
    def test_contains_unit_section(
        self, vllm_service: Service, default_settings: dict[str, str]
    ) -> None:
        from gpumod.templates.engine import TemplateEngine

        engine = TemplateEngine()
        result = engine.render_service_unit(vllm_service, default_settings)
        assert "[Unit]" in result
        assert "Description=vLLM Chat Service" in result

    def test_contains_service_section(
        self, vllm_service: Service, default_settings: dict[str, str]
    ) -> None:
        from gpumod.templates.engine import TemplateEngine

        engine = TemplateEngine()
        result = engine.render_service_unit(vllm_service, default_settings)
        assert "[Service]" in result
        assert "Type=simple" in result

    def test_contains_exec_start(
        self, vllm_service: Service, default_settings: dict[str, str]
    ) -> None:
        from gpumod.templates.engine import TemplateEngine

        engine = TemplateEngine()
        result = engine.render_service_unit(vllm_service, default_settings)
        assert "ExecStart=" in result
        assert "vllm" in result.lower() or "serve" in result
        assert "mistralai/Devstral-Small-2505" in result
        assert "--port 8000" in result

    def test_contains_install_section(
        self, vllm_service: Service, default_settings: dict[str, str]
    ) -> None:
        from gpumod.templates.engine import TemplateEngine

        engine = TemplateEngine()
        result = engine.render_service_unit(vllm_service, default_settings)
        assert "[Install]" in result
        assert "WantedBy=default.target" in result

    def test_no_user_directive_in_user_units(
        self, vllm_service: Service, default_settings: dict[str, str]
    ) -> None:
        """User-level systemd units must not contain User= directive."""
        from gpumod.templates.engine import TemplateEngine

        engine = TemplateEngine()
        result = engine.render_service_unit(vllm_service, default_settings)
        assert "User=" not in result

    def test_cuda_visible_devices(
        self, vllm_service: Service, default_settings: dict[str, str]
    ) -> None:
        from gpumod.templates.engine import TemplateEngine

        engine = TemplateEngine()
        result = engine.render_service_unit(vllm_service, default_settings)
        assert "CUDA_VISIBLE_DEVICES=0" in result

    def test_unit_vars_override(
        self, vllm_service: Service, default_settings: dict[str, str]
    ) -> None:
        from gpumod.templates.engine import TemplateEngine

        engine = TemplateEngine()
        unit_vars: dict[str, Any] = {
            "gpu_mem_util": 0.85,
            "max_model_len": 8192,
        }
        result = engine.render_service_unit(vllm_service, default_settings, unit_vars=unit_vars)
        assert "0.85" in result
        assert "8192" in result

    def test_unit_vars_vllm_bin_overrides_settings(
        self, vllm_service: Service, default_settings: dict[str, str]
    ) -> None:
        """unit_vars.vllm_bin takes precedence over settings.vllm_bin (per-service venv isolation).

        See gpumod-pv4: a service may need to run vllm from a dedicated venv
        (e.g. ~/.venvs/vllm/bin/vllm) when the global Python env has
        conflicting transitive dependencies.
        """
        from gpumod.templates.engine import TemplateEngine

        engine = TemplateEngine()
        settings = {**default_settings, "vllm_bin": "/usr/local/bin/vllm"}
        unit_vars: dict[str, Any] = {"vllm_bin": "/home/operator/.venvs/vllm/bin/vllm"}
        result = engine.render_service_unit(vllm_service, settings, unit_vars=unit_vars)
        assert "ExecStart=/home/operator/.venvs/vllm/bin/vllm" in result
        assert "ExecStart=/usr/local/bin/vllm" not in result

    def test_falls_back_to_settings_vllm_bin_when_unit_vars_absent(
        self, vllm_service: Service, default_settings: dict[str, str]
    ) -> None:
        """When no per-service override, fall back to the global settings.vllm_bin."""
        from gpumod.templates.engine import TemplateEngine

        engine = TemplateEngine()
        settings = {**default_settings, "vllm_bin": "/usr/local/bin/vllm"}
        result = engine.render_service_unit(vllm_service, settings)
        assert "ExecStart=/usr/local/bin/vllm" in result

    def test_unset_bin_resolved_via_which(
        self, vllm_service: Service, default_settings: dict[str, str]
    ) -> None:
        """No unit_vars + no settings.vllm_bin → the engine resolves the default
        name through shutil.which so the unit gets an absolute path (k3s-setup-4zva).
        """
        from gpumod.templates.engine import TemplateEngine

        engine = TemplateEngine()
        bins_only = {k: v for k, v in default_settings.items() if not k.endswith("_bin")}
        with patch("shutil.which", return_value="/opt/from-path/vllm"):
            result = engine.render_service_unit(vllm_service, bins_only)
        assert "ExecStart=/opt/from-path/vllm serve" in result

    def test_extra_env_variables(
        self, vllm_service: Service, default_settings: dict[str, str]
    ) -> None:
        from gpumod.templates.engine import TemplateEngine

        engine = TemplateEngine()
        extra_env = {"NCCL_P2P_DISABLE": "1", "MY_VAR": "hello"}
        result = engine.render_service_unit(vllm_service, default_settings, extra_env=extra_env)
        assert 'Environment="NCCL_P2P_DISABLE=1"' in result
        assert 'Environment="MY_VAR=hello"' in result

    def test_hf_home_variable(
        self, vllm_service: Service, default_settings: dict[str, str]
    ) -> None:
        from gpumod.templates.engine import TemplateEngine

        engine = TemplateEngine()
        result = engine.render_service_unit(vllm_service, default_settings)
        assert "HF_HOME=/data/.cache/huggingface" in result

    def test_preflight_required_emits_exec_start_pre(
        self, default_settings: dict[str, str]
    ) -> None:
        """When service.preflight_required=True, render ExecStartPre."""
        from gpumod.models import DriverType, Service
        from gpumod.templates.engine import TemplateEngine

        service = Service(
            id="vllm-chat",
            name="vLLM Chat Service",
            driver=DriverType.VLLM,
            port=8000,
            vram_mb=8000,
            model_id="mistralai/Devstral-Small-2505",
            preflight_required=True,
        )
        settings = {**default_settings, "gpumod_bin": "/usr/local/bin/gpumod"}
        result = TemplateEngine().render_service_unit(service, settings)
        assert "ExecStartPre=/usr/local/bin/gpumod preflight all --service-id vllm-chat" in result

    def test_preflight_required_false_omits_exec_start_pre(
        self, vllm_service: Service, default_settings: dict[str, str]
    ) -> None:
        """Default preflight_required=False → no ExecStartPre line."""
        from gpumod.templates.engine import TemplateEngine

        result = TemplateEngine().render_service_unit(vllm_service, default_settings)
        assert "ExecStartPre" not in result

    def test_dtype_rendered(self, vllm_service: Service, default_settings: dict[str, str]) -> None:
        from gpumod.templates.engine import TemplateEngine

        engine = TemplateEngine()
        unit_vars: dict[str, Any] = {"dtype": "float16"}
        result = engine.render_service_unit(vllm_service, default_settings, unit_vars=unit_vars)
        assert "--dtype float16" in result

    def test_enforce_eager(self, vllm_service: Service, default_settings: dict[str, str]) -> None:
        from gpumod.templates.engine import TemplateEngine

        engine = TemplateEngine()
        unit_vars: dict[str, Any] = {"enforce_eager": True}
        result = engine.render_service_unit(vllm_service, default_settings, unit_vars=unit_vars)
        assert "--enforce-eager" in result

    def test_enforce_eager_false_omitted(
        self, vllm_service: Service, default_settings: dict[str, str]
    ) -> None:
        from gpumod.templates.engine import TemplateEngine

        engine = TemplateEngine()
        result = engine.render_service_unit(vllm_service, default_settings)
        assert "--enforce-eager" not in result

    def test_runner_pooling_maps_to_embed(
        self, vllm_service: Service, default_settings: dict[str, str]
    ) -> None:
        """runner='pooling' should map to --task embed for vllm."""
        from gpumod.templates.engine import TemplateEngine

        engine = TemplateEngine()
        unit_vars: dict[str, Any] = {"runner": "pooling"}
        result = engine.render_service_unit(vllm_service, default_settings, unit_vars=unit_vars)
        assert "--task embed" in result
        assert "--task pooling" not in result

    def test_runner_generate(
        self, vllm_service: Service, default_settings: dict[str, str]
    ) -> None:
        from gpumod.templates.engine import TemplateEngine

        engine = TemplateEngine()
        unit_vars: dict[str, Any] = {"runner": "generate"}
        result = engine.render_service_unit(vllm_service, default_settings, unit_vars=unit_vars)
        assert "--task generate" in result

    def test_hf_overrides(self, vllm_service: Service, default_settings: dict[str, str]) -> None:
        from gpumod.templates.engine import TemplateEngine

        engine = TemplateEngine()
        overrides = '{"architectures": ["CustomArch"]}'
        unit_vars: dict[str, Any] = {"hf_overrides": overrides}
        result = engine.render_service_unit(vllm_service, default_settings, unit_vars=unit_vars)
        assert f"--hf-overrides '{overrides}'" in result

    def test_sleep_mode_flags(
        self, vllm_service: Service, default_settings: dict[str, str]
    ) -> None:
        from gpumod.templates.engine import TemplateEngine

        engine = TemplateEngine()
        unit_vars: dict[str, Any] = {"enable_sleep_mode": True, "sleep_level": 2}
        result = engine.render_service_unit(vllm_service, default_settings, unit_vars=unit_vars)
        assert "--enable-sleep-mode" in result
        assert "--sleep-level 2" in result

    def test_trust_remote_code(
        self, vllm_service: Service, default_settings: dict[str, str]
    ) -> None:
        from gpumod.templates.engine import TemplateEngine

        engine = TemplateEngine()
        unit_vars: dict[str, Any] = {"trust_remote_code": True}
        result = engine.render_service_unit(vllm_service, default_settings, unit_vars=unit_vars)
        assert "--trust-remote-code" in result

    def test_max_num_seqs(self, vllm_service: Service, default_settings: dict[str, str]) -> None:
        from gpumod.templates.engine import TemplateEngine

        engine = TemplateEngine()
        unit_vars: dict[str, Any] = {"max_num_seqs": 8}
        result = engine.render_service_unit(vllm_service, default_settings, unit_vars=unit_vars)
        assert "--max-num-seqs 8" in result

    def test_extra_args(self, vllm_service: Service, default_settings: dict[str, str]) -> None:
        from gpumod.templates.engine import TemplateEngine

        engine = TemplateEngine()
        unit_vars: dict[str, Any] = {"extra_args": "--quantization awq"}
        result = engine.render_service_unit(vllm_service, default_settings, unit_vars=unit_vars)
        assert "--quantization awq" in result

    def test_full_reranker_preset(
        self, vllm_service: Service, default_settings: dict[str, str]
    ) -> None:
        """Full reranker-like preset renders all flags correctly."""
        from gpumod.templates.engine import TemplateEngine

        engine = TemplateEngine()
        unit_vars: dict[str, Any] = {
            "gpu_mem_util": 0.25,
            "max_model_len": 512,
            "max_num_seqs": 8,
            "dtype": "float16",
            "enforce_eager": True,
            "runner": "pooling",
            "hf_overrides": '{"architectures": ["Qwen3VLForSequenceClassification"]}',
            "enable_sleep_mode": True,
            "sleep_level": 2,
        }
        result = engine.render_service_unit(vllm_service, default_settings, unit_vars=unit_vars)
        assert "--gpu-memory-utilization 0.25" in result
        assert "--max-model-len 512" in result
        assert "--max-num-seqs 8" in result
        assert "--dtype float16" in result
        assert "--enforce-eager" in result
        assert "--task embed" in result  # pooling -> embed
        assert "--hf-overrides" in result
        assert "--enable-sleep-mode" in result
        assert "--sleep-level 2" in result

    def test_kill_mode_control_group(
        self, vllm_service: Service, default_settings: dict[str, str]
    ) -> None:
        """vLLM spawns child processes (EngineCore, workers); KillMode must kill them all."""
        from gpumod.templates.engine import TemplateEngine

        engine = TemplateEngine()
        result = engine.render_service_unit(vllm_service, default_settings)
        assert "KillMode=control-group" in result

    def test_timeout_stop_sec(
        self, vllm_service: Service, default_settings: dict[str, str]
    ) -> None:
        """vLLM needs time to gracefully unload model before SIGKILL."""
        from gpumod.templates.engine import TemplateEngine

        engine = TemplateEngine()
        result = engine.render_service_unit(vllm_service, default_settings)
        assert "TimeoutStopSec=" in result


# ── Crash-loop safeguard (gpumod-jb1) ─────────────────────────────────


class TestStartLimitSafeguard:
    """All service templates must include StartLimitBurst/StartLimitIntervalSec
    to prevent infinite restart loops when a service fails to start (gpumod-jb1).

    These directives belong in [Unit] for systemd >= 230.
    """

    def test_vllm_has_start_limit_burst(
        self, vllm_service: Service, default_settings: dict[str, str]
    ) -> None:
        from gpumod.templates.engine import TemplateEngine

        engine = TemplateEngine()
        result = engine.render_service_unit(vllm_service, default_settings)
        assert "StartLimitBurst=" in result

    def test_vllm_has_start_limit_interval(
        self, vllm_service: Service, default_settings: dict[str, str]
    ) -> None:
        from gpumod.templates.engine import TemplateEngine

        engine = TemplateEngine()
        result = engine.render_service_unit(vllm_service, default_settings)
        assert "StartLimitIntervalSec=" in result

    def test_llamacpp_has_start_limit_burst(
        self, llamacpp_service: Service, default_settings: dict[str, str]
    ) -> None:
        from gpumod.templates.engine import TemplateEngine

        engine = TemplateEngine()
        unit_vars = {"model_path": "/models/code.gguf"}
        result = engine.render_service_unit(
            llamacpp_service, default_settings, unit_vars=unit_vars
        )
        assert "StartLimitBurst=" in result

    def test_llamacpp_has_start_limit_interval(
        self, llamacpp_service: Service, default_settings: dict[str, str]
    ) -> None:
        from gpumod.templates.engine import TemplateEngine

        engine = TemplateEngine()
        unit_vars = {"model_path": "/models/code.gguf"}
        result = engine.render_service_unit(
            llamacpp_service, default_settings, unit_vars=unit_vars
        )
        assert "StartLimitIntervalSec=" in result

    def test_fastapi_has_start_limit_burst(
        self, fastapi_service: Service, default_settings: dict[str, str]
    ) -> None:
        from gpumod.templates.engine import TemplateEngine

        engine = TemplateEngine()
        result = engine.render_service_unit(fastapi_service, default_settings)
        assert "StartLimitBurst=" in result

    def test_fastapi_has_start_limit_interval(
        self, fastapi_service: Service, default_settings: dict[str, str]
    ) -> None:
        from gpumod.templates.engine import TemplateEngine

        engine = TemplateEngine()
        result = engine.render_service_unit(fastapi_service, default_settings)
        assert "StartLimitIntervalSec=" in result

    def test_start_limit_in_unit_section(
        self, vllm_service: Service, default_settings: dict[str, str]
    ) -> None:
        """StartLimit directives must be in [Unit] section, not [Service]."""
        from gpumod.templates.engine import TemplateEngine

        engine = TemplateEngine()
        result = engine.render_service_unit(vllm_service, default_settings)
        # Split at [Service] - StartLimit should appear before it
        unit_section = result.split("[Service]")[0]
        assert "StartLimitBurst=" in unit_section
        assert "StartLimitIntervalSec=" in unit_section

    def test_start_limit_values_are_reasonable(
        self, vllm_service: Service, default_settings: dict[str, str]
    ) -> None:
        """Burst should be low (prevent loops) but not too low (allow transient failures)."""
        from gpumod.templates.engine import TemplateEngine

        engine = TemplateEngine()
        result = engine.render_service_unit(vllm_service, default_settings)
        # Extract values
        for line in result.splitlines():
            if "StartLimitBurst=" in line:
                burst = int(line.strip().split("=")[1])
                assert 3 <= burst <= 10, f"StartLimitBurst={burst} outside reasonable range 3-10"
            if "StartLimitIntervalSec=" in line:
                interval = int(line.strip().split("=")[1])
                assert 30 <= interval <= 300, (
                    f"StartLimitIntervalSec={interval} outside reasonable range 30-300"
                )


# ── render_service_unit for llamacpp ────────────────────────────────────


class TestPreflightExecStartPreAcrossDrivers:
    """ExecStartPre conditional renders for every driver template (gpumod-ecr)."""

    @pytest.mark.parametrize(
        ("driver_str", "unit_vars"),
        [
            ("vllm", {}),
            ("llamacpp", {"model_path": "/models/x.gguf"}),
            ("fastapi", {"app_module": "main:app", "working_dir": "/opt"}),
        ],
    )
    def test_preflight_required_emits_exec_start_pre(
        self, driver_str: str, unit_vars: dict[str, Any], default_settings: dict[str, str]
    ) -> None:
        from gpumod.models import DriverType, Service
        from gpumod.templates.engine import TemplateEngine

        service = Service(
            id=f"{driver_str}-svc",
            name=f"Test {driver_str}",
            driver=DriverType(driver_str),
            port=8000,
            vram_mb=10000,
            model_id="org/model",
            preflight_required=True,
        )
        settings = {**default_settings, "gpumod_bin": "/usr/local/bin/gpumod"}
        result = TemplateEngine().render_service_unit(service, settings, unit_vars=unit_vars)
        assert (
            f"ExecStartPre=/usr/local/bin/gpumod preflight all --service-id {driver_str}-svc"
            in result
        )

    @pytest.mark.parametrize(
        ("driver_str", "unit_vars"),
        [
            ("vllm", {}),
            ("llamacpp", {"model_path": "/models/x.gguf"}),
            ("fastapi", {"app_module": "main:app", "working_dir": "/opt"}),
        ],
    )
    def test_preflight_required_false_omits_exec_start_pre(
        self, driver_str: str, unit_vars: dict[str, Any], default_settings: dict[str, str]
    ) -> None:
        from gpumod.models import DriverType, Service
        from gpumod.templates.engine import TemplateEngine

        service = Service(
            id=f"{driver_str}-svc",
            name=f"Test {driver_str}",
            driver=DriverType(driver_str),
            port=8000,
            vram_mb=10000,
            model_id="org/model",
            # preflight_required defaults to False
        )
        result = TemplateEngine().render_service_unit(
            service, default_settings, unit_vars=unit_vars
        )
        assert "ExecStartPre" not in result


class TestDoctorVenvExecStartPreAcrossDrivers:
    """ExecStartPre for `gpumod doctor venv` renders when service.compat is set (gpumod-l20).

    Independent of preflight_required (gpumod-ecr). Tests the 4-cell
    matrix per driver template: neither, preflight-only, compat-only,
    both.
    """

    _DRIVERS = [
        ("vllm", {}),
        ("llamacpp", {"model_path": "/models/x.gguf"}),
        ("fastapi", {"app_module": "main:app", "working_dir": "/opt"}),
    ]
    _COMPAT = {"vllm": ">=0.11.0,<0.12", "transformers": "<5.0"}

    @staticmethod
    def _make_service(
        driver_str: str,
        *,
        preflight_required: bool,
        compat: dict[str, str] | None,
    ):
        from gpumod.models import DriverType, Service

        return Service(
            id=f"{driver_str}-svc",
            name=f"Test {driver_str}",
            driver=DriverType(driver_str),
            port=8000,
            vram_mb=10000,
            model_id="org/model",
            preflight_required=preflight_required,
            compat=compat,
        )

    @pytest.mark.parametrize(("driver_str", "unit_vars"), _DRIVERS)
    def test_compat_only_emits_doctor_line(
        self, driver_str: str, unit_vars: dict[str, Any], default_settings: dict[str, str]
    ) -> None:
        """compat set, preflight_required=False → ONLY doctor venv line."""
        from gpumod.templates.engine import TemplateEngine

        service = self._make_service(driver_str, preflight_required=False, compat=self._COMPAT)
        settings = {**default_settings, "gpumod_bin": "/usr/local/bin/gpumod"}
        result = TemplateEngine().render_service_unit(service, settings, unit_vars=unit_vars)
        assert (
            f"ExecStartPre=/usr/local/bin/gpumod doctor venv --service-id {driver_str}-svc"
            in result
        )
        # No preflight all ExecStartPre because preflight_required is False
        # (the comment above the doctor line mentions "preflight all", so we
        # need to check for the directive specifically, not the substring)
        assert "ExecStartPre=/usr/local/bin/gpumod preflight all" not in result

    @pytest.mark.parametrize(("driver_str", "unit_vars"), _DRIVERS)
    def test_both_flags_emit_both_lines_doctor_first(
        self, driver_str: str, unit_vars: dict[str, Any], default_settings: dict[str, str]
    ) -> None:
        """compat AND preflight_required → both ExecStartPre lines, doctor first."""
        from gpumod.templates.engine import TemplateEngine

        service = self._make_service(driver_str, preflight_required=True, compat=self._COMPAT)
        settings = {**default_settings, "gpumod_bin": "/usr/local/bin/gpumod"}
        result = TemplateEngine().render_service_unit(service, settings, unit_vars=unit_vars)
        # Both present
        assert "doctor venv" in result
        assert "preflight all" in result
        # Doctor line BEFORE preflight all line (cheaper check fails faster)
        doctor_pos = result.find("doctor venv")
        preflight_pos = result.find("preflight all")
        assert doctor_pos < preflight_pos, (
            f"doctor venv should come before preflight all;"
            f" got doctor@{doctor_pos}, preflight@{preflight_pos}"
        )

    @pytest.mark.parametrize(("driver_str", "unit_vars"), _DRIVERS)
    def test_compat_none_omits_doctor_line(
        self, driver_str: str, unit_vars: dict[str, Any], default_settings: dict[str, str]
    ) -> None:
        """compat=None (default) → no doctor venv line, regardless of preflight_required."""
        from gpumod.templates.engine import TemplateEngine

        service = self._make_service(driver_str, preflight_required=True, compat=None)
        settings = {**default_settings, "gpumod_bin": "/usr/local/bin/gpumod"}
        result = TemplateEngine().render_service_unit(service, settings, unit_vars=unit_vars)
        assert "doctor venv" not in result
        # preflight_required is True, so ram line should still be there
        assert "preflight all" in result


class TestRenderLlamacppUnit:
    def test_contains_llamacpp_exec(
        self, llamacpp_service: Service, default_settings: dict[str, str]
    ) -> None:
        from gpumod.templates.engine import TemplateEngine

        engine = TemplateEngine()
        unit_vars: dict[str, Any] = {"model_path": "/models/code.gguf"}
        result = engine.render_service_unit(
            llamacpp_service, default_settings, unit_vars=unit_vars
        )
        assert "llama-server" in result or "llamacpp" in result.lower()
        assert "--model /models/code.gguf" in result
        assert "--port 8080" in result

    def test_unit_vars_llamacpp_bin_overrides_settings(
        self, llamacpp_service: Service, default_settings: dict[str, str]
    ) -> None:
        """unit_vars.llamacpp_bin takes precedence over settings.llamacpp_bin.

        Mirrors the vllm_bin override (gpumod-pv4): a service may need a
        different llama-server binary than the global one — e.g. a custom fork
        build for a model whose quant/kernels aren't in the stock binary.
        Per-preset executable path.
        """
        from gpumod.templates.engine import TemplateEngine

        engine = TemplateEngine()
        settings = {**default_settings, "llamacpp_bin": "/usr/local/bin/llama-server"}
        unit_vars: dict[str, Any] = {
            "model_path": "/models/code.gguf",
            "llamacpp_bin": "/opt/fork/build/bin/llama-server",
        }
        result = engine.render_service_unit(llamacpp_service, settings, unit_vars=unit_vars)
        assert "ExecStart=/opt/fork/build/bin/llama-server" in result
        assert "ExecStart=/usr/local/bin/llama-server" not in result

    def test_falls_back_to_settings_llamacpp_bin_when_unit_vars_absent(
        self, llamacpp_service: Service, default_settings: dict[str, str]
    ) -> None:
        """No per-service override → fall back to global settings.llamacpp_bin."""
        from gpumod.templates.engine import TemplateEngine

        engine = TemplateEngine()
        settings = {**default_settings, "llamacpp_bin": "/usr/local/bin/llama-server"}
        unit_vars: dict[str, Any] = {"model_path": "/models/code.gguf"}
        result = engine.render_service_unit(llamacpp_service, settings, unit_vars=unit_vars)
        assert "ExecStart=/usr/local/bin/llama-server" in result

    def test_context_size_default(
        self, llamacpp_service: Service, default_settings: dict[str, str]
    ) -> None:
        from gpumod.templates.engine import TemplateEngine

        engine = TemplateEngine()
        unit_vars: dict[str, Any] = {"model_path": "/models/code.gguf"}
        result = engine.render_service_unit(
            llamacpp_service, default_settings, unit_vars=unit_vars
        )
        assert "--ctx-size 4096" in result

    def test_gpu_layers_default_never_emits_minus_one(
        self, llamacpp_service: Service, default_settings: dict[str, str]
    ) -> None:
        """gpumod-cq3p: ``-1`` no longer means "offload everything".

        llama.cpp b9784 redefined the flag to "either an exact number, 'auto', or
        'all' (default: auto)". ``-1`` now reads as *auto*, which hands the layer
        count to the ``-fit`` auto-fitter — measured on the benchmark host, that
        left a 27B model mostly on CPU (7987 MiB of a 15947 MiB card, 2.07 t/s,
        37 s TTFT) with no warning beyond one "fitting params to device memory"
        log line. A large explicit integer is used rather than the literal
        ``all`` because every llama.cpp version parses an integer, while ``all``
        is new-only — so this keeps older builds working too.
        """
        from gpumod.templates.engine import TemplateEngine

        engine = TemplateEngine()
        unit_vars: dict[str, Any] = {"model_path": "/models/code.gguf"}
        result = engine.render_service_unit(
            llamacpp_service, default_settings, unit_vars=unit_vars
        )
        assert "--n-gpu-layers -1" not in result
        assert "--n-gpu-layers 999" in result

    def test_gpu_layers_explicit_minus_one_is_translated(
        self, llamacpp_service: Service, default_settings: dict[str, str]
    ) -> None:
        """~55 presets say ``n_gpu_layers: -1`` meaning "all"; honour that intent.

        Translating in the template repairs every one of them without editing 55
        files, and preserves exactly what ``-1`` used to do.
        """
        from gpumod.templates.engine import TemplateEngine

        engine = TemplateEngine()
        unit_vars: dict[str, Any] = {"model_path": "/models/code.gguf", "n_gpu_layers": -1}
        result = engine.render_service_unit(
            llamacpp_service, default_settings, unit_vars=unit_vars
        )
        assert "--n-gpu-layers -1" not in result
        assert "--n-gpu-layers 999" in result

    def test_gpu_layers_explicit_partial_offload_is_preserved(
        self, llamacpp_service: Service, default_settings: dict[str, str]
    ) -> None:
        """A deliberate partial offload (e.g. qwen3-coder-next's 45) must survive."""
        from gpumod.templates.engine import TemplateEngine

        engine = TemplateEngine()
        unit_vars: dict[str, Any] = {"model_path": "/models/code.gguf", "n_gpu_layers": 45}
        result = engine.render_service_unit(
            llamacpp_service, default_settings, unit_vars=unit_vars
        )
        assert "--n-gpu-layers 45" in result

    def test_ggml_cuda_no_pinned_default_on(
        self, llamacpp_service: Service, default_settings: dict[str, str]
    ) -> None:
        # Default (no_pinned unset) keeps the anti-freeze env var — back-compat.
        from gpumod.templates.engine import TemplateEngine

        engine = TemplateEngine()
        unit_vars: dict[str, Any] = {"model_path": "/models/code.gguf"}
        result = engine.render_service_unit(
            llamacpp_service, default_settings, unit_vars=unit_vars
        )
        assert 'Environment="GGML_CUDA_NO_PINNED=1"' in result

    def test_ggml_cuda_no_pinned_opt_out(
        self, llamacpp_service: Service, default_settings: dict[str, str]
    ) -> None:
        # no_pinned: false opts OUT (omits the env var) — pinned memory allowed.
        # Needed on some eGPU hosts where pageable transfers cripple decode
        # (finding 2026-07-17: NO_PINNED=1 halves TPS + causes decay).
        from gpumod.templates.engine import TemplateEngine

        engine = TemplateEngine()
        unit_vars: dict[str, Any] = {"model_path": "/models/code.gguf", "no_pinned": False}
        result = engine.render_service_unit(
            llamacpp_service, default_settings, unit_vars=unit_vars
        )
        assert "GGML_CUDA_NO_PINNED" not in result

    def test_vulkan_backend_pins_igpu_device(
        self, llamacpp_service: Service, default_settings: dict[str, str]
    ) -> None:
        # gpumod-u4u0: backend == 'vulkan' pins the Radeon 780M iGPU. Emit
        # GGML_VK_VISIBLE_DEVICES=0 + --device Vulkan0 (Vulkan1 = RTX 4090,
        # never target it). Verified in spike gpumod-vkig.
        from gpumod.templates.engine import TemplateEngine

        engine = TemplateEngine()
        unit_vars: dict[str, Any] = {"model_path": "/models/embed.gguf", "backend": "vulkan"}
        result = engine.render_service_unit(
            llamacpp_service, default_settings, unit_vars=unit_vars
        )
        assert 'Environment="GGML_VK_VISIBLE_DEVICES=0"' in result
        assert "--device Vulkan0" in result

    def test_vulkan_device_is_overridable_not_fixed_to_one_igpu(
        self, llamacpp_service: Service, default_settings: dict[str, str]
    ) -> None:
        # gpumod-u4u0: the Vulkan DEVICE is parametrised, not hardwired to the
        # first device. Vulkan enumeration order is host/driver-specific, so an
        # operator must be able to target any Vulkan device without editing the
        # template. Defaults ('0' / 'Vulkan0') stay backwards compatible.
        from gpumod.templates.engine import TemplateEngine

        engine = TemplateEngine()
        unit_vars: dict[str, Any] = {
            "model_path": "/models/embed.gguf",
            "backend": "vulkan",
            "vulkan_visible_devices": "1",
            "vulkan_device": "Vulkan0",
        }
        result = engine.render_service_unit(
            llamacpp_service, default_settings, unit_vars=unit_vars
        )
        assert 'Environment="GGML_VK_VISIBLE_DEVICES=1"' in result
        assert 'Environment="GGML_VK_VISIBLE_DEVICES=0"' not in result

    def test_vulkan_backend_uses_vulkan_bin_setting(
        self, llamacpp_service: Service, default_settings: dict[str, str]
    ) -> None:
        # gpumod-u4u0: the Vulkan build lives at a different path than the CUDA
        # build. When backend == 'vulkan', ExecStart resolves settings
        # .llamacpp_vulkan_bin (env GPUMOD_LLAMACPP_VULKAN_BIN) so the committed
        # preset never has to hardcode a host-specific home path.
        from gpumod.templates.engine import TemplateEngine

        engine = TemplateEngine()
        settings = {
            **default_settings,
            "llamacpp_bin": "/usr/bin/llama-server",
            "llamacpp_vulkan_bin": "/opt/vulkan-llama/build/bin/llama-server",
        }
        unit_vars: dict[str, Any] = {"model_path": "/models/embed.gguf", "backend": "vulkan"}
        result = engine.render_service_unit(llamacpp_service, settings, unit_vars=unit_vars)
        assert "ExecStart=/opt/vulkan-llama/build/bin/llama-server" in result
        assert "ExecStart=/usr/bin/llama-server" not in result

    def test_vulkan_backend_falls_back_to_llamacpp_bin_when_no_vulkan_bin(
        self, llamacpp_service: Service, default_settings: dict[str, str]
    ) -> None:
        # If no Vulkan-specific binary is configured, fall back to the generic
        # llamacpp_bin (a single build may serve both backends).
        from gpumod.templates.engine import TemplateEngine

        engine = TemplateEngine()
        settings = {**default_settings, "llamacpp_bin": "/usr/bin/llama-server"}
        unit_vars: dict[str, Any] = {"model_path": "/models/embed.gguf", "backend": "vulkan"}
        result = engine.render_service_unit(llamacpp_service, settings, unit_vars=unit_vars)
        assert "ExecStart=/usr/bin/llama-server" in result

    def test_cuda_backend_ignores_vulkan_bin_setting(
        self, llamacpp_service: Service, default_settings: dict[str, str]
    ) -> None:
        # The CUDA path must never pick up the Vulkan binary (Open/Closed).
        from gpumod.templates.engine import TemplateEngine

        engine = TemplateEngine()
        settings = {
            **default_settings,
            "llamacpp_bin": "/usr/bin/llama-server",
            "llamacpp_vulkan_bin": "/opt/vulkan-llama/build/bin/llama-server",
        }
        unit_vars: dict[str, Any] = {"model_path": "/models/code.gguf"}
        result = engine.render_service_unit(llamacpp_service, settings, unit_vars=unit_vars)
        assert "ExecStart=/usr/bin/llama-server" in result
        assert "vulkan-llama" not in result

    def test_vulkan_backend_drops_cuda_only_lines(
        self, llamacpp_service: Service, default_settings: dict[str, str]
    ) -> None:
        # The CUDA-only env lines are inert under Vulkan and must be dropped:
        # CUDA_VISIBLE_DEVICES selects an NVIDIA device (none here) and
        # GGML_CUDA_NO_PINNED only affects the CUDA backend.
        from gpumod.templates.engine import TemplateEngine

        engine = TemplateEngine()
        unit_vars: dict[str, Any] = {"model_path": "/models/embed.gguf", "backend": "vulkan"}
        result = engine.render_service_unit(
            llamacpp_service, default_settings, unit_vars=unit_vars
        )
        assert "CUDA_VISIBLE_DEVICES" not in result
        assert "GGML_CUDA_NO_PINNED" not in result

    def test_cuda_backend_unchanged_when_backend_not_vulkan(
        self, llamacpp_service: Service, default_settings: dict[str, str]
    ) -> None:
        # Open/Closed: the default (CUDA/dGPU) path is untouched — no Vulkan
        # env var or device flag leaks in when backend is absent.
        from gpumod.templates.engine import TemplateEngine

        engine = TemplateEngine()
        unit_vars: dict[str, Any] = {"model_path": "/models/code.gguf"}
        result = engine.render_service_unit(
            llamacpp_service, default_settings, unit_vars=unit_vars
        )
        assert 'Environment="CUDA_VISIBLE_DEVICES=0"' in result
        assert 'Environment="GGML_CUDA_NO_PINNED=1"' in result
        assert "GGML_VK_VISIBLE_DEVICES" not in result
        assert "--device Vulkan0" not in result

    def test_flash_attn_enabled_renders_on_value(
        self, llamacpp_service: Service, default_settings: dict[str, str]
    ) -> None:
        # gpumod-py6: llama.cpp b9297+ requires --flash-attn to take a value
        # (on|off|auto). Boolean `true` must render `--flash-attn on`, not the
        # bare flag (which crashes llama-server by consuming the next token).
        from gpumod.templates.engine import TemplateEngine

        engine = TemplateEngine()
        unit_vars: dict[str, Any] = {
            "model_path": "/models/code.gguf",
            "flash_attn": True,
        }
        result = engine.render_service_unit(
            llamacpp_service, default_settings, unit_vars=unit_vars
        )
        assert "--flash-attn on" in result

    def test_flash_attn_string_value_passed_through(
        self, llamacpp_service: Service, default_settings: dict[str, str]
    ) -> None:
        # Operators can pin `flash_attn: auto` (or `off`) explicitly.
        from gpumod.templates.engine import TemplateEngine

        engine = TemplateEngine()
        unit_vars: dict[str, Any] = {
            "model_path": "/models/code.gguf",
            "flash_attn": "auto",
        }
        result = engine.render_service_unit(
            llamacpp_service, default_settings, unit_vars=unit_vars
        )
        assert "--flash-attn auto" in result

    def test_flash_attn_disabled_by_default(
        self, llamacpp_service: Service, default_settings: dict[str, str]
    ) -> None:
        from gpumod.templates.engine import TemplateEngine

        engine = TemplateEngine()
        unit_vars: dict[str, Any] = {"model_path": "/models/code.gguf"}
        result = engine.render_service_unit(
            llamacpp_service, default_settings, unit_vars=unit_vars
        )
        assert "--flash-attn" not in result

    def test_flash_attn_explicit_false_does_not_render(
        self, llamacpp_service: Service, default_settings: dict[str, str]
    ) -> None:
        from gpumod.templates.engine import TemplateEngine

        engine = TemplateEngine()
        unit_vars: dict[str, Any] = {
            "model_path": "/models/code.gguf",
            "flash_attn": False,
        }
        result = engine.render_service_unit(
            llamacpp_service, default_settings, unit_vars=unit_vars
        )
        assert "--flash-attn" not in result

    def test_router_mode_models_dir(
        self, llamacpp_service: Service, default_settings: dict[str, str]
    ) -> None:
        """Router mode uses --models-dir instead of --model."""
        from gpumod.templates.engine import TemplateEngine

        engine = TemplateEngine()
        unit_vars: dict[str, Any] = {
            "models_dir": "/home/user/bin",
            "no_models_autoload": True,
            "models_max": 1,
            "jinja": True,
        }
        result = engine.render_service_unit(
            llamacpp_service, default_settings, unit_vars=unit_vars
        )
        assert "--models-dir /home/user/bin" in result
        assert "--no-models-autoload" in result
        assert "--models-max 1" in result
        assert "--jinja" in result
        assert "--model " not in result  # no --model in router mode

    def test_router_mode_without_models_max(
        self, llamacpp_service: Service, default_settings: dict[str, str]
    ) -> None:
        """Router mode without models_max omits --models-max flag."""
        from gpumod.templates.engine import TemplateEngine

        engine = TemplateEngine()
        unit_vars: dict[str, Any] = {
            "models_dir": "/home/user/bin",
            "no_models_autoload": True,
        }
        result = engine.render_service_unit(
            llamacpp_service, default_settings, unit_vars=unit_vars
        )
        assert "--models-dir /home/user/bin" in result
        assert "--no-models-autoload" in result
        assert "--models-max" not in result

    def test_router_mode_omits_ctx_size(
        self, llamacpp_service: Service, default_settings: dict[str, str]
    ) -> None:
        """Router mode omits --ctx-size unless explicitly set."""
        from gpumod.templates.engine import TemplateEngine

        engine = TemplateEngine()
        unit_vars: dict[str, Any] = {
            "models_dir": "/home/user/bin",
        }
        result = engine.render_service_unit(
            llamacpp_service, default_settings, unit_vars=unit_vars
        )
        assert "--ctx-size" not in result

    def test_router_mode_explicit_ctx_size(
        self, llamacpp_service: Service, default_settings: dict[str, str]
    ) -> None:
        """Router mode includes --ctx-size when explicitly set."""
        from gpumod.templates.engine import TemplateEngine

        engine = TemplateEngine()
        unit_vars: dict[str, Any] = {
            "models_dir": "/home/user/bin",
            "context_size": 8192,
        }
        result = engine.render_service_unit(
            llamacpp_service, default_settings, unit_vars=unit_vars
        )
        assert "--ctx-size 8192" in result

    def test_host_defaults_to_localhost(
        self, llamacpp_service: Service, default_settings: dict[str, str]
    ) -> None:
        """Host should default to 127.0.0.1 for security (gpumod-277 defense-in-depth)."""
        from gpumod.templates.engine import TemplateEngine

        engine = TemplateEngine()
        unit_vars: dict[str, Any] = {"model_path": "/models/code.gguf"}
        result = engine.render_service_unit(
            llamacpp_service, default_settings, unit_vars=unit_vars
        )
        assert "--host 127.0.0.1" in result
        assert "--host 0.0.0.0" not in result

    def test_host_can_be_overridden(
        self, llamacpp_service: Service, default_settings: dict[str, str]
    ) -> None:
        """Host can be overridden via unit_vars for users who need external access."""
        from gpumod.templates.engine import TemplateEngine

        engine = TemplateEngine()
        unit_vars: dict[str, Any] = {
            "model_path": "/models/code.gguf",
            "host": "0.0.0.0",  # Explicitly allow external access  # noqa: S104
        }
        result = engine.render_service_unit(
            llamacpp_service, default_settings, unit_vars=unit_vars
        )
        assert "--host 0.0.0.0" in result
        assert "--host 127.0.0.1" not in result


# ── render_service_unit for fastapi ─────────────────────────────────────


class TestRenderFastapiUnit:
    def test_contains_uvicorn_exec(
        self, fastapi_service: Service, default_settings: dict[str, str]
    ) -> None:
        from gpumod.templates.engine import TemplateEngine

        engine = TemplateEngine()
        result = engine.render_service_unit(fastapi_service, default_settings)
        assert "uvicorn" in result
        assert "--port 9000" in result

    def test_app_module_default(
        self, fastapi_service: Service, default_settings: dict[str, str]
    ) -> None:
        from gpumod.templates.engine import TemplateEngine

        engine = TemplateEngine()
        result = engine.render_service_unit(fastapi_service, default_settings)
        assert "main:app" in result

    def test_custom_app_module(
        self, fastapi_service: Service, default_settings: dict[str, str]
    ) -> None:
        from gpumod.templates.engine import TemplateEngine

        engine = TemplateEngine()
        unit_vars: dict[str, Any] = {"app_module": "myapp.server:application"}
        result = engine.render_service_unit(fastapi_service, default_settings, unit_vars=unit_vars)
        assert "myapp.server:application" in result

    def test_working_directory(
        self, fastapi_service: Service, default_settings: dict[str, str]
    ) -> None:
        from gpumod.templates.engine import TemplateEngine

        engine = TemplateEngine()
        unit_vars: dict[str, Any] = {"working_dir": "/srv/myapp"}
        result = engine.render_service_unit(fastapi_service, default_settings, unit_vars=unit_vars)
        assert "WorkingDirectory=/srv/myapp" in result

    def test_workers_option(
        self, fastapi_service: Service, default_settings: dict[str, str]
    ) -> None:
        from gpumod.templates.engine import TemplateEngine

        engine = TemplateEngine()
        unit_vars: dict[str, Any] = {"workers": 4}
        result = engine.render_service_unit(fastapi_service, default_settings, unit_vars=unit_vars)
        assert "--workers 4" in result


# ── Driver-based template selection ─────────────────────────────────────


class TestDriverTemplateSelection:
    def test_vllm_driver_uses_vllm_template(
        self, vllm_service: Service, default_settings: dict[str, str]
    ) -> None:
        from gpumod.templates.engine import TemplateEngine

        engine = TemplateEngine()
        result = engine.render_service_unit(vllm_service, default_settings)
        # Should contain vllm-specific content
        assert "serve" in result

    def test_llamacpp_driver_uses_llamacpp_template(
        self, llamacpp_service: Service, default_settings: dict[str, str]
    ) -> None:
        from gpumod.templates.engine import TemplateEngine

        engine = TemplateEngine()
        unit_vars: dict[str, Any] = {"model_path": "/models/test.gguf"}
        result = engine.render_service_unit(
            llamacpp_service, default_settings, unit_vars=unit_vars
        )
        assert "--model" in result

    def test_fastapi_driver_uses_fastapi_template(
        self, fastapi_service: Service, default_settings: dict[str, str]
    ) -> None:
        from gpumod.templates.engine import TemplateEngine

        engine = TemplateEngine()
        result = engine.render_service_unit(fastapi_service, default_settings)
        assert "uvicorn" in result

    def test_unsupported_driver_raises(self, default_settings: dict[str, str]) -> None:
        from gpumod.templates.engine import TemplateEngine

        engine = TemplateEngine()
        svc = Service(
            id="docker-svc",
            name="Docker Service",
            driver=DriverType.DOCKER,
            vram_mb=4096,
            port=5000,
        )
        with pytest.raises(ValueError, match="[Nn]o template"):
            engine.render_service_unit(svc, default_settings)


# ── render and render_string ────────────────────────────────────────────


class TestRenderMethods:
    def test_render_named_template(self) -> None:
        from gpumod.templates.engine import TemplateEngine

        engine = TemplateEngine()
        svc = Service(
            id="test-svc",
            name="Test",
            driver=DriverType.VLLM,
            port=8000,
            vram_mb=4096,
            model_id="test/model",
        )
        ctx: dict[str, Any] = {
            "service": svc,
            # k3s-setup-4zva: direct render() bypasses render_service_unit's
            # binary resolution; templates now REQUIRE the resolved key.
            "settings": {"user": "root", "vllm_bin": "/opt/test-env/bin/vllm"},
            "unit_vars": {},
            "extra_env": {},
        }
        result = engine.render("vllm.service.j2", ctx)
        assert "[Unit]" in result
        assert "Description=Test" in result

    def test_render_unknown_template_raises(self) -> None:
        from gpumod.templates.engine import TemplateEngine

        engine = TemplateEngine()
        with pytest.raises(TemplateNotFound):
            engine.render("nonexistent.j2", {})

    def test_render_string_basic(self) -> None:
        from gpumod.templates.engine import TemplateEngine

        engine = TemplateEngine()
        result = engine.render_string("Hello {{ name }}!", {"name": "World"})
        assert result == "Hello World!"

    def test_render_string_with_conditionals(self) -> None:
        from gpumod.templates.engine import TemplateEngine

        engine = TemplateEngine()
        tpl = "{% if enabled %}ON{% else %}OFF{% endif %}"
        assert engine.render_string(tpl, {"enabled": True}) == "ON"
        assert engine.render_string(tpl, {"enabled": False}) == "OFF"


# ── Security tests ──────────────────────────────────────────────────────


class TestTemplateSecurity:
    def test_path_traversal_rejected(self) -> None:
        from gpumod.templates.engine import TemplateEngine

        engine = TemplateEngine()
        with pytest.raises(ValueError, match="[Ii]nvalid|traversal|[Pp]ath"):
            engine.render("../../../etc/passwd", {})

    def test_absolute_path_rejected(self) -> None:
        from gpumod.templates.engine import TemplateEngine

        engine = TemplateEngine()
        with pytest.raises(ValueError, match="[Ii]nvalid|traversal|[Pp]ath"):
            engine.render("/etc/passwd", {})

    def test_sandbox_prevents_file_access(self) -> None:
        from gpumod.templates.engine import TemplateEngine

        engine = TemplateEngine()
        # Attempting to access file system from template should fail
        malicious = "{{ ''.__class__.__mro__[1].__subclasses__() }}"
        with pytest.raises(SecurityError):
            engine.render_string(malicious, {})

    def test_sandbox_prevents_import(self) -> None:
        from gpumod.templates.engine import TemplateEngine

        engine = TemplateEngine()
        # Attempting to use __import__ should fail in sandbox
        malicious = "{% for c in [].__class__.__bases__[0].__subclasses__() %}{{ c }}{% endfor %}"
        with pytest.raises(SecurityError):
            engine.render_string(malicious, {})


class TestRenderValidatesServiceId:
    """hs69.24 review MINOR-6: the engine refuses unsafe ids before rendering,
    since the id lands in ExecStartPre (``--service-id``). Enforced here rather
    than on the Service model so legacy DB rows still load.
    """

    @pytest.mark.parametrize("bad_id", ["-Mfoo", "a b", "a;b", "../x", "x" * 65])
    def test_unsafe_id_rejected(self, bad_id: str) -> None:
        from gpumod.templates.engine import TemplateEngine

        service = Service(id=bad_id, name="n", driver=DriverType.LLAMACPP, port=7000, vram_mb=1)
        with pytest.raises(ValueError, match="Invalid service_id"):
            TemplateEngine().render_service_unit(service, {}, unit_vars={"model_path": "/m"})

    def test_dotted_id_renders(self) -> None:
        from gpumod.templates.engine import TemplateEngine

        service = Service(
            id="laguna-s-2.1-q2kxl", name="n", driver=DriverType.LLAMACPP, port=7000, vram_mb=1
        )
        out = TemplateEngine().render_service_unit(
            service,
            {"llamacpp_bin": "/opt/test-env/bin/llama-server"},
            unit_vars={"model_path": "/m"},
        )
        assert "ExecStart=" in out


class TestOwnershipMarker:
    """gpumod-hs69.26: every unit template's first rendered line is the gpumod
    ownership marker, which the installers require before overwriting a file.
    """

    def test_every_systemd_template_starts_with_marker(self) -> None:
        from pathlib import Path

        from gpumod.services.unit_ownership import MARKER_PREFIX

        tpl_dir = Path(__file__).resolve().parents[2] / "src" / "gpumod" / "templates" / "systemd"
        templates = sorted(tpl_dir.glob("*.j2"))
        # + slot-watchdog.{service,timer}.j2 (gpumod-4vcz), llama-swap.service.j2 (gpumod-no7z.1)
        assert len(templates) == 8
        for tpl in templates:
            assert tpl.read_text().startswith(MARKER_PREFIX), tpl.name

    def test_rendered_service_unit_marker_names_service(self) -> None:
        from gpumod.services.unit_ownership import is_gpumod_managed
        from gpumod.templates.engine import TemplateEngine

        service = Service(
            id="laguna-s-2.1-q2kxl", name="n", driver=DriverType.LLAMACPP, port=7000, vram_mb=1
        )
        out = TemplateEngine().render_service_unit(
            service,
            {"llamacpp_bin": "/opt/test-env/bin/llama-server"},
            unit_vars={"model_path": "/m"},
        )
        first = out.split("\n", 1)[0]
        assert is_gpumod_managed(out)
        assert "laguna-s-2.1-q2kxl" in first
        assert out.split("\n", 2)[1] == "[Unit]"

    def test_rendered_mcp_unit_has_marker(self) -> None:
        from gpumod.services.mcp_installer import render_mcp_unit
        from gpumod.services.unit_ownership import is_gpumod_managed

        out = render_mcp_unit(python_bin="/usr/bin/python3", venv_bin="/opt/v", working_dir="/opt")
        assert is_gpumod_managed(out)


# ── gpumod-4vcz: bounded stop for llama.cpp units ───────────────────────


class TestLlamacppStopBound:
    def test_llamacpp_unit_bounds_stop_then_sigkill(
        self, llamacpp_service: Service, default_settings: dict[str, str]
    ) -> None:
        from gpumod.templates.engine import TemplateEngine

        result = TemplateEngine().render_service_unit(
            llamacpp_service, default_settings, unit_vars={"model_path": "/models/code.gguf"}
        )
        lines = [line.strip() for line in result.splitlines()]
        service_section = lines[lines.index("[Service]") : lines.index("[Install]")]

        assert "TimeoutStopSec=20" in service_section
        assert "SendSIGKILL=yes" in service_section
        assert sum(line.startswith("TimeoutStopSec=") for line in lines) == 1
        # Below gpumod's own stop wait, so `gpumod service stop` can finish.
        import inspect

        from gpumod.services import systemd

        assert inspect.signature(systemd.stop).parameters["timeout_s"].default > 20
        assert service_section.index("TimeoutStopSec=20") > service_section.index("RestartSec=30")


# ── Start limit must be able to trip (gpumod-8o25) ────────────────────


_TEMPLATE_DIR = Path(__file__).resolve().parents[2] / "src" / "gpumod" / "templates" / "systemd"
_RESTARTING_TEMPLATES = sorted(
    p
    for p in _TEMPLATE_DIR.glob("*.service.j2")
    if re.search(r"^Restart=", p.read_text(), re.MULTILINE)
)


def _directive(text: str, key: str) -> int:
    match = re.search(rf"^{key}=(\d+)\s*$", text, re.MULTILINE)
    assert match is not None, f"{key}= missing or not a plain number of seconds"
    return int(match.group(1))


def test_restarting_templates_found() -> None:
    names = {p.name for p in _RESTARTING_TEMPLATES}
    assert {"llamacpp.service.j2", "vllm.service.j2", "fastapi.service.j2"} <= names


@pytest.mark.parametrize("template", _RESTARTING_TEMPLATES, ids=lambda p: p.name)
def test_start_limit_can_trip(template: Path) -> None:
    # gpumod-8o25: at RestartSec spacing, Burst starts must fit inside the interval, or
    # the limit never trips and a refused start (ExecStartPre preflight) loops forever.
    # Observed in no7z.2 window D: RestartSec=30 x Burst 5 vs IntervalSec=60, 15 restarts.
    text = template.read_text()
    burst = _directive(text, "StartLimitBurst")
    interval = _directive(text, "StartLimitIntervalSec")
    restart_sec = _directive(text, "RestartSec")
    assert interval > burst * restart_sec, (
        f"{template.name}: StartLimitIntervalSec={interval} <= "
        f"StartLimitBurst={burst} x RestartSec={restart_sec}"
    )


# ── Refused start is not auto-restarted (gpumod-l3i4) ─────────────────


def test_llamacpp_preflight_refusal_not_restarted(default_settings: dict[str, str]) -> None:
    # gpumod-l3i4: a refusing ExecStartPre exits cleanly with 1. on-abnormal does not
    # restart that (measured on systemd 259: failed, NRestarts=0), but still restarts a
    # main process killed by an unclean signal (GGML_ABORT -> SIGABRT, OOM -> SIGKILL).
    from gpumod.templates.engine import TemplateEngine

    service = Service(
        id="llama-refuse",
        name="llama refuse",
        driver=DriverType.LLAMACPP,
        port=8080,
        vram_mb=6000,
        preflight_required=True,
    )
    settings = {**default_settings, "gpumod_bin": "/usr/local/bin/gpumod"}
    result = TemplateEngine().render_service_unit(
        service, settings, unit_vars={"model_path": "/models/x.gguf"}
    )
    service_section = result.split("[Service]", 1)[1].split("[Install]", 1)[0]
    lines = [line.strip() for line in service_section.splitlines()]

    assert "Restart=on-abnormal" in lines
    assert "Restart=on-failure" not in lines
    assert "RestartSec=30" in lines
    assert "ExecStartPre=/usr/local/bin/gpumod preflight all --service-id llama-refuse" in lines


# ── k3s-setup-4zva: absolute ExecStart/ExecStartPre paths ────────────────


class TestAbsoluteExecPaths:
    """k3s-setup-4zva: generated units must never emit bare ExecStart /
    ExecStartPre command names.

    A bare name (``ExecStart=llama-server``) resolves against the systemd
    user manager's PATH at START time, and the D-Bus-activated manager does
    not inherit the login shell's PATH (~/.local/bin) — so the unit fails
    with 203/EXEC "Unable to locate executable" after a reboot. The engine
    therefore resolves every command the unit will exec to an ABSOLUTE path
    at generation time, and a binary it cannot resolve fails the render
    LOUDLY (BinaryResolutionError naming the binary) instead of silently
    emitting a name that breaks days later on a fresh manager.
    """

    _WHICH: dict[str, str] = {
        "vllm": "/opt/test-env/bin/vllm",
        "llama-server": "/opt/test-env/bin/llama-server",
        "gpumod": "/opt/test-env/bin/gpumod",
    }

    @staticmethod
    def _exec_commands(rendered: str) -> list[str]:
        """First token of every ExecStart/ExecStartPre line."""
        return [
            line.split("=", 1)[1].split()[0]
            for line in rendered.splitlines()
            if line.startswith(("ExecStart=", "ExecStartPre="))
        ]

    def test_llamacpp_exec_lines_are_absolute(self, llamacpp_service: Service) -> None:
        """llamacpp unit: every Exec* command starts with '/' (preflight hooks on)."""
        from gpumod.models import DriverType, Service
        from gpumod.templates.engine import TemplateEngine

        service = Service(
            id=llamacpp_service.id,
            name=llamacpp_service.name,
            driver=DriverType.LLAMACPP,
            port=llamacpp_service.port,
            vram_mb=llamacpp_service.vram_mb,
            preflight_required=True,
        )
        with patch("shutil.which", side_effect=lambda n: self._WHICH.get(n)):
            rendered = TemplateEngine().render_service_unit(
                service, {}, unit_vars={"model_path": "/m/gguf"}
            )
        cmds = self._exec_commands(rendered)
        assert cmds, "expected ExecStart/ExecStartPre lines"
        assert all(c.startswith("/") for c in cmds), cmds
        assert "ExecStartPre=/opt/test-env/bin/gpumod preflight all --service-id llama-code" in (
            rendered
        )
        assert "ExecStart=/opt/test-env/bin/llama-server " in rendered

    def test_vllm_exec_lines_are_absolute(self, vllm_service: Service) -> None:
        """vllm unit: every Exec* command starts with '/' (preflight hooks on)."""
        from gpumod.models import DriverType, Service
        from gpumod.templates.engine import TemplateEngine

        service = Service(
            id=vllm_service.id,
            name=vllm_service.name,
            driver=DriverType.VLLM,
            port=vllm_service.port,
            vram_mb=vllm_service.vram_mb,
            model_id=vllm_service.model_id,
            preflight_required=True,
        )
        with patch("shutil.which", side_effect=lambda n: self._WHICH.get(n)):
            rendered = TemplateEngine().render_service_unit(service, {})
        cmds = self._exec_commands(rendered)
        assert cmds, "expected ExecStart/ExecStartPre lines"
        assert all(c.startswith("/") for c in cmds), cmds
        assert "ExecStart=/opt/test-env/bin/vllm serve" in rendered

    def test_no_bare_exec_command_names_anywhere(
        self, llamacpp_service: Service, vllm_service: Service
    ) -> None:
        """Invariant: no rendered Exec* line begins with a bare command name."""
        from gpumod.templates.engine import TemplateEngine

        engine = TemplateEngine()
        bare = re.compile(r"^[^/\s]+$")  # a first token with no '/' in it
        with patch("shutil.which", side_effect=lambda n: self._WHICH.get(n)):
            llama_out = engine.render_service_unit(
                llamacpp_service, {}, unit_vars={"model_path": "/m/gguf"}
            )
            vllm_out = engine.render_service_unit(vllm_service, {})
        for rendered in (llama_out, vllm_out):
            for cmd in self._exec_commands(rendered):
                assert not bare.match(cmd), f"bare Exec command name: {cmd!r}"

    def test_unit_vars_bare_name_resolved_via_which(self, llamacpp_service: Service) -> None:
        """A bare unit_vars.llamacpp_bin (preset convenience) is absolutized,
        not passed through to the unit."""
        from gpumod.templates.engine import TemplateEngine

        engine = TemplateEngine()
        with patch("shutil.which", side_effect=lambda n: self._WHICH.get(n)):
            rendered = engine.render_service_unit(
                llamacpp_service,
                {"llamacpp_bin": "/settings/bin/llama-server"},
                unit_vars={"model_path": "/m/gguf", "llamacpp_bin": "llama-server"},
            )
        assert "ExecStart=/opt/test-env/bin/llama-server " in rendered

    def test_missing_binary_fails_loud(self, llamacpp_service: Service) -> None:
        """Unresolvable llama-server → BinaryResolutionError naming the binary."""
        from gpumod.binary_settings import BinaryResolutionError
        from gpumod.templates.engine import TemplateEngine

        engine = TemplateEngine()
        with (
            patch("shutil.which", return_value=None),
            pytest.raises(BinaryResolutionError, match="llama-server") as excinfo,
        ):
            engine.render_service_unit(llamacpp_service, {}, unit_vars={"model_path": "/m/gguf"})
        assert "203/EXEC" in str(excinfo.value)

    def test_relative_which_result_fails_loud(self, tmp_path, monkeypatch) -> None:
        """k3s-setup-4zva r1 WH hardening: ``shutil.which('./vllm')`` returns
        ``'./vllm'`` UNCHANGED (a path with a directory part is checked
        directly, not against PATH) — so a relative ./-style value slips past
        the ``resolved`` check and would be written into ExecStart verbatim,
        failing at unit-load on a fresh manager and baking the generation-time
        CWD into the unit. It must raise BinaryResolutionError, not resolve —
        which is why this test uses a real temp executable instead of mocking
        ``shutil.which``.
        """
        from gpumod.binary_settings import BinaryResolutionError, absolutize_binary

        exe = tmp_path / "vllm"
        exe.write_text("#!/bin/sh\nexit 0\n")
        exe.chmod(0o755)
        monkeypatch.chdir(tmp_path)

        # Precondition: shutil.which genuinely returns the relative string
        # unchanged for an existing ./-style executable.
        assert shutil.which("./vllm") == "./vllm"

        with pytest.raises(BinaryResolutionError) as excinfo:
            absolutize_binary("./vllm", setting_key="vllm_bin")
        msg = str(excinfo.value)
        assert "./vllm" in msg
        assert "RELATIVE" in msg
        assert "GPUMOD_VLLM_BIN" in msg

    def test_missing_gpumod_bin_fails_loud_when_preflight_required(
        self, llamacpp_service: Service
    ) -> None:
        """Preflight hooks need gpumod; if it is nowhere to be found the render
        must fail loudly rather than emit ``ExecStartPre=gpumod``."""
        from gpumod.binary_settings import BinaryResolutionError
        from gpumod.models import DriverType, Service
        from gpumod.templates.engine import TemplateEngine

        service = Service(
            id=llamacpp_service.id,
            name=llamacpp_service.name,
            driver=DriverType.LLAMACPP,
            port=llamacpp_service.port,
            vram_mb=llamacpp_service.vram_mb,
            preflight_required=True,
        )
        with (
            patch("shutil.which", return_value=None),
            patch("gpumod.templates.engine.gpumod_self_path", return_value=None),
            pytest.raises(BinaryResolutionError, match="gpumod"),
        ):
            TemplateEngine().render_service_unit(service, {}, unit_vars={"model_path": "/m/gguf"})

    def test_mcp_server_exec_start_is_absolute(self) -> None:
        """mcp-server unit: ExecStart runs the interpreter by absolute path."""
        from gpumod.templates.engine import TemplateEngine

        rendered = TemplateEngine().render(
            "mcp-server.service.j2",
            {
                "python_bin": "/opt/venv/bin/python",
                "venv_bin": "/opt/venv/bin",
                "working_dir": "/opt/gpumod",
            },
        )
        assert "ExecStart=/opt/venv/bin/python -m gpumod.mcp_main" in rendered
