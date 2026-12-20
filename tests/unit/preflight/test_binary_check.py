"""Tests for the Binary preflight check (gpumod-jvzz — the SIGILL killer).

BinaryCheck validates BEFORE ExecStart that the llama-server binary a preset
will exec:
- resolves (absolute unit_vars.llamacpp_bin escape hatch -> per-host
  llamacpp_bin_tag map -> GPUMOD_LLAMACPP[_VULKAN]_BIN -> PATH),
- exists and is executable,
- actually runs: ``<bin> --version`` exits 0,
- when the preset pins an expected build (optional unit_vars.llamacpp_build),
  the --version output must contain it.

This catches a missing path, a non-executable file, and a wrong-arch /
SIGILL-class binary at preflight instead of an Illegal instruction crash
loop at start (gpumod-ako5 class).
"""

from __future__ import annotations

import os
import stat
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import pytest

from gpumod.preflight import binary_check
from gpumod.preflight.base import CheckResult
from gpumod.preflight.binary_check import BinaryCheck, probe_llama_server_version

if TYPE_CHECKING:
    from pathlib import Path

    MonkeyPatch = pytest.MonkeyPatch

FAKE_VERSION_OUT = "version: 9784 (8be759e6f)\nbuilt with GNU 13.3.0 for Linux x86_64\n"

# ---------------------------------------------------------------------------
# Fixtures / helpers
# ---------------------------------------------------------------------------


def make_service(driver: str = "llamacpp", unit_vars: dict[str, Any] | None = None) -> Any:
    """Minimal stand-in for the Service model (only template/preflight fields)."""
    return SimpleNamespace(
        id="test-svc",
        driver=driver,
        extra_config={"unit_vars": dict(unit_vars or {})},
    )


@pytest.fixture
def fake_llama_server(tmp_path: Path) -> Path:
    """A tiny executable that behaves like `llama-server --version` (CPU-only)."""
    bin_path = tmp_path / "llama-server"
    bin_path.write_text(f"#!/bin/sh\ncat <<'EOF'\n{FAKE_VERSION_OUT}EOF\n", encoding="utf-8")
    bin_path.chmod(0o755)
    return bin_path


@pytest.fixture(autouse=True)
def _isolate_binary_env(monkeypatch: MonkeyPatch) -> None:
    """Keep GPUMOD_LLAMA* env vars from leaking host state into the checks."""
    for key in list(os.environ):
        if key.startswith("GPUMOD_LLAMA"):
            monkeypatch.delenv(key, raising=False)


@pytest.fixture
def bin_map(fake_llama_server: Path) -> dict[str, str]:
    return {"muse-1.1.1": str(fake_llama_server)}


# ---------------------------------------------------------------------------
# Pass / probe helper
# ---------------------------------------------------------------------------


class TestProbeHelper:
    async def test_probe_returns_output(self, fake_llama_server: Path) -> None:
        code, out = await probe_llama_server_version(str(fake_llama_server))
        assert code == 0
        assert "version: 9784" in out

    async def test_probe_missing_binary(self, tmp_path: Path) -> None:
        code, out = await probe_llama_server_version(str(tmp_path / "nope"))
        assert code != 0
        assert "not found" in out or "No such file" in out


class TestBinaryCheckPass:
    async def test_pass_on_runnable_binary(self, fake_llama_server: Path) -> None:
        result = await BinaryCheck().check(
            make_service(unit_vars={"llamacpp_bin": str(fake_llama_server)})
        )
        assert result.passed is True
        assert result.severity == "info"
        assert "version: 9784" in result.message

    async def test_build_match_passes(self, fake_llama_server: Path) -> None:
        result = await BinaryCheck().check(
            make_service(
                unit_vars={
                    "llamacpp_bin": str(fake_llama_server),
                    "llamacpp_build": "9784",
                }
            )
        )
        assert result.passed is True


# ---------------------------------------------------------------------------
# Failure classes
# ---------------------------------------------------------------------------


class TestBinaryCheckFailures:
    async def test_missing_bin_errors(self, tmp_path: Path) -> None:
        result = await BinaryCheck().check(
            make_service(unit_vars={"llamacpp_bin": str(tmp_path / "nope")})
        )
        assert result.passed is False
        assert result.severity == "error"
        assert str(tmp_path / "nope") in result.message

    async def test_non_executable_file_errors(self, tmp_path: Path) -> None:
        bin_path = tmp_path / "llama-server"
        bin_path.write_text("#!/bin/sh\necho hi\n", encoding="utf-8")
        bin_path.chmod(0o644)  # exists but not executable
        result = await BinaryCheck().check(make_service(unit_vars={"llamacpp_bin": str(bin_path)}))
        assert result.passed is False
        assert "not executable" in result.message

    async def test_unrunnable_binary_errors_sigill_class(self, tmp_path: Path) -> None:
        """SIGILL class: the file execs but the process dies (exit 132 = 128+4)."""
        bin_path = tmp_path / "llama-server"
        bin_path.write_text("#!/bin/sh\nexit 132\n", encoding="utf-8")
        bin_path.chmod(0o755)
        result = await BinaryCheck().check(make_service(unit_vars={"llamacpp_bin": str(bin_path)}))
        assert result.passed is False
        assert result.severity == "error"
        assert "132" in result.message

    async def test_build_mismatch_errors(self, fake_llama_server: Path) -> None:
        """Pinned build absent from --version output = preflight error."""
        result = await BinaryCheck().check(
            make_service(
                unit_vars={
                    "llamacpp_bin": str(fake_llama_server),
                    "llamacpp_build": "12977",
                }
            )
        )
        assert result.passed is False
        assert "12977" in result.message
        assert "version: 9784" in result.message

    async def test_no_resolution_at_all_errors(
        self, monkeypatch: MonkeyPatch, tmp_path: Path
    ) -> None:
        """No unit_vars pin, no env, no PATH fallback, no installed unit -> loud error."""
        import shutil

        monkeypatch.setattr(shutil, "which", lambda name: None)
        # gpumod-lhnu: also isolate from the host's real user unit dir — the
        # ExecStart fallback would otherwise find an installed unit and flip
        # this test green on hosts that have one.
        monkeypatch.setattr(binary_check, "user_unit_dir", lambda: tmp_path)
        result = await BinaryCheck().check(make_service(unit_vars={}))
        assert result.passed is False
        assert "resolve" in result.message


class TestExecStartFallback:
    """gpumod-lhnu: when preset/env/PATH resolution fails, recover the
    render-time binary from the installed unit's own ExecStart before
    declaring unresolvable — it validates the exact binary the unit will exec.
    """

    @staticmethod
    def _write_unit(unit_dir: Path, execstart: str) -> None:
        (unit_dir / "test-svc.service").write_text(
            "[Unit]\nDescription=t\n\n[Service]\nType=simple\n"
            f"ExecStart={execstart} \\\n    --port 7107\n",
            encoding="utf-8",
        )

    async def test_execstart_fallback_recovers_render_time_binary(
        self, monkeypatch: MonkeyPatch, tmp_path: Path, fake_llama_server: Path
    ) -> None:
        """No pin/env/PATH, but the installed unit carries the absolute
        render-time binary -> check passes using that exact binary."""
        import shutil

        monkeypatch.setattr(shutil, "which", lambda name: None)
        monkeypatch.setattr(binary_check, "user_unit_dir", lambda: tmp_path)
        self._write_unit(tmp_path, str(fake_llama_server))
        result = await BinaryCheck().check(make_service(unit_vars={}))
        assert result.passed is True
        assert str(fake_llama_server) in result.message
        assert "ExecStart" in result.message

    async def test_execstart_fallback_ignores_relative_binary(
        self, monkeypatch: MonkeyPatch, tmp_path: Path
    ) -> None:
        """A bare/relative ExecStart token is not usable -> original error."""
        import shutil

        monkeypatch.setattr(shutil, "which", lambda name: None)
        monkeypatch.setattr(binary_check, "user_unit_dir", lambda: tmp_path)
        self._write_unit(tmp_path, "llama-server")
        result = await BinaryCheck().check(make_service(unit_vars={}))
        assert result.passed is False
        assert "resolve" in result.message

    async def test_execstart_fallback_missing_unit_file_still_errors(
        self, monkeypatch: MonkeyPatch, tmp_path: Path
    ) -> None:
        """No installed unit file -> original error unchanged."""
        import shutil

        monkeypatch.setattr(shutil, "which", lambda name: None)
        monkeypatch.setattr(binary_check, "user_unit_dir", lambda: tmp_path)
        result = await BinaryCheck().check(make_service(unit_vars={}))
        assert result.passed is False
        assert "resolve" in result.message

    async def test_execstart_fallback_uses_service_unit_name(
        self, monkeypatch: MonkeyPatch, tmp_path: Path, fake_llama_server: Path
    ) -> None:
        """unit_name, when set, names the unit file (not <id>.service)."""
        import shutil

        monkeypatch.setattr(shutil, "which", lambda name: None)
        monkeypatch.setattr(binary_check, "user_unit_dir", lambda: tmp_path)
        (tmp_path / "custom-name.service").write_text(
            f"[Service]\nExecStart={fake_llama_server}\n", encoding="utf-8"
        )
        svc = make_service(unit_vars={})
        svc.unit_name = "custom-name.service"
        result = await BinaryCheck().check(svc)
        assert result.passed is True
        assert str(fake_llama_server) in result.message

    async def test_execstart_fallback_binary_missing_on_disk_errors(
        self, monkeypatch: MonkeyPatch, tmp_path: Path
    ) -> None:
        """ExecStart points at a path that no longer exists -> loud error."""
        import shutil

        monkeypatch.setattr(shutil, "which", lambda name: None)
        monkeypatch.setattr(binary_check, "user_unit_dir", lambda: tmp_path)
        self._write_unit(tmp_path, "/nonexistent/llama-server")
        result = await BinaryCheck().check(make_service(unit_vars={}))
        assert result.passed is False
        assert "not found" in result.message or "not found" in (result.remediation or "")

    async def test_check_result_is_preflight_result(self, tmp_path: Path) -> None:
        result = await BinaryCheck().check(
            make_service(unit_vars={"llamacpp_bin": str(tmp_path / "nope")})
        )
        assert isinstance(result, CheckResult)
        assert result.remediation is not None


# ---------------------------------------------------------------------------
# Tag resolution (the per-host map)
# ---------------------------------------------------------------------------


class TestTagResolution:
    async def test_tag_resolves_via_map(self, bin_map: dict[str, str]) -> None:
        result = await BinaryCheck(bin_map=bin_map).check(
            make_service(unit_vars={"llamacpp_bin_tag": "muse-1.1.1"})
        )
        assert result.passed is True

    async def test_unknown_tag_errors(self, bin_map: dict[str, str]) -> None:
        result = await BinaryCheck(bin_map=bin_map).check(
            make_service(unit_vars={"llamacpp_bin_tag": "muse-9.9.9"})
        )
        assert result.passed is False
        assert "muse-9.9.9" in result.message

    async def test_escape_hatch_wins_over_tag(
        self, tmp_path: Path, bin_map: dict[str, str]
    ) -> None:
        """Absolute unit_vars.llamacpp_bin (documented escape hatch) wins."""
        other = tmp_path / "other-llama-server"
        other.write_text("#!/bin/sh\necho 'version: 1 (escape-hatch)'\n", encoding="utf-8")
        other.chmod(0o755)
        result = await BinaryCheck(bin_map=bin_map).check(
            make_service(
                unit_vars={
                    "llamacpp_bin": str(other),
                    "llamacpp_bin_tag": "muse-1.1.1",
                }
            )
        )
        assert result.passed is True
        assert "escape-hatch" in result.message


# ---------------------------------------------------------------------------
# Driver scoping / env fallback
# ---------------------------------------------------------------------------


class TestScope:
    async def test_non_llamacpp_driver_skips(self) -> None:
        result = await BinaryCheck().check(make_service(driver="vllm"))
        assert result.passed is True
        assert result.severity == "info"

    async def test_env_fallback_used(
        self, fake_llama_server: Path, monkeypatch: MonkeyPatch
    ) -> None:
        """GPUMOD_LLAMACPP_BIN mirrors the template's settings fallback."""
        monkeypatch.setenv("GPUMOD_LLAMACPP_BIN", str(fake_llama_server))
        result = await BinaryCheck().check(make_service(unit_vars={}))
        assert result.passed is True

    async def test_vulkan_env_fallback_used(
        self, fake_llama_server: Path, monkeypatch: MonkeyPatch
    ) -> None:
        """Vulkan sidecars resolve via GPUMOD_LLAMACPP_VULKAN_BIN."""
        monkeypatch.setenv("GPUMOD_LLAMACPP_VULKAN_BIN", str(fake_llama_server))
        result = await BinaryCheck().check(make_service(unit_vars={"backend": "vulkan"}))
        assert result.passed is True

    async def test_vulkan_falls_back_to_generic_env_before_path(
        self, fake_llama_server: Path, monkeypatch: MonkeyPatch
    ) -> None:
        """QA MINOR-4 (gate F3): a vulkan preset with only GPUMOD_LLAMACPP_BIN set
        must render AND pass BinaryCheck — mirror the template's
        vulkan_bin -> llamacpp_bin -> PATH order."""
        monkeypatch.setenv("GPUMOD_LLAMACPP_BIN", str(fake_llama_server))
        result = await BinaryCheck().check(make_service(unit_vars={"backend": "vulkan"}))
        assert result.passed is True
        # The check must have probed the GPUMOD_LLAMACPP_BIN binary itself, not
        # whatever llama-server happens to sit on PATH (pre-fix drift: the
        # generic env is ignored for vulkan and PATH's binary is probed).
        assert str(fake_llama_server) in result.message


def test_registered_in_default_and_startup_safe() -> None:
    """Registration contract: default + startup_only runners carry BinaryCheck."""
    from gpumod.preflight import PreflightRunner

    default_names = [type(c).__name__ for c in PreflightRunner.default().checks]
    startup_names = [type(c).__name__ for c in PreflightRunner.startup_only().checks]
    assert "BinaryCheck" in default_names
    assert "BinaryCheck" in startup_names


def test_fake_llama_server_fixture_is_executable(fake_llama_server: Path) -> None:
    """Sanity: the fixture really is a chmod +x file (stat check, not exec)."""
    mode = fake_llama_server.stat().st_mode
    assert stat.S_IXUSR & mode
