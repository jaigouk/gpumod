"""`gpumod doctor units` CLI (gpumod-hs69.28): report-only, exit 0 clean / 1 findings."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
from typer.testing import CliRunner

from gpumod.cli import app
from gpumod.models import DriverType, Service
from gpumod.templates.engine import TemplateEngine

if TYPE_CHECKING:
    from pathlib import Path


@pytest.fixture(autouse=True)
def _isolate_db(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("GPUMOD_DATA_DIR", str(tmp_path / "data"))


def _service(service_id: str) -> Service:
    return Service(
        id=service_id,
        name=service_id,
        driver=DriverType.LLAMACPP,
        port=7000,
        vram_mb=1,
        unit_name=f"{service_id}.service",
        extra_config={"unit_vars": {"model_path": "/m"}},
    )


@pytest.fixture
def registered(monkeypatch: pytest.MonkeyPatch):
    def install(services: list[Service]) -> None:
        async def fake_list_all(_self: object) -> list[Service]:
            return services

        monkeypatch.setattr("gpumod.services.registry.ServiceRegistry.list_all", fake_list_all)

    return install


def _invoke(unit_dir: Path) -> object:
    return CliRunner().invoke(app, ["doctor", "units", "--unit-dir", str(unit_dir)])


def test_clean_exits_zero(tmp_path: Path, registered) -> None:
    svc = _service("svc-a")
    registered([svc])
    unit_dir = tmp_path / "units"
    unit_dir.mkdir()
    rendered = TemplateEngine().render_service_unit(
        svc,
        {"llamacpp_bin": "/opt/test-env/bin/llama-server"},
        unit_vars=svc.extra_config["unit_vars"],
    )
    (unit_dir / "svc-a.service").write_text(rendered)
    (unit_dir / "hand-written.service").write_text("[Unit]\nDescription=mine\n")

    result = _invoke(unit_dir)

    assert result.exit_code == 0, result.output
    assert "1 managed" in result.output
    assert "ignored 1 unmarked, unregistered" in result.output
    assert "hand-written" not in result.output


def test_findings_exit_one_and_never_delete(tmp_path: Path, registered) -> None:
    registered([_service("svc-a"), _service("svc-missing")])
    unit_dir = tmp_path / "units"
    unit_dir.mkdir()
    (unit_dir / "svc-a.service").write_text("[Unit]\nDescription=hand edited\n")
    (unit_dir / "old-svc.service").write_text(
        "# Managed by gpumod (service: old-svc). x\n[Unit]\n"
    )
    before = sorted(p.name for p in unit_dir.iterdir())

    result = _invoke(unit_dir)

    assert result.exit_code == 1, result.output
    assert "[orphaned] old-svc.service" in result.output
    assert "[missing] svc-missing" in result.output
    assert "[needs-adopt] svc-a.service" in result.output
    assert "--adopt" in result.output
    assert sorted(p.name for p in unit_dir.iterdir()) == before
