"""Tests for the slot-watchdog timer + oneshot installer (gpumod-4vcz, Lane C)."""

from __future__ import annotations

from typing import TYPE_CHECKING
from unittest.mock import patch

import pytest

from gpumod.services.unit_ownership import UnitOwnershipError, marker_service_id
from gpumod.services.watchdog_installer import (
    MIN_INTERVAL_SECONDS,
    WATCHDOG_SERVICE,
    WATCHDOG_TIMER,
    install_watchdog_units,
    render_watchdog_units,
)

if TYPE_CHECKING:
    from pathlib import Path

_PATHS = {
    "python_bin": "/opt/gpumod/.venv/bin/python",
    "venv_bin": "/opt/gpumod/.venv/bin",
    "working_dir": "/opt/gpumod",
}


@pytest.fixture(autouse=True)
def _no_shadow_scan() -> object:
    """The host's real unit dirs must not influence these tests."""
    with patch("gpumod.services.unit_ownership.unit_search_dirs", return_value=()):
        yield


def _lines(text: str) -> list[str]:
    return [line.strip() for line in text.splitlines()]


def test_service_is_oneshot_with_start_timeout() -> None:
    service = render_watchdog_units(**_PATHS)[WATCHDOG_SERVICE]
    lines = _lines(service)

    assert "Type=oneshot" in lines
    assert "TimeoutStartSec=180" in lines
    assert "WorkingDirectory=/opt/gpumod" in lines
    assert "ExecStart=/opt/gpumod/.venv/bin/python -m gpumod watchdog slots" in lines
    assert "Environment=PATH=/opt/gpumod/.venv/bin:/usr/local/bin:/usr/bin:/bin" in lines
    assert "[Install]" not in lines  # activated by the timer only
    assert not any(line.startswith("Restart=") for line in lines)


def test_timer_uses_interval() -> None:
    default = _lines(render_watchdog_units(**_PATHS)[WATCHDOG_TIMER])
    custom = _lines(render_watchdog_units(**_PATHS, interval_seconds=45)[WATCHDOG_TIMER])

    assert "OnUnitActiveSec=30s" in default
    assert "OnUnitActiveSec=45s" in custom
    for lines in (default, custom):
        assert "OnBootSec=2min" in lines
        assert "AccuracySec=1s" in lines
        assert f"Unit={WATCHDOG_SERVICE}" in lines
        assert "[Install]" in lines
        assert "WantedBy=timers.target" in lines


@pytest.mark.parametrize("interval", [MIN_INTERVAL_SECONDS - 1, 0, -30])
def test_interval_below_floor_rejected(interval: int, tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="interval"):
        render_watchdog_units(**_PATHS, interval_seconds=interval)
    with pytest.raises(ValueError, match="interval"):
        install_watchdog_units(**_PATHS, interval_seconds=interval, unit_dir=tmp_path)
    assert list(tmp_path.iterdir()) == []


def test_both_units_carry_marker_and_start_limits() -> None:
    units = render_watchdog_units(**_PATHS)

    assert set(units) == {WATCHDOG_SERVICE, WATCHDOG_TIMER}
    for text in units.values():
        assert marker_service_id(text) == "slot-watchdog"
        assert "gpumod watchdog install" in text.splitlines()[0]
        lines = _lines(text)
        unit_section = lines[lines.index("[Unit]") :]
        assert "StartLimitBurst=5" in unit_section
        assert "StartLimitIntervalSec=60" in unit_section


def test_install_writes_both_files(tmp_path: Path) -> None:
    written = install_watchdog_units(**_PATHS, unit_dir=tmp_path)

    assert sorted(p.name for p in written) == sorted([WATCHDOG_SERVICE, WATCHDOG_TIMER])
    rendered = render_watchdog_units(**_PATHS)
    for path in written:
        assert path.parent == tmp_path
        assert path.read_text() == rendered[path.name]

    # Re-install over our own files is allowed (marker matches).
    again = install_watchdog_units(**_PATHS, interval_seconds=60, unit_dir=tmp_path)
    assert "OnUnitActiveSec=60s" in (tmp_path / WATCHDOG_TIMER).read_text()
    assert len(again) == 2


def test_refuses_unowned_existing_file(tmp_path: Path) -> None:
    foreign = tmp_path / WATCHDOG_TIMER
    foreign.write_text("[Timer]\nOnCalendar=daily\n")

    with pytest.raises(UnitOwnershipError):
        install_watchdog_units(**_PATHS, unit_dir=tmp_path)

    assert foreign.read_text() == "[Timer]\nOnCalendar=daily\n"
    # Nothing is half-installed: the service file was not written either.
    assert not (tmp_path / WATCHDOG_SERVICE).exists()

    written = install_watchdog_units(**_PATHS, unit_dir=tmp_path, adopt=True)
    assert len(written) == 2
    assert marker_service_id(foreign.read_text()) == "slot-watchdog"
