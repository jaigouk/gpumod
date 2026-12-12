"""Unit-file audit behind ``gpumod doctor units`` (gpumod-hs69.28).

Report-only classification of ``*.service`` files in the user unit dir against
the registered services. Unmarked, unregistered files (hand-written units or
pre-marker leftovers like an old preset's unit) are only counted, never listed.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from gpumod.services.unit_audit import RegisteredUnit, UnitRef, audit_units

if TYPE_CHECKING:
    from pathlib import Path

_BODY = "[Unit]\nDescription=x\n"


def _marked(service_id: str) -> str:
    return f"# Managed by gpumod (service: {service_id}). x\n{_BODY}"


def test_clean_dir_is_ok(tmp_path: Path) -> None:
    (tmp_path / "svc-a.service").write_text(_marked("svc-a"))
    result = audit_units(tmp_path, {"svc-a.service": RegisteredUnit("svc-a", _marked("svc-a"))})
    assert result.ok
    assert result.managed == ("svc-a.service",)


def test_orphaned_marked_file_is_a_finding(tmp_path: Path) -> None:
    (tmp_path / "old-svc.service").write_text(_marked("old-svc"))
    result = audit_units(tmp_path, {})
    assert not result.ok
    assert result.orphaned == (UnitRef("old-svc", "old-svc.service"),)


def test_registered_without_file_is_missing(tmp_path: Path) -> None:
    result = audit_units(tmp_path, {"svc-a.service": RegisteredUnit("svc-a", None)})
    assert not result.ok
    assert result.missing == (UnitRef("svc-a", "svc-a.service"),)


def test_missing_unit_dir_reports_all_registered_missing(tmp_path: Path) -> None:
    result = audit_units(tmp_path / "nope", {"svc-a.service": RegisteredUnit("svc-a", None)})
    assert result.missing == (UnitRef("svc-a", "svc-a.service"),)


def test_unmarked_registered_differing_needs_adopt(tmp_path: Path) -> None:
    (tmp_path / "svc-a.service").write_text("[Unit]\nDescription=hand written\n")
    result = audit_units(tmp_path, {"svc-a.service": RegisteredUnit("svc-a", _marked("svc-a"))})
    assert not result.ok
    assert result.needs_adopt == (UnitRef("svc-a", "svc-a.service"),)


def test_unmarked_registered_render_failed_needs_adopt(tmp_path: Path) -> None:
    (tmp_path / "svc-a.service").write_text(_BODY)
    result = audit_units(tmp_path, {"svc-a.service": RegisteredUnit("svc-a", None)})
    assert result.needs_adopt == (UnitRef("svc-a", "svc-a.service"),)


def test_unmarked_registered_identical_is_auto_adoptable_not_a_finding(tmp_path: Path) -> None:
    (tmp_path / "svc-a.service").write_text(_BODY)  # == render minus marker
    result = audit_units(tmp_path, {"svc-a.service": RegisteredUnit("svc-a", _marked("svc-a"))})
    assert result.ok
    assert result.auto_adoptable == (UnitRef("svc-a", "svc-a.service"),)


def test_unmarked_unregistered_only_counted(tmp_path: Path) -> None:
    # e.g. a hand-written daemon unit, or a pre-marker unit of a removed preset
    (tmp_path / "paseo-daemon.service").write_text("[Unit]\nDescription=uses gpumod\n")
    (tmp_path / "qwen36-35b-a3b-mtp-q8.service").write_text(_BODY)
    result = audit_units(tmp_path, {})
    assert result.ok
    assert result.ignored_count == 2
    assert result.orphaned == ()


def test_non_service_files_and_dirs_ignored(tmp_path: Path) -> None:
    (tmp_path / "foo.timer").write_text(_marked("foo"))
    (tmp_path / "default.target.wants").mkdir()
    (tmp_path / ".gpumod-abc.tmp").write_text("x")
    result = audit_units(tmp_path, {})
    assert result.ok
    assert result.ignored_count == 0


def test_symlinked_unit_is_not_treated_as_managed(tmp_path: Path) -> None:
    outside = tmp_path / "outside.service"
    outside.write_text(_marked("svc-a"))
    unit_dir = tmp_path / "units"
    unit_dir.mkdir()
    (unit_dir / "svc-a.service").symlink_to(outside)
    result = audit_units(unit_dir, {"svc-a.service": RegisteredUnit("svc-a", _marked("svc-a"))})
    assert result.needs_adopt == (UnitRef("svc-a", "svc-a.service"),)


def test_results_sorted(tmp_path: Path) -> None:
    for name in ("b", "a", "c"):
        (tmp_path / f"{name}.service").write_text(_marked(name))
    result = audit_units(tmp_path, {})
    assert [ref.file for ref in result.orphaned] == ["a.service", "b.service", "c.service"]


def test_marker_for_another_service_needs_adopt(tmp_path: Path) -> None:
    # gpumod-hs69.26 strict marker: ownership is bound to the service id.
    (tmp_path / "svc-a.service").write_text(_marked("svc-b"))
    result = audit_units(tmp_path, {"svc-a.service": RegisteredUnit("svc-a", _marked("svc-a"))})
    assert result.needs_adopt == (UnitRef("svc-a", "svc-a.service"),)
    assert result.managed == ()


def test_malformed_marker_unregistered_is_ignored_not_orphaned(tmp_path: Path) -> None:
    (tmp_path / "x.service").write_text("# Managed by gpumod\n[Unit]\n")
    result = audit_units(tmp_path, {})
    assert result.orphaned == ()
    assert result.ignored_count == 1


def test_crlf_variant_is_not_auto_adoptable(tmp_path: Path) -> None:
    (tmp_path / "svc-a.service").write_bytes(_BODY.replace("\n", "\r\n").encode())
    result = audit_units(tmp_path, {"svc-a.service": RegisteredUnit("svc-a", _marked("svc-a"))})
    assert result.needs_adopt == (UnitRef("svc-a", "svc-a.service"),)


# gpumod-4vcz: gpumod's own infrastructure units (MCP server, slot watchdog)


def test_infrastructure_marker_not_orphaned(tmp_path: Path) -> None:
    (tmp_path / "gpumod-slot-watchdog.service").write_text(_marked("slot-watchdog"))
    (tmp_path / "gpumod-mcp.service").write_text(_marked("mcp-server"))
    result = audit_units(tmp_path, {})
    assert result.ok
    assert result.orphaned == ()
    assert result.managed == ("gpumod-mcp.service", "gpumod-slot-watchdog.service")


def test_infrastructure_marker_on_other_filename_still_orphaned(tmp_path: Path) -> None:
    # Right marker, wrong file name.
    (tmp_path / "slot-watchdog.service").write_text(_marked("slot-watchdog"))
    # Right file name, wrong marker id.
    (tmp_path / "gpumod-slot-watchdog.service").write_text(_marked("mcp-server"))
    result = audit_units(tmp_path, {})
    assert not result.ok
    assert result.orphaned == (
        UnitRef("mcp-server", "gpumod-slot-watchdog.service"),
        UnitRef("slot-watchdog", "slot-watchdog.service"),
    )
    assert result.managed == ()


# gpumod-no7z.1: the llama-swap router unit is infrastructure too.


def test_llama_swap_infrastructure_unit_managed(tmp_path: Path) -> None:
    (tmp_path / "gpumod-llama-swap.service").write_text(_marked("llama-swap"))
    result = audit_units(tmp_path, {})
    assert result.ok
    assert result.managed == ("gpumod-llama-swap.service",)


def test_llama_swap_marker_on_other_filename_still_orphaned(tmp_path: Path) -> None:
    (tmp_path / "llama-swap.service").write_text(_marked("llama-swap"))
    result = audit_units(tmp_path, {})
    assert result.orphaned == (UnitRef("llama-swap", "llama-swap.service"),)
