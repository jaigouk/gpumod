"""Unit-test isolation shared by all tests under tests/unit/."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

if TYPE_CHECKING:
    from collections.abc import Iterator


@pytest.fixture(autouse=True)
def _no_host_unit_search_dirs(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """gpumod-hs69.26: unit tests never read the host's systemd unit dirs.

    The shadow check sees no other unit directories unless a test patches
    ``unit_search_dirs`` itself; the ``systemd-analyze`` cache is cleared so a
    test that exercises the real lookup starts fresh.
    """
    from gpumod.services import unit_ownership

    unit_ownership._systemd_analyze_dirs.cache_clear()
    monkeypatch.setattr(unit_ownership, "unit_search_dirs", lambda: ())
    yield
    unit_ownership._systemd_analyze_dirs.cache_clear()
