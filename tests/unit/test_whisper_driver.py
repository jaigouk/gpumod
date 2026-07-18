"""Tests for the WhisperDriver (gpumod-nugg)."""

from __future__ import annotations

from gpumod.services.drivers.whisper import WhisperDriver


class TestWhisperDriver:
    def test_subclasses_fastapi_driver(self) -> None:
        from gpumod.services.drivers.fastapi import FastAPIDriver

        d = WhisperDriver()
        assert isinstance(d, FastAPIDriver)

    def test_supports_sleep_false(self) -> None:
        assert WhisperDriver().supports_sleep is False
