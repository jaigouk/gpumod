"""Audio benchmark metric helpers for the iGPU STT/TTS spike (gpumod-vkst).

Pure, typed utilities used by the STT/TTS benchmark harness:

* ``word_error_rate`` — normalised WER (lowercase, punctuation-stripped) via
  ``jiwer``.
* ``real_time_factor`` — processing_seconds / audio_seconds (RTF <= 1.0 means
  faster than real time).
* ``wav_duration_seconds`` / ``read_wav_mono16k`` — read a WAV, optionally
  resampling to 16 kHz mono for STT inputs.
* ``median_spread`` — median plus (min, max) spread for a list of samples.

No project imports; this file lives under ``docs/research`` and is run with the
spike's throwaway audio venv, but it is kept ``ruff``/``mypy --strict`` clean
because it is committed to the public repo.
"""

from __future__ import annotations

import re
import wave
from dataclasses import dataclass

import jiwer
import numpy as np
from numpy.typing import NDArray

_PUNCT = re.compile(r"[^\w\s]")
_WS = re.compile(r"\s+")


def normalise_text(text: str) -> str:
    """Lowercase, strip punctuation, and collapse whitespace for WER scoring."""
    lowered = text.lower().strip()
    depunct = _PUNCT.sub(" ", lowered)
    return _WS.sub(" ", depunct).strip()


def word_error_rate(reference: str, hypothesis: str) -> float:
    """Return the normalised word error rate between reference and hypothesis."""
    ref = normalise_text(reference)
    hyp = normalise_text(hypothesis)
    if not ref:
        return 0.0 if not hyp else 1.0
    return float(jiwer.wer(ref, hyp))


def real_time_factor(processing_seconds: float, audio_seconds: float) -> float:
    """RTF = processing / audio. <= 1.0 is real-time capable."""
    if audio_seconds <= 0:
        raise ValueError("audio_seconds must be positive")
    return processing_seconds / audio_seconds


@dataclass(frozen=True)
class Spread:
    """Median plus min/max spread over repeated measurements."""

    median: float
    lo: float
    hi: float

    def __str__(self) -> str:
        return f"{self.median:.4g} ({self.lo:.4g}-{self.hi:.4g})"


def median_spread(samples: list[float]) -> Spread:
    """Compute median and (min, max) spread over samples."""
    if not samples:
        raise ValueError("need at least one sample")
    arr = np.asarray(samples, dtype=np.float64)
    return Spread(
        median=float(np.median(arr)),
        lo=float(arr.min()),
        hi=float(arr.max()),
    )


def wav_duration_seconds(path: str) -> float:
    """Return the duration of a WAV file in seconds."""
    with wave.open(path, "rb") as wav:
        frames = wav.getnframes()
        rate = wav.getframerate()
    if rate <= 0:
        raise ValueError(f"invalid sample rate in {path}")
    return frames / float(rate)


def read_wav_mono16k(path: str) -> NDArray[np.float32]:
    """Read a WAV as float32 mono at 16 kHz (resampling if required)."""
    import soundfile as sf  # type: ignore[import-untyped]
    from scipy.signal import resample_poly  # type: ignore[import-untyped]

    data, rate = sf.read(path, dtype="float32", always_2d=True)
    mono = data.mean(axis=1).astype(np.float32)
    if rate != 16000:
        from math import gcd

        g = gcd(int(rate), 16000)
        up = 16000 // g
        down = int(rate) // g
        mono = resample_poly(mono, up, down).astype(np.float32)
    return np.ascontiguousarray(mono, dtype=np.float32)
