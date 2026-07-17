"""Generate the fixed STT clip set for the iGPU STT/TTS spike (gpumod-vkst).

Produces a committed, PII-free, reproducible clip set spanning three buckets:
short commands (<5 s), long-form (>=30 s), and noisy speech. Clean clips are
synthesised with Kokoro-82M (Apache-2.0) across several voices; noisy variants
add white noise at a fixed SNR; the public-domain JFK sample that ships with
whisper.cpp is copied in as the one real-human clip.

Every clip is written as 16 kHz mono 16-bit PCM WAV (the native STT input rate)
and its ground-truth transcript is recorded in ``manifest.json``.

Caveat recorded in FINDINGS: synthetic TTS speech is clean, so WER here is a
lower bound versus real accented/far-field human speech.
"""

from __future__ import annotations

import json
import shutil
import wave
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

TARGET_RATE = 16000


@dataclass(frozen=True)
class ClipSpec:
    """Specification for one synthetic clip."""

    clip_id: str
    bucket: str
    text: str
    voice: str
    snr_db: float | None = None  # None => clean


SPECS: list[ClipSpec] = [
    ClipSpec("c01_short_time", "short", "What time is it in Tokyo right now?", "af_heart"),
    ClipSpec("c02_short_timer", "short", "Set a timer for ten minutes.", "am_michael"),
    ClipSpec("c03_short_lights", "short", "Turn off the living room lights.", "bf_emma"),
    ClipSpec(
        "c04_short_list",
        "short",
        "Add milk and eggs to my shopping list.",
        "am_adam",
    ),
    ClipSpec(
        "c05_long_energy",
        "long",
        (
            "Renewable energy has grown faster than almost anyone predicted a "
            "decade ago. Solar panels that once cost a fortune are now cheap "
            "enough for ordinary households, and wind turbines dot coastlines "
            "around the world. Batteries store power for the hours when the sun "
            "goes down, smoothing out the supply. Engineers still argue about "
            "the best path forward, but the direction of travel is clear, and "
            "each passing year brings the goal a little closer to reach."
        ),
        "af_heart",
    ),
    ClipSpec(
        "c06_long_hike",
        "long",
        (
            "We started the hike just after sunrise, when the air was cool and "
            "the trail was still wet with dew. For the first hour the path "
            "climbed gently through a forest of tall pines, and birdsong "
            "followed us the whole way. Near the summit the trees gave way to "
            "bare rock, and a sudden wind reminded us how high we had come. We "
            "ate lunch beside a quiet lake, watching clouds drift across the "
            "distant peaks before turning back toward the valley below."
        ),
        "am_michael",
    ),
    ClipSpec(
        "c07_noisy_timer_10db",
        "noisy",
        "Set a timer for ten minutes.",
        "am_michael",
        snr_db=10.0,
    ),
    ClipSpec(
        "c08_noisy_time_5db",
        "noisy",
        "What time is it in Tokyo right now?",
        "af_heart",
        snr_db=5.0,
    ),
    ClipSpec(
        "c09_accent_fox",
        "accent",
        "The quick brown fox jumps over the lazy dog near the river bank.",
        "bm_george",
    ),
]


@dataclass
class Manifest:
    """Accumulates clip metadata for manifest.json."""

    clips: list[dict[str, object]] = field(default_factory=list)


def _resample_to_16k(audio: NDArray[np.float32], rate: int) -> NDArray[np.float32]:
    if rate == TARGET_RATE:
        return audio
    from math import gcd

    from scipy.signal import resample_poly  # type: ignore[import-untyped]

    g = gcd(rate, TARGET_RATE)
    out: NDArray[np.float32] = resample_poly(audio, TARGET_RATE // g, rate // g).astype(np.float32)
    return out


def _add_white_noise(audio: NDArray[np.float32], snr_db: float) -> NDArray[np.float32]:
    rng = np.random.default_rng(1234)
    sig_power = float(np.mean(audio.astype(np.float64) ** 2))
    if sig_power <= 0:
        return audio
    noise_power = sig_power / (10.0 ** (snr_db / 10.0))
    noise = rng.normal(0.0, np.sqrt(noise_power), size=audio.shape).astype(np.float32)
    mixed = audio + noise
    peak = float(np.max(np.abs(mixed)))
    if peak > 1.0:
        mixed = mixed / peak
    return mixed.astype(np.float32)


def _write_wav16(path: Path, audio: NDArray[np.float32]) -> None:
    clipped = np.clip(audio, -1.0, 1.0)
    pcm = (clipped * 32767.0).astype(np.int16)
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(TARGET_RATE)
        wav.writeframes(pcm.tobytes())


def main() -> None:
    from kokoro_onnx import Kokoro

    here = Path(__file__).resolve().parent.parent
    clips_dir = here / "clips"
    clips_dir.mkdir(parents=True, exist_ok=True)
    models = Path.home() / "bin" / "models" / "kokoro-onnx"

    kokoro = Kokoro(str(models / "kokoro-v1.0.onnx"), str(models / "voices-v1.0.bin"))
    manifest = Manifest()

    for spec in SPECS:
        audio, rate = kokoro.create(spec.text, voice=spec.voice, speed=1.0, lang="en-us")
        audio = np.asarray(audio, dtype=np.float32)
        audio = _resample_to_16k(audio, int(rate))
        if spec.snr_db is not None:
            audio = _add_white_noise(audio, spec.snr_db)
        wav_path = clips_dir / f"{spec.clip_id}.wav"
        _write_wav16(wav_path, audio)
        duration = len(audio) / TARGET_RATE
        manifest.clips.append(
            {
                "id": spec.clip_id,
                "bucket": spec.bucket,
                "text": spec.text,
                "voice": spec.voice,
                "snr_db": spec.snr_db,
                "wav": wav_path.name,
                "duration_s": round(duration, 3),
                "source": "kokoro-82m-synthetic",
            }
        )
        print(f"{spec.clip_id}: {duration:.2f}s ({spec.bucket})")

    # The one real-human, public-domain clip (ships with whisper.cpp).
    jfk_src = Path.home() / "bin" / "src" / "whisper.cpp" / "samples" / "jfk.wav"
    if jfk_src.exists():
        jfk_dst = clips_dir / "jfk_real.wav"
        shutil.copy(jfk_src, jfk_dst)
        with wave.open(str(jfk_dst), "rb") as wav:
            dur = wav.getnframes() / wav.getframerate()
        manifest.clips.append(
            {
                "id": "jfk_real",
                "bucket": "real",
                "text": (
                    "And so my fellow Americans, ask not what your country can "
                    "do for you, ask what you can do for your country."
                ),
                "voice": "human",
                "snr_db": None,
                "wav": jfk_dst.name,
                "duration_s": round(dur, 3),
                "source": "public-domain (JFK 1961 inaugural; whisper.cpp sample)",
            }
        )
        print(f"jfk_real: {dur:.2f}s (real)")

    out = here / "clips" / "manifest.json"
    out.write_text(json.dumps({"clips": manifest.clips}, indent=2))
    print(f"wrote {out} with {len(manifest.clips)} clips")


if __name__ == "__main__":
    main()
