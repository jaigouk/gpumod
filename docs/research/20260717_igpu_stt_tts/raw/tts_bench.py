"""TTS benchmark harness for the iGPU STT/TTS spike (gpumod-vkst).

Three arms over a fixed prompt set, measuring RTF, latency-to-first-audio,
generated-audio duration, and saving every WAV for listening + MOS proxy:

* ``outetts-vulkan`` — OuteTTS-0.2-500M + WavTokenizer-Large-75 decoder on the
  Radeon 780M via ``llama-tts --tts-oute-default --device Vulkan0`` (batch;
  first-audio == full generation time). OuteTTS 0.3/1.0 are blocked (see
  ``run_outetts``).
* ``kokoro-cpu`` — Kokoro-82M ONNX on CPU (batch ``create`` for RTF; ``create``
  per-sentence stream for first-chunk latency).
* ``piper-cpu`` — Piper (ONNX, CPU).

RTF = generation_seconds / audio_seconds (<= 1.0 is real-time). WAVs land in
``audio/`` for the operator to listen to; MOS is an objective proxy computed
separately by ``mos_proxy.py`` (human confirmation still required).
"""

from __future__ import annotations

import json
import subprocess
import time
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
AUDIO = HERE.parent / "audio"
LLAMA_TTS = Path.home() / "bin" / "vulkan-llama" / "build" / "bin" / "llama-tts"
KOKORO_DIR = Path.home() / "bin" / "models" / "kokoro-onnx"
REPS = 3

PROMPTS: list[tuple[str, str]] = [
    ("t1_short", "The meeting is scheduled for three o'clock this afternoon."),
    (
        "t2_medium",
        "Please remember to back up your files before the update, and let me "
        "know if you run into any problems along the way.",
    ),
    (
        "t3_long",
        "Good morning everyone. Today we will review the quarterly results, walk "
        "through the roadmap for the next release, and set aside some time at the "
        "end for questions. If anything is unclear, please jump in at any point.",
    ),
]


@dataclass
class TtsResult:
    """One arm's measurement over the prompt set."""

    arm: str
    per_prompt: list[dict[str, object]]


def wav_dur(path: Path) -> float:
    with wave.open(str(path), "rb") as w:
        return w.getnframes() / float(w.getframerate())


def run_outetts(text: str, out_wav: Path) -> float:
    """Run llama-tts (OuteTTS 0.2 + WavTokenizer) on Vulkan0; return gen seconds.

    Uses ``--tts-oute-default`` (OuteTTS-0.2-500M + WavTokenizer-Large-75, cached
    in the HF hub after first fetch). OuteTTS 0.3 is NOT used: on this build
    (ggml 0.16.0) llama-tts parses 0 audio codes from the 0.3 LM output
    (``codes audio size: 0`` -> ``llama_encode() failed``); see
    outetts_vulkan_fail.log. OuteTTS 1.0 has no DAC decoder path (Phase 0).
    """
    cmd = [
        str(LLAMA_TTS),
        "--tts-oute-default",
        "--device",
        "Vulkan0",
        "-ngl",
        "99",
        "-p",
        text,
        "-o",
        str(out_wav),
    ]
    t0 = time.perf_counter()
    subprocess.run(cmd, capture_output=True, text=True, check=True)
    return time.perf_counter() - t0


def _kokoro() -> Any:
    from kokoro_onnx import Kokoro

    return Kokoro(str(KOKORO_DIR / "kokoro-v1.0.onnx"), str(KOKORO_DIR / "voices-v1.0.bin"))


def run_kokoro(kok: Any, text: str, out_wav: Path) -> tuple[float, float, float]:
    """Return (gen_seconds, audio_seconds, first_chunk_seconds) for Kokoro."""
    import numpy as np
    import soundfile as sf  # type: ignore[import-untyped]

    t0 = time.perf_counter()
    samples, rate = kok.create(text, voice="af_heart", speed=1.0, lang="en-us")
    gen = time.perf_counter() - t0
    samples = np.asarray(samples, dtype="float32")
    sf.write(str(out_wav), samples, int(rate))
    audio_s = len(samples) / float(rate)
    # first-chunk latency: time to synthesize just the first sentence
    first = text.split(".")[0].strip() + "."
    t1 = time.perf_counter()
    kok.create(first, voice="af_heart", speed=1.0, lang="en-us")
    first_chunk = time.perf_counter() - t1
    return gen, audio_s, first_chunk


def run_piper(voice_path: Path, text: str, out_wav: Path) -> tuple[float, float]:
    """Return (gen_seconds, audio_seconds) for Piper."""
    from piper import PiperVoice

    voice = PiperVoice.load(str(voice_path))
    t0 = time.perf_counter()
    with wave.open(str(out_wav), "wb") as wf:
        voice.synthesize_wav(text, wf)
    gen = time.perf_counter() - t0
    return gen, wav_dur(out_wav)


def median(xs: list[float]) -> float:
    s = sorted(xs)
    n = len(s)
    return s[n // 2] if n % 2 else (s[n // 2 - 1] + s[n // 2]) / 2


def bench_outetts() -> TtsResult:
    rows: list[dict[str, object]] = []
    for pid, text in PROMPTS:
        out = AUDIO / f"outetts_{pid}.wav"
        gens: list[float] = []
        for _ in range(REPS):
            gens.append(run_outetts(text, out))
        audio_s = wav_dur(out)
        rows.append(
            {
                "prompt": pid,
                "audio_s": round(audio_s, 3),
                "gen_s_median": round(median(gens), 3),
                "rtf": round(median(gens) / audio_s, 4),
                "first_audio_s": round(median(gens), 3),  # batch: == full gen
                "wav": out.name,
            }
        )
    return TtsResult("outetts-vulkan", rows)


def bench_kokoro() -> TtsResult:
    kok = _kokoro()
    # warm up
    kok.create("warm up", voice="af_heart", speed=1.0, lang="en-us")
    rows: list[dict[str, object]] = []
    for pid, text in PROMPTS:
        out = AUDIO / f"kokoro_{pid}.wav"
        gens: list[float] = []
        firsts: list[float] = []
        audio_s = 0.0
        for _ in range(REPS):
            gen, audio_s, first = run_kokoro(kok, text, out)
            gens.append(gen)
            firsts.append(first)
        rows.append(
            {
                "prompt": pid,
                "audio_s": round(audio_s, 3),
                "gen_s_median": round(median(gens), 3),
                "rtf": round(median(gens) / audio_s, 4),
                "first_audio_s": round(median(firsts), 3),
                "wav": out.name,
            }
        )
    return TtsResult("kokoro-cpu", rows)


def bench_piper(voice_path: Path) -> TtsResult:
    rows: list[dict[str, object]] = []
    for pid, text in PROMPTS:
        out = AUDIO / f"piper_{pid}.wav"
        gens: list[float] = []
        audio_s = 0.0
        for _ in range(REPS):
            gen, audio_s = run_piper(voice_path, text, out)
            gens.append(gen)
        rows.append(
            {
                "prompt": pid,
                "audio_s": round(audio_s, 3),
                "gen_s_median": round(median(gens), 3),
                "rtf": round(median(gens) / audio_s, 4),
                "first_audio_s": round(median(gens), 3),
                "wav": out.name,
            }
        )
    return TtsResult("piper-cpu", rows)


def main() -> None:
    import sys

    AUDIO.mkdir(parents=True, exist_ok=True)
    arms = sys.argv[1:] or ["outetts-vulkan", "kokoro-cpu", "piper-cpu"]
    results_path = HERE / "tts_results.json"
    out: dict[str, object] = {}
    if results_path.exists():
        out = json.loads(results_path.read_text())  # merge, don't clobber
    if "kokoro-cpu" in arms:
        out["kokoro-cpu"] = bench_kokoro().per_prompt
    if "piper-cpu" in arms:
        voice = Path.home() / "bin" / "models" / "piper-voices" / "en_US-lessac-medium.onnx"
        out["piper-cpu"] = bench_piper(voice).per_prompt
    if "outetts-vulkan" in arms:
        out["outetts-vulkan"] = bench_outetts().per_prompt
    results_path.write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
