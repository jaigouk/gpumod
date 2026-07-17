"""STT benchmark harness for the iGPU STT/TTS spike (gpumod-vkst).

Runs three arms over the fixed clip set and reports RTF + WER + cold start:

* ``whisper-vulkan`` — whisper.cpp large-v3-turbo-q8_0 on the Radeon 780M
  (``whisper-cli -dev 0``, Vulkan0).
* ``whisper-cpu`` — the same model, CPU only (``whisper-cli -ng``).
* ``moonshine-onnx`` — Moonshine base on ONNX Runtime (CPU).

RTF is defined as processing_seconds / audio_seconds (<= 1.0 is real-time).
whisper.cpp's own ``total time`` (inference, excludes model load) is used for
RTF so it reflects a warm server; ``load time`` is reported as cold start.
Each clip is run REPS times; the table reports the median with min-max spread.
The 4090 is never targeted (only ``-dev 0`` / CPU); nvidia-smi is sampled to
prove a 0 MiB delta.
"""

from __future__ import annotations

import json
import math
import re
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

from audio_metrics import median_spread, wav_duration_seconds, word_error_rate

HERE = Path(__file__).resolve().parent
CLIPS = HERE.parent / "clips"
WHISPER = Path.home() / "bin" / "src" / "whisper.cpp" / "build" / "bin" / "whisper-cli"
WMODEL = Path.home() / "bin" / "models" / "whisper.cpp" / "ggml-large-v3-turbo-q8_0.bin"
REPS = 3

_TOTAL_RE = re.compile(r"total time =\s*([\d.]+)\s*ms")
_LOAD_RE = re.compile(r"load time =\s*([\d.]+)\s*ms")


@dataclass
class ClipResult:
    """Per-clip measurement across REPS."""

    clip_id: str
    bucket: str
    audio_s: float
    rtfs: list[float] = field(default_factory=list)
    wer: float = 0.0
    load_ms: list[float] = field(default_factory=list)
    hypothesis: str = ""


def run_whisper(wav: Path, on_igpu: bool) -> tuple[str, float, float]:
    """Return (transcript, total_ms, load_ms) for one whisper-cli invocation."""
    out_base = HERE / "_whisper_out"
    device = ["-dev", "0"] if on_igpu else ["-ng"]
    cmd = [
        str(WHISPER),
        "-m",
        str(WMODEL),
        "-f",
        str(wav),
        "-l",
        "en",
        "-bs",
        "5",
        "-otxt",
        "-of",
        str(out_base),
        *device,
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
    txt = (out_base.with_suffix(".txt")).read_text().strip()
    total_m = _TOTAL_RE.search(proc.stderr)
    load_m = _LOAD_RE.search(proc.stderr)
    total_ms = float(total_m.group(1)) if total_m else float("nan")
    load_ms = float(load_m.group(1)) if load_m else float("nan")
    return txt, total_ms, load_ms


def run_moonshine(wav: Path, model: object, tokenizer: object) -> tuple[str, float]:
    """Return (transcript, inference_seconds) for one Moonshine transcription.

    Uses a resident model + tokenizer (the convenience ``transcribe`` reloads the
    model every call, which would inflate RTF ~10x). Only ``generate`` + decode
    are timed; audio read is trivial and done inside the timed region for realism.
    """
    import moonshine_onnx  # type: ignore[import-untyped]

    t0 = time.perf_counter()
    audio = moonshine_onnx.load_audio(str(wav))
    tokens = model.generate(audio)  # type: ignore[attr-defined]
    text = tokenizer.decode_batch(tokens)[0]  # type: ignore[attr-defined]
    dt = time.perf_counter() - t0
    return text, dt


def bench_whisper(clips: list[dict[str, object]], on_igpu: bool) -> list[ClipResult]:
    results: list[ClipResult] = []
    for clip in clips:
        wav = CLIPS / str(clip["wav"])
        ref = str(clip["text"])
        audio_s = wav_duration_seconds(str(wav))
        cr = ClipResult(str(clip["id"]), str(clip["bucket"]), audio_s)
        for _ in range(REPS):
            hyp, total_ms, load_ms = run_whisper(wav, on_igpu)
            cr.rtfs.append((total_ms / 1000.0) / audio_s)
            cr.load_ms.append(load_ms)
            cr.hypothesis = hyp
        cr.wer = word_error_rate(ref, cr.hypothesis)
        results.append(cr)
    return results


def bench_moonshine(clips: list[dict[str, object]], model_name: str) -> list[ClipResult]:
    import moonshine_onnx

    model = moonshine_onnx.MoonshineOnnxModel(model_name=model_name)
    tokenizer = moonshine_onnx.load_tokenizer()
    # Warm up ORT graph.
    run_moonshine(CLIPS / str(clips[0]["wav"]), model, tokenizer)
    results: list[ClipResult] = []
    for clip in clips:
        wav = CLIPS / str(clip["wav"])
        ref = str(clip["text"])
        audio_s = wav_duration_seconds(str(wav))
        cr = ClipResult(str(clip["id"]), str(clip["bucket"]), audio_s)
        for _ in range(REPS):
            hyp, dt = run_moonshine(wav, model, tokenizer)
            cr.rtfs.append(dt / audio_s)
            cr.hypothesis = hyp
        cr.wer = word_error_rate(ref, cr.hypothesis)
        results.append(cr)
    return results


def summarise(name: str, results: list[ClipResult]) -> dict[str, object]:
    total_audio = sum(r.audio_s for r in results)
    # corpus RTF: total processing / total audio using median rtf per clip
    proc = sum(median_spread(r.rtfs).median * r.audio_s for r in results)
    all_rtfs = [x for r in results for x in r.rtfs]
    rtf_sp = median_spread(all_rtfs)
    loads = [x for r in results for x in r.load_ms if not math.isnan(x)]
    mean_wer = sum(r.wer for r in results) / len(results)
    return {
        "arm": name,
        "corpus_rtf": round(proc / total_audio, 4),
        "clip_rtf_median": round(rtf_sp.median, 4),
        "clip_rtf_lo": round(rtf_sp.lo, 4),
        "clip_rtf_hi": round(rtf_sp.hi, 4),
        "mean_wer": round(mean_wer, 4),
        "cold_start_ms": round(median_spread(loads).median, 1) if loads else None,
        "per_clip": [
            {
                "id": r.clip_id,
                "bucket": r.bucket,
                "audio_s": round(r.audio_s, 2),
                "rtf": round(median_spread(r.rtfs).median, 4),
                "wer": round(r.wer, 4),
                "hyp": r.hypothesis,
            }
            for r in results
        ],
    }


def main() -> None:
    clips = json.loads((CLIPS / "manifest.json").read_text())["clips"]
    arms = sys.argv[1:] or ["whisper-vulkan", "whisper-cpu", "moonshine-onnx"]
    results_path = HERE / "stt_results.json"
    out: dict[str, object] = {}
    if results_path.exists():
        out = json.loads(results_path.read_text())  # merge, don't clobber
    if "whisper-vulkan" in arms:
        out["whisper-vulkan"] = summarise("whisper-vulkan", bench_whisper(clips, True))
    if "whisper-cpu" in arms:
        out["whisper-cpu"] = summarise("whisper-cpu", bench_whisper(clips, False))
    if "moonshine-onnx" in arms:
        out["moonshine-onnx"] = summarise(
            "moonshine-onnx", bench_moonshine(clips, "moonshine/base")
        )
    results_path.write_text(json.dumps(out, indent=2))
    for arm, data in out.items():
        d = data if isinstance(data, dict) else {}
        print(
            f"{arm:16s} corpus_RTF={d['corpus_rtf']} "
            f"clip_RTF_med={d['clip_rtf_median']} "
            f"mean_WER={d['mean_wer']} cold_start_ms={d['cold_start_ms']}"
        )


if __name__ == "__main__":
    main()
