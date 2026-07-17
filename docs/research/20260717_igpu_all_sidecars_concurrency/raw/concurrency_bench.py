"""Concurrency benchmark for the iGPU all-sidecars spike (gpumod-vkcc).

Answers the integration question the two sibling spikes (vkig embedding/rerank,
vkst STT/TTS) could not: can text **embedding + reranker + STT + TTS** run
*simultaneously* on the integrated Radeon 780M (Vulkan0) + CPU, inside the
~16.3 GiB shared-DDR5 budget and at acceptable latency, with the RTX 4090 left
entirely free for LLM generation?

Placement under test (the recommended stack from the sibling FINDINGS):
  * embedding  — Qwen3-Embedding-0.6B  Q8_0 on **Vulkan0** (llama-server :8210)
  * rerank     — bge-reranker-v2-m3    Q8_0 on **Vulkan0** (llama-server :8211)
  * STT        — whisper large-v3-turbo Q8_0 on **Vulkan0** (whisper-server :8212)
  * TTS        — Kokoro-82M ONNX on **CPU** (in-process)

The single Radeon 780M compute queue serialises concurrent Vulkan work, so the
core measurement is each service's throughput + tail latency **under concurrency
vs in isolation** (a degradation ratio). We also compare the "all-iGPU" STT
placement against an "iGPU + CPU split" that moves STT to Moonshine-CPU, freeing
the Vulkan queue for embedding + rerank.

Run under ``~/bin/audio-venv/bin/python`` (kokoro_onnx / moonshine_onnx /
requests / soundfile all resident there). The iGPU servers must already be up
and pinned to Vulkan0; this script only drives them and the CPU audio models.
"""

from __future__ import annotations

import json
import statistics
import sys
import threading
import time
import wave
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import requests

HERE = Path(__file__).resolve().parent
STT_CLIPS = HERE.parent.parent / "20260717_igpu_stt_tts" / "clips"
KOKORO_DIR = Path.home() / "bin" / "models" / "kokoro-onnx"

EMBED_URL = "http://127.0.0.1:8210/v1/embeddings"
RERANK_URL = "http://127.0.0.1:8211/v1/rerank"
WHISPER_URL = "http://127.0.0.1:8212/inference"

WINDOW_S = 12.0  # per-rep closed-loop window
REPS = 3  # repeats per phase (>= 3 per the benchmark protocol)

# A short spoken command clip (~2 s) used as the STT load + voice-RAG query.
STT_LOAD_CLIP = STT_CLIPS / "c01_short_time.wav"
# A fixed query + doc set for rerank + the voice-RAG turn.
RAG_QUERY = "how do I keep the 4090 free for language model generation?"
RAG_DOCS = [
    "Move the embedding and rerank sidecars onto the integrated Radeon 780M via Vulkan.",
    "Kokoro-82M text-to-speech runs comfortably in real time on the CPU with ONNX Runtime.",
    "The RTX 4090 should be reserved for large language model token generation.",
    "GGML_CUDA_NO_PINNED is set by default to avoid host-alloc driver hangs.",
    "A reranker reorders candidate documents by relevance to a query.",
    "The cat sat quietly on the warm windowsill all afternoon.",
    "Bread needs flour, water, salt and yeast, then time to rise.",
    "Quarterly revenue grew as the new product line shipped on schedule.",
    "Photosynthesis converts sunlight, water and carbon dioxide into glucose.",
    "The train departs from platform nine at a quarter past seven.",
]
RAG_ANSWER = (
    "To keep the graphics card free, run the embedding, reranking and speech "
    "recognition sidecars on the integrated processor, and speech synthesis on "
    "the main processor."
)
EMBED_TEXT = "stop the co-tenant service to free video memory before the benchmark"


def wav_seconds(path: Path) -> float:
    with wave.open(str(path), "rb") as w:
        return w.getnframes() / float(w.getframerate())


def pctl(xs: list[float], p: float) -> float:
    if not xs:
        return float("nan")
    s = sorted(xs)
    k = (len(s) - 1) * p
    lo = int(k)
    hi = min(lo + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (k - lo)


# --------------------------------------------------------------------------- #
# Single-request drivers (each returns wall seconds; raise on error).
# --------------------------------------------------------------------------- #
def embed_once(sess: requests.Session) -> float:
    t0 = time.perf_counter()
    r = sess.post(EMBED_URL, json={"input": EMBED_TEXT, "model": "q"}, timeout=60)
    r.raise_for_status()
    if len(r.json()["data"][0]["embedding"]) != 1024:
        raise RuntimeError("embedding dim != 1024")
    return time.perf_counter() - t0


def rerank_once(sess: requests.Session) -> float:
    t0 = time.perf_counter()
    r = sess.post(
        RERANK_URL,
        json={"query": RAG_QUERY, "documents": RAG_DOCS, "top_n": len(RAG_DOCS)},
        timeout=60,
    )
    r.raise_for_status()
    if not r.json().get("results"):
        raise RuntimeError("rerank returned no results")
    return time.perf_counter() - t0


def whisper_once(sess: requests.Session, clip: Path) -> float:
    t0 = time.perf_counter()
    with clip.open("rb") as fh:
        r = sess.post(
            WHISPER_URL,
            files={"file": (clip.name, fh, "audio/wav")},
            data={"temperature": "0", "response_format": "json"},
            timeout=120,
        )
    r.raise_for_status()
    if "text" not in r.json():
        raise RuntimeError("whisper returned no text")
    return time.perf_counter() - t0


class KokoroTTS:
    """Resident Kokoro-82M ONNX model (CPU). One synth per call."""

    def __init__(self) -> None:
        from kokoro_onnx import Kokoro

        self.k = Kokoro(str(KOKORO_DIR / "kokoro-v1.0.onnx"), str(KOKORO_DIR / "voices-v1.0.bin"))
        self.k.create("warm up", voice="af_heart", speed=1.0, lang="en-us")

    def synth(self, text: str) -> tuple[float, float]:
        """Return (gen_seconds, audio_seconds)."""
        t0 = time.perf_counter()
        samples, rate = self.k.create(text, voice="af_heart", speed=1.0, lang="en-us")
        return time.perf_counter() - t0, len(samples) / float(rate)


class MoonshineSTT:
    """Resident Moonshine-base ONNX model (CPU) for the split-placement arm."""

    def __init__(self) -> None:
        import moonshine_onnx  # type: ignore[import-untyped]

        self.m = moonshine_onnx
        self.model = moonshine_onnx.MoonshineOnnxModel(model_name="moonshine/base")
        self.tok = moonshine_onnx.load_tokenizer()

    def transcribe(self, clip: Path) -> tuple[str, float]:
        t0 = time.perf_counter()
        audio = self.m.load_audio(str(clip))
        toks = self.model.generate(audio)
        text = self.tok.decode_batch(toks)[0]
        return text, time.perf_counter() - t0


# --------------------------------------------------------------------------- #
# Closed-loop load generator: one client fires a driver back-to-back until the
# window elapses or a stop flag is set. Collects per-request wall seconds.
# --------------------------------------------------------------------------- #
def closed_loop(fn: Callable[[], float], window_s: float, stop: threading.Event) -> list[float]:
    lats: list[float] = []
    end = time.perf_counter() + window_s
    while time.perf_counter() < end and not stop.is_set():
        lats.append(fn())
    return lats


@dataclass
class Metric:
    """Aggregated per-service result for one phase."""

    name: str
    unit: str  # emb/s | docs/s | req/s | rtf
    throughput: float  # median across reps, in `unit`
    p50_ms: float
    p95_ms: float
    n: int
    rtf: float | None = None


@dataclass
class PhaseRecord:
    label: str
    t_start: float
    t_end: float
    metrics: dict[str, Metric] = field(default_factory=dict)


def _throughput(name: str, unit: str, lats: list[float], secs: float, ndocs: int) -> Metric:
    if unit in {"emb/s", "req/s"}:
        tp = len(lats) / secs if secs else 0.0
    elif unit == "docs/s":
        tp = (len(lats) * ndocs) / secs if secs else 0.0
    else:  # rtf handled by caller
        tp = 0.0
    return Metric(
        name=name,
        unit=unit,
        throughput=round(tp, 2),
        p50_ms=round(pctl(lats, 0.50) * 1000, 1),
        p95_ms=round(pctl(lats, 0.95) * 1000, 1),
        n=len(lats),
    )


# --------------------------------------------------------------------------- #
# Phase runners
# --------------------------------------------------------------------------- #
def run_service_reps(
    name: str,
    unit: str,
    fn: Callable[[], float],
    stop: threading.Event,
    ndocs: int = 1,
) -> Metric:
    """Run REPS windows of a single driver; aggregate throughput + latency."""
    all_lats: list[float] = []
    tps: list[float] = []
    for _ in range(REPS):
        lats = closed_loop(fn, WINDOW_S, stop)
        all_lats += lats
        if unit == "docs/s":
            tps.append((len(lats) * ndocs) / WINDOW_S)
        else:
            tps.append(len(lats) / WINDOW_S)
    m = _throughput(name, unit, all_lats, WINDOW_S * REPS, ndocs)
    m.throughput = round(statistics.median(tps), 2)
    return m


def phase_isolation(sess: requests.Session, kok: KokoroTTS, clip: Path) -> PhaseRecord:
    """Each service driven alone (others resident but idle) — the baseline."""
    rec = PhaseRecord("isolation", time.time(), 0.0)
    stop = threading.Event()
    rec.metrics["embedding"] = run_service_reps(
        "embedding", "emb/s", lambda: embed_once(sess), stop
    )
    rec.metrics["rerank"] = run_service_reps(
        "rerank", "docs/s", lambda: rerank_once(sess), stop, ndocs=len(RAG_DOCS)
    )
    audio_s = wav_seconds(clip)
    wl: list[float] = []
    for _ in range(REPS):
        wl += closed_loop(lambda: whisper_once(sess, clip), WINDOW_S, stop)
    rec.metrics["whisper_stt"] = Metric(
        "whisper_stt",
        "req/s",
        round(len(wl) / (WINDOW_S * REPS), 2),
        round(pctl(wl, 0.5) * 1000, 1),
        round(pctl(wl, 0.95) * 1000, 1),
        len(wl),
        rtf=round(statistics.median(wl) / audio_s, 3),
    )
    kl: list[float] = []
    kaudio = 0.0
    for _ in range(REPS):
        end = time.perf_counter() + WINDOW_S
        while time.perf_counter() < end:
            gen, kaudio = kok.synth(RAG_ANSWER)
            kl.append(gen)
    rec.metrics["kokoro_tts"] = Metric(
        "kokoro_tts",
        "req/s",
        round(len(kl) / (WINDOW_S * REPS), 2),
        round(pctl(kl, 0.5) * 1000, 1),
        round(pctl(kl, 0.95) * 1000, 1),
        len(kl),
        rtf=round(statistics.median(kl) / kaudio, 3),
    )
    rec.t_end = time.time()
    return rec


def _concurrent(
    label: str,
    drivers: dict[str, tuple[str, Callable[[], float], int]],
    audio_ctx: dict[str, float],
) -> PhaseRecord:
    """Drive several services simultaneously for REPS windows; aggregate each."""
    rec = PhaseRecord(label, time.time(), 0.0)
    agg: dict[str, list[float]] = {k: [] for k in drivers}

    def worker(
        nm: str, f: Callable[[], float], sink: dict[str, list[float]], ev: threading.Event
    ) -> None:
        sink[nm] = closed_loop(f, WINDOW_S, ev)

    for _ in range(REPS):
        stop = threading.Event()
        out: dict[str, list[float]] = {}
        threads = [
            threading.Thread(target=worker, args=(nm, f, out, stop))
            for nm, (_unit, f, _nd) in drivers.items()
        ]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        for nm in drivers:
            agg[nm] += out.get(nm, [])
    for nm, (unit, _f, nd) in drivers.items():
        lats = agg[nm]
        secs = WINDOW_S * REPS
        if unit in ("emb/s", "docs/s"):
            m = _throughput(nm, unit, lats, secs, nd)
        else:  # req/s + rtf for audio
            m = Metric(
                nm,
                "req/s",
                round(len(lats) / secs, 2),
                round(pctl(lats, 0.5) * 1000, 1),
                round(pctl(lats, 0.95) * 1000, 1),
                len(lats),
                rtf=round(statistics.median(lats) / audio_ctx[nm], 3)
                if lats and nm in audio_ctx
                else None,
            )
        rec.metrics[nm] = m
    rec.t_end = time.time()
    return rec


def phase_triad(sess: requests.Session, clip: Path) -> PhaseRecord:
    """embed + rerank + whisper concurrent on Vulkan0 (Kokoro idle)."""
    drivers: dict[str, tuple[str, Callable[[], float], int]] = {
        "embedding": ("emb/s", lambda: embed_once(sess), 1),
        "rerank": ("docs/s", lambda: rerank_once(sess), len(RAG_DOCS)),
        "whisper_stt": ("req/s", lambda: whisper_once(sess, clip), 1),
    }
    return _concurrent("triad_igpu", drivers, {"whisper_stt": wav_seconds(clip)})


def phase_full_igpu(sess: requests.Session, kok: KokoroTTS, clip: Path) -> PhaseRecord:
    """embed + rerank + whisper (Vulkan0) + Kokoro (CPU) all concurrent."""
    kaudio = {"v": 0.0}

    def kok_drv() -> float:
        gen, kaudio["v"] = kok.synth(RAG_ANSWER)
        return gen

    drivers: dict[str, tuple[str, Callable[[], float], int]] = {
        "embedding": ("emb/s", lambda: embed_once(sess), 1),
        "rerank": ("docs/s", lambda: rerank_once(sess), len(RAG_DOCS)),
        "whisper_stt": ("req/s", lambda: whisper_once(sess, clip), 1),
        "kokoro_tts": ("req/s", kok_drv, 1),
    }
    rec = _concurrent("full_all_igpu", drivers, {"whisper_stt": wav_seconds(clip)})
    if rec.metrics["kokoro_tts"].n and kaudio["v"]:
        rec.metrics["kokoro_tts"].rtf = round(
            (rec.metrics["kokoro_tts"].p50_ms / 1000) / kaudio["v"], 3
        )
    return rec


def phase_split(
    sess: requests.Session, kok: KokoroTTS, moon: MoonshineSTT, clip: Path
) -> PhaseRecord:
    """Split: embed + rerank (Vulkan0) + Moonshine STT (CPU) + Kokoro (CPU)."""
    audio_s = wav_seconds(clip)
    kaudio = {"v": 0.0}

    def kok_drv() -> float:
        gen, kaudio["v"] = kok.synth(RAG_ANSWER)
        return gen

    def moon_drv() -> float:
        _txt, dt = moon.transcribe(clip)
        return dt

    drivers: dict[str, tuple[str, Callable[[], float], int]] = {
        "embedding": ("emb/s", lambda: embed_once(sess), 1),
        "rerank": ("docs/s", lambda: rerank_once(sess), len(RAG_DOCS)),
        "moonshine_stt": ("req/s", moon_drv, 1),
        "kokoro_tts": ("req/s", kok_drv, 1),
    }
    return _concurrent("split_igpu_cpu", drivers, {"moonshine_stt": audio_s})


def phase_sweep(sess: requests.Session) -> dict[str, Any]:
    """Embedding concurrency sweep in isolation: 1/2/4 clients -> serialisation."""
    out: dict[str, Any] = {}

    def worker(idx: int, sink: dict[int, list[float]], ev: threading.Event) -> None:
        sink[idx] = closed_loop(lambda: embed_once(sess), WINDOW_S, ev)

    for c in (1, 2, 4):
        stop = threading.Event()
        agg: list[float] = []
        res: dict[int, list[float]] = {}
        threads = [threading.Thread(target=worker, args=(i, res, stop)) for i in range(c)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        for i in range(c):
            agg += res.get(i, [])
        out[str(c)] = {
            "clients": c,
            "emb_per_s": round(len(agg) / WINDOW_S, 2),
            "p50_ms": round(pctl(agg, 0.5) * 1000, 1),
            "p95_ms": round(pctl(agg, 0.95) * 1000, 1),
            "n": len(agg),
        }
    return out


def voice_rag_turn(sess: requests.Session, kok: KokoroTTS, clip: Path) -> dict[str, float]:
    """One end-to-end turn: STT -> embed -> rerank -> TTS. Returns per-stage ms."""
    t0 = time.perf_counter()
    with clip.open("rb") as fh:
        r = sess.post(
            WHISPER_URL,
            files={"file": (clip.name, fh, "audio/wav")},
            data={"temperature": "0", "response_format": "json"},
            timeout=120,
        )
    r.raise_for_status()
    query = r.json()["text"].strip()
    t1 = time.perf_counter()
    sess.post(EMBED_URL, json={"input": query, "model": "q"}, timeout=60).raise_for_status()
    t2 = time.perf_counter()
    sess.post(
        RERANK_URL, json={"query": query, "documents": RAG_DOCS, "top_n": 3}, timeout=60
    ).raise_for_status()
    t3 = time.perf_counter()
    kok.synth(RAG_ANSWER)
    t4 = time.perf_counter()
    return {
        "stt_ms": round((t1 - t0) * 1000, 1),
        "embed_ms": round((t2 - t1) * 1000, 1),
        "rerank_ms": round((t3 - t2) * 1000, 1),
        "tts_ms": round((t4 - t3) * 1000, 1),
        "total_ms": round((t4 - t0) * 1000, 1),
    }


def phase_voice_rag(sess: requests.Session, kok: KokoroTTS, clip: Path) -> dict[str, Any]:
    """Voice-RAG turn latency, idle vs under full-stack background load."""
    idle = [voice_rag_turn(sess, kok, clip) for _ in range(REPS)]

    stop = threading.Event()
    threads: list[threading.Thread] = []

    def bg_embed() -> None:
        while not stop.is_set():
            embed_once(sess)

    def bg_rerank() -> None:
        while not stop.is_set():
            rerank_once(sess)

    def bg_kok() -> None:
        while not stop.is_set():
            kok.synth(RAG_ANSWER)

    for f in (bg_embed, bg_rerank, bg_kok):
        t = threading.Thread(target=f)
        threads.append(t)
        t.start()
    try:
        loaded = [voice_rag_turn(sess, kok, clip) for _ in range(REPS)]
    finally:
        stop.set()
        for t in threads:
            t.join()

    def med(rows: list[dict[str, float]], key: str) -> float:
        return round(statistics.median(r[key] for r in rows), 1)

    keys = ["stt_ms", "embed_ms", "rerank_ms", "tts_ms", "total_ms"]
    return {
        "idle_median": {k: med(idle, k) for k in keys},
        "loaded_median": {k: med(loaded, k) for k in keys},
        "idle_raw": idle,
        "loaded_raw": loaded,
    }


def main() -> None:
    phases = sys.argv[1:] or ["iso", "triad", "full", "split", "sweep", "voicerag"]
    clip = STT_LOAD_CLIP
    sess = requests.Session()
    print(f"[{time.strftime('%H:%M:%S')}] loading CPU audio models …", flush=True)
    kok = KokoroTTS()
    out: dict[str, Any] = {"window_s": WINDOW_S, "reps": REPS, "phases": {}}
    results_path = HERE / "concurrency_results.json"
    if results_path.exists():
        out = json.loads(results_path.read_text())
        out.setdefault("phases", {})

    def save() -> None:
        results_path.write_text(json.dumps(out, indent=2))

    def record(rec: PhaseRecord) -> None:
        out["phases"][rec.label] = {
            "t_start": rec.t_start,
            "t_end": rec.t_end,
            "metrics": {
                k: {
                    "unit": m.unit,
                    "throughput": m.throughput,
                    "p50_ms": m.p50_ms,
                    "p95_ms": m.p95_ms,
                    "n": m.n,
                    "rtf": m.rtf,
                }
                for k, m in rec.metrics.items()
            },
        }
        save()
        print(f"[{time.strftime('%H:%M:%S')}] {rec.label}:", flush=True)
        for k, m in rec.metrics.items():
            extra = f" rtf={m.rtf}" if m.rtf is not None else ""
            print(
                f"    {k:14s} {m.throughput:8.2f} {m.unit:7s} p50={m.p50_ms}ms p95={m.p95_ms}ms n={m.n}{extra}"
            )

    if "iso" in phases:
        record(phase_isolation(sess, kok, clip))
    if "triad" in phases:
        record(phase_triad(sess, clip))
    if "full" in phases:
        record(phase_full_igpu(sess, kok, clip))
    if "split" in phases:
        print(f"[{time.strftime('%H:%M:%S')}] loading Moonshine (CPU) …", flush=True)
        moon = MoonshineSTT()
        record(phase_split(sess, kok, moon, clip))
    if "sweep" in phases:
        out["phases"]["embed_sweep"] = phase_sweep(sess)
        save()
        print(
            f"[{time.strftime('%H:%M:%S')}] embed_sweep: {json.dumps(out['phases']['embed_sweep'])}"
        )
    if "voicerag" in phases:
        vr = phase_voice_rag(sess, kok, clip)
        out["phases"]["voice_rag"] = vr
        save()
        print(
            f"[{time.strftime('%H:%M:%S')}] voice_rag idle={vr['idle_median']} loaded={vr['loaded_median']}"
        )
    print(f"[{time.strftime('%H:%M:%S')}] done -> {results_path}")


if __name__ == "__main__":
    main()
