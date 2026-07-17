"""Objective MOS-proxy scorer for the iGPU STT/TTS spike (gpumod-vkst).

Computes DNSMOS P.835 scores (SIG / BAK / OVRL, 1-5) for every generated TTS
WAV using the ``speechmos`` ONNX models on CPU. DNSMOS is a *non-intrusive*
quality predictor; it is a proxy, NOT a human MOS. The FINDINGS GO gate
(MOS >= 3.5) is evaluated against the OVRL proxy and flagged as requiring human
confirmation.

Each WAV is resampled to 16 kHz mono (DNSMOS's expected input) before scoring.
"""

from __future__ import annotations

import json
from pathlib import Path

import librosa
import numpy as np
from speechmos import dnsmos  # type: ignore[import-untyped]

HERE = Path(__file__).resolve().parent
AUDIO = HERE.parent / "audio"


def score_wav(path: Path) -> dict[str, float]:
    """Return DNSMOS SIG/BAK/OVRL/P808 for one WAV (resampled to 16 kHz)."""
    wav, _ = librosa.load(str(path), sr=16000, mono=True)
    wav = np.clip(np.asarray(wav, dtype=np.float32), -1.0, 1.0)
    result = dnsmos.run(wav, sr=16000)
    return {
        "ovrl": round(float(result["ovrl_mos"]), 3),
        "sig": round(float(result["sig_mos"]), 3),
        "bak": round(float(result["bak_mos"]), 3),
        "p808": round(float(result["p808_mos"]), 3),
    }


def main() -> None:
    scores: dict[str, dict[str, float]] = {}
    for wav in sorted(AUDIO.glob("*.wav")):
        scores[wav.name] = score_wav(wav)
        print(f"{wav.name:28s} OVRL={scores[wav.name]['ovrl']} SIG={scores[wav.name]['sig']}")
    # per-arm OVRL mean
    arms: dict[str, list[float]] = {}
    for name, s in scores.items():
        arm = name.split("_")[0]
        arms.setdefault(arm, []).append(s["ovrl"])
    summary = {arm: round(sum(v) / len(v), 3) for arm, v in arms.items()}
    out = {"per_wav": scores, "arm_ovrl_mean": summary}
    (HERE / "mos_results.json").write_text(json.dumps(out, indent=2))
    print("arm OVRL mean:", summary)


if __name__ == "__main__":
    main()
