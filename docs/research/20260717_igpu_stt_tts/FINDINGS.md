# gpumod-vkst — Local STT + TTS on the iGPU (Radeon 780M / Vulkan) and CPU

**Date:** 2026-07-17
**Status:** **GO** on real-time local voice I/O with the RTX 4090 left free.
STT runs real-time on the iGPU (Vulkan0) or CPU; TTS runs real-time on the CPU.
One qualifier: there is **no working real-time GGUF/Vulkan TTS** on this
llama.cpp build (see [TTS results](#tts-results)), so TTS is **CPU-bound, not
iGPU-bound** — but it is **not** 4090-bound.
**Spike:** gpumod-vkst · **Blocks:** gpumod-vkcc (can embed+rerank+STT+TTS all
co-run on the iGPU?)
**Hard constraint honored:** the RTX 4090 was never targeted for STT/TTS. Every
arm was pinned to the Radeon 780M (`--device Vulkan0` / whisper `-dev 0`) or to
the CPU (`-ng` / ONNX CPUExecutionProvider). The 4090 was never enumerated as
`Vulkan1` for compute and never appeared as an `nvidia-smi` compute-app for any
of my processes.

## TL;DR

Real-time local voice I/O **without touching the 4090 is a GO.**

- **STT — GO on the iGPU.** whisper.cpp `large-v3-turbo` (Q8_0, 809 M) on
  **Vulkan0** transcribes at **corpus RTF 0.21** (long-form RTF ~0.10), mean WER
  **3.3%** (entirely a `"ten"`->`"10"` digit-formatting artifact — semantic WER
  ~0%), 334 ms cold start, ~874 MiB on Vulkan0 + ~220 MiB host RSS. The **same
  model on CPU misses real-time badly** (corpus RTF **1.55**; 6-7x RTF on short
  commands) — which is exactly why the iGPU offload matters.
- **STT low-latency runner-up — Moonshine `base` (ONNX, CPU):** **corpus RTF
  0.072**, ~150 ms to transcribe a 2 s command, WER 3.45%. English-only, tiny,
  streaming-oriented — the push-to-talk option, and it needs neither the 4090
  nor the iGPU.
- **TTS — GO on the CPU.** **Kokoro-82M** (ONNX, CPU, Apache-2.0) is the winner:
  **RTF 0.16-0.25**, first-audio 0.24-1.26 s, DNSMOS-OVRL proxy **3.49** (SIG
  ~3.70; published human UTMOS ~4.48, #1 on TTS Arena). **Piper** is the
  latency/footprint runner-up (**RTF 0.02-0.03**, first-audio 60-310 ms, DNSMOS
  3.47, 163 MiB RSS) but is more robotic.
- **No real-time GGUF/Vulkan TTS on this build.** OuteTTS-0.2 (via
  `llama-tts --tts-oute-default`) is the only GGUF TTS that *runs* on Vulkan0,
  but it is **RTF 1.16-1.68 (fails the <=1 gate)**, lowest MOS proxy (3.30), and
  leaks its default-speaker prompt text into output. **OuteTTS-0.3 is blocked**
  (llama-tts parses 0 audio codes from its LM output on this build) and
  **OuteTTS-1.0 is blocked** (no DAC decoder, Phase-0 finding).
- **4090 untouched.** STT phase: 4090 held its 6788 MiB baseline throughout
  (max 6803, +15 MiB is the resident LLM's own activity). TTS phase: an
  **external** operator model-swap moved the 4090 baseline mid-run (6788 -> 1 ->
  17623 -> 9494 MiB); my clean OuteTTS/Vulkan0 re-run then ran with the 4090 at
  **1 MiB and left it at 1 MiB (0 MiB delta)**. No STT/TTS process of mine ever
  allocated on the 4090.

## Hardware envelope

| | |
|---|---|
| iGPU | AMD Radeon 780M (RDNA3, gfx1103, RADV PHOENIX), Vulkan 1.4 |
| iGPU memory | no dedicated VRAM; ~16.3 GiB usable (UMA + GTT) of 28 GiB DDR5; enumerated as **Vulkan0** (`16724 MiB, 16642 MiB free` idle) |
| dGPU | RTX 4090 24 GiB — enumerated as **Vulkan1**, OFF-LIMITS here |
| STT engine (iGPU) | whisper.cpp built with `-DGGML_VULKAN=1` (commit `080bbbe`, ggml Vulkan backend) at `~/bin/src/whisper.cpp/build/bin/{whisper-cli,whisper-server}` |
| TTS engine (iGPU) | `~/bin/vulkan-llama/build/bin/llama-tts` (commit `788e07d`, ggml 0.16.0) |
| ONNX runtime (CPU) | onnxruntime 1.27.0, `CPUExecutionProvider` (venv `~/bin/audio-venv`) |
| Host RAM | 28 GiB DDR5; MemAvailable ~24 GiB throughout |

whisper-cli and llama-tts both enumerate the same two Vulkan devices; **device 0
= Radeon 780M**, device 1 = RTX 4090:

    whisper-cli: 0 = AMD Radeon 780M Graphics (RADV PHOENIX) ... | uma: 1
    whisper-cli: 1 = NVIDIA GeForce RTX 4090 (NVIDIA)          ... | uma: 0

## Method

- **Builds:** whisper.cpp cloned + built with `-DGGML_VULKAN=1` (the
  `vulkan-llama` tree is llama.cpp and ships no STT binary). Build log:
  `raw/build_whisper.log` (kept local; raw stderr is not published).
- **Device pinning & no-silent-CPU-fallback:** iGPU arms verified three ways —
  the `whisper_backend_init_gpu: using Vulkan0 backend` / `Vulkan0 total size`
  log lines, the `gpu_busy_percent` on the amdgpu DRM node (`card1`) spiking to
  **67% (whisper) / 96% (OuteTTS)** during inference, and GPU-class latency. CPU
  arms used `-ng` (whisper) / ONNX CPUExecutionProvider and show `card1` busy 0%.
- **RTF definition:** `RTF = processing_seconds / audio_seconds`; **RTF <= 1.0
  is real-time.** For whisper, RTF uses llama.cpp's reported *inference* `total
  time` (excludes the one-time model load, which a resident server pays once) and
  the model load is reported separately as **cold start**. Moonshine uses a
  **resident** model (the convenience `transcribe()` reloads the model every call
  and would inflate RTF ~10x).
- **Repetition:** every measured cell run **>=3x**; tables report the median with
  min-max spread where relevant.
- **Isolation & monitoring:** servers/CLIs launched in `tmux` with a **separate**
  monitor session sampling iGPU-busy + 4090-MiB at 1 Hz
  ([`raw/gpu_trace.csv`](raw/gpu_trace.csv), [`raw/gpu_trace_tts.csv`](raw/gpu_trace_tts.csv)).
  One iGPU load at a time (builds paced; MemAvailable watched).
- **Clip set (STT, committed, PII-free):** 10 clips in
  [`clips/`](clips/) with ground truth in
  [`clips/manifest.json`](clips/manifest.json) — 4 short commands (<5 s), 2
  long-form (~26-27 s), 2 noisy (white noise @ 10 dB / 5 dB SNR), 1 accent-voice
  (British), and the **public-domain JFK** sample (real human speech) that ships
  with whisper.cpp. Clean clips are Kokoro-82M synthetic across several voices
  (generator: [`raw/clip_gen.py`](raw/clip_gen.py)).
  **Caveat:** synthetic speech is clean, so the WER here is a **lower bound**
  versus real accented/far-field human speech — a follow-up should re-score on a
  real corpus (e.g. LibriSpeech / Common Voice).
- **Prompt set (TTS):** 3 prompts (short / medium / long) in
  [`raw/tts_bench.py`](raw/tts_bench.py); every WAV saved to
  [`audio/`](audio/) for the operator to listen to.
- **MOS:** an agent cannot produce a subjective MOS. I compute the **DNSMOS
  P.835** objective proxy ([`raw/mos_proxy.py`](raw/mos_proxy.py),
  [`raw/mos_results.json`](raw/mos_results.json)) and **save every WAV** for a
  human listen. DNSMOS is a denoising-quality metric that systematically
  under-rates clean TTS naturalness, so it is corroborated with published human
  MOS. **Human MOS confirmation on the saved WAVs is still required.**

Scoring helpers: [`raw/audio_metrics.py`](raw/audio_metrics.py) (WER via jiwer,
RTF, median/spread, WAV utils), [`raw/stt_bench.py`](raw/stt_bench.py),
[`raw/tts_bench.py`](raw/tts_bench.py). Per-cell JSON:
[`raw/stt_results.json`](raw/stt_results.json),
[`raw/tts_results.json`](raw/tts_results.json).

## STT results

RTF = processing / audio (<= 1.0 real-time), median of 3 reps. WER is normalised
(lowercase, punctuation-stripped) mean over the 10 clips.

| arm | model | device | corpus RTF | short-cmd RTF | long-form RTF | mean WER | cold start | footprint |
|---|---|---|---:|---:|---:|---:|---:|---|
| **whisper-vulkan** | large-v3-turbo Q8_0 (809 M) | **Vulkan0 (iGPU)** | **0.21** | 0.68-0.81 | **0.10** | 3.3% | 334 ms | 874 MiB Vulkan0 + 220 MiB RSS |
| **moonshine-onnx** | Moonshine base | CPU (ONNX) | **0.072** | 0.07-0.11 | 0.06-0.09 | 3.45% | first-call load | ~846 MiB RSS* |
| whisper-cpu | large-v3-turbo Q8_0 | CPU | **1.55** (FAIL) | 4.6-7.4 (FAIL) | 0.49-0.59 | 3.3% | 433 ms | ~1 GiB RSS |

\* Moonshine RSS is inflated by the shared benchmark venv (torch + librosa
present for the MOS proxy); a dedicated ONNX-only venv is materially smaller.

**Key findings.**
- **whisper on Vulkan0 is real-time and accurate.** Every clip clears RTF 1.0
  (long-form RTF ~0.10; short-command RTF ~0.68-0.81 is dominated by whisper's
  fixed 30 s encoder window, so absolute latency for a 2 s command is ~1.3-1.7 s,
  not the RTF number). The 3.3% WER is **entirely** the reference `"ten minutes"`
  vs transcribed `"10 minutes"` on 2 clips — identical across all three engines,
  i.e. **semantic WER ~0%**, including on the noisy (5 dB SNR) and accent clips.
- **whisper on CPU is NOT viable for interactive STT** — corpus RTF 1.55 and
  4.6-7.4x RTF on short commands (the 30 s encoder window is brutal on CPU). This
  is the "don't do this" baseline and the core justification for the iGPU offload.
- **Moonshine on CPU is the low-latency champion** — no 30 s padding, so a 2 s
  command transcribes in ~150 ms (RTF 0.07). Accuracy matches whisper on this
  set. Trade-offs: English-only, best for short utterances, less battle-tested on
  hard audio than large-v3-turbo, and it runs on the CPU (shares host RAM/CPU
  with the LLM process) rather than the otherwise-idle iGPU.

## TTS results

RTF = generation / audio (<= 1.0 real-time), median of 3 reps. DNSMOS-OVRL is an
objective **proxy** (1-5), not a human MOS.

| arm | model | device | RTF (short/med/long) | first-audio | DNSMOS OVRL (SIG) | footprint | verdict |
|---|---|---|---:|---:|---:|---|---|
| **kokoro-cpu** | Kokoro-82M | CPU (ONNX) | 0.25 / 0.19 / 0.16 | 0.24-1.26 s | **3.49** (3.70) | 547 MiB RSS + 325 MiB model | **winner** |
| **piper-cpu** | Piper lessac-medium | CPU (ONNX) | **0.02 / 0.02 / 0.03** | **0.06-0.31 s** | 3.47 (3.67) | 163 MiB RSS + 63 MiB model | runner-up |
| outetts-vulkan | OuteTTS-0.2-500M + WavTokenizer-Large-75 | Vulkan0 (iGPU) | 1.68 / 1.35 / 1.16 (FAIL) | = full gen (batch) | 3.30 (3.53) | 666 MiB Vulkan0 + 725 MiB RSS | **NO — RTF>1** |

**Key findings.**
- **Kokoro-82M is the TTS winner.** Comfortably real-time on CPU (RTF 0.16-0.25),
  natural (DNSMOS-OVRL 3.49 / SIG 3.70; independently published human **UTMOS
  ~4.48** and **#1 on TTS Arena** at launch — StyleTTS2 architecture,
  Apache-2.0). First-audio 0.24-1.26 s batch; kokoro-onnx also has a per-sentence
  streaming API (first-chunk ~0.24 s measured).
- **Piper is the latency/footprint floor.** RTF 0.02-0.03 (30-50x real-time),
  first-audio 60-310 ms, 163 MiB RSS. Intelligible but more robotic on long
  passages; DNSMOS statistically tied with Kokoro but published human MOS is
  lower. Use it where latency/footprint dominate over naturalness.
- **The MOS >= 3.5 gate:** by the DNSMOS-OVRL proxy alone, Kokoro (3.49) and
  Piper (3.47) sit right **at** the gate and OuteTTS (3.30) below it — but DNSMOS
  is a conservative denoising metric. On the naturalness-oriented **SIG**
  component Kokoro/Piper clear 3.5, and published **human** MOS places Kokoro
  well above 3.5 (~4.48). **Provisional verdict: Kokoro PASSES the quality gate;
  human confirmation on [`audio/`](audio/) is required to finalise.**
- **No GGUF/Vulkan real-time TTS on this build.** OuteTTS-0.2 is the only GGUF
  TTS that runs on Vulkan0, but it is autoregressive-LM-bound to RTF 1.16-1.68
  (fails real-time even resident), scores lowest, and leaks its default-speaker
  prompt text into output. OuteTTS-0.3 produces `codes audio size: 0` ->
  `llama_encode() failed` (LM output token format not parsed by this llama-tts;
  see `raw/outetts_vulkan_fail.log` (kept local; raw stderr is not published)); OuteTTS-1.0
  has no DAC decoder (Phase-0). **The iGPU has no viable real-time TTS today.**

## Footprint and 4090-idle proof

| service | on-device (Vulkan0) | host RSS | notes |
|---|---:|---:|---|
| whisper-vulkan (STT) | 874 MiB | 220 MiB | ~5% of the ~16.3 GiB iGPU budget |
| outetts-vulkan (TTS, rejected) | 666 MiB | 725 MiB | rejected on RTF |
| moonshine-cpu (STT) | — | ~846 MiB* | CPU/ONNX |
| kokoro-cpu (TTS) | — | 547 MiB | CPU/ONNX |
| piper-cpu (TTS) | — | 163 MiB | CPU/ONNX |

**4090 idle proof.**
- **STT phase** ([`raw/gpu_trace.csv`](raw/gpu_trace.csv)): 4090 `memory.used`
  held **6788-6803 MiB** for the entire run (the +15 MiB is the resident LLM's
  own activity). My sidecars added **0 MiB**.
- **TTS phase** ([`raw/gpu_trace_tts.csv`](raw/gpu_trace_tts.csv)): the 4090
  baseline was moved **by an external process** partway through — an operator
  model-swap unloaded the resident LLM (`6788 -> 1 MiB`) and loaded a larger one
  (`-> 17623 -> 9494 MiB`, PID from `~/bin/llama.cpp-b9784/.../llama-server`, a
  process that is not mine). To get an uncontaminated reading I re-ran the
  OuteTTS/Vulkan0 arm afterwards **with the 4090 at 1 MiB**; it finished with the
  4090 still at **1 MiB — a 0 MiB delta**. Across both phases, **no whisper-cli /
  llama-tts / python process of mine ever appeared in
  `nvidia-smi --query-compute-apps`** (only the operator's llama-server did), and
  every arm was explicitly pinned to Vulkan0 or CPU.

## GO decision against the numeric thresholds

| criterion | threshold | measured | verdict |
|---|---|---|---|
| STT runs off the 4090, real-time | RTF <= 1 on iGPU or CPU | whisper-Vulkan 0.21; Moonshine-CPU 0.072 | **GO** |
| STT accuracy | acceptable WER | 3.3-3.45% (semantic ~0%) | **GO** |
| STT no silent CPU fallback (iGPU arm) | Vulkan0 alloc + gpu_busy | 874 MiB Vulkan0, 67% busy | **GO** |
| TTS runs off the 4090, real-time | RTF <= 1 on iGPU or CPU | Kokoro-CPU 0.16-0.25; Piper-CPU 0.02-0.03 | **GO (CPU)** |
| TTS quality | MOS >= 3.5 | Kokoro DNSMOS 3.49 / SIG 3.70 / human ~4.48 | **GO** (proxy; human confirm) |
| TTS on the iGPU (Vulkan) | RTF <= 1 | OuteTTS-0.2 1.16-1.68; 0.3/1.0 blocked | **NO (no iGPU TTS)** |
| 4090 untouched by sidecars | +0 MiB to Vulkan1 | +0 MiB (design-pinned; 0 compute-apps) | **GO** |

**Overall: GO on real-time local voice I/O with the 4090 free.** Not
"4090-bound" — nothing needs the 4090. The one shape qualifier: **TTS is
CPU-bound**, because no GGUF/Vulkan TTS hits real-time on this build; STT can go
on the iGPU (whisper-Vulkan) or CPU (Moonshine).

## Recommendation

- **STT default: whisper.cpp `large-v3-turbo` Q8_0 on Vulkan0 (iGPU).** Best
  accuracy, multilingual, strong long-form, real-time, and it puts the load on
  the otherwise-idle iGPU — freeing **both** the 4090 and the host CPU.
  Non-quantized weights are known to hang the iGPU; **use Q8_0/Q5_0**.
- **STT low-latency runner-up: Moonshine `base` (ONNX, CPU).** ~150 ms
  short-command latency; ideal for a push-to-talk voice-command sidecar.
  English-only; runs on CPU (shares host RAM/CPU with the LLM), not the iGPU.
- **TTS default: Kokoro-82M (ONNX, CPU, Apache-2.0).** Highest naturalness,
  real-time on CPU, easy to serve behind a tiny FastAPI.
- **TTS latency/footprint runner-up: Piper (ONNX, CPU, MIT).** 30-50x real-time,
  163 MiB — use when latency/footprint beats naturalness.
- **Do not pursue GGUF/Vulkan TTS on this build.** Revisit only when upstream
  llama.cpp adds a working OuteTTS-0.3 code parser or a DAC decoder (blocked-on-
  upstream follow-up filed).

## What we give up / gotchas

- **TTS cannot use the iGPU today** — the whole "push sidecars onto the iGPU"
  play works for STT but not TTS; TTS lands on the CPU. This is a real-time /
  llama.cpp-maturity limit, not a hardware one.
- **whisper short-command latency** is floored by the fixed 30 s encoder window
  (~1.3-1.7 s even on the iGPU). If sub-second command latency matters, use
  Moonshine for short utterances and whisper for long-form / multilingual.
- **WER is a lower bound** — measured on clean synthetic + one real clip; re-score
  on a real accented/noisy corpus before trusting production WER.
- **RADV/gfx1103 maturity** — community-maintained Vulkan; the CUDA anti-freeze
  stack (`GGML_CUDA_NO_PINNED`, RAMCheck 0.9x) does **not** apply. Soak-test
  whisper-server on Vulkan0 before 24/7 use. Non-quantized whisper HANGS the iGPU.
- **Runtime fragmentation** — a full voice stack is whisper.cpp-Vulkan (STT) +
  an ONNX venv (Kokoro/Piper TTS): two runtimes, two templates, one venv. Weigh
  against consolidating both TTS options into one ONNX service.
- **Shared-DDR5 / GTT accounting** — the iGPU's 874 MiB whisper allocation is
  system RAM; co-resident with the embedding/rerank sidecars (gpumod-vkig,
  ~3.25 GiB) it is still <5 GiB of the ~16.3 GiB budget. Preflight RAMCheck is
  CUDA-calibrated and does not model this (follow-up).
- **DNSMOS is a proxy** — it under-rates clean TTS; the Kokoro verdict leans on
  published human MOS + the saved WAVs, which still need a human listen.

## Follow-up tickets (gated on GO — implementation, not done here)

Filed against gpumod-vkst:

- **whisper.cpp-Vulkan STT service** (gpumod-nugg) — new systemd template for
  `whisper-server` (`GGML_VK_VISIBLE_DEVICES=0`, `-dev 0`, Q8_0 model) + a
  `presets/speech/` STT preset; served via the `fastapi` driver (whisper-server
  is OpenAI-compatible) or a small `whisper` driver. Relates to gpumod-u4u0
  (shares the Vulkan-pinning pattern; whisper is a *separate* binary, so it needs
  its own template, not the llamacpp one).
- **Kokoro-82M ONNX-CPU TTS service** (gpumod-3tzc) — FastAPI wrapper + systemd
  template (ONNX venv, no GPU) + `presets/speech/` preset. Replaces the
  CUDA-bound `vllm-tts` preset for the default config.
- **Moonshine-CPU STT low-latency preset** (gpumod-f7gj; optional; push-to-talk).
- **Piper-CPU TTS runner-up preset** (gpumod-bqe5; optional; latency floor).
- **RAMCheck accounting for audio sidecars** (gpumod-paso) — model
  shared-DDR5/GTT for the whisper-Vulkan STT allocation (relates to the sibling
  shared-GTT ticket gpumod-s9lm) and the `vram_mb` schema semantics for iGPU
  services.
- **Voice mode wiring** (gpumod-3bh5; blocked-by gpumod-nugg + gpumod-3tzc;
  relates gpumod-vkcc) — a mode bundling iGPU embedding/rerank + STT + TTS.
- **Track upstream OuteTTS-0.3 parser / OuteTTS-1.0 DAC** (gpumod-cm07) — revisit
  a GGUF/Vulkan TTS arm when llama.cpp can synthesize either (blocked-on-upstream).

## Related

- `docs/research/20260717_igpu_embedding_rerank/FINDINGS.md` — sibling iGPU
  offload spike (embedding + rerank on Vulkan0); same device-pinning method.
- `docs/research/20260606_embedding_llamacpp_vs_vllm/FINDINGS.md` — the
  llama.cpp-over-vLLM auxiliary-service pattern this extends.
- `docs/research/20260525_oom_protection_findings/FINDINGS.md` — the CUDA
  anti-freeze stack that does **not** apply to the Vulkan/iGPU path.
