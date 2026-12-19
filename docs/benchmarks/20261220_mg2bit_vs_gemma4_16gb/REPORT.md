# Fit-window report: Muse-Glimmer-1.5 (2-bit class) vs gemma4-12b-qat-mtp-q4 — 16 GB dGPU host (gpumod-ako5)

**Date:** 2026-12-19 · **Host:** the 16 GB dGPU desktop host (RTX 4060 Ti, 30 GB RAM) ·
**Driver:** nvdriver (`nvidia_rs`), stock `nvidia.ko` blacklisted ·
**Runtime:** llama.cpp v1.1.1 (b12977, commit 1579b0254), **built natively on this host** —
the previously transferred binary SIGILLs on this CPU (AVX-512 build vs AVX2 host) and all
nine arms of the first window died with `Illegal instruction` before any probe ran.

**Verdict: KEEP Gemma 4 12B QAT.** Zero bake-off-eligible arms — the pre-registered
PREREG.md rule (R1–R4) applied mechanically. The paired bake-off never ran.

## Method

Per quant (UD-IQ2_XXS, UD-Q2_K_XL, UD-IQ3_XXS — Q4_K_XL pre-excluded), the serving-shape
ladder A (2×262144) → B (2×131072) → C (1×262144) with direct `llama-server` launches
(mmap + lazy, ubatch 256, q8_0 KV, effort low, muse_default sampler). Gates per arm:
boot under nvdriver, journal `n_slots/n_ctx_slot/kv_unified`, needles 3/3 @ depth
0.1/0.5/0.9, 2-concurrent probe, VRAM peak, RSS peak. Isolation: flux-suspend reclaim
of the k3s gemma + ASR arms, restore to declared replicas, Xid watch (0 new Xids).
A whole-arm RSS watchdog (10 240 MiB operator cap) killed arms instead of flirting
with the OOM killer — it fired three times and the host never froze.

## Results (fit_table.tsv, abridged)

| Quant | Shape | Boot | VRAM peak / free | RSS peak | Needles | Conc2 |
|---|---|---|---|---:|---:|---|
| UD-IQ2_XXS | A (2×256k) | **RSS-cap breach** (10 303 MiB while loading) | 123 / — | — | n/a | n/a |
| UD-IQ2_XXS | B (2×128k) | OK | 15 811 / **569** | **10 569** | 3/3 | 2×200 |
| UD-Q2_K_XL | A/B/C | no-boot — `cudaMalloc failed: out of memory` (11 782 MiB weights buffer vs ~2 308 free) | 13 725 | — | n/a | n/a |
| UD-IQ3_XXS | A/C | no-boot — same VRAM alloc failure | 13 725 | — | n/a | n/a |
| UD-IQ3_XXS | B | **RSS-cap breach** (11 429 MiB) | 13 725 | — | n/a | n/a |

## Rule application (mechanical)

- **R1** (boots at declared ctx, needles 3/3): only UD-IQ2_XXS shape B passes.
- **R2** (≥ 1 000 MiB VRAM free AND RSS ≤ 10 240 MiB): **no arm passes.** The only
  booting arm leaves 569 MiB free and its warm RSS (needles prefill touches every
  mmap'd weight page) peaks at 10 569 MiB — over the operator's desktop cap.
- **R3/R4**: unreachable — no bake-off-eligible arm exists.
- 0 eligible → **KEEP Gemma 4 12B QAT** (k3s stack unchanged), line closed.

## Caveats

- RSS peaks are **warm-cache** numbers (post-prefill). An idle server is far cheaper,
  but the cap must hold for the real warm workload, so the warm number is the bar.
- The operator's preferred shape — **256k × 2 concurrent** — is not reachable on this
  card with any Glimmer-1.5 GGUF quant that fits. Closing the shape requires a smaller
  model class or more VRAM.
- Two harness bugs were found and fixed during the window (both committed): the
  2-concurrent probe's bare `wait` also waited on the server background job and
  stalled the arm after its probes completed; the original RSS watchdog only ran
  during the boot poll, which is how the first (aborted, pre-fix) window froze the
  host on 2026-12-19 (~23:45 OOM; hard reboot; gemma pod + flux restored clean).
- Needle artifacts (`needles_*.jsonl`), journal lines and per-arm server logs are
  committed next to this report; `verdict.md` holds the same rule application in
  short form.

## Next

- gpumod-97ig (muse-inference runtime) remains the open alternative for the
  quality question — this report closes only the llama.cpp GGUF ladder on this host.
