# Muse-Glimmer-1.5-30B (UD-Q4_K_XL) screen vs qwen38-27b-pi — coding + AgentWorld (RTX 4090 eGPU, 2026-12-19)

Ticket: **gpumod-9gci** (spike). Question: should the coding-agent model
`qwen38-27b-pi-q4xl-mtp` (pi, KEEP winner of 20261204/20261205) be replaced by
`unsloth/Muse-Glimmer-1.5-30B-GGUF` UD-Q4_K_XL (Meta, dense 29.6B, 1M ctx,
text-only here)?

**Verdict: ADOPT-candidate `mg15-q4xl-low` — see [verdict.md](verdict.md).**
The effort-low arm is the only screen-eligible arm under the pre-registered rule
(25/25 coding AND AgentWorld ≥ 37.5 AND fit); the xhigh arm fails 25/25 (real
SyntaxError, 81.7 s Tc). Production is not flipped by a screen: a C6b-style
final run (15 iterations) is the promotion gate — follow-up ticket filed.

| | pi (stored, 20261205)¹ | MG xhigh | MG low |
|---|---:|---:|---:|
| Coding (5 iters) | 97.0 (24/25)¹ | 95.0 (24/25) | **100.0 (25/25)** |
| Tc coding | 5.38 s | 81.73 s | 10.54 s |
| TTFT coding | 744 ms | 143 ms | **86 ms** |
| Decode coding | 69 t/s | 55 t/s | 56 t/s |
| Prefill (AW prompts) | 1146 t/s | 2247 t/s | **2259 t/s** |
| Mean gen tokens, coding | 364 | 4494 | 590 |
| AgentWorld (n=14) | 47.5 | **59.6** | 53.6 |
| Ta AgentWorld | 36.0 s | 68.6 s | **31.2 s** |
| ctx / peak VRAM | 163840 / 22938 MiB | 131072 / 15956 MiB | 131072 / 15966 MiB |

¹ Stored grade; gpumod-ckpk erratum (really 25/25 under fence-v2). Stored results
are never re-scored in place. The MG arms ran fence-v2 — the grader mismatch is
annotated in the verdict; the rule anticipated it (25/25 required of challengers).

## Stages

| Stage | Artifact |
|---|---|
| Pre-registration (committed before first artifact, 4463565) | [PREREG.md](PREREG.md) |
| Model registration + presets (8dadba6) | `presets/llm/mg15-q4xl-{xhigh,low}.yaml` |
| Smoke: template + reasoning_effort kwarg verified, needles 3/3 @131072, VRAM peak 15954 MiB → presets to measured numbers (02e9dd6) | [smoke/](smoke/), `artifacts/isolation_log_smoke.txt` |
| Screen: 2 arms × (coding 5×L1–L5 + AgentWorld n=14, judge claude -p opus) | [REPORT.md](REPORT.md), `result_*.json`, `charts/` |
| Verdict (rule applied mechanically) | [verdict.md](verdict.md) |

## Protocol

- Serving: llama.cpp v1.1.1, UD-Q4_K_XL (sha256 638bff03…84fa), text-only (no
  mmproj), ctx 131072 (q8_0 K/V), sampler `muse_default` = Meta's published
  defaults (temp 1.0, top_p 0.95, top_k 64) sent per-request; reasoning effort
  xhigh/low server-side via `--chat-template-kwargs`.
- Isolation: eGPU link-integrity PASS (0 bad bytes) before GPU work; mode blank +
  llama-swap + both code-mode members blocked (RefuseManualStart, refused-start
  check); per-arm contamination watchdog (0 CONTAMINATION); restore verified
  (:7140 and :7145 /health 200).
- Baseline pi: stored 20261205 screen JSONs — not re-served.

## Erratum (additive, gpumod-ztvm — 2026-12-19)

Follow-up ticket gpumod-ztvm extended this report with a 1M-context window in
`smoke/1m/` (nothing above was edited): **Muse-Glimmer-1.5 fits 1M context on
the 24 GB card** — needles 3/3 found at depth 0.1/0.5/0.9 @1048576, peak
23380 MiB (1184 MiB free) at `--ubatch-size 256` (default ubatch OOMs the
~2.1 GiB pp buffer; prefill costs speed: ~461 t/s, ~38 min per 1M prompt). The
concurrency variant `mg15-q4xl-low-4x256k` (4 × 262144 slots, `kv_unified
'false'` confirmed) peaks 23134 MiB with 3/3 needles at slot ctx 262144. The
`mg15-q4xl-low-1m` id is routed through llama-swap :7140 (on-demand member;
evidence `smoke/1m/routing_evidence.md`). Caveat: a 902 MiB driver Reserved
bucket currently leaves 23649 usable, so both presets declare measured peaks
without the +300 sizing margin — clearable via `sudo nvidia-smi --gpu-reset`.
