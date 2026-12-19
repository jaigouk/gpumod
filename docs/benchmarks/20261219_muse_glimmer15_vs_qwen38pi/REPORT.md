# Muse-Glimmer-1.5-30B (UD-Q4_K_XL) screen vs qwen38-27b-pi-q4xl-mtp: coding (L1-L5, 5 iters) + AgentWorldBench (RTX 4090 eGPU, Gen1)

## TL;DR

| Model | Coding | σ | Min/Max | 95% CI | TPS | AgentWorld | VRAM idle | GGUF | Verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| mg15-q4xl-xhigh | 95.0 | 11.18 | 75/100 | [81.1, 108.9] | 55.2 | 59.6 | 15947 MB | 14.6 GB | REJECT · 24/25 (R1 fail) · Tc ×15 pi |
| mg15-q4xl-low | 100.0 | 0.00 | 100/100 | [100.0, 100.0] | 56.0 | 53.6 | 15953 MB | 14.6 GB | ADOPT-candidate · 25/25 ✓ · AW 53.6 ≥ bar 37.5 · Tc 10.5 s — final run filed (gpumod-ysa9) |
| qwen38-27b-pi-q4xl-mtp-nb | 97.0 | 6.71 | 85/100 | [88.7, 105.3] | 69.1 | 47.5 | 22958 MB | 16.4 GB | BASELINE · KEEP incumbent (stored 20261205) |

## Verdict

# Verdict: Muse-Glimmer-1.5-30B (UD-Q4_K_XL) vs qwen38-27b-pi-q4xl-mtp

## Summary

**Verdict: ADOPT-candidate `mg15-q4xl-low` (Muse-Glimmer-1.5-30B UD-Q4_K_XL, effort
low) — the only screen-eligible arm. A final-run ticket is filed; production is
NOT flipped by this screen.**

**Rule (pre-registered in PREREG.md, commit 4463565, before the first result
artifact):** an arm is screen-eligible iff R1 = 25/25 coding levels AND
R2 = AgentWorld ≥ 37.5 (AW(pi) 47.5 − 10, from the stored
`20261205_.../screen/result_agentworld_qwen38-27b-pi-q4xl-mtp-nb.json`) AND
R3 = ctx ≥ 131072 served, needles found at 0.1/0.5/0.9, ≥ 1000 MiB VRAM free.
≥ 1 eligible arm → ADOPT-candidate (highest coding mean, ties → AW → Tc);
0 → KEEP pi, final run skipped (futility stop).

**Outcome per rule:** `mg15-q4xl-low` passes R1 (25/25, mean 100), R2 (53.57 ≥
37.5) and R3 (ctx 131072, needles 3/3 in smoke at the served ctx, peak 15966 MiB
→ 8598 MiB free). `mg15-q4xl-xhigh` fails R1 (24/25: iter 3 L1 "SyntaxError in
generated code" under fence-v2/first_python — a genuine model error, not the
gpumod-ckpk extractor artefact) but passes R2 (59.64) and R3. Exactly one
eligible arm → ADOPT-candidate `mg15-q4xl-low`; no tie-break needed.

| Metric | pi (stored, 20261205) | MG-1.5 xhigh | MG-1.5 low |
|---|---:|---:|---:|
| Coding (L1–L5, 5 iterations) | 97.0 | 95.0 | **100.0** |
| Levels passed | 24/25 stored¹ | 24/25 | **25/25** |
| PASS all coding (25/25) | no (stored)¹ | no | **yes** |
| Tc coding (s) | 5.38 | 81.73 | **10.54** |
| TTFT, coding (ms) | 744 | 143 | 86 |
| Decode, coding (t/s) | 69.1 | 55.2 | 56.0 |
| Prefill, AgentWorld (t/s) | 1146 | 2247 | **2259** |
| Mean generated tokens, coding | 364 | 4494 | 590 |
| AgentWorld (n = 14) | 47.5 | **59.64** | 53.57 |
| Ta AgentWorld (s) | 36.01 | 68.62 | **31.18** |
| Context / VRAM peak | 163840 / 22938 MiB | 131072 / 15956 MiB | 131072 / 15966 MiB |
| VRAM free | ~1626 MiB | ~8608 MiB | ~8598 MiB |

Supplement (1M window, gpumod-ztvm — same weights, effort low): needles at
1048576 prefill ~461 t/s (`--ubatch-size 256`; default OOMs), 262144-slot
prefill ~1293 t/s; smoke needles @131072 prefill ~1950 t/s. In the screen
window's AgentWorld prompts the MG arms prefill ~2× pi (2259/2247 vs 1146 t/s)
and TTFT is 5–8× lower (86/143 vs 744 ms). The xhigh arm's 4494 mean generated
tokens (12× low's 590) is the Tc 81.7 s — reasoning volume, not decode speed.

Baseline erratum (gpumod-ckpk, annotated per PREREG): the stored 20261205 pi
screen graded 24/25 with the known extractor artefact (really 25/25 under
fence-v2). Stored results were NOT re-scored; the pi row carries the stored
grade. The MG arms ran fence-v2, so the coding comparison carries that grader
mismatch — the rule anticipated it by requiring 25/25 from the challenger.

## Research Question

Should the incumbent coding-agent model `qwen38-27b-pi-q4xl-mtp` be replaced by
`unsloth/Muse-Glimmer-1.5-30B-GGUF` (UD-Q4_K_XL) on the eGPU-host RTX 4090?
The screen says: the **effort-low arm is worth a final run**; the effort-xhigh
arm is not (24/25 at 81.7 s Tc — 15× pi's coding latency for a lower score).

## Options Considered

| Option | Pros | Cons |
| ------ | ---- | ---- |
| KEEP incumbent (no final run) | - 25/25-fail × both arms would close it; cheapest | - pre-registered rule says ADOPT-candidate: the futility stop does not apply |
| ADOPT xhigh arm | - Highest AgentWorld (59.64) | - R1 fails: 24/25 with a real SyntaxError; Tc 81.7 s (×15 pi) — unusable interactively |
| ADOPT low arm (chosen) | - 25/25 coding (mean 100), AW 53.57 > bar, Ta 31.2 s < pi 36.0 s, 8.6 GiB VRAM headroom | - Tc 10.5 s ≈ ×2 pi; screen n = 5 iterations, single quant, text-only; pi protocol mismatch absorbed by the 10-point margin |

## Recommendation

- Per the committed rule: **`mg15-q4xl-low` is ADOPT-candidate** and a C6b-style
  final run (15 coding iterations, paired AgentWorld, Holm correction, `quality-first-v1`
  decision rule) is the promotion gate. Follow-up ticket: gpumod-<final-run id>.
- The xhigh arm is rejected for the coding-agent role (R1 fail, latency class).
- Errata: none. No re-scoring of any stored result; no thresholds moved.
- Fit note: peak 15966 MiB at 131072 leaves ~8.6 GiB — 262144 ctx is plausible
  (KV ≈ 6.6 MiB/1k q8_0) and is follow-up material, not part of the frozen rule.
- Vision/video/1M-context and DFlash-2 speculative decoding remain out of scope
  (follow-up material only, PREREG scope note).

## References

- PREREG commit 4463565 (before first artifact) · result JSONs in this dir ·
  smoke/ (template + kwarg verification, needles, hashes: sha256 638bff03…84fa)
- Stored baseline: 20261205_qwen4_retune_vs_qwen38pi/screen/ (read-only)
- Isolation: artifacts/isolation_log_smoke.txt + isolation.log — 0 CONTAMINATION,
  EGPU_INTEGRITY PASS (0 bad bytes), prod restored (:7140 and :7145 /health 200)

## Follow-up Tasks

- Final run for `mg15-q4xl-low` (C6b-style) — filed as a beads ticket from this spike.
- 262144-context fit check for the low arm (KV ≈ 6.6 MiB/1k → ~2.7 GiB KV).
- None needed for the xhigh arm (rejected by rule; no runtime blocker).

## Charts

![Overall: coding vs world-modeling](charts/overall.png)

*Overall: coding vs world-modeling*

![AgentWorldBench per-domain (0-100)](charts/agentworld_domains.png)

*AgentWorldBench per-domain (0-100)*

![AgentWorldBench judge dimensions (1-5)](charts/agentworld_dimensions.png)

*AgentWorldBench judge dimensions (1-5)*

![Coding suite per-level pass rate](charts/coding_levels.png)

*Coding suite per-level pass rate*

![Generation throughput (TPS)](charts/tps.png)

*Generation throughput (TPS)*

## Setup

| Component | Value |
|---|---|
| GPU | NVIDIA GeForce RTX 4090, 24564 MiB |
| NVIDIA driver | 580.196.07 |
| Host RAM | 29 GiB |
| Stability defaults | GGML_CUDA_NO_PINNED=1 (template default); preflight RAM/VRAM checks |
| llama.cpp | v1.1.1 |

## Models tested

| Model | Source | Architecture | Quant | GGUF | Sampler | Port |
|---|---|---|---|---:|---|---:|
| `mg15-q4xl-xhigh` | `unsloth/Muse-Glimmer-1.5-30B-GGUF` | dense-30B+swa | UD-Q4_K_XL | 14.6 GB | MUSE_DEFAULT | 7143 |
| `mg15-q4xl-low` | `unsloth/Muse-Glimmer-1.5-30B-GGUF` | dense-30B+swa | UD-Q4_K_XL | 14.6 GB | MUSE_DEFAULT | 7146 |
| `qwen38-27b-pi-q4xl-mtp-nb` | `unsloth/Qwen3.8-27B-GGUF` | dense-27B+mtp+lora | UD-Q4_K_XL | 16.4 GB | NON_THINKING | 7128 |

## Performance

Prefill = Σprompt tokens / Σprefill time; draft accept = Σaccepted / Σdrafted; max ctx = max(cached + prompt + generated) per coding level. AW throughputs are token-weighted (Σtokens / Σms) from raw server timings; older AgentWorld results without them fall back to the mean of per-request rates. Reasoning tokens are approximate on llama-server (re-tokenized text). — = not reported: legacy run, no drafter, or (coding Prefill t/s, gpumod-72a9) no cold-prefill sample — arms whose coding prompts were all KV-cache hits report — and prefill is read from the AW prompts column instead.

| Model | Prefill t/s | Draft accept | Median answer (s) | Max ctx | Median reasoning tok | AW prefill t/s | AW decode t/s | AW draft accept | AW median reasoning tok |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| mg15-q4xl-xhigh | — | — | 84.6 | 11841 | 4452 | 2569.6 | 52.0 | — | 1906 |
| mg15-q4xl-low | — | — | 10.9 | 1481 | 285 | 2577.9 | 51.8 | — | 107 |
| qwen38-27b-pi-q4xl-mtp-nb | 428.1 | 87.1% | 4.9 | 1426 | — | 1316.4 | 57.1 | 96.5% | — |

## Coding suite (L1-L5)

Per-level pass counts (of N iterations) and mean score.

| Model | L1 | L2 | L3 | L4 | L5 | Score |
|---|---:|---:|---:|---:|---:|---:|
| mg15-q4xl-xhigh | 4/5 | 5/5 | 5/5 | 5/5 | 5/5 | 95.0 |
| mg15-q4xl-low | 5/5 | 5/5 | 5/5 | 5/5 | 5/5 | 100.0 |
| qwen38-27b-pi-q4xl-mtp-nb | 5/5 | 5/5 | 5/5 | 4/5 | 5/5 | 97.0 |

## AgentWorldBench (world-modeling)

Five-dimensional reference-grounded judge, 0-100 per domain.

| Model | MCP | SEARCH | TERMINAL | SWE | ANDROID | WEB | OS | Overall | Coverage |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| mg15-q4xl-xhigh | 50.0 | 42.5 | 70.0 | 60.0 | 75.0 | 30.0 | 90.0 | 59.6 | 14/14 |
| mg15-q4xl-low | 45.0 | 30.0 | 40.0 | 57.5 | 80.0 | 27.5 | 95.0 | 53.6 | 14/14 |
| qwen38-27b-pi-q4xl-mtp-nb | 30.0 | 17.5 | 42.5 | 50.0 | 75.0 | 32.5 | 85.0 | 47.5 | 14/14 |

### Judge dimensions (mean 1-5)

| Model | Format | Factuality | Consistency | Realism | Quality | Judge |
|---|---:|---:|---:|---:|---:|---|
| mg15-q4xl-xhigh | 4.14 | 2.71 | 3.36 | 3.57 | 3.14 | opus |
| mg15-q4xl-low | 4.00 | 2.36 | 3.07 | 3.36 | 2.93 | opus |
| qwen38-27b-pi-q4xl-mtp-nb | 3.57 | 2.29 | 2.86 | 3.14 | 2.64 | opus |

## Methodology caveats

- SCREEN, not the final run: 5 coding iterations per MG arm (25 levels). Rule (PREREG gpumod-9gci, committed before artifacts): eligible iff 25/25 levels AND AgentWorld >= 37.5 AND fit (ctx >= 131072 or justified 65536, needles found, >= 1000 MiB free). >= 1 eligible arm -> ADOPT-candidate + final-run ticket; 0 -> KEEP pi, final run skipped (futility stop).
- Baseline pi is the STORED 20261205 screen (qwen38-27b-pi-q4xl-mtp-nb, own non_thinking recipe, ctx 163840): NOT re-served. Stored results are never re-scored in place. gpumod-ckpk erratum: the stored pi screen graded 24/25 with an extractor artefact (25/25 under fence-v2); the MG arms run fence-v2, so the comparison carries that grader mismatch — annotated in verdict.md.
- AgentWorld runs the deciding protocol only: each arm's own sampler recipe via --sampler (MG arms muse_default = Meta defaults temp 1.0/top_p 0.95/top_k 64). AW is protocol-sensitive (pi scored 47.5 own recipe / 57.5 under q545 --gen-temp 0.6); the 10-point bar absorbs that mismatch (PREREG).
- Context and KV come from the presets: MG arms 131072 q8_0 K/V, text-only (no mmproj), reasoning effort xhigh/low server-side via --chat-template-kwargs; served ctx confirmed in isolation.log.
- One untimed warm-up request per arm runs before iteration 1; major faults are logged per arm in isolation.log.
- Coding Prefill t/s is cold-prefill only (gpumod-72a9); both MG arms had every coding prompt KV-cache-hit (cached_tokens 145-435, shared system prompt), so no cold sample exists — coding prefill reports — and prefill is read from the AW prompts column (2569.6/2577.9 t/s vs pi 1316.4).
