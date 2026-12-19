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
