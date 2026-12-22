# FINAL RUN: Nemotron-Labs Cascade-3 30B-A3B (IQ4_NL) vs Muse-Glimmer-1.5-30B — paired, eGPU host (2026-12-21)

Ticket: **gpumod-fbx6**. Paired final run on the quality-first-v1 gate:
**both arms served in-window** — 15 coding iterations each (75 levels, fence-v2)
+ paired AgentWorld (n = 14), judge `claude -p --model opus`, each arm's own
sampler recipe.

**Verdict: KEEP `mg15-q4xl-low-3x349k` — the candidate fails F1/F2/F3 and the
rule is mechanical ([verdict.md](verdict.md)). Rule frozen in [PREREG.md](PREREG.md)
(commit 402d91f2, before any artifact). Production was never flipped.**

Candidate: `PatriotOSS/Patriot-Nemotron-Cascade-3-30B-A3B-GGUF` IQ4_NL @
9ef754b4 (imatrix, Code KLD 0.0212), hybrid 23 Mamba-2 + 23 MoE (128 experts,
top-6) + 6 attn (f16 KV, ~6 KiB/token), served by the muse-1.1.1 llama.cpp
build (MoE-cache flags present; G1 load probe PASS) at ctx 262144, port 7155.

| | MG low (in-window) | Cascade-3 (in-window) |
|---|---:|---:|
| Coding (15 iters, 75 levels) | **100.0**, 75/75 | 50.33, 37/75 |
| AgentWorld (n=14, paired) | **52.86** | 22.50 |
| ctx / peak VRAM | 1M pool / 23144 MiB | 262144 / 20090 MiB |
| Prefill / decode (260k NIAH) | — | 2215 / 112 t/s |

Rule outcome (deciding clause F2, failed by 36 levels):
- F1 coding non-inferiority: 50.33 ≥ 98.0? ✗ (MG a perfect 100.0 this window)
- F2 levels: 37/75 ≥ 73/75 ✗
- F3 AgentWorld paired: 22.50 ≥ 42.86 ✗
- F4 fit: ctx 262144, 3559 MiB free ✓ (top ladder rung, no descent)
- F5 retrieval: NIAH 3/3 @ 0.1/0.5/0.9 both arms ✓

**Failure pattern (measured, declared pre-run):** Cascade-3 passed 37/40
levels over iterations 1–8, then every level of iterations 9–15 failed as
`fence-v2: unfenced` (`SyntaxError in generated code`, fence_count 0) — the
model stopped emitting parseable fenced code under sustained generation load
and never recovered. The card's penalty-free sampler recipe was declared
unmeasured in PREREG; the frozen rule forbids a post-hoc sampler change, so
this is recorded as measured, not patched. A re-run with a repetition guard
needs a NEW PREREG first.

What the candidate did prove: the hybrid Mamba-2/MoE arch serves cleanly on
the 24 GB card at 262144 ctx with 3.5 GiB spare (G2 smoke agreed with the
in-window peak), fast prefill (~2215 t/s), and perfect long-context retrieval.

Stages: PREREG 402d91f2 (first) → smoke (G1/G2/G4) → window (integrity PASS,
0 CONTAMINATION, XID 0, restore verified) → REPORT.md/charts → verdict.
One mid-window SIGINT interrupted the cascade AgentWorld arm; the run was
resumed per the resumability rule (completed results reused unchanged).
