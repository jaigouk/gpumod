# FINAL RUN: Muse-Glimmer-1.5-30B (mg15-q4xl-low) vs qwen38-27b-pi — paired, RTX 4090 eGPU (2026-12-19)

Ticket: **gpumod-ysa9**. The C6b-style promotion gate the gpumod-9gci screen
required: **both arms served in-window** (paired — the screen's stored-baseline
grader mismatch is eliminated), 15 coding iterations each (75 levels) + paired
AgentWorld (n = 14), judge `claude -p --model opus`, each arm's own sampler.

**Verdict: ADOPT `mg15-q4xl-low` — all four pre-registered clauses pass
([verdict.md](verdict.md)). Rule frozen in [PREREG.md](PREREG.md) (commit
111c0d0, before any artifact). Production is NOT flipped by this report: the
cutover is a separate ticket with operator sign-off.**

| | pi twin (in-window) | MG low (in-window) |
|---|---:|---:|
| Coding (15 iters, 75 levels) | **100.0**, 75/75 | 98.33, 74/75 |
| AgentWorld (n=14, paired) | 51.79 | **54.64** |
| Tc / Ta | **4.11 s / 30.7 s** | 10.56 s / 33.5 s |
| Decode | **80.5 t/s** | 56.0 t/s |
| ctx / peak VRAM | 163840 / 22958 MiB | 131072 / 15966 MiB |

Rule outcome (deciding clause F1, passed by 0.33):
- F1 coding non-inferiority: 98.33 ≥ 98.0 ✓
- F2 levels: 74/75 ≥ 73/75 ✓ (miss: iter 2 L3, real SyntaxError)
- F3 AgentWorld paired: 54.64 ≥ 41.79 ✓ (above pi outright)
- F4 fit: ctx 131072, 8598 MiB free ✓

Stages: PREREG 111c0d0 (first) → runner → window (isolation: integrity PASS,
0 CONTAMINATION, restore verified) → REPORT.md/charts → verdict 2e-commit.
MG's standing advantages: 8.6 GiB VRAM headroom (1M-context lanes live,
gpumod-ztvm), paired AgentWorld edge; pi keeps the coding-latency crown
(4.1 s vs 10.6 s per task).
