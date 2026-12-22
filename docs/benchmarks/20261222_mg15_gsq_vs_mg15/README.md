# FINAL RUN: Muse-Glimmer-1.5-30B GSQ-RCO IQ3_XXS vs UD-Q4_K_XL — quant-only paired comparison, eGPU host (2026-12-22)

Ticket: **gpumod-4eip**. Paired final run on the quant-parity-v1 gate: **both
arms served in-window** — 15 coding iterations each (75 levels, fence-v2) +
paired AgentWorld (n = 14), judge `claude -p --model opus`, the SAME sampler
recipe (`muse_default`), the SAME engine build (muse-1.1.1), the SAME
reasoning effort (low), the SAME serving shape (3 × 349,696-token slots over
a 1M pool, q8_0 K/V). **The only variable is the weights quant.**

**Verdict: ADOPT `mg15-gsq-rco-iq3xxs` — every frozen clause passed
([verdict.md](verdict.md)). Rule frozen in [PREREG.md](PREREG.md) (commit
364fb90f, before any artifact). The production cutover is a separate
follow-up ticket and has NOT happened in this run.**

Candidate: `ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF` IQ3_XXS (3.00 bpw,
per-tensor GSQ/RCO mixed quant, sha256 pinned to the HF LFS oid, card-reported
99.7% task-average recovery vs BF16 at effort `xhigh`; this window measures
`low`), served by the muse-1.1.1 build (G1 load probe PASS — the standard
quant types load directly, no new build) at the incumbent's exact geometry,
port 7157.

| | MG low (UD-Q4_K_XL, in-window) | GSQ-RCO IQ3_XXS (in-window) |
|---|---:|---:|
| Coding (15 iters, 75 levels) | 100.0, 75/75 | **100.0, 75/75** |
| AgentWorld (n=14, paired) | 56.79 | **59.29** |
| Peak VRAM (in-window) | 23,144 MiB | **18,662 MiB** |
| ctx | 1M pool, 3 × 349,696 slots | same |
| NIAH (in-window, 349,696) | 3/3 @ 0.1/0.5/0.9 | 3/3 @ 0.1/0.5/0.9 |

Rule outcome (all five clauses):
- F1 coding non-inferiority: 100.0 ≥ 98.0 ✓ (both arms a perfect 100.0)
- F2 levels: 75/75 ≥ 73/75 ✓
- F3 AgentWorld paired: 59.29 ≥ 46.79 ✓ (+2.5 for the candidate)
- F4 fit: rung 349,696 ✓, in-window peak 18,662 → 4,987 MiB free ✓,
  3-concurrent OK ✓ (see errata)
- F5 retrieval: NIAH 3/3 @ 0.1/0.5/0.9 both arms ✓

**What the ~13 GiB quant saving buys (the pre-registered ladder's answer):**
NOT more context at the 3-slot shape. The ladder (G2 smoke, committed in
`smoke/probes.jsonl`): 524,288-token slots × 3 FAIL the fit gate (peak
22,802, 861 MiB free < 1000 gate); 349,696 × 3 is the surviving rung (peak
18,668 in the smoke, 18,662 in-window) — exact incumbent parity. The freed
VRAM remains as idle headroom (~4.5 GiB at peak) for future slots/models,
not as per-slot context. Also measured: concurrent-decode collapse at
524k × 3 (0.4-1.0 t/s per slot vs 28.7 solo); at the parity rung parallel
needles completed correctly. Decoded-token throughput at 349,696 NIAH:
~36 t/s (candidate in smoke).

Why the candidate still matters: it is non-inferior on all three quality
endpoints while cutting peak VRAM by 4.5 GiB and the model file by ~2.8 GB
(14.6 → 11.8 GB) — headroom, RAM-residency tradeoffs (2.69 GB BF16 token
embedding stays in system RAM by design, G2-measured mmap factor 0.88), and
disk are the currencies. The DFlash-2 speculative draft (deliberately not
downloaded) is the speed lever to evaluate separately.

Errata (evidence location, not a rule change): the window harness inherited
cascade3's per-arm flow (no dedicated in-window 3-concurrent stage); F4's
concurrency evidence is the G2 smoke row at the adopted rung (3/3, same
pool/flags/session) plus the in-window launch checks (`--parallel 3`
verified in argv both arms). Two launch-check CLI errata were fixed
mid-window and are documented in run_final.sh: `--expect` tokens starting
with `--` need the `--expect=token` form; arm identity is pinned via
`--alias`, not the model-file path (the expanded home path would leak into
committed rows). The run script itself died at the report step (a mid-run
edit of the committed script shifted bash's read offsets — a lesson, not a
data problem: both arms' measurements completed before the crash and the
restore was completed manually and logged in the isolation log).

Stages: PREREG 364fb90f (first) → smoke (G1/G2/G4) → window (integrity PASS,
0 CONTAMINATION, XID delta 0, restore verified) → REPORT.md/charts →
verdict. Models tested:

| Arm | Registry id | Repo | File |
|---|---|---|---|
| Incumbent | `mg15-q4xl-low` | unsloth/Muse-Glimmer-1.5-30B-GGUF | Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf |
| Candidate | `mg15-gsq-rco-iq3xxs` | ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF | Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS.gguf |

Both served by llama.cpp muse-1.1.1 (1.1.1-dev build 51), driver
580.196.07 (nvdriver/nvidia_rs), on the eGPU host (24 GB card, PCIe Gen1).
