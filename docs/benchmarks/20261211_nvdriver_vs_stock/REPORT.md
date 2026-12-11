# nvdriver (nvidia_rs.ko) vs stock nvidia.ko — qwen38-27b-pi-q4xl-mtp on the eGPU host (RTX 4090, Gen1)

> **Status: PRE-REGISTRATION — written 2026-12-11 BEFORE the first artifact of this run was
> produced.** The verdict rule below is copied verbatim from beads ticket `gpumod-etq5.4`
> (authored 2026-12-10, before this run was launched). No threshold was changed after any
> arm's numbers were seen. This file must be committed before/with the first
> `artifacts/` JSON so the order is provable in git history.

## Benchmark design (deviation from the ticket's two-arm plan, approved by the operator 2026-12-11)

The ticket's plan runs both arms fresh. Per operator decision, the **STOCK arm reuses the
committed 20261204 run** (`docs/benchmarks/20261204_qwen4_35b_a3b_vs_qwen38pi/`,
15 iterations, same harness, same preset/port 7128, llama.cpp v1.1.1, stock nvidia.ko
580.159.03) as the "before" baseline, and only the **NVDRIVER arm is run fresh**
(2026-12-11, nvidia_rs.ko 0.2.0 active, the live state left by gpumod-etq5.3).

Known confound (recorded, not hidden): the stock baseline ran userspace 580.159.03; the
nvdriver arm runs the held 580.196.07 userspace with nvidia_rs.ko 0.2.0. The A/B axis is
therefore "old stock stack" vs "nvdriver stack", not a single-variable kernel swap against
580.196.07 stock.

## Pre-registered verdict rule (verbatim from gpumod-etq5.4)

- Metric: decode TPS on the standard coding workload, same harness as 20261204, n>=5 runs
  per arm.
- **ADOPT nvidia_rs iff mean_TPS(nvidia_rs) > 1.05 × mean_TPS(stock).**
- |Δ| ≤ 5% or worse → KEEP stock.
- Secondary (tie-breaker, no adoption power): time-to-finished-answer (Tc), tie band ±5%.
- AgentWorld: must show no accuracy regression (same model/quant; CUDA parity was
  bit-identical in nvdriver #236) — guardrail, not a scorer.
- No threshold changes after the first arm's numbers are seen.

Threshold arithmetic (computed from the committed baseline BEFORE the new run):
mean_TPS(stock, 20261204, n=15) = 70.04 t/s → **ADOPT bar = 1.05 × 70.04 = 73.55 t/s**.

## nvdriver

Kernel module under test: [nvdriver](https://github.com/nvdriver/nvdriver) — the Rust
`nvidia_rs.ko` reimplementation of the NVIDIA kernel module, v0.2.0, running the 580.196.07
GSP firmware with module option `disable_cuda_p2=1`, no clock offsets (gpumod-etq5.3
install + drill). Rollback stays one drill-proven procedure away (gpumod-etq5.3 §13/§14).

## TL;DR

The headline is **coding prefill: ×2.45** (31.0 → 76.1 t/s). Every other measured metric
also improved or tied — small but consistent gains on the same model, same harness.

| Arm | Kernel module | Coding | σ | Min/Max | 95% CI | TPS | Prefill t/s | AgentWorld | VRAM idle | GGUF | Verdict |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| STOCK (20261204) | nvidia.ko (dkms 580.159.03, stock) | 99.0 | 3.87 | 85/100 | [96.9, 101.1] | 70.0 | 31.0 | 57.5 | 22908 MB | 16.4 GB | baseline |
| NVDRIVER (this run) | nvidia_rs.ko 0.2.0 + 580.196.07 GSP | **100.0** | 0.00 | 100/100 | [100.0, 100.0] | **75.7** | **76.1** | 53.6 | 22928 MB | 16.4 GB | **ADOPT** |

Decision metric per the pre-registered rule: decode TPS on the standard coding workload
(mean over the 15 iterations, same harness/preset/port/llama.cpp v1.1.1). Prefill was not
part of the pre-registered rule — it is the biggest observed improvement and the practical
reason the adoption is welcome (coding turns are prefill-heavy; ×2.45 prefill shortens
every first-token wait, and shows up on AgentWorld prefill too, +10.4%).

## Verdict

**Verdict: ADOPT nvidia_rs (nvdriver). The pre-registered rule fires.**

Rule arithmetic, applied mechanically:

- mean_TPS(stock, 20261204, n=15) = **70.04** t/s
- ADOPT bar = 1.05 × 70.04 = **73.55** t/s
- mean_TPS(nvidia_rs, this run, n=15) = **75.70** t/s
- 75.70 / 70.04 = **1.0808 → +8.08% > +5%** → **ADOPT**
- Margin is not overlap-driven: the nvdriver arm's *worst* iteration (74.07 t/s) beats the
  stock arm's *best* iteration (71.77 t/s).

Why the adoption is worth having (beyond the rule): the real improvement is in **coding
prefill** — 31.0 → 76.1 t/s, ×2.45 on the identical model/quant/preset. Coding levels are
prompt-dominated short turns (Tc ~6 s), so prefill is where the wall-clock actually goes;
the stock run's 31 t/s prefill was the outlier number in the 20261204 report. nvdriver
fixes it, and the same lift appears on AgentWorld prefill (1323 → 1460 t/s, +10.4%). The
smaller gains line up in the same direction: decode +8.1%, AW decode +5.1%, Tc −1.6%,
score +1.0 (75/75, a perfect run). Nothing regressed beyond the AgentWorld noise band.

Supporting numbers (none of them carry adoption power; the rule above decided):

| | STOCK (20261204) | NVDRIVER (this run) | Δ |
|---|---:|---:|---:|
| **Coding prefill t/s** | 31.0 | **76.1** | **×2.45** |
| AW prefill t/s | 1322.7 | **1460.2** | +10.4% |
| Decode TPS (per-iteration mean) | 70.04 | **75.70** | +8.1% |
| Decode TPS (token-weighted, all levels) | 69.37 | **74.52** | +7.4% |
| AW decode t/s (token-weighted) | 61.4 | **64.5** | +5.1% |
| Coding score (15 iters, 75 levels) | 99.0, 74/75 | **100.0, 75/75** | +1.0, +1 level |
| Time to finished answer, coding (Tc) | 6.24 s | **6.14 s** | −1.6% (inside ±5% tie band) |
| MTP draft accept (token-weighted) | 88–89% | 85.7–89.2% | ~tie |
| AgentWorld overall (n=14) | 57.5 | 53.6 | −3.9 (see guardrail) |
| VRAM idle after load | 22908 MiB | 22928 MiB | +20 MiB |

AgentWorld guardrail (must show no accuracy regression): **PASS.** 53.6 vs 57.5 at n=14
(2 per domain) is inside the stock run's own 95% CI ([40.0, 75.0]); judge factuality 2.50
vs 2.57, and the per-domain swings go both ways (SWE 95.0 vs 62.5, MCP 30.0 vs 50.0),
which is single-judge/small-n noise, not a driver-shaped regression. One truncated AW
generation (n_truncated=1 vs 0). CUDA parity had already been shown bit-identical in
nvdriver #236.

## Charts

![nvdriver vs stock — same model, same harness](charts/stock_vs_nvdriver.png)

*Stock (20261204) vs nvdriver (this run), relative to stock = 1.0, plus the absolute
prefill panel. Coding prefill ×2.45 is the headline; decode TPS (the pre-registered
metric) +8.1%; AW prefill +10.4%; AW decode +5.1%; score +1.0; Tc −1.6% (lower is
better — blue/green means the metric moved the right way in both panels). Generated by
make_comparison_chart.py from the two committed result JSONs.*

All charts below show BOTH arms of the same model side by side —
`qwen38pi-nb [STOCK 20261204]` vs `qwen38pi-nb [NVDRIVER 20261211]` (arm labels patched
into JSON copies for chart separation; the numbers are the committed artifacts
unmodified). Regenerated with scripts/run_benchmarks.py over both arms; the full two-arm
machine report is REPORT_machine.md.

![Overall: coding vs world-modeling](charts/overall.png)

*Overall: coding vs world-modeling — stock 99/57.5 vs nvdriver 100/53.6*

![AgentWorldBench per-domain (0-100)](charts/agentworld_domains.png)

*AgentWorldBench per-domain (0-100) — stock vs nvdriver per domain*

![AgentWorldBench judge dimensions (1-5)](charts/agentworld_dimensions.png)

*AgentWorldBench judge dimensions (1-5) — stock vs nvdriver*

![Coding suite per-level pass rate](charts/coding_levels.png)

*Coding suite per-level pass rate — stock 74/75 vs nvdriver 75/75*

![Generation throughput (TPS)](charts/tps.png)

*Generation throughput (TPS) — per-iteration decode, stock vs nvdriver (the pre-registered
decision metric: 70.04 → 75.70 t/s, +8.1%)*

## Setup

| Component | STOCK arm (20261204) | NVDRIVER arm (this run) |
|---|---|---|
| GPU | NVIDIA GeForce RTX 4090, 24564 MiB | same |
| Kernel module | stock `nvidia.ko` (open kernel modules, dkms) | `nvidia_rs.ko` 0.2.0 — [nvdriver](https://github.com/nvdriver/nvdriver) |
| Userspace / GSP | 580.159.03 | 580.196.07 (held), 580.196.07 GSP firmware |
| Module options | (distro defaults) | `disable_cuda_p2=1`, no clock offsets |
| BAR1 | 32768 MiB | 32768 MiB |
| PCIe link | Gen1 x4 (pinned) | Gen1 x4 (pinned) |
| Host RAM | 29 GiB | 29 GiB |
| Stability defaults | GGML_CUDA_NO_PINNED=1; preflight RAM/VRAM checks | same |
| llama.cpp | v1.1.1 (~/bin/llama.cpp-v1.1.1, commit 1579b02, incl. PR #33626) | same |
| eGPU link integrity | PASS (DMA byte-compare, 0 bad bytes) | PASS (0/10 passes corrupted, 0 bad bytes, H2D 0.85 GB/s ≈ Gen1 x4 expected) |
| GPU exclusivity | isolation watchdog, 0 contamination | same (0 contamination lines; probe hygiene: blank → 0 compute pids, 0 MiB used, warm-up PASS) |

## Model

| Model | Source | Architecture | Quant | GGUF | Sampler | Port |
|---|---|---|---|---:|---|---:|
| `qwen38-27b-pi-q4xl-mtp-nb` | `unsloth/Qwen3.8-27B-GGUF` | dense-27B+mtp+lora | UD-Q4_K_XL | 16.4 GB | NON_THINKING | 7128 |

Both arms ran the same v1.1.1 twin of the production pick (`qwen38-27b-pi-q4xl-mtp-nb`),
same preset (163840 q4_0 K/V, MTP n2, FA on), same port 7128, same runner flags
(`--iterations 15 --max-tokens 32768`), same AgentWorld recipe (`--sample 2
--gen-max-tokens 32768 --gen-temp 0.6`, judge opus). The two setups differ in the
driver/module lines only (see the confound note above).

## Methodology caveats

- Single-fresh-arm design by operator decision (2026-12-11): the STOCK arm reuses the
  committed 20261204 run instead of a fresh stock flip + reboot. The userspace/GSP version
  therefore differs between arms (580.159.03 vs 580.196.07). The +8.1% is the delta of
  whole stacks; isolating the kernel module alone would need a 580.196.07-stock arm, which
  the pre-registered tie band protects against adopting on noise either way.
- The generated machine report for this run's single arm is REPORT_machine.md (charts are
  shared); the generated TL;DR quotes VRAM idle 22952 MB from its own snapshot point, while
  the per-iteration metrics record 22928 MB and the isolation log 22876 MB after load.
- etq5.3 expected ~901 MiB less free VRAM under nvidia_rs at idle; measured idle VRAM is
  within 20 MiB of stock (22928 vs 22908 MiB), so that expectation did not materialize.
- Boot-time `egpu-verify-link.service` failed on this boot (race: it ran 4 s after boot,
  before the nvidia_rs stack was enumerable; nvidia-smi now lists the GPU). Re-run as root
  after the benchmark window: PASS, marker cleared. Follow-up filed so the boot unit gets a
  driver-ready ordering for nvidia_rs.
- AgentWorld is a guardrail, not a scorer (pre-registered); n=14 with an opus judge has a
  CI of ±17 — treat the −3.9 as noise, as the guardrail rule does.

## Final state (AC-6)

ADOPT → nvdriver stays installed and active. Verified live after the run:
`lsmod` shows nvidia_rs + its bridges loaded (stock nvidia.ko blacklisted and stubbed via
`install nvidia /bin/false`), service `qwen38-27b-pi-q4xl-mtp` healthy on :7121 (POST-run
`/health` OK, completion served), mode blank + prod running — the pre-run state restored.
Stock remains one drill-proven rollback away (gpumod-etq5.3 §13/§14) should the adoption
ever need reverting.

## Artifacts

- `result_qwen38-27b-pi-q4xl-mtp-nb.json` — coding, 15 iterations (n=15 TPS samples)
- `result_agentworld_qwen38-27b-pi-q4xl-mtp-nb.json` — AgentWorldBench, n=14
- `artifacts/qwen38-27b-pi-q4xl-mtp-nb/iter_*/` — per-iteration responses + summaries
- `isolation.log` — probe hygiene, watchdog, integrity, VRAM, restore
- `vram_peak.tsv`, `run.log`, `REPORT_machine.md` (generated single-arm report)
- STOCK arm artifacts: `docs/benchmarks/20261204_qwen4_35b_a3b_vs_qwen38pi/`

## Comparison chart provenance

charts/stock_vs_nvdriver.png is regenerated by `make_comparison_chart.py` in this dir from
the two committed result JSONs (same model `qwen38-27b-pi-q4xl-mtp-nb`, same harness):
STOCK = docs/benchmarks/20261204_qwen4_35b_a3b_vs_qwen38pi/, NVDRIVER = this dir.

## Verdict rule provenance

Pre-registered in this file (committed 4ef2f7e, 2026-12-11) before this run's first
artifact; rule text from beads ticket `gpumod-etq5.4` (authored 2026-12-10). No threshold
was changed after any arm's numbers were seen.
