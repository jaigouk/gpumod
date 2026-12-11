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

## Results

(pending — filled in after the NVDRIVER arm completes)

## Verdict

(pending — rule applied mechanically to the numbers above)
