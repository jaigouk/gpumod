# Load timing — gpumod-erxi.1 smoke (AC-1)

One model: `qwen38-27b-pi-q4xl-mtp` (UD-Q4_K_XL base + pi LoRA F16 + MTP drafter), bench
twin config, llama.cpp v1.1.1. Config-only rungs; nothing here re-runs the 20261211
baseline benchmark.

## Offline metadata / shard check (llama_cpp_load.py, no GPU)

Re-run 2026-12-11 (fresh evidence for AC-1; matches the 2026-12-11 prep result):

- tool: `nvdriver` clone `tools/llama_cpp_load.py`, OFFLINE mode (no `--run`)
- model: `~/bin/models/Qwen3.8-27B/Qwen3.8-27B-UD-Q4_K_XL.gguf`, context 163840, gpu budget 23400 MiB
- **PASS: shards=1, outside_gpu_budget_bytes=0** (0 bytes over budget)
- model_bytes = 17659407264 (~16.4 GiB), architecture qwen35, blocks 65
- ~5.6 GiB left under the 23400 MiB preset budget for KV + buffers (matches prep)

`--run` is out of scope: the tool's `--run` needs `llama-completion`, which the v1.1.1
build does not ship (verified 2026-12-11, prep). Building it is out of scope for this
smoke; startup timing therefore uses the smoke harness health-poll `load_s` metric
(probe.sh) on llama-server directly.

## llama-server startup timing (health-poll load_s, probe.sh)

Page-cold = drop caches per the runbook operator step before the start; page-warm =
immediate second start after the cold row's server stopped (≥ 60 s quiesce still applies).
Both rows: SMOKE=0 NEEDLE=0 (load + VRAM margin only), twin config, default batch sizes.
Filled during the smoke window; rows land in `probes.jsonl` with labels `cold` / `warm`.

| Label | Condition | load_s | VRAM loaded MiB | notes |
|---|---|---:|---:|---|
| cold | drop caches → first start | **67** | 22522 | majflt +1975, proc majflt 0 |
| warm | immediate restart | **57** | 22522 | majflt +46 — page cache absorbs the model pages |

Both rows: 2026-12-11 smoke window, twin config, UB=512 default, needles off.
Startup is health-poll measured (probe.sh load_s): **~57 s warm / ~67 s cold** — the
page-cache effect on a 16.4 GiB GGUF is modest (~10 s) on this host. The 2026-12-11 prep
reboots were NOT evidence (no harness running); these rows are the AC-1 measurement.
