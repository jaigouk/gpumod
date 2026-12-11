# REPORT — gpumod-erxi.1 nvdriver tuning smoke (2026-12-11)

**What this report is.** Before running an expensive full benchmark (~25 min of GPU
time per configuration), we ran a short set of cheap trial tests ("smoke") to decide
which configurations deserve a full benchmark and which can be ruled out immediately.
This report records those trial tests and what we decided. It is a
*screening* report, not the benchmark itself — the real numbers came later in
`docs/benchmarks/20261211_nvdriver_tuning_vs_20261211/REPORT.md`.

**What was tested, in one sentence each:**

1. **A llama.cpp memory-handling setting ("UB")** — how much prompt text the model
   processes in one internal batch (bigger = potentially faster reading of long
   prompts, but uses more spare GPU memory). Tried 512 (the default), 1024, 2048.
2. **Clock offsets** — telling the GPU to run its compute and memory clocks slightly
   above their factory defaults (+180 MHz compute, +1500 MHz memory) to recover speed
   lost to our slow external GPU cable. This is a driver-level setting, not a
   llama.cpp setting.

**The model in every test was the same:** `qwen38-27b-pi-q4xl-mtp` bench-twin config
(UD-Q4_K_XL quant + pi LoRA + MTP n2), llama.cpp v1.1.1, launched directly on a
private port by the smoke stack.

## Verdict rule (pre-written in the ticket, unchanged after the first probe row)

We wrote down the pass/fail rule *before* seeing any numbers, and did not change it
afterwards — so the outcome is mechanical, not a judgement call made with hindsight:

- Adopt a bigger "UB" setting only if: it still leaves ≥ 256 MiB of GPU memory free
  after loading AND it reads long prompts ≥ 10% faster than the default UB=512 AND a
  memory-recall check passes.
- Adopt the clock offsets only if: a data-integrity test passes (we push data to the
  GPU and back 10 times and compare byte-for-byte), a 30-minute stability run shows
  zero GPU errors, and removing the setting again works cleanly.

## Verdict — one row per configuration

| Configuration | Verdict | Numbers |
|---|---|---|
| UB=1024 | REJECT | Long-prompt reading 1866.8 vs 1935.6 t/s (−3.5% — *slower*, the wrong direction) AND during the memory test the GPU ran so full that a safety limit tripped (`vram_free_lt_500_30s(483)` = free GPU memory stayed below 500 MiB for 30 s) |
| UB=2048 | REJECT | The model never loaded — the GPU ran out of memory (`cudaMalloc OOM` asking for a 912 MiB buffer while 22522 MiB was already used by model weights) |
| UB=512 (default) | **KEPT (adopted row)** | Loads in 62 s, peaks at 22664 MiB (999 MiB still free), reads prompts at 1935.6 t/s, generates at 71.5 t/s, drafting accepted 74% of the time, memory-recall check passed at 3/3 depths |
| Clock offsets gpc=180/mem=1500 | **ADOPTED — as a kernel-driver setting, NOT a per-service setting** | Data-integrity test passed (0 bad bytes in 10 passes), 30-min soak had zero GPU errors, removing the setting verified clean |

**What "ADOPTED — kernel-module setting" means.** The offsets are applied to the GPU
*driver itself* (via a modprobe options file + initramfs rebuild + reboot), so they
affect everything using the GPU. They are not part of the llama-server preset —
prod service configs do not mention them.

## Consequence for the wave

- Stage 2 (gpumod-erxi.2) benchmarked **only the clock offsets** — no UB arm (nothing
  new adopted there), no UB+offsets combination (nothing to combine). The baseline it
  compared against is the committed 20261211 run
  (`docs/benchmarks/20261211_nvdriver_vs_stock/`): coding prefill 76.1 t/s, decode
  75.70, AgentWorld 53.6, coding 100.0 — referenced, never re-run.
- Stage 3 (gpumod-erxi.3) adoption candidate: offsets only — a driver-options change,
  not a preset argument.

## Small glossary

- **t/s (tokens per second)** — speed. "Prefill" = reading the prompt before answering
  (matters for how fast the first word appears); "decode" = generating the answer.
- **UB (ubatch size)** — llama.cpp's internal prompt-processing batch size. Bigger
  batches can read long prompts faster but need more spare GPU memory. Numbers are in
  tokens per batch.
- **Needle check** — we hide a fact deep inside a long document, ask the model for it,
  and verify the answer. Done at 10%, 50%, 90% document depth to prove long-context
  recall still works.
- **Draft acceptance** — the model drafts several words at once (speculative
  decoding/MTP) and the GPU accepts or rejects each draft; 0.740 = 74% of drafted
  words were accepted. Higher = faster generation.
- **Integrity test (`32 10`)** — push 32 MiB to the GPU and back, 10 times, comparing
  every byte. Our external GPU link runs at a fixed slow speed (PCIe Gen1), so we
  check the link moves data intact before trusting any GPU result.
- **Xid** — the NVIDIA driver's error-code numbering; "Xid count 0" = no GPU errors.
- **Registry (Gpc/Mem)** — a /proc file where the driver reports its applied clock
  offsets; the only proof the offsets are actually active (idle `nvidia-smi` clock
  readings don't show them).

## Evidence index

- `findings.md` — smoke findings at spike close (incl. unload permanently blocked; conf
  silently ignored until initramfs rebuild; `mem_clk_offset_mhz` is data-rate MHz).
- `load_timing.md` — AC-1: offline metadata/shard check PASS (1 shard, 0 bytes over
  budget); load 67 s page-cold / 57 s page-warm.
- `offsets_evidence.md` — AC-4: integrity verdict, proc-registry greps (Gpc=180/Mem=1500
  applied, 0/0 after revert), Xid count 0.
- `probes.jsonl` + `check_rows.py` — per-rung rows with adopted markers; re-runnable row
  checks (`check_rows.py ac1..ac5 <dir>`).
- Gates ledger archived at `.gates-archive/gpumod-erxi.1.md` (7/7 green); verdict also
  recorded in the `gpumod-erxi.1` close reason. Commit `5cc2d6c`.
