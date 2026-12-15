# PREREG — DeepSeek-V4.1-Flash (1017 GSQ-RCO IQ2_XXS) feasibility spike on the eGPU host

Pre-registered before the Phase 0 desk estimate (`desk0.py`) and before any probe. This file is
hashed into `artifacts/prereg.sha256` immediately after writing and is never changed afterwards;
every probe refuses to run on a hash mismatch and stamps the pinned hash into its row.

Ticket: gpumod-jzmv. Scope: engine P1/P1b (local llama.cpp v1.1.1), raw `llama-server` outside
gpumod, quant IQ2_XXS (1017 GGUFs; no 1214 GGUF exists as of 2026-12-14 — same tensor shapes).
Operator ruling 2026-12-15: the 249 GB download runs to completion regardless of the desk-kill
rule below; the desk kill therefore no longer gates the download, only the probe window.

## Thresholds

```json
{
  "ctx_target": 163840,
  "ctx_fallback": 32768,
  "candidate": {"decode_tps_min": 5.0, "ttft_2k_s_max": 120, "min_memavail_mib_min": 2048, "max_sampler_gap_s_max": 15},
  "verdict_order": ["CANDIDATE", "RUNNABLE-NOT-USABLE", "NOT-RUNNABLE"],
  "go_requires": "CANDIDATE",
  "desk_kill": {"optimistic_tps_max": 2.5},
  "p2_unblock": {"tandem_vs_llamacpp_ratio": 1.9, "projected_tps_min": 5.0}
}
```

## Verdict rule (mechanical, per best row across P1/P1b/P1-IQ1M; env_retry rows replace the
pre-reboot row for the same probe; a DESK0 killed row alone means NOT-RUNNABLE)

- CANDIDATE: health_ok, coherent, ctx == 163840, guard == none, decode_tps >= 5.0,
  ttft_2k_s <= 120, min_memavail_mib >= 2048, max_sampler_gap_s <= 15.
- RUNNABLE-NOT-USABLE: health_ok, coherent, guard == none at either ctx, not CANDIDATE.
- NOT-RUNNABLE: everything else.
- Output line exactly: `VERDICT: <V> GO=<yes|no>`; GO = yes iff CANDIDATE.

## Rationale

- decode_tps_min 5.0: at 5 t/s a ~1000-token reasoning answer takes ~200 s — the slowest
  interactive "ask the big model" loop we would still accept, and the floor for a comparison
  bench inside a ~2 h window.
- ctx_target 163840: the code-model-replacement-bar context floor (>= 163840 ctx).
- ttft_2k_s_max 120: 120 s for a ~2048-token prefill means prefill >= ~17 t/s.
- min_memavail_mib_min 2048 / max_sampler_gap_s_max 15: the guard thresholds — a probe that
  trips the guard or stalls the host is not a usable configuration.
- ctx_fallback 32768: one pre-registered re-run after a memory load failure at 163840; it can
  reach RUNNABLE-NOT-USABLE, never CANDIDATE.
- desk_kill.optimistic_tps_max 2.5: the Phase 0 kill rule. If the optimistic estimate
  (ssd_seq_mbps / (bytes_per_token x (1 - h)), h from ALL RAM (MemTotal - 4 GiB) plus spare VRAM,
  x 2 skew credit) is below 2.5 t/s, even a doubled, contention-free, cache-friendlier reality
  cannot plausibly clear 5 t/s, so the window is not spent.
- p2_unblock: the split-out tandem.cpp spike (P2) is unblocked iff this spike's verdict is not
  CANDIDATE AND (measured P1 decode, or the D0 optimistic estimate if desk-killed) x 1.9
  (published tandem/llama.cpp ratio 14.2/7.4) >= 5.0. FINDINGS prints `P2_UNBLOCK=<yes|no>`.
