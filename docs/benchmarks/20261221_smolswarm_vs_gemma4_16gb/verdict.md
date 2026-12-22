# Verdict — SmolSwarm-9B Q8_0 declared arm vs gemma4-12b-qat-mtp-q4-multi2 (16 GB dGPU host)

**Outcome: KEEP `gemma4-12b-qat-mtp-q4-multi2`. The line closes.**

The decision rule is conjunctive (ALL of D1–D4 → ADOPT-candidate; ANY failure →
KEEP). D3 fails; the outcome is therefore KEEP regardless of D1/D2/D4. No
smaller-quant fallback is tried (operator ruling — a fallback ladder would be a
new ticket with its own PREREG). No tuning is applied after numbers are seen.

All numbers below are re-read from the committed artifacts
(`fit_table.tsv`, `journal_smolswarm-9b-q8-4x131072-kv4.txt`,
`needles_smolswarm-9b-q8-4x131072-kv4.jsonl`, `result_*.json`,
`result_agentworld_*.json`); window: 2026-12-21, exclusive reclaimed window,
RTX 4060 Ti 16 GB, nvdriver (`nvidia_rs`), llama.cpp build 9784, driver
580.196.07. Xid delta 0. Both arms served in-window; incumbent first.

## D1 — serve: PASS

- Boot: OK at the declared shape (`fit_table.tsv` final row). The 9784
  auto-fit (`common_fit_params`) aborted itself — `n_gpu_layers already set by
  user to 999` — so nothing was resized; the served shape is exactly the
  declared one.
- Journal (raw server lines): `initializing slots, n_slots = 4`; four
  `new slot, n_ctx = 131072` lines (slots 0–3); llama-core warn
  `n_ctx_seq (131072) < n_ctx_train (262144)`.
- `n_ctx_slot = 131072`: asserted directly by the per-slot log lines and by
  the derived partition arithmetic (131,072 = 524,288 / 4).
- `kv_unified = 'false'`: derived — with the pool at 524,288 and 4 slots,
  n_ctx_seq = 131,072 is exactly the partition path (a unified pool would give
  n_ctx_seq = 524,288). Build 9784 suppresses the llama-core INFO param dump,
  so the derived form is the observable evidence; recorded as derived in the
  journal artifact.
- Needles 3/3 at depth 0.1/0.5/0.9 at ctx 131,072.
- 4-concurrent probe: 4x200.

## D2 — fit: PASS

- VRAM peak 15,243 MiB ≤ 15,380 (1,137 MiB free ≥ 1,000 bar; projection was
  ≈14,586 — measured 657 MiB higher, bar still holds).
- Whole-arm warm RSS peak 9,377 MiB ≤ 10,240 (watchdog covered boot, needles
  and the concurrency probe; MemAvailable min 12,559 MiB ≥ 2 GiB floor).

## D3 — quality: FAIL

- Coding mean (L1–L5 × 5 iterations = 25 levels, fence-v2): declared arm
  **69.0** (per-iteration totals 90, 100, 50, 15, 90) vs incumbent
  `gemma4-12b-qat-mtp-q4-multi2` **100.0** (100 × 5).
- The rule requires STRICTLY beating the incumbent's in-window coding mean;
  parity is not enough. 69.0 < 100.0 → fail. The iteration-4 collapse (15/100)
  shows the 9B swarm is unstable under its frozen temp 1.0 / top_p 1.0 /
  top_k 40 recipe — tuning it post-hoc is not permitted (PREREG frozen).
- AgentWorld for the record: declared arm 30.36 vs incumbent 38.93 overall
  mean (14 scored samples each, same 7-domain set, no truncations).

## D4 — latency/AgentWorld: PASS (moot given D3)

- AgentWorld mean 30.36 ≥ incumbent 38.93 − 10 = 28.93 ✓
- Coding time-to-finished-answer (mean_total_ms): declared arm 16.9 s vs
  incumbent 35.2 s → 0.48× ≤ 2.0× bar ✓ (the swarm answers faster in wall
  time; its decode rate is lower — 29.6 vs 78.8 tok/s — but its answers are
  shorter, partially because failed levels end early).

## Errata (mechanical fixes during the window, no threshold moved)

1. The PREREG launch line carried `--load-mode mmap --lazy-mode on` — flags
   that exist in llama.cpp v1.1.1 but not in build 9784; the first window
   attempt died instantly on the unknown argument (fit_table.tsv row 1,
   boot=FAIL). Omitted both; mmap is the 9784 default, so the intent
   (mmap-backed weights, no pinning; `GGML_CUDA_NO_PINNED=1` kept) is
   preserved. Recorded in commit `0f6b2df6`.
2. Build 9784's server logger suppresses llama-core INFO, so the
   `n_ctx_slot`/`kv_unified` param dump never reaches the log; the journal
   artifact records the raw per-slot/warn lines plus the derived mapping
   above. Commit `d623ffcb`.
3. Restore-order fix: the pre-run steady state on this host is the incumbent
   member unit ON the card while the k3s gemma pod fails admission (rollback
   tier); the first restore scaled k3s up first and the member could not
   start again. Member is now restored before k3s (commit `0f6b2df6`).

## What would change the outcome

Nothing within this spike's rules. A SmolSwarm ADOPT would need a new
operator decision — e.g. a sampler/temperature re-PREREG for the swarm recipe
(the iteration variance suggests the recipe, not the architecture, is the
primary suspect) — with its own pre-registered rule and a fresh window.
The integration spike (preset + routing + pi-swarm wiring) is NOT executed on
a KEEP outcome.
