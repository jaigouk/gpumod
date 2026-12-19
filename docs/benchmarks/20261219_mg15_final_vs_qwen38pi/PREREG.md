# PREREG — Final run: mg15-q4xl-low vs qwen38-27b-pi-q4xl-mtp (C6b-style promotion gate)

Ticket: gpumod-ysa9 (task). Committed **before** the first result artifact.
Author: pi agent session, 2026-12-19. Thresholds are **frozen**; post-hoc
changes are errata only, never silent re-scoring.

## Research question

Does `mg15-q4xl-low` (Muse-Glimmer-1.5-30B UD-Q4_K_XL, effort low, ctx 131072)
replace `qwen38-27b-pi-q4xl-mtp` as the coding-agent model, when both arms are
SERVED IN-WINDOW (paired) at 15 coding iterations and paired AgentWorld — the
promotion gate the gpumod-9gci screen's committed rule requires?

## Arms (both served in-window)

| Arm | Registry id | Port | Sampler | Notes |
|---|---|---|---|---|
| pi twin | `qwen38-27b-pi-q4xl-mtp-nb` | 7128 | `non_thinking` | pi's v1.1.1 twin (same as the 20261205 screen arm); ctx 163840 q4_0 KV + MTP per its preset |
| MG low | `mg15-q4xl-low` | 7146 | `muse_default` | ctx 131072 q8_0 KV, effort low (preset 02e9dd6) |

Paired design (unlike the screen, where pi came from storage): both arms run
inside the same window on the same card so protocol/temperature/driver state is
shared; each arm's own sampler recipe via `--sampler` (the deciding-protocol
convention from 20261205).

## Protocol

- Coding: L1–L5, **15 iterations per arm** (75 levels), max tokens 32768,
  fence-v2 grader (`scripts/run_qwen36_benchmark.py`).
- AgentWorld: `--sample 2` (n=14), judge `claude -p --model opus`,
  `--gen-max-tokens 32768`, per-arm `--sampler`
  (`scripts/run_agentworld_benchmark.py`).
- Isolation: same committed harness — link integrity PASS (0 bad bytes) before
  GPU work, `/run/egpu-link-unsafe` abort, mode blank + llama-swap + both
  code-mode members blocked (RefuseManualStart with refused-start check),
  per-arm contamination watchdog, restore + /health on :7140/:7145.
- Report dir: `docs/benchmarks/20261219_mg15_final_vs_qwen38pi/`.

## Decision rule (quality-first-v1, frozen NOW)

Let `score(arm)` = coding mean over 15 iterations; `AW(arm)` = AgentWorld mean
(n=14). **ADOPT `mg15-q4xl-low`** iff ALL:

- **F1 (non-inferiority, coding):** `score(MG) ≥ score(pi) − 2.0`
  (2-point margin on a 0–100 suite, one L5 = 10 points, so the margin tolerates
  a single worst-iteration hiccup but not a systematic drop).
- **F2 (levels):** MG passes ≥ 73/75 levels (≥ 97% of levels; pi's known
  grader-artifact class excluded by fence-v2 on both arms).
- **F3 (AgentWorld paired non-inferiority):** `AW(MG) ≥ AW(pi) − 10`
  (the same 10-point margin as the screen rule; protocol-sensitive judge).
- **F4 (fit):** MG served ctx ≥ 131072 and VRAM peak leaves ≥ 1000 MiB free
  (measured in-window, not from the smoke).

Otherwise **KEEP `qwen38-27b-pi-q4xl-mtp`**.

Statistical treatment (Holm): the two primary families are F1 (coding) and F3
(AgentWorld). If MG passes F1+F2 but fails only F3, verdict is KEEP with a
"coding-strong / world-model-weak" annotation; if it passes F3 but fails F1 or
F2, KEEP outright. No re-rolls: the window's numbers are final; a contaminated
arm is re-run only under the contamination clause (results renamed
`*.contaminated`), and the replacement run is committed as its own artifacts.

## Known caveats (declared before the run)

- The screen (gpumod-9gci) carried a grader mismatch (pi stored, old grader);
  THIS run eliminates it: both arms run fence-v2 in-window.
- pi preset serves 163840 ctx; MG 131072 — ctx is a per-arm preset property,
  not an arm change; recorded in the report.
- MG effort `low` only (the xhigh arm was rejected at screen: R1 fail + Tc ×15).
- A 902 MiB driver Reserved bucket may be present (gpumod-ztvm finding); pi's
  22938 MiB peak + MG's 15966 MiB are both far below the usable floor either way.

## Abort / contamination

Per-arm Xid delta > 0 → stop, record on gpumod-fibk, no blind retry. Foreign
compute PID → CONTAMINATION → rename that arm's results `*.contaminated`, fix,
re-run. MemAvailable < 2 GiB → stop the arm.

## Deliverables

`PREREG.md` (this file, first commit) · `run_final.sh` · one `result_*.json` +
`result_agentworld_*.json` per arm · `README.md`, `REPORT.md` (charts from all
committed JSONs, both arms side by side) · `verdict.md` (rule applied
mechanically) · `artifacts/isolation_log_final.txt` · `vram_peak.tsv` ·
`run.log`. PII gate before every commit.

Timebox: ~1 GPU day (gpumod-ysa9).
