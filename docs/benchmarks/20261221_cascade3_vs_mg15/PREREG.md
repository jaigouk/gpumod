# PREREG — Cascade-3 30B-A3B IQ4_NL vs mg15-q4xl-low-3x349k (quality-first-v1)

Committed BEFORE the first result artifact. Thresholds frozen; post-hoc changes are errata only.
base-sha: 2dbc83df6183b1289f7576ef4d3b366a8b496ba6

## Research question

Does `cascade3-30b-iq4nl` (NVIDIA Nemotron-Labs Cascade-3 30B-A3B, Patriot imatrix
IQ4_NL, revision 9ef754b4, sha256 e83d1ba0…, hybrid 23 Mamba-2 + 23 MoE(128, top-6)
+ 6 attn, f16 KV) replace `mg15-q4xl-low-3x349k` (Muse-Glimmer-1.5-30B UD-Q4_K_XL,
muse_default, 3 × 349,696-token slots) as the coding-agent model, both arms served
in-window (paired) at 15 coding iterations + paired AgentWorld (n=14)?

## Arms (both served in-window, paired)

| Arm | Registry id | Service id | Port | Served from | Sampler |
|---|---|---|---|---|---|
| Incumbent MG low | `mg15-q4xl-low` | `mg15-q4xl-low-3x349k` (the production member preset) | 7149 | `presets/llm/mg15-q4xl-low-3x349k.yaml` | `muse_default` (temp 1.0 / top_p 0.95 / top_k 64 / min_p 0.0, `reasoning_effort low` server-side) |
| Candidate Cascade-3 | `cascade3-30b-iq4nl` | `cascade3-30b-iq4nl` | 7155 | `presets/llm/cascade3-30b-iq4nl.yaml` | `nemotron_cascade` (temp 1.0 / top_p 0.95 / top_k 0 / min_p 0.0, no penalties — the card recipe; thinking ON via template default) |

Adopted bin tag (G1, `smoke/feature_probe.md`): **muse-1.1.1** — the muse-1.1.1 build
(1.1.1-dev build 51, commit 1579b02) exposes `--moe-cache-mib`/`--moe-cache-cpu-share`/
`--moe-cache-fit` AND loads the pinned IQ4_NL file (health 200 ~65 s, coherent generation,
18,284 MiB at ctx 4096). The `latest` build (version 20, 1f66c3c) lacks the flags. No new
build; no bin-map edit.

Adopted context rung (G2, `smoke/probes.jsonl` `r0_load_262144`): **262144** — top of the
pre-registered ladder {262144 → 196608 → 131072}; peak 20,090 MiB, 3,573 MiB free
(≥ 1000 required), NIAH needles 3/3 at depths 0.1/0.5/0.9, no guards, XID delta 0.
Prefill ~2,215 t/s, decode ~112 t/s on the needle answers. Ladder did not descend.

## Paired context

**262144 tokens both arms** (the adopted rung; the incumbent's per-request ceiling is
349,696 — `docs/coding_model.md:15` — so one slot suffices; slots 2-3 stay idle). The
incumbent additionally gets a 262144 reference NIAH probe in-window (candidate-ladder
parity; the incumbent preset stays at its production 1M pool).

## Decision rule (ADOPT `cascade3-30b-iq4nl` iff ALL)

- F1 coding NI: score(C3) ≥ score(MG) − 2.0 (0-100 suite, 15 iters, fence-v2)
- F2 levels: C3 passes ≥ 73/75 levels
- F3 AW NI: AW(C3) ≥ AW(MG) − 10 (n=14 paired, judge `claude -p --model opus`)
- F4 fit: C3 served ctx ≥ 131072 AND VRAM peak leaves ≥ 1000 MiB free
  (measured in-window, not from the smoke)
- F5 retrieval: NIAH needles 3/3 at depth 0.1/0.5/0.9 at the adopted rung (262144) on
  BOTH arms (paired). (At the adopted top rung this is the same probe on both arms; the
  smoke candidate rows and the incumbent reference row are probe evidence, the in-window
  re-run is the F5 measurement.)

Otherwise KEEP `mg15-q4xl-low-3x349k`.

Statistical treatment: Holm across F1 (coding) and F3 (AgentWorld) as primary; F2/F4/F5
are gates. Passes F1+F2 but fails only F3 → KEEP with "coding-strong / world-model-weak"
annotation. No re-rolls; contamination events rename the affected arm's JSONs
`*.contaminated` and the replacement run is committed as its own artifacts (G8 checks
event count == artifact count); Xid delta > 0 → stop, record, no blind retry;
MemAvailable < 2 GiB → stop the arm.

## Protocol

- Coding: L1-L5, 15 iterations/arm (75 levels), max tokens 32768, fence-v2 grader
  (`scripts/run_qwen36_benchmark.py`), per-arm `--base-url` (`:7149` incumbent,
  `:7155` candidate) and `--sampler muse_default` / `--sampler nemotron_cascade`.
- AgentWorld: `--sample 2` (n=14) per arm (`scripts/run_agentworld_benchmark.py`),
  `--gen-max-tokens 32768`, judge `claude -p --model opus`.
- Isolation: integrity check PASS before GPU work; block llama-swap + rollback members
  (RefuseManualStart drop-ins), stop llama-swap, `mode switch blank`; the incumbent arm
  IS the production member unit (started explicitly as arm 1); client-side GPU consumers
  down before the window (scripted); restore = unblock + `mode switch code` + restart
  llama-swap + health checks; `/run/egpu-link-unsafe` → STOP.
- tmux: `bench` session runs the script; separate `monitor` session (nvidia-smi,
  journalctl, free/dmesg).

## Known caveats (declared before the run)

- Context is a per-arm property: the candidate serves 262144 as a hard window; the
  incumbent's prod preset carries the 1M pool (3 × 349,696 slots) — the paired context
  (262144) fits both, but the incumbent's long-context capability is preserved by design.
- Candidate thinking ON (template default) vs incumbent `reasoning_effort: low`
  server-side; both samplers are the published defaults of their models, no post-hoc
  trimming of thinking text.
- The candidate sampler (`nemotron_cascade`) is the card recipe, unmeasured locally
  before this run; runaway-repetition behavior (if seen) is reported, not patched
  (no repetition_penalty change post-hoc).
- The candidate's Mamba-2 state and MoE expert cache are inside the measured 20,090 MiB
  peak (ctx 262144, `--parallel 1`); multi-slot concurrency for the hybrid arch is
  out of scope for this ticket.
- Driver Reserved bucket 902 MiB (23,649 MiB usable); a gpu-reset that zeroes it moves
  the budget constants in `tests/unit/egpu_vram_budget.py` only (measured re-run).
- fit/quality numbers from the smoke (peak/free/needles/prefill/decode tps) are probe
  evidence; F4/F5 are judged from the in-window serving, not the smoke.
