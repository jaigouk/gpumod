# PREREG — Muse-Glimmer-1.5-30B GSQ-RCO IQ3_XXS vs mg15-q4xl-low-3x349k (quant-parity-v1)

Committed BEFORE the first result artifact. Thresholds frozen; post-hoc changes are errata only.
base-sha: 71699876

## Research question

Does `mg15-gsq-rco-iq3xxs` (Muse-Glimmer-1.5-30B **GSQ-RCO IQ3_XXS**, ISTA-DASLab,
sha256 744d7b43e7b256047920671588dc3e6ad6fb23b99f5cc68e512cfc856c620762, 12,627,774,976
bytes — same base model as the incumbent, per-tensor mixed quant, 3.00 bpw, card-reported
99.7% task-average recovery vs BF16) replace `mg15-q4xl-low-3x349k` (Muse-Glimmer-1.5-30B
UD-Q4_K_XL, muse_default, 3 × 349,696-token slots) as the coding-agent model? Same base
model, same chat template, same sampler recipe, same reasoning effort low — the only
variable is the weights quant. Secondary question (pre-registered ladder, answered in the
G2 smoke): what does the freed VRAM buy at the 3-slot serving shape?

## Arms (both served in-window, paired)

| Arm | Registry id | Service id | Port | Served from | Sampler |
|---|---|---|---|---|---|
| Incumbent MG low | `mg15-q4xl-low` | `mg15-q4xl-low-3x349k` (the production member preset) | 7149 | `presets/llm/mg15-q4xl-low-3x349k.yaml` | `muse_default` (temp 1.0 / top_p 0.95 / top_k 64 / min_p 0.0, `reasoning_effort low` server-side) |
| Candidate MG GSQ-RCO | `mg15-gsq-rco-iq3xxs` | `mg15-gsq-rco-iq3xxs` | 7157 | `presets/llm/mg15-gsq-rco-iq3xxs.yaml` | `muse_default` (identical recipe; effort `low` server-side) |

Adopted bin tag (G1, `smoke/feature_probe.md`): **muse-1.1.1** — the incumbent's build
(1.1.1-dev build 51, commit 1579b02) loads the GSQ-RCO IQ3_XXS file directly (health 200
~40 s, coherent generation, 10,140 MiB at ctx 4096, standard quant types; all serving
flags present). No new build; no bin-map edit; BOTH arms run the same engine build.

Adopted context rung (G2, `smoke/probes.jsonl` `r1_349696`): **349,696 per slot**
(pool 1,048,576 at `--parallel 3`) — exact incumbent parity. Ladder top-down:
r0_524288 FAILED the ≥1000 MiB-free gate (peak 22,802, free 861); r1_349696 PASSED all
conditions (peak 18,668, free 4,995, NIAH needles 3/3 at depths 0.1/0.5/0.9, 3-parallel
needle requests 3/3 correct, no guards, XID delta 0). Ladder stopped — r2 not probed.
Preset updated to the measured values (vram_mb 18,978 = peak + 310;
mmap_overhead_factor 0.88 from the measured MemAvailable drop).

## Paired context

**349,696 tokens per slot, both arms** — the adopted rung equals the incumbent's
per-request ceiling, so the paired run needs NO context compromise (cleaner than the
cascade3 window's 262144). The incumbent additionally gets no extra rung: the G2 ladder
rows are the candidate-side evidence; the incumbent's production geometry is the
comparison point itself.

## Decision rule (ADOPT `mg15-gsq-rco-iq3xxs` iff ALL)

- F1 coding NI: score(GSQ) ≥ score(MG) − 2.0 (0-100 suite, 15 iters, fence-v2)
- F2 levels: GSQ passes ≥ 73/75 levels
- F3 AW NI: AW(GSQ) ≥ AW(MG) − 10 (n=14 paired, judge `claude -p --model opus`)
- F4 fit: adopted rung ≥ 262144 per-slot AND in-window peak leaves ≥ 1000 MiB free AND
  3-concurrent OK (measured in-window, not from the smoke)
- F5 retrieval: NIAH needles 3/3 at depth 0.1/0.5/0.9 at the paired rung (349,696) on
  BOTH arms (paired, in-window — the F5 measurement; smoke rows are probe evidence)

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
  `:7157` candidate); sampler from the registry (`muse_default` both — proven by the
  ARMS identity check).
- AgentWorld: `--sample 2` (n=14) per arm (`scripts/run_agentworld_benchmark.py`),
  `--gen-max-tokens 32768`, judge `claude -p --model opus`.
- Isolation: integrity check PASS before GPU work; block llama-swap + rollback members
  (RefuseManualStart drop-ins), stop llama-swap, stop the iGPU sidecars, `mode switch
  blank`; the incumbent arm IS the production member unit (started explicitly as arm 1);
  client-side GPU consumers down before the window (scripted); restore = unblock +
  sidecars + `mode switch code` + restart llama-swap + health checks;
  `/run/egpu-link-unsafe` → STOP.
- tmux: `bench` session runs the script; separate `monitor` session (nvidia-smi,
  journalctl, free/dmesg). MemAvailable watch is load-bearing (2.69 GB BF16 token
  embedding is RAM-resident at any -ngl).
- Launch checks: engine_argv launch-check rows wired into the run script (one row per
  arm start), committed to `smoke/launch_checks.jsonl`.

## Known caveats (declared before the run)

- Same engine build both arms (muse-1.1.1) — no version confound (unlike the cascade3
  window, whose candidate needed a newer build).
- The card's eval numbers were measured at reasoning effort `xhigh`; this run uses
  `low` (the incumbent's production setting) on BOTH arms. The quant's 99.7% recovery
  claim is card-reported at `xhigh`, not locally re-measured — the paired window is the
  local evidence at `low`.
- Concurrency decode collapse (G2 smoke, declared): at 524k×3 the parallel needle
  requests decoded at 0.4-1.0 t/s each (vs 28.7 t/s solo); at the parity rung the
  parallel needles still completed correctly (3/3 found). `concurrent_ok` in the frozen
  F4 means "3 concurrent requests complete with correct retrieval", matching the f57c
  precedent; decode-throughput collapse at saturation is reported in the README, not
  patched (no scheduler/flag change post-hoc).
- r0_524288 stands as the ladder's answer: the freed VRAM does NOT buy 524,288-token
  slots at 3-way concurrency (861 MiB free < 1000 gate). Idle headroom at the adopted
  rung is ~5 GiB (4,995 measured) — what that buys beyond parity is out of scope here.
- The candidate's G2-measured mmap_overhead_factor is 0.88 (vs the incumbent's 0.6) —
  its 2.69 GB RAM-resident BF16 embedding is covered by the measured drop; the RAM
  stop-rule (MemAvailable < 2 GiB) guards the window.
- Driver Reserved bucket 902 MiB (23,649 MiB usable); a gpu-reset that zeroes it moves
  the budget constants in `tests/unit/egpu_vram_budget.py` only (measured re-run).
- fit/quality numbers from the smoke (peak/free/needles/conc/tps) are probe evidence;
  F4/F5 are judged from the in-window serving, not the smoke.
- XID baseline at window open: 3 pre-existing entries in the boot journal (all older
  than the session); the guard watches for NEW Xids only.
