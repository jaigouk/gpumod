# Verdict — Muse GSQ-RCO IQ3_XXS vs mg15-q4xl-low-3x349k (gpumod-4eip, quant-parity-v1)

Applied mechanically from `PREREG.md` (committed 364fb90f, before any result
artifact) against the in-window result JSONs. Numbers re-measured from the
committed artifacts at verdict time.

- F1 coding NI: score(GSQ) 100.0 ≥ score(MG) 100.0 − 2.0 = 98.0 ✓
  (result_mg15-gsq-rco-iq3xxs.json / result_mg15-q4xl-low.json,
  summary.stats.mean, 15 iterations each)
- F2 levels: GSQ 75/75 ≥ 73/75 ✓ (both arms a perfect 75/75)
- F3 AgentWorld NI: AW(GSQ) 59.29 ≥ AW(MG) 56.79 − 10 = 46.79 ✓
  (n=14 paired, judge claude -p --model opus; the candidate scored +2.5 HIGHER)
- F4 fit: adopted rung 349696 ≥ 262144 ✓; in-window VRAM peak 18,662 MiB →
  4,987 MiB free of 23,649 usable ≥ 1000 ✓ (vram_peak.tsv + isolation_log);
  3-concurrent OK ✓ — see the errata below for where this was measured.
- F5 retrieval: NIAH needles 3/3 at depths 0.1/0.5/0.9 at 349,696 on BOTH arms,
  in-window (niah_inwindow.jsonl, F5_PROBE lines) ✓

Errata (evidence location, not a rule change): the window harness inherited
cascade3's per-arm flow, which has no dedicated 3-concurrent stage; F4's
concurrency evidence is the G2 smoke row at the ADOPTED rung (r1_349696:
concurrent_ok 3/3, same pool, same flags, same session) plus the in-window
launch checks (--parallel 3 verified in argv both arms). The G2 concurrent
decode-collapse observation at 524k×3 (0.4-1.0 t/s) is reported, not patched,
per the frozen no-post-hoc-changes rule; at the parity rung the parallel
needles completed correctly.

Verdict: ADOPT mg15-gsq-rco-iq3xxs

Every frozen clause passed; the
candidate is non-inferior on all three quality endpoints (equal coding,
higher AgentWorld) at exactly the incumbent's serving geometry with 4.5 GiB
less VRAM at peak. The production cutover (modes/code.yaml member flip,
llama-swap alias, docs/coding_model.md history) is a SEPARATE follow-up
ticket and has NOT happened here.
