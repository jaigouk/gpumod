# Qwen4-35B-A3B GSQ-RCO IQ3_XXS vs qwen38-27b-pi-q4xl-mtp (pi) — gpumod-95i6

Bench dir D. Sibling of the retune epic (gpumod-bqt2), 3-bit class. Challenger:
ISTA-DASLab GSQ-RCO IQ3_XXS (3.25 bpw non-uniform, card claims 100.2% of the BF16
task average at effort xhigh) + the Q8_0 n-gram table via `--ple` (not benchmarked
upstream — that measurement is part of what this bench produces). Incumbent: the pi
code-mode arm's byte-for-byte twin `qwen38-27b-pi-q4xl-mtp-nb`, prod blocked during runs.

## Status

- [x] Stage 0 — model download + hash verify vs pinned rev `59927ab1` (`smoke/hashes.md`).
- [x] Stage 1 — smoke ladder (`smoke/ladder.md`, `smoke/probes.jsonl`): rung 0 load check;
      rung (a) effort (low 386.0 / high 1550.6 / xhigh 1389.6 mean reasoning tokens, low =
      0.249×high); rung (b) ctx climb → adopted **ctx 524288** (1204 MiB free; 589824 does
      not fit); rung (c) MTP **REJECTED** (< 1000 MiB free at every ctx where it loads);
      rung (d) RAM → `mmap_overhead_factor` 0.35.
- [x] Stage 2 — screen (5 iterations coding + deciding AW n=14, promotion per
      `screen_promotion.py`): **futility stop** — no eligible arm (`screen/promotion.json`,
      `futility: true`), so Stage 3 never ran (gpumod-n40t.2 was still open, by design the
      pause point; the futility rule makes it the end point).
- [~] Stage 3 — skipped: futility stop after the screen (pre-registered outcome that saves
      ~6–8 GPU h).

## Arms

| arm | registry id | port | preset | effort |
|---|---|---|---|---|
| pi-nb | `qwen38-27b-pi-q4xl-mtp-nb` | 7128 | `presets/llm/qwen38-27b-pi-q4xl-mtp-nb.yaml` | non-thinking |
| A1 | `qwen4-35b-gsq-iq3xxs` | 7134 | `presets/llm/qwen4-35b-gsq-iq3xxs.yaml` | template default high |
| A2 | `qwen4-35b-gsq-iq3xxs-low` | 7135 | `presets/llm/qwen4-35b-gsq-iq3xxs-low.yaml` | low |

Sampler `QWEN4_THINKING` (1.0/0.95/20/0) for both GSQ arms — the card's thinking
defaults. Challenger runs no MTP (ladder rejected it) while pi runs MTP n2; the
pre-registered speed-cap rule (≤ 2× pi) is unchanged.

## Decision rule (pre-registered)

Screen: `screen_promotion.py` as-is (25/25 levels + E2 + AW ≥ AW_screen(pi) − 10, ctx
floor 131072; both GSQ arms run at 524288). Final: `quality-first-v1` defaults as pinned
in gpumod-n40t.2 (coding Newcombe NI 0.05, AW paired-t NI 10, Holm, E2 + 1000 MiB vram
floor, speed caps Tc, Ta ≤ 2.0× pi; ranking coding mean → AW paired diff → −Tc). No rule
edits after the screen; any deviation becomes an explicit disclosure here.

## Finalists

**None — futility stop.** `screen/promotion.json`: `futility: true`, `finalists: []`.
AW bar was AW_screen(pi) − 10 = 48.9286; both GSQ arms missed it AND the 25/25 levels
requirement:

| arm | levels | coding mean | AW mean | Tc (s) | reasons |
|---|---|---|---|---|---|
| qwen38-27b-pi-q4xl-mtp-nb | 24/25 | 97.0 | **58.93** | 6.62 | incumbent (not subject to promotion) |
| qwen4-35b-gsq-iq3xxs (high) | 24/25 | 95.0 | 46.43 | 24.84 | levels 24/25; AW < bar |
| qwen4-35b-gsq-iq3xxs-low | 24/25 | **98.0** | 42.14 | 13.64 | levels 24/25; AW < bar |

Notable: A2's coding mean 98.0 is above pi (97.0) and q545's thinking arm (97.0,
non-thinking 92.7), below the retune screen's `-low` arm (100.0, 1.71× pi's Tc, 37.1
AW). Its Tc 13.6 s is 2.06× pi's, still outside the pre-registered ≤ 2× speed cap (q545's
Tc was 25.0 s > 3× pi). The screen rule requires all three of 25/25 levels, E2 and
AW ≥ pi − 10, and A2 failed the first two. Both arms lost one coding level each (24/25,
same as pi), and AW trails by 12.5 / 16.8 points at n=14 (paired standard error about 8
and 6 points; the rule is a rule on means, applied as pre-registered).

All three coding misses (pi it3 L4, A1 it4 L2, A2 it4 L5) are partial test credit
scored 0 — the grader-artifact family tracked in `gpumod-ckpk`. Re-scoring them as
passes would not change the verdict: each challenger still misses the AW bar.

## Decision

**KEEP — pi (qwen38-27b-pi-q4xl-mtp) stays the production code-mode unit.** The
pre-registered screen rule produced a futility stop (`promotion.json` `futility: true`,
reproduced by `--check`), so the quality-first-v1 final (gpumod-n40t.2) never ran:
`verdict.json` (verdict.py from the screen dir under its own stricter `q545+E1+E2`
rule, no −10 allowance; the bqt2.5 pattern) records
`verdict: KEEP, winner: qwen38-27b-pi-q4xl-mtp-nb` with no arm passing. Caveats for any
future re-bench: the challenger ran MTP-less (ladder rung (c) rejected MTP on this host)
against an MTP-n2 incumbent under the unchanged ≤ 2× speed-cap rule, and the Q8_0
n-gram table remains unbenchmarked upstream — the end-task numbers above are its first
benchmark.
