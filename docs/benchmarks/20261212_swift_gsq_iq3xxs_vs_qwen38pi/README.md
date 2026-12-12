# Swift Qwen4-35B-A3B GSQ-RCO IQ3_XXS vs Qwen3.8-pi — screen pre-registration (RTX 4090, 2026-12-12)

**Status: PRE-REGISTRATION.** Written and committed before any screen number exists
(gpumod-n34r). The screen run, the verdict and the results are added below by part 2
(gpumod-v1rx). Nothing in the rule section changes after the first arm's numbers.

**Host:** RTX 4090 24 GB eGPU (PCIe Gen1) · **Driver:** nvidia_rs 0.2.0 + 580.196.07 ·
**Engine:** llama.cpp v1.1.1 for every arm

## Question

The 20261210 screen ([../20261210_gsq_iq3xxs_vs_qwen38pi/README.md](../20261210_gsq_iq3xxs_vs_qwen38pi/README.md))
tested ISTA-DASLab's GSQ-RCO IQ3_XXS build of Qwen4-35B-A3B against our coding-agent model
**pi** and ended in a futility **KEEP**. Its xhigh arm was the only perfect coder (25/25,
100.0), but it missed the AgentWorld bar (38.2 vs 48.93) and took 31.92 s per coding answer,
4.8× pi's 6.62 s and outside the 2× cap.

`ukisai/Swift-Qwen4-35B-A3B-GSQ-RCO-GGUF` is a reasoning-efficient post-train of the same
base on the **exact ISTA per-tensor allocation**: only the weights differ, its n-gram table is
byte-identical to ISTA's, and the MTP layer is unchanged. The card claims 48–54% fewer
thinking tokens, plus 7 pp on Terminal-Bench 2.1 and 7.1 pp on LiveCodeBench vs the base,
trained and measured at effort xhigh.

**Does Swift close the AgentWorld gap or the speed gap enough to pass the same
pre-registered screen rule against pi?**

## Arms

| # | Registry / preset id | Port | Model | Effort | Role |
|---|---|---:|---|---|---|
| I | `qwen38-27b-pi-q4xl-mtp-nb` | 7128 | pi twin (Qwen3.8-27B + pi LoRA, UD-Q4_K_XL, MTP n2), v1.1.1 | thinking off | incumbent, re-run fresh in the same session |
| S-x | `swift-qwen4-35b-gsq-iq3xxs-xhigh` | 7141 | Swift IQ3_XXS + ISTA Q8_0 n-gram table, 262144 ctx, MTP n1 | xhigh (kwarg) | challenger: the card's own setting |
| S-h | `swift-qwen4-35b-gsq-iq3xxs` | 7142 | same | template default (high) | challenger |
| K | `qwen4-35b-gsq-iq3xxs-xhigh-mtp` | 7144 | ISTA IQ3_XXS + the same Q8_0 table, same block | xhigh | knowledge arm: measured, never adoptable |

- **I is re-run, not reused.** The 20261211 pi run on this driver used AgentWorld
  `--gen-temp 0.6` and 15 iterations; the screen uses `--sampler non_thinking` and 5.
- **K is re-run, not reused.** The 20261210 ISTA numbers were taken on stock 580.159.03.
- **S-x vs K is the one-variable comparison:** same allocation, ctx, flags, kwarg, driver
  and session; only the weights differ.
- **No ISTA-high control.** S-h vs the 20261210 high arm is directional only.
- **No Swift low arm** (operator decision 2026-12-11): the card trains and benchmarks at
  xhigh/high.
- **Adopted block (all three Qwen4 arms): ctx 262144 + MTP n1** (embedded head, q8_0 draft
  KV), no FA, q8_0 K/V, `--parallel 1`. The planned block was 524288 without MTP. On this
  driver it left only 827 MiB VRAM free (Edge case 1; the old driver left 1204). The
  operator then chose 262144 + MTP n1 from probe M: n1 at 262144 leaves 3259 MiB free and
  decodes +18% (Swift) / +15% (ISTA). K is therefore
  `qwen4-35b-gsq-iq3xxs-xhigh-mtp`, the ISTA xhigh preset on that block; the original
  ISTA presets are untouched.
- **Smoke finding (descriptive):** K missed the needle at depth 0.1 at 262144 (the answer
  degenerated to "3333…"); both Swift arms found all three. E2 is a challenger rule and K
  is never adoptable, so this is reported and not retried.

Swift files: revision `a8525bde2c99870b6a82ea348268cd88faad8403`, shard 1 sha256
`f16bc2bd2fec98d1b9157920e7d02cd7aa7aa5f6d7fa950d97e5a02ca3ec1a8c`
([smoke/hashes.md](smoke/hashes.md)). The E2 rows (adopted ctx, VRAM headroom, needles),
long-generation gate, effort token counts and the two descriptive probes are in
[smoke/ladder.md](smoke/ladder.md).

## Pre-registered verdict rule (rule §5)

Copied verbatim from gpumod-n34r. The only substitution is the K id: the knowledge arm is `qwen4-35b-gsq-iq3xxs-xhigh-mtp`, the ISTA xhigh preset on the adopted block, wherever the rule names `qwen4-35b-gsq-iq3xxs-xhigh`.

- **Challengers:** S-x and S-h. **Knowledge arm:** K, measured and never adoptable. **Incumbent:** I (fresh, same session).
- A challenger is **promotion-eligible** only if ALL hold:
  1. **PASS:** 25/25 coding levels, min score 100 (5 iterations × L1-L5).
  2. **E2:** its single adopted row in `D/smoke/probes.jsonl` has ctx ≥ 131072, `vram_free_mb` ≥ 1000, and needles found at 0.1/0.5/0.9 at that ctx.
  3. **AW:** AgentWorld mean ≥ AW(I) − 10 (n = 14, own `--sampler` recipe, judge opus).
  4. **Speed:** Tc ≤ 2.0 × Tc(I) and Ta ≤ 2.0 × Ta(I), from `verdict.json` `tc`/`ta`. This applies **regardless of whether I passes PASS**.
  5. **Integrity:** no `XID` and no `CONTAMINATION` line for the arm in the run's `isolation.log`.
- **Mechanics:**
  - (1)-(3) → `screen/promotion.json` (S-x and S-h only).
  - (1)-(4) → `verdict.json` via `--rule 'ru5q:25/25+AW>=pi-10+Tc<=2x+Ta<=2x' --knowledge-arm qwen4-35b-gsq-iq3xxs-xhigh`. Rule (4) is re-applied by hand when I fails PASS.
  - If I fails PASS and a challenger is adoptable, the BLOCKED path applies: re-run I once in the same session into `D/rerun/` and pass `--incumbent-rerun D/rerun`. E1 keeps the original AW(I).
- **`verdict.json` ADOPT(winner) is read as PROMOTE(winner) to the final round; never a production adoption.**
- **Outcomes:**
  - No eligible challenger → **KEEP pi** (futility stop).
  - At least one eligible → **PROMOTE** the top by `rank_key` (levels → coding mean → AW → −Tc, at most 2), which opens a final-round ticket. Production stays pi.
- **Descriptive only (no decision power):** probe A (MTP n1 at 262144) and probe B (records recall) results; a recall failure at the largest target is reported as a limit on the usable-context claim, not a rule input. Also S-x vs K deltas (coding, AW, Tc, Ta, median coding reasoning tokens). The card's claim is checked as `1 − median_reasoning(S-x)/median_reasoning(K)`.
- **Disclosure:** the 20261210 `verdict.json` used `q545+E1+E2`; this bench uses ru5q. The screen rule is unchanged.
- No threshold changes after the first arm's numbers. Any added arm is a disclosure (gpumod-us6p precedent).
- **Prior estimate (not part of the rule):** old-driver ISTA xhigh used ~1390 reasoning of ~2440 completion tokens. A 50% reasoning cut gives ~28% fewer tokens, so Tc ≈ 23 s against a cap of ≈ 12-13 s. The speed cap is the likely binding condition.

### Amendment A1 — strict parity (operator, 2026-12-12, before any screen number)

The operator's requirement for any replacement of the coding-agent model is **≥ 160K
context without giving up quality or speed** relative to today's pi (20261211 nvdriver
report: 163840 ctx, coding 100.0 / 25/25, Tc 6.14 s, decode 75.7 t/s, AgentWorld 53.6).
Rule §5 above is looser (ctx ≥ 131072, AW ≥ pi − 10, Tc/Ta ≤ 2×), so the **deciding rule is
tightened**. It was amended on 2026-12-12, after the smoke started but before this README
was committed and before any screen number existed. A challenger is promotion-eligible only
if ALL hold:

1. **PASS:** 25/25 coding levels, min score 100 (unchanged).
2. **E2:** its single adopted row has ctx **≥ 163840**, `vram_free_mb` ≥ 1000, needles found
   at 0.1/0.5/0.9 at that ctx.
3. **AW:** AgentWorld mean **≥ AW(I) − 5**.
4. **Speed:** Tc **≤ 1.05 × Tc(I)** and Ta **≤ 1.05 × Ta(I)** (the ±5% tie band of the
   etq5.4 rule), from `verdict.json` `tc`/`ta`, applied by hand in every case.
5. **Integrity:** unchanged.

`promotion.json` and `verdict.json` are still produced by the ru5q mechanics above, and
both are reported. They are inputs: a challenger they would promote still has to clear
A1 (2)-(4) by hand. **Production is unaffected either way.** Code mode stays pi
(`modes/code.yaml` and the prod preset are not touched by this bench), and any change to
it is decided by the operator after the final report.

`D` is this directory. The commands part 2 runs (rule mechanics above, nothing else):

```bash
D=docs/benchmarks/20261212_swift_gsq_iq3xxs_vs_qwen38pi
uv run python -m gpumod.benchmarks.screen_promotion --results-dir $D/screen --probes $D/smoke/probes.jsonl \
    --incumbent qwen38-27b-pi-q4xl-mtp-nb --challenger swift-qwen4-35b-gsq-iq3xxs-xhigh \
    --challenger swift-qwen4-35b-gsq-iq3xxs --write $D/screen/promotion.json
uv run python -m gpumod.benchmarks.verdict --results-dir $D/screen --probes $D/smoke/probes.jsonl \
    --incumbent qwen38-27b-pi-q4xl-mtp-nb --challenger swift-qwen4-35b-gsq-iq3xxs-xhigh \
    --challenger swift-qwen4-35b-gsq-iq3xxs --challenger qwen4-35b-gsq-iq3xxs-xhigh-mtp \
    --knowledge-arm qwen4-35b-gsq-iq3xxs-xhigh-mtp --rule 'ru5q:25/25+AW>=pi-10+Tc<=2x+Ta<=2x' \
    --write $D/verdict.json
```

Why the speed caps are re-applied by hand: `verdict.py` applies them only when the incumbent
passes PASS, so if pi fails PASS and the re-run also fails, its best adoptable arm would be
ADOPTed with no speed check. Rule (4) closes that gap in every case.

## Results

Screen run 2026-12-12 02:52–03:50 (4 arms, all to the end; no XID, no CONTAMINATION; Xid
count 2 before and after; prod pi restored healthy on :7121). Full tables, charts and errata:
[REPORT.md](REPORT.md).

**Verdict: KEEP pi.** No Swift arm clears amendment A1. Production is unchanged.

| Arm | Levels | Coding | AW | Tc (× pi) | Ta (× pi) | A1 |
|---|---:|---:|---:|---:|---:|---|
| I pi-nb | 24/25 | 95.0 | 52.1 | 6.63 s | 35.95 s | incumbent |
| S-x Swift xhigh | 24/25 | 95.0 | 41.1 | 12.24 s (×1.85) | 27.07 s (×0.75) | fails PASS, AW, Tc |
| S-h Swift high | **25/25** | **100.0** | 42.5 | 11.01 s (×1.66) | 17.77 s (×0.49) | fails AW (bar 47.14), Tc (cap 6.97 s) |
| K ISTA xhigh | 24/25 | 98.0 | 33.9 | 18.37 s (×2.77) | 19.85 s (×0.55) | knowledge arm |

- `screen/promotion.json` promotes S-h (AW 42.5 vs the −10 bar of 42.14). `verdict.json` returns
  BLOCKED, because pi failed PASS while S-h was ru5q-adoptable. The incumbent re-run was not
  run because it cannot change the A1 outcome: E1 keeps the original AW(I), and S-h's Tc
  would need pi's Tc ≥ 10.49 s. Details are in REPORT.md.
- **S-x vs K** (weights only): coding 95.0 vs 98.0, AW 41.1 vs 33.9 (+7.1), Tc −33%,
  Ta +36%, median coding reasoning tokens 831 vs 1248.
- **The card's claim:** 1 − 831/1248 = **33.4%** fewer reasoning tokens than ISTA at
  xhigh (card: 48–54%; smoke effort probe: 24%).
