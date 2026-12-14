**Verdict: KEEP `qwen38-27b-pi-q4xl-mtp` (Qwen3.8-27B + pi LoRA, thinking off) for the pi.dev coding agent — the screen stopped early because nothing qualified, confirmed with the post-hoc xhigh arm.**

| | pi (v1.1.1 twin) | A1 (IQ3_XXS, high) | A2 (IQ3_XXS, low) | A3 (IQ3_XXS, xhigh, post-hoc) |
|---|---:|---:|---:|---:|
| Coding (L1-L5, 5 iterations) | 97.0, 24/25 levels | 95.0, 24/25 levels | 98.0, 24/25 levels | **100.0, 25/25 levels** |
| PASS all coding (min 100, 25/25) | no | no | no | **yes** |
| Time to finished answer, coding (Tc) | **6.62 s** | 24.84 s (×3.8) | 13.64 s (×2.1) | 31.92 s (×4.8) |
| Time to finished answer, AgentWorld (Ta) | 38.7 s | **22.4 s** | 27.8 s | 26.9 s |
| AgentWorld score (n = 14, own `--sampler` protocol) | **58.9** | 46.4 | 42.1 | 38.2 |

Why KEEP pi:

- **A3 (xhigh) is the only arm that passes the 25/25 levels condition — and it has the worst AgentWorld score of the three challengers (38.2, 10.7 under the bar).** The screen rule requires all three conditions and A3 fails two of them: AgentWorld < bar, and Tc 31.92 s = 4.8× pi (outside the ≤ 2× speed cap). The futility stop stands; `screen/promotion.json` (`futility: true`, now including A3, re-check OK) and `verdict.json` (recomputed over all four arms) record the same KEEP.
- **The card's headline is measured at effort xhigh; A3 is the card-fidelity arm.** Its perfect coding run (100.0, the only 25/25 in the whole screen) shows the IQ3_XXS file can match or beat pi on the coding suite at the card's own setting — but it makes the AgentWorld loss bigger, not smaller: xhigh's extra reasoning never engaged in AgentWorld (median 19 reasoning tokens vs 1156 in coding; the effort knob changed neither the AW recipe's behavior nor the score).
- **A2 (`-low`) scores 98.0 coding at 2.06× pi's Tc**: above pi's 97.0 and the earlier thinking arm (97.0, 25.0 s, > 3× pi), below the 2026-12-05 retune screen's `-low` arm (100.0, 1.71× pi's Tc, but 37.1 AW). It is still outside the pre-registered ≤ 2× speed cap. The screen rule requires all three conditions and A2 fails two of them: one L5 miss (24/25) and AW 42.1, 6.8 points under the bar.
- **A1 (`high`) fails the same two ways**: one L2 miss and AW 46.4, 2.5 under the bar, at 3.8× pi's Tc.
- **The challengers ran MTP-less against an MTP-n2 incumbent.** The smoke ladder rejected the GSQ build's embedded MTP draft head on this host (every context size where draft-MTP loads leaves < 1000 MiB VRAM free — 768 MiB at 393216, 204 MiB at 458752 with a 256 token micro-batch, load OOM at 458752+ub512); the freed VRAM went to context instead (524288 vs pi's 163840). The ≤ 2× speed-cap rule is unchanged, so pi keeps its drafting advantage by design.
- **The Q8_0 n-gram table is unbenchmarked upstream** (the card's numbers were measured with the BF16 table, which cannot fit this host's RAM). The end-task numbers here are its first benchmark; the BF16-table follow-up was evaluated and declined (2026-12-12): the 41 GB table against 29 GiB of RAM leaves ~4–5 GiB headroom over the 2 GiB floor, and the Unsloth data says the BF16 table is no more accurate than Q8_0.

Errata / context:

1. **A1/A2's two screen misses are partial test credit scored 0** (a grading-script artifact family, fixed in an earlier bench and tracked separately): pi it3 L4 (1/2 tests, 0/15), A1 it4 L2 (2/3 tests, 0/25), A2 it4 L5 (4/5 tests, 0/15). Stored results are not re-scored in place. This does not change the verdict: even with its level re-scored as a pass, each challenger still misses the AgentWorld bar on its own numbers.

   > **Erratum (gpumod-07zz, 2026-12-14):** Item 1 misattributes two of these three misses. `qwen38-27b-pi-q4xl-mtp-nb/iter_03/L4` (pi) and `qwen4-35b-gsq-iq3xxs/iter_04/L2` (A1) were fence-selection errors: the grader of the day graded an earlier draft fence, and under fence-v2 (last self-contained answer fence, gpumod-n40t.4) the final answer passes (see the gpumod-ckpk erratum in this bench's README). The third, `qwen4-35b-gsq-iq3xxs-low/iter_04/L5` (A2, 4/5 tests), is a real failure: fence-v2 grades the same code and it still fails. "Partial test credit scored 0" names the scoring rule (a level earns its points only when every test passes), not a grading artifact. Item 1 also gives A2 it4 L5 as "0/15"; the stored level is worth 10 points (`points_possible`), so it reads 0/10. Stored results are not re-scored, and the item above stays as first written. Verdict unchanged: KEEP pi; A1 and A2 still miss the AgentWorld bar (46.4 and 42.1 < 48.93).

2. **This is the screen report, not the final run.** 5 iterations per arm (25 levels): one failed level moves an arm from eligible to not eligible. No final follows here — the futility stop is the end point (the final round was conditional on a promoted finalist).
3. pi scores AW 58.9 under its own `non_thinking` recipe — higher than the 47.5 of the 2026-12-05 retune screen — so the −10 allowance bar was 48.93, not 37.5.
4. At n = 14 the AgentWorld gaps are noisy: the paired difference against pi has a standard error of about 8 points for A1 and 6 for A2. The screen rule is a rule on means and was applied as pre-registered. A3's −20.7 gap is outside that noise band.
5. **A3 is a post-hoc arm** (run 2026-12-08 after the futility stop, same script/protocol, smoke row `adopt_xhigh_524288`): it answers "was the screen unfair to the card's xhigh setting?" — the rule was not edited; the promotion/verdict recompute is a disclosure.
