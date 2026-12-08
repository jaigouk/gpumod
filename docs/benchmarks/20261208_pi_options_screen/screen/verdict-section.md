**Verdict: ADOPT `qwen38-27b-pi-q4xl-mtp-q5xl` (UD-Q5_K_XL base under the pi LoRA, MTP-less at 147456) — recomputed by `python -m gpumod.benchmarks.verdict` under the pre-registered rule `ru5q:25/25+AW>=pi-10+Tc<=2x+Ta<=2x`, no hand-flipped verdict.**

| | pi (v1.1.1 twin, incumbent) | S1 (sampler08) | S2 (xhigh, knowledge) | S3 (q5xl, ADOPTED) |
|---|---:|---:|---:|---:|
| Coding (L1-L5, 5 iterations) | 100.0, 25/25 | 100.0, 25/25 | 100.0, 25/25 | **100.0, 25/25** |
| PASS all coding (min 100, 25/25) | yes | yes | yes | **yes** |
| Time to finished answer, coding (Tc) | **6.49 s** | 6.98 s (×1.08) | 218.1 s (×33.6) | 10.99 s (×1.69) |
| Time to finished answer, AgentWorld (Ta) | 40.0 s | **36.6 s** | 128.5 s | 54.7 s (×1.37) |
| AgentWorld score (n = 14, own `--sampler` protocol) | 53.2 | 49.6 | 40.4 | **60.0** |
| Adoptable under the rule | incumbent | yes | no (knowledge arm) | **yes (winner)** |

Why ADOPT q5xl:

- **S3 is the only arm that raises quality:** AgentWorld 60.0 (+6.8 over pi) with 25/25 coding — the adapter card's "the closer the base is to the BF16 it trained on, the closer you get to the trained behavior" holds at Q5_K_XL on our workload. It stays inside the pre-registered speed caps (Tc ×1.69 ≤ 2×, Ta ×1.37 ≤ 2×), so the rule's winner is unambiguous. `sampler08` also qualified (AW 49.6 ≥ the 43.2 bar, ×1.08 / ×0.91 speed) but loses the pre-registered rank (levels, coding mean, AgentWorld mean, −Tc) on the AgentWorld axis, 49.6 < 60.0.
- **S2 (xhigh) answers the knowledge question: thinking on does NOT help the pi stack.** AW 40.4 (−12.8 vs pi, far outside the −10 bar and the n=14 noise band of ~6-8 points), coding Tc ×33.6 — the ~10.3K reasoning tokens per level bought nothing on our workload. This matches the adapter card's own quality-neutral-at-×4-tokens finding, with the multiplier measured here at ×34 for zero gain. It was pre-registered as never adoptable; its row is a disclosure.
- **S1 (the card's training sampling, temp 0.8 / top-p 1.0 / top-k off) is a wash:** coding 100.0 at ×1.08 Tc but AgentWorld −3.6, and it loses the rank to S3. The production NON_THINKING recipe (temp 0.7 / top-p 0.8) stays.
- **S4 (UD-Q6_K_XL) never ran: rejected at the smoke** — the weights alone (23.56 GiB) leave ~0.4 GiB of the card, so every ctx ≥ 131072 fails the KV allocation with or without MTP. Q8_0-class fidelity remains out of scope on this 24 GB host (both the base and the merged Q8_0 are ~28.6 GB).
- **S3 runs MTP-less while pi keeps MTP n2.** The Q5_K_XL base is 3.2 GB heavier and the MTP context did not fit at any eligible ctx (512 MiB short at 131072, also with `--ubatch-size 256`); the adopted ctx is the climb's 147456 (163840 left 660 MiB, under the 1000 floor). The ×1.69 coding-Tc cap absorbs the decode gap by design (33 vs 69 TPS token-weighted).

Caveats:

1. **Screen, not the final run**: 5 coding iterations per arm (25 levels). The rule was applied as pre-registered on these numbers; the production preset change lands in a separate follow-up commit and needs a fresh preflight pass.
2. At n = 14 the AgentWorld paired difference against pi has a standard error of roughly 6-8 points; S3's +6.8 is inside that band, and the adoption rides the pre-registered rule (allowance 10), not a significance claim.
3. All four arms ran on llama.cpp v1.1.1 on the same host window with 0 CONTAMINATION lines in `isolation.log`; eGPU integrity PASS, prod blocked, mode blank, per-arm watchdog clean.
