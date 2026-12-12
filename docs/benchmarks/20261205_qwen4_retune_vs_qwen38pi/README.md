# Qwen4-35B-A3B retune vs Qwen3.8-pi — coding + AgentWorldBench (RTX 4090, 2026-12-05)

The 2026-12-05 retune epic asked whether any Qwen4-35B-A3B configuration can replace the coding-agent
model `qwen38-27b-pi-q4xl-mtp` (pi) on the eGPU host (RTX 4090 24 GB, PCIe Gen1, llama.cpp
v1.1.1, NVIDIA driver 580.159.03 open kernel modules). The test is the **unchanged q545 decision rule** plus two pre-registered eligibility
conditions: E1 (AgentWorld mean ≥ pi's) and E2 (ctx ≥ 131072, with needles found at that ctx
and ≥ 1000 MiB VRAM free).

| Stage | What it produced |
|---|---|
| C1: model hashes + llama.cpp smoke ladder | [smoke/ladder.md](smoke/ladder.md), `smoke/probes.jsonl` (adopted rows) |
| C2: Strata engine smoke (attempts abandoned) | [smoke/strata.md](smoke/strata.md) |
| C3: verdict tooling, AgentWorld `--sampler` protocol, arm presets | the verdict module |
| C4: screen (this page) | [REPORT.md](REPORT.md), `screen/promotion.json` |
| C5: final run + verdict | `verdict.json` |

## The models

- **pi** (`qwen38-27b-pi-q4xl-mtp-nb`, the incumbent) — the production coding-agent stack:
  dense Qwen3.8-27B (thinking off) in Unsloth's 4-bit GGUF
  ([unsloth/Qwen3.8-27B-GGUF](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF)) + the 0.3 GiB
  pi LoRA adapter ([harness-hub/Qwen3.8-27B-pi-adapted-GGUF](https://huggingface.co/harness-hub/Qwen3.8-27B-pi-adapted-GGUF))
  + an MTP draft head from the unsloth repo.
- **The Qwen4 arms** — Qwen4-35B-A3B, a newer mixture-of-experts thinking model (35B total,
  ~3B active per token), in Unsloth's dynamic 4-bit quants
  ([unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF)). The
  variants test sampler temperature (S2), a lower reasoning effort (S1), and
  higher-precision/alternative files with the model's separate "engram" table attached at
  runtime (S3/S4: the main file plus the Q8_0 n-gram table).

| Arm | Sources | Quant |
|---|---|---|
| `qwen38-27b-pi-q4xl-mtp-nb` | [unsloth/Qwen3.8-27B-GGUF](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF) + [harness-hub/Qwen3.8-27B-pi-adapted-GGUF](https://huggingface.co/harness-hub/Qwen3.8-27B-pi-adapted-GGUF) | UD-Q4_K_XL + F16 LoRA |
| `qwen4-35b-a3b-iq4xs` variants (S1-S3) | [unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) | UD-IQ4_XS |
| `qwen4-35b-a3b-iq4nl-e8` (S4) | [unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) | UD-IQ4_NL |

## Screen (C4, 2026-12-06)

Five arms ran in one session, in this order. Each arm ran
5 coding iterations at 32768 max tokens (25 levels) plus AgentWorldBench with `--sample 2`
(14 scored) and the judge `claude -p --model opus`. AgentWorld ran the **deciding protocol only**:
each arm's own sampler recipe via `--sampler`.

- **Isolation:** prod pi was blocked with a refused-start check, the mode was switched to
  `blank`, and the eGPU integrity check passed (0 bad bytes, Gen1). A 30 s watchdog ran per arm.
- **Clean run:** `screen/isolation.log` holds **0 CONTAMINATION** lines. No AgentWorld answer
  was truncated.
- **Driver:** [screen/run_screen.sh](screen/run_screen.sh).

| Arm | Change from the q545 thinking arm | Sampler | ctx | Levels | Coding mean (min) | AW mean | Tc (s) | Ta (s) |
|---|---|---|---|---|---|---|---|---|
| `qwen38-27b-pi-q4xl-mtp-nb` (pi, incumbent) | n/a (pi twin, thinking off) | `non_thinking` | 163840 | 24/25 | 97 (85) | **47.50** | 6.81 | 36.0 |
| `qwen4-35b-a3b-iq4xs-t06` (S2) | none (q545 preset, temp 0.6 sampler) | `thinking_coding` | 212992 | 23/25 | 93 (75) | 45.71 | 20.14 | 25.6 |
| `qwen4-35b-a3b-iq4xs-low` (S1) | `reasoning_effort` low | `qwen4_thinking` | 212992 | **25/25** | **100 (100)** | 37.14 | 11.66 | 17.0 |
| `qwen4-35b-a3b-iq4xs-e8` (S3) | Q8_0 engram via `--ple` | `qwen4_thinking` | 212992 | 23/25 | 93 (75) | 43.21 | 23.42 | 19.4 |
| `qwen4-35b-a3b-iq4nl-e8` (S4) | UD-IQ4_NL + Q8_0 engram via `--ple` | `qwen4_thinking` | 147456 | 24/25 | 98 (90) | 45.71 | 21.74 | 21.4 |

Failed levels (iteration, level):
- pi: (4, L4)
- S2: (1, L3), (2, L5)
- S3: (1, L1), (4, L5)
- S4: (4, L5)

> **Erratum (gpumod-ckpk, fence-v2, 2026-12-12):** `qwen38-27b-pi-q4xl-mtp-nb/iter_04/L4`
> (screen) was graded on an earlier draft fence. The fence-v2 rule (last self-contained answer
> fence, gpumod-n40t.4) grades the final answer, which passes. Under fence-v2: pi L4 4/5 → 5/5,
> levels 24/25 → 25/25, coding 97 → 100, min 85 → 100, so pi holds PASS and case 2 → case 1 of the
> verdict rule. Stored results are not re-scored: `screen/result_qwen38-27b-pi-q4xl-mtp-nb.json`,
> the artifacts, `REPORT.md`, `screen/promotion.json`, `verdict.md`, `verdict.json` and every
> number on this page are as first graded. Verdict unchanged: KEEP pi; S1 `-low` still fails E1
> (37.14 < 47.50) and no other challenger passes PASS.

Tc is the mean coding-level duration and Ta the mean AgentWorld `gen_seconds`, as
`gpumod.benchmarks.verdict` computes them. Charts and the per-arm performance table are in [REPORT.md](REPORT.md).

## Finalists

**Futility stop → KEEP pi** (`qwen38-27b-pi-q4xl-mtp`). No screened Qwen4 arm is
promotion-eligible, so C5's final run is skipped.

The pre-registered screen promotion rule is **25/25 levels AND E2 AND AW ≥ AW(pi) − 10**. pi's
screen AW mean is 47.50, so the bar is **37.50**. `screen/promotion.json` was written and is
re-checked by `python -m gpumod.benchmarks.screen_promotion --results-dir … --check …`. It gives:

| Arm | E2 | Promotion reason |
|---|---|---|
| `qwen4-35b-a3b-iq4xs-t06` | ok | levels: 23/25 passed (need all) |
| `qwen4-35b-a3b-iq4xs-low` | ok | AW: mean 37.1429 < bar 37.5 |
| `qwen4-35b-a3b-iq4xs-e8` | ok | levels: 23/25 passed (need all) |
| `qwen4-35b-a3b-iq4nl-e8` | ok | levels: 24/25 passed (need all) |

- **S1 (`-low`) is the near miss.** It is the only arm with a perfect 25/25 coding screen, and
  the fastest Qwen4 arm on both Tc and Ta. It still misses the AgentWorld bar by 0.36 points:
  on 14 samples, that is about one judge point on one sample. The rule and the bar were
  pre-registered, so this page does not move them after the fact.
- **The E1 and E2 eligibility in `verdict.json` is a different test.** verdict.json `eligible`
  = E1 and E2 only, not screen-promotion eligibility (operator ruling 4, bd memory
  recorded operator rulings). Under E1, S1's 37.14 is also below pi's 47.50, so S1 could not
  have been adopted from this data either.

## Verdict

**KEEP** `qwen38-27b-pi-q4xl-mtp` (pi) as the coding-agent model on the eGPU host.

`verdict.json` was written from the screen dir under the futility stop (stage C5).
G9 was abandoned because there was no final run. Reproduce it with:

```bash
uv run python -m gpumod.benchmarks.verdict --results-dir docs/benchmarks/20261205_qwen4_retune_vs_qwen38pi/screen \
    --from-verdict docs/benchmarks/20261205_qwen4_retune_vs_qwen38pi/verdict.json \
    --check docs/benchmarks/20261205_qwen4_retune_vs_qwen38pi/verdict.json
```

- **Case 2 of the rule decides it.** pi fails PASS in the screen (min 85, 24/25), and no
  challenger is adoptable (PASS + E1 + E2), so the verdict is KEEP, not BLOCKED (operator
  ruling 1). No pi re-run applies.
- **Every challenger fails E1** against pi's 47.50. S1 `-low` is the only challenger that
  passes PASS (25/25, min 100), and it fails E1 alone: 37.14 < 47.50. S2, S3 and S4 also fail
  PASS.
- **E2 held for every arm.** All four have an adopted llama.cpp row at ≥ 131072 ctx with
  ≥ 1000 MiB free and every needle found. Accuracy (coding and AgentWorld), not context, kept
  them out.

## Caveats

- **This is a screen, not the final run.** With 5 iterations per arm, one failed level moves an
  arm from eligible to not eligible. The futility stop was pre-registered as a valid outcome
  pre-registered in stage C4).
- **pi itself failed one level** (iteration 4, L4), so pi does not hold PASS in this screen.
  Under the verdict rule (case 2), that does not block KEEP while no challenger is adoptable.
- **AgentWorld protocol.** AW uses each arm's recipe: pi's `non_thinking` and the Qwen4
  `qwen4_thinking` sampler are temp 0.7 and 1.0, and S2's `thinking_coding` is temp 0.6. The
  q545 single-temperature protocol (`--gen-temp 0.6`) was C5's secondary run, which the
  futility stop skips.
- **Thinking arms have longer coding times.** The Qwen4 arms think by default (S1 at effort
  low); pi runs thinking off. That shows in Tc.
