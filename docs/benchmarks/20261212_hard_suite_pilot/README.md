# Hard-suite pilot: prod code preset vs its Swift bench twin (gpumod-t7rl, 2026-12-13)

**Descriptive only.** The suites never enter the decision rule; the 25/25 code-model
replacement bar stays the promotion rule (gpumod-yj2j R3). Design:
[FINDINGS](../../research/20261212_harder_agent_benchmark/FINDINGS.md). Pre-registration:
[PREREG.md](PREREG.md), committed (re-pre-registered) before the window.

## Questions

1. Is the prod code-mode preset `swift-qwen4-35b-gsq-iq3xxs-xhigh-code` (`modes/code.yaml`)
   good on the harder suites?
2. Does the harder suite itself work: is it unsaturated, does it discriminate, and is its paired sd usable?

## Arms

| Role | Preset | Port | ctx | Slots |
|---|---|---|---|---|
| challenger (evaluated) | `swift-qwen4-35b-gsq-iq3xxs-xhigh-code` | 7145 | 262144 | `--parallel 2 -kvu`, MTP n1 |
| incumbent (reference) | `swift-qwen4-35b-gsq-iq3xxs-xhigh` | 7141 | 262144 | `--parallel 1`, MTP n1 |

Both arms use the same Swift Qwen4-35B-A3B GSQ-RCO IQ3_XXS weights and xhigh sampler, on
llama.cpp v1.1.1 and the eGPU host (driver 580.196.07).

- **Suite A:** H1–H5 × variants 0–3 at seed 0 (20 items).
- **Suite C:** seeds 1000–1009 at the 64k tier and 1010–1019 at the 128k tier (20 items). It was sized and pinned on the challenger's `/tokenize` in-window, before any scored request.

## Results

<!-- numbers from summary.json (`harness summarize --check` reproduces it) -->

| Suite | n paired | mean incumbent | mean challenger | diff (cha − inc) | diff sd | s/item inc | s/item cha |
|---|---|---|---|---|---|---|---|
| A | 20 | 0.817 | 0.978 | +0.161 | 0.315 | 46.3 | 56.4 |
| C | 20 | 1.000 | 1.000 | 0.000 | 0.000 | 43.7 | 44.5 |

Suite A per family (challenger / incumbent): H1 0.944 / 0.556, H2 0.944 / 0.778,
H3 1.000 / 0.750, H4 1.000 / 1.000, H5 1.000 / 1.000. Suite C is 1.000 on both tiers for
both arms.

### Answer 1: the code preset is good

- It scores 0.978 on suite A and 1.000 on suite C.
- On suite A it is at least as good as its bench twin (paired diff +0.161, sd 0.315, n 20). The diff is descriptive: the twins share weights and sampler and differ only in slot layout (`--parallel 2 -kvu` vs `--parallel 1`) and preset plumbing. This pilot was not built to attribute the difference.
- No infra errors on either suite (20/20 each), peak VRAM 20958 of 24564 MiB, 0 Xid / 0 OOM / 0 hung tasks.

### Answer 2: the harder suite works only partly

- **Suite A discriminates the incumbent but nearly saturates on the code preset.**
  - The incumbent's H1–H3 means range from 0.56 to 0.78.
  - The challenger's family means are all above 0.80, so every family's recorded knob action is **harder**. The knob is recorded only; no family file was edited, per R-knob.
  - The usable paired sd is 0.315, so n required at margin 0.10 is 62 (`n_paired_ni`, alpha 0.05, power 0.80).
- **Suite C is saturated at 64k and 128k:** 1.000 for both arms, sd 0. It does not discriminate these arms at these tiers. The 200K tier and deeper or more chains are the levers for a later revision.

### Suite B go/no-go (R-E6)

The projected suite B paired sd is max(sd A, sd C) = max(0.315, 0.000) = 0.315 ≤ 0.35 → **GO** (R-proj).

## Window

- **Isolation:**
  - llama-swap was blocked and stopped, `mode switch blank` was run, and no compute PID remained after blank;
  - the eGPU integrity check passed (0/10 passes corrupted);
  - the per-arm watchdog logged 0 contamination;
  - the Xid count was 2 at the boot baseline and 2 after the window, a delta of 0.
- **Restore:** prod code mode came back, `:7145` and `:7140` answered 200, and the drop-ins were removed.
- **Attempt 1** (the pi arm, 2026-12-12 23:28–23:51) was aborted by the operator when the arm changed. Its data was discarded and is not in this directory; see PREREG.md and the bd comments on gpumod-t7rl.

## Files

| File | What |
|---|---|
| `PREREG.md`, `protocol.yaml`, `hard_protocol.yaml`, `items_A.json`, `run_window.sh` | pre-registration (suite C hash pinned in-window) |
| `items_C.json` | suite C items sized in-window |
| `hard/hard_{A,C}_<arm>.json` | E1 results (paired keys) |
| `hard/runlog_*.jsonl` | per-request run log |
| `hard/artifacts/<arm>/v<NNN>/H<n>_response.txt` | raw suite A responses (gpumod-zuxw.5 corpus input) |
| `summary.{json,md}` | `harness summarize` output |
| `launch_checks.jsonl`, `host_events.jsonl`, `vram_peak.tsv` | window records (`isolation.log`/`run.log` stay local: `*.log` is gitignored) |

Reproduce the summary:
`uv run python -m gpumod.benchmarks.hard.harness summarize --hard docs/benchmarks/20261212_hard_suite_pilot/hard --incumbent swift-qwen4-35b-gsq-iq3xxs-xhigh --challenger swift-qwen4-35b-gsq-iq3xxs-xhigh-code --out docs/benchmarks/20261212_hard_suite_pilot --check`
