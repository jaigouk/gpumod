# Spike: why 103 grader-corpus rows disagree with their stored grade

**Ticket:** gpumod-6csp (spike, under epic gpumod-zum5; found while doing gpumod-ckpk) ·
**Date:** 2026-12-14 · **Inputs:** `tests/fixtures/grader_corpus.jsonl` and the stored
`result_<model>.json` files of 12 bench dirs. **No stored result, artifact or corpus row was
changed.**

**Status: MEASURED.** All 103 rows are classified by a static script
([classify.py](classify.py), output [classes.jsonl](classes.jsonl)). The script's run-time
reconstruction was checked by re-validating every row with the existing `PytestValidator`.

**Result:**

- **85 rows are `grader-fix`.** An extraction fix landed after the bench ran. Under the current
  grader these levels pass, so several bench READMEs under-report an arm's coding score. In one
  bench (20260625_agentworld_35b_a3b) the README's "not a coding model" premise falls with it.
- **9 rows are `nondeterminism`.** The same code passes or fails depending on the Python version
  that runs the validator. The stored grade is right for the Python the bench ran on.
- **9 rows are `other`.** These are stored L5 passes on the old 2-test L5. They are regraded
  against today's 5-test L5, which is a different task. The stored grade stands.

No verdict changes on this evidence alone. One verdict question and eight errata are filed as
follow-ups, outside the epic.

## Question

In the corpus, `previous` is the fence-v1 regrade, not the grade stored in the bench result
JSON. For 103 rows the stored `validation.passed` differs from `previous.passed`. Why? Which
bench READMEs need an erratum, and could any KEEP/ADOPT move?

The 103 reproduce at HEAD. As (stored, v1, v2):

- (fail, pass, pass): 93
- (pass, fail, fail): 9
- (fail, pass, fail): 1

## Method

The stored results keep no code and no grade block. So the grade the bench produced at run
time is rebuilt from the artifact, using the rules that were live when the bench ran:

- **Normaliser before gpumod-hs69.33** (`5f66d17`): use the content only when it has a fence,
  otherwise use reasoning + content.
- **First-fence-wins extraction.** Before gpumod-9ial (`9a26722`) there was no dedent; after
  it, dedent applies. The choice follows the arm's first level timestamp against the commit
  time.
- **Before gpumod-a7v7** (`3a3f774`, longest parsing fence): no bench in the set ran after it.
- **L5 tests before gpumod-pdtn** (`370bb1e`): a 2-test "multi-file" L5. Today's L5 is a 5-test
  composition task. The L1-L4 test code is byte-identical across all eras.

[classify.py](classify.py) does this statically and never runs model code. Its class rules
are in its docstring; the first rule that matches wins.

**Check of the reconstruction (run once, not part of the script).** Re-validation used
`gpumod.benchmarks.coding.levels.PytestValidator`, the validator `build_manifest` uses. Its
interpreter was switched by replacing the module's `sys.executable`. Results:

| What was validated | Result |
|---|---|
| Rebuilt run-time code, run-time-era tests, **Python 3.13** | reproduces the stored `tests_passed/tests_total` for **103/103** rows |
| Fence-v1 code, current tests, **Python 3.14** (the repo venv) | 94 rows pass, which matches `previous.passed` |
| Fence-v1 code, current tests, **Python 3.13** | the same 94 rows pass **except 9**, which fail. Those 9 are the `nondeterminism` rows. |

`classify.py` flags exactly these 9 statically: its `annotation_hazard` matches the measured
set row for row.

## Class counts

| Class | Rows | (stored, v1, v2) | What it is |
|---|---:|---|---|
| `grader-fix` | 85 | 84 × (F, T, T), 1 × (F, T, F) | The run-time extraction differs from the fence-v1 one:<br>- 63 rows: gpumod-hs69.33, unfenced Python content is now graded instead of a draft fence from the reasoning.<br>- 22 rows: gpumod-a7v7, the longest parsing fence replaced first-fence-wins. |
| `nondeterminism` | 9 | 9 × (F, T, T) | The same code gives a different outcome by interpreter.<br>- 8 rows: a `Callable[[X]]` annotation (bare list, rejected by `typing` at def time on Python <= 3.13).<br>- 1 row: an annotation naming an unbound `Callable`.<br>Python 3.14 defers annotations (PEP 649), so these pass there. |
| `other` | 9 | 9 × (T, F, F) | A stored L5 pass on the pre-gpumod-pdtn 2-test L5, regraded against the current 5-test composition L5. |
| `partial-credit` | 0 | | Every k/n < n stored result is explained by an extraction change: 1/5 on a draft fence from the reasoning, 5/5 on the final code. |
| `timeout` | 0 | | No stored or regrade validation timed out. |
| **Total** | **103** | | |

Two facts about the `grader-fix` rows:

- All 85 fail under their rebuilt run-time code and pass under fence-v1, on both 3.13 and 3.14.
- The single (F, T, F) row is `20260603 gemma4-12b-q4/iter_03/L2`. Fence-v1's longest parsing
  fence passes it, and fence-v2's last self-contained fence does not. Under the current grader
  (fence-v2) it is a fail, the same as stored, so it moves nothing.

## The 9 stored-pass → v1-fail rows

All 9 are L5 levels from benches that ran before 2026-06-04. They were stored as 2/2 on the
old L5, which only asserted that `JobQueue`/`Job` import. In each case the rebuilt run-time
code re-validates 2/2 on that old L5, and the fence-v1 code scores 0/5 on today's L5. The
response answers a prompt that no longer exists. So none of these is a grader regression that
would un-credit a stored pass, and no stored score is restated.

Re-validating the fence-v1 code against the old 2-test L5 splits them: 5 still pass, 4 do not.
In those 4, the longest-parsing rule picks a different file of a multi-file answer than the
first fence did. That is an ambiguity of the retired L5, not of the grader.

1. `20260226_qwen35_35b_a3b_provider_comparison` aessedai iter_09 L5: v1 takes fence 0 of 4,
   which still passes the old L5 (2/2). The flip is the L5 rewrite alone.
2. `20260226_qwen35_35b_a3b_provider_comparison` bartowski iter_07 L5: fence 0 of 4, still
   2/2 on the old L5. The flip is the L5 rewrite alone.
3. `20260226_qwen35_35b_a3b_provider_comparison` bartowski iter_14 L5: fence 0 of 5, still
   2/2 on the old L5. The flip is the L5 rewrite alone.
4. `20260226_qwen35_35b_a3b_provider_comparison` unsloth iter_02 L5: fence 0 of 5, still 2/2
   on the old L5. The flip is the L5 rewrite alone.
5. `20260226_qwen35_35b_a3b_provider_comparison` unsloth iter_07 L5: v1 takes fence 2 of 5,
   which scores 0/2 on the old L5, while the run-time first fence passed. This is multi-file
   ambiguity on the retired L5.
6. `20260226_qwen35_35b_a3b_provider_comparison` unsloth iter_09 L5: the run-time code and the
   v1 code are identical and pass the old L5 2/2. Only the test changed.
7. `20260423_qwen36_gemma4_comparison` qwen36-27b iter_03 L5: fence 2 of 5, 0/2 on the old L5.
   This is multi-file ambiguity on the retired L5.
8. `20260423_qwen36_gemma4_comparison` qwen36-27b iter_11 L5: fence 2 of 4, 0/2 on the old L5.
   This is multi-file ambiguity on the retired L5.
9. `20260524_qwen36_mtp_vs_a3b` qwen36-35b-a3b-mtp-iq4xs iter_11 L5: fence 2 of 5, 0/2 on the
   old L5. This is multi-file ambiguity on the retired L5.

## Verdict impact

"Corrected" means the stored scores plus the `grader-fix` rows that pass under both fence-v1
and fence-v2 on Python 3.13. The `nondeterminism` and `other` rows are not counted. The
corrected numbers come from the re-validation run, not from `classify.py`.

| Bench dir | Rows (class) | Arm: stored mean → corrected mean |
|---|---|---|
| 20260226_qwen35_35b_a3b_provider_comparison | 6 `other` | none restated |
| 20260423_qwen36_gemma4_comparison | 2 `other` | none restated |
| 20260524_qwen36_mtp_vs_a3b | 5 `grader-fix`, 1 `other` | qwen36-35b-a3b-mtp-iq4xs 89.0 → 90.7<br>-preserve 88.3 → 90.0<br>-preserve.no-pinned 86.7 → 90.0<br>qwen36-27b-mtp-q4 87.3 → 89.0 |
| 20260526_qwen36_mtp_vs_qwen35_heretic | 4 `grader-fix` | qwen35-35b-a3b-heretic-mtp-q3kl-preserve 83.3 → 90.0<br>(its baseline, from 20260524: 88.3 → 90.0) |
| 20260603_gemma4_12b_vs_qwen36_35b_a3b_mtp | 8 `nondeterminism`, 1 `grader-fix` (F, T, F) | none restated |
| 20260625_agentworld_35b_a3b | 41 `grader-fix` | agentworld-35b-a3b-q4 50.0 → 96.7<br>(L1 4 → 15/15, L2 2 → 13/15, L5 0 → 15/15)<br>qwen36-35b-a3b 98.7 → 100.0<br>qwen36-35b-a3b-mtp-iq4xs 96.7 → 100.0 |
| 20260625_unified | 2 `grader-fix`, 1 `nondeterminism` | gemma4-e2b-qat-q4 80.3 → 83.7 |
| 20260626_ornith_vs_gemma4_26b_qat_mtp | 6 `grader-fix` | ornith1-35b-q4km 90.0 → 98.3 (L1 9 → 14/15)<br>ornith1-9b-q8 88.0 → 89.7 |
| 20260728_laguna_s_21_vs_gemma4_26b_a4b_qat | 1 `grader-fix` | laguna-s-2.1-q2kxl 77.0 → 78.7 |
| 20260729_qwen36_lagunaxs_vs_gemma4_26b | 22 `grader-fix` | laguna-xs-2.1-q4km 71.0 → 92.7<br>qwen36-35b-a3b-mtp-iq4xs 91.0 → 98.3<br>qwen36-27b-mtp-q4 94.7 → 96.3 |
| 20260820_qwen38_27b_vs_gemma4_12b_qat | 2 `grader-fix` | qwen38-27b-iq3xxs smoke (n=1) 25 → 75 |
| 20261203_qwen38pi_vs_inkling2mini_vs_caveling2mini | 1 `grader-fix` | qwen36-27b-mtp-q4-b96k 96.0 → 97.7 (L1 14 → 15/15) |

One line per bench dir: does the README need an erratum, and could its KEEP/ADOPT move?

- 20260226_qwen35_35b_a3b_provider_comparison: erratum **no**; verdict move **no**. The stored
  L5 passes are valid for the L5 of the time. The L5 rewrite is documented in the 20260603
  README (gpumod-pdtn).
- 20260423_qwen36_gemma4_comparison: erratum **no**; verdict move **no**. Same reason as
  20260226.
- 20260524_qwen36_mtp_vs_a3b: erratum **yes** (gpumod-yu3z); verdict move **no**. The swap to
  35B-A3B-MTP preserve still holds, and every MTP arm rises by a similar amount.
- 20260526_qwen36_mtp_vs_qwen35_heretic: erratum **yes** (gpumod-jcnj); verdict move **no**.
  The -5.0 gap and the "L1 conversation-accumulation" finding go away, because all 4 heretic
  L1 fails were draft fences. "Do not swap" rests on the quant gap, the unaudited fine-tune and
  draft acceptance.
- 20260603_gemma4_12b_vs_qwen36_35b_a3b_mtp: erratum **no**; verdict move **no**. The stored
  grades are right for the interpreter the bench ran on. The corpus row disagreement is a
  validator issue (gpumod-x91u).
- 20260625_agentworld_35b_a3b: erratum **yes**; verdict move **yes (question)**, arm
  agentworld-35b-a3b-q4 (gpumod-yxi4). "Not a coding model" (50.0) becomes 96.7 against the
  peers' 100.0. "Do not adopt" now rests only on AgentWorld being last and being a world
  model.
- 20260625_unified: erratum **yes** (gpumod-q59w); verdict move **no**. The E2B fine-tune
  retention baseline 80.3 becomes 83.7. The keep and engine picks rest on world-modelling and
  VRAM.
- 20260626_ornith_vs_gemma4_26b_qat_mtp: erratum **yes** (gpumod-z7pb); verdict move **no**.
  ornith1-35b at 98.3 still has no edge over gemma4-26b (99.3) or gemma4-12b (100.0). 5 of the
  6 "runaways" were draft fences.
- 20260728_laguna_s_21_vs_gemma4_26b_a4b_qat: erratum **yes** (gpumod-qeh0); verdict move
  **no**. It still loses on every axis.
- 20260729_qwen36_lagunaxs_vs_gemma4_26b: erratum **yes** (gpumod-bnbi); verdict move **no**.
  KEEP gemma4-26b-a4b-qat-q4 holds on AgentWorld, 38.6 against at most 30.7. But
  qwen36-35b-a3b-mtp-iq4xs now ties it on coding (98.3), so "coding-quality step-down" no
  longer holds.
- 20260820_qwen38_27b_vs_gemma4_12b_qat: erratum **no**; verdict move **no**. Its smoke README
  already calls the Qwen coding score a harness artifact (gpumod-p5lb), with the same
  diagnosis. It is a smoke run with no verdict.
- 20261203_qwen38pi_vs_inkling2mini_vs_caveling2mini: erratum **yes** (gpumod-eig8); verdict
  move **no**. The pick rests on time to a correct answer, and coding is saturated.

## Other findings

- **The corpus depends on the interpreter (gpumod-x91u).** `PytestValidator` runs pytest with
  `sys.executable`. The repo venv is Python 3.14, while `requires-python` is `>=3.12` and mypy
  targets 3.12.
  - The 9 `nondeterminism` rows are stored in the corpus as `expected_passed: true`, which is
    true only on 3.14.
  - So `grader_corpus check --validate` on a 3.12 or 3.13 venv would report 9 unacked
    pass→fail flips.
  - Any bench run on 3.14 credits code that would not import on the declared minimum Python.
- **Coverage.** The corpus selects every response with at least 2 fences after normalisation,
  every stored fail, and the first 2 stored passes per arm. Stored passes outside that set are
  not checked here.
  - The fence and dedent fixes cannot change a single-fence row.
  - The hs69.33 normaliser change could in principle turn a pass that came from a reasoning
    fence into a fail on unfenced content. The one in-place re-score under that fix, gpumod-hs69.34
    on 20261203, found 0 pass→fail across 5 arms.
  - The interpreter split could also hide in uncovered rows. That is in the scope of
    gpumod-x91u.
- **No pass→fail from a grader fix in the corpus.** No corpus row shows a stored pass that the
  current grader rejects because of an extraction change. The only stored passes it rejects are
  the 9 retired-L5 rows.

## Reproduce

```bash
uv run python docs/research/20261214_grader_corpus_stored_vs_v1/classify.py \
    | cmp - docs/research/20261214_grader_corpus_stored_vs_v1/classes.jsonl
```

The script is deterministic: it reads the corpus, the result JSONs, the artifacts and two git
commit dates (`9a26722`, `370bb1e`), and it runs no model code.

FOLLOW-UPS: gpumod-yxi4 gpumod-jcnj gpumod-bnbi gpumod-z7pb gpumod-yu3z gpumod-q59w gpumod-qeh0 gpumod-eig8 gpumod-x91u
