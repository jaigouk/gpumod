# Harder, workload-faithful coding-agent benchmark: design spike (2026-12-12)

Spike: `gpumod-yj2j` (P3, docs only). No code under `src/` was changed. No GPU work was done:
ruling R5 rules out a pilot, so every per-item sd below is a bracket (0.3 / 0.4 / 0.5), not a
measurement.

**Operator rulings applied (bd comment, 2026-12-12):**

- **R1:** new levels are designed tasks.
- **R2:** paired item-level non-inferiority (NI) via `gpumod.benchmarks.stats.n_paired_ni`,
  with `alpha_one_sided=0.05` and `power=0.80`.
- **R3:** the new suite is **descriptive**. The 25/25 replacement bar stays the promotion rule.
- **R4:** local pi session traces may be read for aggregate shape only.
- **R5:** no pilot.
- **R6:** the incumbent is `swift-qwen4-35b-gsq-iq3xxs-xhigh-code`.

## TL;DR

- **Build two suites first.**
  - **A**, five designed task families with seeded variants and partial-credit hidden tests.
  - **C**, long-context, multi-hop reasoning over a generated codebase, with answers checked
    by execution.
- **Build a third suite after the pilot.** **B** is synthetic multi-file agent tasks in a live
  sandbox. It is the most faithful to the workload, but at 90 s per item it fits the 2 h/arm
  budget only if the paired sd is 0.35 or less.
- **Do not replay real pi traces.**
  - Option (a), the final diff with frozen tool results, breaks at the first divergent
    action.
  - Option (b), next-action agreement, saturates on tool names: 79% of the 12,854 recorded
    tool calls are `bash`.
  - Real traces cannot be made safe for a public repo.
- **Plug in without touching existing hashes.**
  - Put the new suite in its own companion protocol file (the same convention as the AW
    secondary protocol). That leaves `BenchProtocol` and every existing `protocol_hash`
    untouched.
  - If the suite ever becomes a sub-model of `BenchProtocol`, exclude the field from the hash
    when it is `None`. Do not use `exclude_none=True`: measured below, it changes the e2e
    fixture hash.

## Recommendation table

Every `n` below comes from `gpumod.benchmarks.stats.n_paired_ni(sd, 0.10, alpha_one_sided=0.05,
power=0.80)`. It is the number of **paired items**, meaning items that both arms answer. The
10-point MDE is the NI margin 0.10 on a 0-1 per-item score. Wall time = n × the estimated
seconds per item (column 2). It excludes the ~1 min model load per arm (`load_s` 46-57 in the
2026-12-12 smoke `probes.jsonl`).

| Suite | Est. wall time per arm (min, at sd 0.3 / 0.4 / 0.5) | Expected incumbent score (design target, unmeasured) | n for 10-pt MDE (paired, sd 0.3 / 0.4 / 0.5) | Privacy status | Recommendation |
|---|---|---|---|---|---|
| A: designed hard task families (H1-H5, seeded variants, ~30 s/item) | 28 / 50 / 78 | 50-80 (calibrate to ~65) | 56 / 99 / 155 | synthetic; prompts + hidden tests committed | build first |
| C: long-context code-graph reasoning, 64K/128K/200K (~60 s/item) | 56 / 99 / 155 | 60-80 | 56 / 99 / 155 | synthetic; seeded generator committed, haystacks generated at run time | build first |
| B: synthetic multi-file agent tasks, live sandbox (~90 s/item) | 84 / 148 / 232 | 40-70 | 56 / 99 / 155 | synthetic; shaped only by aggregate trace counts; no trace content | build after the pilot, only if pilot sd ≤ 0.35 |
| D: next-action agreement on frozen synthetic transcripts (~12 s/item) | 11 / 20 / 31 | unknown; saturates on tool name | 56 / 99 / 155 | synthetic transcripts only | do not build now (diagnostic at most) |

The n column is the same for every suite. Under R2 they all use the same paired model with the
same margin, alpha and power, so n depends only on sd. What differs is seconds per item, and
therefore which sd still fits inside 2 h. The commands and outputs, one line per suite, are
pasted into the S7-G5 evidence. They also print the largest sd that fits 2 h: A 0.62, C 0.44,
B 0.35, D 0.98.

## Q1: Harder levels

**Recommendation:** add five **designed** task families (H1-H5) as a separate suite, not as
L6-L10 of the existing coding suite. Each family has 20-30 seeded variants and 6-12 hidden
pytest tests per variant, and is scored by the fraction of tests passed. Calibrate difficulty
per family, not per item, and against a non-incumbent arm, so that the incumbent lands at 50-80.

### Why L1-L5 saturate

- **One task family.** All five levels are a single `JobQueue` (`levels/__init__.py`).
- **Few tests.** There are three tests per level, and a single sampled answer gives a
  binary PASS.
- **Little discrimination.** Across all 27 stored coding result files from 2026-12
  (`docs/benchmarks/202612*/**/result_*.json`, AW files excluded), the per-level failure
  counts are:

  | Level | Failed / answers |
  |---|---|
  | L5 | 10 / 235 |
  | L1 | 7 / 235 |
  | L4 | 4 / 235 |
  | L2 | 3 / 235 |
  | L3 | 3 / 235 |

  That is 27 failures in 1,175 answers (2.3%). Ruling R1 applies: these counts only rank the
  existing levels. L5 (composition) and L1 discriminate most.
- **The incumbent's bench arm sits at the ceiling.** `swift-qwen4-35b-gsq-iq3xxs-xhigh` is the
  same weights and effort as the prod `-code` preset; prod adds `--parallel 2 -kvu`. In the
  2026-12-12 screen it scored 95.0 (one L3 miss in 25 answers). Its answers took 12.2 s on
  average (median 10.7 s) and generated ~1,900 tokens at ~166 t/s decode. These numbers come
  from `screen/result_swift-qwen4-35b-gsq-iq3xxs-xhigh.json`.

### Proposed families

Each family has a difficulty knob that is fixed per family. Variants change names, grammars and
parameters, never the difficulty.

| Family | Task | Hidden tests stress | Difficulty knob |
|---|---|---|---|
| H1 async | `asyncio` rate-limited fetcher: token bucket, bounded concurrency, per-call timeout and cancellation | fake clock, cancellation mid-flight, exceptions do not leak permits | number of interacting limits (2-4) |
| H2 parsing | incremental parser for a framed or quoted line protocol, fed in arbitrary chunks | property tests over random chunk splits; escapes, quotes that span chunks, malformed frames | grammar size, error-recovery rules |
| H3 concurrency fix | 2-3 short modules with a lock-ordering deadlock or a lost update; return the fixed modules | stress threads with deterministic interleaving hooks; no new global lock | number of locks and shared structures |
| H4 spec edge cases | a data structure with interacting policies (TTL + size eviction + pinning) | boundary tests derived from the spec, which the prompt does not list | number of interacting policies |
| H5 multi-file refactor | a small package of 4-6 files shown inline; extract an interface or rename across files; existing and new tests must pass | import graph, unchanged public API | files touched |

### Design rules

- **Partial credit.** The per-item score is tests passed / tests total. This lowers the
  paired sd compared with a binary PASS (see Q4) and keeps a 1-of-3-tests failure from costing
  a whole level.
- **Hidden tests.** The prompt states the spec and gives one usage example. Unlike the current
  L1-L5 prompts, it lists no test names. Tests are committed beside the prompts, which is
  public, so contamination is possible in later model generations. Bump `suite_version` when
  variants are rotated.
- **Calibrate without favouring challengers.** Choosing items *because the incumbent failed
  them* regresses toward the mean and biases the suite toward challengers. Tune the
  per-family knob instead, using a non-incumbent arm (the pi preset, or a smaller model) in
  the pilot. Never drop individual items on the incumbent's results.
- **The multi-file answer format (H3, H5) needs its own extraction rule.**
  - The current graders (`fence-v2`: `first_python`, or the last self-contained fence) extract
    one python block.
  - H3 and H5 answers use one fenced block per file, each preceded by a path line, so they need
    their own grader rule and a `grader_version` of their own.
- **Prior art:**
  - The five `code_hard` prompts in `scripts/benchmark.py` (gpumod-dqu) are not pytest-graded,
    and most are easy. They are not reused.
  - Aider's polyglot benchmark (<https://github.com/Aider-AI/polyglot-benchmark>, Exercism
    tasks) shows that hidden-test, multi-attempt coding tasks keep spreading strong models.
  - It is public data, so contamination applies. It is not adopted here.

## Q2: Agent trace replay

**Recommendation:** do not replay real pi traces, and commit nothing raw. Build suite B instead:
synthetic multi-file agent tasks run against a **live** sandbox (real tool execution in a
throwaway workspace), scored by hidden tests on the final workspace. Use the aggregate trace
shape below only to set B's turn budget, toolset and context range.

### What the traces look like (aggregate only, ruling R4)

All 174 local pi session files were read by a scratch script that printed counts and token
sizes and nothing else. No content was printed, quoted or saved, and the script and its output
stay outside the repo. 163 of the files have at least one assistant turn.

| Shape | p10 | p50 | p90 | max |
|---|---:|---:|---:|---:|
| User turns per session | 1 | 1 | 9 | 41 |
| Assistant turns per session | 6 | 48 | 147 | 512 |
| Tool calls per session | 5 | 61 | 163 | 562 |
| Edit/write calls per session | 0 | 5 | 26 | 68 |
| Distinct files edited per session | 0 | 2 | 10 | 32 |
| Max context per session (tokens, input + cache) | 22,649 | 103,723 | 220,196 | 759,327 |

- **Tool-call mix (12,854 calls):** `bash` 79%, `edit` 8%, `read` 5%, `write` 3%, other 3%,
  search 1%.
- **Tool error rate:** 4.0%.
- **Context per assistant turn:** p50 91,910 and p90 230,732 tokens.
- **Output per assistant turn:** p50 440 and p90 2,110 tokens.
- **Multi-file edits are common:** 95 of 163 sessions edited 2 or more files.
- **Long context is common:**
  - 121 sessions reached 64K or more context.
  - 60 sessions reached 128K or more.

These counts mix sessions served by different backends. They describe the workload, not any
single model.

### Option (a): replay with frozen tool results, scored by the final diff

This works only while the model under test emits the *same* actions as the recording. The
first divergent action (a different `bash` command, or an edit to a different line) has no
recorded result. The replay then has to stop or invent a result, and the final diff is no
longer the model's own. Scoring a final diff needs live tool execution. That makes it a live
agent task, not a replay, and for real traces it would need the private repo state at the time
of the recording.

### Option (b): per-turn next-action agreement on a frozen prefix

This is feasible: force the recorded prefix and compare the model's next action with the
recorded one. It still fails as a benchmark for three reasons:

1. **Agreement measures imitation of whichever model produced the trace.** That was usually pi
   or a cloud model, so the score favours models that behave like it.
2. **Several next actions are often equally valid.**
3. **Agreement on tool name saturates.** With `bash` at 79% of calls, "picks `bash`" is right
   most of the time, and agreement on free-form shell arguments needs a fuzzy matcher that
   becomes a second grader to validate.

The table keeps this option as suite D, marked "do not build now".

### Privacy

- **What a trace contains.** The session header records the working directory, which holds
  the home path and username. Tool results contain repo content, file paths, command output
  and web results.
- **Why scrubbing is not enough.** A path or username scrubber catches identifiers. It cannot
  decide whether a pasted file or a command output is publishable, and this repo is public:
  a force-push does not unpublish.
- **What is allowed in the repo:**
  - aggregate counts, like the table above;
  - fully synthetic tasks written from scratch.

  Raw traces, excerpts and "scrubbed" traces are all out.

### Suite B shape (from the aggregates)

- **Tools:** `bash`, `read`, `edit`, `write`, run in a temp workspace with no network.
- **Size per task:** 10-20 tool calls and 2-4 files to change. That is about the p10-p50 band
  for edits; the p50 of 61 calls is too long for a 2 h budget.
- **Context:** a starting context of 8-32K that grows with tool output.
- **Score:** the fraction of hidden tests passing in the final workspace, the SWE-bench
  scoring idea (<https://github.com/SWE-bench/SWE-bench>).
- **Not SWE-bench itself.** It runs Docker environments per task (hours per arm), and its
  public repos are in training data.
- **Estimated cost:** ~12 turns × (~800 output tokens at ~140 t/s + incremental prefill + ~1 s
  tool execution), which comes to ~90 s per item.

## Q3: Long context

**Recommendation:** build suite C as **multi-hop reasoning over a generated Python codebase**
at 64K, 128K and 200K. Each answer is an integer that the harness gets by *executing* the
generated code, so there are no hand labels. Ask three sub-questions per haystack, with prompt
caching, for partial credit. This costs about 60 s per item without caching, so 56 to 155
minutes per arm for sd 0.3 to 0.5. It fits 2 h only if sd ≤ 0.44.

### How C differs from the existing probes

The existing probes are excluded on purpose:

- `smoke/needle.py` repeats one maintenance-log `FILLER` sentence and plants "the secret code
  is …".
- `smoke/recall.py` uses numbered `Record <i>: code <…>` lines.

Both are single-hop retrieval, and the incumbent's bench arm already passes them: 3 of 3
records recalled correctly at 118K, 223K and 241K prompt tokens in the 2026-12-12 smoke
`recall.jsonl`. C reuses neither their filler nor their prompts. Instead:

- **Haystack:**
  - A seeded generator writes a package of N modules with synthetic identifiers from a seeded
    vocabulary: functions, constants, config dicts and imports.
  - It is sized with `/tokenize` to the tier.
  - Every module is plausible code, so the model cannot skip non-code filler.
- **Planted chain (2-3 hops):**
  - A constant is defined in module *a*, transformed by a function in module *b*, and
    overridden by a config entry in module *c*.
  - A **decoy** with the same name sits in module *d*, either shadowed or never imported.
  - The hops sit at different depths (early, middle, late), which the generator records.
- **Question:** "What does `pkg.<m>.<f>(<arg>)` return?" The harness gets ground truth by
  importing the generated package in a subprocess and calling the function.
  - It also re-checks that the decoy would give a *different* answer, so a lucky retrieval
    cannot score.
- **Scoring:**
  - Each sub-answer is an exact integer match.
  - Three sub-questions share one haystack and are appended after it with
    `cache_prompt: true`, so the prefill is paid once per haystack and the item score is
    0, 1/3, 2/3 or 1.
  - The three sub-scores are correlated within a haystack, so the analysis treats the
    haystack as the paired unit. n counts haystacks, not sub-questions.
- **Thinking:** allowed, because this is a reasoning task, capped at `max_tokens` 8192.
- **Prior art:** RULER's variable-tracking task (<https://github.com/NVIDIA/RULER>,
  Apache-2.0) is the closest published multi-hop synthetic. It uses variable-assignment
  chains in noise, not code, and is not adopted as a dependency.

### Cost per item (incumbent's bench arm, measured prefill)

The 2026-12-12 smoke `recall.jsonl` gives the prefill rates:

- 118,365 prompt tokens in 36.6 s (3,233 t/s);
- 241,403 tokens in 95.0 s (2,541 t/s).

Interpolated, a haystack costs ~19 s to prefill at 64K, ~40 s at 128K and ~74 s at 200K.
Decode adds ~1,500 thinking-plus-answer tokens at an estimated ~120 t/s at depth, about 12 s.
The decode rate at depth is an estimate: the 8K long-gen check measured ~168 t/s with a short
prompt. With equal thirds per tier and no caching, an item costs ~57 s, rounded to 60 s in the
table. Caching three sub-questions per haystack cuts this roughly to ~44/3 + 3 × 12 s per
haystack.

### Fit constraints

- The 200K tier needs ctx ≥ 200K. The incumbent's preset has 262,144. The pi preset has
  163,840, so a pi arm pairs only on the 64K and 128K tiers.
- Under the replacement bar (ctx ≥ 163,840), a challenger that cannot run the 200K tier is
  reported with a "tier not run" row. A missing tier is never imputed as a fail, matching the
  missing-key rule in `decision.py`.
- In prod, two slots share a 262,144-token pool (`-kvu`). Run the bench at `--parallel 1`, the
  way the screens do, so one 200K request cannot be evicted by another slot.

## Q4: Statistics

**Recommendation:** analyse every suite with paired item-level NI (`n_paired_ni`, margin 0.10,
`alpha_one_sided=0.05`, `power=0.80`) on a 0-1 per-item score. Use partial credit everywhere,
because pairing only pays off when per-item scores correlate across arms. Treat 99 paired
items (sd 0.4) as the planning n until the pilot measures sd. On that basis, A and C fit 2 h
per arm, and B does not unless its pilot sd is 0.35 or less.

### Per-item sd

No pilot exists for any proposed suite (ruling R5). The only paired anchor in the repo is the
AgentWorld default `DecisionSpec.aw_pilot_sd = 34.6` on a 0-100 scale (`protocol.py`), which is
0.346 on a 0-1 scale. That is a judge-scored, item-paired suite, and it sits inside the
0.3-0.5 bracket. The L1-L5 data cannot give an sd: at 95-100 with 1 miss in 25, its spread is
mostly zero.

### n by sd

All n are from `gpumod.benchmarks.stats.n_paired_ni(sd, 0.10, alpha_one_sided=0.05, power=0.80)`:

| sd of the paired per-item difference | 0.3 | 0.4 | 0.5 |
|---|---:|---:|---:|
| paired items n | 56 | 99 | 155 |

### Why paired, for every suite

Every proposed suite gives both arms the same items, so none is forced into the unpaired
model. Paired keys per suite:

- **A:** `(family, variant)`
- **B:** `(task_id)`
- **C:** `(haystack_seed, tier)`

For contrast, the unpaired `n_binomial_ni` at the same margin, alpha and power needs 310, 282
and 198 answers **per arm** at p = 0.50, 0.65 and 0.80. At ~30 s per item, 282 answers take
~141 min per arm for suite A alone, which breaks the 2 h limit.

### Caveats

- **Pairing needs correlation.** If per-item scores were binary and uncorrelated across arms at
  p = 0.65, the paired-difference sd would be sqrt(2 · 0.65 · 0.35) = 0.6745, and
  `n_paired_ni` gives 282, no better than unpaired. Partial credit and shared item difficulty
  are what push sd down into the bracket. The pilot must measure the sd of the *difference*,
  not each arm's sd.
- **Holm / two-sided convention.** `decision.py` tests NI one-sided at `alpha / 2` = 0.025.
  At `alpha_one_sided=0.025` the same bracket gives n = 71 / 126 / 197. This applies only if
  the suite ever becomes decisive (Q5). As a descriptive suite, it uses ruling R2's 0.05.
- **Wall-time inputs are estimates:**
  - A's 30 s is 2.5× the measured 12.2 s L1-L5 mean.
  - C's 60 s uses the measured prefill rates and an estimated decode rate at depth.
  - B's 90 s is a turn-budget estimate.

  The pilot replaces all three. The groom's "~32 s per coding answer" does not match the
  2026-12-12 screen, which measured 12.2 s per L1-L5 answer for this arm. The 30 s used for A
  is close to the groom figure only by coincidence.

## Q5: Integration

**Recommendation:** ship the new suites under a **companion protocol file** with its own
schema and hash, which references the main protocol by hash. `BenchProtocol`, every existing
`protocol_hash`, `decision.py`, the grader corpus manifest and existing README gen blocks then
stay byte-identical. The suite is **descriptive**: the 25/25 replacement bar stays the
promotion rule (ruling R3). If the suite later becomes decisive, fold it into `BenchProtocol`
as an optional sub-model that is excluded from the hash when it is `None`.

### R1: protocol and `protocol_hash`

`BenchProtocol` is `extra="forbid"`, and `protocol_hash` hashes
`model_dump(mode="json", exclude={"notes"})` (`protocol.py`). A scratch probe outside the repo
subclassed `BenchProtocol` with `hard: HardProtocol | None = None`. It then hashed
`tests/fixtures/bench_protocol/e2e/protocol.yaml` three ways:

| Variant | Hash of the e2e fixture | vs pinned `sha256:fc6a33f7…` |
|---|---|---|
| naive: field added, dumped as `null` | `sha256:e970265d…` | **changed** |
| `exclude_none=True` on the whole dump | `sha256:1271ca3e…` | **changed** |
| exclude the field *only when it is None* | `sha256:fc6a33f7…` | **unchanged** |

The global `exclude_none` option, which the groom suggested, is unsafe. Existing protocols
already carry meaningful `None` values: `agentworld.temperature`, `sample_per_domain`,
`domains` and `decision.allow_underpowered`. Dropping them changes every hash, including the
pinned e2e fixtures (`result_*.json` and `decision.json` pin `sha256:fc6a33f7…`).

There are two safe options:

1. **Companion file (recommended now).**
   - A new `HardSuiteProtocol` model and YAML file, with:
     - `schema_version`;
     - `suite_version`;
     - the suite list (A / C, later B), each with its item-set sha256;
     - the seeds;
     - `max_tokens` and timeouts;
     - the ctx tiers;
     - `parent_protocol_hash` (the main protocol's hash);
     - the arms, by REGISTRY id.
   - Its own `hard_protocol_hash` covers that file only. This is the same convention as the
     AW secondary protocol: a separate file and a separate results subdirectory, never merged
     into deciding numbers.
   - **Zero change to `BenchProtocol`.**
2. **Sub-model (only if the suite becomes decisive).**
   - Add `hard: HardSuiteProtocol | None = None`.
   - Make `protocol_hash` dump with `exclude={"notes", *({"hard"} if p.hard is None else ())}`.
   - Add a regression test asserting that the e2e fixture still hashes to its pinned value.
   - Protocols that set `hard` get new hashes by design.
   - No `schema_version` bump is needed, because v1 files still validate and hash the same.
   - A bump to `Literal[1, 2]` is the fallback only if a later change cannot keep v1 hashes
     stable. It needs a migration note in `docs/benchmarks/README.md`.

### R2: paired keys and decision

- **Keys and statistics.** The paired keys are listed in Q4. Reuse
  `stats.paired_diff` / `paired_ci` / `paired_ni_p`, the same path as the AW
  `(task, id, turn_idx)` keys. Missing keys are reported, never imputed.
- **No decision code changes.** As a descriptive suite it adds no endpoint:
  - `decide_final`, `DecisionSpec` and the `quality-first-v1` rule are untouched;
  - the suite's paired diff and CI are reported, not gated.
- **Results layout.** Results go in their own subdirectory (`hard/`), stamped with both
  hashes. Two reasons:
  - **`check_uniform`.** It runs over the main results directory and must never see a second
    stamp.
  - **The existing `--appendix` directory reader.** It would misparse a non-AW
    `result_*.json` as a coding result that has `summary.stats.mean`.

### R3: grader corpus

- **Artifact names.** Write suite artifacts as `H<n>_response.txt` (or under a
  `hard_artifacts/` directory). `grader_corpus._ctx_of` accepts only
  `artifacts/<model>/iter_<NN>/L<n>_response.txt`, so these files are invisible to a corpus
  `build`, and the committed `tests/fixtures/grader_corpus.jsonl` is unchanged.
- **Separate manifest.** The suite gets its own manifest (`MANIFEST_DEFAULT` is already a
  parameter) because its multi-file rule has its own `grader_version`.
- **Level registry.** Do not register H-families as coding levels 6+. `CodingProtocol.levels`
  defaults to `(1, 2, 3, 4, 5)`, and the coding score must stay comparable with every stored
  run.

### R6: report

- **New renderer.** Add a `gen:hard` block to `dedicated_report`, rendered only when a
  `--hard DIR` input is given. Existing READMEs then render, and pass `--check`, byte for byte.
- **Contents.** The block shows per-arm suite means, the paired diff with its 95% CI, n
  paired, and missing keys, under the heading "descriptive, not deciding". Its numbers are
  generated, so prose that cites them is backed like every other gen block.

### How the suite sits next to the 25/25 bar

- **The bar decides; this suite does not.** The replacement bar (bd memory
  `code-model-replacement-bar`) requires all of:
  - coding 25/25;
  - AW ≥ pi − 5;
  - Tc/Ta ≤ 1.05× pi;
  - ctx ≥ 163,840.

  A challenger that misses it is not promoted, whatever its suite score. A challenger that
  meets it gets the suite's paired diff as **information** for the operator. That is the gap
  the saturated L1-L5 leaves today: a tie at 25/25 between arms that differ on harder work.
- **A suite target of 50-80 cannot coexist with a 25/25-style "min 100" rule.** So the suite
  can never be a pass/fail bar. If it becomes decisive later, it is an NI endpoint.
- **Becoming decisive later (sketch).** It needs all of:
  1. two runs with a measured pilot sd;
  2. a new rule name, `quality-first-v2`, so v1 verdicts stay reproducible;
  3. the suite as a third NI endpoint at margin 0.10, one-sided 0.025, Holm across
     challengers;
  4. moving it into `BenchProtocol` via option 2 above;
  5. an operator ruling that amends the 25/25 bar memory.

  None of this is proposed now.

## Proposed epic

**Epic: harder agent-coding suite (descriptive), A + C first, B after the pilot.** It is not a
dependency of any bench in flight. No child changes an existing suite, hash, corpus row or
README gen block. All task content is synthetic, and no new third-party dependency is needed:
the suites use stdlib + pytest, which is already in the tree under MIT.

### E1: Companion protocol `HardSuiteProtocol` + hash-stability regression test

- **Scope:**
  - a new pydantic model and loader (option 1 in Q5), with its own hash function;
  - results stamped with both hashes.
- **TDD:** one test asserting that the e2e fixture still hashes to its pinned
  `sha256:fc6a33f7…`, and one asserting that a mixed `hard_protocol_hash` in `hard/` is
  refused.
- **Gate:** `git diff` shows no change to `BenchProtocol` or `protocol_hash`, plus QG1-QG4.

### E2: Suite A: five designed task families with seeded variants and hidden tests

- **Scope:**
  - H1-H5 generators;
  - 6-12 hidden tests per variant;
  - a partial-credit score;
  - a multi-file extraction rule with its own `grader_version`;
  - `H<n>_response.txt` artifacts;
  - a separate corpus manifest.
- **TDD:** each family's reference solution scores 1.0 and a stub scores 0. Variants are
  deterministic per seed.
- **Gate:** `grader_corpus check` on the existing manifest shows no change.

### E3: Suite C: long-context code-graph generator with execution-verified answers

- **Scope:**
  - a seeded package generator sized by `/tokenize` to 64K/128K/200K;
  - 2-3 hop chains plus a decoy;
  - ground truth obtained by executing the generated package;
  - three cached sub-questions per haystack.
- **Offline selftest:** no server needed. It must prove two things:
  - the decoy answer differs from the true answer;
  - nothing from `needle.py` / `recall.py` is reused. Grep for their filler and question
    strings.

### E4: Pilot window (GPU; operator approval required)

- **Arms:** the incumbent `swift-qwen4-35b-gsq-iq3xxs-xhigh` and the pi preset.
- **Items:** about 20 items each of A and C.
- **Measure:**
  - sd of the paired difference;
  - seconds per item;
  - the incumbent mean per family.
- **Calibration:** retune family knobs on the pi arm, not the incumbent.
- **Isolation (`.claude/CLAUDE.md`):**
  - tmux bench session plus a separate monitor session;
  - daily agents stopped;
  - the **llama-swap :7140 unit stopped as well as** `gpumod mode switch blank`.
- **Exit:** A and C n recomputed with `n_paired_ni` from the measured sd, and a go/no-go on B
  (go only if the projected B sd is 0.35 or less).

### E5: Report integration: `gen:hard` renderer (descriptive)

- **Scope:** the `dedicated_report` renderer, emitted only with `--hard DIR`, showing the
  paired diff, CI, n and missing keys.
- **Gate:** `--check` on every existing dedicated README is unchanged.

### E6: Suite B: synthetic multi-file agent tasks in a live sandbox (blocked by E4)

- **Scope:**
  - a temp-workspace harness with the `bash` / `read` / `edit` / `write` tools and no
    network;
  - 10-20 tool calls and 2-4 files per task;
  - hidden tests on the final workspace.
- **Built only if** E4 projects that B fits 2 h per arm.
- **Privacy gate:** a reviewer confirms that every task was written from scratch and that
  nothing was derived from trace content.

## Open questions and risks

- **All sd values and per-item times are estimates** until E4. Planning on sd 0.4 could
  under-size A and C by up to 56 items each if the pilot comes in at 0.5.
- **Contamination.** Committed hidden tests are public. Rotate variants (`suite_version`) if
  scores drift upward over model generations without a matching move in other suites.
- **H3/H5 grading** adds a new extraction rule. It needs its own corpus before its scores can
  be trusted.
- **The 200K tier excludes the pi arm** (163,840 ctx), so the C comparison against pi covers
  only two tiers.

## Addendum 2026-12-13: pilot outcome (gpumod-t7rl)

The E4 pilot ran on 2026-12-13 on the eGPU host. Results:
[docs/benchmarks/20261212_hard_suite_pilot](https://github.com/jaigouk/gpumod/blob/main/docs/benchmarks/20261212_hard_suite_pilot/README.md).

**Operator rulings changed the arms, and two other things.**
- **Arms.** The pilot evaluated the prod code-mode preset
  `swift-qwen4-35b-gsq-iq3xxs-xhigh-code` against its Swift bench twin
  `swift-qwen4-35b-gsq-iq3xxs-xhigh`. The pi arm planned in E4 was dropped. A first attempt
  on pi was aborted and its data discarded.
- **R-proj.** The suite B projection is max(sd A, sd C), not sd A alone.
- **R-knob.** Knob actions are recorded only; no family file was edited.

| Suite | n paired | code preset | bench twin | diff sd | s/item |
|---|---|---|---|---|---|
| A (H1-H5 x 4) | 20 | 0.978 | 0.817 | 0.315 | 46-56 |
| C (64k + 128k) | 20 | 1.000 | 1.000 | 0.000 | 44 |

What this means for the design:

- **Suite A works on the incumbent but nearly saturates on the code preset.**
  - The bench twin's H1-H3 means range from 0.56 to 0.78.
  - All five family means on the code preset are above 0.80.
  - The measured paired sd (0.315) is close to the Q4 planning value. At margin 0.10, that sd gives n = 62.
- **Suite C, as built, is saturated at 64k and 128k for both arms.**
  - The 2-3 hop chains with decoys do not separate these arms.
  - The levers are the 200K tier, deeper chains, and more sub-questions per item. Both arms fit 262,144 ctx, so the 200K tier is runnable.
- **R-E6 is GO** (0.315 <= 0.35), and suite B was built (gpumod-evnw): four from-scratch families, run in a bwrap sandbox with no network.
  - It has not been run on GPU yet.
  - Given the saturation above, B's tasks have to sit above suite A's difficulty for B to be informative.

## Sources

- `src/gpumod/benchmarks/stats.py`: `n_paired_ni`, `n_binomial_ni`, `paired_*`.
- `src/gpumod/benchmarks/protocol.py`: `BenchProtocol`, `protocol_hash`,
  `DecisionSpec.aw_pilot_sd`.
- `src/gpumod/benchmarks/decision.py`: the one-sided `alpha / 2` convention, AW paired keys,
  missing-key rule.
- `src/gpumod/benchmarks/dedicated_report.py`: gen blocks and the `--appendix` directory
  reader.
- `src/gpumod/benchmarks/coding/grader_corpus.py`: the `_ctx_of` artifact pattern,
  `MANIFEST_DEFAULT`.
- `src/gpumod/benchmarks/coding/levels/__init__.py`: the L1-L5 `JobQueue` family with three
  tests per level.
- `tests/fixtures/bench_protocol/e2e/`: the pinned `sha256:fc6a33f7…`.
- `docs/benchmarks/20261212_swift_gsq_iq3xxs_vs_qwen38pi/screen/result_*.json`: per-answer
  durations and tokens.
- `docs/benchmarks/20261212_swift_gsq_iq3xxs_vs_qwen38pi/smoke/{needle.py,recall.py,recall.jsonl,longgen.jsonl,probes.jsonl}`:
  the excluded probes, measured prefill and decode, load times.
- `modes/code.yaml` and `presets/llm/swift-qwen4-35b-gsq-iq3xxs-xhigh-code.yaml`: the
  incumbent, `--parallel 2 -kvu`, 262,144 ctx.
- bd memory `code-model-replacement-bar`: the 25/25 bar.
- Prior art, not adopted:
  - <https://github.com/Aider-AI/polyglot-benchmark>
  - <https://github.com/SWE-bench/SWE-bench>
  - <https://github.com/NVIDIA/RULER>
