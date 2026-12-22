# GPU Model Benchmark Framework

Reproducible benchmarking framework for comparing LLMs running on the
llama.cpp router (RTX 4090, 24 GB VRAM).

## Quick Start

```bash
# Run a single model benchmark
uv run python scripts/benchmark.py \
  --model nemotron-3-nano \
  --output docs/benchmarks/20260207_nemotron_devstral/

# Run with SelfCheckGPT consistency checking (runs factual prompts 5x)
uv run python scripts/benchmark.py \
  --model nemotron-3-nano \
  --consistency-check --consistency-runs 5 \
  --output docs/benchmarks/20260207_nemotron_devstral/

# Run lifecycle (mode-switching) test
uv run python scripts/benchmark.py \
  --lifecycle \
  --models nemotron-3-nano,devstral-small-2 \
  --output docs/benchmarks/20260207_nemotron_devstral/

# Generate comparison charts from scored JSON files
uv run python scripts/benchmark_chart.py \
  docs/benchmarks/20260207_nemotron_devstral/*.json \
  --output docs/benchmarks/20260207_nemotron_devstral/charts/
```

## Directory Layout

```
docs/benchmarks/
  README.md                          <- this file (methodology)
  20260207_nemotron_devstral/        <- one folder per benchmark run
    20260207_nemotron.json           <- raw results + scores
    20260207_devstral.json
    20260207_lifecycle.json
    20260207_nemotron_devstral_report.md
    charts/
      radar.png
      performance.png
      lifecycle.png
```

## Methodology

### GGUF sources (provenance)

Every model file used by a bench resolves to a Hugging Face repo; the machine-readable
mapping lives in `src/gpumod/benchmarks/model_registry.py` (each entry names the repo and
the exact file). Arms that load more than one file (adapter, draft head, n-gram table) list
every source in the bench page's Models-tested table. The files used by the December 2026
benches:

| What | Repo | Files |
|---|---|---|
| Qwen3.8-27B base + MTP draft head | [unsloth/Qwen3.8-27B-GGUF](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF) | `UD-Q4_K_XL` (16.4 GB), `mtp-…-Q4_0.gguf` |
| **pi adapter** (the pi LoRA, applied to the base) | [harness-hub/Qwen3.8-27B-pi-adapted-GGUF](https://huggingface.co/harness-hub/Qwen3.8-27B-pi-adapted-GGUF) | `Qwen3.8-27B-pi-lora-F16.gguf` (0.3 GiB; the repo's merged Q8_0 full model is not used) |
| Qwen4-35B-A3B 4-bit family | [unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) | `UD-IQ4_XS` shards |
| Qwen4-35B-A3B 3.25-bit GSQ-RCO + n-gram tables | [ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF) | `IQ3_XXS` shards, `ngram/Q8_0` + `ngram/BF16` |
| Swift Qwen4-35B-A3B GSQ-RCO (reasoning-efficient post-train; uses the ISTA `ngram/Q8_0` table) | [ukisai/Swift-Qwen4-35B-A3B-GSQ-RCO-GGUF](https://huggingface.co/ukisai/Swift-Qwen4-35B-A3B-GSQ-RCO-GGUF) | `IQ3_XXS` shards (revision `a8525bde`) |
| Inkling-2-Mini (two builds) | [unsloth/Inkling-2-Mini-GGUF](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF), [ggml-org/Inkling-2-Mini-GGUF](https://huggingface.co/ggml-org/Inkling-2-Mini-GGUF) | `UD-Q4_K_XL`, NVFP4 |
| Caveling-2-Mini | [caveman-so/caveling-2-mini-GGUF](https://huggingface.co/caveman-so/caveling-2-mini-GGUF) | NVFP4 |
| SmolSwarm-9B (Qwen3.5-9B self-distilled for 4-agent collaboration) | [HuggingFaceSwarms/SmolSwarm-9B-GGUF](https://huggingface.co/HuggingFaceSwarms/SmolSwarm-9B-GGUF) | `SmolSwarm-9B-Q8_0.gguf` (sha256-pinned; text-only, mmproj omitted via `--no-mmproj`) |

Model files are hash-verified against a pinned revision before every deciding run
(`smoke/hashes.md` in each bench dir).

### Writing the public pages (style rule, 2026-12-08)

The nav-linked pages of a bench dir — the **Overview** (`README.md`) and the **Report**
(`REPORT.md`) — are read by people with no context. Two rules:

1. **No ticket codes in public-page prose.** Internal ids (`gpumod-XXXX`, `hs69.XX`,
   `b9784`) belong in the internal artifacts (`smoke/`, `screen/`, presets, this
   methodology page), which keep them for traceability. On a public page, say what the
   thing *is* instead — "the pre-registered final rule", "the 2026-12-05 retune epic",
   "a grading-script fix (tracked separately)" — or link the internal file that names it.
2. **Every Overview page answers four questions in plain language:** (a) *what was
   compared and why* — one paragraph up top, with the answer; (b) *how we test* — a
   Setup table that must include the **llama.cpp build and the NVIDIA driver version**
   actually used at run time (the driver the kernel had loaded, not the newest package
   installed since), an **introduction to the models** — a short plain-language paragraph
   per arm (what the model is, who publishes it, which files the arm loads and from which
   repos: base, adapter, draft head, n-gram table — see [GGUF sources](#gguf-sources-provenance))
   alongside the Models-tested table (source, quant, GGUF size, sampler), and a
   Methodology section explaining the two axes in one paragraph each
   (coding suite: five levels, what a level is, how scored; AgentWorldBench: what the
   model predicts, what the judge scores, sample count); (c) *what happened* — tables +
   a plain-English "why" section, no unexplained rule names; (d) *what we decided* — a
   verdict with its limits stated. The 2026-06-25 unified page
   (`docs/benchmarks/20260625_unified/README.md`) is the reference layout.

`REPORT.md` is generated by `scripts/run_benchmarks.py`; keep its hand-written verdict in
a `--verdict-file` input stored inside the bench dir (e.g. `verdict-section.md`) so a
regeneration cannot lose it, and pass `--caveat` strings that follow rule 1. Pass
`--llamacpp-version` / `--driver-version` when the auto-detected values are not what the
run used (the auto-detect probes `~/bin/llama-server` and the now-loaded driver — both
wrong for an older bench). The mechanical tables (`--title`, caveat list) are part of the
generation command recorded in `screen/run_screen.sh`.

### Bench protocol (gpumod-n40t.1)

A **bench protocol** is a versioned YAML file that records exactly which
settings produced a benchmark number: the arms (registry id, engine, sampler,
safety policy, model pins), the coding and AgentWorld suite parameters, and
the decision rule. Its content hash ("sha256:" of the canonical JSON, notes
excluded) is stamped into every result JSON the runners write.

- **Schema** — `gpumod.benchmarks.protocol.BenchProtocol`: `stage` is `final`
  (requires `coding` + `decision`) or `secondary` (AgentWorld-only; both may be
  omitted). `ArmProtocol.safety` defaults to `vram_floor` with a 1000 MiB
  minimum-free for every engine; `ModelPin` entries pin repo + 40-hex revision
  + local dir (home paths are rejected).
- **Runners** — both runners accept `--protocol PATH --arm ID`. The coding
  runner derives `--iterations`/`--max-tokens` from the protocol and refuses
  explicit conflicts; the AgentWorld runner refuses `--gen-temp` outright and
  refuses any flag that disagrees with the protocol. `sampling:
  arm_sampler` sends the arm's sampler recipe; `sampling: fixed_temperature`
  sends temperature only.
- **Comparing** — `verdict` and `scripts/run_benchmarks.py` refuse mixed
  protocol stamps (exit 2) unless `--allow-mixed-protocol REASON` is given,
  in which case the reason and every file's stamp are recorded in the output.
  `run_benchmarks --protocol P` merges only inputs stamped with P's hash —
  this is how a secondary protocol's results (keep them in an
  `aw_secondary/` subdirectory) are excluded from deciding numbers.
- **Legacy** — result JSONs without a `protocol` block compare freely with
  other legacy files, exactly as before.

### Decision rule quality-first-v1 (gpumod-n40t.2)

`quality-first-v1` is the pre-registered rule the **final** head-to-head decides
under (id `quality-first-v1`, disclosed as a post-screen change to the bqt2
screen rule). A challenger is **adoptable** iff all of these hold:

1. **Coding non-inferior** — the lower 95% bound of the Newcombe hybrid-score
   CI (method 10) of (pass rate challenger − incumbent) is above
   `-coding_ni_margin` (default 0.05).
2. **AgentWorld non-inferior** — the lower 95% bound of the paired-t CI of
   (challenger − incumbent) over shared `(task, id, turn_idx)` keys is above
   `-aw_ni_margin` (default 10; missing keys are reported, never imputed).
3. **E2 safety** — the adopted probe row is `status ok`, ctx >= `ctx_floor`
   (131072), needles found at 0.1/0.5/0.9, and the arm's safety policy holds
   (default `vram_floor` 1000 MiB for every engine, Strata included;
   `stress_probe` reads the R4 host-event row joined by `(arm_id, label)`).
4. **Speed caps, not speed wins** — Tc ≤ `tc_cap` × Tc(incumbent) and
   Ta ≤ `ta_cap` × Ta(incumbent) (defaults 2.0 each). Speed is reported.

Each endpoint is Holm-adjusted across challengers (family = the challengers;
intersection-union across endpoints, so no correction between them). With more
than one adoptable challenger the pre-registered ranking decides: coding mean,
then AW paired mean difference, then −Tc. Verdict is **ADOPT** (winner = top
adoptable) or **KEEP**; reasons say whether the 95% bound straddles the margin
or excludes it.

**Power, stated honestly** (normal approximation; `decision plan` reproduces
these): AW paired sd 34.6, margin 10, one-sided α = 0.025, power 0.8 needs
**n = 94** paired samples; with Holm over k = 2 challengers (first step 0.0125)
**n = 114** (k = 3: 126). Coding at a true pass rate 0.97 needs **183 trials**
(~37 iterations of 15 × 5) at margin 0.05, or **46** (~10 iterations) at
margin 0.10. `plan` exits 1 when the configured n is below the Holm-first-step
n (unless the protocol's `decision.allow_underpowered` carries a reason). Note
that at margin 0.05 even 75/75 vs 75/75 sits at a lower bound of −0.0487 — NI
holds only just, and one challenger failure makes NI undemonstrable.

The bqt2 rules (`verdict` `q545+E1+E2`, `screen_promotion`) are **unchanged**.

CLI:

```bash
# before the run — sample-size check (exit 1 = underpowered)
uv run python -m gpumod.benchmarks.decision plan --protocol D/protocol.yaml
# after the run — decide and pin
uv run python -m gpumod.benchmarks.decision final --protocol D/protocol.yaml \
  --results-dir D --probes D/smoke/probes.jsonl [--host-events D/host_events.jsonl] \
  (--write D/decision.json | --check D/decision.json)
```

### Engine launch checks and model freshness (gpumod-n40t.5, n40t.6)

Before any deciding run: `gpumod doctor model-freshness --protocol D/protocol.yaml`
verifies every arm's pinned model against upstream (HF revision + LFS sha256; exit 3 = a pinned
file changed upstream). After every arm start, `python -m gpumod.benchmarks.engine_argv` writes
one `LaunchCheckRow` per engine process into `D/smoke/launch_checks.jsonl`, proving every
protocol-expected flag (e.g. Strata's `--vram-reserve=<MiB>`) actually reached the engine argv.
The rows never carry argv — argv contains home paths.

### Dedicated report (gpumod-n40t.7)

The bench README is generated, not typed. Every numeric table comes from the run's committed
inputs, so `--check` can prove the README still matches them:

```bash
uv run python -m gpumod.benchmarks.dedicated_report --bench-dir D \
  --protocol D/protocol.yaml --decision D/decision.json --triage D/triage.json \
  [--probes D/smoke/probes.jsonl] [--launch-checks D/smoke/launch_checks.jsonl] \
  [--appendix aw_secondary=D/aw_secondary] [--appendix name=D/file.md] [--hard D/hard] \
  (--write D/README.md | --check D/README.md)
```

Exit 0 ok, 1 check mismatch, 2 input error. `--write` merges into an existing README:
generated blocks are replaced, hand-written prose is kept byte-for-byte.

The robustness pipeline runs in this order, each step's output feeding the next:
**protocol** (R1, hashed and stamped into every result JSON) → **model freshness**
(`gpumod doctor model-freshness`) → **launch checks** (`engine_argv`, R4 rows in
`D/smoke/launch_checks.jsonl`) → **runs** (both runners) → **triage**
(`python -m gpumod.benchmarks.coding.failure_triage`, `D/triage.json`) → **decision**
(`decision final --rule quality-first-v1`, `D/decision.json`) → **report** (this generator).

- **Markers** — generated tables live in `<!-- gen:NAME -->` ... `<!-- /gen:NAME -->` blocks;
  hand-written interpretation lives only in `<!-- prose:NAME -->` ... `<!-- /prose:NAME -->`
  blocks (`question`, `caveats`, `verdict-notes`). Section order follows the q545 layout:
  title → question → Arms → Decision rule → Context per arm → Setup → Method → Results →
  Where the levels fail → Launch checks → Caveats → Verdict, then any `--appendix` blocks.
- **`--check`** — fails when a gen block is stale against a fresh render, when a gen block is
  missing or unexpected, when `--triage` was not given (triage is mandatory for C6b), or when a
  decimal/percent in prose is not backed by a generated block. Bare integers (dates, ctx sizes,
  ticket ids) and dotted version strings (`llama.cpp v1.1.1`) are exempt; if a number is
  legitimately unbacked, render it in a gen block rather than allowlisting it. A `--appendix
  NAME=FILE` verbatim file is byte-checked the same way.
- **Appendices** — `--appendix NAME=D/aw_secondary` (a directory) renders a table labelled
  "not deciding" whenever its stamped protocol hash differs from the deciding protocol's hash,
  so secondary runs can be shown without ever deciding. All emitted paths are bench-dir-relative;
  the generator never emits a local filesystem path.
- **Harder suite** (gpumod-qbtj) — `--hard D/hard` adds a `gen:hard` block under the heading
  "Harder suite (descriptive, not deciding)", after Verdict and before any appendices. The
  directory holds the harder-suite result files `hard_<suite>_<arm>.json`. For each suite and
  arm the block shows the mean score (0-1, 3 dp) and the item count. Each challenger also gets
  the challenger-minus-incumbent paired diff with a 95% paired t CI, the paired n and the
  missing keys, which are listed and never imputed. The block never enters the decision rule
  and carries no p-value. It also labels the hard-protocol hash, and whether the parent
  protocol hash matches this run's protocol or differs from it. These are input errors (exit 2):
  an empty directory, mixed protocol stamps, a duplicate key, or an arm that is not a protocol
  arm. Without `--hard` the render is unchanged. Pass `--hard` on every `--write` and `--check`
  once a README has the block: without it, `--check` fails on the unknown gen block `hard`
  (exit 1) and `--write` refuses the README (exit 2). A standalone hard-suite pilot with no
  deciding run is not reported this way; it has its own summary
  (`python -m gpumod.benchmarks.hard.harness summarize`).

### Temperature

All models are tested with **temperature = 0.2** for deterministic,
comparable outputs. This overrides any model-specific preset defaults.

### Prompt Categories (Radar Chart Axes)

| # | Category | Prompts | Hallucination Detection |
|---|----------|---------|------------------------|
| 1 | Factual Knowledge | 3 | Yes - ground truth verification |
| 2 | Reasoning and Logic | 3 | No |
| 3 | Code Generation | 3 | No |
| 4 | Hard Code Generation | 5 | No |
| 5 | Tool Use / Structured Output | 2 | No |
| 6 | Writing and Summarization | 2 | No |
| 7 | German Language | 3 | Yes - for factual prompts |
| 8 | Grammar Evaluation | 3 | No |

**Hard Code Generation** includes:
- LRU cache implementation (data structures)
- Async code refactoring (concurrency patterns)
- Thread-safe queue (synchronization)
- SQL injection detection (security)
- Regex parser (parsing)

**German Language** tests multilingual capabilities:
- German historical facts (with ground truth)
- German math word problems (MGSM-style)
- German-to-English translation

**Grammar Evaluation** tests linguistic competence:
- Grammar correction
- Grammaticality judgment (CoLA-style)
- Style improvement

### Hallucination Detection (Factual Knowledge)

Each factual prompt has a **ground truth** consisting of verifiable facts.
After the model responds, the checker runs two tests:

1. **Presence check** - required keywords that MUST appear in the response.
   Missing = incomplete answer (score penalty, not hallucination).
2. **Forbidden-claim check** - keywords indicating a known false claim.
   Present = hallucination (e.g., Pluto listed as a planet).

Metrics produced per factual prompt:

| Metric | Meaning |
|--------|---------|
| `facts_correct` | Verified facts found in response |
| `facts_missing` | Expected facts not mentioned |
| `facts_hallucinated` | Forbidden/false claims detected |
| `hallucination_rate` | hallucinated / (correct + hallucinated) |

### Consistency Checking (SelfCheckGPT)

Optional multi-run consistency analysis using the SelfCheckGPT approach.
When enabled, each factual prompt is run multiple times (default: 5),
and responses are analyzed for self-consistency.

```bash
uv run python scripts/benchmark.py \
  --model nemotron-3-nano \
  --consistency-check \
  --consistency-runs 5 \
  --output docs/benchmarks/run/
```

The insight: if a model knows a fact, it will consistently produce it;
if hallucinating, responses will diverge across runs.

Metrics produced when consistency checking is enabled:

| Metric | Meaning |
|--------|---------|
| `consistency_score` | 0.0-1.0, how consistent facts are across runs |
| `inconsistent_facts` | Facts that appeared in < 50% of runs |
| `runs` | Number of times the prompt was executed |

A low consistency score (< 0.7) indicates potential hallucinations
that keyword-based detection might miss.

### Performance Metrics

| Metric | Source | Unit |
|--------|--------|------|
| Time to First Token (TTFT) | Client-side streaming | ms |
| Generation speed | Server `timings` | tok/s |
| Prompt processing speed | Server `timings` | tok/s |
| Total response time | Client-side | ms |
| VRAM (peak) | `nvidia-smi` | MB |
| Model load time | Router load API | ms |
| Model unload time | Router unload API | ms |

### Mode-Switching Lifecycle Test

Measures user-visible latency for mode transitions:

```
blank -> code_model -> RAG (embedding) -> code_model
```

Each step:
1. **Unload** current model (timed)
2. **Load** next model (timed)
3. **Verification request** - simple prompt confirming model works (timed)

Total switch time = unload + load + first-request TTFT.

### Quality Scoring

All responses are scored **1-5** by the evaluator (Claude Opus 4.6) after
the benchmark run completes. Scoring rubric:

| Score | Meaning |
|-------|---------|
| 5 | Perfect - complete, accurate, well-formatted |
| 4 | Good - minor issues, mostly correct |
| 3 | Acceptable - some errors or missing info |
| 2 | Poor - significant errors or incomplete |
| 1 | Failed - wrong answer or gibberish |

For factual prompts, the hallucination rate adjusts the score:
- 0% hallucination + all facts present -> 5
- 0% hallucination + some facts missing -> 4
- Any hallucination detected -> capped at 2

## Adding a New Model

1. Register the model in `llama_cpp_gguf_presets.ini`
2. Run the benchmark script with `--model <model-id>`
3. The evaluator scores the responses
4. Regenerate charts

---

## Job Queue Challenge

A graduated difficulty benchmark for evaluating LLM coding capabilities.
See [20260226_qwen35_job_queue_challenge/README.md](20260226_qwen35_job_queue_challenge/README.md) for full details.

**Judge:** Claude Code (Opus 4.6) — designed prompts, ran benchmarks, scored via pytest

### Quick Start

```bash
# Run single iteration (quick test)
uv run python docs/benchmarks/20260226_qwen35_job_queue_challenge/benchmark_runner.py \
    --model qwen35-27b-q3 --port 7093

# Run 5 iterations for reliable results (recommended)
uv run python docs/benchmarks/20260226_qwen35_job_queue_challenge/benchmark_runner.py \
    --model qwen35-27b-q3 --port 7093 \
    --iterations 5 \
    --output docs/benchmarks/20260226_qwen35_job_queue_challenge/
```

### Difficulty Levels

| Level | Task | Points |
|-------|------|--------|
| L1 | Basic queue (add/get, FIFO) | 25 |
| L2 | Retry with exponential backoff | 25 |
| L3 | Priority scheduling | 25 |
| L4 | Find & fix concurrency bug | 15 |
| L5 | Multi-file refactoring | 10 |

**Total: 100 points**

### Multi-Iteration Mode

For reliable comparisons, run 5 iterations:

```bash
--iterations 5
```

This produces:
- Best score (used for artifacts)
- Average, min, max scores
- All individual scores for variance analysis

Results are saved to `result_<model>.json` with statistics.
