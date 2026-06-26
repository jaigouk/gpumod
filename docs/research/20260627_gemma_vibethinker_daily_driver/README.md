# Gemma 4 12B + VibeThinker 3B as a research daily-driver

Can a capable mid-size model (Gemma 4 12B) and a tiny verifiable-reasoning model
(VibeThinker-3B) work as a **team** for agentic tasks — and what is each one
actually good and bad at? This is the intended `hermes-vibe-2x` pairing for a
**research / Hermes-agent daily driver** (note synthesis, analysis, knowledge
work — not daily coding).

We stress-tested the pairing on a build task (a multi-round, gated, four-persona
engineering loop) and measured who carried it.

## Setup

| Component | Value |
|---|---|
| GPU | RTX 4090, 24 GB |
| Mode | `hermes-vibe-2x` — measured 20.2 GB used / 3.8 GB free, flat under load |
| Model A | **Gemma 4 12B QAT UD-Q4_K_XL + MTP** — `:7107`, `--parallel 2`, 131072 ctx/slot |
| Model B | **VibeThinker-3B Q8_0** — `:7115`, `--parallel 2`, 131072 ctx/slot |
| Runtime | llama.cpp b9784; embeddings CPU-only (no GPU co-tenant) |

---

## Methodology

### Architecture — 4 personas on 2 endpoints, driven by a courier

The two `--parallel 2` services host four single-shot personas. A deterministic
Python **courier** is the only stateful, tooled actor: it carries fully
self-contained messages between personas, runs the real quality gates, and keeps
the input read-only.

```mermaid
flowchart LR
    H["Human goal"] --> G1
    subgraph GEMMA[":7107 · Gemma 4 12B QAT+MTP"]
        G1["Gemma-1 · PM / Tech-Lead<br/>design · work orders · review · STATUS"]
        G2["Gemma-2 · Developer<br/>TDD · DDD · SOLID code"]
    end
    subgraph VIBE[":7115 · VibeThinker-3B Q8"]
        V1["VibeThinker-1 · QA<br/>PASS / FAIL"]
        V2["VibeThinker-2 · Logic-checker<br/>bounded OKF verdicts (on demand)"]
    end
    C{{"Courier<br/>message bus · gates · read-only snapshot"}}
    G1 <--> C
    G2 <--> C
    C <--> V1
    C -.optional.-> V2
```

### The task & the loop

The team built a small markdown→"OKF" indexer (indexer + query + answer + tests),
TDD/DDD/SOLID, to a passing, accepted deliverable. Three invariants are enforced
in courier code: **single decider** (only the TL sets `STATUS:`), **single
writer** (only the developer emits code files), **verification ≠ authorship**
(VibeThinker emits only `VERDICT:`/`RESULT:`).

```mermaid
flowchart TD
    A["TL: system design + WORK ORDER #n"] --> B
    subgraph SLICE["per work order — cap 3 rounds"]
        B["Dev: test-first + code"] --> G["Courier runs<br/>ruff · mypy · pytest"]
        G -- RED --> B
        G -- GREEN --> Q["VibeThinker QA"]
        Q -- FAIL --> B
        Q -- PASS --> R["TL code review"]
    end
    R -- NEEDS_WORK --> A
    R -- DONE --> Z["Stakeholder summary"]
    R -- BLOCKED --> Z
    B -. "ASK LOGIC-CHECKER (optional)" .-> O["VibeThinker-2 VERDICT"]
    O -. golden case .-> B
```

One round, as the messages actually flow:

```mermaid
sequenceDiagram
    participant TL as Gemma-1 · TL
    participant Dev as Gemma-2 · Dev
    participant Cx as Courier (gates)
    participant QA as VibeThinker-1 · QA
    TL->>Dev: WORK ORDER #n (one slice)
    loop up to 3 fix-iters
        Dev->>Cx: FILE blocks (test-first + code)
        Cx->>Cx: ruff + mypy + pytest
        Cx-->>Dev: exact gate errors (if RED)
    end
    Cx->>QA: green code + gate output
    QA-->>TL: QA REPORT — PASS / FAIL
    TL->>TL: code review → DONE | NEEDS_WORK + next slice
```

### Parameters (the recorded run)

| Parameter | Value |
|---|---|
| Caps | `max_rounds=3`, `max_qa=2`, `max_fix=3` |
| Token budgets | TL 8000 · developer 60000 · QA 30000 · oracle 16000 |
| Per-call timeout | 1800 s |
| Gemma sampler | temp 0.7 / top_p 0.95 / top_k 64 |
| VibeThinker sampler | temp 1.0 / top_p 0.95 / top_k 0 |
| Calls per persona | **single-shot (no best-of-N)** — a limitation; VibeThinker's best-of-N strength was not exercised |
| Gates (courier-run) | `ruff format` (autofix) → `ruff check` + `mypy` + `pytest` (all blocking) |
| Input safety | inbox copied to a read-only snapshot; generated code never saw the original |

The courier records the evaluation metrics itself; the harness is gate-clean
(ruff/mypy/pytest, 69 unit tests) so the measurements aren't confounded by
harness bugs.

---

## Measurement results

### Outcome

| Measure | Result |
|---|---|
| Terminal status | **NEEDS_WORK**, gates **RED**, hit the 3-round cap (~20 min wall) |
| Model calls | **18 developer · 6 QA · 5 TL · 0 logic-checker** (29 total) |
| Gemma deliverable | `okf_index.py` (5.9 KB) · `okf_query.py` (2.6 KB) · `okf_answer.py` (1.1 KB) · `tests/test_okf.py` (6.5 KB) — complete |

Where the work went — Gemma did **~79%** of all model calls; the logic-checker
was never invoked:

```mermaid
pie showData title "Model calls (29 total; logic-checker = 0)"
    "Developer · Gemma-2" : 18
    "QA · VibeThinker-1" : 6
    "TL · Gemma-1" : 5
```

### Gemma's code quality (verified post-hoc on its output)

| Gate | Result |
|---|---|
| **pytest** | ✅ **11 / 11 pass** — logic correct |
| **mypy** (6 files) | ✅ **clean** |
| **ruff** | ❌ **1 error: `I001` import-sort in okf_query.py — auto-fixable (`--fix`)** |

That single auto-fixable lint is the **only** thing that kept the run RED — even
after the TL spent an entire work order ("Linter Fixes & Package Structure") on it.

| Dev slice | Fix-iters to GREEN | Reached GREEN |
|---|---|---|
| initial slice | 3 / 3 | ❌ |
| Linter Fixes & Package Structure | 3 / 3 | ❌ |
| `okf_query.py` | 3 / 3 | ❌ |

### VibeThinker's contribution

| Role | Activity | Value added |
|---|---|---|
| QA (VibeThinker-1) | 6 reports filed | **0 issues caught beyond ruff/mypy/pytest** |
| Logic-checker (VibeThinker-2) | 0 requested, 0 used | **never invoked** (optional ⇒ unused) |
| **Net** | — | **zero** |

---

## Evaluation

### Gemma 4 12B QAT+MTP

| 👍 Good | 👎 Bad |
|---|---|
| Capable code generation — complete, **mypy-clean, 11/11-tests** tool over a multi-round loop | **Last-mile precision** — could not clear one *auto-fixable* lint in 3 rounds, even when explicitly tasked |
| Strong agent driver — orchestration, decisions, 131K ctx, tool-use, MTP-fast, fits VRAM | Mid-size ceiling on deep/niche reasoning |
| Carried ~79% of the work and produced the entire deliverable | (Separately observed: brittle with strict machine-parseable output) |

### VibeThinker-3B Q8

| 👍 Good | 👎 Bad |
|---|---|
| Cheap (~8 GB, 2 slots) — room to run a small reasoning/persona panel | **Cannot author code** (developer role never converges) |
| Card strength is bounded, verifiable single-shot reasoning (math/STEM) | **Useless as open-ended QA** — 0 issues beyond the gates over 6 reports |
| | **Dead weight when merely *available*** — 0 consultations when optional |
| | Tool-less, single-shot — cannot orchestrate or hold state |

> **Measured here, VibeThinker added nothing.** Its potential value — bounded,
> *pushed* analytical reasoning — was **not exercised** in this build task (it was
> never invoked as the oracle, and single-shot "review the code" QA is redundant
> with the gates). That is the basis for the recommendation below, not a measured
> win.

---

## How to use them well — for the research daily-driver

The build task shows what each model is for. A research loop is
`decompose → analyse → synthesise`, which plays to those strengths **if** you wire
it deliberately:

```mermaid
flowchart LR
    S["sources / inbox"] --> G["Gemma · agent<br/>read · decompose · drive tools · synthesise · write"]
    G == "PUSH narrow,<br/>checkable questions" ==> V["VibeThinker · panel<br/>skeptic ‖ analyst (best-of-N)"]
    V == "analyses" ==> G
    G --> O["final note:<br/>Consensus / Tensions / Next steps"]
    G -. "lint / format / exact parsing" .-> T["deterministic tooling"]
```

1. **Gemma is the agent** — it reads (long ctx), drives tools, decides, and writes
   the synthesis. It owns the loop and the artifact. *(Proven capable here.)*
2. **VibeThinker is a *pushed* analytical panel, not a helper-on-call** — for each
   bounded analytical sub-question, *dispatch* it to VibeThinker (best-of-N or
   several personas) and feed results back to Gemma. The run proved it is **never
   pulled if left optional**, so push it.
3. **Keep its questions narrow and checkable** — "critique this claim",
   "complexity/feasibility here", "steelman the opposing view" — never "review
   this", never "write this".
4. **Give deterministic/precision work to tooling, not either model** — auto-fix
   lints, format, and parse leniently with a retry. This one change would have
   turned the build run GREEN.

## Bottom line

- **Gemma is the workhorse** — orchestrator, writer, and a solid coder; lean on it
  for the agent loop and any quick script.
- **VibeThinker only pays off when pushed narrow, verifiable questions** — for
  *authoring* or *open-ended QA* it was dead weight; for *bounded pushed analysis*
  it is plausibly useful but unproven here.
- **Dominant failure mode: using a model outside its strength** — VibeThinker
  doing open-ended QA, or leaning on Gemma for mechanical precision.

### Caveats

One task, one run — **directional, not statistical**. VibeThinker was called
single-shot (best-of-N not used) and its intended analytical role was never
triggered, both of which understate it. The corrective changes (courier auto-fixes
mechanical lints; orchestrator *pushes* questions to VibeThinker) are
recommendations, not yet re-tested.
