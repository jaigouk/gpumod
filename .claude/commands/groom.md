---
name: groom
description: Deep-groom a ticket — implementation simulation, scope check, split detection
allowed-tools: Read, Grep, Glob, Bash
---

# /groom <ticket-id>

Deep-groom a single ticket before claiming it. Runs an **implementation simulation** to catch gaps like missing modules, signature mismatches, and scope overload.

**This command writes no gate file.** Grooming is a read-only analysis pass, and a
`GATES.md` left at the repo root blocks every later turn in this session's directory
(`.agents/gate-conventions.md`, trap 5). What grooming *does* own is the ticket's
**Gates** section: it must leave that section runnable, because `/launch-team` copies
it verbatim into `gates/<ticket-id>.md`.

## Usage

```
/groom beads-xxx           # Deep-groom one ticket
```

Always groom ONE ticket at a time. Never batch-groom.

## Process

### Phase 1 — Load Context

```bash
bd show <ticket-id>
bd comments <ticket-id>
bd dep list <ticket-id>
bd label list <ticket-id>
```

### Phase 2 — Quick Checks

Verify (can be done from the ticket description alone):

- [ ] **TDD phases** — RED/GREEN/REFACTOR with specific test names and file paths
- [ ] **SOLID mapping** — concrete implementations, not generic placeholders
- [ ] **AC testability** — every acceptance criterion is testable, not vague
- [ ] **Gates present** — the ticket has a **Gates** section in the format of
  `.agents/gate-conventions.md`: checkbox at column 0 with an `ID:` prefix, indented
  `CHECK:`, `EXPECT:` only where the exit code lies, and an `EVIDENCE:` line on
  **every** gate including manual ones (a checked box with no EVIDENCE line is
  permanently unmet — trap 1)
- [ ] **Gate coverage** — every AC item maps to at least one gate; the canonical
  QG1-QG4 block is present, plus QG5 if the ticket touches `src/gpumod/templates/`
  or preset schema, plus QG6 if it touches `docs/**`
- [ ] **No PII** — the ticket body has no real home paths (`/home/<actual-user>/…`),
  usernames, real names, or machine brand/model. bd issues are committed to the
  PUBLIC repo. If any is present, scrub it (`bd update` → `bd export`) before grooming further.

### Phase 3 — Implementation Simulation (THE CRITICAL STEP)

**This is not optional. Read actual code. Trace actual chains.**

#### 3a. Read every referenced source file

For EVERY file the ticket mentions or depends on, use the Read tool:
- Existing modules in the same area
- Models used in signatures (`models.py`)
- Service drivers if applicable (`services/drivers/`)
- Templates if applicable (`templates/`)
- Config and database code if applicable (`config.py`, `db.py`)

**Do NOT say "verified" without citing the file and line you read.**

#### 3b. Trace the dependency chain

For each new class/function the ticket creates, write out:

```
new_function(dep1, dep2)
  → dep1 type: SomeClass at src/gpumod/module.py:NN
  → method called: dep1.method() — confirmed line NN
  → dep2 type: AnotherClass at src/gpumod/other.py:NN
  → imports needed: from gpumod.module import SomeClass
```

If any link is "TBD" or unresolved → **FAIL**.

#### 3c. Verify method signatures

For each method the ticket will call:
- Read the actual definition
- Compare parameter types and return types **exactly**
- Flag mismatches

#### 3d. Cross-reference within the ticket

- Does the design match the actual code structure?
- Do the steps include updating existing tests that will break?
- Does the TDD section have tests for every AC item?

### Phase 3e — Gate dry-run (do not skip)

Read the ticket's Gates section and **execute each CHECK command as written**, from
the repo root. You are not checking whether it passes — most will fail, that is the
RED phase and it is correct. You are separating two failure modes:

| Observed | Meaning | Action |
|----------|---------|--------|
| assertion / test failure, "no tests ran", missing module the ticket will create | correct RED — the gate is live | leave it |
| `command not found`, `unrecognized arguments`, `no such file or directory` on a *path the ticket does not create*, shell syntax error | the gate is **broken** and will never flip | rewrite it, note it in the report |
| passes already | the AC is either already satisfied or the gate is not decisive | investigate; a gate that is green before any work is a false gate |

Then audit the EXPECT lines specifically. An `EXPECT:` whose string also appears on
the command's failure path is worse than no EXPECT at all — the measured example is
`ruff format --check`, which prints `1 file would be reformatted, 1 file already
formatted` when it fails, so `EXPECT: already formatted` passes a failing gate. When
in doubt, delete the EXPECT and let the exit code decide (`uv run` propagates it).

```bash
node ~/.agents/skills/unlazy/scripts/gate-check.mjs --status <file>   # parse check only, runs nothing
```

Use `--status` against a scratch copy of the Gates section to confirm the file
*parses* as gates at all: it prints `no gates found` when the indentation is wrong,
which is the single most common authoring error.

### Phase 4 — Scope Check

Count from the ticket:

| Metric | Threshold | Action |
|--------|-----------|--------|
| New files to create | > 5 | Flag for split |
| New functions/methods | > 20 | Flag for split |
| Modules touched | > 3 | Flag for split |
| Security + business logic | mixed | Must split |

If ANY threshold exceeded → recommend specific split.

### Phase 5 — Report

```
================================================================
GROOMING REPORT: <ticket-id>
================================================================

TDD/SOLID/AC:      [PASS | FAIL]

IMPLEMENTATION SIMULATION:
  Files read:       <N> (list each with path)
  Dependency chain:  [COMPLETE | BROKEN at <link>]
  Signature mismatches: <N>
    - <method>: ticket says X, code has Y (file:line)
  Missing modules:  <N>
  Missing imports:  <N>

GATES:
  Gates in ticket:  <N> (<N> runnable, <N> manual)
  AC items covered: <N>/<N>
  Dry-run:          <N> correct-RED, <N> BROKEN, <N> already-green
    - <gate id>: <why it is broken, and the rewrite>
  Non-decisive EXPECT: <N>
  Quality-gate block: [QG1-4 present | MISSING] QG5 [needed/present/n-a] QG6 [needed/present/n-a]

SCOPE:
  New files: <N>  |  Functions: <N>  |  Modules: <N>
  [OK | SPLIT RECOMMENDED — <reason>]

================================================================
VERDICT: [READY | NEEDS UPDATE | NEEDS SPLIT]
================================================================
```

A ticket with a broken or missing gate is **NEEDS UPDATE**, never READY — it would
hand the implementing agent a ledger that cannot close. Fix the Gates section with
`bd update` (then `bd export`) before re-running the verdict.

## Rules

1. **One ticket at a time.** Never batch-groom multiple tickets in one pass.
2. **Read before you verify.** Every claim must cite the file:line you actually read.
3. **Trace before you approve.** Write out the dependency chain. No shortcuts.
4. **Split before you bloat.** Two focused tickets > one that gets re-scoped mid-implementation.
5. **No false confidence.** If unsure about any step, mark FAIL and say what's unclear.
6. **No PII.** bd issues ship to the PUBLIC repo. Never author or leave real home
   paths, usernames, real names, or machine brand/model in a ticket; scrub on sight.
7. **Run the gates, don't read them.** A CHECK command that has never been executed
   is an assumption. Phase 3e is the cheapest step in this command and it is the one
   that stops a team session from stalling on an unclosable ledger.
8. **Leave no gate file behind.** If you created a scratch gate file to test parsing,
   put it in the scratchpad, not the repo root — and delete it. See
   `.agents/gate-conventions.md`, trap 5.
