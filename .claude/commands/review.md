---
name: review
description: Structured code review — bugs, clarity, SOLID, tests, security
allowed-tools: Read, Grep, Glob, Bash
---

# /review <target>

Structured code review for the gpumod Python codebase.

**Reviewing writes no gate file; resolving does.** The review pass itself is
read-only analysis — opening a ledger for it would leave a stale `GATES.md` blocking
later turns (`.agents/gate-conventions.md`, trap 5). But the moment a finding is
accepted for fixing, it becomes a gate: Step 5 turns the CRITICAL/MAJOR list into
`gates/review-<target>.md`, and the `unlazy` Stop hook then blocks this session from
ending until every accepted finding is provably fixed. That is the point — "I fixed
most of the review comments" is the exact failure this converts into a wall.

## Usage

```
/review                          # Review all uncommitted changes (staged + unstaged)
/review --staged                 # Review only staged changes
/review <commit-sha>             # Review a specific commit
/review <branch>                 # Review branch diff against main
/review <file-path>              # Review a specific file
/review <ticket-id>              # Review all changes related to a ticket
```

## Process

### Step 1 — Gather the Diff

Based on `<target>`:
- No target or `--staged`: `git diff --cached` (staged) or `git diff` (all uncommitted)
- Commit SHA: `git show <sha>`
- Branch: `git diff main...<branch>`
- File path: `git diff HEAD -- <path>` + read the full file for context
- Ticket ID: `git log --all --grep="<ticket-id>" --oneline` → review those commits

List all changed files with `git diff --stat` for the relevant range.

### Step 2 — Read Changed Files

For EACH changed file, read:
1. The full diff (what changed)
2. The full file (surrounding context)
3. Related test files (same module, `test_` prefix)

### Step 3 — Review Checklist

Evaluate every change against these categories. Report findings per file.

#### A. Bugs & Correctness

- [ ] Off-by-one errors, boundary conditions
- [ ] None handling — can any value be unexpectedly None?
- [ ] Exception handling — are the right exceptions caught? Are any swallowed silently?
- [ ] Race conditions in async code
- [ ] Match/if-else chains handle all variants?
- [ ] Return value correctness — is the right thing returned in all branches?

#### B. Missing Elements

- [ ] Missing test coverage for new/changed code
- [ ] Missing edge case handling (empty input, very large input, special characters)
- [ ] Missing error messages or unclear error messages
- [ ] Missing type annotations
- [ ] Missing validation at system boundaries (user input, file I/O, external data)

#### C. Clarity & Cognitive Complexity

- [ ] Misleading variable/function names
- [ ] Functions doing too many things (> 1 responsibility)
- [ ] Deeply nested logic (> 3 levels) — can it be flattened?
- [ ] Magic numbers or strings — should be constants or enums
- [ ] Dead code, commented-out code, unused imports

#### D. SOLID Compliance

- [ ] **SRP**: Does each class/function have one reason to change?
- [ ] **OCP**: Can behavior be extended without modifying existing code?
- [ ] **LSP**: Do subtypes honor the contract of their base type?
- [ ] **ISP**: Are interfaces focused (no "god protocols")?
- [ ] **DIP**: Do modules depend on abstractions, not concretions?

#### E. Test Quality

- [ ] Tests follow RED/GREEN/REFACTOR — test was written first?
- [ ] Tests are independent (no shared mutable state between tests)
- [ ] Tests cover happy path AND edge cases from ticket
- [ ] Test names describe the scenario
- [ ] No logic in tests (no if/else, minimal setup)
- [ ] Mocks are minimal — only mock external services, never business logic

#### F. Commit Hygiene

- [ ] Each commit does ONE thing (single responsibility)
- [ ] Refactoring is separate from feature/bugfix commits
- [ ] Commit messages explain WHY, not just WHAT
- [ ] No formatting-only changes mixed with logic changes

#### G. Gate Integrity (only when the change came from a gated ticket)

If the work was done under a gate ledger (`gates/<ticket-id>.md`, or an archived
`.gates-archive/<ticket-id>.md`), audit the ledger as part of the diff:

- [ ] Every box is checked and every `EVIDENCE:` line holds real output — not
      `pending`, not prose like "verified"
- [ ] Re-run one or two of the CHECK commands yourself. A gate that passes on a
      claim nobody re-ran is a claim, not a gate
- [ ] Adversarial check on one passed gate: revert the line it guards and confirm
      the gate FAILS. If it still passes, the gate is decorative — that is a MAJOR
      finding about the tests, not a nit
- [ ] Any `ABANDON:` line has a stated reason and appears in the ticket's close
      reason. A silently dropped gate is a MAJOR finding
- [ ] Numbers in the dev's report match the ledger's evidence lines

#### H. Security (lightweight)

- [ ] No secrets, credentials, or PII in code or comments
- [ ] No `subprocess` with unsanitized input or `shell=True`
- [ ] File paths are validated/sanitized before use
- [ ] Jinja2 templates use sandboxed environment
- [ ] Error messages don't leak internal state or stack traces to users

### Step 4 — Produce Report

```
## Code Review: <target>

### Summary
- Files changed: N          <- from `git diff --stat`, counted, not estimated
- Findings: N CRITICAL / N MAJOR / N MINOR / N NIT   <- counted from the table below
- Verdict: [APPROVE | REQUEST CHANGES | DISCUSS]
- Risk level: [LOW | MEDIUM | HIGH]

Every number above is measured at report time. A confident wrong count is the single
most reproducible failure mode in review reports — if you cannot measure it, label it
unverified.

### Findings

#### <file-path>

| # | Severity | Category | Line | Finding |
|---|----------|----------|------|---------|
| 1 | CRITICAL | Bugs | 42 | Description of issue |
| 2 | MAJOR | SOLID | 15 | Description of issue |
| 3 | MINOR | Clarity | 88 | Description of issue |

### Quality Gate Status

| Gate | Result |
|------|--------|
| `uv run ruff check src/ tests/` | PASS/FAIL |
| `uv run ruff format --check src/ tests/` | PASS/FAIL |
| `uv run mypy src/ --strict` | PASS/FAIL |
| `uv run pytest tests/unit/ -q` | PASS/FAIL |

### Recommendations
1. [Actionable recommendation]
2. [Actionable recommendation]
```

### Step 5 — Resolve Loop (gated)

Run this when the user wants the findings fixed, not just listed. One gate per
accepted CRITICAL/MAJOR finding, written to `gates/review-<target>.md` **before**
touching any code:

```markdown
# Gates: review-<target>

Scope: fix every CRITICAL and MAJOR finding from the review of <target>

- [ ] F1: <finding 1 restated as the outcome that proves it fixed>
  CHECK: uv run pytest tests/unit/test_<module>.py::test_<name> -q
  EVIDENCE: pending

- [ ] F2: <finding 2>
  CHECK: <command that fails right now and passes once fixed>
  EVIDENCE: pending

- [ ] QG1: ruff lint clean
  CHECK: uv run ruff check src/ tests/
  EVIDENCE: pending

- [ ] QG2: ruff format clean
  CHECK: uv run ruff format --check src/ tests/
  EVIDENCE: pending

- [ ] QG3: mypy --strict clean
  CHECK: uv run mypy src/ --strict
  EVIDENCE: pending

- [ ] QG4: unit suite green
  CHECK: uv run pytest tests/unit/ -q
  EVIDENCE: pending
```

Then:

1. **Verify each F-gate fails now.** From the repo root:
   `node ~/.agents/skills/unlazy/scripts/gate-check.mjs` (no file argument — the
   checker drops the first positional arg unless a flag precedes it, so a bare path
   is silently ignored; see `.agents/gate-conventions.md`). An F-gate that is already
   green means the finding was wrong or the gate does not test it. Resolve that
   before writing any fix.
   For a correctness finding this usually means writing the failing test first (RED),
   which is the project's TDD rule and doubles as the gate.
2. **Fix one finding at a time**, re-running the checker after each.
3. **MINOR/NIT findings are not gates.** Fix them if trivial; otherwise file them
   with `bd create` and reference the ids in the report. Do not let them dilute a
   ledger whose purpose is CRITICAL/MAJOR.
4. **A finding that turns out to be wrong** gets `ABANDON: F<n> not a defect —
   <why>` and an explicit line in the report. Do not just delete the gate.
5. **Close out** on `ALL MET`: paste the ledger count into the report, then
   `mkdir -p .gates-archive && mv gates/review-<target>.md .gates-archive/`.

```
### Resolve Ledger
<N>/<N> gates met  (<N> abandoned: <ids + reasons>)
Filed as tickets: <bd ids for deferred MINOR/NIT>
```

### Severity Definitions

| Severity | Meaning | Action |
|----------|---------|--------|
| **CRITICAL** | Bug, data loss, security hole, broken functionality | Must fix before merge |
| **MAJOR** | SOLID violation, missing tests, unclear logic | Should fix before merge |
| **MINOR** | Naming, style, minor clarity improvement | Fix if easy, otherwise note |
| **NIT** | Preference, optional improvement | Author's discretion |

### Verdict Rules

- **APPROVE**: Zero CRITICAL, zero MAJOR. Only MINOR/NIT findings.
- **REQUEST CHANGES**: Any CRITICAL or MAJOR finding.
- **DISCUSS**: Architectural question that needs team/user input before deciding.

After a resolve loop, the verdict may only become APPROVE when the ledger reads
`ALL MET` — with every abandoned gate listed and justified. A verdict written while
gates are unmet is the report-before-done failure, and the Stop hook will block the
turn anyway.

## Rules

1. **Read before you judge.** Every finding cites `file:line` from a file you opened.
2. **Measure every number at report time.** Findings counts, file counts, test
   counts — from a command, not from memory.
3. **A finding worth fixing is worth a gate.** If you cannot write a CHECK that
   fails now and passes when fixed, you have not understood the finding well enough
   to hand it to anyone.
4. **Never open a ledger for the review pass itself** — only for the resolve loop,
   and archive it on close. See `.agents/gate-conventions.md`.
5. **No PII in a report or a gate file.** Evidence lines capture raw output; sanitise
   `/home/<user>` → `~` before pasting any of it into a beads ticket or a doc.
