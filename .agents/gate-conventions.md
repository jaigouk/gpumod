# Gate conventions (unlazy integration)

The `unlazy` skill lives in the shared skills tree (`~/.agents/skills/unlazy`), so
every harness on this machine can load it. **The tree's root differs per host:** on the
eGPU host it is `~/.pi/agent/skills/unlazy` and `~/.agents` does not exist. Substitute the
local root in every `~/.agents/skills/unlazy/...` path below (find it with
`ls -d ~/.agents/skills/unlazy ~/.pi/agent/skills/unlazy 2>/dev/null`). Where the harness supports a
stop/end-of-turn hook, the bundled `stop-hook.mjs` is registered there and is not
advisory: while a gate file in the session's working directory holds an unchecked box
or pending evidence, the top-level agent **cannot end its turn**. On Claude Code that
registration lives in the user settings file as a `Stop` hook; on a harness with no
such hook the ledger still works, and the layer that always holds is the parent
re-running the child's checks.

This file is the single contract for how gate files are written, where they live, and
when they are removed. The workflow command definitions and the per-role memory trees
both point here — do not restate the format in either place. Harness-neutral map for
humans: [`docs/workflow.md`](../docs/workflow.md).

Upstream spec: `~/.agents/skills/unlazy/references/gates.md`. Everything below is
either that spec or a **measured** property of the installed scripts on this host
(verified 2026-08-22 against `stop-hook.mjs` / `gate-check.mjs`).

## Where gate files must live

The hook scans **exactly two paths, relative to the session cwd** — no recursion:

| Path | Use |
|------|-----|
| `<repo-root>/GATES.md` | the single piece of work active right now (solo mode) |
| `<repo-root>/gates/<ticket-id>.md` | one file per ticket / per leaf (team mode) |
| `<repo-root>/gates/node-<name>.md` | integration gates for a multi-ticket run |

Anything nested deeper (`docs/x/GATES.md`, `.gates/foo.md`) is **invisible to the
hook** — it is documentation, not enforcement. Gate files are **gitignored**: they
are process artifacts, and their evidence lines capture raw command output, which
on this public repo is a PII vector (see Privacy below). The durable record is the
beads ticket, not the gate file.

## Format

Checkbox at **column 0**; attributes **indented**. Both are regex-enforced
(`/^- \[( |x|X)\] (.*)$/` and `/^\s+(CHECK|EXPECT|EVIDENCE):/`), so an indented
checkbox or a flush-left `CHECK:` is silently not a gate.

```markdown
# Gates: gpumod-abc — <ticket title>

Scope: <one line: what this ticket delivers>

- [ ] G1: <observable outcome a stranger could judge>
  CHECK: <shell command, run from repo root>
  EVIDENCE: pending

- [ ] G2: <outcome whose success marker is a string, not an exit code>
  CHECK: <command>
  EXPECT: <decisive substring, or /regex/>
  EVIDENCE: pending

- [ ] G3: <manual outcome — no command can prove it>
  EVIDENCE: pending
```

Five to twelve gates per ticket. Two means the ticket is under-specified; twenty
means it should have been two tickets.

## Eight traps, all measured on this host

1. **Every gate needs an `EVIDENCE:` line, even a manual one.** `gate-check` only
   writes evidence into an *existing* EVIDENCE line. A `- [x]` gate with no
   EVIDENCE line at all reads as `evidence === null` → **pending → unmet forever**,
   and it will block turn end until the loop guard gives up. Measured: a two-line
   file containing only `- [x] G9: claim` blocked the hook.
2. **Prefer no `EXPECT:` — let the exit code decide.** With no EXPECT, `res.status === 0`
   decides, and all four gpumod gates are exit-code truthful (`uv run` propagates
   the child status; measured rc=3 through `uv run python -c 'sys.exit(3)'`).
   Write an EXPECT only when the exit code lies, and then make it decisive:
   `EXPECT: already formatted` is a **bug**, because `ruff format --check` prints
   `1 file would be reformatted, 1 file already formatted` on the failure path too
   (measured, rc=1). Match what can only appear on success.
3. **Give every gate an `ID:` prefix.** The id is parsed as `^(\S+?):` from the
   title; without a colon it becomes the first 24 characters of the title text,
   which makes the `ABANDON:` escape unwritable.
4. **Never put a plain `- ` bullet between a gate and its attributes.** Any line
   starting with `- ` or `#` that is not a checkbox resets the parser, orphaning the
   CHECK/EXPECT/EVIDENCE lines below it.
5. **A stale gate file poisons every later turn in this repo.** The hook re-reads
   cwd on every Stop, so a `GATES.md` left over from a closed ticket blocks
   unrelated one-line edits days later. Archival on close is mandatory, not tidiness
   (see Lifecycle).
6. **Subagents do not fire this hook.** It is a `Stop` hook, not `SubagentStop`, so
   `launch-team` devs are unenforced; only the session's main agent is blocked. In a
   team session that main agent is the **tech-lead**, which is exactly where the
   verification hierarchy belongs: a leaf's self-report counts for nothing, the
   parent re-runs the leaf's own CHECK lines.
7. **The loop guard is an escape valve, not a workflow.** After 6 consecutive
   blocked stops with **no change** to the gate files' combined content, the hook
   releases with a warning and lets an unfinished turn end. Counter state lives in
   `.unlazy-hook-state.json`; any edit to a gate file resets it. Never plan to ride
   it out — use ABANDON.

8. **Never build a gate file from `bd show` output — use `bd show --json`.** Measured
   2026-08-22 on gpumod-p5lb: `bd show` renders the `design` field indented by two
   spaces and hard-wraps it at ~78 columns, which breaks a gate file two ways at
   once. The indent puts every checkbox off column 0, so the parser sees **no gates
   found** (trap 1's sibling), and the wrap splits `CHECK:` commands mid-line, so
   even a re-indented copy would run a truncated command. The raw field is intact —
   `bd show <id> --json` returned all 6030 characters unwrapped, and the extracted
   block parsed as 11 gates. `/launch-team` must materialise `gates/<ticket-id>.md`
   from the JSON field, never from the rendered view.

9. **Re-materialising a ledger wipes its earned boxes.** Regenerating
   `gates/<ticket-id>.md` from the ticket's Gates section mid-wave (e.g. after a
   groom or review adds a gate) resets every `- [x]` to `- [ ]` and every
   EVIDENCE to `pending` — the old boxes are gone, and counts claimed from
   memory are lies. Measured 2026-12-20 (gpumod-i0og): one mid-wave Gates edit
   cost a full ledger re-run. Rule: after ANY ticket Gates edit, re-run the
   ledger before claiming counts.

## Running the checker

```bash
cd <repo-root>
node ~/.agents/skills/unlazy/scripts/gate-check.mjs             # ALL gate files — use this form
node ~/.agents/skills/unlazy/scripts/gate-check.mjs --status    # report only, runs nothing
node ~/.agents/skills/unlazy/scripts/gate-check.mjs --timeout 600 gates/gpumod-abc.md   # one file
```

**Always run it with no file arguments, or with a `--flag` first.** Measured bug in
the installed `gate-check.mjs` (2026-08-22): its argument filter is
`args.filter((a, i) => !a.startsWith("--") && i !== tIdx + 1)`, and when `--timeout`
is absent `tIdx` is `-1`, so **argv index 0 is dropped unconditionally**. Two ways
that bites:

| Invocation | What actually happens |
|------------|----------------------|
| `gate-check.mjs gates/a.md` | the path is dropped; it silently scans `GATES.md` + `gates/*.md` instead — or exits 2 if neither exists |
| `gate-check.mjs gates/a.md gates/b.md` | **`a.md` is silently skipped** and it can print `ALL MET` while a.md is untouched |
| `gate-check.mjs` | correct — and the defaults are exactly our convention paths |
| `gate-check.mjs --status gates/a.md gates/b.md` | correct — the flag absorbs index 0 |
| `gate-check.mjs --timeout 600 gates/a.md` | correct |

A false `ALL MET` is the worst possible failure for this tool, so prefer the
no-argument form: our gate files already live exactly where it looks.

Exit 0 = all met or honestly abandoned; 1 = unmet remain; 2 = usage/parse error.
It runs each unmet gate's CHECK, flips the box only on success, and rewrites the
EVIDENCE line with the **last two non-empty output lines joined by ` | `, capped at
200 chars**. That is why a CHECK should end in its own verdict line: the summary is
what becomes the evidence.

`pytest tests/unit/` takes ~45 s, so the default 120 s per-check timeout is fine;
pass `--timeout 600` for a gate that runs the full suite or `install-all`.

## The canonical gpumod quality-gate block

Paste this verbatim into any gate file for a code-touching ticket. Success markers
are measured, not remembered (2026-08-22: `All checks passed!`, `256 files already
formatted`, `Success: no issues found in 121 source files`, `2605 passed, 5 skipped`):

```markdown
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

Add per-ticket, as applicable:

```markdown
- [ ] QG5: templates re-render across the whole preset matrix
  CHECK: uv run gpumod template install-all --yes
  EVIDENCE: pending
```

`QG5` is **mandatory** for any ticket touching `src/gpumod/templates/` or
`presets/llm/*.yaml` schema expectations — pytest does not cover the preset matrix
(see `.claude/CLAUDE.md`, "Template-Touching Tickets").

```markdown
- [ ] QG6: docs build strict-clean
  CHECK: uv run mkdocs build --strict
  EVIDENCE: pending
```

`QG6` for any ticket touching `docs/**` or `mkdocs.yml` — warnings are fatal in CI.

## The numbers rule

Any number that will appear in a final report needs its own gate whose CHECK
measures it. Stating a count from memory is the single most reproducible failure
this discipline exists to kill. In practice: the test count, the file count, the
"N findings" in a review, the "N files read" in a groom report.

```markdown
- [ ] M1: new tests for this ticket all pass, count stated
  CHECK: uv run pytest tests/unit/test_<module>.py -q 2>&1 | tail -1
  EVIDENCE: pending
```

## Manual gates and evidence

A manual gate's `EVIDENCE: pending` must be replaced **by hand** with actual proof:
a measurement, a quoted line of output, or a `file:line` citation. Prose like
"verified" or "looks correct" is not evidence, and a checked box above a `pending`
evidence line is treated as worse than an unchecked one.

## ABANDON — the honest exit

If a gate turns out to be impossible, do not delete it and do not silently narrow
scope. Add a line at column 0:

```
ABANDON: G3 no read-only way to prove this without a mode switch on a benchmarking host
```

The hook treats it as resolved and stops blocking; the report and the beads ticket
must both list it. A visible surrender with a reason is a clean handover — a quietly
dropped gate is the failure mode.

## Lifecycle

| Stage | Gate file action |
|-------|------------------|
| `/design-ticket` | ticket body gets a **Gates** section (AC restated as CHECK/EXPECT). No file on disk yet. |
| `/groom` | verify that section is *runnable*; dry-run the CHECK commands. No file on disk yet. |
| `/launch-team` | generated prompt instructs the TL to materialize `gates/<ticket-id>.md` per ticket **before** Phase 2 fan-out. |
| team run | devs work their own gate file; QA/WH re-run it; TL re-runs everything before `bd close`. |
| `/review` | findings become `gates/review-<target>.md`, one gate per CRITICAL/MAJOR. |
| close | `node .../gate-check.mjs` shows `ALL MET`, evidence is pasted into the bd close reason, then **archive**: `mkdir -p .gates-archive && mv gates/<id>.md .gates-archive/` (and delete `GATES.md`). |

Archival is what keeps trap 5 from firing. `.gates-archive/` is outside the hook's
scan path, so a finished ledger stays readable without blocking anything.

## Privacy

Gate files are gitignored (`/GATES.md`, `/gates/`, `/.gates-archive/`,
`/.unlazy-hook-state.json`) because **evidence lines are raw captured output** and
will contain absolute home paths, and this repo's `github` remote is public. Two
consequences:

- Never `git add -f` a gate file, and never paste a raw evidence line into a beads
  ticket or a docs page without sanitising `/home/<user>` → `~`.
- `scripts/check-pii.sh` cannot protect you here: it scans only the staged diff, and
  a gitignored file is never staged.

## Scope — when NOT to write gates

Conversational answers, one-line fixes, factual questions, reading code: no gate
file. Gates are for work that must be **done**, which in this repo means a beads
ticket. If no ticket exists, ask whether one should before opening a ledger.
