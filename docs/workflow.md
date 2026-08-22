---
type: guide
title: "Work lifecycle"
description: How a change gets from an idea to a closed ticket — the command pipeline, the gate ladder that holds it, and the ledger that decides when work is done.
tags: [workflow, gates, beads, agents]
timestamp: 2026-08-22T07:07:06Z
---

# Work lifecycle

How a change gets from an idea to a closed ticket in this project: the command
pipeline, the gates that hold it, and the ledger that decides when work is done.

**This doc exists because the pipeline itself is not retrievable.** The commands that
run it live in whichever coding agent you use — under that agent's own config tree,
which is gitignored here — so they are absent from the `docs/` tree, from the search
index, and from code review. Everything below is a map with links out; the
authorities are listed in § 6 and this doc never restates them.

Nothing here is specific to one agent. Where a mechanism has a harness-specific
binding, the binding is named as such and the harness-independent layer is named
next to it.

---

## 1. The pipeline

Four stages, in order. Each has an entry condition that is checked, not assumed.
Invocation differs by harness — a slash command in some, a named prompt or skill in
others — so the stages are named, not typed.

| Stage | Command | Entry condition | Produces |
|---|---|---|---|
| Design | `design-ticket` | the architecture doc is in context; `doc-health` too when `docs/` is in play | one work item, architecture-reviewed, gated before `bd create` |
| Groom | `groom` | the ticket exists and carries acceptance criteria | a verdict — READY · NEEDS UPDATE · NEEDS SPLIT — plus an implementation simulation citing real symbols |
| Ship | `launch-team` | every ticket in the wave is READY and their files are disjoint | one worker per ticket, an independent review pass, a close |
| Review | `review` | a diff exists | findings by severity, and a verdict — APPROVE · REQUEST CHANGES · DISCUSS — then a gated resolve loop |

Two properties of the sequence matter more than the stages:

- **Grooming is where decisions get made, not relayed.** READY means a worker can
  finish with zero input from anyone: no open decision, no branch to pick, no
  question for the operator. A ticket that needs an answer mid-work is an
  under-groomed ticket, and the un-picked branch becomes the next follow-up.
- **The doer never closes.** Worker, reviewer and closer are three roles (§ 3), and
  a worker's own green is the weakest layer in the stack (§ 4).

Design and groom are read-only passes and write no ledger. Ship and review do (§ 4).

---

## 2. The gate ladder

The organising idea, learned the expensive way: **a guard that no command can falsify
degrades into decoration.** Enforcement therefore descends from prose to exit codes,
and each rung catches what the one above it misses.

| Gate | Run at | Non-zero exit means |
|---|---|---|
| [`scripts/check-pii.sh`](https://github.com/jaigouk/gpumod/blob/main/scripts/check-pii.sh) | every commit | personal or host-identifying data is in the staged diff. This is a public repo and a force-push does not un-publish, so the gate runs *before* the commit, never after |
| [`scripts/check-docs.sh`](https://github.com/jaigouk/gpumod/blob/main/scripts/check-docs.sh) | a commit staging anything under `docs/` or `mkdocs.yml` | `mkdocs build --strict` found a broken link or nav problem. Warnings are fatal, matching CI |
| `ruff check` → `ruff format --check` → `mypy --strict` → `pytest tests/unit` | every commit, in that order | as named. See [Contributing](contributing.md) for the invocations |
| `gpumod template install-all --yes` | any change under the systemd template tree, or to preset schema expectations | a preset fails to render. **Not automated** — the test suite covers the template engine, not the full preset matrix, and a change once passed every automated gate then failed on the first preset missing a newly-required variable |
| the gates ledger (§ 4) | throughout a wave | a ticket's acceptance criteria are not all met with evidence |
| CI | every push | the merge gate |

Derivation for the chain above: the repo sets `core.hooksPath`, so `.git/hooks/*` is
bypassed and the active hook is the one in that directory — it delegates to
[`scripts/pre-commit-check.sh`](https://github.com/jaigouk/gpumod/blob/main/scripts/pre-commit-check.sh),
which runs PII → docs → lint → format → types → tests. Re-derive with
`git config core.hooksPath` rather than trusting this sentence. Each rung has a named
bypass variable; using one is a decision to justify in the commit, not a habit.

Two rules about gates themselves, both paid for:

1. **Prove a gate can fail before citing it.** A guard that passes while asserting
   something false is worse than no guard, because it gets quoted as evidence. The
   worked example is a ledger check written against a formatter's output string:
   the string it matched also appears on the formatter's *failure* path, so the gate
   went green on a failing command and its own recorded evidence said so. Mutate the
   thing under test and watch the gate fail, and have someone other than the gate's
   author do it.
2. **Cover both legs of a two-legged gate.** The privacy gate is this project's
   worked example: it scans the staged diff only, so it is structurally blind both to
   data already committed but unpushed, and to files that are never staged at all.
   One leg being green says nothing about the other.

---

## 3. Roles in a wave

| Role | Owns | Must not |
|---|---|---|
| **Tech lead** (mandatory, named — never "the session") | the architecture contract: the core-doc read cited by path, the file-ownership map, the design-review pass, the ledger | implement a ticket · close on its own review |
| Worker (one per ticket) | RED → GREEN → REFACTOR on its owned files only; gate output as evidence | review its own work · touch another worker's files |
| Reviewer (≠ the worker) | verifying each diff against the ticket's goal, and **re-executing** the worker's own checks | be the agent that wrote the diff |
| Security reviewer | attack surface, secrets, unsafe subprocess and path handling, sandbox integrity | be folded into the general review pass |
| Acceptance / close | `bd close`, the follow-up ledger (§ 5), the epic cascade | close on a report instead of re-deriving from the ledger |

The tech-lead row is mandatory because it is the only role that reads the prose
*about* the code. Every other role reads code: the worker its files, the reviewer the
diff, the closer the acceptance criteria. An operational contract that lives only in
the architecture doc — service ordering, VRAM budget, host-stability rules — is
invisible to all of them, and an unassigned responsibility is an unmet one.

Role definitions are prompt files in the harness's own config tree, so they are
per-harness and mostly untracked; the *roles* are not. Re-derive the count with
`ls -1 <harness-config>/agents/*.md | wc -l`.

---

## 4. The ledger — acceptance criteria become a runnable file

A ticket's acceptance criteria are already required to be a command or a symbol
reference. At ship time they are transcribed into one gates file per ticket, plus one
for the wave's integration gates. **The ticket stays the ledger; the file is its
runnable projection for the wave's lifetime** — nothing enters it that is not already
an acceptance criterion or a quality gate on that ticket.

| Moment | What happens |
|---|---|
| launch | each criterion becomes a checkbox with a `CHECK:` command and, where the exit code is not already decisive, an `EXPECT:` string |
| during | a checker runs the commands and flips boxes, recording the deciding output as evidence. Boxes are never flipped by hand |
| before close | the ledger reads all-met, or names each surrender explicitly with an `ABANDON: <gate> <reason>` line |
| at close | the ledger is archived out of the checker's scan path, and its count and deciding evidence go into the `bd close` reason |

Four properties worth stating, because each has already been the failure:

- **A checked box whose evidence still reads `pending` is unmet.** A checkbox is a
  claim; evidence is the proof.
- **A deferred criterion must be surrendered visibly.** A manual smoke test or an
  operator-only probe is a legitimate reason not to gate something — as an `ABANDON:`
  line with a reason, never as a quietly dropped checkbox. Silent scope-narrowing is
  the defect; visible surrender is not.
- **Every number in a closing report is re-measured at report time.** Reports whose
  substance is right and whose numbers are recalled are the most reproducible failure
  mode in agent work; if a number is worth reporting it was worth a gate that
  measured it.
- **A worker's own green is the weakest layer.** Verification is layered: the worker
  runs its own checks (catches honest incompleteness), the reviewer **re-executes
  them** (catches self-deception and environment differences), and only then does the
  closer read the ledger. Self-certification is what the third role exists to make
  worthless — so a reviewer who reads a report instead of re-running a check has
  skipped their layer.

Some harnesses can enforce this mechanically, refusing to end a turn while a ledger
is unmet. That is a **local install and a per-harness binding**, so it holds on one
machine and not by construction. The layer that always holds is the parent re-run
above. The format, its measured authoring traps and the hazard of leaving a ledger
behind are in
[`.agents/gate-conventions.md`](https://github.com/jaigouk/gpumod/blob/main/.agents/gate-conventions.md)
— tracked and harness-neutral, so it travels with the repo. The *checker* it names is
a local install and does not.

---

## 5. Every follow-up carries a class

A ticket created during or after a wave is **evidence about that wave**. It gets
exactly one class, decided by a check rather than a feeling:

| Class | Check | Verdict on the wave |
|---|---|---|
| **P** — Prerequisite | grep the **pre-wave snapshot** — `git show <base-sha>:.beads/issues.jsonl` — plus the prior handoff | defect: name the grooming phase that should have caught it |
| **D** — Depth | is the symbol in the wave's declared file ownership, or named in the ticket body? | defect: the groom read it without judging it |
| **E** — Emergent | name the command the wave had to *run* to learn it. No command ⇒ not E | healthy — the wave's most valuable non-code output |

Two bindings that make the classes bite:

- **The oracle is the snapshot, never `bd show`.** A wave edits its own tickets, so
  grepping them afterwards finds text the wave itself wrote. The exported issue file
  is committed here, so the snapshot is always available at the wave's base commit.
- **Report by class, never by total.** "Three follow-ups filed" is the phrasing that
  hides a defect; `P=1 D=1 E=1` is the phrasing that exposes it. Two P or two D in a
  row on one epic means the grooming needs the fix, not the backlog.

And the bound on scope discipline: a finding inside a file the wave already owns,
fixable within its own quality gates, is **fixed in the wave, not filed**. The rule
against bundling unrelated *refactors* never licensed deferring a *defect*.

---

## 6. Where each authority lives

This doc is a map. When it disagrees with one of these, the authority wins and this
doc is the defect.

| Subject | Authority |
|---|---|
| the standing rules, conventions, fleet and host constraints | [`AGENTS.md`](https://github.com/jaigouk/gpumod/blob/main/AGENTS.md) and its per-harness siblings |
| system design, module boundaries, dependency direction | [Architecture](architecture/index.md) |
| host stability, the freeze class, the defense stack | [Host stability and doctor](user-guide/host-stability.md) · [OOM protection findings](research/20260525_oom_protection_findings/FINDINGS.md) |
| what a service definition may contain | the preset reference (internal docs tree) and [`presets/`](https://github.com/jaigouk/gpumod/tree/main/presets) |
| benchmark protocol and the isolation rules | [Benchmarks methodology](benchmarks/README.md) |
| the gates-ledger format, its traps and lifecycle | [`.agents/gate-conventions.md`](https://github.com/jaigouk/gpumod/blob/main/.agents/gate-conventions.md) |
| the command and role text itself | the harness's own config tree — gitignored here, so not in the search index and not reviewable in a diff |

---

## 7. Known ceilings

Stated so they can be checked rather than discovered:

- **The harness config tree is untracked.** Command and role definitions live under
  the agent's own directory, which is gitignored in this repo with only a few files
  force-tracked. They can therefore drift from this doc silently, and a harness
  re-install can overwrite them. Re-derive what exists —
  `ls -1 <harness-config>/commands/*.md` — and check which of those are actually
  tracked with `git ls-files <harness-config>`; the difference is your exposure.
- **The pipeline is portable, its bindings are not.** The stage names, the gate
  ladder, the roles and the ledger are all plain files and shell commands, so they
  transfer to any harness that can read markdown and run a shell. What does not
  transfer is the invocation syntax, the sub-agent mechanism used by the ship stage,
  and any end-of-turn enforcement hook.
- **The search index is machine-local.** This doc is readable anywhere and
  *retrievable* only where the local index is registered. After any change under
  `docs/`, re-index and re-embed — update first, or new and deleted files are missed.
- **The strict docs build is currently red**, on pre-existing broken links unrelated
  to any one change, which makes the docs gate block every `docs/` commit and trains
  the bypass habit it exists to prevent. Tracked as a P1 bug; check the issue tracker
  before concluding your own change caused it.
