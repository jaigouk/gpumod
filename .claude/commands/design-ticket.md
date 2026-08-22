---
name: design-ticket
description: Design a new ticket with architecture verification — architect designs, tech-lead reviews, then creates beads issue
allowed-tools: Agent, Bash, Read, Grep, Glob
---

# /design-ticket <title-or-description>

Design a single ticket with built-in architecture verification. Uses a two-agent chain: architect designs the ticket from codebase analysis, tech-lead reviews it before creation.

## Why This Exists

Creating tickets from rough bullet points produces vague descriptions that fail during implementation. The /groom command catches this AFTER creation — but by then the ticket exists with wrong assumptions baked in. This command prevents bad tickets from being created in the first place.

The key insight: tickets that touch services, drivers, or MCP tools need to trace through existing code (callers, models, templates, DB) BEFORE writing the description.

## Usage

```
/design-ticket Add docker compose driver for multi-container services
/design-ticket MCP tool for GPU memory monitoring
```

Provide a short description of what the ticket should accomplish. The agent will figure out the scope, dependencies, and design from the codebase.

## Process

### Phase 1 — Architect Designs the Ticket

Launch a `developer` agent with this prompt:

> Design a detailed implementation ticket for: {user's description}
>
> Read and analyze:
>
> - `.claude/CLAUDE.md` — project conventions, architecture overview
> - `docs/architecture/index.md` — system design (arc42)
> - Existing code in the relevant area:
>   - `src/gpumod/models.py` — Pydantic models
>   - `src/gpumod/services/drivers/` — service drivers
>   - `src/gpumod/templates/` — Jinja2 systemd templates
>   - `src/gpumod/mcp_tools.py` — MCP tool definitions
>   - `src/gpumod/cli.py`, `src/gpumod/cli_*.py` — CLI commands
>   - `src/gpumod/db.py` — database layer
>   - `src/gpumod/config.py` — configuration
>
> Produce a ticket with these sections:
>
> - **Goal / Problem** — what this ticket accomplishes and why
> - **Background / Context** — with verified file:line references to existing code
> - **Design** — data models, method signatures, sequence flow
> - **SOLID Mapping** — which principles apply and how
> - **TDD Workflow** — RED/GREEN/REFACTOR with specific test names and file paths
> - **Steps** — ordered implementation steps
> - **Acceptance Criteria** — testable criteria
> - **Gates** — every acceptance criterion restated as a runnable gate in the exact
>   format of `.agents/gate-conventions.md`: a `- [ ] G<n>: <outcome>` line at column
>   0, an indented `CHECK:` shell command, an `EXPECT:` **only** where the exit code
>   lies, and an indented `EVIDENCE: pending`. This section is copied verbatim into
>   `gates/<ticket-id>.md` when the work starts, so it must run as written from the
>   repo root
> - **Edge Cases** — boundary conditions to handle
> - **Quality Gates** — the canonical QG1-QG4 block from
>   `.agents/gate-conventions.md`, plus QG5 (`gpumod template install-all --yes`) if
>   this ticket touches `src/gpumod/templates/` or preset schema expectations, plus
>   QG6 (`mkdocs build --strict`) if it touches `docs/**` or `mkdocs.yml`
> - **Risks / Dependencies** — what could go wrong, what this depends on
>
> Key requirements:
>
> - Every file:line claim must be verified by reading the actual file
> - Every method signature must match what's actually in the code
> - Name every dependency (no "TBD" or "to be determined")
> - Every acceptance criterion needs a matching gate with a runnable CHECK. If an
>   outcome cannot be proven by a command, either sharpen it until it can be, or
>   make it a manual gate and state what evidence would settle it
> - Do not invent EXPECT strings from memory. If you are not certain of a command's
>   success marker, omit EXPECT — the exit code then decides, which is both stricter
>   and honest. A non-decisive EXPECT (one that also appears on the failure path) is
>   worse than none
> - Gates name test files that do not exist yet — that is correct, they are the RED
>   phase. But the paths must match the TDD Workflow section exactly

### Phase 2 — Tech Lead Reviews the Design

Launch a `tech-lead` agent to review the architect's output:

> Review this ticket design for architecture and SOLID compliance:
>
> {paste architect output}
>
> Check against:
>
> 1. **Architecture alignment**: Does it fit the existing module structure?
> 2. **Dependency direction**: CLI → services → drivers (not the reverse)?
> 3. **SOLID violations**: Any god objects, leaky abstractions, or concrete dependencies?
> 4. **Pydantic models**: Are data boundaries validated properly?
> 5. **Template safety**: Jinja2 sandboxed, no user-controlled templates?
> 6. **Scope creep**: Does it try to do too much? Should it be split?
> 7. **Missing dependencies**: Are there tickets that should exist but don't?
> 8. **Gate runnability**: does every acceptance criterion have a gate? Are the CHECK
>    commands real — correct paths, correct test-file names, runnable from the repo
>    root? Is any EXPECT non-decisive (a string that also appears on failure)? Does
>    the ticket need QG5 (templates/presets) or QG6 (docs) and omit it?
>
> Output: APPROVED, APPROVED WITH FIXES (list fixes), or NEEDS REDESIGN (explain why)

### Phase 3 — Apply Fixes and Create

If tech-lead says APPROVED WITH FIXES:

- Apply the fixes to the ticket description
- Show the user the changes for approval

If tech-lead says NEEDS REDESIGN:

- Show the user the tech-lead's concerns
- Ask whether to redesign or proceed anyway

Once approved, **scrub PII first** (bd issues are committed to the PUBLIC repo —
`github.com/jaigouk/gpumod` — by the bd pre-commit hook). The ticket body, file
paths, and examples must use `~`/`$HOME`/generic placeholders — never real home
paths (`/home/<actual-user>/…`), usernames, real names, or machine brand/model.
Then create:

```bash
bd create --title="<title>" --type=task --priority=2 --description="<ticket body>"
bd dep add <new-id> <depends-on-id>  # for each dependency
```

### Phase 4 — Report

```
================================================================
TICKET DESIGN REPORT
================================================================

TITLE:           <ticket title>
BEADS ID:        <created id>

ARCHITECT:       developer agent
  Files read:    <N>
  Signatures verified: <N>
  Claims cited:  <N> (all with file:line)
  Gates written: <N> (<N> runnable, <N> manual) covering <N> AC items

TECH LEAD REVIEW:
  Architecture:        [PASS | FIX APPLIED]
  Dependency direction: [PASS | FIX APPLIED]
  SOLID:               [PASS | FIX APPLIED]
  Gate runnability:    [PASS | FIX APPLIED]
  Scope:               [OK | SPLIT RECOMMENDED]

VERDICT: CREATED / NEEDS USER INPUT
================================================================
```

## Rules

1. **One ticket at a time.** Design quality drops when batching.
2. **Architect reads code, tech-lead reviews design.** Don't mix roles.
3. **Every claim is cited.** No "verified" without file:line.
4. **User approves before creation.** Never auto-create tickets.
5. **No PII in the ticket.** bd issues are committed to the PUBLIC repo. Use
   `~`/`$HOME`/generic placeholders — never real home paths, usernames, real
   names, or machine brand/model. (Enforced by `scripts/check-pii.sh` at commit,
   but the agent must not author it in the first place.)
6. **Every AC gets a gate.** An acceptance criterion with no runnable CHECK and no
   stated manual evidence is a wish, not a criterion. See
   `.agents/gate-conventions.md` for the format, the seven measured traps, and the
   canonical quality-gate block.
7. **This command writes no gate file.** Gates live in the ticket body at design
   time; `gates/<ticket-id>.md` is materialized only when the work actually starts
   (by `/launch-team`'s prompt or by the dev claiming it). Creating one here would
   leave a stale ledger blocking every later turn in this repo — trap 5.
