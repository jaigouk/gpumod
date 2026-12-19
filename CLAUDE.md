# Agent Instructions

This project uses **bd** (beads) for issue tracking. Run `bd onboard` to get started.

<!-- BEGIN BEADS INTEGRATION v:1 profile:minimal hash:970c3bf2 -->
## Beads Issue Tracker

This project uses **bd (beads)** for issue tracking. Run `bd prime` to see full workflow context and commands.

### Quick Reference

```bash
bd ready              # Find available work
bd show <id>          # View issue details
bd update <id> --claim  # Claim work
bd close <id>         # Complete work
```

### Rules

- Use `bd` for ALL task tracking — do NOT use TodoWrite, TaskCreate, or markdown TODO lists
- Run `bd prime` for detailed command reference and session close protocol
- Use `bd remember` for persistent knowledge — do NOT use MEMORY.md files

**Architecture in one line:** issues live in a local Dolt DB; sync uses `refs/dolt/data` on your git remote; `.beads/issues.jsonl` is a passive export. See https://github.com/gastownhall/beads/blob/main/docs/SYNC_CONCEPTS.md for details and anti-patterns.

## Agent Context Profiles

The managed Beads block is task-tracking guidance, not permission to override repository, user, or orchestrator instructions.

- **Conservative (default)**: Use `bd` for task tracking. Do not run git commits, git pushes, or Dolt remote sync unless explicitly asked. At handoff, report changed files, validation, and suggested next commands.
- **Minimal**: Keep tool instruction files as pointers to `bd prime`; use the same conservative git policy unless active instructions say otherwise.
- **Team-maintainer**: Only when the repository explicitly opts in, agents may close beads, run quality gates, commit, and push as part of session close. A current "do not commit" or "do not push" instruction still wins.

## Session Completion

This protocol applies when ending a Beads implementation workflow. It is subordinate to explicit user, repository, and orchestrator instructions.

1. **File issues for remaining work** - Create beads for anything that needs follow-up
2. **Run quality gates** (if code changed) - Tests, linters, builds
3. **Update issue status** - Close finished work, update in-progress items
4. **Handle git/sync by active profile**:
   ```bash
   # Conservative/minimal/default: report status and proposed commands; wait for approval.
   git status

   # Team-maintainer opt-in only, unless current instructions forbid it:
   git pull --rebase
   bd dolt push
   git push
   git status
   ```
5. **Hand off** - Summarize changes, validation, issue status, and any blocked sync/commit/push step

**Critical rules:**
- Explicit user or orchestrator instructions override this Beads block.
- Do not commit or push without clear authority from the active profile or the current user request.
- If a required sync or push is blocked, stop and report the exact command and error.
<!-- END BEADS INTEGRATION -->
## Non-Interactive Shell Commands

**ALWAYS use non-interactive flags** with file operations to avoid hanging on confirmation prompts.

Shell commands like `cp`, `mv`, and `rm` may be aliased to include `-i` (interactive) mode on some systems, causing the agent to hang indefinitely waiting for y/n input.

**Use these forms instead:**
```bash
# Force overwrite without prompting
cp -f source dest           # NOT: cp source dest
mv -f source dest           # NOT: mv source dest
rm -f file                  # NOT: rm file

# For recursive operations
rm -rf directory            # NOT: rm -r directory
cp -rf source dest          # NOT: cp -r source dest
```

**Other commands that may prompt:**
- `scp` - use `-o BatchMode=yes` for non-interactive
- `ssh` - use `-o BatchMode=yes` to fail instead of prompting
- `apt-get` - use `-y` flag
- `brew` - use `HOMEBREW_NO_AUTO_UPDATE=1` env var

## GPU Work & Benchmarks (eGPU host)

The host runs one discrete GPU behind an external link that is **pinned to PCIe Gen1** —
read the cluster-setup repo's eGPU guide before any GPU work. The rules that have already been paid for:

- **One owner at a time.** Never start a llama-server, benchmark arm or other GPU client
  while another holds the card. Benchmark harnesses take exclusivity themselves (mode
  blank + prod-service block + contamination watchdog + restore of the pre-run state) —
  reuse that pattern, do not improvise one.
- **Integrity before load.** Run the link integrity byte-compare
  (`/usr/local/sbin/egpu-link-integrity.sh 32 10`; PASS = 0 bad bytes) before any GPU
  work in a session. If `/run/egpu-link-unsafe` exists, STOP and escalate — never delete
  or bypass the marker (known boot-race case: beads `gpumod-phxs`).
- **Verdicts are pre-registered.** A benchmark report's ADOPT/KEEP rule + thresholds go
  into the report dir and get committed BEFORE the first artifact (commit order
  provable). The rule is then applied mechanically — no threshold changes after numbers
  are seen. Every benchmark report carries comparison charts generated from the
  committed result JSONs (all arms side by side, baseline included).
- **Kernel module state:** the adopted kernel module is `nvidia_rs` (nvdriver), with
  stock `nvidia.ko` blacklisted and stubbed. Rollback/flip procedures:
  `docs/research/20261211_nvdriver_egpu_host_recovery_runbook.md`. Bench baselines live under
  `docs/benchmarks/<date>_<slug>/` — committed result dirs are read-only evidence, never
  edited.
- **Machine-specific operational detail** (sudo steps, service ports, window prep,
  snapshot paths) lives in machine-local `.notes/<date>/*.md` files — keep it out of
  committed files; this repo and the tracker are PUBLIC (PII gate enforces).

## Detailed Project Guidance

The detailed AI-agent guidance lives in [`.claude/CLAUDE.md`](.claude/CLAUDE.md).
Read that first — it contains the full architecture, conventions, testing
matrix, long-benchmark protocol, and stability rules.

## How Work Gets Done (gated workflow)

Work moves through four stages, each backed by a beads ticket:
**design-ticket -> groom -> launch-team -> review** (+ resolve). Invocation differs by
harness -- a slash command in some, a named prompt or skill in others -- so the stages
are named, not typed.

A ticket's acceptance criteria are written as **runnable gates**. Done means the
ledger is full, with evidence, not that the work feels finished. Enforcement is
layered, and only the outer layer is harness-specific: where the harness supports an
end-of-turn hook, it refuses to finish while a ledger holds an unchecked box or
`EVIDENCE: pending`; underneath that, always, the reviewer re-executes the worker's
own checks rather than reading its report.

- **The map, harness-neutral** -- [`docs/workflow.md`](docs/workflow.md): the
  pipeline, the gate ladder, the roles, the ledger, the follow-up classes, where each
  authority lives, and the known ceilings. A map with links out; when it disagrees
  with an authority, the authority wins.
- **The machine-readable contract** -- [`.agents/gate-conventions.md`](.agents/gate-conventions.md):
  exact parsing rules, the measured authoring traps, the canonical `QG1`-`QG6` block,
  and the ledger lifecycle. Tracked and harness-neutral, so every agent and every
  clone gets it. **Read this before writing or flipping a gate.** It is authoritative
  where it and the docs disagree.
- **Command definitions** -- under whichever agent harness you run (`.claude/commands/`
  here); gitignored, so they are not in the search index and not reviewable in a diff.
- **Searchable** -- indexed locally under `qmd://gpumod/docs/workflow.md`;
  `qmd query "<question>"` finds it. The index is machine-local, so re-run
  `qmd update && qmd embed` after any change under `docs/`.

Two rules that catch most mistakes: never flip a checkbox by hand (the checker does
it, and writes the evidence), and archive the ledger to `.gates-archive/` on close --
a leftover gate file blocks every later turn in the same directory.

## Build & Test

```bash
uv sync                                 # install dependencies
uv run pytest tests/unit/ -q            # unit tests (must pass before close)
uv run ruff check src/ tests/           # lint
uv run ruff format --check src/ tests/  # format check
uv run mypy src/ --strict               # type check
```

The pre-commit hook at [scripts/pre-commit-check.sh](scripts/pre-commit-check.sh)
runs all four gates automatically.

## Architecture Overview

- **CLI** (Typer) → [src/gpumod/cli.py](src/gpumod/cli.py)
- **MCP server** (FastMCP) → `python -m gpumod.mcp_main`
- **Service drivers** → [src/gpumod/services/drivers/](src/gpumod/services/drivers/) (vllm, llamacpp, fastapi, docker)
- **Systemd templates** → [src/gpumod/templates/systemd/*.j2](src/gpumod/templates/systemd/) (sandboxed Jinja2)
- **Presets** → [presets/](presets/) (YAML service definitions)
- **Modes** → [modes/](modes/) (YAML service bundles)
- **DB** → aiosqlite via [src/gpumod/db.py](src/gpumod/db.py)
- **Preflight** → [src/gpumod/preflight/](src/gpumod/preflight/) (RAM/VRAM/model-file checks; runs from `ExecStartPre`)
- **Doctor** → [src/gpumod/cli_doctor.py](src/gpumod/cli_doctor.py) (`sysctl`, `oom-protection`, `venv` subcommands)
- **Host-protection drop-ins** → [scripts/oom-protection/](scripts/oom-protection/), [scripts/install-gpumod-sysctl.sh](scripts/install-gpumod-sysctl.sh)

See [docs/architecture/index.md](docs/architecture/index.md) for the full
system design (arc42 format).

## Fleet / Hosts

Two hosts; keep them separate — they share a failure vocabulary but not hardware.
Named by role (this is a public repo; no machine brand/model or hostnames here —
specific identifiers live in the gitignored `.notes/hardware.md`).

- **The benchmark host** — now an **RTX 4060**. Historical 4090-era numbers in
  older benchmark READMEs (e.g. the ~140 t/s / 99.3 coding crown) do **not** hold
  on the 4060; treat them as point-in-time.
- **The eGPU host** — **RTX 4090 (24 GB)** over OCuLink, **pinned to PCIe Gen1**
  (above Gen1 the link silently corrupts DMA; a boot service caps it and an
  integrity check gates GPU work — see the cluster-setup repo's eGPU guide).
  **~28.6 GB usable RAM, not 32 GB**: this host also serves embedding + reranking
  on its iGPU via Vulkan, and that GTT is carved from the same DDR5. The LLM RAM
  budget shares with those sidecars — see
  [docs/research/20260525_oom_protection_findings/FINDINGS.md](docs/research/20260525_oom_protection_findings/FINDINGS.md)
  (2026-07-28 addendum) for the CPU/GPU-split MoE RAM class and the per-preset
  `mmap_overhead_factor` override.

## Conventions & Patterns

- **TDD mandatory** — write the failing test first; no production code
  without a failing test.
- **SOLID** for module design — Single Responsibility, Open/Closed, etc.
- **Beads** (`bd`) for ALL task tracking — never TodoWrite, never markdown
  TODO lists.
- **Privacy** — the remote is a **PUBLIC** GitHub repo; everything committed is
  published. No home directory paths, usernames, real names, or machine
  brand/model in committed files (including `.beads/issues.jsonl`, which the bd
  hook commits). A PII gate ([scripts/check-pii.sh](scripts/check-pii.sh), wired
  into `.beads/hooks/pre-commit`) **blocks** commits containing PII; exact
  forbidden strings live in the gitignored `.pii-blocklist`. See
  [.claude/CLAUDE.md](.claude/CLAUDE.md) Privacy section.
- **Quality gates** — all four (lint, format, types, tests) must pass
  before any ticket closes.
- **Long benchmarks** — always run inside `tmux` with a separate monitor
  session (see [.claude/CLAUDE.md](.claude/CLAUDE.md) "Running Long
  Benchmarks").
- **Template-touching tickets** — always run `uv run gpumod template
  install-all --yes` as part of acceptance. The test suite covers the
  template engine but not the full preset matrix; running install-all
  surfaces latent preset bugs that pytest misses.

For everything else (commit messages, file ownership rules, MCP tool
patterns, etc.) refer to [`.claude/CLAUDE.md`](.claude/CLAUDE.md).


<!-- BEGIN BEADS CODEX SETUP: generated by bd setup codex -->
## Beads Issue Tracker

Use Beads (`bd`) for durable task tracking in repositories that include it. Use the `beads` skill at `.agents/skills/beads/SKILL.md` (project install) or `~/.agents/skills/beads/SKILL.md` (global install) for Beads workflow guidance, then use the `bd` CLI for issue operations.

### Quick Reference

```bash
bd ready                # Find available work
bd show <id>            # View issue details
bd update <id> --claim  # Claim work
bd close <id>           # Complete work
bd prime                # Refresh Beads context
```

### Rules

- Use `bd` for all task tracking; do not create markdown TODO lists.
- Run `bd prime` when Beads context is missing or stale. Codex 0.129.0+ can load Beads context automatically through native hooks; use `/hooks` to inspect or toggle them.
- Keep persistent project memory in Beads via `bd remember`; do not create ad hoc memory files.

**Architecture in one line:** issues live in a local Dolt DB; sync uses `refs/dolt/data` on your git remote; `.beads/issues.jsonl` is a passive export. See https://github.com/gastownhall/beads/blob/main/docs/SYNC_CONCEPTS.md for details and anti-patterns.
<!-- END BEADS CODEX SETUP -->