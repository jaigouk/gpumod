#!/usr/bin/env bash
# PII / privacy gate for this PUBLIC repository (github.com/jaigouk/gpumod).
#
# Everything committed here is published to a public GitHub remote, so personal
# information (real home-dir paths, usernames, machine brand/model) must never
# enter a commit. This gate scans the STAGED diff and blocks the commit if it
# finds any. It is invoked from .beads/hooks/pre-commit (the active hook, since
# core.hooksPath=.beads/hooks) and from scripts/pre-commit-check.sh.
#
# Incident that motivated it (2026-06-26): /home/<user> paths + machine brand
# leaked into .beads/issues.jsonl and reached the public remote. See CLAUDE.md
# "Privacy & Open Source".
#
# Escape hatch (rare, genuine false positive): SKIP_PII=1 git commit ...
set -euo pipefail

RED='\033[0;31m'; GREEN='\033[0;32m'; YELLOW='\033[1;33m'; NC='\033[0m'

if [ "${SKIP_PII:-0}" = "1" ]; then
    echo -e "  PII scan... ${YELLOW}SKIPPED${NC} (SKIP_PII=1)"
    exit 0
fi

# Added lines in the staged diff only (ignore the +++ file header lines).
added="$(git diff --cached --no-color -U0 | grep -E '^\+' | grep -vE '^\+\+\+' || true)"
if [ -z "$added" ]; then
    exit 0
fi

hits=""

# (1) Generic: real home-directory paths. Allow documented generic placeholders
#     (/home/user, /home/operator, /home/<user>, $HOME, ~).
home_hits="$(printf '%s\n' "$added" \
    | grep -nE '/home/[a-z][a-z0-9_-]*' \
    | grep -vE '/home/(user|operator|youruser)([^a-z0-9_-]|$)' || true)"
[ -n "$home_hits" ] && hits="${hits}\n${RED}[home-path]${NC}\n${home_hits}"

# (2) Project-specific forbidden strings (exact usernames / hostnames / real
#     name) live in a GITIGNORED .pii-blocklist so the sensitive strings are NOT
#     themselves committed into this gate. One extended-regex per line; blank
#     lines and #-comments ignored. Matched case-INSENSITIVELY, so a capitalised
#     display name cannot slip past a lowercase entry (gpumod-eum7).
#
#     Scanned PER STAGED FILE so a path allowlist can exempt files: a
#     GITIGNORED .pii-allowlist (same one-ERE-per-line, comment/blank rules;
#     missing file = empty allowlist) matches against the staged PATH, and a
#     match excludes that file from the blocklist scan only — the home-path
#     rule above still applies to it.
# (3) Machine-local ssh topology: host aliases + private LAN addresses from
#     the LOCAL ssh config. A committed "ssh <alias>" (or a private IP)
#     reveals infra topology; 2026-12-21 exactly that reached a tracker
#     ticket unnoticed. Deriving the patterns from the config itself means a
#     newly added alias is covered without editing the blocklist. Wildcard
#     Host patterns ("Host *") are never aliases (they would match
#     everything). Public addresses are NOT machine-local secrets. Aliases
#     are used verbatim (no regex escaping) — shortcut: an alias containing
#     ERE metachars widens its match, fix if one ever appears. Covered forms:
#     ssh/scp with the alias immediately after the command; NOT covered:
#     "scp <file> <alias>:...", rsync-over-ssh, aliases inside compound
#     commands — widen the rule if one of those ever leaks.
patterns=""
[ -f .pii-blocklist ] && patterns="$(grep -vE '^[[:space:]]*(#|$)' .pii-blocklist || true)"
ssh_config="${PII_SSH_CONFIG:-$HOME/.ssh/config}"
if [ -r "$ssh_config" ]; then
    ssh_aliases="$(awk 'toupper($1)=="HOST"{for(i=2;i<=NF;i++) if($i !~ /[*!?]/) print $i}' "$ssh_config" | tr 'A-Z' 'a-z' | sort -u || true)"
    ssh_ips="$(awk 'toupper($1)=="HOSTNAME"{print $2}' "$ssh_config" \
        | grep -E '^(10\.|172\.(1[6-9]|2[0-9]|3[01])\.|192\.168\.)' \
        | sort -u || true)"
    # Empty source lines must NOT reach sed: an empty line would become a
    # match-everything pattern (measured: "Host *"-only config made the alias
    # rule match any "ssh <anything>").
    ssh_alias_patterns=""
    [ -n "$ssh_aliases" ] && ssh_alias_patterns="$(printf '%s\n' "$ssh_aliases" | sed -E 's/^/(ssh|scp)[[:space:]]+/; s/$/([^a-z0-9._-]|$)/')"
    ssh_ip_patterns=""
    [ -n "$ssh_ips" ] && ssh_ip_patterns="$(printf '%s\n' "$ssh_ips" | sed -E 's/\./\\./g; s/$/([^0-9.]|$)/')"
    patterns="$(printf '%s\n' "$patterns" "$ssh_alias_patterns" "$ssh_ip_patterns" \
        | grep -vE '^[[:space:]]*(#|$)' || true)"
fi

if [ -n "$patterns" ]; then
        allowlist=""
        [ -f .pii-allowlist ] && allowlist="$(grep -vE '^[[:space:]]*(#|$)' .pii-allowlist || true)"
        if [ -n "$allowlist" ]; then
            # an entry that matches arbitrary text would exempt everything — fatal
            while IFS= read -r entry; do
                if printf 'zzz' | grep -qE -- "${entry}"; then
                    echo "pii gate: .pii-allowlist entry over-matches (matches arbitrary text): ${entry}" >&2
                    exit 1
                fi
            done <<EOF
${allowlist}
EOF
        fi
        block_hits=""
        # -z + IFS= read -d '' : quoted/non-UTF8 filenames survive intact
        while IFS= read -r -d '' file || [ -n "$file" ]; do
            if [ -n "$allowlist" ] && printf '%s\n' "${file}" | grep -qEf <(printf '%s\n' "$allowlist"); then
                continue
            fi
            # :(literal) pathspec: glob metachars in filenames cannot widen the match
            file_added="$(git diff --cached --no-color -U0 -- ":(literal)${file}" | grep -E '^\+' | grep -vE '^\+\+\+' || true)"
            [ -z "$file_added" ] && continue
            file_hits="$(printf '%s\n' "$file_added" | grep -inEf <(printf '%s\n' "$patterns") || true)"
            if [ -n "$file_hits" ]; then
                block_hits="${block_hits}${file_hits}
"
            fi
        done < <(git diff --cached --name-only -z)
        [ -n "$block_hits" ] && hits="${hits}\n${RED}[blocklist]${NC}\n${block_hits}"

        # Whole-file scan of the staged .beads/issues.jsonl blob (blocklist,
        # home-path AND ssh-topology rules). It runs
        # OUTSIDE the per-file allowlist loop on purpose: the bd pre-commit
        # hook re-exports and stages issues.jsonl on every commit, so content
        # written to a bead between commits sits in OLD lines the staged-diff
        # scan never sees; a .pii-allowlist entry for this path must not
        # exempt it (2026-06-26 incident vector).
        if git diff --cached --name-only | grep -qx -- .beads/issues.jsonl; then
            staged_jsonl="$(git show :.beads/issues.jsonl 2>/dev/null || true)"
            if [ -n "$staged_jsonl" ]; then
                jsonl_home="$(printf '%s\n' "$staged_jsonl" \
                    | grep -nE '/home/[a-z][a-z0-9_-]*' \
                    | grep -vE '/home/(user|operator|youruser)([^a-z0-9_-]|$)' || true)"
                [ -n "$jsonl_home" ] && hits="${hits}\n${RED}[home-path issues.jsonl]${NC}\n${jsonl_home}"
                jsonl_block="$(printf '%s\n' "$staged_jsonl" \
                    | grep -inEf <(printf '%s\n' "$patterns") || true)"
                [ -n "$jsonl_block" ] && hits="${hits}\n${RED}[blocklist issues.jsonl]${NC}\n${jsonl_block}"
            fi
        fi
fi

if [ -n "$hits" ]; then
    echo -e "  PII scan... ${RED}FAILED${NC}"
    echo -e "Personal info found in staged changes (this is a PUBLIC repo):${hits}"
    echo ""
    echo "Scrub it: use ~, \$HOME, or generic placeholders (/home/<user>, the host)."
    echo "Genuine false positive? Re-run with: SKIP_PII=1 git commit ..."
    exit 1
fi

echo -e "  PII scan... ${GREEN}OK${NC}"
exit 0
