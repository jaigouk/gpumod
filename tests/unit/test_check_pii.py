"""Tests for scripts/check-pii.sh, the PII gate for this public repository.

The script is driven against a throwaway git repo with a throwaway blocklist,
so no real forbidden string ever appears in this file. gpumod-eum7: the
blocklist match was case-sensitive, so a capitalised hit passed the gate.
"""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "check-pii.sh"

pytestmark = pytest.mark.skipif(
    shutil.which("git") is None or shutil.which("bash") is None,
    reason="needs git and bash",
)


def _git(repo: Path, *args: str) -> None:
    subprocess.run(  # noqa: S603 -- fixed git argv in a temp repo
        ["git", "-c", "commit.gpgsign=false", *args],
        cwd=repo,
        check=True,
        capture_output=True,
    )


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    _git(tmp_path, "init", "-q")
    (tmp_path / ".pii-blocklist").write_text("# test blocklist\nzzforbiddenzz\n")
    return tmp_path


def _stage(repo: Path, content: str) -> None:
    (repo / "data.txt").write_text(content)
    _git(repo, "add", "data.txt")


def _run(repo: Path, extra_env: dict[str, str] | None = None) -> subprocess.CompletedProcess[str]:
    env = {k: v for k, v in os.environ.items() if k != "SKIP_PII"}
    if extra_env:
        env.update(extra_env)
    return subprocess.run(  # noqa: S603 -- the repo's own script, fixed argv
        ["bash", str(SCRIPT)],
        cwd=repo,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )


def _stage_issues_jsonl(repo: Path, content: str) -> None:
    (repo / ".beads").mkdir(exist_ok=True)
    (repo / ".beads" / "issues.jsonl").write_text(content)
    _git(repo, "add", ".beads/issues.jsonl")


def _commit(repo: Path) -> None:
    _git(
        repo,
        "-c",
        "user.email=agent@example.com",
        "-c",
        "user.name=agent",
        "commit",
        "-qm",
        "test commit",
    )


class TestWholeFileIssuesJsonl:
    """The whole staged .beads/issues.jsonl must be scanned, not just added
    diff lines: the bd pre-commit hook re-exports and stages issues.jsonl on
    every commit, so content written to a bead between commits sits in OLD
    lines the staged-diff scan never sees (2026-06-26 incident vector)."""

    def test_whole_file_staged_issues_jsonl_blocklist_hit_fails(self, repo: Path) -> None:
        # bd re-export appends a clean line, so issues.jsonl IS in the staged
        # diff — but the added (-U0) lines are clean while the token lives in
        # an OLD line. Only the whole-file staged-blob scan can catch it.
        _stage_issues_jsonl(repo, '{"title": "zzforbiddenzz"}\n')
        _commit(repo)
        (repo / ".beads" / "issues.jsonl").write_text(
            '{"title": "zzforbiddenzz"}\n{"title": "clean new bead"}\n'
        )
        _git(repo, "add", ".beads/issues.jsonl")
        _stage(repo, "unrelated added line\n")
        result = _run(repo)
        assert result.returncode == 1, result.stdout
        assert "[blocklist issues.jsonl]" in result.stdout

    def test_whole_file_staged_issues_jsonl_home_path_fails(self, repo: Path) -> None:
        # String concat so this committed test file never matches the home-path
        # rule itself.
        home_path = "/home/" + "someone" + "/secrets"
        _stage_issues_jsonl(repo, '{"notes": "' + home_path + '"}\n')
        _commit(repo)
        (repo / ".beads" / "issues.jsonl").write_text(
            '{"notes": "' + home_path + '"}\n{"title": "clean new bead"}\n'
        )
        _git(repo, "add", ".beads/issues.jsonl")
        _stage(repo, "unrelated added line\n")
        result = _run(repo)
        assert result.returncode == 1, result.stdout
        assert "[home-path issues.jsonl]" in result.stdout

    def test_dirty_worktree_issues_jsonl_ignored(self, repo: Path) -> None:
        _stage_issues_jsonl(repo, '{"title": "clean"}\n')
        (repo / ".beads" / "issues.jsonl").write_text(
            '{"title": "dirty", "who": "zzforbiddenzz"}\n'
        )
        _stage(repo, "unrelated added line\n")
        result = _run(repo)
        assert result.returncode == 0, result.stdout

    def test_clean_staged_issues_jsonl_passes(self, repo: Path) -> None:
        _stage_issues_jsonl(repo, '{"title": "clean"}\n')
        _stage(repo, "unrelated added line\n")
        result = _run(repo)
        assert result.returncode == 0, result.stdout

    def test_allowlist_does_not_exempt_issues_jsonl(self, repo: Path) -> None:
        (repo / ".pii-allowlist").write_text(
            "# test allowlist\n" + r"\.beads/issues\.jsonl" + "\n"
        )
        _stage_issues_jsonl(repo, '{"title": "zzforbiddenzz"}\n')
        _commit(repo)
        (repo / ".beads" / "issues.jsonl").write_text(
            '{"title": "zzforbiddenzz"}\n{"title": "clean new bead"}\n'
        )
        _git(repo, "add", ".beads/issues.jsonl")
        _stage(repo, "unrelated added line\n")
        result = _run(repo)
        assert result.returncode == 1, result.stdout
        assert "[blocklist issues.jsonl]" in result.stdout


class TestSshTopologyRule:
    """ssh host aliases and private LAN IPs from the machine-local ssh
    config must never reach a commit: a committed "ssh <alias>" reveals
    infra topology (2026-12-21: exactly that reached a tracker ticket
    unnoticed). The gate derives the patterns from the ssh config itself
    (PII_SSH_CONFIG overrides it for tests), so a newly added alias is
    covered without editing the blocklist. Public addresses are NOT
    machine-local secrets and are not blocked."""

    # Fixture alias/IP built by concat so the COMMITTED test file never
    # matches the very rules it tests (house pattern from the home-path
    # tests). _ALIAS is fictional; _IP/_IP2 are reserved for docs (RFC 1918).
    _ALIAS = "gp" + "ua"
    _IP = "10.77." + "0.7"
    _IP2 = "10.77." + "0.9"
    CONFIG = f"Host {_ALIAS}\n  HostName {_IP}\nHost *\n  User agent\n"

    def _config(self, repo: Path, text: str) -> dict[str, str]:
        cfg = repo / "test_ssh_config"
        cfg.write_text(text)
        return {"PII_SSH_CONFIG": str(cfg)}

    def test_ssh_alias_hit_fails(self, repo: Path) -> None:
        env = self._config(repo, self.CONFIG)
        _stage(repo, f"reach it via `ssh {self._ALIAS}` and check\n")
        result = _run(repo, env)
        assert result.returncode == 1, result.stdout
        assert "[blocklist]" in result.stdout

    def test_scp_alias_hit_fails(self, repo: Path) -> None:
        # destination-first scp form; alias-after-file ("scp out gpua:...")
        # is NOT covered — same class as rsync-over-ssh, see the gate comment.
        env = self._config(repo, self.CONFIG)
        _stage(repo, f"pull logs: scp {self._ALIAS}:/var/log/app.log .\n")
        result = _run(repo, env)
        assert result.returncode == 1, result.stdout

    def test_private_ip_hit_fails(self, repo: Path) -> None:
        env = self._config(repo, self.CONFIG)
        _stage(repo, '{"gateway": "' + self._IP + '"}\n')
        result = _run(repo, env)
        assert result.returncode == 1, result.stdout

    def test_public_ip_ignored(self, repo: Path) -> None:
        # TEST-NET-3: a public address is not a machine-local secret.
        env = self._config(repo, "Host pub\n  HostName 203.0.113." + "5\n")
        _stage(repo, '{"endpoint": "203.0.113.5"}\n')
        result = _run(repo, env)
        assert result.returncode == 0, result.stdout

    def test_wildcard_host_never_an_alias(self, repo: Path) -> None:
        # "Host *" as an alias would build a match-everything pattern.
        env = self._config(repo, f"Host *\n  HostName {self._IP2}\n")
        _stage(repo, 'use "ssh *" carefully\n')
        result = _run(repo, env)
        assert result.returncode == 0, result.stdout

    def test_alias_boundary_no_false_positive(self, repo: Path) -> None:
        # "gpua2" is a different host, not the "gpua" alias.
        env = self._config(repo, self.CONFIG)
        _stage(repo, f"ssh {self._ALIAS}2 --flag\n")
        result = _run(repo, env)
        assert result.returncode == 0, result.stdout

    def test_no_ssh_config_still_passes_clean(self, repo: Path) -> None:
        # No config (e.g. CI): the rule must simply not fire, not crash.
        _stage(repo, "clean change\n")
        result = _run(repo, {"PII_SSH_CONFIG": "/nonexistent/pii-test/config"})
        assert result.returncode == 0, result.stdout

    def test_alias_in_old_issues_jsonl_line_fails(self, repo: Path) -> None:
        # The incident shape: the alias was written to a bead between
        # commits, so it sits in an OLD line of the re-staged export; only
        # the whole-file staged-blob scan can catch it.
        env = self._config(repo, self.CONFIG)
        _stage_issues_jsonl(repo, '{"title": "clean"}\n')
        _commit(repo)
        (repo / ".beads" / "issues.jsonl").write_text(
            '{"title": "clean"}\n{"body": "reach via ssh ' + self._ALIAS + '"}\n'
        )
        _git(repo, "add", ".beads/issues.jsonl")
        _stage(repo, "unrelated added line\n")
        result = _run(repo, env)
        assert result.returncode == 1, result.stdout
        assert "[blocklist issues.jsonl]" in result.stdout


class TestBlocklistCase:
    def test_lowercase_hit_is_caught(self, repo: Path) -> None:
        _stage(repo, '{"created_by": "zzforbiddenzz"}\n')
        result = _run(repo)
        assert result.returncode == 1
        assert "[blocklist]" in result.stdout

    @pytest.mark.parametrize("variant", ["Zzforbiddenzz Doe", "ZZFORBIDDENZZ", "zzForbiddenZZ"])
    def test_capitalised_hit_is_caught(self, repo: Path, variant: str) -> None:
        _stage(repo, f'{{"created_by": "{variant}"}}\n')
        result = _run(repo)
        assert result.returncode == 1, result.stdout
        assert "[blocklist]" in result.stdout

    def test_clean_change_passes(self, repo: Path) -> None:
        _stage(repo, '{"created_by": "someone else"}\n')
        result = _run(repo)
        assert result.returncode == 0, result.stdout
