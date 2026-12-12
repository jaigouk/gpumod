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


def _run(repo: Path) -> subprocess.CompletedProcess[str]:
    env = {k: v for k, v in os.environ.items() if k != "SKIP_PII"}
    return subprocess.run(  # noqa: S603 -- the repo's own script, fixed argv
        ["bash", str(SCRIPT)],
        cwd=repo,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )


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
