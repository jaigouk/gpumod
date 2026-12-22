"""Tests for model download functionality (gpumod-lch).

Tests cover:
- ModelFileCheck preflight detection
- DownloadInfo construction and formatting
- DiskSpaceChecker validation
- ModelDownloader orchestration with user confirmation
"""

from __future__ import annotations

import struct
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from gpumod.preflight.gguf_shards import draft_model_paths
from gpumod.preflight.model_file import (
    DiskSpaceChecker,
    DownloadAbortedError,
    DownloadInfo,
    InsufficientDiskSpaceError,
    ModelDownloader,
    ModelFileCheck,
)

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def tmp_models_dir(tmp_path: Path) -> Path:
    """Create a temporary models directory."""
    models_dir = tmp_path / "models"
    models_dir.mkdir()
    return models_dir


@pytest.fixture
def mock_service(tmp_models_dir: Path) -> MagicMock:
    """Create a mock service with llama.cpp configuration."""
    service = MagicMock()
    service.id = "test-llama"
    service.driver_type = "llamacpp"
    service.model_id = "unsloth/Qwen3-Coder-Next-GGUF"
    service.extra_config = {
        "unit_vars": {
            "models_dir": str(tmp_models_dir),
            "model_file": "Qwen3-Coder-Next-UD-Q4_K_M.gguf",
        }
    }
    return service


@pytest.fixture
def mock_service_no_model_id() -> MagicMock:
    """Create a mock service without model_id (skip check)."""
    service = MagicMock()
    service.id = "test-fastapi"
    service.driver_type = "fastapi"
    service.model_id = None
    service.extra_config = {}
    return service


@pytest.fixture
def download_info(tmp_models_dir: Path) -> DownloadInfo:
    """Create a sample DownloadInfo with small size for test file creation."""
    return DownloadInfo(
        local_path=tmp_models_dir / "model.gguf",
        repo_id="unsloth/Qwen3-Coder-Next-GGUF",
        filename="Qwen3-Coder-Next-UD-Q4_K_M.gguf",
        file_size_bytes=1000,  # Small size for tests that create real files
    )


# ---------------------------------------------------------------------------
# ModelFileCheck Tests
# ---------------------------------------------------------------------------


class TestModelFileCheck:
    """Tests for ModelFileCheck preflight validation."""

    async def test_check_passes_when_file_exists(
        self, mock_service: MagicMock, tmp_models_dir: Path
    ) -> None:
        """Check passes when the model file exists."""
        # Create the model file
        model_file = tmp_models_dir / "Qwen3-Coder-Next-UD-Q4_K_M.gguf"
        model_file.write_bytes(b"fake gguf content")

        check = ModelFileCheck()
        result = await check.check(mock_service)

        assert result.passed is True
        assert result.severity == "info"
        assert "exists" in result.message.lower()

    async def test_check_fails_when_file_missing(
        self, mock_service: MagicMock, tmp_models_dir: Path
    ) -> None:
        """Check fails when the model file is missing."""
        check = ModelFileCheck()
        result = await check.check(mock_service)

        assert result.passed is False
        assert result.severity == "error"
        assert "not found" in result.message.lower()
        assert result.remediation is not None
        assert "download" in result.remediation.lower()

    async def test_check_skipped_for_non_llamacpp(
        self, mock_service_no_model_id: MagicMock
    ) -> None:
        """Check is skipped for services without model_id."""
        check = ModelFileCheck()
        result = await check.check(mock_service_no_model_id)

        assert result.passed is True
        assert result.severity == "info"
        assert "skipped" in result.message.lower()

    async def test_check_extracts_download_info_on_failure(
        self, mock_service: MagicMock, tmp_models_dir: Path
    ) -> None:
        """Download info is available when check fails."""
        check = ModelFileCheck()
        result = await check.check(mock_service)

        assert result.passed is False
        # Check that we can get download info from the check
        info = check.get_download_info()
        assert info is not None
        assert info.repo_id == "unsloth/Qwen3-Coder-Next-GGUF"
        assert info.filename == "Qwen3-Coder-Next-UD-Q4_K_M.gguf"
        assert info.local_path == tmp_models_dir / "Qwen3-Coder-Next-UD-Q4_K_M.gguf"

    def test_name_property(self) -> None:
        """Check has correct name."""
        check = ModelFileCheck()
        assert check.name == "model_file"

    # gpumod-i0og: expected_sha256 enforcement

    @staticmethod
    def _sha256(data: bytes) -> str:
        import hashlib

        return hashlib.sha256(data).hexdigest()

    async def test_check_passes_when_sha256_matches(
        self, mock_service: MagicMock, tmp_models_dir: Path
    ) -> None:
        content = b"fake gguf content"
        (tmp_models_dir / "Qwen3-Coder-Next-UD-Q4_K_M.gguf").write_bytes(content)
        mock_service.extra_config["unit_vars"]["expected_sha256"] = self._sha256(content)
        result = await ModelFileCheck().check(mock_service)
        assert result.passed is True
        assert "sha256" in result.message.lower()

    async def test_check_fails_when_sha256_mismatches(
        self, mock_service: MagicMock, tmp_models_dir: Path
    ) -> None:
        (tmp_models_dir / "Qwen3-Coder-Next-UD-Q4_K_M.gguf").write_bytes(b"tampered")
        mock_service.extra_config["unit_vars"]["expected_sha256"] = self._sha256(b"original")
        result = await ModelFileCheck().check(mock_service)
        assert result.passed is False
        assert result.severity == "error"
        assert "sha256" in result.message.lower()
        assert result.remediation is not None

    async def test_check_passes_without_pin(
        self, mock_service: MagicMock, tmp_models_dir: Path
    ) -> None:
        (tmp_models_dir / "Qwen3-Coder-Next-UD-Q4_K_M.gguf").write_bytes(b"anything")
        result = await ModelFileCheck().check(mock_service)
        assert result.passed is True

    # gpumod-i0og: committed presets may only use $HOME/~ placeholders (PII
    # gate), so a single-file model_path must resolve (and feed the hash
    # check) without any absolute home path in the preset.

    _PLACEHOLDER_PATHS = [
        "$HOME/bin/models/Caveling-2-Mini/Caveling-2-Mini-NVFP4.gguf",
        "~/bin/models/Caveling-2-Mini/Caveling-2-Mini-NVFP4.gguf",
    ]

    @staticmethod
    def _model_path_only_service(model_path: str) -> MagicMock:
        service = MagicMock()
        service.id = "test-home-placeholder"
        service.driver_type = "llamacpp"
        service.model_id = "unsloth/Caveling-2-Mini"
        service.extra_config = {"unit_vars": {"model_path": model_path}}
        return service

    @pytest.mark.parametrize("model_path", _PLACEHOLDER_PATHS)
    async def test_check_passes_when_sha256_matches_home_placeholder(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, model_path: str
    ) -> None:
        """$HOME/~ model_path resolves and a matching pin passes."""
        service = self._model_path_only_service(model_path)
        monkeypatch.setenv("HOME", str(tmp_path))
        model_file = tmp_path / "bin" / "models" / "Caveling-2-Mini" / "Caveling-2-Mini-NVFP4.gguf"
        model_file.parent.mkdir(parents=True)
        content = b"fake gguf content"
        model_file.write_bytes(content)
        service.extra_config["unit_vars"]["expected_sha256"] = self._sha256(content)
        result = await ModelFileCheck().check(service)
        assert result.passed is True
        assert "sha256" in result.message.lower()

    @pytest.mark.parametrize("model_path", _PLACEHOLDER_PATHS)
    async def test_check_fails_when_sha256_mismatches_home_placeholder(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, model_path: str
    ) -> None:
        """$HOME/~ model_path resolves and a stale pin fails preflight."""
        service = self._model_path_only_service(model_path)
        monkeypatch.setenv("HOME", str(tmp_path))
        model_file = tmp_path / "bin" / "models" / "Caveling-2-Mini" / "Caveling-2-Mini-NVFP4.gguf"
        model_file.parent.mkdir(parents=True)
        model_file.write_bytes(b"tampered")
        service.extra_config["unit_vars"]["expected_sha256"] = self._sha256(b"original")
        result = await ModelFileCheck().check(service)
        assert result.passed is False
        assert result.severity == "error"
        assert "sha256" in result.message.lower()

    # gpumod-ixs1: split GGUF (model_path names shard 1 of N)

    @staticmethod
    def _split_service(model_path: Path) -> MagicMock:
        service = MagicMock()
        service.id = "test-split"
        service.driver_type = "llamacpp"
        service.model_id = "unsloth/Split-GGUF"
        service.extra_config = {"unit_vars": {"model_path": str(model_path)}}
        return service

    async def test_split_model_path_all_shards_present_passes(self, tmp_models_dir: Path) -> None:
        """All N shards on disk -> pass naming the shard count."""
        shard1 = tmp_models_dir / "M-IQ4_XS-00001-of-00002.gguf"
        shard1.write_bytes(b"a")
        (tmp_models_dir / "M-IQ4_XS-00002-of-00002.gguf").write_bytes(b"b")

        check = ModelFileCheck()
        result = await check.check(self._split_service(shard1))

        assert result.passed is True
        assert result.severity == "info"
        assert "All 2 GGUF shards present" in result.message

    async def test_split_model_path_missing_shard_fails_and_lists_it(
        self, tmp_models_dir: Path
    ) -> None:
        """A missing shard 2 fails with its full path in the remediation."""
        shard1 = tmp_models_dir / "M-IQ4_XS-00001-of-00002.gguf"
        shard1.write_bytes(b"a")
        shard2 = tmp_models_dir / "M-IQ4_XS-00002-of-00002.gguf"

        check = ModelFileCheck()
        result = await check.check(self._split_service(shard1))

        assert result.passed is False
        assert result.severity == "error"
        assert result.remediation is not None
        assert str(shard2) in result.remediation
        assert "hf download unsloth/Split-GGUF" in result.remediation
        assert check.get_download_info() is None

    async def test_non_split_model_path_only_still_skipped(self, tmp_models_dir: Path) -> None:
        """A non-split model_path-only preset keeps today's skip behaviour."""
        check = ModelFileCheck()
        result = await check.check(self._split_service(tmp_models_dir / "absent.gguf"))

        assert result.passed is True
        assert result.severity == "info"
        assert "skipped" in result.message.lower()

    # gpumod-8dk2: llama.cpp --ple / --shard extra files

    @staticmethod
    def _write_gguf_header(path: Path, tensor_names: list[str]) -> Path:
        """Minimal GGUF v3 header (no KVs) listing ``tensor_names``."""
        out = b"GGUF" + struct.pack("<IQQ", 3, len(tensor_names), 0)
        for name in tensor_names:
            raw = name.encode()
            out += struct.pack("<Q", len(raw)) + raw + struct.pack("<IQQIQ", 2, 4, 8, 8, 0)
        path.write_bytes(out)
        return path

    def _ple_service(self, shard1: Path, extra_args: str) -> MagicMock:
        service = self._split_service(shard1)
        service.extra_config["unit_vars"]["extra_args"] = extra_args
        return service

    async def test_missing_ple_file_fails_and_lists_it(self, tmp_models_dir: Path) -> None:
        """A --ple file that is not on disk fails, naming it, with no download hint."""
        shard1 = tmp_models_dir / "M-IQ4_XS-00001-of-00002.gguf"
        shard1.write_bytes(b"a")
        (tmp_models_dir / "M-IQ4_XS-00002-of-00002.gguf").write_bytes(b"b")
        missing = tmp_models_dir / "engram-Q8_0.gguf_file"

        check = ModelFileCheck()
        result = await check.check(self._ple_service(shard1, f"--ple {missing} --parallel 1"))

        assert result.passed is False
        assert result.severity == "error"
        assert "Missing --ple/--shard file(s)" in result.message
        assert str(missing) in result.message
        assert check.get_download_info() is None

    async def test_absent_shard2_passes_when_ple_only_extra_present(
        self, tmp_models_dir: Path
    ) -> None:
        """llama.cpp skips an absent shard 2 when a PLE-only --ple file is given."""
        shard1 = tmp_models_dir / "M-IQ4_XS-00001-of-00002.gguf"
        shard1.write_bytes(b"a")
        ple = self._write_gguf_header(
            tmp_models_dir / "engram-Q8_0.gguf_file", ["per_layer_token_embd.weight"]
        )

        check = ModelFileCheck()
        result = await check.check(self._ple_service(shard1, f"--ple {ple}"))

        assert result.passed is True
        assert result.severity == "info"
        assert "shard 2/2 absent: covered by PLE-only --ple file engram-Q8_0.gguf_file" in (
            result.message
        )

    async def test_present_ple_only_shard2_with_ple_only_extra_passes(
        self, tmp_models_dir: Path
    ) -> None:
        """Shard 2 on disk and itself PLE-only: skipped by llama.cpp, still a pass."""
        shard1 = tmp_models_dir / "M-IQ4_XS-00001-of-00002.gguf"
        shard1.write_bytes(b"a")
        self._write_gguf_header(
            tmp_models_dir / "M-IQ4_XS-00002-of-00002.gguf", ["per_layer_token_embd.weight"]
        )
        ple = self._write_gguf_header(
            tmp_models_dir / "engram-Q8_0.gguf_file", ["per_layer_token_embd.weight"]
        )

        result = await ModelFileCheck().check(self._ple_service(shard1, f"--ple {ple}"))

        assert result.passed is True
        assert "All 2 GGUF shards present" in result.message

    async def test_unbalanced_quote_in_extra_args_keeps_strict_shard_rule(
        self, tmp_models_dir: Path
    ) -> None:
        """Unparseable extra_args must not raise; the all-shards rule applies."""
        shard1 = tmp_models_dir / "M-IQ4_XS-00001-of-00002.gguf"
        shard1.write_bytes(b"a")

        result = await ModelFileCheck().check(self._ple_service(shard1, "--alias 'oops"))

        assert result.passed is False
        assert "Missing GGUF shard(s) 2/2" in result.message

    async def test_absent_shard2_fails_when_extra_not_ple_only(self, tmp_models_dir: Path) -> None:
        """A real (non-PLE) --shard extra keeps the strict all-shards rule."""
        shard1 = tmp_models_dir / "M-IQ4_XS-00001-of-00002.gguf"
        shard1.write_bytes(b"a")
        shard2 = tmp_models_dir / "M-IQ4_XS-00002-of-00002.gguf"
        extra = self._write_gguf_header(
            tmp_models_dir / "extra.gguf", ["blk.0.ffn.weight", "blk.1.ffn.weight"]
        )

        check = ModelFileCheck()
        result = await check.check(self._ple_service(shard1, f"--shard {extra}"))

        assert result.passed is False
        assert result.severity == "error"
        assert result.remediation is not None
        assert str(shard2) in result.remediation

    # gpumod-3ha8: drafter files declared via -md / --model-draft must be
    # existence-checked and sha256-pinnable, like the --ple/--shard extras.

    async def test_check_fails_when_draft_missing(self, tmp_models_dir: Path) -> None:
        """A declared drafter file that is not on disk fails, naming it."""
        shard1 = tmp_models_dir / "M-IQ4_XS-00001-of-00002.gguf"
        shard1.write_bytes(b"a")
        (tmp_models_dir / "M-IQ4_XS-00002-of-00002.gguf").write_bytes(b"b")
        missing_draft = tmp_models_dir / "dspark-Q8_0.gguf"

        check = ModelFileCheck()
        result = await check.check(self._ple_service(shard1, f"--model-draft {missing_draft}"))

        assert result.passed is False
        assert result.severity == "error"
        assert "Missing --model-draft file(s)" in result.message
        assert str(missing_draft) in result.message

    async def test_check_draft_sha256_match(self, tmp_models_dir: Path) -> None:
        """A matching expected_sha256_draft pin passes."""
        shard1 = tmp_models_dir / "M-IQ4_XS-00001-of-00002.gguf"
        shard1.write_bytes(b"a")
        (tmp_models_dir / "M-IQ4_XS-00002-of-00002.gguf").write_bytes(b"b")
        draft = tmp_models_dir / "dspark-Q8_0.gguf"
        content = b"draft content"
        draft.write_bytes(content)
        service = self._ple_service(shard1, f"--model-draft {draft}")
        service.extra_config["unit_vars"]["expected_sha256_draft"] = self._sha256(content)

        result = await ModelFileCheck().check(service)

        assert result.passed is True
        assert "sha256" in result.message.lower()

    async def test_check_draft_sha256_mismatch(self, tmp_models_dir: Path) -> None:
        """A stale expected_sha256_draft pin fails with re-download remediation."""
        shard1 = tmp_models_dir / "M-IQ4_XS-00001-of-00002.gguf"
        shard1.write_bytes(b"a")
        (tmp_models_dir / "M-IQ4_XS-00002-of-00002.gguf").write_bytes(b"b")
        draft = tmp_models_dir / "dspark-Q8_0.gguf"
        draft.write_bytes(b"tampered")
        service = self._ple_service(shard1, f"--model-draft {draft}")
        service.extra_config["unit_vars"]["expected_sha256_draft"] = self._sha256(b"original")

        result = await ModelFileCheck().check(service)

        assert result.passed is False
        assert result.severity == "error"
        assert "sha256" in result.message.lower()
        assert str(draft) in result.message
        assert result.remediation is not None
        assert "sha256sum" in result.remediation

    async def test_split_shard_sha256_match(self, tmp_models_dir: Path) -> None:
        """Matching per-shard expected_sha256_shards pins pass."""
        shard1 = tmp_models_dir / "M-IQ4_XS-00001-of-00002.gguf"
        shard2 = tmp_models_dir / "M-IQ4_XS-00002-of-00002.gguf"
        shard1.write_bytes(b"a")
        shard2.write_bytes(b"b")
        service = self._split_service(shard1)
        service.extra_config["unit_vars"]["expected_sha256_shards"] = {
            shard1.name: self._sha256(b"a"),
            shard2.name: self._sha256(b"b"),
        }

        result = await ModelFileCheck().check(service)

        assert result.passed is True
        assert "All 2 GGUF shards present" in result.message

    async def test_split_shard_sha256_mismatch(self, tmp_models_dir: Path) -> None:
        """A tampered listed shard with a pin fails, naming the shard."""
        shard1 = tmp_models_dir / "M-IQ4_XS-00001-of-00002.gguf"
        shard2 = tmp_models_dir / "M-IQ4_XS-00002-of-00002.gguf"
        shard1.write_bytes(b"a")
        shard2.write_bytes(b"tampered")
        service = self._split_service(shard1)
        service.extra_config["unit_vars"]["expected_sha256_shards"] = {
            shard1.name: self._sha256(b"a"),
            shard2.name: self._sha256(b"b"),
        }

        result = await ModelFileCheck().check(service)

        assert result.passed is False
        assert result.severity == "error"
        assert str(shard2) in result.message
        assert "sha256" in result.message.lower()
        assert result.remediation is not None


# ---------------------------------------------------------------------------
# draft_model_paths Tests (gpumod-3ha8)
# ---------------------------------------------------------------------------


class TestDraftModelPaths:
    """Drafter path extraction mirrors extra_shard_paths semantics."""

    @pytest.mark.parametrize(
        "extra_args",
        [
            "--model-draft /models/draft.gguf",
            "-md=/models/draft.gguf",
            "--spec-draft-model /models/draft.gguf",
        ],
    )
    def test_draft_model_paths_three_flag_spellings(self, extra_args: str) -> None:
        """-md, --model-draft and --spec-draft-model all yield the same file."""
        assert draft_model_paths(extra_args) == [Path("/models/draft.gguf")]

    @pytest.mark.parametrize(
        "extra_args",
        ["--model-draft $HOME/models/draft.gguf", "--model-draft ~/models/draft.gguf"],
    )
    def test_draft_model_paths_expands_home(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, extra_args: str
    ) -> None:
        """$HOME and ~ placeholders expand like extra_shard_paths does."""
        monkeypatch.setenv("HOME", str(tmp_path))
        assert draft_model_paths(extra_args) == [tmp_path / "models" / "draft.gguf"]

    def test_draft_model_paths_dedupes_repeats(self) -> None:
        """The same drafter named twice yields one path, first-seen order."""
        extra = "--spec-type draft-dspark --model-draft /m/d.gguf -md /m/d.gguf"
        assert draft_model_paths(extra) == [Path("/m/d.gguf")]

    def test_draft_model_paths_unparseable_returns_empty(self) -> None:
        """Unbalanced quotes yield [] instead of raising."""
        assert draft_model_paths("--model-draft '/oops") == []


# ---------------------------------------------------------------------------
# DownloadInfo Tests
# ---------------------------------------------------------------------------


class TestDownloadInfo:
    """Tests for DownloadInfo dataclass."""

    def test_download_url_construction(self, download_info: DownloadInfo) -> None:
        """Download URL is correctly constructed."""
        expected = (
            "https://huggingface.co/unsloth/Qwen3-Coder-Next-GGUF/"
            "resolve/main/Qwen3-Coder-Next-UD-Q4_K_M.gguf"
        )
        assert download_info.download_url == expected

    def test_file_size_human_readable_gb(self, tmp_models_dir: Path) -> None:
        """File size formats correctly in GB."""
        info = DownloadInfo(
            local_path=tmp_models_dir / "large.gguf",
            repo_id="test/repo",
            filename="large.gguf",
            file_size_bytes=8_000_000_000,  # 8 GB
        )
        assert info.file_size_human == "7.45 GB"

    def test_file_size_human_readable_mb(self, tmp_models_dir: Path) -> None:
        """File size formats correctly in MB for smaller files."""
        info = DownloadInfo(
            local_path=tmp_models_dir / "small.gguf",
            repo_id="test/repo",
            filename="small.gguf",
            file_size_bytes=500_000_000,  # 500 MB
        )
        assert info.file_size_human == "476.84 MB"

    def test_wget_command(self, download_info: DownloadInfo) -> None:
        """wget command is correctly formatted."""
        cmd = download_info.wget_command
        assert "wget" in cmd
        assert download_info.download_url in cmd
        assert str(download_info.local_path) in cmd

    def test_curl_command(self, download_info: DownloadInfo) -> None:
        """curl command is correctly formatted."""
        cmd = download_info.curl_command
        assert "curl" in cmd
        assert "-L" in cmd  # follow redirects
        assert download_info.download_url in cmd
        assert str(download_info.local_path) in cmd


# ---------------------------------------------------------------------------
# DiskSpaceChecker Tests
# ---------------------------------------------------------------------------


class TestDiskSpaceChecker:
    """Tests for disk space validation."""

    def test_sufficient_space(self, tmp_models_dir: Path) -> None:
        """Passes when disk has sufficient space."""
        checker = DiskSpaceChecker()
        # Get actual disk space - should have enough for 1 byte
        result = checker.check(tmp_models_dir, required_bytes=1)
        assert result.sufficient is True
        assert result.available_bytes > 0

    def test_insufficient_space(self, tmp_models_dir: Path) -> None:
        """Fails when disk space is insufficient."""
        checker = DiskSpaceChecker()
        # Request absurdly large space
        result = checker.check(tmp_models_dir, required_bytes=10**18)  # 1 EB
        assert result.sufficient is False
        assert "insufficient" in result.message.lower()

    def test_includes_safety_buffer(self, tmp_models_dir: Path) -> None:
        """Required space includes 10% safety buffer."""
        checker = DiskSpaceChecker(safety_buffer=0.1)
        # Check that buffer is applied
        result = checker.check(tmp_models_dir, required_bytes=1000)
        # Required with buffer should be 1100
        assert result.required_with_buffer == 1100

    def test_formats_human_readable(self, tmp_models_dir: Path) -> None:
        """Formats space in human-readable units."""
        checker = DiskSpaceChecker()
        result = checker.check(tmp_models_dir, required_bytes=1_000_000_000)
        assert "GB" in result.available_human or "TB" in result.available_human


# ---------------------------------------------------------------------------
# ModelDownloader Tests
# ---------------------------------------------------------------------------


class TestModelDownloader:
    """Tests for ModelDownloader orchestration."""

    async def test_aborts_without_user_confirmation(self, download_info: DownloadInfo) -> None:
        """Download aborts if user does not confirm."""
        confirm_fn = MagicMock(return_value=False)
        downloader = ModelDownloader(confirm_fn=confirm_fn)

        with pytest.raises(DownloadAbortedError) as exc_info:
            await downloader.download(download_info)

        assert "user declined" in str(exc_info.value).lower()
        confirm_fn.assert_called_once()

    async def test_checks_disk_space_after_confirmation(self, download_info: DownloadInfo) -> None:
        """Disk space is checked only after user confirms."""
        confirm_fn = MagicMock(return_value=True)
        disk_checker = MagicMock()
        disk_checker.check.return_value = MagicMock(
            sufficient=False,
            message="Insufficient disk space",
            available_bytes=1_000_000_000,
            required_with_buffer=10_000_000_000,
        )

        downloader = ModelDownloader(
            confirm_fn=confirm_fn,
            disk_checker=disk_checker,
        )

        with pytest.raises(InsufficientDiskSpaceError) as exc_info:
            await downloader.download(download_info)

        assert "disk space" in str(exc_info.value).lower()
        confirm_fn.assert_called_once()
        disk_checker.check.assert_called_once()

    async def test_downloads_with_progress(
        self, download_info: DownloadInfo, tmp_models_dir: Path
    ) -> None:
        """Download proceeds with progress callback when all checks pass."""
        confirm_fn = MagicMock(return_value=True)
        disk_checker = MagicMock()
        disk_checker.check.return_value = MagicMock(
            sufficient=True,
            available_bytes=100_000_000_000,
            required_with_buffer=8_800_000_000,
        )
        progress_calls: list[tuple[int, int]] = []

        def track_progress(downloaded: int, total: int) -> None:
            progress_calls.append((downloaded, total))

        # Mock creates file with correct size
        async def fake_download(info: DownloadInfo) -> None:
            info.local_path.parent.mkdir(parents=True, exist_ok=True)
            info.local_path.write_bytes(b"x" * info.file_size_bytes)

        with patch.object(
            ModelDownloader, "_do_download", new_callable=AsyncMock
        ) as mock_download:
            mock_download.side_effect = fake_download

            downloader = ModelDownloader(
                confirm_fn=confirm_fn,
                disk_checker=disk_checker,
                progress_fn=track_progress,
            )

            await downloader.download(download_info)

        mock_download.assert_called_once()

    async def test_verifies_file_after_download(
        self, download_info: DownloadInfo, tmp_models_dir: Path
    ) -> None:
        """File size is verified after download completes."""
        confirm_fn = MagicMock(return_value=True)
        disk_checker = MagicMock()
        disk_checker.check.return_value = MagicMock(sufficient=True)

        # Create a file with wrong size
        download_info.local_path.write_bytes(b"too small")

        with patch.object(
            ModelDownloader, "_do_download", new_callable=AsyncMock
        ) as mock_download:
            mock_download.return_value = None

            downloader = ModelDownloader(
                confirm_fn=confirm_fn,
                disk_checker=disk_checker,
            )

            with pytest.raises(ValueError, match="size mismatch"):
                await downloader.download(download_info)

    async def test_verifies_sha256_after_download(
        self, download_info: DownloadInfo, tmp_models_dir: Path
    ) -> None:
        """gpumod-i0og: a downloaded file whose sha256 differs is rejected."""
        import hashlib

        confirm_fn = MagicMock(return_value=True)
        disk_checker = MagicMock()
        disk_checker.check.return_value = MagicMock(sufficient=True)
        download_info.file_size_bytes = len(b"tampered content")
        download_info.expected_sha256 = hashlib.sha256(b"correct content").hexdigest()
        download_info.local_path.write_bytes(b"tampered content")

        with patch.object(ModelDownloader, "_do_download", new_callable=AsyncMock):
            downloader = ModelDownloader(confirm_fn=confirm_fn, disk_checker=disk_checker)
            with pytest.raises(ValueError, match="sha256 mismatch"):
                await downloader.download(download_info)

    async def test_accepts_sha256_match_after_download(
        self, download_info: DownloadInfo, tmp_models_dir: Path
    ) -> None:
        import hashlib

        confirm_fn = MagicMock(return_value=True)
        disk_checker = MagicMock()
        disk_checker.check.return_value = MagicMock(sufficient=True)
        download_info.file_size_bytes = len(b"good content")
        download_info.expected_sha256 = hashlib.sha256(b"good content").hexdigest()
        download_info.local_path.write_bytes(b"good content")

        with patch.object(ModelDownloader, "_do_download", new_callable=AsyncMock):
            downloader = ModelDownloader(confirm_fn=confirm_fn, disk_checker=disk_checker)
            await downloader.download(download_info)


# ---------------------------------------------------------------------------
# Edge Cases
# ---------------------------------------------------------------------------


class TestEdgeCases:
    """Edge case tests for robustness."""

    async def test_handles_split_gguf_files(self, tmp_models_dir: Path) -> None:
        """Handles split GGUF files (e.g., model-00001-of-00003.gguf)."""
        service = MagicMock()
        service.id = "test-split"
        service.driver_type = "llamacpp"
        service.model_id = "unsloth/Large-Model-GGUF"
        service.extra_config = {
            "unit_vars": {
                "models_dir": str(tmp_models_dir),
                "model_file": "Large-Model-Q4_K_M-00001-of-00003.gguf",
            }
        }

        check = ModelFileCheck()
        result = await check.check(service)

        assert result.passed is False
        info = check.get_download_info()
        assert info is not None
        # Should detect split file pattern
        assert "00001-of-00003" in info.filename

    async def test_handles_missing_models_dir(self, tmp_path: Path) -> None:
        """Handles case where models_dir doesn't exist yet."""
        nonexistent = tmp_path / "nonexistent" / "models"
        service = MagicMock()
        service.id = "test-nodir"
        service.driver_type = "llamacpp"
        service.model_id = "test/repo"
        service.extra_config = {
            "unit_vars": {
                "models_dir": str(nonexistent),
                "model_file": "model.gguf",
            }
        }

        check = ModelFileCheck()
        result = await check.check(service)

        assert result.passed is False
        assert "not found" in result.message.lower()

    async def test_handles_empty_model_id(self, tmp_models_dir: Path) -> None:
        """Handles service with empty string model_id."""
        service = MagicMock()
        service.id = "test-empty"
        service.driver_type = "llamacpp"
        service.model_id = ""  # Empty string
        service.extra_config = {}

        check = ModelFileCheck()
        result = await check.check(service)

        assert result.passed is True
        assert "skipped" in result.message.lower()

    def test_disk_space_check_on_nonexistent_path(self, tmp_path: Path) -> None:
        """DiskSpaceChecker handles nonexistent path gracefully."""
        checker = DiskSpaceChecker()
        nonexistent = tmp_path / "does" / "not" / "exist"

        # Should check parent that exists
        result = checker.check(nonexistent, required_bytes=1)
        assert result.available_bytes > 0

    async def test_download_creates_parent_directories(self, tmp_path: Path) -> None:
        """ModelDownloader creates parent directories if needed."""
        nested_path = tmp_path / "deep" / "nested" / "path" / "model.gguf"
        info = DownloadInfo(
            local_path=nested_path,
            repo_id="test/repo",
            filename="model.gguf",
            file_size_bytes=1000,
        )

        confirm_fn = MagicMock(return_value=True)
        disk_checker = MagicMock()
        disk_checker.check.return_value = MagicMock(sufficient=True)

        with patch.object(
            ModelDownloader, "_do_download", new_callable=AsyncMock
        ) as mock_download:
            # Simulate successful download by creating the file
            async def create_file(info: DownloadInfo) -> None:
                info.local_path.parent.mkdir(parents=True, exist_ok=True)
                info.local_path.write_bytes(b"x" * 1000)

            mock_download.side_effect = create_file

            downloader = ModelDownloader(
                confirm_fn=confirm_fn,
                disk_checker=disk_checker,
            )

            await downloader.download(info)

        assert nested_path.exists()
