"""Per-record generation metrics in the AgentWorld runner (gpumod-hs69.6).

``scripts/run_agentworld_benchmark.py`` is a utility script, so it is loaded via
``importlib``. Responses are real ``openai`` ``ChatCompletion`` models built from
dicts; no server is contacted.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any
from unittest.mock import MagicMock

import pytest
from openai.types.chat import ChatCompletion

from gpumod.benchmarks.agentworld.scorer import DimensionScores

if TYPE_CHECKING:
    from types import ModuleType

_REPO_ROOT = Path(__file__).resolve().parents[2]
_SCRIPT = _REPO_ROOT / "scripts" / "run_agentworld_benchmark.py"

_METRIC_KEYS = (
    "prompt_tokens",
    "completion_tokens",
    "reasoning_tokens",
    "prompt_n",
    "prompt_ms",
    "predicted_n",
    "predicted_ms",
    "prompt_per_second",
    "predicted_per_second",
    "draft_n",
    "draft_n_accepted",
)


def _load() -> ModuleType:
    sys.path.insert(0, str(_REPO_ROOT / "src"))
    spec = importlib.util.spec_from_file_location("run_agentworld_benchmark", _SCRIPT)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


aw = _load()


def _completion(**extra: Any) -> ChatCompletion:
    body: dict[str, Any] = {
        "id": "chatcmpl-1",
        "object": "chat.completion",
        "created": 0,
        "model": "local",
        "choices": [
            {
                "index": 0,
                "finish_reason": "stop",
                "message": {"role": "assistant", "content": "next observation"},
            }
        ],
    }
    body.update(extra)
    return ChatCompletion.model_validate(body)


def test_gen_metrics_includes_usage_and_timings() -> None:
    # llama-server shape: usage + non-standard `timings` (kept via extra='allow').
    resp = _completion(
        usage={"prompt_tokens": 1200, "completion_tokens": 300, "total_tokens": 1500},
        timings={
            "prompt_n": 1200,
            "prompt_ms": 499.9,
            "prompt_per_second": 2400.5,
            "predicted_n": 300,
            "predicted_ms": 4901.9,
            "predicted_per_second": 61.2,
            "draft_n": 200,
            "draft_n_accepted": 150,
        },
    )

    metrics = aw._gen_metrics(resp)

    assert metrics == {
        "finish_reason": "stop",
        "prompt_tokens": 1200,
        "completion_tokens": 300,
        "reasoning_tokens": None,  # llama-server never reports it
        "prompt_n": 1200,
        "prompt_ms": 499.9,
        "predicted_n": 300,
        "predicted_ms": 4901.9,
        "prompt_per_second": 2400.5,
        "predicted_per_second": 61.2,
        "draft_n": 200,
        "draft_n_accepted": 150,
    }


def test_gen_metrics_reasoning_tokens_from_usage_details() -> None:
    # vLLM shape: reasoning tokens in usage.completion_tokens_details.
    resp = _completion(
        usage={
            "prompt_tokens": 10,
            "completion_tokens": 900,
            "total_tokens": 910,
            "completion_tokens_details": {"reasoning_tokens": 700},
        }
    )

    assert aw._gen_metrics(resp)["reasoning_tokens"] == 700


def test_gen_metrics_null_when_absent() -> None:
    metrics = aw._gen_metrics(_completion())

    assert set(metrics) == {"finish_reason", *_METRIC_KEYS}
    assert all(metrics[k] is None for k in _METRIC_KEYS)


def test_gen_metrics_non_mtp_timings_leave_draft_fields_null() -> None:
    resp = _completion(timings={"prompt_per_second": 100.0, "predicted_per_second": 50.0})

    metrics = aw._gen_metrics(resp)

    assert metrics["predicted_per_second"] == 50.0
    assert metrics["draft_n"] is None
    assert metrics["draft_n_accepted"] is None


# ---------------------------------------------------------------------------
# gpumod-hs69.20: /tokenize fallback for reasoning_tokens on llama-server
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("base_url", "root"),
    [
        ("http://localhost:7112/v1", "http://localhost:7112"),
        ("http://localhost:7112/v1/", "http://localhost:7112"),
        ("http://localhost:7112", "http://localhost:7112"),
        ("http://localhost:7112/V1", "http://localhost:7112"),
        ("https://gw.example/llm/v1", "https://gw.example/llm"),
        ("https://gw.example/llm/v1/?key=a#frag", "https://gw.example/llm"),
        ("http://localhost:7112/v1?x=1", "http://localhost:7112"),
    ],
)
def test_server_root_strips_openai_v1_suffix(base_url: str, root: str) -> None:
    assert aw._server_root(base_url) == root


def test_reasoning_tokens_falls_back_to_tokenize() -> None:
    metrics = {"reasoning_tokens": None}
    count = MagicMock(return_value=812)

    aw._fill_reasoning_tokens(metrics, "chain of thought", count)

    assert metrics["reasoning_tokens"] == 812
    count.assert_called_once_with("chain of thought")


def test_reasoning_tokens_from_usage_skips_tokenize() -> None:
    metrics = {"reasoning_tokens": 700}  # vLLM usage details already present
    count = MagicMock(return_value=812)

    aw._fill_reasoning_tokens(metrics, "chain of thought", count)

    assert metrics["reasoning_tokens"] == 700
    count.assert_not_called()


@pytest.mark.parametrize("reasoning", [None, ""])
def test_no_reasoning_content_skips_tokenize(reasoning: str | None) -> None:
    metrics = {"reasoning_tokens": None}
    count = MagicMock(return_value=812)

    aw._fill_reasoning_tokens(metrics, reasoning, count)

    assert metrics["reasoning_tokens"] is None
    count.assert_not_called()


def test_tokenize_failure_leaves_reasoning_tokens_null() -> None:
    metrics = {"reasoning_tokens": None}

    aw._fill_reasoning_tokens(metrics, "chain of thought", MagicMock(return_value=None))

    assert metrics["reasoning_tokens"] is None


class _FakeClock:
    def __init__(self) -> None:
        self.now = 1000.0

    def time(self) -> float:
        return self.now


def test_main_tokenizes_reasoning_without_inflating_gen_seconds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # End-to-end through main() with every external dependency faked: the
    # generation "takes" 2 s, the /tokenize call "takes" 100 s. The record's
    # gen_seconds must reflect generation only.
    clock = _FakeClock()
    resp = _completion(
        usage={"prompt_tokens": 50, "completion_tokens": 900, "total_tokens": 950},
        timings={"prompt_per_second": 500.0, "predicted_per_second": 45.0},
    )
    resp.choices[0].message.reasoning_content = "chain of thought"  # type: ignore[attr-defined]

    def create(**_: Any) -> ChatCompletion:
        clock.now += 2.0
        return resp

    tokenize_calls: list[tuple[str, str]] = []

    def fake_count_tokens_sync(base_url: str, text: str, *, http: Any) -> int:
        tokenize_calls.append((base_url, text))
        clock.now += 100.0
        return 812

    sample = SimpleNamespace(task="mcp", id="s1", turn_idx=0, ground_truth="obs")
    judge = MagicMock()
    judge.score.return_value = DimensionScores(3, 3, 3, 3, 3)
    openai_client = MagicMock()
    openai_client.chat.completions.create.side_effect = create

    monkeypatch.setattr(aw, "time", clock)
    monkeypatch.setattr(aw, "OpenAI", MagicMock(return_value=openai_client))
    monkeypatch.setattr(aw, "ClaudeJudge", MagicMock(return_value=judge))
    monkeypatch.setattr(aw, "load_samples", MagicMock(return_value=[sample]))
    monkeypatch.setattr(aw, "build_messages", MagicMock(return_value=[]))
    monkeypatch.setattr(aw, "count_tokens_sync", fake_count_tokens_sync)
    tokenize_http = MagicMock()
    monkeypatch.setattr(aw.httpx, "Client", MagicMock(return_value=tokenize_http))
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_agentworld_benchmark.py",
            "--model-name",
            "arm",
            "--base-url",
            "http://localhost:7112/v1",
            "--output-dir",
            str(tmp_path),
        ],
    )

    assert aw.main() == 0

    record = json.loads((tmp_path / "result_agentworld_arm.json").read_text())["records"][0]
    assert record["reasoning_tokens"] == 812
    assert record["gen_seconds"] == 2.0
    assert record["predicted_per_second"] == 45.0
    assert tokenize_calls == [("http://localhost:7112", "chain of thought")]
    # The /tokenize HTTP client is used as a context manager and closed.
    tokenize_http.__enter__.assert_called_once()
    tokenize_http.__exit__.assert_called_once()


@pytest.mark.parametrize("timings", ["not-a-dict", ["a", "list"], 42])
def test_gen_metrics_tolerates_malformed_timings(timings: Any) -> None:
    # A malformed non-standard block must not raise (main() would drop a good
    # generation as GEN ERROR); usage is still captured.
    resp = _completion(
        usage={"prompt_tokens": 10, "completion_tokens": 20, "total_tokens": 30},
        timings=timings,
    )

    metrics = aw._gen_metrics(resp)

    assert metrics["prompt_tokens"] == 10
    assert metrics["completion_tokens"] == 20
    assert metrics["prompt_ms"] is None
    assert metrics["predicted_per_second"] is None


def test_reasoning_token_counter_warns_once_on_failure(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    # A run full of null reasoning_tokens must be visible, but not spam stderr.
    monkeypatch.setattr(aw, "count_tokens_sync", MagicMock(return_value=None))
    counter = aw._ReasoningTokenCounter("http://localhost:7112", http=MagicMock())

    assert counter("thinking a") is None
    assert counter("thinking b") is None

    err = capsys.readouterr().err
    assert err.count("WARNING") == 1
    assert "/tokenize" in err
    assert "http://localhost:7112" in err


def test_reasoning_token_counter_passes_root_and_http(monkeypatch: pytest.MonkeyPatch) -> None:
    fake = MagicMock(return_value=812)
    monkeypatch.setattr(aw, "count_tokens_sync", fake)
    http = MagicMock()
    counter = aw._ReasoningTokenCounter("http://localhost:7112", http=http)

    assert counter("thinking") == 812
    fake.assert_called_once_with("http://localhost:7112", "thinking", http=http)


# --- gpumod-8d9n: generation budget sized for thinking arms ------------------


def _parse(monkeypatch: pytest.MonkeyPatch, *extra: str, out: str = "out") -> Any:
    argv = ["run_agentworld_benchmark.py", "--model-name", "arm"]
    argv += ["--base-url", "http://localhost:7112/v1", "--output-dir", out, *extra]
    monkeypatch.setattr(sys, "argv", argv)
    return aw.parse_args()


def test_default_gen_budget_fits_thinking_models(monkeypatch: pytest.MonkeyPatch) -> None:
    # 2048 was spent entirely on reasoning by thinking arms (hs69.8); the
    # default now matches the coding runner's 32768 budget.
    args = _parse(monkeypatch)
    assert args.gen_max_tokens == 32768
    # A full budget at a slow ~20 t/s must not hit the client timeout.
    assert args.gen_timeout >= args.gen_max_tokens / 20


def test_gen_budget_still_overridable(monkeypatch: pytest.MonkeyPatch) -> None:
    args = _parse(monkeypatch, "--gen-max-tokens", "2048", "--gen-timeout", "300")
    assert (args.gen_max_tokens, args.gen_timeout) == (2048, 300.0)


@pytest.mark.parametrize("reason", ["stop", "length"])
def test_gen_metrics_records_finish_reason(reason: str) -> None:
    resp = _completion()
    resp.choices[0].finish_reason = reason  # type: ignore[assignment]
    assert aw._gen_metrics(resp)["finish_reason"] == reason


def test_main_records_budget_and_truncation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    stop, cut = _completion(), _completion()
    cut.choices[0].finish_reason = "length"
    openai_client = MagicMock()
    openai_client.chat.completions.create.side_effect = [stop, cut]
    samples = [
        SimpleNamespace(task="mcp", id=f"s{i}", turn_idx=0, ground_truth="obs") for i in (1, 2)
    ]
    judge = MagicMock()
    judge.score.return_value = DimensionScores(3, 3, 3, 3, 3)
    monkeypatch.setattr(aw, "OpenAI", MagicMock(return_value=openai_client))
    monkeypatch.setattr(aw, "ClaudeJudge", MagicMock(return_value=judge))
    monkeypatch.setattr(aw, "load_samples", MagicMock(return_value=samples))
    monkeypatch.setattr(aw, "build_messages", MagicMock(return_value=[]))
    monkeypatch.setattr(aw.httpx, "Client", MagicMock())
    _parse(monkeypatch, "--gen-max-tokens", "8192", out=str(tmp_path))

    assert aw.main() == 0

    result = json.loads((tmp_path / "result_agentworld_arm.json").read_text())
    assert result["generation"] == {"max_tokens": 8192, "temperature": 0.6, "timeout_s": 1800.0}
    assert result["n_truncated"] == 1
    assert [r["finish_reason"] for r in result["records"]] == ["stop", "length"]


# --- gpumod-bqt2.3: per-arm recipe sampler (--sampler) ------------------------


def test_config_names_lists_every_registered_sampler() -> None:
    from gpumod.benchmarks.coding import sampler_config

    names = sampler_config.config_names()
    assert "qwen4_thinking" in names
    assert "non_thinking" in names
    assert list(names) == sorted(names)
    for name in names:
        sampler_config.get_config(name)  # every listed name resolves


def _run_main(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *extra: str) -> MagicMock:
    """Run main() on one fake sample; return the fake OpenAI client."""
    openai_client = MagicMock()
    openai_client.chat.completions.create.return_value = _completion()
    judge = MagicMock()
    judge.score.return_value = DimensionScores(3, 3, 3, 3, 3)
    sample = SimpleNamespace(task="mcp", id="s1", turn_idx=0, ground_truth="obs")
    monkeypatch.setattr(aw, "OpenAI", MagicMock(return_value=openai_client))
    monkeypatch.setattr(aw, "ClaudeJudge", MagicMock(return_value=judge))
    monkeypatch.setattr(aw, "load_samples", MagicMock(return_value=[sample]))
    monkeypatch.setattr(aw, "build_messages", MagicMock(return_value=[]))
    monkeypatch.setattr(aw.httpx, "Client", MagicMock())
    _parse(monkeypatch, *extra, out=str(tmp_path))
    assert aw.main() == 0
    return openai_client


def _create_kwargs(client: MagicMock) -> dict[str, Any]:
    call = client.chat.completions.create.call_args
    assert call is not None
    return dict(call.kwargs)


def test_sampler_flag_sends_full_recipe(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    client = _run_main(tmp_path, monkeypatch, "--sampler", "qwen4_thinking")

    kw = _create_kwargs(client)
    assert kw["temperature"] == 1.0
    assert kw["top_p"] == 0.95
    assert kw["presence_penalty"] == 0.0
    assert kw["extra_body"] == {"top_k": 20, "min_p": 0.0}


def test_sampler_sends_repetition_penalty_when_not_default(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    client = _run_main(tmp_path, monkeypatch, "--sampler", "gemma_coding")

    kw = _create_kwargs(client)
    assert kw["temperature"] == 1.0
    assert kw["extra_body"] == {"top_k": 64, "min_p": 0.0, "repetition_penalty": 1.05}


def test_sampler_non_thinking_sends_presence_penalty(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # pi's deciding protocol (pushback 8): NON_THINKING 0.7 / 0.8 / 20 / 0 / pp 1.5.
    client = _run_main(tmp_path, monkeypatch, "--sampler", "non_thinking")

    kw = _create_kwargs(client)
    assert (kw["temperature"], kw["top_p"], kw["presence_penalty"]) == (0.7, 0.8, 1.5)
    assert kw["extra_body"] == {"top_k": 20, "min_p": 0.0}


def test_sampler_and_gen_temp_mutually_exclusive(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit) as exc:
        _parse(monkeypatch, "--sampler", "qwen4_thinking", "--gen-temp", "0.6")
    assert exc.value.code == 2
    assert "not allowed with" in capsys.readouterr().err


def test_unknown_sampler_rejected(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit) as exc:
        _parse(monkeypatch, "--sampler", "no_such_sampler")
    assert exc.value.code == 2
    assert "invalid choice" in capsys.readouterr().err


def test_default_still_temp_0_6_only(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    client = _run_main(tmp_path, monkeypatch)

    kw = _create_kwargs(client)
    assert set(kw) == {"model", "messages", "max_tokens", "temperature"}
    assert kw["temperature"] == 0.6
    result = json.loads((tmp_path / "result_agentworld_arm.json").read_text())
    assert result["generation"]["temperature"] == 0.6
    assert "sampler" not in result["generation"]


def test_gen_temp_alone_still_works(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    client = _run_main(tmp_path, monkeypatch, "--gen-temp", "0.3")

    kw = _create_kwargs(client)
    assert set(kw) == {"model", "messages", "max_tokens", "temperature"}
    assert kw["temperature"] == 0.3


def test_result_records_sampler_name_and_values(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _run_main(tmp_path, monkeypatch, "--sampler", "qwen4_thinking")

    gen = json.loads((tmp_path / "result_agentworld_arm.json").read_text())["generation"]
    assert gen["sampler"] == "qwen4_thinking"
    assert gen["sampler_values"] == {
        "temperature": 1.0,
        "top_p": 0.95,
        "top_k": 20,
        "min_p": 0.0,
        "presence_penalty": 0.0,
    }
    assert gen["temperature"] == 1.0


def test_model_flag_is_sent_for_strata_served_id(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Strata serves the model as qwen4-35b-a3b-balanced (C2 smoke); AW sends --model.
    client = _run_main(
        tmp_path, monkeypatch, "--sampler", "qwen4_thinking", "--model", "qwen4-35b-a3b-balanced"
    )
    assert _create_kwargs(client)["model"] == "qwen4-35b-a3b-balanced"


# ---------------------------------------------------------------------------
# --protocol/--arm in the AgentWorld runner (gpumod-n40t.1)
# ---------------------------------------------------------------------------

from gpumod.benchmarks.coding.grading import GRADER_VERSION  # noqa: E402
from tests.unit.benchmarks.protocol_factory import write_protocol  # noqa: E402

_PROT_ARGS = ["--base-url", "http://localhost:7112/v1"]


def _protocol_argv(
    tmp_path: Path, *extra: str, arm: str = "qwen36-27b", model_name: str | None = None
) -> list[str]:
    path = tmp_path / "protocol.yaml"
    if not path.exists():
        write_protocol(path, stage="secondary", coding=None, decision=None)
    return [
        "run_agentworld_benchmark.py",
        "--model-name",
        model_name or arm,
        "--protocol",
        str(path),
        "--arm",
        arm,
        "--output-dir",
        str(tmp_path),
        *_PROT_ARGS,
        *extra,
    ]


def _derive(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, *extra: str, **overrides: Any) -> Any:
    import yaml as _yaml

    path = tmp_path / "protocol.yaml"
    from tests.unit.benchmarks.protocol_factory import make_protocol

    path.write_text(
        _yaml.safe_dump(
            make_protocol(stage="secondary", coding=None, decision=None, **overrides).model_dump(
                mode="json"
            )
        )
    )
    monkeypatch.chdir(tmp_path)  # the stamp's path is cwd-relative
    monkeypatch.setattr(sys, "argv", _protocol_argv(tmp_path, *extra, model_name="qwen36-27b"))
    args = aw.parse_args()
    parser = aw._build_parser()
    pstamp = aw._apply_protocol(args, parser)
    return args, pstamp


def test_protocol_refuses_gen_temp(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(
        sys, "argv", _protocol_argv(tmp_path, "--gen-temp", "0.6", model_name="qwen36-27b")
    )
    args = aw.parse_args()
    with pytest.raises(SystemExit) as excinfo:
        aw._apply_protocol(args, aw._build_parser())
    assert excinfo.value.code == 2


def test_protocol_model_name_must_equal_arm(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(sys, "argv", _protocol_argv(tmp_path, model_name="some-other-label"))
    args = aw.parse_args()
    with pytest.raises(SystemExit) as excinfo:
        aw._apply_protocol(args, aw._build_parser())
    assert excinfo.value.code == 2


def test_protocol_derives_sampler_sample_and_judge(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    args, pstamp = _derive(
        monkeypatch,
        tmp_path,
        agentworld={
            "sampling": "arm_sampler",
            "sample_per_domain": 2,
            "domains": ("web", "mcp"),
            "gen_max_tokens": 2048,
            "gen_timeout_s": 300,
            "judge_model": "sonnet",
        },
    )
    assert args.sample == 2
    assert args.domains == ["mcp", "web"]
    assert args.gen_max_tokens == 2048
    assert args.gen_timeout == 300.0
    assert args.judge_model == "sonnet"
    # arm_sampler -> the arm's sampler recipe, no temperature override.
    assert args.sampler == "thinking_coding"
    assert args.gen_temp is None
    assert pstamp is not None
    assert pstamp["grader_version"] == GRADER_VERSION


def test_protocol_result_json_carries_stamp(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    openai_client = _protocol_main_harness(monkeypatch)
    monkeypatch.setattr(sys, "argv", _protocol_argv(tmp_path, model_name="qwen36-27b"))
    assert aw.main() == 0
    data = json.loads((tmp_path / "result_agentworld_qwen36-27b.json").read_text())
    assert data["protocol"]["arm"] == "qwen36-27b"
    assert data["protocol"]["grader_version"] == GRADER_VERSION
    assert data["protocol"]["hash"].startswith("sha256:")
    # arm_sampler -> the arm recipe went out.
    kwargs = openai_client.chat.completions.create.call_args.kwargs
    assert kwargs["temperature"] == 0.6
    assert kwargs["extra_body"]["top_k"] == 20


def test_protocol_secondary_fixed_temperature_sends_temperature_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    openai_client = _protocol_main_harness(monkeypatch)
    import yaml as _yaml

    from tests.unit.benchmarks.protocol_factory import make_protocol

    path = tmp_path / "protocol.yaml"
    path.write_text(
        _yaml.safe_dump(
            make_protocol(
                stage="secondary",
                coding=None,
                decision=None,
                agentworld={"sampling": "fixed_temperature", "temperature": 0.6},
            ).model_dump(mode="json")
        )
    )
    monkeypatch.setattr(sys, "argv", _protocol_argv(tmp_path, model_name="qwen36-27b"))
    assert aw.main() == 0
    kwargs = openai_client.chat.completions.create.call_args.kwargs
    # fixed_temperature -> temperature only; no sampler recipe, no extra_body.
    assert kwargs["temperature"] == 0.6
    assert "extra_body" not in kwargs
    assert "top_p" not in kwargs
    data = json.loads((tmp_path / "result_agentworld_qwen36-27b.json").read_text())
    assert data["generation"]["temperature"] == 0.6
    assert "sampler" not in data["generation"]
    assert "protocol" in data


def _protocol_main_harness(monkeypatch: pytest.MonkeyPatch) -> Any:
    """Fake every external dependency of main() (same as test_main_tokenizes...)."""
    clock = _FakeClock()
    resp = _completion()
    created: dict[str, Any] = {}

    def create(**kwargs: Any) -> ChatCompletion:
        created.update(kwargs)
        clock.now += 1.0
        return resp

    sample = SimpleNamespace(task="mcp", id="s1", turn_idx=0, ground_truth="obs")
    judge = MagicMock()
    judge.score.return_value = DimensionScores(3, 3, 3, 3, 3)
    openai_client = MagicMock()
    openai_client.chat.completions.create.side_effect = create
    monkeypatch.setattr(aw, "time", clock)
    monkeypatch.setattr(aw, "OpenAI", MagicMock(return_value=openai_client))
    monkeypatch.setattr(aw, "ClaudeJudge", MagicMock(return_value=judge))
    monkeypatch.setattr(aw, "load_samples", MagicMock(return_value=[sample]))
    monkeypatch.setattr(aw, "build_messages", MagicMock(return_value=[]))
    monkeypatch.setattr(aw, "count_tokens_sync", MagicMock(return_value=None))
    tokenize_http = MagicMock()
    monkeypatch.setattr(aw.httpx, "Client", MagicMock(return_value=tokenize_http))
    return openai_client
