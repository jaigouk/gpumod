"""Hard-suite harness: item sets, pin, client, run loop and CLI (gpumod-t7rl)."""

from __future__ import annotations

import asyncio
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pytest
import yaml

from gpumod.benchmarks.hard import harness
from gpumod.benchmarks.hard.protocol import (
    hard_protocol_hash,
    item_set_sha256,
    load_hard_protocol,
)
from gpumod.benchmarks.hard.results import (
    HardItemResult,
    HardStamp,
    load_hard_results,
    write_hard_results,
)
from gpumod.benchmarks.hard.suite_a import FAMILIES, build_items, item_sha256
from gpumod.benchmarks.hard.suite_c import (
    GENERATOR_VERSION,
    MIN_MODULES,
    ItemDriftError,
    OracleError,
    SuiteCItem,
    TokenCountError,
    generate_haystack,
    haystack_sha256,
)
from gpumod.benchmarks.model_registry import REGISTRY
from gpumod.benchmarks.protocol import BenchProtocol, protocol_hash
from tests.unit.benchmarks.hard.suite_a.fakes import FakeFamily, FakeSandbox

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

INC = "swift-qwen4-35b-gsq-iq3xxs-xhigh"
CHA = "swift-qwen4-35b-gsq-iq3xxs-xhigh-code"  # challenger: the prod code-mode preset
FAKE_FAMILIES = {f: FakeFamily(family_id=f) for f in ("H1", "H2", "H3")}


# --------------------------------------------------------------------------- fakes


@dataclass
class FakeLLM:
    """Harness client fake: generate / count_tokens / close, scripted failures."""

    base_url: str = "http://fake"
    timeout: float = 0.0
    content: str = "no code here"
    raises: list[BaseException | None] = field(default_factory=list)  # per call; None = ok
    always: BaseException | None = None
    calls: list[dict[str, Any]] = field(default_factory=list)
    closed: bool = False
    last_reasoning_content: str = ""
    last_timing: dict[str, Any] | None = None

    async def generate(self, prompt: str, **kwargs: Any) -> str:
        self.calls.append(kwargs)
        if self.always is not None:
            raise self.always
        if self.raises:
            exc = self.raises.pop(0)
            if exc is not None:
                raise exc
        return self.content

    async def count_tokens(self, text: str) -> int | None:
        return math.ceil(len(text) / 3.5)

    async def close(self) -> None:
        self.closed = True


@dataclass
class Factory:
    client: FakeLLM = field(default_factory=FakeLLM)
    made: list[tuple[str, float]] = field(default_factory=list)

    def __call__(self, base_url: str, timeout_s: float) -> FakeLLM:
        self.made.append((base_url, timeout_s))
        self.client.base_url, self.client.timeout = base_url, timeout_s
        return self.client


def _result(key: tuple[str, ...], suite: str = "A", score: float = 1.0) -> HardItemResult:
    total = 6 if suite == "A" else 3
    passed = round(score * total)
    return HardItemResult(
        suite=suite,  # type: ignore[arg-type]
        key=key,
        score=passed / total,
        passed=passed,
        total=total,
        duration_s=1.0,
    )


def _c_item(seed: int, tier: str) -> SuiteCItem:
    return SuiteCItem(
        haystack_seed=seed,
        tier=tier,
        n_modules=MIN_MODULES,
        generator_version=GENERATOR_VERSION,
        prompt_sha256=haystack_sha256(generate_haystack(seed, MIN_MODULES)),
        sized_tokens=100,
        counter="fake",
    )


# --------------------------------------------------------------------------- items


def test_build_suite_a_items_round_robin_order_and_count() -> None:
    items = harness.build_suite_a_items(
        ["H1", "H2", "H3"], seed=0, per_family=2, families=FAKE_FAMILIES
    )
    assert [(i.family_id, i.variant) for i in items] == [
        ("H1", 0),
        ("H2", 0),
        ("H3", 0),
        ("H1", 1),
        ("H2", 1),
        ("H3", 1),
    ]
    assert {i.seed for i in items} == {0}


def test_suite_a_spec_rows_regenerate_identically_and_feed_item_set_sha256() -> None:
    a = harness.build_suite_a_items(["H1", "H2"], seed=3, per_family=2, families=FAKE_FAMILIES)
    b = harness.build_suite_a_items(["H1", "H2"], seed=3, per_family=2, families=FAKE_FAMILIES)
    rows = [harness.suite_a_spec(i) for i in a]
    assert rows == [harness.suite_a_spec(i) for i in b]
    assert rows[0] == {
        "family": "H1",
        "variant": 0,
        "seed": 3,
        "item_sha256": item_sha256(a[0]),
    }
    assert item_set_sha256(rows) == item_set_sha256(list(reversed(rows)))


def test_write_and_load_item_set_round_trip_returns_hash(tmp_path: Path) -> None:
    rows = [harness.suite_a_spec(i) for i in build_items("H2", seed=0, count=2)]
    sha = harness.write_item_set(tmp_path / "items_A.json", "A", rows)
    assert sha == item_set_sha256(rows)
    assert harness.load_item_set(tmp_path / "items_A.json") == ("A", rows)
    data = json.loads((tmp_path / "items_A.json").read_text())
    data["items"][0]["variant"] = 9  # content edited, stored hash stale
    (tmp_path / "items_A.json").write_text(json.dumps(data))
    with pytest.raises(harness.HarnessError, match="item_set_sha256"):
        harness.load_item_set(tmp_path / "items_A.json")


def test_materialize_suite_a_detects_item_drift() -> None:
    rows = [harness.suite_a_spec(i) for i in build_items("H2", seed=0, count=2)]
    items = harness.materialize_suite_a(rows)
    assert [harness.suite_a_spec(i) for i in items] == rows
    rows[1] = {**rows[1], "item_sha256": "sha256:" + "0" * 64}
    with pytest.raises(harness.HarnessError, match="drift"):
        harness.materialize_suite_a(rows)


# --------------------------------------------------------------------------- protocols


def _parent_dict() -> dict[str, Any]:
    return {
        "schema_version": 1,
        "name": "t7rl-test",
        "stage": "secondary",
        "incumbent": INC,
        "arms": [
            {"id": INC, "engine": "llamacpp", "sampler": "qwen4_thinking"},
            {"id": CHA, "engine": "llamacpp", "sampler": "qwen4_thinking"},
        ],
        "coding": None,
        "agentworld": {},
        "grader_version": "fence-v2",
        "decision": None,
    }


def _hard_dict(parent_hash: str, a_sha: str, c_sha: str, c_seeds: Sequence[int]) -> dict[str, Any]:
    return {
        "schema_version": 1,
        "name": "t7rl-test-hard",
        "suite_version": 1,
        "parent_protocol_hash": parent_hash,
        "arms": [INC, CHA],
        "suites": [
            {
                "id": "A",
                "item_set_sha256": a_sha,
                "seeds": [0],
                "max_tokens": 1234,
                "timeout_s": 700.0,
                "ctx_tiers": [],
                "grader_version": "fence-v2+multifile-v1",
            },
            {
                "id": "C",
                "item_set_sha256": c_sha,
                "seeds": list(c_seeds),
                "max_tokens": 8192,
                "timeout_s": 650.0,
                "ctx_tiers": [65536, 131072, 204800],
                "grader_version": "int-answer-v1",
            },
        ],
    }


@dataclass
class Setup:
    parent: Path
    hard: Path
    items_a: Path
    items_c: Path
    a_rows: list[dict[str, Any]]
    c_rows: list[dict[str, Any]]


def _setup(
    root: Path,
    *,
    pin_c: bool = True,
    a_count: int = 2,
    c_items: Sequence[SuiteCItem] | None = None,
) -> Setup:
    """Relative-path protocol set under the cwd (``root`` is the cwd)."""
    a_rows = [harness.suite_a_spec(i) for i in build_items("H2", seed=0, count=a_count)]
    c_list = (
        list(c_items) if c_items is not None else [_c_item(1000, "64k"), _c_item(1002, "200k")]
    )
    c_rows = [i.model_dump(mode="json") for i in c_list]
    d = Path("pd")
    (root / d).mkdir(exist_ok=True)
    parent = d / "protocol.yaml"
    (root / parent).write_text(yaml.safe_dump(_parent_dict(), sort_keys=False))
    ph = protocol_hash(BenchProtocol.model_validate(_parent_dict()))
    a_sha = harness.write_item_set(root / d / "items_A.json", "A", a_rows)
    c_sha = harness.write_item_set(root / d / "items_C.json", "C", c_rows)
    hard = d / "hard_protocol.yaml"
    seeds = sorted({int(r["haystack_seed"]) for r in c_rows})
    (root / hard).write_text(
        yaml.safe_dump(
            _hard_dict(ph, a_sha, c_sha if pin_c else harness.PLACEHOLDER_SHA, seeds),
            sort_keys=False,
        )
    )
    return Setup(parent, hard, d / "items_A.json", d / "items_C.json", a_rows, c_rows)


@pytest.mark.parametrize("what", ["hash", "seed", "tier", "placeholder"])
def test_verify_item_set_refuses_hash_or_seed_mismatch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, what: str
) -> None:
    monkeypatch.chdir(tmp_path)
    s = _setup(tmp_path, pin_c=what != "placeholder")
    p = load_hard_protocol(s.hard)
    harness.verify_item_set(p, "A", s.a_rows)
    if what != "placeholder":
        harness.verify_item_set(p, "C", s.c_rows)
    rows = list(s.c_rows)
    suite: Any = "C"
    if what == "hash":
        suite, rows = "A", s.a_rows[:1]
    elif what == "seed":
        p = p.model_copy(
            update={"suites": (p.suites[0], p.suites[1].model_copy(update={"seeds": (1000, 7)}))}
        )
    elif what == "tier":
        p = p.model_copy(
            update={
                "suites": (p.suites[0], p.suites[1].model_copy(update={"ctx_tiers": (65536,)}))
            }
        )
    with pytest.raises(harness.HarnessError):
        harness.verify_item_set(p, suite, rows)


_HARD_TEXT = """schema_version: 1
name: pin-test
suite_version: 1
parent_protocol_hash: sha256:{p}
arms: [{inc}, {cha}]
suites:
  - id: A
    item_set_sha256: sha256:{a}
    seeds: [0]
    max_tokens: 32768
    timeout_s: 900
    ctx_tiers: []
    grader_version: fence-v2+multifile-v1
  # suite C is pinned in-window
  - id: C
    item_set_sha256: {c}
    seeds: [1000, 1001]
    max_tokens: 8192
    timeout_s: 900
    ctx_tiers: [65536, 131072]
    grader_version: int-answer-v1
notes: keep me
"""


def _pin_text(c: str) -> str:
    return _HARD_TEXT.format(p="1" * 64, inc=INC, cha=CHA, a="2" * 64, c=c)


def test_pin_item_hash_replaces_placeholder_line_only(tmp_path: Path) -> None:
    f = tmp_path / "hard.yaml"
    f.write_text(_pin_text(harness.PLACEHOLDER_SHA))
    new = "sha256:" + "3" * 64
    harness.pin_item_hash(f, "C", new)
    assert f.read_text() == _pin_text(new)
    assert load_hard_protocol(f).suites[1].item_set_sha256 == new


def test_pin_item_hash_refuses_when_not_placeholder(tmp_path: Path) -> None:
    f = tmp_path / "hard.yaml"
    f.write_text(_pin_text("sha256:" + "4" * 64))
    before = f.read_text()
    with pytest.raises(harness.HarnessError, match="placeholder"):
        harness.pin_item_hash(f, "C", "sha256:" + "3" * 64)
    with pytest.raises(harness.HarnessError, match="placeholder"):
        harness.pin_item_hash(f, "A", "sha256:" + "3" * 64)
    with pytest.raises(harness.HarnessError):
        harness.pin_item_hash(f, "C", "sha256:nothex")
    assert f.read_text() == before


# --------------------------------------------------------------------------- client / arm


@pytest.mark.parametrize("timeout", [120.0, 599.9])
def test_make_client_rejects_timeout_below_600(timeout: float) -> None:
    with pytest.raises(ValueError, match="600"):
        harness.make_client("http://127.0.0.1:1", timeout)


def test_default_timeout_is_at_least_600() -> None:
    assert harness.DEFAULT_TIMEOUT_S >= harness.MIN_TIMEOUT_S == 600.0
    client = harness.make_client("http://127.0.0.1:1")
    assert client.timeout >= 600.0
    asyncio.run(client.close())


def test_default_base_url_uses_registry_port() -> None:
    assert harness.default_base_url(CHA) == "http://127.0.0.1:7145"
    assert harness.default_base_url(INC) == f"http://127.0.0.1:{REGISTRY[INC].port}"


def test_sampler_kwargs_come_from_registry() -> None:
    assert harness.sampler_kwargs(CHA) == REGISTRY[CHA].sampler.to_dict()
    assert harness.sampler_kwargs(CHA)["temperature"] == 1.0


def test_fitting_items_drops_tiers_that_do_not_fit_ctx() -> None:
    items = [_c_item(1, "64k"), _c_item(2, "128k"), _c_item(3, "200k")]
    kept = harness.fitting_items(items, 163840, 8192)
    assert [i.tier for i in kept] == ["64k", "128k"]
    assert [i.tier for i in harness.fitting_items(items, 262144, 8192)] == ["64k", "128k", "200k"]


def test_build_suite_c_items_interleaves_tiers_with_disjoint_seeds() -> None:
    @dataclass
    class Counter:
        label: str = "fake-counter"

        async def count(self, text: str) -> int:
            return math.ceil(len(text) / 3.5)

    items = asyncio.run(
        harness.build_suite_c_items(["64k", "128k"], 2, first_seed=1000, counter=Counter())
    )
    assert [(i.haystack_seed, i.tier) for i in items] == [
        (1000, "64k"),
        (1002, "128k"),
        (1001, "64k"),
        (1003, "128k"),
    ]
    assert {i.counter for i in items} == {"fake-counter"}


# --------------------------------------------------------------------------- run loop


Key = tuple[str, ...]


@dataclass
class Loop:
    checkpoints: list[list[Key]] = field(default_factory=list)
    log: list[harness.ItemLogRow] = field(default_factory=list)

    def checkpoint(self, records: Sequence[HardItemResult]) -> None:
        self.checkpoints.append([r.key for r in records])


def _keys(n: int) -> list[Key]:
    return [("H1", str(i)) for i in range(n)]


def _run(
    keys: Sequence[Key],
    run_one: Callable[[Key], Any],
    loop: Loop,
    *,
    existing: dict[Key, HardItemResult] | None = None,
    max_wall_s: float | None = None,
    clock: Callable[[], float] | None = None,
) -> harness.RunReport:
    kwargs: dict[str, Any] = {}
    if clock is not None:
        kwargs["clock"] = clock
    return asyncio.run(
        harness.run_suite(
            keys,
            key_of=lambda k: k,
            run_one=run_one,
            existing=existing or {},
            checkpoint=loop.checkpoint,
            log=loop.log.append,
            max_wall_s=max_wall_s,
            **kwargs,
        )
    )


def test_run_suite_checkpoints_after_every_record() -> None:
    loop = Loop()

    async def ok(k: Key) -> HardItemResult:
        return _result(k)

    report = _run(_keys(3), ok, loop)
    assert loop.checkpoints == [_keys(1), _keys(2), _keys(3)]
    assert report == harness.RunReport(written=3, infra_errors=0, not_run=0, aborted=False)
    assert [r.status for r in loop.log] == ["written"] * 3


def test_run_suite_keeps_model_failure_record_with_error() -> None:
    loop = Loop()

    async def fail(k: Key) -> HardItemResult:
        return _result(k, score=0.0).model_copy(update={"error": "generation timeout"})

    report = _run(_keys(1), fail, loop)
    assert report.written == 1
    assert loop.checkpoints == [_keys(1)]
    assert loop.log[0].status == "written"
    assert loop.log[0].message == "generation timeout"


@pytest.mark.parametrize(
    "exc",
    [
        ConnectionError("refused"),
        json.JSONDecodeError("Expecting value", "<html>502</html>", 0),
        OracleError("oracle"),
        ItemDriftError("drift"),
        TokenCountError("count"),
    ],
)
def test_run_suite_infra_error_writes_no_record_and_logs_it(exc: BaseException) -> None:
    assert isinstance(exc, harness.INFRA_ERRORS)
    loop = Loop()

    async def run_one(k: Key) -> HardItemResult:
        if k == ("H1", "0"):
            raise exc
        return _result(k)

    report = _run(_keys(2), run_one, loop)
    assert report == harness.RunReport(written=1, infra_errors=1, not_run=0, aborted=False)
    assert loop.checkpoints == [[("H1", "1")]]
    row = loop.log[0]
    assert (row.key, row.status, row.error_type) == (
        ("H1", "0"),
        "infra_error",
        type(exc).__name__,
    )


def test_run_suite_aborts_after_three_consecutive_connection_errors() -> None:
    loop = Loop()
    seen: list[Key] = []

    async def run_one(k: Key) -> HardItemResult:
        seen.append(k)
        if k == ("H1", "0"):
            return _result(k)
        raise ConnectionError("down")

    with pytest.raises(harness.HarnessAbort) as ei:
        _run(_keys(6), run_one, loop)
    assert harness.MAX_CONSECUTIVE_INFRA == 3
    assert seen == _keys(4)  # one ok, then three refused; the 5th is never tried
    assert ei.value.report == harness.RunReport(written=1, infra_errors=3, not_run=0, aborted=True)
    assert loop.checkpoints[-1] == [("H1", "0")]


def test_run_suite_connection_error_streak_resets_on_success() -> None:
    loop = Loop()
    plan = iter(["c", "c", "ok", "c", "c", "ok"])

    async def run_one(k: Key) -> HardItemResult:
        if next(plan) == "c":
            raise ConnectionError("blip")
        return _result(k)

    report = _run(_keys(6), run_one, loop)
    assert report == harness.RunReport(written=2, infra_errors=4, not_run=0, aborted=False)


def test_run_suite_unexpected_exception_propagates_after_checkpoint() -> None:
    loop = Loop()

    async def run_one(k: Key) -> HardItemResult:
        if k == ("H1", "1"):
            raise KeyError("bug")
        return _result(k)

    with pytest.raises(KeyError):
        _run(_keys(3), run_one, loop)
    assert loop.checkpoints[-1] == [("H1", "0")]
    assert len(loop.checkpoints) == 2  # once per record, once more before propagating


def test_run_suite_resume_skips_existing_keys() -> None:
    loop = Loop()
    seen: list[Key] = []

    async def run_one(k: Key) -> HardItemResult:
        seen.append(k)
        return _result(k)

    existing = {("H1", "0"): _result(("H1", "0"), score=0.5)}
    report = _run(_keys(3), run_one, loop, existing=existing)
    assert seen == [("H1", "1"), ("H1", "2")]
    assert report.written == 2
    assert loop.checkpoints[-1] == _keys(3)  # existing record kept in every checkpoint


def test_run_suite_logs_not_run_after_max_wall() -> None:
    loop = Loop()
    now = [0.0]

    async def run_one(k: Key) -> HardItemResult:
        now[0] += 40.0
        return _result(k)

    report = _run(_keys(5), run_one, loop, max_wall_s=100.0, clock=lambda: now[0])
    # t=0 run, t=40 run, t=80 run, t=120 >= 100 -> two not_run
    assert report == harness.RunReport(written=3, infra_errors=0, not_run=2, aborted=False)
    assert [r.status for r in loop.log] == ["written"] * 3 + ["not_run"] * 2
    assert loop.checkpoints[-1] == _keys(3)  # nothing imputed


# --------------------------------------------------------------------------- CLI


def _run_args(s: Setup, arm: str, suite: str, *extra: str) -> list[str]:
    items = s.items_a if suite == "A" else s.items_c
    return [
        "run",
        "--hard-protocol",
        str(s.hard),
        "--parent",
        str(s.parent),
        "--arm",
        arm,
        "--suite",
        suite,
        "--items",
        str(items),
        "--bench-dir",
        "bench",
        *extra,
    ]


def _runlog(suite: str, arm: str) -> list[dict[str, Any]]:
    text = Path(f"bench/hard/runlog_{suite}_{arm}.jsonl").read_text()
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def test_cli_run_suite_a_writes_stamped_hard_file_and_runlog(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(tmp_path)
    s = _setup(tmp_path)
    fac = Factory()
    sandbox = FakeSandbox(n_pass=2)
    rc = harness.main(_run_args(s, CHA, "A"), client_factory=fac, sandbox=sandbox)
    assert rc == 0
    out = capsys.readouterr().out.strip().splitlines()[-1]
    assert out == f"wrote bench/hard/hard_A_{CHA}.json written=2 infra_error=0 not_run=0"
    p = load_hard_protocol(s.hard)
    res = load_hard_results(
        Path("bench/hard"),
        expected_hard_hash=hard_protocol_hash(p),
        expected_parent_hash=p.parent_protocol_hash,
    )
    f = res.files[("A", CHA)]
    assert f.hard_protocol.path == str(s.hard)
    assert [i.key for i in f.items] == [("H2", "0"), ("H2", "1")]
    assert all(i.passed == 2 for i in f.items)
    # sampler from REGISTRY plus the suite spec's max_tokens
    assert fac.client.calls[0] == {**REGISTRY[CHA].sampler.to_dict(), "max_tokens": 1234}
    assert fac.client.closed
    assert Path(f"bench/hard/artifacts/{CHA}/v000/H2_response.txt").is_file()
    rows = _runlog("A", CHA)
    assert [(r["key"], r["status"]) for r in rows] == [
        (["H2", "0"], "written"),
        (["H2", "1"], "written"),
    ]


def test_cli_run_suite_c_passes_max_tokens_sampler_and_spec_timeout_and_requires_ctx_size(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(tmp_path)
    s = _setup(tmp_path)
    fac = Factory(FakeLLM(content="ANSWER: 1"))
    assert harness.main(_run_args(s, CHA, "C"), client_factory=fac) == 2  # --ctx-size missing
    assert fac.made == []
    rc = harness.main(_run_args(s, CHA, "C", "--ctx-size", "163840"), client_factory=fac)
    assert rc == 0
    out = capsys.readouterr().out
    assert "tier not run: 200k" in out
    res = load_hard_results(Path("bench/hard"))
    items = res.files[("C", CHA)].items
    assert [i.key for i in items] == [("1000", "64k")]  # the 200k item does not fit 163840
    assert items[0].meta["max_tokens"] == 8192
    assert items[0].meta["timeout_s"] == 650.0  # spec.timeout_s reaches run_item
    for call in fac.client.calls:
        assert call["max_tokens"] == 8192
        assert call["cache_prompt"] is True
        assert call["temperature"] == REGISTRY[CHA].sampler.temperature
    assert len(fac.client.calls) == 3


def test_cli_client_transport_timeout_exceeds_spec_timeout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    s = _setup(tmp_path)
    fac = Factory()
    assert harness.main(_run_args(s, CHA, "A"), client_factory=fac, sandbox=FakeSandbox()) == 0
    assert fac.made == [("http://127.0.0.1:7145", 700.0 + harness.TRANSPORT_MARGIN_S)]
    # --timeout may only raise the spec value
    fac2 = Factory()
    args = _run_args(s, INC, "A", "--timeout", "800", "--base-url", "http://h:1")
    assert harness.main(args, client_factory=fac2, sandbox=FakeSandbox()) == 0
    assert fac2.made == [("http://h:1", 800.0 + harness.TRANSPORT_MARGIN_S)]
    fac3 = Factory()
    args = _run_args(s, INC, "A", "--timeout", "100", "--resume")
    assert harness.main(args, client_factory=fac3, sandbox=FakeSandbox()) == 2
    assert fac3.made == []


def test_cli_run_refuses_existing_results_without_resume(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    s = _setup(tmp_path)
    assert (
        harness.main(_run_args(s, CHA, "A"), client_factory=Factory(), sandbox=FakeSandbox()) == 0
    )
    fac = Factory()
    assert harness.main(_run_args(s, CHA, "A"), client_factory=fac, sandbox=FakeSandbox()) == 2
    assert fac.made == []
    fac = Factory()
    rc = harness.main(
        _run_args(s, CHA, "A", "--resume"), client_factory=fac, sandbox=FakeSandbox()
    )
    assert rc == 0
    assert fac.client.calls == []  # everything already present


def test_cli_run_resume_refuses_results_from_another_protocol(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    s = _setup(tmp_path)
    stale = HardStamp(
        hash="sha256:" + "9" * 64,
        parent_protocol_hash="sha256:" + "8" * 64,
        path=str(s.hard),
        arm=INC,
        suite="A",
    )
    write_hard_results(Path("bench/hard"), stale, [_result(("H2", "0"))])
    fac = Factory()
    rc = harness.main(
        _run_args(s, CHA, "A", "--resume"), client_factory=fac, sandbox=FakeSandbox()
    )
    assert rc == 2
    assert fac.made == []


def test_cli_run_refuses_arm_not_in_protocol(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    s = _setup(tmp_path)
    other = next(a for a in REGISTRY if a not in (INC, CHA))
    fac = Factory()
    assert harness.main(_run_args(s, other, "A"), client_factory=fac) == 2
    assert fac.made == []


def test_cli_run_refuses_parent_hash_mismatch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    s = _setup(tmp_path)
    d = _parent_dict()
    d["grader_version"] = "fence-v1"  # hashed field changed after the hard protocol was pinned
    s.parent.write_text(yaml.safe_dump(d, sort_keys=False))
    fac = Factory()
    assert harness.main(_run_args(s, CHA, "A"), client_factory=fac) == 2
    assert fac.made == []


def test_cli_run_refuses_unpinned_suite_c(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    s = _setup(tmp_path, pin_c=False)
    fac = Factory()
    assert harness.main(_run_args(s, CHA, "C", "--ctx-size", "163840"), client_factory=fac) == 2
    assert fac.made == []


def test_cli_run_closes_client_on_abort(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(tmp_path)
    s = _setup(tmp_path, a_count=4)
    fac = Factory(FakeLLM(always=ConnectionError("Cannot connect")))
    assert harness.main(_run_args(s, CHA, "A"), client_factory=fac, sandbox=FakeSandbox()) == 1
    assert fac.client.closed
    assert len(fac.client.calls) == 3
    assert capsys.readouterr().out.strip().splitlines()[-1].startswith("aborted ")
    assert [r["status"] for r in _runlog("A", CHA)] == ["infra_error"] * 3


def test_runlog_messages_have_no_home_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    s = _setup(tmp_path)
    home = str(Path.home())
    long_tail = "x" * 1000
    fac = Factory(
        FakeLLM(raises=[ConnectionError(f"{home}/.cache/sock refused {long_tail}"), None])
    )
    assert harness.main(_run_args(s, CHA, "A"), client_factory=fac, sandbox=FakeSandbox()) == 0
    text = Path(f"bench/hard/runlog_A_{CHA}.jsonl").read_text()
    assert home not in text
    row = _runlog("A", CHA)[0]
    assert row["status"] == "infra_error"
    assert row["error_type"] == "ConnectionError"
    assert row["message"].startswith("~/.cache/sock refused")
    assert len(row["message"]) <= 300


def test_cli_verify_results_counts_paired_keys_per_suite(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(tmp_path)
    s = _setup(tmp_path)
    p = load_hard_protocol(s.hard)
    hh = hard_protocol_hash(p)
    hard = Path("bench/hard")
    for arm in (INC, CHA):
        a_keys = [("H2", "0"), ("H2", "1")]
        c_keys = [("1000", "64k"), ("1001", "64k")] if arm == INC else [("1000", "64k")]
        for suite, keys in (("A", a_keys), ("C", c_keys)):
            st = HardStamp(
                hash=hh,
                parent_protocol_hash=p.parent_protocol_hash,
                path=str(s.hard),
                arm=arm,
                suite=suite,  # type: ignore[arg-type]
            )
            write_hard_results(hard, st, [_result(k, suite) for k in keys])
    base = ["verify", "--hard-protocol", str(s.hard), "--parent", str(s.parent)]
    base += ["--results", str(hard), "--incumbent", INC, "--challenger", CHA]
    assert harness.main([*base, "--min-paired", "1"]) == 0
    assert capsys.readouterr().out.strip().splitlines()[-1] == "verify ok"
    # suite C pairs only one key (1001 missing for the challenger): 2 is not met
    assert harness.main([*base, "--min-paired", "2"]) == 1
    out = capsys.readouterr().out
    assert "suite C: paired 1" in out


def test_cli_verify_items_regenerate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(tmp_path)
    s = _setup(tmp_path)
    base = ["verify", "--hard-protocol", str(s.hard), "--parent", str(s.parent)]
    args = [*base, "--suite", "A", "--items", str(s.items_a), "--regenerate"]
    assert harness.main(args) == 0
    assert capsys.readouterr().out.strip().splitlines()[-1] == "verify ok"
    assert set(FAMILIES) >= {"H2"}


def test_cli_items_suite_a_then_pin_suite_c(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(tmp_path)
    args = ["items", "--suite", "A", "--families", "H1,H2", "--per-family", "2", "--seed", "0"]
    assert harness.main([*args, "--out", "a.json"]) == 0
    suite, rows = harness.load_item_set(Path("a.json"))
    assert suite == "A"
    assert [(r["family"], r["variant"]) for r in rows] == [
        ("H1", 0),
        ("H2", 0),
        ("H1", 1),
        ("H2", 1),
    ]
    assert capsys.readouterr().out.strip().splitlines()[-1] == (
        f"item_set_sha256 {item_set_sha256(rows)}"
    )
    assert harness.main([*args, "--out", "a.json"]) == 2  # never overwrites a frozen set

    s = _setup(tmp_path, pin_c=False, c_items=[])
    fac = Factory()
    c_args = ["items", "--suite", "C", "--tiers", "64k", "--per-tier", "1", "--first-seed", "1000"]
    c_args += ["--counter", "server", "--base-url", "http://127.0.0.1:7145", "--out", "c.json"]
    # the test hard protocol lists suite C seeds [] -> rewrite with the seed we size
    text = s.hard.read_text().replace("seeds: []", "seeds:\n  - 1000")
    s.hard.write_text(text)
    assert harness.main(c_args, client_factory=fac) == 0
    assert fac.made == [("http://127.0.0.1:7145", harness.DEFAULT_TIMEOUT_S)]
    assert fac.client.closed
    _, c_rows = harness.load_item_set(Path("c.json"))
    assert c_rows[0]["counter"] == "server"
    pin = ["pin", "--hard-protocol", str(s.hard), "--suite", "C", "--items", "c.json"]
    assert harness.main(pin) == 0
    assert load_hard_protocol(s.hard).suites[1].item_set_sha256 == item_set_sha256(c_rows)
    assert harness.main(pin) == 2  # once only
