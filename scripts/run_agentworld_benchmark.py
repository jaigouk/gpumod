#!/usr/bin/env python
"""Run the AgentWorldBench world-modeling eval (gpumod-kpmq.1).

Two-phase, per sample: the model-under-test (served via gpumod, OpenAI-compatible)
predicts the next environment observation; Claude (`claude -p`, subscription, no API key)
judges it against the ground truth on five dimensions. Aggregates per-domain + overall
and saves a result JSON.

Prereqs: the model is already serving (e.g. `gpumod service start gemma4-e2b-qat-q2`)
and the `claude` CLI is logged in (`claude login`). Example:

  uv run python scripts/run_agentworld_benchmark.py \
      --model-name gemma4-e2b-qat-q2 --base-url http://localhost:7112/v1 \
      --sample 2 --output-dir docs/benchmarks/20260625_agentworld_worldmodel/

``--sampler <sampler_config name>`` (gpumod-bqt2.3) sends that arm's full recipe
instead of the temperature-only default; it excludes ``--gen-temp``.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections.abc import Callable
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
from openai import OpenAI

from gpumod.benchmarks.agentworld.dataset import DOMAINS, load_samples
from gpumod.benchmarks.agentworld.judge import ClaudeJudge
from gpumod.benchmarks.agentworld.prompt import build_messages
from gpumod.benchmarks.agentworld.scorer import DimensionScores, aggregate
from gpumod.benchmarks.coding.sampler_config import config_names, get_config
from gpumod.benchmarks.llama_server import count_tokens_sync, usage_reasoning_tokens
from gpumod.benchmarks.normalizers import TextAnswerNormalizer
from gpumod.benchmarks.protocol import (
    ArmProtocol,
    BenchProtocol,
    load_protocol,
)
from gpumod.benchmarks.protocol import (
    arm as protocol_arm,
)
from gpumod.benchmarks.protocol import (
    stamp as protocol_stamp,
)

DEFAULT_GEN_TEMP = 0.6
# OpenAI SDK keyword arguments; every other sampler key goes in ``extra_body``.
_OPENAI_SAMPLER_KWARGS = frozenset({"temperature", "top_p", "presence_penalty"})


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="AgentWorldBench world-modeling eval")
    p.add_argument("--model-name", required=True, help="label for the model-under-test")
    p.add_argument(
        "--base-url",
        required=True,
        help="OpenAI-compatible URL of the served model, e.g. http://localhost:7112/v1",
    )
    # gpumod-n40t.1: --protocol PATH --arm ID derives every generation knob.
    p.add_argument(
        "--protocol", type=Path, default=None, help="BenchProtocol YAML (with --arm ID)"
    )
    p.add_argument("--arm", default=None, help="Arm id in --protocol")
    p.add_argument("--model", default="local", help="model name sent to the served endpoint")
    p.add_argument(
        "--sample", type=int, default=None, help="max samples per domain (default: all)"
    )
    p.add_argument("--domains", nargs="*", default=None, help=f"subset of {DOMAINS}")
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument(
        "--judge-model",
        default=None,
        help="claude -p --model (default: opus / CLAUDE_JUDGE_MODEL)",
    )
    # gpumod-bqt2.3: --sampler sends an arm's full recipe (the deciding protocol);
    # --gen-temp alone is the q545 protocol. Neither -> temperature 0.6 only.
    sampling = p.add_mutually_exclusive_group()
    sampling.add_argument(
        "--gen-temp",
        type=float,
        default=None,
        help=f"temperature only (default {DEFAULT_GEN_TEMP} when --sampler is not given)",
    )
    sampling.add_argument(
        "--sampler",
        choices=config_names(),
        default=None,
        help="send this sampler_config recipe (top_k/min_p/repetition_penalty via extra_body)",
    )
    # gpumod-8d9n: 2048 was spent entirely on reasoning by thinking arms; match
    # the coding runner's 32768 budget, with a timeout that covers it at ~20 t/s.
    p.add_argument("--gen-max-tokens", type=int, default=32768)
    p.add_argument("--gen-timeout", type=float, default=1800.0)
    return p


def parse_args() -> argparse.Namespace:
    p = _build_parser()
    args = p.parse_args()
    if args.protocol is not None and args.arm is None:
        p.error("--arm is required with --protocol")
    if args.arm is not None and args.protocol is None:
        p.error("--arm is only valid with --protocol")
    return args


def _apply_protocol(
    args: argparse.Namespace, parser: argparse.ArgumentParser
) -> dict[str, str] | None:
    """Derive every generation knob from ``--protocol`` (gpumod-n40t.1).

    ``--gen-temp`` is refused outright; every other flag is refused only when
    it disagrees with the protocol. Returns the result-JSON protocol stamp,
    or ``None`` when the run is protocol-less.
    """
    if args.protocol is None:
        return None
    refuse = parser.error
    try:
        protocol: BenchProtocol = load_protocol(args.protocol)
        a: ArmProtocol = protocol_arm(protocol, args.arm)
    except (OSError, ValueError) as exc:
        refuse(f"--protocol {args.protocol}: {exc}")
    awp = protocol.agentworld
    if args.gen_temp is not None:
        refuse("--gen-temp is refused with --protocol (the protocol owns sampling)")
    if args.model_name != a.id:
        refuse(f"--model-name {args.model_name!r} must equal the arm id {a.id!r}")
    if args.sampler is not None and args.sampler != a.sampler:
        refuse(f"--sampler {args.sampler!r} conflicts with the arm sampler {a.sampler!r}")
    if args.sample is not None and args.sample != awp.sample_per_domain:
        refuse(f"--sample {args.sample} conflicts with the protocol ({awp.sample_per_domain})")
    if args.domains is not None and tuple(args.domains) != awp.domains:
        refuse(f"--domains {args.domains} conflicts with the protocol ({awp.domains})")
    if args.gen_max_tokens not in (awp.gen_max_tokens, 32768):
        refuse(
            f"--gen-max-tokens {args.gen_max_tokens} conflicts with the protocol "
            f"({awp.gen_max_tokens})"
        )
    if args.gen_timeout not in (awp.gen_timeout_s, 1800.0):
        refuse(
            f"--gen-timeout {args.gen_timeout} conflicts with the protocol "
            f"({awp.gen_timeout_s})"
        )
    if args.judge_model is not None and args.judge_model != awp.judge_model:
        refuse(
            f"--judge-model {args.judge_model!r} conflicts with the protocol "
            f"({awp.judge_model!r})"
        )
    args.sample = awp.sample_per_domain
    args.domains = list(awp.domains) if awp.domains is not None else None
    args.gen_max_tokens = awp.gen_max_tokens
    args.gen_timeout = awp.gen_timeout_s
    args.judge_model = awp.judge_model
    if awp.sampling == "arm_sampler":
        args.sampler = a.sampler
        args.gen_temp = None
    else:
        args.sampler = None
        args.gen_temp = awp.temperature
    return protocol_stamp(protocol, args.protocol, a.id)


def _sampling_kwargs(args: argparse.Namespace) -> dict[str, Any]:
    """Sampler kwargs for ``chat.completions.create`` (gpumod-bqt2.3).

    ``--sampler NAME`` sends the recipe's ``to_dict(exclude_defaults=True)``:
    temperature/top_p/presence_penalty as OpenAI kwargs; top_k/min_p (and
    repetition_penalty when not 1.0) in ``extra_body``, which llama-server reads
    from the request body. Otherwise only ``temperature`` is sent.
    """
    if args.sampler is None:
        temp = DEFAULT_GEN_TEMP if args.gen_temp is None else args.gen_temp
        return {"temperature": temp}
    values = get_config(args.sampler).to_dict(exclude_defaults=True)
    kwargs = {k: v for k, v in values.items() if k in _OPENAI_SAMPLER_KWARGS}
    kwargs["extra_body"] = {k: v for k, v in values.items() if k not in _OPENAI_SAMPLER_KWARGS}
    return kwargs


def _generation_block(args: argparse.Namespace, sampling: dict[str, Any]) -> dict[str, Any]:
    """The result JSON's ``generation`` block; sampler keys only when ``--sampler`` is set."""
    block: dict[str, Any] = {
        "max_tokens": args.gen_max_tokens,
        "temperature": sampling["temperature"],
        "timeout_s": args.gen_timeout,
    }
    if args.sampler is not None:
        block["sampler"] = args.sampler
        block["sampler_values"] = get_config(args.sampler).to_dict(exclude_defaults=True)
    return block


def _gen_metrics(resp: Any) -> dict[str, Any]:
    """Per-request token/timing metrics from an OpenAI ``ChatCompletion`` (gpumod-hs69.6).

    ``usage`` is standard OpenAI; ``timings`` is llama-server's non-standard
    block, reachable via ``model_extra`` because the SDK model is
    ``extra='allow'``. Every field is ``None`` when the server omits it
    (``draft_*`` are absent on non-speculative runs; ``reasoning_tokens`` is
    vLLM-only). The raw ``prompt_n``/``prompt_ms``/``predicted_n``/
    ``predicted_ms`` are kept so throughput can be token-weighted later.
    A malformed (non-dict) ``timings`` is ignored rather than raising.
    """
    usage = resp.usage.model_dump() if resp.usage is not None else None
    raw_timings = (resp.model_extra or {}).get("timings")
    timings: dict[str, Any] = raw_timings if isinstance(raw_timings, dict) else {}
    return {
        "finish_reason": resp.choices[0].finish_reason if resp.choices else None,
        "prompt_tokens": usage.get("prompt_tokens") if usage else None,
        "completion_tokens": usage.get("completion_tokens") if usage else None,
        "reasoning_tokens": usage_reasoning_tokens(usage),
        "prompt_n": timings.get("prompt_n"),
        "prompt_ms": timings.get("prompt_ms"),
        "predicted_n": timings.get("predicted_n"),
        "predicted_ms": timings.get("predicted_ms"),
        "prompt_per_second": timings.get("prompt_per_second"),
        "predicted_per_second": timings.get("predicted_per_second"),
        "draft_n": timings.get("draft_n"),
        "draft_n_accepted": timings.get("draft_n_accepted"),
    }


def _server_root(base_url: str) -> str:
    """Server root from the OpenAI-compatible URL (gpumod-hs69.20).

    ``/tokenize`` lives at the server root, not under ``/v1``. Keeps scheme,
    host and any path prefix (e.g. behind a gateway); drops a trailing
    ``/v1`` (case-insensitive), the query string and the fragment.
    """
    url = httpx.URL(base_url)
    path = url.path.rstrip("/")
    if path.lower().endswith("/v1"):
        path = path[: -len("/v1")]
    return str(url.copy_with(path=path or "/", query=None, fragment=None)).rstrip("/")


class _ReasoningTokenCounter:
    """Counts reasoning tokens via the server's /tokenize (gpumod-hs69.20).

    Wraps :func:`count_tokens_sync` and prints a one-time stderr warning the
    first time counting fails, so a run that records only null
    ``reasoning_tokens`` is visible instead of silent.
    """

    def __init__(self, server_root: str, *, http: httpx.Client) -> None:
        self._root = server_root
        self._http = http
        self._warned = False

    def __call__(self, text: str) -> int | None:
        count = count_tokens_sync(self._root, text, http=self._http)
        if count is None and not self._warned:
            self._warned = True
            print(
                f"WARNING: POST {self._root}/tokenize failed; reasoning_tokens will be "
                "null for samples that need the /tokenize fallback.",
                file=sys.stderr,
            )
        return count


def _fill_reasoning_tokens(
    metrics: dict[str, Any],
    reasoning: str | None,
    count_tokens: Callable[[str], int | None],
) -> None:
    """Fill ``metrics["reasoning_tokens"]`` via /tokenize when usage lacks it (gpumod-hs69.20).

    llama-server never reports reasoning tokens in ``usage``; re-tokenizing
    ``reasoning_content`` gives an approximate count (same approach as the
    coding runner). Skipped when usage already had it (vLLM) or there is no
    reasoning; ``count_tokens`` returns ``None`` on any error.
    """
    if metrics.get("reasoning_tokens") is None and reasoning:
        metrics["reasoning_tokens"] = count_tokens(reasoning)


def main() -> int:
    parser = _build_parser()
    args = parse_args()
    pstamp = _apply_protocol(args, parser)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    domains = tuple(args.domains) if args.domains else None

    samples = load_samples(domains=domains, sample_per_domain=args.sample)
    seen = sorted({s.task for s in samples})
    print(f"Loaded {len(samples)} samples across {len(seen)} domains: {seen}")

    gen = OpenAI(base_url=args.base_url, api_key="not-needed", timeout=args.gen_timeout)
    sampling = _sampling_kwargs(args)
    judge = ClaudeJudge(model=args.judge_model)
    # gpumod-nor9: strip <think> traces / route reasoning_content so reasoning
    # models are scored on their final prediction, not the raw CoT dump.
    normalizer = TextAnswerNormalizer()
    scored: list[tuple[str, DimensionScores]] = []
    records: list[dict[str, Any]] = []
    # gpumod-hs69.20: /tokenize fallback for reasoning_tokens. Called only
    # after gen_seconds is measured, so it never inflates generation timing.
    with httpx.Client() as tokenize_http:
        count_reasoning_tokens = _ReasoningTokenCounter(
            _server_root(args.base_url), http=tokenize_http
        )
        for i, s in enumerate(samples, 1):
            messages = build_messages(s)
            t0 = time.time()
            try:
                resp = gen.chat.completions.create(
                    model=args.model,
                    messages=messages,  # type: ignore[arg-type]
                    max_tokens=args.gen_max_tokens,
                    **sampling,
                )
                msg = resp.choices[0].message
                content = msg.content or ""
                # openai SDK exposes non-standard fields (reasoning_content) via
                # model_extra/getattr; absent -> None -> normalizer degrades to
                # stripped content.
                reasoning = getattr(msg, "reasoning_content", None)
                prediction = normalizer.extract_answer(content, reasoning)
                metrics = _gen_metrics(resp)
            except Exception as exc:
                print(f"[{i}/{len(samples)}] {s.task} GEN ERROR: {exc}")
                continue
            gen_s = time.time() - t0
            try:
                ds = judge.score(s.task, prediction, s.ground_truth)
            except Exception as exc:
                print(f"[{i}/{len(samples)}] {s.task} JUDGE ERROR: {exc}")
                continue

            _fill_reasoning_tokens(metrics, reasoning, count_reasoning_tokens)
            scored.append((s.task, ds))
            records.append(
                {
                    "task": s.task,
                    "id": s.id,
                    "turn_idx": s.turn_idx,
                    "score_0_100": ds.score_0_100(),
                    "dimensions": asdict(ds),
                    "gen_seconds": round(gen_s, 2),
                    **metrics,
                    "prediction": prediction,
                    "ground_truth": s.ground_truth,
                }
            )
            print(
                f"[{i}/{len(samples)}] {s.task:9} score={ds.score_0_100():.1f}  ({gen_s:.1f}s gen)"
            )

    summary = aggregate(scored)
    result = {
        "model_name": args.model_name,
        "base_url": args.base_url,
        "judge": {
            "via": "claude -p",
            "model": args.judge_model or "opus",
        },
        "generation": _generation_block(args, sampling),
        "sample_per_domain": args.sample,
        "n_scored": len(scored),
        # gpumod-8d9n: answers cut off by max_tokens (finish_reason == "length").
        "n_truncated": sum(r["finish_reason"] == "length" for r in records),
        "n_loaded": len(samples),
        "timestamp": datetime.now(UTC).isoformat(),
        "summary": summary,
        "records": records,
    }
    # gpumod-n40t.1: present only under --protocol; legacy runs have no key.
    if pstamp is not None:
        result["protocol"] = pstamp
    out = args.output_dir / f"result_agentworld_{args.model_name}.json"
    out.write_text(json.dumps(result, indent=2))

    print(f"\nSaved {out}")
    if scored:
        print(f"Overall: {summary['overall']['mean']:.1f}/100 (n={summary['overall']['n']})")
        for dom, st in sorted(summary["per_domain"].items()):
            print(f"  {dom:9} {st['mean']:.1f}  (n={st['n']})")
    else:
        print("No samples scored (all gen/judge calls failed) — check the model + `claude -p`.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
