#!/usr/bin/env python
"""Unified benchmark report: coding (L1-L5) + AgentWorldBench, with charts (gpumod-kpmq.5).

Merges per-suite result JSONs (coding from run_qwen36_benchmark.py, world-modeling from
run_agentworld_benchmark.py) into one combined per-model view, then generates a rich
markdown report (src/gpumod/benchmarks/report.py) matching the house format (TL;DR with
full coding stats, Setup, Models-tested, per-domain/per-level/dimension tables) plus
matplotlib charts (PNGs in charts/).

Example (report from existing results):

    uv run python scripts/run_benchmarks.py \
        --coding docs/benchmarks/.../result_*.json \
        --agentworld docs/benchmarks/.../result_agentworld_*.json \
        --output-dir docs/benchmarks/20260625_unified/ --title "Coding + AgentWorld"
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from gpumod.benchmarks.agentworld.dataset import DOMAINS
from gpumod.benchmarks.agentworld.scorer import DIMENSIONS
from gpumod.benchmarks.protocol import (
    MixedProtocolError,
    ProtocolCheck,
    check_uniform,
    load_protocol,
    protocol_hash,
    result_stamp,
)
from gpumod.benchmarks.report import build_report

COLORS = ["#2196F3", "#FF5722", "#4CAF50", "#9C27B0", "#FF9800", "#00BCD4", "#795548"]
CODING_LEVELS = ("L1", "L2", "L3", "L4", "L5")


# --------------------------------------------------------------------------- #
# Load per-suite result JSONs into the combined schema (keyed by model)
# --------------------------------------------------------------------------- #
def _gguf_gb(filename) -> float | None:
    """Size in GiB of a model file, looked up by bare name (gpumod-ybxr).

    Searches ``~/bin/<file>`` (legacy flat layout) and then ``~/bin/models/**/<file>``
    (current layout). Names with path components are rejected.
    """
    if not filename or os.path.basename(filename) != filename:
        return None
    home = Path(os.path.expanduser("~"))
    candidates = [home / "bin" / filename]
    models = home / "bin" / "models"
    if models.is_dir():
        candidates += sorted(models.rglob(filename))
    for path in candidates:
        try:
            if path.is_file():
                return path.stat().st_size / 1073741824
        except OSError:
            continue
    return None


def _registry_sampler_name(model_id: str | None) -> str | None:
    """Name a registered model's sampler by its constant (identity), not its values.

    gpumod-q545.4: QWEN4_THINKING and VIBETHINKER_CODING share every value, so only
    the registry entry can say which one a model uses.
    """
    from gpumod.benchmarks.coding.sampler_config import _CONFIGS
    from gpumod.benchmarks.model_registry import REGISTRY

    spec = REGISTRY.get(model_id or "")
    if spec is None:
        return None
    for name, cfg in _CONFIGS.items():
        if cfg is spec.sampler:
            return name.upper()
    return None


def _sampler_name(sampler, model_id: str | None = None) -> str:
    if not isinstance(sampler, dict):
        return "—"
    registered = _registry_sampler_name(model_id)
    if registered:
        return registered
    tk, t = sampler.get("top_k"), sampler.get("temperature")
    rp = sampler.get("repetition_penalty") or 1.0
    if tk == 64 and t == 1.0:
        return "GEMMA_CODING"
    if tk == 20 and t == 0.6:
        # ORNITH_CODING == THINKING_CODING + repetition_penalty 1.05 (loop breaker).
        return "ORNITH_CODING" if rp > 1.0 else "THINKING_CODING"
    if tk == 20 and t == 1.0:
        return "VIBETHINKER_CODING"
    return f"temp={t}/top_k={tk}"


def _ratio(num: float, den: float, scale: float = 1.0) -> float | None:
    return num / den * scale if den else None


def _median(values: list[float]) -> float | None:
    return statistics.median(values) if values else None


def _draft_acceptance(rows: list[dict]) -> float | None:
    """Σdraft_n_accepted / Σdraft_n over rows that report both; None if no drafts."""
    drafted = [
        r for r in rows if r.get("draft_n") is not None and r.get("draft_n_accepted") is not None
    ]
    return _ratio(sum(r["draft_n_accepted"] for r in drafted), sum(r["draft_n"] for r in drafted))


def _coding_perf(levels: list[dict]) -> dict[str, float | None]:
    """Aggregate per-level perf fields (gpumod-hs69.6); legacy levels give None.

    - prefill_tps = COLD prefill: Σprompt_tokens / Σprompt_ms * 1000 over
      samples with cached_tokens == 0 only (gpumod-72a9: cache-hit samples
      carry ~0 evaluated tokens but ~cache-lookup prompt_ms, so the old
      all-samples ratio tracked cache-miss count, not prefill speed).
      Levels from builds without cache_n (cached_tokens is None) keep the
      legacy all-samples semantics explicitly.
    - draft_acceptance = Σdraft_n_accepted / Σdraft_n (None without drafts)
    - median_answer_s = median over levels of (prompt_ms + generation_ms) / 1000,
      only levels with a measured time > 0 (usage-only/vLLM levels carry 0.0)
    - max_ctx_tokens = max(cached_tokens + prompt_tokens + generated_tokens);
      a missing cached_tokens (build without cache_n) counts as 0
    - median_reasoning_tokens = median of non-null reasoning_tokens
    """
    prefill = [
        lv
        for lv in levels
        if lv.get("prompt_tokens") is not None
        and lv.get("prompt_ms")
        # gpumod-72a9 cold-prefill filter: cached_tokens None (no cache_n in
        # that build) stays included — legacy semantics, named not silent.
        and (lv.get("cached_tokens") or 0) == 0
    ]
    # Review fix: usage-only (vLLM) levels have prompt_ms = generation_ms = 0.0,
    # which means "not measured", not "answered instantly".
    timed = [
        lv for lv in levels if (lv.get("prompt_ms") or 0) + (lv.get("generation_ms") or 0) > 0
    ]
    sized = [
        lv
        for lv in levels
        if lv.get("prompt_tokens") is not None and lv.get("generated_tokens") is not None
    ]
    reasoning = [lv["reasoning_tokens"] for lv in levels if lv.get("reasoning_tokens") is not None]
    return {
        "prefill_tps": _ratio(
            sum(lv["prompt_tokens"] for lv in prefill),
            sum(lv["prompt_ms"] for lv in prefill),
            1000.0,
        ),
        "draft_acceptance": _draft_acceptance(levels),
        "median_answer_s": _median(
            [((lv.get("prompt_ms") or 0) + (lv.get("generation_ms") or 0)) / 1000 for lv in timed]
        ),
        "max_ctx_tokens": max(
            (
                (lv.get("cached_tokens") or 0) + lv["prompt_tokens"] + lv["generated_tokens"]
                for lv in sized
            ),
            default=None,
        ),
        "median_reasoning_tokens": _median(reasoning),
    }


def _agentworld_perf(records: list[dict]) -> dict[str, float | None]:
    """Aggregate per-record AgentWorld perf fields (gpumod-hs69.6); legacy gives None.

    Throughputs are token-weighted, Σtokens / Σms * 1000, from the raw
    llama-server ``timings`` (``prompt_n``/``prompt_ms``,
    ``predicted_n``/``predicted_ms``), matching the coding aggregate. Records
    written before those raw fields existed fall back to the mean of the
    per-request rates (``prompt_per_second`` / ``predicted_per_second``).
    """

    def _throughput(n_key: str, ms_key: str, rate_key: str) -> float | None:
        raw = [r for r in records if r.get(n_key) is not None and r.get(ms_key)]
        if raw:
            return _ratio(sum(r[n_key] for r in raw), sum(r[ms_key] for r in raw), 1000.0)
        rates = [r[rate_key] for r in records if r.get(rate_key) is not None]
        return statistics.fmean(rates) if rates else None

    reasoning = [r["reasoning_tokens"] for r in records if r.get("reasoning_tokens") is not None]
    return {
        "prefill_tps": _throughput("prompt_n", "prompt_ms", "prompt_per_second"),
        "decode_tps": _throughput("predicted_n", "predicted_ms", "predicted_per_second"),
        "draft_acceptance": _draft_acceptance(records),
        "median_reasoning_tokens": _median(reasoning),
    }


def load_coding(path: Path) -> tuple[str, dict, dict, float | None]:
    d = json.loads(path.read_text())
    model = d.get("model", {})
    key = model.get("id") or model.get("name") or path.stem
    iters = d.get("iterations", [])
    per_level: dict[str, int] = {}
    vrams = []
    all_levels: list[dict] = []
    for it in iters:
        for lv in it.get("levels", []):
            all_levels.append(lv)
            tag = f"L{lv['level']}"
            passed = lv.get("points_earned") == lv.get("points_possible")
            per_level[tag] = per_level.get(tag, 0) + (1 if passed else 0)
        v = (it.get("metrics") or {}).get("vram_idle_mb")
        if v:
            vrams.append(v)
    summary = d.get("summary", {})
    stats = summary.get("stats", {})
    ci = summary.get("confidence_interval", {})
    coding = {
        "mean": stats.get("mean"),
        "std": stats.get("std"),
        "min": stats.get("min"),
        "max": stats.get("max"),
        "ci": [ci.get("lower"), ci.get("upper")] if ci else None,
        "tps": summary.get("tps", {}).get("mean"),
        "vram_idle_mb": (sum(vrams) / len(vrams)) if vrams else None,
        "iterations": len(iters),
        "per_level": per_level,
        **_coding_perf(all_levels),
    }
    meta = {
        "repo": model.get("repo"),
        "architecture": model.get("architecture"),
        "quant": model.get("quant"),
        "sampler": _sampler_name(model.get("sampler"), key),
        "port": model.get("port"),
    }
    return key, coding, meta, _gguf_gb(model.get("file"))


def load_agentworld(path: Path) -> tuple[str, dict, dict, float | None]:
    d = json.loads(path.read_text())
    key = d.get("model_name") or path.stem
    summary = d.get("summary", {})
    overall = summary.get("overall", {})
    per_domain = {dom: st.get("mean") for dom, st in summary.get("per_domain", {}).items()}
    aw = {
        "overall": overall.get("mean"),
        "n": d.get("n_scored", overall.get("n")),
        "n_loaded": d.get("n_loaded"),
        "judge_model": d.get("judge", {}).get("model", "?"),
        "sample_per_domain": d.get("sample_per_domain"),
        "per_domain": per_domain,
        "dimensions": overall.get("dimensions", {}),
        **_agentworld_perf(d.get("records", [])),
    }
    return key, aw, {}, None


def merge(coding_paths: list[Path], agentworld_paths: list[Path]) -> list[dict]:
    combined: dict[str, dict] = {}
    for p in coding_paths:
        key, coding, meta, gguf = load_coding(p)
        r = combined.setdefault(key, {"model_name": key, "meta": {}})
        r["coding"] = coding
        r["meta"].update({k: v for k, v in meta.items() if v is not None})
        if gguf:
            r["gguf_gb"] = gguf
    for p in agentworld_paths:
        key, aw, meta, gguf = load_agentworld(p)
        r = combined.setdefault(key, {"model_name": key, "meta": {}})
        r["agentworld"] = aw
        r["meta"].update({k: v for k, v in meta.items() if v is not None})
        if gguf and "gguf_gb" not in r:
            r["gguf_gb"] = gguf
    return list(combined.values())


def _final_setup(args: argparse.Namespace) -> dict[str, str]:
    """Auto-detected Setup table, with the two override rows applied last."""
    setup = {} if args.no_setup else detect_setup()
    if args.llamacpp_version is not None:
        setup["llama.cpp"] = args.llamacpp_version
    if args.driver_version is not None:
        setup["NVIDIA driver"] = args.driver_version
    return setup


def detect_setup() -> dict[str, str]:
    setup: dict[str, str] = {}
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],  # noqa: S607
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        if out.stdout.strip():
            setup["GPU"] = out.stdout.strip().splitlines()[0]
        out2 = subprocess.run(  # noqa: S603
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],  # noqa: S607
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        if out2.stdout.strip():
            setup["NVIDIA driver"] = out2.stdout.strip().splitlines()[0]
    except (OSError, subprocess.SubprocessError):
        pass
    try:
        with open("/proc/meminfo") as fh:
            for line in fh:
                if line.startswith("MemTotal"):
                    setup["Host RAM"] = f"{int(line.split()[1]) / 1024 / 1024:.0f} GiB"
                    break
    except OSError:
        pass
    try:
        out = subprocess.run(  # noqa: S603
            [os.path.expanduser("~/bin/llama-server"), "--version"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        blob = (out.stderr + out.stdout).strip()
        for line in blob.splitlines():
            if line.startswith("version:"):
                setup["llama.cpp"] = line.replace("version:", "").strip()
                break
    except (OSError, subprocess.SubprocessError):
        pass
    setup["Stability defaults"] = (
        "GGML_CUDA_NO_PINNED=1 (template default); preflight RAM/VRAM checks"
    )
    return setup


# --------------------------------------------------------------------------- #
# Charts (house style: COLORS, dpi 150, value labels, light reference grid)
# Readability: every bar carries its value; a faint y-grid lets the eye compare
# heights; the reused baseline model is tagged "(base)" so the reference is obvious.
# --------------------------------------------------------------------------- #
def _baseline_flags(results) -> list[bool]:
    """True for models whose verdict marks them the reused baseline."""
    return [str(r.get("verdict", "")).lstrip().upper().startswith("BASELINE") for r in results]


def _labels(results) -> list[str]:
    """Model labels for axes/legend; the baseline gets a ' (base)' tag."""
    flags = _baseline_flags(results)
    return [
        r["model_name"] + (" (base)" if f else "") for r, f in zip(results, flags, strict=True)
    ]


def _set_xticklabels(ax, labels, fontsize=11):
    """Set x-tick labels, rotating long ones (e.g. model ids) to avoid overlap.

    Short labels (domain/level names) stay horizontal; long labels (model ids like
    ``gemma4-26b-a4b-qat-mtp-q4``) are angled so adjacent labels don't collide.
    """
    if any(len(str(lbl)) > 10 for lbl in labels):
        ax.set_xticklabels(
            labels, fontsize=fontsize, rotation=22, ha="right", rotation_mode="anchor"
        )
    else:
        ax.set_xticklabels(labels, fontsize=fontsize)


def _value_labels(ax, bars, fmt="{:.0f}", fontsize=8):
    """Print each bar's value just above it (skip zero-height bars)."""
    for b in bars:
        h = b.get_height()
        if h > 0:
            ax.text(
                b.get_x() + b.get_width() / 2,
                h,
                fmt.format(h),
                ha="center",
                va="bottom",
                fontsize=fontsize,
            )


def _finish(ax, ylabel, ylim=None):
    """Common axis dressing: ylabel, ylim/headroom, faint grid, legend."""
    ax.set_ylabel(ylabel, fontsize=12)
    if ylim:
        ax.set_ylim(*ylim)
    else:
        ax.margins(y=0.15)
    ax.yaxis.grid(True, alpha=0.3, linestyle="--")
    ax.set_axisbelow(True)
    ax.legend(fontsize=10, loc="best", framealpha=0.9)


def _grouped_bar(
    ax, categories, series_by_model, series_names, ylabel, ylim=None, label_fmt="{:.0f}"
):
    x = np.arange(len(categories))
    n = max(len(series_names), 1)
    width = 0.8 / n
    # Shrink value labels as bars get denser so they don't collide.
    n_bars = len(categories) * n
    labelfs = 8 if n_bars <= 12 else (6.5 if n_bars <= 24 else 5.5)
    for i, (name, vals) in enumerate(zip(series_names, series_by_model, strict=True)):
        offset = x + i * width - 0.4 + width / 2
        bars = ax.bar(offset, vals, width, label=name, color=COLORS[i % len(COLORS)])
        _value_labels(ax, bars, label_fmt, labelfs)
    ax.set_xticks(x)
    _set_xticklabels(ax, categories)
    _finish(ax, ylabel, ylim)


def _save(fig, path: Path, msg: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  {msg}: {path}")


def chart_overall(results, path):
    labels = _labels(results)
    coding = [(r.get("coding") or {}).get("mean") or 0.0 for r in results]
    aw = [(r.get("agentworld") or {}).get("overall") or 0.0 for r in results]
    fig, ax = plt.subplots(figsize=(max(8, 1.5 * len(labels)), 5.5))
    _grouped_bar(
        ax, labels, [coding, aw], ["Coding (L1-L5)", "AgentWorldBench"], "Score (0-100)", (0, 100)
    )
    ax.set_title("Overall: coding vs world-modeling", fontweight="bold", fontsize=14)
    _save(fig, path, "overall")


def chart_agentworld_domains(results, path):
    labels = _labels(results)
    series = [
        [((r.get("agentworld") or {}).get("per_domain") or {}).get(d) or 0.0 for d in DOMAINS]
        for r in results
    ]
    fig, ax = plt.subplots(figsize=(max(10, 1.7 * len(DOMAINS)), 5.5))
    _grouped_bar(ax, [d.upper() for d in DOMAINS], series, labels, "Score (0-100)", (0, 100))
    ax.set_title(
        "AgentWorldBench — per-domain (5-dim rubric mean)", fontweight="bold", fontsize=14
    )
    _save(fig, path, "agentworld_domains")


def chart_coding_levels(results, path):
    """Per-level pass rate as an annotated heatmap (models x difficulty levels).

    A heatmap reads the pass-rate matrix at a glance: rows = models (sorted best
    mean first), columns = difficulty (L1 easy -> L5 hard), cell color + number =
    pass rate (greener = better). It shows at once which model holds up as tasks
    harden, without the clutter of 20 grouped bars.
    """
    labels = _labels(results)
    levels = list(CODING_LEVELS)
    rows = []
    for r in results:
        c = r.get("coding") or {}
        pl = c.get("per_level") or {}
        it = c.get("iterations") or 1
        rows.append([100.0 * pl.get(lvl, 0) / it for lvl in levels])
    # Sort rows best-mean-first so the leaderboard reads top-to-bottom.
    order = sorted(range(len(rows)), key=lambda i: np.mean(rows[i]), reverse=True)
    labels = [labels[i] for i in order]
    arr = np.array([rows[i] for i in order])
    fig, ax = plt.subplots(figsize=(8.5, max(3.2, 0.85 * len(labels) + 1.8)))
    im = ax.imshow(arr, cmap="YlGn", vmin=0, vmax=100, aspect="auto")
    ax.set_xticks(np.arange(len(levels)))
    ax.set_xticklabels(levels, fontsize=11)
    ax.set_yticks(np.arange(len(labels)))
    ax.set_yticklabels(labels, fontsize=10)
    ax.set_xlabel("Difficulty level (L1 easy → L5 hard)", fontsize=12)
    for i in range(arr.shape[0]):
        for j in range(arr.shape[1]):
            v = arr[i, j]
            ax.text(
                j,
                i,
                f"{v:.0f}",
                ha="center",
                va="center",
                fontsize=10,
                fontweight="bold",
                color="white" if v > 55 else "black",
            )
    ax.set_title("Coding suite — pass rate by difficulty", fontweight="bold", fontsize=14)
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Pass rate (%)", fontsize=11)
    _save(fig, path, "coding_levels")


def chart_agentworld_dimensions(results, path):
    labels = _labels(results)
    series = [
        [((r.get("agentworld") or {}).get("dimensions") or {}).get(d) or 0.0 for d in DIMENSIONS]
        for r in results
    ]
    fig, ax = plt.subplots(figsize=(9.5, 5.5))
    _grouped_bar(
        ax,
        [d.capitalize() for d in DIMENSIONS],
        series,
        labels,
        "Mean (1-5)",
        (0, 5),
        label_fmt="{:.1f}",
    )
    ax.set_title("AgentWorldBench — judge dimensions", fontweight="bold", fontsize=14)
    _save(fig, path, "agentworld_dimensions")


def chart_tps(results, path):
    labels = _labels(results)
    tps = [(r.get("coding") or {}).get("tps") or 0.0 for r in results]
    # Sort fastest-first (ranking view) but keep each model's color consistent
    # with the other charts.
    order = sorted(range(len(tps)), key=lambda i: tps[i], reverse=True)
    labels = [labels[i] for i in order]
    tps = [tps[i] for i in order]
    colors = [COLORS[i % len(COLORS)] for i in order]
    fig, ax = plt.subplots(figsize=(max(7, 1.3 * len(labels)), 5.5))
    bars = ax.bar(np.arange(len(labels)), tps, color=colors, width=0.6)
    ax.set_xticks(np.arange(len(labels)))
    _set_xticklabels(ax, labels)
    ax.set_ylabel("Gen tok/s", fontsize=12)
    ax.set_title("Generation throughput (fastest first)", fontweight="bold", fontsize=14)
    _value_labels(ax, bars, "{:.0f}", 10)
    ax.yaxis.grid(True, alpha=0.3, linestyle="--")
    ax.set_axisbelow(True)
    ax.margins(y=0.15)
    _save(fig, path, "tps")


def generate_charts(results, charts_dir: Path) -> list[tuple[str, str]]:
    has_coding = any(r.get("coding") for r in results)
    has_agentworld = any(r.get("agentworld") for r in results)
    specs = []
    if has_coding and has_agentworld:
        specs.append(("Overall: coding vs world-modeling", "overall.png", chart_overall))
    if has_agentworld:
        specs.append(
            (
                "AgentWorldBench per-domain (0-100)",
                "agentworld_domains.png",
                chart_agentworld_domains,
            )
        )
        specs.append(
            (
                "AgentWorldBench judge dimensions (1-5)",
                "agentworld_dimensions.png",
                chart_agentworld_dimensions,
            )
        )
    if has_coding:
        specs.append(
            ("Coding suite per-level pass rate", "coding_levels.png", chart_coding_levels)
        )
        specs.append(("Generation throughput (TPS)", "tps.png", chart_tps))
    refs = []
    for caption, fname, fn in specs:
        fn(results, charts_dir / fname)
        refs.append((caption, f"charts/{fname}"))
    return refs


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Unified coding + AgentWorldBench report with charts")
    p.add_argument("--coding", nargs="*", default=[], type=Path, help="coding result JSON(s)")
    p.add_argument(
        "--agentworld", nargs="*", default=[], type=Path, help="agentworld result JSON(s)"
    )
    p.add_argument("--output-dir", required=True, type=Path)
    p.add_argument("--title", default="Unified benchmark — coding + AgentWorldBench")
    # action="append" (NOT nargs="*"): each `--caveat "..."` adds one bullet.
    # nargs="*" silently DROPS all but the last when the flag is repeated.
    p.add_argument(
        "--caveat", action="append", default=None, help="extra methodology caveat (repeatable)"
    )
    p.add_argument(
        "--verdict",
        action="append",
        default=None,
        help="per-model verdict for the TL;DR column as 'model_id=text' (repeatable)",
    )
    p.add_argument(
        "--verdict-file",
        type=Path,
        default=None,
        help="markdown file rendered as the '## Verdict' section right after the TL;DR",
    )
    # gpumod-n40t.1: protocol uniformity across the merged inputs.
    p.add_argument(
        "--allow-mixed-protocol",
        default=None,
        metavar="REASON",
        help="record this reason instead of refusing mixed protocol stamps",
    )
    p.add_argument(
        "--protocol",
        type=Path,
        default=None,
        help="merge only inputs stamped with this protocol's hash",
    )
    p.add_argument("--no-setup", action="store_true", help="skip Setup auto-detection")
    p.add_argument(
        "--llamacpp-version",
        default=None,
        help="Setup table llama.cpp row override — the build the run used (e.g. 'v1.1.1'); the auto-detect probes ~/bin/llama-server, which may not be the bench build",
    )
    p.add_argument(
        "--driver-version",
        default=None,
        help="Setup table NVIDIA driver row override — the loaded driver at run time; auto-detect reports the driver now loaded, which is wrong for an older bench",
    )
    return p.parse_args()


def _coverage_caveats(results) -> list[str]:
    out: list[str] = []
    for r in results:
        a = r.get("agentworld") or {}
        loaded, scored = a.get("n_loaded"), a.get("n")
        if loaded and scored is not None and scored < loaded:
            out.append(
                f"**{r['model_name']}** AgentWorldBench coverage {scored}/{loaded} — "
                f"{loaded - scored} sample(s) dropped (oversized prompt exceeded context, "
                f"or a gen/judge error). Comparisons are over scored samples only."
            )
    return out


def _attach_verdicts(results: list[dict], verdicts: list[str] | None) -> None:
    """Attach ``--verdict model_id=text`` strings to the matching result's TL;DR cell.

    Items without a ``=`` separator are ignored; the id and text are stripped.
    """
    for item in verdicts or []:
        mid, sep, text = item.partition("=")
        if sep:
            for r in results:
                if r["model_name"] == mid.strip():
                    r["verdict"] = text.strip()


def _read_verdict(path: Path | None) -> str | None:
    """Return the stripped verdict markdown, or None when no file was given."""
    if path is None:
        return None
    return path.read_text().strip()


def _collect_stamps(paths: list[Path]) -> dict[str, str | None]:
    """Every input's protocol stamp (gpumod-n40t.1); legacy files stamp None."""
    return {str(p): result_stamp(json.loads(p.read_text())) for p in paths}


def main() -> int:
    args = parse_args()
    stamps = _collect_stamps([*args.coding, *args.agentworld])
    if args.protocol is not None:
        # gpumod-n40t.1: merge only the deciding hash; e.g. the deciding
        # REPORT.md excludes D/aw_secondary/ results this way.
        target = protocol_hash(load_protocol(args.protocol))
        kept: dict[Path, bool] = {}
        for p in (*args.coding, *args.agentworld):
            ok = stamps[str(p)] == target
            kept[Path(p)] = ok
            if not ok:
                print(f"skipped {p}: stamp {stamps[str(p)] or 'legacy (no stamp)'}")
        args.coding = [p for p in args.coding if kept[Path(p)]]
        args.agentworld = [p for p in args.agentworld if kept[Path(p)]]
        stamps = {k: v for k, v in stamps.items() if v == target}
    try:
        pc: ProtocolCheck | None = check_uniform(stamps, allow_mixed=args.allow_mixed_protocol)
    except MixedProtocolError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    results = merge(args.coding, args.agentworld)
    if not results:
        print("No result files given (--coding / --agentworld).")
        return 1
    _attach_verdicts(results, args.verdict)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    print(f"Models: {[r['model_name'] for r in results]}")
    chart_refs = generate_charts(results, args.output_dir / "charts")
    caveats = _coverage_caveats(results) + list(args.caveat or [])
    if pc is not None and pc.override is not None:
        caveats.append(
            f"**Mixed protocol stamps merged by override:** {pc.override['reason']} "
            f"({len(pc.override['hashes'])} file(s))."
        )
    md = build_report(
        results,
        title=args.title,
        setup=_final_setup(args),
        chart_files=chart_refs,
        caveats=caveats or None,
        verdict=_read_verdict(args.verdict_file),
    )
    (args.output_dir / "README.md").write_text(md)
    print(f"\nReport: {args.output_dir / 'README.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
