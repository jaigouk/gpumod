#!/usr/bin/env python3
"""Post-download full-header desk check (D1) for the DeepSeek-V4.1-Flash spike.

Reads only the GGUF headers of the 6 on-disk files (shard 6 is the Engram
symlink; its path opens the Engram file) via gguf-py from $GGUF_PY (default
$HOME/bin/llama.cpp-v1.1.1/gguf-py), plus three live host measurements:

  ssd_seq_mbps   O_DIRECT sequential read of 64 x 64 MiB from shard 2. The
                 literal `dd iflag=direct` is unavailable on this host (uutils
                 coreutils 0.10.0 fails with `IO error: Invalid input`, see
                 desk0.py), so the equivalent stdlib O_DIRECT read is used.
  MemAvailable   read now (what `free -m` reports). NOTE: the prod code mode was
                 RUNNING at measurement time (conservative floor), not stopped.
  spare VRAM     nvidia-smi memory.total - memory.used (code mode resident).

Derived:
  bytes_per_token = routed_expert_bytes * n_expert_used / n_expert
                    + engram_row_bytes
  h               = min(1, cache_bytes / routed_expert_bytes)
  (a) decode      = ssd_seq_mbps / (bytes_per_token * (1 - h)) over MemAvailable
  (b) decode      = same over (a) + spare VRAM
  op-offload      CPU routed bytes / ~0.8 GB/s per 512-token ubatch (Gen1 x4)
  RAMCheck        0.9-factor need + factor_needed, recommendation only

Output: artifacts/desk.json. `desk.py --check artifacts/desk.json` recomputes
the header-derived fields and exits non-zero on mismatch (measured fields —
ssd, memory, VRAM, estimates — are time-varying and only recorded, not checked).
"""

from __future__ import annotations

import json
import mmap
import os
import re
import subprocess
import sys
import time
from pathlib import Path

BUNDLE = Path(__file__).resolve().parent
ART = BUNDLE / "artifacts"
MODEL_DIR = Path(
    os.environ.get("MODEL_DIR", Path.home() / "bin/models/DeepSeek-V4.1-Flash/GSQ-RCO")
)
SHARDS = [f"DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XXS-{i:05d}-of-00006.gguf" for i in range(1, 7)]
ENGRAM_SHARD = SHARDS[5]
ROUTED_RE = re.compile(r"^blk\.(\d+)\.ffn_(gate|up|down)_exps\.weight$")
SHARED_RE = re.compile(r"^blk\.(\d+)\.ffn_(gate|up|down)_shexp\.weight$")
KEY_N_EXPERT = "deepseek41.expert_count"
KEY_N_USED = "deepseek41.expert_used_count"
KEY_N_LAYERS = "deepseek41.block_count"
KEY_EMBED_PER_LAYER = "deepseek41.embedding_length_per_layer_input"
GEN1_GBPS = 0.8  # ~0.8 GB/s effective on the Gen1 x4 link
UBATCH_TOKENS = 512  # llama.cpp default ubatch
PREFILL_TOKENS = 2048  # the pre-registered TTFT_2K prompt size
REL_TOL = 1e-9


def load_gguf():
    gguf_py = os.environ.get("GGUF_PY", str(Path.home() / "bin/llama.cpp-v1.1.1/gguf-py"))
    sys.path.insert(0, gguf_py)
    import gguf

    return gguf


def read_headers() -> dict:
    """Tensor bytes by class + metadata, from the 6 shard headers only."""
    gguf = load_gguf()
    routed = shared = backbone = engram_bytes = 0
    md: dict[str, object] = {}
    n_layers = 0
    engram_n_elements = 0
    for i, name in enumerate(SHARDS, 1):
        path = MODEL_DIR / name
        if not path.is_file():
            raise SystemExit(f"missing shard: {path}")
        reader = gguf.GGUFReader(str(path))
        if i == 1:
            for field in reader.fields.values():
                if field.types and field.types[0] == gguf.GGUFValueType.ARRAY:
                    continue
                v = field.contents()
                if isinstance(v, bytes):
                    v = v.decode("utf-8", "replace")
                md[field.name] = v
        for tensor in reader.tensors:
            n_bytes = int(tensor.n_bytes)
            if name == ENGRAM_SHARD:
                engram_bytes += n_bytes
                engram_n_elements = int(tensor.n_elements)
            elif ROUTED_RE.match(tensor.name):
                routed += n_bytes
            elif SHARED_RE.match(tensor.name):
                shared += n_bytes
            else:
                backbone += n_bytes
        if i == 1:
            n_layers = int(md[KEY_N_LAYERS])  # type: ignore[arg-type]
    # Engram rows: one embedding per row of the per-layer token embd table.
    embed_per_layer = int(md[KEY_EMBED_PER_LAYER])  # type: ignore[arg-type]
    engram_rows = engram_n_elements // embed_per_layer
    return {
        "n_expert": int(md[KEY_N_EXPERT]),  # type: ignore[arg-type]
        "n_expert_used": int(md[KEY_N_USED]),  # type: ignore[arg-type]
        "n_layers": n_layers,
        "routed_expert_bytes": routed,
        "shared_expert_bytes": shared,
        "backbone_bytes": backbone,
        "engram_tensor_bytes": engram_bytes,
        "engram_rows": engram_rows,
        "engram_row_bytes": (MODEL_DIR / ENGRAM_SHARD).stat().st_size / engram_rows,
    }


def header_fields() -> dict:
    h = read_headers()
    h["bytes_per_token"] = (
        h["routed_expert_bytes"] * h["n_expert_used"] / h["n_expert"] + h["engram_row_bytes"]
    )
    return h


def measure_ssd_seq_mbps(path: Path) -> tuple[float, str]:
    """64 x 64 MiB O_DIRECT sequential read (the dd iflag=direct equivalent)."""
    chunk = 64 << 20
    fd = os.open(path, os.O_RDONLY | os.O_DIRECT)
    buf = mmap.mmap(-1, chunk)  # page-aligned, O_DIRECT requires it
    try:
        total = 0
        t0 = time.monotonic()
        for _ in range(64):
            n = os.preadv(fd, [buf], total)
            if n == 0:
                break
            total += n
        elapsed = time.monotonic() - t0
    finally:
        os.close(fd)
        buf.close()
    if total < (1 << 30):
        raise SystemExit(f"O_DIRECT read got only {total} bytes from {path}")
    note = (
        "dd iflag=direct is unavailable on this host (uutils coreutils fails with "
        "`IO error: Invalid input`); equivalent stdlib O_DIRECT read of "
        "64 x 64 MiB from shard 2 used instead"
    )
    return total / elapsed / 1e6, note


def memavail_mib() -> int:
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) // 1024
    raise SystemExit("cannot read MemAvailable")


def spare_vram_mib() -> int:
    out = (
        subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=memory.used,memory.total",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        .stdout.strip()
        .splitlines()[0]
    )
    used, total = (int(x) for x in out.split(","))
    return total - used


def model_mib() -> int:
    # ceil MiB, so the RAMCheck arithmetic matches the 237307 MiB in the ticket
    return -(-sum((MODEL_DIR / s).stat().st_size for s in SHARDS) // (1 << 20))


def port_open(port: int) -> bool:
    import socket

    with socket.socket() as s:
        s.settimeout(1)
        return s.connect_ex(("127.0.0.1", port)) == 0


def measured_state() -> dict:
    code_mode_running = port_open(7145)
    return {
        "memavail_mib": memavail_mib(),
        "memavail_note": (
            "MemAvailable measured with the prod code mode RUNNING (its llama-server "
            "answers on port 7145) — a conservative floor; during the probes with "
            "code mode blanked min_memavail_mib was 23156-23452"
            if code_mode_running
            else "code mode not detected on port 7145 at measurement time"
        ),
        "spare_vram_mib": spare_vram_mib(),
        "spare_vram_note": "nvidia-smi memory.total - memory.used (code mode resident)",
    }


def estimates(hdr: dict, ssd_seq_mbps: float, state: dict) -> dict:
    bpt = hdr["bytes_per_token"]
    routed = hdr["routed_expert_bytes"]
    memavail_bytes = state["memavail_mib"] << 20
    cache_b_bytes = memavail_bytes + (state["spare_vram_mib"] << 20)
    h_a = min(1.0, memavail_bytes / routed)
    h_b = min(1.0, cache_b_bytes / routed)
    est_a = ssd_seq_mbps * 1e6 / (bpt * (1 - h_a))
    est_b = ssd_seq_mbps * 1e6 / (bpt * (1 - h_b))
    # op-offload prefill: the CPU-resident routed-expert set crossed once per ubatch
    # over the Gen1 link at ~0.8 GB/s; cache model = (b) (MemAvailable + spare VRAM).
    cpu_routed_bytes = routed * (1 - h_b)
    cost_per_ubatch_s = cpu_routed_bytes / (GEN1_GBPS * 1e9)
    ubatches = -(-PREFILL_TOKENS // UBATCH_TOKENS)
    est_prefill_2k_s = ubatches * cost_per_ubatch_s
    m_mib = model_mib()
    return {
        "bytes_per_token": bpt,
        "h_a": h_a,
        "h_b": h_b,
        "cache_mib_a": state["memavail_mib"],
        "cache_mib_b": state["memavail_mib"] + state["spare_vram_mib"],
        "est_decode_tps_a": est_a,
        "est_decode_tps_b": est_b,
        "op_offload": {
            "gen1_gbps": GEN1_GBPS,
            "cpu_routed_bytes": cpu_routed_bytes,
            "formula": "cpu_routed_bytes / (gen1_gbps * 1e9) per ubatch; "
            "cpu_routed_bytes = routed_expert_bytes * (1 - h_b)",
            "ubatch_tokens": UBATCH_TOKENS,
            "ubatches_2048": ubatches,
            "est_per_ubatch_s": cost_per_ubatch_s,
            "est_prefill_2048_s": est_prefill_2k_s,
        },
        "ram_check": {
            "model_mib": m_mib,
            "need_mib_at_0_9": m_mib * 0.9 + 1024,
            "factor_needed": (state["memavail_mib"] - 1024) / m_mib,
            "note": "recommendation input only (per-preset unit_vars.mmap_overhead_factor); "
            "no preset written",
        },
    }


def build_desk() -> dict:
    hdr = header_fields()
    ssd_seq_mbps, ssd_note = measure_ssd_seq_mbps(MODEL_DIR / SHARDS[1])
    state = measured_state()
    result: dict[str, object] = {
        "measured_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "prereg_sha256": (ART / "prereg.sha256").read_text().split()[0],
        "engine": "llamacpp-v1.1.1",
        "quant": "IQ2_XXS",
        "metadata_keys": {
            "n_expert": KEY_N_EXPERT,
            "n_expert_used": KEY_N_USED,
            "n_layers": KEY_N_LAYERS,
            "engram_rows": f"{ENGRAM_SHARD.split('-00006')[0]} tensor "
            "per_layer_token_embd.weight elements // "
            f"{KEY_EMBED_PER_LAYER}",
        },
        "n_expert": hdr["n_expert"],
        "n_expert_used": hdr["n_expert_used"],
        "n_layers": hdr["n_layers"],
        "routed_expert_bytes": hdr["routed_expert_bytes"],
        "shared_expert_bytes": hdr["shared_expert_bytes"],
        "backbone_bytes": hdr["backbone_bytes"],
        "engram_tensor_bytes": hdr["engram_tensor_bytes"],
        "engram_bytes": (MODEL_DIR / ENGRAM_SHARD).stat().st_size,
        "engram_rows": hdr["engram_rows"],
        "engram_row_bytes": hdr["engram_row_bytes"],
        "bytes_per_token": hdr["bytes_per_token"],
        "ssd_probe_file": SHARDS[1],
        "ssd_probe_bytes": (MODEL_DIR / SHARDS[1]).stat().st_size,
        "ssd_seq_mbps": ssd_seq_mbps,
        "ssd_method_note": ssd_note,
        "probes_ssd_meter_note": "the P1/P1b rows' ssd_read_mbps 0.0 is a meter artifact: "
        "lib_probe.sh nvme_read_sectors matched /proc/diskstats with ^nvme[0-9]+$ which "
        "never matches whole-disk names (nvme0n1); regex fixed post-run, rows not "
        "retro-edited; those rows were taken while code mode was blanked (no contention)",
        **state,
        **estimates(hdr, ssd_seq_mbps, state),
    }
    return result


def check(desk_path: Path) -> int:
    """Recompute header-derived fields and compare with desk.json."""
    on_disk = header_fields()
    recorded = json.loads(desk_path.read_text())
    int_fields = [
        "n_expert",
        "n_expert_used",
        "n_layers",
        "routed_expert_bytes",
        "shared_expert_bytes",
        "backbone_bytes",
        "engram_tensor_bytes",
        "engram_rows",
    ]
    float_fields = ["engram_row_bytes", "bytes_per_token"]
    bad = []
    for f in int_fields:
        if on_disk[f] != recorded.get(f):
            bad.append(f"{f}: header {on_disk[f]} != desk.json {recorded.get(f)}")
    for f in float_fields:
        want, got = on_disk[f], recorded.get(f)
        if got is None or abs(want - got) > REL_TOL * max(abs(want), abs(got), 1e-30):
            bad.append(f"{f}: header {want} != desk.json {got}")
    if bad:
        for b in bad:
            print(f"DESK-CHECK-FAIL {b}", file=sys.stderr)
        return 1
    print("DESK-CHECK OK")
    return 0


def main() -> int:
    if len(sys.argv) == 3 and sys.argv[1] == "--check":
        return check(Path(sys.argv[2]))
    if len(sys.argv) != 1:
        raise SystemExit("usage: desk.py [--check artifacts/desk.json]")

    result = build_desk()
    ART.mkdir(parents=True, exist_ok=True)
    (ART / "desk.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")

    e = result["op_offload"]  # type: ignore[index]
    rc = result["ram_check"]  # type: ignore[index]
    print("=" * 64)
    print("DESK (post-download full-header check, D1)")
    print(f"  routed_expert_bytes : {result['routed_expert_bytes'] / 1e9:.2f} GB")
    print(f"  shared_expert_bytes : {result['shared_expert_bytes'] / 1e9:.2f} GB")
    print(f"  backbone_bytes      : {result['backbone_bytes'] / 1e9:.2f} GB")
    print(f"  engram tensor bytes : {result['engram_tensor_bytes'] / 1e9:.2f} GB")
    print(
        f"  bytes_per_token     : {result['bytes_per_token'] / 1e9:.3f} GB "
        f"(routed x {result['n_expert_used']}/{result['n_expert']} + engram row "
        f"{result['engram_row_bytes']:.1f} B)"
    )
    print(f"  ssd_seq_mbps        : {result['ssd_seq_mbps']:.1f} MB/s (shard 2, O_DIRECT)")
    print(f"  MemAvailable now    : {result['memavail_mib']} MiB ({result['memavail_note']})")
    print(f"  spare VRAM          : {result['spare_vram_mib']} MiB")
    print(f"  h_a / est (a)       : {result['h_a']:.4f} -> {result['est_decode_tps_a']:.2f} t/s")
    print(f"  h_b / est (b)       : {result['h_b']:.4f} -> {result['est_decode_tps_b']:.2f} t/s")
    print(
        f"  op-offload prefill  : {e['cpu_routed_bytes'] / 1e9:.1f} GB CPU-routed "
        f"-> {e['est_per_ubatch_s']:.1f} s/ubatch, "
        f"{e['est_prefill_2048_s']:.0f} s for a 2048-token prompt"
    )
    print(
        f"  RAMCheck            : {mib_needs(rc)} (factor needed {rc['factor_needed']:.4f} "
        f"at {result['memavail_mib']} MiB available)"
    )
    print("=" * 64)
    return 0


def mib_needs(rc: dict) -> str:
    return f"{rc['model_mib']} MiB x 0.9 + 1024 = {rc['need_mib_at_0_9']:.0f} MiB needed"


if __name__ == "__main__":
    raise SystemExit(main())
