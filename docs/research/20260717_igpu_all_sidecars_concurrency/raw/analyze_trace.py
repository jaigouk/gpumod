"""Summarise the 1 Hz telemetry trace for the iGPU concurrency spike (gpumod-vkcc).

Reports the 4090 MiB range across the whole run (proving a ~0 MiB sidecar delta),
the iGPU busy/VRAM/GTT peaks, the MemAvailable floor, and — using the per-phase
epoch windows recorded in concurrency_results.json — the iGPU-busy median per
benchmark phase.
"""

from __future__ import annotations

import csv
import json
import statistics
from pathlib import Path

HERE = Path(__file__).resolve().parent


def col(rows: list[dict[str, str]], key: str) -> list[int]:
    return [int(r[key]) for r in rows]


def main() -> None:
    rows = list(csv.DictReader((HERE / "gpu_trace.csv").open()))
    ts = col(rows, "ts")
    d = col(rows, "dgpu4090_mib")
    busy = col(rows, "igpu_busy_pct")
    vram = col(rows, "igpu_vram_mib")
    gtt = col(rows, "igpu_gtt_mib")
    ma = col(rows, "mem_avail_mib")

    print(f"samples={len(rows)}  duration~{ts[-1] - ts[0]}s")
    print(f"4090 MiB:      min={min(d)} max={max(d)} range={max(d) - min(d)}")
    print(f"iGPU busy %:   min={min(busy)} max={max(busy)} median={int(statistics.median(busy))}")
    print(
        f"iGPU VRAM MiB: max={max(vram)}   GTT MiB: max={max(gtt)}   peak sum={max(vram) + max(gtt)}"
    )
    print(
        f"MemAvail MiB:  min={min(ma)} ({min(ma) / 1024:.1f} GiB)  max={max(ma)} ({max(ma) / 1024:.1f} GiB)"
    )

    res = json.loads((HERE / "concurrency_results.json").read_text())
    print("\nper-phase iGPU-busy median (from phase epoch windows):")
    for name, pd in res.get("phases", {}).items():
        if "t_start" not in pd:
            continue
        lo, hi = pd["t_start"], pd["t_end"]
        win = [b for t, b in zip(ts, busy, strict=False) if lo <= t <= hi]
        d_win = [x for t, x in zip(ts, d, strict=False) if lo <= t <= hi]
        if win:
            print(
                f"  {name:16s} busy_med={int(statistics.median(win))}% "
                f"busy_max={max(win)}%  4090_range={max(d_win) - min(d_win)}MiB"
            )


if __name__ == "__main__":
    main()
