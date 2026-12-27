"""Parse CSVs exported by the app's benchmark mode and apply the fixed benchmark protocol.

Protocol (see docs/BENCHMARK.md): same phone, >80% charge, unplugged, airplane mode, 50%
brightness, cooled to room temperature; the same 60 s recorded video; discard the first 50
frames; 3 runs per configuration; report the median run and p50/p95 within it.

CSV columns written by the app (one row per frame):
  frame, t_ms, preprocess_ms, model_ms, postprocess_ms, frame_ms, compute_unit,
  thermal_status, java_heap_mb, native_heap_mb, battery_pct
"""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

from .latency import percentiles

WARMUP_FRAMES = 50
REQUIRED = ("frame", "t_ms", "model_ms", "frame_ms")
THERMAL_NAMES = ["none", "light", "moderate", "severe", "critical", "emergency", "shutdown"]


def read_device_csv(path: str | Path) -> dict[str, np.ndarray | list]:
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise ValueError(f"{path} has no rows")
    missing = [c for c in REQUIRED if c not in rows[0]]
    if missing:
        raise ValueError(f"{path} is missing columns {missing}")
    cols: dict = {}
    for k in rows[0]:
        vals = [r[k] for r in rows]
        try:
            cols[k] = np.array([float(v) for v in vals])
        except ValueError:
            cols[k] = vals
    return cols


def summarize_run(cols: dict, warmup: int = WARMUP_FRAMES) -> dict:
    sl = slice(warmup, None)
    t = cols["t_ms"][sl]
    duration_s = (t[-1] - t[0]) / 1000 if len(t) > 1 else float("nan")
    out = {
        "frames": int(len(t)),
        "duration_s": float(duration_s),
        "model_ms": percentiles(cols["model_ms"][sl]),
        "frame_ms": percentiles(cols["frame_ms"][sl]),
        # Wall-clock fps. In benchmark mode this includes video decode, which the live camera
        # path does not have, so pipeline_fps (from frame time) is the number to compare to 30.
        "fps": float((len(t) - 1) / duration_s) if duration_s and duration_s > 0 else float("nan"),
    }
    out["pipeline_fps"] = float(1000.0 / out["frame_ms"]["mean"]) if out["frame_ms"]["n"] else float("nan")
    for k in ("preprocess_ms", "postprocess_ms"):
        if k in cols:
            out[k] = percentiles(cols[k][sl])
    if "compute_unit" in cols:
        units = list(cols["compute_unit"][sl])
        out["compute_unit"] = max(set(units), key=units.count)
    if "thermal_status" in cols:
        th = np.asarray(cols["thermal_status"][sl], dtype=float)
        raised = np.nonzero(th > th[0])[0] if len(th) else []
        if len(raised):
            i = int(raised[0])
            out["thermal_raise_min"] = float((t[i] - t[0]) / 60000)
            after = t[i:]
            out["fps_after_thermal"] = (
                float((len(after) - 1) / ((after[-1] - after[0]) / 1000)) if len(after) > 1 else None
            )
        else:
            out["thermal_raise_min"] = None
        out["max_thermal"] = THERMAL_NAMES[int(th.max())] if len(th) else None
    for k in ("java_heap_mb", "native_heap_mb"):
        if k in cols:
            a = np.asarray(cols[k][sl], dtype=float)
            out[f"peak_{k}"] = float(a.max())
            out[f"{k}_growth"] = float(a[-min(50, len(a)) :].mean() - a[: min(50, len(a))].mean())
    if "battery_pct" in cols:
        b = np.asarray(cols["battery_pct"][sl], dtype=float)
        out["battery_used_pct"] = float(b[0] - b[-1])
    # Sustained fps over the run in 10 s windows: the input to the thermal chart.
    win = []
    start = t[0] if len(t) else 0
    edges = np.arange(start, t[-1] + 10000, 10000) if len(t) else []
    for a, b in zip(edges[:-1], edges[1:], strict=False):
        n = int(((t >= a) & (t < b)).sum())
        win.append({"minute": float((a - start) / 60000), "fps": n / 10.0})
    out["fps_windows"] = win
    return out


def median_of_runs(paths: list[str | Path], warmup: int = WARMUP_FRAMES) -> dict:
    """Protocol step 5: run each configuration 3 times, report the median run (by p95 frame time)."""
    runs = [summarize_run(read_device_csv(p), warmup) | {"file": str(p)} for p in paths]
    runs.sort(key=lambda r: r["frame_ms"]["p95"])
    med = runs[len(runs) // 2]
    return med | {"runs": len(runs), "p95_frame_ms_all_runs": [r["frame_ms"]["p95"] for r in runs]}


def regression_check(current: dict, baseline: dict, max_rise: float = 0.10) -> dict:
    """Fail if p95 frame time rose by more than 10% against the stored baseline."""
    cur, base = current["frame_ms"]["p95"], baseline["frame_ms"]["p95"]
    rise = (cur - base) / base
    return {"p95_now": cur, "p95_baseline": base, "rise": rise, "passed": rise <= max_rise}


def sweep_table(paths: list[str | Path]) -> str:
    """Markdown table from the iOS app's compute sweep JSON (Benchmark tools -> Compute sweep).

    With several sweep files (repeat runs), each cell is the median across files.
    ``predict`` is bare MLModel.prediction; ``vision`` is the app's full per-frame path.
    """
    import json

    reports = [json.loads(Path(p).read_text(encoding="utf-8")) for p in paths]
    if not reports:
        raise ValueError("no sweep files")
    first = reports[0]
    units = [r["unit"] for r in first["rows"]]

    def med(unit: str, key: str, sub: str | None) -> float:
        vals = []
        for rep in reports:
            row = next(r for r in rep["rows"] if r["unit"] == unit)
            vals.append(row[key] if sub is None else row[key][sub])
        return float(np.median(vals))

    lines = [
        f"{first['model']} on {first['device']}, input {first['input']}, "
        f"{len(reports)} run(s), {first['rows'][0]['predict']['n']} timed calls each",
        "",
        "| Compute | Inference p50 (ms) | p95 | Full Vision path p50 (ms) | p95 | Load (ms) |",
        "|---|---|---|---|---|---|",
    ]
    for u in units:
        lines.append(
            f"| {u} | {med(u, 'predict', 'p50'):.2f} | {med(u, 'predict', 'p95'):.2f} | "
            f"{med(u, 'vision', 'p50'):.2f} | {med(u, 'vision', 'p95'):.2f} | {med(u, 'load_ms', None):.0f} |"
        )
    return "\n".join(lines)
