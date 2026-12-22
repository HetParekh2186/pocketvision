"""Stage table + the two charts the write-up needs.

stages.json is a list of records, one per stage/configuration, appended by the pipeline:
  {"stage": "student-fp32", "size_mb": .., "params_m": .., "latency": {"p50": .., "p95": .., "where": ..},
   "nyu/abs_rel": .., "ade20k/miou": .., "own/miou": .., "config": "<fingerprint>"}
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# Reference palette (dataviz skill): one series -> slot 1 blue; text inks; recessive grid.
SERIES = "#257de0"
TEXT = "#191919"
TEXT_2 = "#666666"
GRID = "#e6e6e6"
BUDGET = "#999999"
FRAME_BUDGET_MS = 33.3


def load_stages(path: str | Path) -> list[dict]:
    p = Path(path)
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else []


def append_stage(path: str | Path, record: dict) -> None:
    rows = [r for r in load_stages(path) if r.get("stage") != record.get("stage")]
    rows.append(record)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(rows, indent=2, default=str), encoding="utf-8")


def _fmt(v, nd=3) -> str:
    if v is None:
        return "–"
    if isinstance(v, float):
        return f"{v:.{nd}f}"
    return str(v)


def stage_table(rows: list[dict]) -> str:
    cols = [
        ("Stage", lambda r: r["stage"]),
        ("Size (MB)", lambda r: _fmt(r.get("size_mb"), 2)),
        ("Params (M)", lambda r: _fmt(r.get("params_m"), 2)),
        ("Latency p50 (ms)", lambda r: _fmt((r.get("latency") or {}).get("p50"), 1)),
        ("Latency p95 (ms)", lambda r: _fmt((r.get("latency") or {}).get("p95"), 1)),
        ("Measured on", lambda r: (r.get("latency") or {}).get("where", "–")),
        ("NYU AbsRel ↓", lambda r: _fmt(r.get("nyu/abs_rel"))),
        ("NYU δ1 ↑", lambda r: _fmt(r.get("nyu/d1"))),
        ("ADE20K mIoU ↑", lambda r: _fmt(r.get("ade20k/miou"), 1)),
        ("Own held-out mIoU vs teacher ↑", lambda r: _fmt(r.get("own/miou"), 1)),
        ("Config", lambda r: r.get("config", "–")),
    ]
    head = "| " + " | ".join(c for c, _ in cols) + " |"
    sep = "|" + "|".join("---" for _ in cols) + "|"
    body = ["| " + " | ".join(str(f(r)) for _, f in cols) + " |" for r in rows]
    return "\n".join([head, sep, *body])


def _style(ax) -> None:
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=TEXT_2, labelsize=9)
    ax.xaxis.label.set_color(TEXT_2)
    ax.yaxis.label.set_color(TEXT_2)


def accuracy_latency_chart(rows: list[dict], out: str | Path) -> Path | None:
    """Small multiples (one metric per panel, shared latency axis) with direct stage labels."""
    pts = [r for r in rows if (r.get("latency") or {}).get("p95") is not None]
    if not pts:
        return None
    metrics = [
        ("nyu/abs_rel", "NYU AbsRel (lower is better)"),
        ("ade20k/miou", "ADE20K indoor mIoU (higher is better)"),
    ]
    metrics = [m for m in metrics if any(r.get(m[0]) is not None for r in pts)]
    if not metrics:
        return None
    fig, axes = plt.subplots(1, len(metrics), figsize=(5.2 * len(metrics), 4), sharex=True, squeeze=False)
    for ax, (key, title) in zip(axes[0], metrics, strict=True):
        sub = sorted((r for r in pts if r.get(key) is not None), key=lambda r: r["latency"]["p95"])
        xs = [r["latency"]["p95"] for r in sub]
        ys = [r[key] for r in sub]
        ax.axvline(FRAME_BUDGET_MS, color=BUDGET, linewidth=1, linestyle=(0, (4, 3)))
        ax.text(
            FRAME_BUDGET_MS,
            1.0,
            " 33 ms frame budget (30 fps)",
            transform=ax.get_xaxis_transform(),
            color=TEXT_2,
            fontsize=8,
            va="top",
        )
        ax.plot(xs, ys, color=SERIES, linewidth=2, alpha=0.35)
        ax.scatter(xs, ys, s=64, color=SERIES, edgecolor="white", linewidth=2, zorder=3)
        for x, y, r in zip(xs, ys, sub, strict=True):
            ax.annotate(r["stage"], (x, y), textcoords="offset points", xytext=(6, 6), fontsize=8, color=TEXT)
        if max(xs) / max(min(xs), 1e-6) > 10:  # teachers next to students: log scale keeps both readable
            ax.set_xscale("log")
        ax.set_title(title, color=TEXT, fontsize=10, loc="left", pad=14)
        ax.set_xlabel("p95 model latency on device (ms)")
        _style(ax)
    fig.tight_layout()
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=160)
    plt.close(fig)
    return out


def thermal_chart(
    run_summary: dict, frame_ms: list[float] | None, t_ms: list[float] | None, out: str | Path
) -> Path:
    """Frame time over a 10-minute run, with the 33 ms budget and the first thermal raise marked."""
    fig, ax = plt.subplots(figsize=(8, 3.6))
    if frame_ms is not None and t_ms is not None and len(t_ms):
        import numpy as np

        t = (np.asarray(t_ms) - t_ms[0]) / 60000
        f = np.asarray(frame_ms)
        k = max(1, len(f) // 600)  # rolling median to show the trend without hiding spikes
        smooth = np.array([np.median(f[max(0, i - k) : i + 1]) for i in range(len(f))])
        ax.plot(t, f, color=SERIES, linewidth=0.6, alpha=0.25)
        ax.plot(t, smooth, color=SERIES, linewidth=2)
    ax.axhline(FRAME_BUDGET_MS, color=BUDGET, linewidth=1, linestyle=(0, (4, 3)))
    ax.text(0, FRAME_BUDGET_MS, "33 ms = 30 fps ", color=TEXT_2, fontsize=8, va="bottom")
    if run_summary.get("thermal_raise_min") is not None:
        x = run_summary["thermal_raise_min"]
        ax.axvline(x, color=TEXT_2, linewidth=1)
        ax.text(
            x,
            1.0,
            f" thermal state raised at {x:.1f} min",
            transform=ax.get_xaxis_transform(),
            color=TEXT_2,
            fontsize=8,
            va="top",
        )
    ax.set_xlabel("minutes")
    ax.set_ylabel("frame time (ms)")
    ax.set_title("End-to-end frame time over a sustained run", color=TEXT, fontsize=10, loc="left")
    _style(ax)
    fig.tight_layout()
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=160)
    plt.close(fig)
    return out


def write_report(stages_path: str | Path, out_dir: str | Path) -> dict:
    rows = load_stages(stages_path)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    table = stage_table(rows)
    (out_dir / "stages.md").write_text(table + "\n", encoding="utf-8")
    chart = accuracy_latency_chart(rows, out_dir / "accuracy_vs_latency.png")
    return {"table": str(out_dir / "stages.md"), "chart": str(chart) if chart else None, "stages": len(rows)}
