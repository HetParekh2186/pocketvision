import csv

import numpy as np
import pytest

from pocketvision.bench.device import median_of_runs, read_device_csv, regression_check, summarize_run
from pocketvision.bench.latency import parse_benchmark_output, percentiles
from pocketvision.bench.report import (
    accuracy_latency_chart,
    append_stage,
    load_stages,
    stage_table,
    thermal_chart,
)

BENCH_OUT = """
INFO: Initialized TensorFlow Lite runtime.
INFO: Created TensorFlow Lite delegate for GPU.
INFO: count=50 first=21000 curr=9000 min=8800 max=21000 avg=9500 std=1200
INFO: count=1000 first=9100 curr=8900 min=8500 max=12000 avg=9000 std=300 p5=8600 median=8950 p95=9800
INFO: Inference timings in us: Init: 250000, First inference: 21000, Warmup (avg): 9500, Inference (avg): 9000
INFO: Peak memory footprint (MB): init=40.5 overall=62.25
"""


def test_parse_benchmark_output():
    r = parse_benchmark_output(BENCH_OUT)
    assert r["avg_ms"] == 9.0 and r["p95_ms"] == 9.8 and r["median_ms"] == 8.95 and r["count"] == 1000
    assert r["inference_avg_ms"] == 9.0 and r["init_ms"] == 250.0
    assert r["peak_mem_overall_mb"] == 62.25


def _write_csv(path, n=400, frame_ms=30.0, thermal_at=None):
    rng = np.random.default_rng(0)
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "frame",
                "t_ms",
                "preprocess_ms",
                "model_ms",
                "postprocess_ms",
                "frame_ms",
                "compute_unit",
                "thermal_status",
                "java_heap_mb",
                "native_heap_mb",
                "battery_pct",
            ]
        )
        t = 0.0
        for i in range(n):
            fm = frame_ms + rng.normal(0, 1)
            t += fm
            th = 1 if thermal_at is not None and i >= thermal_at else 0
            w.writerow([i, t, 2, fm - 5, 1, fm, "GPU", th, 50, 80, 90 - i / 400])


def test_device_summary_and_thermal(tmp_path):
    p = tmp_path / "run.csv"
    _write_csv(p, thermal_at=300)
    s = summarize_run(read_device_csv(p))
    assert s["frames"] == 350 and 31 < s["fps"] < 35
    assert abs(s["frame_ms"]["p50"] - 30) < 1 and s["compute_unit"] == "GPU"
    assert s["thermal_raise_min"] is not None and s["max_thermal"] == "light"
    assert 31 < s["pipeline_fps"] < 35
    assert s["fps_windows"]


def test_median_of_three_runs_and_regression(tmp_path):
    paths = []
    for i, fm in enumerate([30.0, 40.0, 35.0]):
        paths.append(tmp_path / f"r{i}.csv")
        _write_csv(paths[-1], frame_ms=fm)
    med = median_of_runs(paths)
    assert med["runs"] == 3 and abs(med["frame_ms"]["p50"] - 35) < 1
    assert not regression_check(med, {"frame_ms": {"p95": 30.0}})["passed"]
    assert regression_check(med, {"frame_ms": {"p95": med["frame_ms"]["p95"]}})["passed"]


def test_missing_columns_rejected(tmp_path):
    p = tmp_path / "bad.csv"
    p.write_text("frame,model_ms\n1,2\n")
    with pytest.raises(ValueError):
        read_device_csv(p)


def test_report_table_and_charts(tmp_path):
    stages = tmp_path / "stages.json"
    append_stage(
        stages,
        {
            "stage": "student-fp32",
            "size_mb": 20.1,
            "latency": {"p50": 20, "p95": 24, "where": "android"},
            "nyu/abs_rel": 0.11,
            "ade20k/miou": 41.0,
        },
    )
    append_stage(
        stages,
        {
            "stage": "int8",
            "size_mb": 5.2,
            "latency": {"p50": 8, "p95": 10, "where": "android"},
            "nyu/abs_rel": 0.115,
            "ade20k/miou": 40.0,
        },
    )
    append_stage(
        stages,
        {
            "stage": "int8",
            "size_mb": 5.0,
            "latency": {"p50": 8, "p95": 9, "where": "android"},
            "nyu/abs_rel": 0.116,
            "ade20k/miou": 40.1,
        },
    )
    rows = load_stages(stages)
    assert len(rows) == 2  # same stage name replaces the old record
    assert "| int8 |" in stage_table(rows)
    assert accuracy_latency_chart(rows, tmp_path / "c.png").exists()
    t = np.cumsum(np.full(100, 30.0))
    assert thermal_chart(
        {"thermal_raise_min": 0.02}, list(np.full(100, 30.0)), list(t), tmp_path / "t.png"
    ).exists()


def test_percentiles_empty():
    assert percentiles([])["n"] == 0


def test_sweep_table_takes_median_across_runs(tmp_path):
    import json

    from pocketvision.bench.device import sweep_table

    def rep(scale):
        t = lambda v: {"p50": v * scale, "p95": v * scale + 1, "mean": v * scale, "n": 300}  # noqa: E731
        rows = [
            {"unit": u, "load_ms": 100.0, "predict": t(v), "vision": t(v + 4)}
            for u, v in (("ALL", 2.0), ("CPU", 5.0))
        ]
        return {
            "model": "final_fp16",
            "device": "iPhone18,1",
            "input": "256x448",
            "warmup": 50,
            "thermal_start": 0,
            "thermal_end": 0,
            "rows": rows,
        }

    paths = []
    for k, scale in enumerate((1.0, 2.0, 3.0)):
        p = tmp_path / f"s{k}.json"
        p.write_text(json.dumps(rep(scale)), encoding="utf-8")
        paths.append(p)
    table = sweep_table(paths)
    assert "| ALL | 4.00 | 5.00 | 12.00 |" in table
    assert "| CPU | 10.00 |" in table
    assert "3 run(s)" in table
