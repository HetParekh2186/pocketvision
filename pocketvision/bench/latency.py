"""Latency measurement.

On-device numbers are the only ones that count. Two tools:
  * android_benchmark: pushes a .tflite to a USB-connected phone and runs the LiteRT
    `benchmark_model` tool with the CPU / GPU / NNAPI delegate (stage 1 backbone choice,
    every later stage).
  * desktop_latency: ONNX Runtime CPU timing on this machine. A proxy for CI regressions and
    quick sanity checks only; never reported as phone latency.
"""

from __future__ import annotations

import re
import shutil
import subprocess
import time
from pathlib import Path

import numpy as np

DEVICE_DIR = "/data/local/tmp/pocketvision"
BENCHMARK_BIN = f"{DEVICE_DIR}/benchmark_model"
BENCHMARK_HELP = (
    "LiteRT benchmark_model binary not found on the phone. Download the prebuilt android_aarch64 "
    "benchmark_model from https://ai.google.dev/edge/litert/models/measurement#native_benchmark_binary "
    f"and run: adb push benchmark_model {BENCHMARK_BIN} && adb shell chmod +x {BENCHMARK_BIN}"
)


def percentiles(ms: list[float] | np.ndarray) -> dict[str, float]:
    a = np.asarray(ms, dtype=np.float64)
    if a.size == 0:
        return {"p50": float("nan"), "p95": float("nan"), "mean": float("nan"), "n": 0}
    return {
        "p50": float(np.percentile(a, 50)),
        "p95": float(np.percentile(a, 95)),
        "mean": float(a.mean()),
        "n": int(a.size),
    }


def desktop_latency(
    onnx_path: str | Path, size: tuple[int, int], runs: int = 200, warmup: int = 20, threads: int = 4
) -> dict:
    import onnxruntime as ort

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = threads
    sess = ort.InferenceSession(str(onnx_path), opts, providers=["CPUExecutionProvider"])
    x = (np.random.default_rng(0).random((1, 3, *size)) * 255).astype(np.float32)
    name = sess.get_inputs()[0].name
    for _ in range(warmup):
        sess.run(None, {name: x})
    times = []
    for _ in range(runs):
        t0 = time.perf_counter()
        sess.run(None, {name: x})
        times.append((time.perf_counter() - t0) * 1000)
    return {"where": "desktop-onnxruntime-cpu (proxy)", **percentiles(times)}


def _adb(*args: str, check: bool = True) -> str:
    adb = shutil.which("adb")
    if adb is None:
        raise RuntimeError("adb not found on PATH (Android SDK platform-tools)")
    r = subprocess.run([adb, *args], capture_output=True, text=True, check=False)
    if check and r.returncode != 0:
        raise RuntimeError(f"adb {' '.join(args)} failed: {r.stderr.strip()}")
    return r.stdout + r.stderr


_STAT_RE = re.compile(r"(\w+)=([-\d.]+)")


def parse_benchmark_output(text: str) -> dict:
    """Parse LiteRT benchmark_model stdout. Times are reported in microseconds."""
    out: dict = {}
    m = re.search(r"Inference timings in us: (.*)", text)
    if m:
        for part in m.group(1).split(","):
            if ":" in part:
                k, v = part.split(":", 1)
                key = k.strip().lower().replace(" ", "_").replace("(", "").replace(")", "")
                try:
                    out[f"{key}_ms"] = float(v.strip()) / 1000
                except ValueError:
                    pass
    # Last "count=... avg=... p95=..." line is the steady-state inference stat.
    stat_lines = [ln for ln in text.splitlines() if "count=" in ln and "avg=" in ln]
    if stat_lines:
        stats = dict(_STAT_RE.findall(stat_lines[-1]))
        for k in ("min", "max", "avg", "std", "median", "p5", "p95"):
            if k in stats:
                out[f"{k}_ms"] = float(stats[k]) / 1000
        out["count"] = int(float(stats.get("count", 0)))
    mem = re.search(r"Peak memory footprint \(MB\): init=([\d.]+) overall=([\d.]+)", text)
    if mem:
        out["peak_mem_init_mb"], out["peak_mem_overall_mb"] = float(mem.group(1)), float(mem.group(2))
    if "p95_ms" not in out and "avg_ms" in out:
        out["p95_ms"] = None  # older binaries do not print percentiles; use the app's benchmark mode
    return out


def android_benchmark(
    tflite_path: str | Path, delegate: str = "gpu", runs: int = 1000, warmup: int = 50, threads: int = 4
) -> dict:
    tflite_path = Path(tflite_path)
    _adb("shell", "mkdir", "-p", DEVICE_DIR)
    if "No such file" in _adb("shell", "ls", BENCHMARK_BIN, check=False):
        raise RuntimeError(BENCHMARK_HELP)
    remote = f"{DEVICE_DIR}/{tflite_path.name}"
    _adb("push", str(tflite_path), remote)
    flags = [f"--graph={remote}", f"--num_runs={runs}", f"--warmup_runs={warmup}", f"--num_threads={threads}",
             "--report_peak_memory_footprint=true"]  # fmt: skip
    if delegate == "gpu":
        flags.append("--use_gpu=true")
    elif delegate == "nnapi":
        flags.append("--use_nnapi=true")
    elif delegate != "cpu":
        raise ValueError(delegate)
    text = _adb("shell", BENCHMARK_BIN, *flags)
    model = _adb("shell", "getprop", "ro.product.model", check=False).strip()
    soc = _adb("shell", "getprop", "ro.soc.model", check=False).strip()
    return {
        "where": f"android:{model}:{soc}:{delegate}",
        "file": tflite_path.name,
        **parse_benchmark_output(text),
    }
