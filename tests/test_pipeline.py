"""End-to-end: the same command trains, compresses, exports and benchmarks (on synthetic data)."""

import importlib.util
import json

import pytest

from pocketvision.cli import main


@pytest.mark.slow
@pytest.mark.skipif(importlib.util.find_spec("onnxruntime") is None, reason="needs onnxruntime")
def test_pipeline_end_to_end(tmp_path):
    runs = tmp_path / "runs"
    assert main(["pipeline", "configs/ci.yaml", f"runs_dir={runs.as_posix()}", "train.epochs=1", "quant.method=qat",
                 "quant.qat_epochs=1"]) == 0  # fmt: skip
    stages = json.loads((runs / "stages.json").read_text(encoding="utf-8"))
    names = [s["stage"] for s in stages]
    assert "student-fp32" in names and "final-onnx-fp32" in names and "final-onnx-int8" in names
    fp32 = next(s for s in stages if s["stage"] == "final-onnx-fp32")
    assert fp32["parity"]["passed"] and fp32["parity"]["seg_pixel_agreement"] >= 0.99
    int8 = next(s for s in stages if s["stage"] == "final-onnx-int8")
    assert int8["size_mb"] < fp32["size_mb"]
    assert (runs / "report" / "stages.md").exists() and (runs / "export" / "models.json").exists()
    assert (runs / "quant" / "sensitivity.json").exists()


def test_cli_help_lists_every_stage(capsys):
    with pytest.raises(SystemExit):
        main(["--help"])
    out = capsys.readouterr().out
    for cmd in [
        "cache-teachers",
        "backbones",
        "train",
        "prune",
        "quantize",
        "export",
        "bench-device",
        "device-csv",
        "golden",
        "pipeline",
    ]:
        assert cmd in out
