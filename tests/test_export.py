"""Export parity tests: exported models must agree with PyTorch on the same images."""

import importlib.util

import pytest
import torch

from pocketvision.data.datasets import SyntheticDataset
from pocketvision.export.parity import compare, reference_predictor
from pocketvision.models.student import Student, StudentConfig

pytestmark = pytest.mark.export
onnx_missing = importlib.util.find_spec("onnxruntime") is None
litert_missing = (
    importlib.util.find_spec("litert_torch") is None and importlib.util.find_spec("ai_edge_torch") is None
)


def _model():
    torch.manual_seed(0)
    m = Student(StudentConfig(backbone="mobilenetv3_small_100", pretrained=False, decoder_width=16)).eval()
    # Give BN non-trivial statistics so the parity check is meaningful.
    m.train()
    with torch.no_grad():
        for i in range(3):
            m(torch.stack([SyntheticDataset(4, (64, 64), seed=i)[j]["image"] for j in range(4)]))
    return m.eval()


def _images(n=3):
    ds = SyntheticDataset(n, (64, 64), seed=7)
    return [ds[i]["image"][None] for i in range(n)]


@pytest.mark.skipif(onnx_missing, reason="onnxruntime not installed")
def test_onnx_fp32_parity(tmp_path):
    from pocketvision.export.onnx_export import export_onnx, onnx_predictor

    m = _model()
    path = export_onnx(m, tmp_path / "m.onnx", (64, 64))
    rep = compare(reference_predictor(m), onnx_predictor(path), _images())
    assert rep.passed, rep
    assert rep.seg_pixel_agreement >= 0.99 and rep.depth_max_rel_err < 1e-3


@pytest.mark.skipif(onnx_missing, reason="onnxruntime not installed")
def test_onnx_int8_runs_and_stays_close(tmp_path):
    from pocketvision.data.transforms import denormalize
    from pocketvision.export.onnx_export import export_onnx, onnx_predictor, quantize_onnx_int8

    m = _model()
    fp32 = export_onnx(m, tmp_path / "m.onnx", (64, 64))
    calib = [(denormalize(x[0]) * 255).clamp(0, 255)[None].numpy() for x in _images(8)]
    int8 = quantize_onnx_int8(fp32, tmp_path / "m_int8.onnx", calib, keep_float=["backbone.conv_stem"])
    assert int8.stat().st_size < fp32.stat().st_size
    rep = compare(reference_predictor(m), onnx_predictor(int8), _images())
    assert rep.seg_pixel_agreement > 0.5  # untrained tiny model; real budget is checked on eval sets


@pytest.mark.skipif(litert_missing, reason="litert-torch not installed (Linux/macOS)")
def test_litert_fp32_parity(tmp_path):
    from pocketvision.export.litert import export_litert, tflite_predictor

    m = _model()
    path = export_litert(m, tmp_path / "m.tflite", (64, 64), variant="fp32")
    rep = compare(reference_predictor(m), tflite_predictor(path), _images())
    assert rep.passed, rep


@pytest.mark.skipif(litert_missing, reason="litert-torch not installed (Linux/macOS)")
def test_litert_int8_with_float_fallback(tmp_path):
    from pocketvision.data.transforms import denormalize
    from pocketvision.export.litert import export_litert, tflite_predictor

    m = _model()
    calib = [(denormalize(x) * 255).clamp(0, 255) for x in _images(6)]
    fp32 = export_litert(m, tmp_path / "m.tflite", (64, 64), variant="fp32")
    int8 = export_litert(m, tmp_path / "m_int8.tflite", (64, 64), variant="int8", calib=calib,
                         fp16_layers=["backbone.conv_stem"])  # fmt: skip
    assert int8.stat().st_size < 0.6 * fp32.stat().st_size
    rep = compare(reference_predictor(m), tflite_predictor(int8), _images())
    assert rep.seg_pixel_agreement > 0.5


coreml_missing = importlib.util.find_spec("coremltools") is None


@pytest.mark.skipif(
    coreml_missing or __import__("platform").system() != "Darwin", reason="Core ML predictions need macOS"
)
@pytest.mark.parametrize("variant", ["fp32", "fp16", "int8"])
def test_coreml_parity(tmp_path, variant):
    from pocketvision.data.transforms import denormalize
    from pocketvision.export.coreml import coreml_predictor, export_coreml

    m = _model()
    calib = [(denormalize(x) * 255).clamp(0, 255) for x in _images(6)]
    path = export_coreml(m, tmp_path / f"m_{variant}.mlpackage", (64, 64), variant, calib=calib)
    rep = compare(reference_predictor(m), coreml_predictor(path, "CPU_ONLY"), _images())
    if variant == "fp32":
        assert rep.passed, rep
    else:
        assert rep.seg_pixel_agreement > (0.95 if variant == "fp16" else 0.5), rep


def test_parity_gate_ignores_isolated_outlier_pixels():
    from pocketvision.export.parity import compare

    x = [torch.zeros(1, 3, 32, 32)]
    depth = torch.linspace(0, 1, 32 * 32).reshape(1, 32, 32)
    seg = torch.zeros(1, 32, 32, dtype=torch.long)
    spiky = depth.clone()
    spiky[0, 0, 0] += 0.2  # one pixel off by 20% of the range
    ref = lambda _: {"depth": depth, "seg": seg}  # noqa: E731
    rep = compare(ref, lambda _: {"depth": spiky, "seg": seg}, x)
    assert rep.passed and rep.depth_max_rel_err > 0.19 and rep.depth_p99_rel_err < 1e-6
    drift = lambda _: {"depth": depth * 1.1, "seg": seg}  # noqa: E731
    assert not compare(ref, drift, x).passed


def test_onnx_node_module_rebuilds_pytorch_names():
    from pocketvision.export.onnx_export import onnx_node_module

    assert (
        onnx_node_module("/model/backbone/blocks.0/blocks.0.0/conv_dw/Conv") == "backbone.blocks.0.0.conv_dw"
    )
    assert onnx_node_module("/model/backbone/conv_stem/Conv") == "backbone.conv_stem"
    assert onnx_node_module("/model/depth_head/head/Conv") == "depth_head.head"
