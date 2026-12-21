"""ONNX export (+ real INT8 via ONNX Runtime static QDQ quantisation).

ONNX is the portable path: it runs on every OS and in CI, it is the input to onnx2tf if you
prefer that route to LiteRT, and ORT's INT8 model gives a second, independent INT8 accuracy
number next to the LiteRT one.
"""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

import numpy as np
import torch

from pocketvision.data.transforms import denormalize
from pocketvision.models.student import DeployWrapper

INPUT_NAME = "image"
OUTPUT_NAMES = ["depth", "seg"]


def export_onnx(model: torch.nn.Module, path: str | Path, size: tuple[int, int], seg_output: str = "argmax",
                upsample: bool = False, opset: int = 17) -> Path:  # fmt: skip
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    wrapper = DeployWrapper(model.cpu().eval(), seg_output=seg_output, upsample=upsample).eval()
    dummy = torch.rand(1, 3, *size) * 255
    torch.onnx.export(
        wrapper, (dummy,), str(path), input_names=[INPUT_NAME], output_names=OUTPUT_NAMES,
        opset_version=opset, do_constant_folding=True, dynamo=False,
    )  # fmt: skip
    import onnx

    onnx.checker.check_model(str(path))
    return path


def _session(path: str | Path):
    import onnxruntime as ort

    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])


def raw_outputs_to_dict(depth: np.ndarray, seg: np.ndarray) -> dict:
    """Exported (depth, seg) -> evaluation dict. seg may be argmax ids (Bx1xhxw) or C-channel."""
    out = {"depth": torch.from_numpy(np.asarray(depth, dtype=np.float32))}
    seg_t = torch.from_numpy(np.asarray(seg, dtype=np.float32))
    out["seg"] = seg_t[:, 0].round().long() if seg_t.shape[1] == 1 else seg_t
    return out


def onnx_predictor(path: str | Path):
    sess = _session(path)

    def predict(x: torch.Tensor) -> dict:
        raw = (denormalize(x).clamp(0, 1) * 255).numpy().astype(np.float32)
        depths, segs = [], []
        for i in range(raw.shape[0]):  # exported with batch 1
            d, s = sess.run(OUTPUT_NAMES, {INPUT_NAME: raw[i : i + 1]})
            depths.append(d)
            segs.append(s)
        return raw_outputs_to_dict(np.concatenate(depths), np.concatenate(segs))

    return predict


def quantize_onnx_int8(fp32_path: str | Path, out_path: str | Path, calib_images: Iterable[np.ndarray],
                       keep_float: Iterable[str] = ()) -> Path:  # fmt: skip
    """Static INT8 (QDQ, per-channel weights) with a calibration set of raw [0,255] NCHW images."""
    from onnxruntime.quantization import CalibrationDataReader, QuantFormat, QuantType, quantize_static
    from onnxruntime.quantization.shape_inference import quant_pre_process

    class Reader(CalibrationDataReader):
        def __init__(self, imgs):
            self.it = iter([{INPUT_NAME: im.astype(np.float32)} for im in imgs])

        def get_next(self):
            return next(self.it, None)

    out_path = Path(out_path)
    pre = out_path.with_name(out_path.stem + "_pre.onnx")
    quant_pre_process(str(fp32_path), str(pre), skip_symbolic_shape=True)
    nodes_to_exclude = _nodes_matching(pre, keep_float)
    quantize_static(
        str(pre), str(out_path), Reader(calib_images), quant_format=QuantFormat.QDQ,
        per_channel=True, activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8,
        nodes_to_exclude=nodes_to_exclude,
    )  # fmt: skip
    pre.unlink(missing_ok=True)
    return out_path


def _nodes_matching(path: Path, module_names: Iterable[str]) -> list[str]:
    """Map PyTorch module names (e.g. 'backbone.conv_stem') to ONNX node names."""
    names = [n.replace(".", "/") for n in module_names]
    if not names:
        return []
    import onnx

    graph = onnx.load(str(path)).graph
    return [n.name for n in graph.node if any(f"/{m}/" in n.name or n.name.endswith(f"/{m}") for m in names)]
