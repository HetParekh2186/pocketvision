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


MAX_CALIB_IMAGES = 200  # 500 at 256x256 exhausts 16 GB during percentile calibration


def quantize_onnx_int8(fp32_path: str | Path, out_path: str | Path, calib_images: Iterable[np.ndarray],
                       keep_float: Iterable[str] = ()) -> Path:  # fmt: skip
    """Static INT8 (QDQ, per-channel weights) with a calibration set of raw [0,255] NCHW images.

    Activation ranges use the 99.99th percentile, not min/max: MobileNetV3's backbone activations
    are long-tailed, and min/max ranges cost 11 NYU mIoU vs 6 for percentile (v0.1.0, 150 images).
    """
    from onnxruntime.quantization import (
        CalibrationDataReader,
        CalibrationMethod,
        QuantFormat,
        QuantType,
        quantize_static,
    )
    from onnxruntime.quantization.shape_inference import quant_pre_process

    imgs = list(calib_images)
    if len(imgs) > MAX_CALIB_IMAGES:  # percentile calibration holds every activation in RAM
        imgs = [imgs[i] for i in np.linspace(0, len(imgs) - 1, MAX_CALIB_IMAGES).round().astype(int)]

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
        str(pre), str(out_path), Reader(imgs), quant_format=QuantFormat.QDQ,
        per_channel=True, activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8,
        nodes_to_exclude=nodes_to_exclude, calibrate_method=CalibrationMethod.Percentile,
        extra_options={"CalibPercentile": 99.99},
    )  # fmt: skip
    pre.unlink(missing_ok=True)
    return out_path


def onnx_node_module(node_name: str) -> str:
    """'/model/backbone/blocks.0/blocks.0.0/conv_dw/Conv' -> 'backbone.blocks.0.0.conv_dw'.

    The exporter's scope path repeats each Sequential prefix ('blocks.0', then 'blocks.0.0'), so
    a segment that extends the previous one replaces it. The leading wrapper scope ('model', from
    DeployWrapper) and the trailing op name are dropped.
    """
    segs = [s for s in node_name.split("/") if s][:-1]
    if segs and segs[0] == "model":
        segs = segs[1:]
    parts: list[str] = []
    for seg in segs:
        if parts and seg.startswith(parts[-1] + "."):
            parts[-1] = seg
        else:
            parts.append(seg)
    return ".".join(parts)


def _nodes_matching(path: Path, module_names: Iterable[str]) -> list[str]:
    """ONNX node names belonging to the given PyTorch modules (e.g. 'backbone.conv_stem')."""
    names = list(module_names)
    if not names:
        return []
    import onnx

    graph = onnx.load(str(path)).graph
    out = []
    for n in graph.node:
        mod = onnx_node_module(n.name)
        if any(mod == m or mod.startswith(m + ".") for m in names):
            out.append(n.name)
    missing = [
        m
        for m in names
        if not any(onnx_node_module(o) == m or onnx_node_module(o).startswith(m + ".") for o in out)
    ]
    if missing:
        raise ValueError(f"layers to keep in float not found in the ONNX graph: {missing}")
    return out
