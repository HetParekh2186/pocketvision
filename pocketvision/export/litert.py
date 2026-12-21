"""LiteRT (.tflite) export for Android via AI Edge Torch (Linux / macOS; use WSL or CI on Windows).

Variants:
  fp32 : reference export, must pass the parity test
  fp16 : float16 weights (GPU delegate friendly)
  int8 : PT2E static quantisation, per-channel symmetric weights, calibrated on own-video
         frames; modules listed in `fp16_layers` are left in float (mixed precision)

Inputs/outputs are converted to channels-last (NHWC) so the Android app can hand over the
camera buffer without a transpose: input 1xHxWx3 float32 in [0, 255].
"""

from __future__ import annotations

import logging
from collections.abc import Iterable
from pathlib import Path

import numpy as np
import torch

from pocketvision.data.transforms import denormalize
from pocketvision.models.student import DeployWrapper

from .onnx_export import raw_outputs_to_dict

log = logging.getLogger(__name__)


def _require():
    try:
        import ai_edge_torch  # noqa: F401
    except ImportError as e:  # pragma: no cover - platform dependent
        raise RuntimeError(
            "ai-edge-torch is not installed (Linux/macOS only). On Windows run this step in WSL or let CI "
            "do it: `pip install -e .[litert]`."
        ) from e


def export_litert(model: torch.nn.Module, path: str | Path, size: tuple[int, int], variant: str = "fp32",
                  calib: Iterable[torch.Tensor] | None = None, fp16_layers: Iterable[str] = (),
                  seg_output: str = "argmax", upsample: bool = False) -> Path:  # fmt: skip
    _require()
    import ai_edge_torch

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    wrapper = DeployWrapper(model.cpu().eval(), seg_output=seg_output, upsample=upsample).eval()
    nhwc = ai_edge_torch.to_channel_last_io(wrapper, args=[0], outputs=[0, 1])
    sample = (torch.rand(1, *size, 3) * 255,)

    if variant == "fp32":
        edge = ai_edge_torch.convert(nhwc, sample)
    elif variant == "fp16":
        import tensorflow as tf

        flags = {
            "optimizations": [tf.lite.Optimize.DEFAULT],
            "target_spec": {"supported_types": [tf.float16]},
        }
        edge = ai_edge_torch.convert(nhwc, sample, _ai_edge_converter_flags=flags)
    elif variant == "int8":
        from ai_edge_torch.quantize.pt2e_quantizer import PT2EQuantizer, get_symmetric_quantization_config
        from ai_edge_torch.quantize.quant_config import QuantConfig
        from torch.ao.quantization.quantize_pt2e import convert_pt2e, prepare_pt2e

        quantizer = PT2EQuantizer().set_global(
            get_symmetric_quantization_config(is_per_channel=True, is_dynamic=False)
        )
        for name in fp16_layers:  # mixed precision: leave sensitive layers in float
            try:
                quantizer.set_module_name(f"model.{name}", None)
            except AttributeError:
                log.warning("this ai-edge-torch quantizer cannot skip modules by name; %s stays int8", name)
        graph = torch.export.export_for_training(nhwc, sample).module()
        graph = prepare_pt2e(graph, quantizer)
        n = 0
        for x in calib or []:  # x: Bx3xHxW raw [0,255]
            for im in x:
                graph(im.permute(1, 2, 0)[None].float())
                n += 1
        if n == 0:
            raise ValueError("int8 export needs calibration images")
        graph = convert_pt2e(graph, fold_quantize=False)
        edge = ai_edge_torch.convert(graph, sample, quant_config=QuantConfig(pt2e_quantizer=quantizer))
    else:
        raise ValueError(f"unknown variant {variant}")
    edge.export(str(path))
    return path


def _interpreter(path: str | Path):
    try:
        from ai_edge_litert.interpreter import Interpreter
    except ImportError:  # pragma: no cover
        from tensorflow.lite.python.interpreter import Interpreter
    it = Interpreter(model_path=str(path), num_threads=4)
    it.allocate_tensors()
    return it


def tflite_predictor(path: str | Path):
    it = _interpreter(path)
    inp = it.get_input_details()[0]
    outs = it.get_output_details()

    def predict(x: torch.Tensor) -> dict:
        raw = (denormalize(x).clamp(0, 1) * 255).permute(0, 2, 3, 1).numpy().astype(np.float32)
        depths, segs = [], []
        for i in range(raw.shape[0]):
            it.set_tensor(inp["index"], raw[i : i + 1])
            it.invoke()
            vals = [it.get_tensor(o["index"]) for o in outs]
            # NHWC -> NCHW; the depth output is the one with exactly 1 channel and a float range.
            vals = [v.transpose(0, 3, 1, 2) for v in vals]
            d, s = _order_outputs(vals, outs)
            depths.append(d)
            segs.append(s)
        return raw_outputs_to_dict(np.concatenate(depths), np.concatenate(segs))

    return predict


def _order_outputs(vals: list[np.ndarray], details: list[dict]) -> tuple[np.ndarray, np.ndarray]:
    names = [d.get("name", "") for d in details]
    if any("depth" in n for n in names):
        i = next(i for i, n in enumerate(names) if "depth" in n)
        return vals[i], vals[1 - i]
    return vals[0], vals[1]  # converter keeps output order
