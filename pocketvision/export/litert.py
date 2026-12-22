"""LiteRT (.tflite) export for Android via litert-torch (formerly AI Edge Torch) (Linux / macOS; use WSL or CI on Windows).

Variants:
  fp32 : reference export, must pass the parity test
  fp16 : float16 weights (half the file size; needs tensorflow for the converter flags)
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


def _backend():
    """litert-torch (current name) or ai-edge-torch (deprecated name); same API."""
    try:
        import litert_torch as backend

        return backend, "_litert_converter_flags"
    except ImportError:
        pass
    try:
        import ai_edge_torch as backend

        return backend, "_ai_edge_converter_flags"
    except ImportError as e:  # pragma: no cover - platform dependent
        raise RuntimeError(
            "litert-torch is not installed (Linux/macOS only). On Windows run this step in WSL or let CI "
            "do it: `pip install -e .[litert]`."
        ) from e


def _pt2e():
    """prepare/convert_pt2e moved from torch.ao to torchao in newer PyTorch."""
    try:
        from torchao.quantization.pt2e.quantize_pt2e import convert_pt2e, prepare_pt2e
    except ImportError:
        from torch.ao.quantization.quantize_pt2e import convert_pt2e, prepare_pt2e
    return prepare_pt2e, convert_pt2e


def export_litert(model: torch.nn.Module, path: str | Path, size: tuple[int, int], variant: str = "fp32",
                  calib: Iterable[torch.Tensor] | None = None, fp16_layers: Iterable[str] = (),
                  seg_output: str = "argmax", upsample: bool = False) -> Path:  # fmt: skip
    lt, flags_kw = _backend()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    wrapper = DeployWrapper(model.cpu().eval(), seg_output=seg_output, upsample=upsample).eval()
    nhwc = lt.to_channel_last_io(wrapper, args=[0], outputs=[0, 1]).eval()
    sample = (torch.rand(1, *size, 3) * 255,)

    if variant == "fp32":
        edge = lt.convert(nhwc, sample)
    elif variant == "fp16":
        try:
            import tensorflow as tf
        except ImportError as e:
            raise RuntimeError(
                "fp16 .tflite needs tensorflow for the converter flags (pip install tensorflow-cpu). The GPU "
                "delegate already runs fp32 models in fp16, so this variant only halves the file size."
            ) from e

        flags = {
            "optimizations": [tf.lite.Optimize.DEFAULT],
            "target_spec": {"supported_types": [tf.float16]},
        }
        edge = lt.convert(nhwc, sample, **{flags_kw: flags})
    elif variant == "int8":
        qmod = __import__(f"{lt.__name__}.quantize.pt2e_quantizer", fromlist=["PT2EQuantizer"])
        PT2EQuantizer, get_symmetric_quantization_config = (
            qmod.PT2EQuantizer,
            qmod.get_symmetric_quantization_config,
        )
        QuantConfig = __import__(f"{lt.__name__}.quantize.quant_config", fromlist=["QuantConfig"]).QuantConfig
        prepare_pt2e, convert_pt2e = _pt2e()

        quantizer = PT2EQuantizer().set_global(
            get_symmetric_quantization_config(is_per_channel=True, is_dynamic=False)
        )
        skipped = []
        for name in fp16_layers:  # mixed precision: leave sensitive layers in float
            try:
                quantizer.set_module_name(f"model.{name}", None)
                skipped.append(name)
            except (AttributeError, AssertionError, NotImplementedError):
                pass
        if fp16_layers and not skipped:
            log.warning(
                "this litert-torch PT2E quantizer cannot keep modules in float; %s stay int8 in the LiteRT "
                "export (the ONNX int8 export honours them; *_fp16.tflite is the all-float fallback)",
                list(fp16_layers),
            )
        export_fn = getattr(torch.export, "export_for_training", torch.export.export)  # removed in torch 2.9+
        graph = export_fn(nhwc, sample).module()
        graph = prepare_pt2e(graph, quantizer)
        n = 0
        for x in calib or []:  # x: Bx3xHxW raw [0,255]
            for im in x:
                graph(im.permute(1, 2, 0)[None].float())
                n += 1
        if n == 0:
            raise ValueError("int8 export needs calibration images")
        graph = convert_pt2e(graph, fold_quantize=False)
        edge = lt.convert(graph, sample, quant_config=QuantConfig(pt2e_quantizer=quantizer))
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
            vals = [_dequantize(it.get_tensor(o["index"]), o) for o in outs]
            # NHWC -> NCHW; the depth output is the one with exactly 1 channel and a float range.
            vals = [v.transpose(0, 3, 1, 2) for v in vals]
            d, s = _order_outputs(vals, outs)
            depths.append(d)
            segs.append(s)
        return raw_outputs_to_dict(np.concatenate(depths), np.concatenate(segs))

    return predict


def _dequantize(v: np.ndarray, detail: dict) -> np.ndarray:
    """INT8 exports may quantise output tensors too: map back to float with (scale, zero_point)."""
    if v.dtype in (np.int8, np.uint8, np.int16):
        scale, zero = detail.get("quantization", (0.0, 0))
        if scale:
            return (v.astype(np.float32) - zero) * scale
    return v.astype(np.float32)


def _order_outputs(vals: list[np.ndarray], details: list[dict]) -> tuple[np.ndarray, np.ndarray]:
    names = [d.get("name", "") for d in details]
    if any("depth" in n for n in names):
        i = next(i for i, n in enumerate(names) if "depth" in n)
        return vals[i], vals[1 - i]
    return vals[0], vals[1]  # converter keeps output order
