"""Core ML (.mlpackage) export for the iOS app (conversion runs on Linux/macOS; predictions need macOS).

The default input is a Core ML *image* (RGB, 0-255, normalisation folded into the graph), so the app
passes the camera's CVPixelBuffer straight to Vision, which centre-crops and scales it on the GPU.
`image_input=False` gives a plain 1x3xHxW float tensor input instead.

Variants: fp32 (parity reference), fp16 (default for the Neural Engine), int8 (per-channel int8
weights, FP16 compute: half the size of fp16 at ~no accuracy cost). `int8_activations=True` also
quantizes activations (W8A8, calibrated; layers in `fp16_layers` skipped), but MobileNetV3's
long-tailed backbone activations do not survive 8 bits without QAT: on v0.1.0, ONNX W8A16 lost
0.5 mIoU and W16A8 lost 8.4, and Core ML W8A8 reached only 81% seg agreement.
"""

from __future__ import annotations

import logging
from collections.abc import Iterable
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from pocketvision.data.transforms import denormalize
from pocketvision.models.student import DeployWrapper

from .onnx_export import raw_outputs_to_dict

log = logging.getLogger(__name__)


def _to_pil(raw_chw: torch.Tensor) -> Image.Image:
    return Image.fromarray(raw_chw.clamp(0, 255).byte().permute(1, 2, 0).numpy(), "RGB")


def export_coreml(model: torch.nn.Module, path: str | Path, size: tuple[int, int], variant: str = "fp16",
                  calib: Iterable[torch.Tensor] | None = None, seg_output: str = "argmax",
                  upsample: bool = False, image_input: bool = True,
                  fp16_layers: Iterable[str] = (), int8_activations: bool = False) -> Path:  # fmt: skip
    import coremltools as ct

    wrapper = DeployWrapper(model.cpu().eval(), seg_output=seg_output, upsample=upsample).eval()
    example = torch.rand(1, 3, *size) * 255
    traced = torch.jit.trace(wrapper, example)
    precision = ct.precision.FLOAT32 if variant == "fp32" else ct.precision.FLOAT16
    if image_input:
        inp = ct.ImageType(
            name="image", shape=example.shape, color_layout=ct.colorlayout.RGB, scale=1.0, bias=[0, 0, 0]
        )
    else:
        inp = ct.TensorType(name="image", shape=example.shape)
    mlmodel = ct.convert(
        traced,
        inputs=[inp],
        outputs=[ct.TensorType(name="depth"), ct.TensorType(name="seg")],
        compute_precision=precision,
        compute_units=ct.ComputeUnit.ALL,
        minimum_deployment_target=ct.target.iOS17,
    )
    if variant == "int8":
        from coremltools.optimize.coreml import (
            OpLinearQuantizerConfig,
            OptimizationConfig,
            experimental,
            linear_quantize_weights,
        )

        op_cfg = OpLinearQuantizerConfig(mode="linear_symmetric", dtype="int8", granularity="per_channel")
        if int8_activations:
            raws = [im for x in (calib or []) for im in x]  # each 3xHxW raw [0, 255]
            if not raws:
                raise ValueError("W8A8 Core ML export needs calibration images")
            samples = [
                {"image": _to_pil(r) if image_input else r[None].numpy().astype(np.float32)} for r in raws
            ]
            skip = _op_names_for(mlmodel, fp16_layers)
            cfg = OptimizationConfig(global_config=op_cfg, op_name_configs={n: None for n in skip})
            if skip:
                log.info("Core ML int8: keeping %d ops in fp16 for %s", len(skip), list(fp16_layers))
            mlmodel = experimental.linear_quantize_activations(mlmodel, cfg, samples)
        else:
            cfg = OptimizationConfig(global_config=op_cfg)
        mlmodel = linear_quantize_weights(mlmodel, cfg)
    mlmodel.short_description = f"PocketVision depth + 12-class segmentation ({variant})"
    path = Path(path)
    mlmodel.save(str(path))
    return path


def _op_names_for(mlmodel, module_names: Iterable[str]) -> list[str]:
    """Best-effort map of PyTorch module names (e.g. 'backbone.conv_stem') to MIL op names."""
    keys = [m.replace(".", "_") for m in module_names]
    if not keys:
        return []
    names = []
    for fn in mlmodel._mil_program.functions.values():
        for op in fn.operations:
            if any(k in op.name for k in keys):
                names.append(op.name)
    return names


def coreml_predictor(path: str | Path, compute_units: str = "CPU_AND_NE"):
    import coremltools as ct

    mlmodel = ct.models.MLModel(str(path), compute_units=getattr(ct.ComputeUnit, compute_units))
    is_image = mlmodel.get_spec().description.input[0].type.WhichOneof("Type") == "imageType"

    def predict(x: torch.Tensor) -> dict:
        raw = (denormalize(x).clamp(0, 1) * 255).float()
        ds, ss = [], []
        for i in range(raw.shape[0]):
            feed = _to_pil(raw[i]) if is_image else raw[i : i + 1].numpy().astype(np.float32)
            out = mlmodel.predict({"image": feed})
            ds.append(np.asarray(out["depth"], dtype=np.float32))
            ss.append(np.asarray(out["seg"], dtype=np.float32))
        return raw_outputs_to_dict(np.concatenate(ds), np.concatenate(ss))

    return predict
