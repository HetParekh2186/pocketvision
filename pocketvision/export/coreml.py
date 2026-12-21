"""Core ML (.mlpackage) export for the iOS path (needs macOS to run predictions)."""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

import numpy as np
import torch

from pocketvision.data.transforms import denormalize
from pocketvision.models.student import DeployWrapper

from .onnx_export import raw_outputs_to_dict


def export_coreml(model: torch.nn.Module, path: str | Path, size: tuple[int, int], variant: str = "fp16",
                  calib: Iterable[torch.Tensor] | None = None, seg_output: str = "argmax",
                  upsample: bool = False) -> Path:  # fmt: skip
    import coremltools as ct

    wrapper = DeployWrapper(model.cpu().eval(), seg_output=seg_output, upsample=upsample).eval()
    example = torch.rand(1, 3, *size) * 255
    traced = torch.jit.trace(wrapper, example)
    precision = ct.precision.FLOAT32 if variant == "fp32" else ct.precision.FLOAT16
    mlmodel = ct.convert(
        traced,
        inputs=[ct.TensorType(name="image", shape=example.shape)],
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

        op_cfg = OpLinearQuantizerConfig(mode="linear_symmetric", dtype="int8")
        cfg = OptimizationConfig(global_config=op_cfg)
        samples = [{"image": im[None].numpy().astype(np.float32)} for x in (calib or []) for im in x]
        mlmodel = experimental.linear_quantize_activations(mlmodel, cfg, samples)
        mlmodel = linear_quantize_weights(mlmodel, cfg)
    path = Path(path)
    mlmodel.save(str(path))
    return path


def coreml_predictor(path: str | Path):
    import coremltools as ct

    mlmodel = ct.models.MLModel(str(path), compute_units=ct.ComputeUnit.CPU_AND_NE)

    def predict(x: torch.Tensor) -> dict:
        raw = (denormalize(x).clamp(0, 1) * 255).numpy().astype(np.float32)
        ds, ss = [], []
        for i in range(raw.shape[0]):
            out = mlmodel.predict({"image": raw[i : i + 1]})
            ds.append(out["depth"])
            ss.append(out["seg"])
        return raw_outputs_to_dict(np.concatenate(ds), np.concatenate(ss))

    return predict
