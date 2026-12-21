"""Portable INT8 simulation in plain PyTorch (runs anywhere, including Windows and CI).

Used for three things that do not depend on the export backend:
  * layer-by-layer sensitivity: quantise one layer at a time and measure output error
  * a quick INT8 accuracy estimate before the real conversion
  * quantisation-aware training (fake quant with straight-through gradients)

Scheme (what mobile NPUs typically run): weights symmetric per-output-channel int8,
activations (the input of every conv / linear) asymmetric per-tensor uint8 with ranges from
calibration. The real INT8 model still comes from the exporter (LiteRT / Core ML / ONNX QDQ);
its accuracy is measured separately on the exported file.
"""

from __future__ import annotations

from collections.abc import Iterable

import torch
import torch.nn as nn
import torch.nn.functional as F

from pocketvision.train.losses import align_scale_shift

QUANT_TYPES = (nn.Conv2d, nn.Linear)


def quantizable_layers(model: nn.Module) -> dict[str, nn.Module]:
    return {n: m for n, m in model.named_modules() if isinstance(m, QUANT_TYPES)}


def fake_quant_weight(w: torch.Tensor, bits: int = 8) -> torch.Tensor:
    qmax = 2 ** (bits - 1) - 1
    flat = w.detach().reshape(w.shape[0], -1)
    scale = (flat.abs().amax(1) / qmax).clamp(min=1e-8)
    zero = torch.zeros_like(scale, dtype=torch.int32)
    return torch.fake_quantize_per_channel_affine(w, scale, zero, 0, -qmax - 1, qmax)


class _ActObserver:
    def __init__(self, momentum: float = 0.1):
        self.min = None
        self.max = None
        self.momentum = momentum

    def update(self, x: torch.Tensor) -> None:
        lo, hi = float(x.detach().min()), float(x.detach().max())
        if self.min is None:
            self.min, self.max = lo, hi
        else:
            self.min = min(self.min, lo)
            self.max = max(self.max, hi)

    def qparams(self, bits: int = 8) -> tuple[float, int]:
        lo, hi = min(self.min or 0.0, 0.0), max(self.max or 0.0, 0.0)
        qmax = 2**bits - 1
        scale = max((hi - lo) / qmax, 1e-8)
        zero = int(round(-lo / scale))
        return scale, max(0, min(qmax, zero))


class QuantSim:
    """Attach fake quantisation to selected conv/linear layers via hooks (no graph rewrite)."""

    def __init__(self, model: nn.Module, bits: int = 8):
        self.model = model
        self.bits = bits
        self.layers = quantizable_layers(model)
        self.observers = {n: _ActObserver() for n in self.layers}
        self.active: set[str] = set()
        self.calibrating = False
        self._handles = []
        for name, mod in self.layers.items():
            self._handles.append(mod.register_forward_pre_hook(self._make_hook(name)))

    def _make_hook(self, name: str):
        def hook(mod: nn.Module, args):
            x = args[0]
            if self.calibrating:
                self.observers[name].update(x)
                return None
            if name not in self.active or self.observers[name].min is None:
                return None
            scale, zero = self.observers[name].qparams(self.bits)
            xq = torch.fake_quantize_per_tensor_affine(x, scale, zero, 0, 2**self.bits - 1)
            return (xq, *args[1:])

        return hook

    def _weight_forward(self, mod: nn.Module):
        orig = mod.forward

        def forward(x):
            w = fake_quant_weight(mod.weight, self.bits)
            if isinstance(mod, nn.Conv2d):
                return F.conv2d(x, w, mod.bias, mod.stride, mod.padding, mod.dilation, mod.groups)
            return F.linear(x, w, mod.bias)

        return orig, forward

    @torch.no_grad()
    def calibrate(self, batches: Iterable[torch.Tensor], device: torch.device | str = "cpu") -> None:
        self.calibrating = True
        was = self.model.training
        self.model.eval()
        for x in batches:
            self.model(x.to(device))
        self.model.train(was)
        self.calibrating = False

    def enable(self, names: Iterable[str] | None = None, skip: Iterable[str] = ()) -> None:
        self.disable()
        names = set(self.layers if names is None else names) - set(skip)
        for n in names:
            mod = self.layers[n]
            orig, fq = self._weight_forward(mod)
            mod._pv_orig_forward = orig
            mod.forward = fq
        self.active = names

    def disable(self) -> None:
        for n in self.active:
            mod = self.layers[n]
            if hasattr(mod, "_pv_orig_forward"):
                mod.forward = mod._pv_orig_forward
                del mod._pv_orig_forward
        self.active = set()

    def remove(self) -> None:
        self.disable()
        for h in self._handles:
            h.remove()
        self._handles = []


@torch.no_grad()
def output_error(ref: dict, out: dict) -> dict[str, float]:
    """Depth: scale/shift-aligned relative error; seg: share of pixels whose argmax changed."""
    err = {}
    if "depth" in ref:
        r, o = ref["depth"].float(), out["depth"].float()
        mask = r > 1e-6
        s, t = align_scale_shift(o, r, mask)
        err["depth_rel_err"] = float((((s * o + t) - r).abs() / r.clamp(min=1e-6))[mask].mean())
    if "seg" in ref:
        err["seg_disagree"] = float((ref["seg"].argmax(1) != out["seg"].argmax(1)).float().mean())
    return err


@torch.no_grad()
def layer_sensitivity(
    model: nn.Module, calib: list[torch.Tensor], evals: list[torch.Tensor], device="cpu"
) -> list[dict]:
    """Quantise one layer at a time; rank layers by how much that alone moves the outputs."""
    model = model.to(device).eval()
    refs = [{k: v for k, v in model(x.to(device)).items() if k in ("depth", "seg")} for x in evals]
    sim = QuantSim(model)
    sim.calibrate(calib, device)
    rows = []
    for name in sim.layers:
        sim.enable([name])
        errs = [output_error(r, model(x.to(device))) for r, x in zip(refs, evals, strict=True)]
        row = {"layer": name, **{k: sum(e[k] for e in errs) / len(errs) for k in errs[0]}}
        row["score"] = row.get("depth_rel_err", 0.0) + row.get("seg_disagree", 0.0)
        rows.append(row)
    sim.remove()
    return sorted(rows, key=lambda r: r["score"], reverse=True)


@torch.no_grad()
def simulate_int8(
    model: nn.Module, calib: list[torch.Tensor], skip: Iterable[str] = (), device="cpu"
) -> QuantSim:
    """Return an enabled QuantSim (all layers except `skip`); call .remove() when done."""
    sim = QuantSim(model.to(device).eval())
    sim.calibrate(calib, device)
    sim.enable(skip=skip)
    return sim
