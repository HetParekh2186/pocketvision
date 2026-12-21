"""Export parity: the converted model must match PyTorch on the same inputs.

The main project risk is silent wrongness (fast, plausible-looking, but drifted). For every
export we run the same fixed images through the PyTorch deploy graph and the exported file
and compare. Targets: FP32 seg pixel agreement >= 99% and a small depth error.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import torch

from pocketvision.models.student import DeployWrapper


@dataclass
class ParityReport:
    images: int
    depth_max_abs_err: float
    depth_max_rel_err: float  # max abs err / depth output range
    depth_mean_abs_err: float
    seg_pixel_agreement: float
    passed: bool

    def to_dict(self) -> dict:
        return asdict(self)


def reference_predictor(model: torch.nn.Module, seg_output: str = "argmax", upsample: bool = False):
    from pocketvision.data.transforms import denormalize

    from .onnx_export import raw_outputs_to_dict

    wrapper = DeployWrapper(model.cpu().eval(), seg_output=seg_output, upsample=upsample).eval()

    @torch.no_grad()
    def predict(x: torch.Tensor) -> dict:
        d, s = wrapper(denormalize(x).clamp(0, 1) * 255)
        return raw_outputs_to_dict(d.numpy(), s.numpy())

    return predict


@torch.no_grad()
def compare(ref_predict, test_predict, images: list[torch.Tensor], min_agreement: float = 0.99,
            max_rel_err: float = 0.02) -> ParityReport:  # fmt: skip
    max_abs, max_rel, mean_abs, agree, n = 0.0, 0.0, 0.0, 0.0, 0
    for x in images:
        a, b = ref_predict(x), test_predict(x)
        da, db = a["depth"].float(), b["depth"].float()
        err = (da - db).abs()
        rng = float(da.max() - da.min()) or 1.0
        max_abs = max(max_abs, float(err.max()))
        max_rel = max(max_rel, float(err.max()) / rng)
        mean_abs += float(err.mean()) * x.shape[0]
        sa = a["seg"] if a["seg"].dim() == 3 else a["seg"].argmax(1)
        sb = b["seg"] if b["seg"].dim() == 3 else b["seg"].argmax(1)
        agree += float((sa == sb).float().mean()) * x.shape[0]
        n += x.shape[0]
    agree /= max(n, 1)
    return ParityReport(
        n, max_abs, max_rel, mean_abs / max(n, 1), agree, agree >= min_agreement and max_rel <= max_rel_err
    )
