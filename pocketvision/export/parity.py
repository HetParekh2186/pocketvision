"""Export parity: the converted model must match PyTorch on the same inputs.

The main project risk is silent wrongness (fast, plausible-looking, but drifted). For every
export we run the same fixed images through the PyTorch deploy graph and the exported file
and compare. Targets: seg pixel agreement >= 99% and a 99th-percentile depth error <= 2% of the
frame's depth range. The gate uses the percentile, not the max: over ~6.5M pixels, FP16
rounding at a sharp depth edge always leaves a few outliers (Core ML FP16 on v0.1.0: max 4.5%,
mean 0.3%, seg 99.6%), and one pixel should not decide whether the model is drifted. The max
is still reported.

FP16 exports get FP16_MAX_REL_ERR instead. On v0.1.0, Core ML FP16 (CI macOS runner) reached a
worst-image p99 of 3.5% with 99.6% seg agreement, while PyTorch FP16 on CUDA, which
accumulates convolutions in FP32, stayed at 0.84%. Core ML's FP16 kernels accumulate in lower
precision. Real conversion bugs look nothing like this: the broken INT8 model scores 64% / 81%.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import torch

from pocketvision.models.student import DeployWrapper

MAX_REL_ERR = 0.02  # FP32 / FP32-accumulating exports
FP16_MAX_REL_ERR = 0.05  # FP16-accumulating backends (Core ML FP16); see module docstring


@dataclass
class ParityReport:
    images: int
    depth_max_abs_err: float
    depth_max_rel_err: float  # max abs err / depth output range
    depth_mean_abs_err: float
    depth_p99_rel_err: float  # worst image's 99th-percentile abs err / depth range: the gate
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
            max_rel_err: float = MAX_REL_ERR) -> ParityReport:  # fmt: skip
    max_abs, max_rel, p99_rel, mean_abs, agree, n = 0.0, 0.0, 0.0, 0.0, 0.0, 0
    for x in images:
        a, b = ref_predict(x), test_predict(x)
        da, db = a["depth"].float(), b["depth"].float()
        err = (da - db).abs()
        rng = float(da.max() - da.min()) or 1.0
        max_abs = max(max_abs, float(err.max()))
        max_rel = max(max_rel, float(err.max()) / rng)
        p99_rel = max(p99_rel, float(torch.quantile(err.flatten()[:1_000_000], 0.99)) / rng)
        mean_abs += float(err.mean()) * x.shape[0]
        sa = a["seg"] if a["seg"].dim() == 3 else a["seg"].argmax(1)
        sb = b["seg"] if b["seg"].dim() == 3 else b["seg"].argmax(1)
        agree += float((sa == sb).float().mean()) * x.shape[0]
        n += x.shape[0]
    agree /= max(n, 1)
    return ParityReport(
        n, max_abs, max_rel, mean_abs / max(n, 1), p99_rel, agree,
        agree >= min_agreement and p99_rel <= max_rel_err,
    )  # fmt: skip
