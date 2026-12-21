"""Teacher wrappers (Hugging Face): Depth Anything V2 and SegFormer-B5 (ADE20K, 150 classes).

Both take a batch of RGB images in [0, 1] (Bx3xHxW, any size) and return outputs resized to a
requested size, so they can be used for caching pseudo-labels and as eval predictors.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from pocketvision.data.labels import ADE20K_MERGE
from pocketvision.data.transforms import denormalize

IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def _resize_keep_multiple(x: torch.Tensor, short: int, multiple: int) -> torch.Tensor:
    h, w = x.shape[-2:]
    s = short / min(h, w)
    nh = max(multiple, int(round(h * s / multiple)) * multiple)
    nw = max(multiple, int(round(w * s / multiple)) * multiple)
    return F.interpolate(x, size=(nh, nw), mode="bicubic", align_corners=False).clamp(0, 1)


class DepthTeacher(torch.nn.Module):
    """Depth Anything V2. Relative variant -> disparity (larger = nearer); metric -> metres."""

    def __init__(self, model_id: str, device: torch.device, fp16: bool = True, input_size: int = 518):
        super().__init__()
        from transformers import AutoModelForDepthEstimation

        self.metric = "metric" in model_id.lower()
        dtype = torch.float16 if fp16 and device.type == "cuda" else torch.float32
        self.net = AutoModelForDepthEstimation.from_pretrained(model_id, dtype=dtype).to(device).eval()
        self.device, self.dtype, self.input_size = device, dtype, input_size

    @torch.no_grad()
    def forward(self, rgb01: torch.Tensor, out_size: tuple[int, int]) -> torch.Tensor:
        x = _resize_keep_multiple(rgb01.to(self.device), self.input_size, 14)
        x = ((x - IMAGENET_MEAN.to(x.device)) / IMAGENET_STD.to(x.device)).to(self.dtype)
        pred = self.net(pixel_values=x).predicted_depth  # B x h x w
        pred = F.interpolate(pred[:, None].float(), size=out_size, mode="bilinear", align_corners=False)
        return pred.clamp(min=0)


class SegTeacher(torch.nn.Module):
    """SegFormer (ADE20K-150) with probabilities merged down to the 12 demo classes."""

    def __init__(self, model_id: str, device: torch.device, fp16: bool = True, input_size: int = 640):
        super().__init__()
        from transformers import AutoModelForSemanticSegmentation

        dtype = torch.float16 if fp16 and device.type == "cuda" else torch.float32
        self.net = AutoModelForSemanticSegmentation.from_pretrained(model_id, dtype=dtype).to(device).eval()
        self.merge = torch.from_numpy(ADE20K_MERGE).to(device)
        self.device, self.dtype, self.input_size = device, dtype, input_size

    @torch.no_grad()
    def probs150(self, rgb01: torch.Tensor, out_size: tuple[int, int]) -> torch.Tensor:
        x = _resize_keep_multiple(rgb01.to(self.device), self.input_size, 32)
        x = ((x - IMAGENET_MEAN.to(x.device)) / IMAGENET_STD.to(x.device)).to(self.dtype)
        logits = self.net(pixel_values=x).logits.float()
        logits = F.interpolate(logits, size=out_size, mode="bilinear", align_corners=False)
        return logits.softmax(1)

    @torch.no_grad()
    def forward(self, rgb01: torch.Tensor, out_size: tuple[int, int]) -> torch.Tensor:
        """B x 12 x H x W probabilities (sum of the merged ADE classes)."""
        p = self.probs150(rgb01, out_size)
        return torch.einsum("bchw,ck->bkhw", p, self.merge)


def teacher_predictor(depth: DepthTeacher | None, seg: SegTeacher | None):
    """Eval predictor: takes normalised images like the student and returns full-res outputs."""

    def predict(x: torch.Tensor) -> dict:
        rgb01 = denormalize(x).clamp(0, 1)
        size = tuple(x.shape[-2:])
        out = {}
        if depth is not None:
            out["depth"] = depth(rgb01, size).cpu()
        if seg is not None:
            out["seg"] = seg(rgb01, size).log().cpu()  # log-probs act as logits
        return out

    return predict
