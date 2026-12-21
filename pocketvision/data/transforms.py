"""Paired augmentations that keep image, depth, segmentation and teacher targets aligned.

Every geometric op is applied with the same parameters to every spatial field of a sample.
Interpolation per field:
  image, teacher_disp, teacher_prob : bilinear
  depth, seg, teacher_idx, masks   : nearest (no mixing of invalid / class ids)
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass

import torch
import torch.nn.functional as F

IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)

BILINEAR_KEYS = {"image", "teacher_disp", "teacher_prob"}
NEAREST_KEYS = {"depth", "seg", "teacher_idx"}
SPATIAL_KEYS = BILINEAR_KEYS | NEAREST_KEYS


def _resize(x: torch.Tensor, size: tuple[int, int], key: str) -> torch.Tensor:
    """x is CxHxW (or HxW for seg)."""
    squeeze = x.dim() == 2
    if squeeze:
        x = x[None]
    dtype = x.dtype
    xf = x[None].float()
    if key in BILINEAR_KEYS:
        out = F.interpolate(xf, size=size, mode="bilinear", align_corners=False)
    else:
        out = F.interpolate(xf, size=size, mode="nearest")
    out = out[0].to(dtype)
    return out[0] if squeeze else out


def resize_sample(sample: dict, size: tuple[int, int]) -> dict:
    for k in SPATIAL_KEYS & sample.keys():
        sample[k] = _resize(sample[k], size, k)
    return sample


def crop_sample(sample: dict, top: int, left: int, h: int, w: int) -> dict:
    for k in SPATIAL_KEYS & sample.keys():
        sample[k] = sample[k][..., top : top + h, left : left + w]
    return sample


def hflip_sample(sample: dict) -> dict:
    for k in SPATIAL_KEYS & sample.keys():
        sample[k] = sample[k].flip(-1)
    return sample


def normalize(image: torch.Tensor) -> torch.Tensor:
    """uint8/float [0,255] or float [0,1] CxHxW -> ImageNet-normalised float."""
    if image.dtype == torch.uint8:
        image = image.float() / 255.0
    return (image - IMAGENET_MEAN) / IMAGENET_STD


def denormalize(image: torch.Tensor) -> torch.Tensor:
    return image * IMAGENET_STD.to(image.device) + IMAGENET_MEAN.to(image.device)


@dataclass
class AugmentConfig:
    size: tuple[int, int] = (256, 256)
    scale: tuple[float, float] = (0.5, 1.0)
    ratio: tuple[float, float] = (3 / 4, 4 / 3)
    hflip: float = 0.5
    color_jitter: float = 0.3


class TrainTransform:
    """Random resized crop + horizontal flip + photometric jitter (image only)."""

    def __init__(self, cfg: AugmentConfig | None = None, rng: random.Random | None = None):
        self.cfg = cfg or AugmentConfig()
        self.rng = rng or random.Random()

    def _crop_params(self, h: int, w: int) -> tuple[int, int, int, int]:
        area = h * w
        for _ in range(10):
            target = area * self.rng.uniform(*self.cfg.scale)
            log_r = (math.log(self.cfg.ratio[0]), math.log(self.cfg.ratio[1]))
            aspect = math.exp(self.rng.uniform(*log_r))
            cw = int(round(math.sqrt(target * aspect)))
            ch = int(round(math.sqrt(target / aspect)))
            if 0 < cw <= w and 0 < ch <= h:
                return self.rng.randint(0, h - ch), self.rng.randint(0, w - cw), ch, cw
        return 0, 0, h, w

    def __call__(self, sample: dict) -> dict:
        h, w = sample["image"].shape[-2:]
        top, left, ch, cw = self._crop_params(h, w)
        sample = crop_sample(sample, top, left, ch, cw)
        sample = resize_sample(sample, self.cfg.size)
        if self.rng.random() < self.cfg.hflip:
            sample = hflip_sample(sample)
        img = sample["image"].float() / 255.0 if sample["image"].dtype == torch.uint8 else sample["image"]
        j = self.cfg.color_jitter
        if j > 0:
            b = 1 + self.rng.uniform(-j, j)
            c = 1 + self.rng.uniform(-j, j)
            s = 1 + self.rng.uniform(-j, j)
            mean = img.mean()
            img = (img - mean) * c + mean
            img = img * b
            gray = img.mean(0, keepdim=True)
            img = (img - gray) * s + gray
            img = img.clamp(0, 1)
        sample["image"] = normalize(img)
        return sample


class EvalTransform:
    def __init__(self, size: tuple[int, int] = (256, 256), resize_targets: bool = False):
        self.size = size
        self.resize_targets = resize_targets

    def __call__(self, sample: dict) -> dict:
        sample["image"] = normalize(_resize(sample["image"], self.size, "image"))
        if self.resize_targets:
            for k in (SPATIAL_KEYS - {"image"}) & sample.keys():
                sample[k] = _resize(sample[k], self.size, k)
        return sample
