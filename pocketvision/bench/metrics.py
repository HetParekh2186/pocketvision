"""Accuracy metrics. Every number in the write-up comes through these.

Depth (relative mode): per image, the predicted disparity is least-squares aligned (scale and
shift) to ground-truth disparity on valid pixels, inverted to depth and clipped to the eval
range, then AbsRel / RMSE / delta1 are computed in metres. Metric mode skips the alignment.
This matches the usual protocol for affine-invariant models (MiDaS, Depth Anything).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch
import torch.nn.functional as F

from pocketvision.data.labels import CLASSES, IGNORE_INDEX, NUM_CLASSES
from pocketvision.train.losses import align_scale_shift

# Eigen et al. crop for NYU at 480x640 (rows 45:471, cols 41:601).
EIGEN_CROP_480x640 = (45, 471, 41, 601)


def eigen_mask(h: int, w: int, device=None) -> torch.Tensor:
    m = torch.zeros(h, w, dtype=torch.bool, device=device)
    t, b, left, r = EIGEN_CROP_480x640
    m[int(t * h / 480) : int(b * h / 480), int(left * w / 640) : int(r * w / 640)] = True
    return m


@dataclass
class DepthMeter:
    mode: str = "relative"  # or "metric"
    min_depth: float = 1e-3
    max_depth: float = 10.0
    eigen_crop: bool = False
    sums: dict = field(
        default_factory=lambda: {"abs_rel": 0.0, "sq_rel": 0.0, "rmse": 0.0, "d1": 0.0, "d2": 0.0, "d3": 0.0}
    )
    n: int = 0

    @torch.no_grad()
    def update(self, pred: torch.Tensor, gt_depth: torch.Tensor) -> None:
        """pred: Bx1xhxw disparity (relative) or depth (metric). gt_depth: Bx1xHxW metres."""
        if pred.shape[-2:] != gt_depth.shape[-2:]:
            pred = F.interpolate(pred, size=gt_depth.shape[-2:], mode="bilinear", align_corners=False)
        pred = pred.float()
        valid = (gt_depth > self.min_depth) & (gt_depth < self.max_depth)
        if self.eigen_crop:
            valid = valid & eigen_mask(*gt_depth.shape[-2:], device=gt_depth.device)
        if self.mode == "relative":
            gt_disp = torch.where(valid, 1.0 / gt_depth.clamp(min=self.min_depth), torch.zeros_like(gt_depth))
            s, t = align_scale_shift(pred, gt_disp, valid)
            aligned = (s * pred + t).clamp(min=1.0 / self.max_depth)
            depth = 1.0 / aligned
        else:
            depth = pred
        depth = depth.clamp(self.min_depth, self.max_depth)
        for b in range(pred.shape[0]):
            v = valid[b]
            if v.sum() == 0:
                continue
            p, g = depth[b][v], gt_depth[b][v]
            ratio = torch.maximum(p / g, g / p)
            self.sums["abs_rel"] += float(((p - g).abs() / g).mean())
            self.sums["sq_rel"] += float(((p - g) ** 2 / g).mean())
            self.sums["rmse"] += float(((p - g) ** 2).mean().sqrt())
            self.sums["d1"] += float((ratio < 1.25).float().mean())
            self.sums["d2"] += float((ratio < 1.25**2).float().mean())
            self.sums["d3"] += float((ratio < 1.25**3).float().mean())
            self.n += 1

    def compute(self) -> dict[str, float]:
        return {k: v / max(self.n, 1) for k, v in self.sums.items()} | {"n": self.n}


@dataclass
class SegMeter:
    num_classes: int = NUM_CLASSES
    confusion: np.ndarray = field(
        default_factory=lambda: np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.int64)
    )

    @torch.no_grad()
    def update(self, pred: torch.Tensor, gt: torch.Tensor) -> None:
        """pred: BxCxhxw logits or BxHxW class ids. gt: BxHxW with IGNORE_INDEX."""
        if pred.dim() == 4:
            if pred.shape[-2:] != gt.shape[-2:]:
                pred = F.interpolate(pred.float(), size=gt.shape[-2:], mode="bilinear", align_corners=False)
            pred = pred.argmax(1)
        elif pred.shape[-2:] != gt.shape[-2:]:
            pred = F.interpolate(pred[:, None].float(), size=gt.shape[-2:], mode="nearest")[:, 0].long()
        valid = gt != IGNORE_INDEX
        idx = gt[valid].long() * self.num_classes + pred[valid].long()
        self.confusion += (
            torch.bincount(idx.cpu(), minlength=self.num_classes**2).view(self.num_classes, -1).numpy()
        )

    def compute(self) -> dict:
        c = self.confusion.astype(np.float64)
        tp = np.diag(c)
        denom = c.sum(0) + c.sum(1) - tp
        present = c.sum(1) > 0
        iou = np.where(denom > 0, tp / np.maximum(denom, 1), np.nan)
        miou = float(np.nanmean(np.where(present, iou, np.nan))) if present.any() else 0.0
        return {
            "miou": miou,
            "pixel_acc": float(tp.sum() / max(c.sum(), 1)),
            "per_class_iou": {
                CLASSES[i]: (None if np.isnan(iou[i]) else float(iou[i])) for i in range(self.num_classes)
            },
        }


def _boundaries(label: torch.Tensor) -> torch.Tensor:
    """BxHxW int -> BxHxW bool where any 4-neighbour differs."""
    b = torch.zeros_like(label, dtype=torch.bool)
    b[:, :, 1:] |= label[:, :, 1:] != label[:, :, :-1]
    b[:, :, :-1] |= label[:, :, 1:] != label[:, :, :-1]
    b[:, 1:, :] |= label[:, 1:, :] != label[:, :-1, :]
    b[:, :-1, :] |= label[:, 1:, :] != label[:, :-1, :]
    return b


def _depth_edges(depth: torch.Tensor, rel_thresh: float = 0.1) -> torch.Tensor:
    """Bx1xHxW positive -> BxHxW bool where neighbouring values differ by > rel_thresh (relative)."""
    d = depth[:, 0].clamp(min=1e-6)
    e = torch.zeros_like(d, dtype=torch.bool)
    rx = (d[:, :, 1:] / d[:, :, :-1]).log().abs() > np.log1p(rel_thresh)
    ry = (d[:, 1:, :] / d[:, :-1, :]).log().abs() > np.log1p(rel_thresh)
    e[:, :, 1:] |= rx
    e[:, 1:, :] |= ry
    return e


def boundary_fscore(
    pred_b: torch.Tensor, gt_b: torch.Tensor, tolerance: int = 2, valid: torch.Tensor | None = None
) -> float:
    """F-score between boundary maps with a pixel tolerance (dilation by max-pooling)."""
    if valid is not None:
        pred_b, gt_b = pred_b & valid, gt_b & valid
    k = 2 * tolerance + 1
    dil = lambda x: F.max_pool2d(x[:, None].float(), k, 1, tolerance)[:, 0] > 0  # noqa: E731
    pred_n, gt_n = pred_b.sum().item(), gt_b.sum().item()
    if pred_n == 0 and gt_n == 0:
        return 1.0
    if pred_n == 0 or gt_n == 0:
        return 0.0
    precision = (pred_b & dil(gt_b)).sum().item() / pred_n
    recall = (gt_b & dil(pred_b)).sum().item() / gt_n
    return 0.0 if precision + recall == 0 else 2 * precision * recall / (precision + recall)


def seg_boundary_fscore(pred: torch.Tensor, gt: torch.Tensor, tolerance: int = 2) -> float:
    valid = gt != IGNORE_INDEX
    return boundary_fscore(_boundaries(pred), _boundaries(gt), tolerance, valid)


def depth_boundary_fscore(pred: torch.Tensor, gt: torch.Tensor, tolerance: int = 2) -> float:
    """pred and gt in the same space (e.g. both disparity, or aligned depth)."""
    valid = gt[:, 0] > 0
    return boundary_fscore(_depth_edges(pred), _depth_edges(gt.clamp(min=1e-3)), tolerance, valid)
