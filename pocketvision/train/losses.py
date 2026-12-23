"""Distillation losses.

Depth is learned as *relative disparity* (what Depth Anything V2 predicts): ground-truth
metric depth is turned into disparity (1/d) and every comparison is made after a per-image
least-squares scale-and-shift alignment, so the student is never asked for absolute scale.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from pocketvision.data.labels import IGNORE_INDEX


def align_scale_shift(
    pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor, eps: float = 1e-5
) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-image least squares: argmin_{s,t} sum mask * (s*pred + t - target)^2.

    pred, target, mask: Bx1xHxW (mask bool/float). Returns s, t of shape Bx1x1x1.
    Solved in closed form (2x2 normal equations) so it is differentiable and batched.
    """
    m = mask.float()
    a00 = (m * pred * pred).sum((1, 2, 3))
    a01 = (m * pred).sum((1, 2, 3))
    a11 = m.sum((1, 2, 3))
    b0 = (m * pred * target).sum((1, 2, 3))
    b1 = (m * target).sum((1, 2, 3))
    det = a00 * a11 - a01 * a01
    # Relative test: with a (near-)constant prediction the 2x2 system is singular, and float
    # cancellation leaves det tiny-but-nonzero, which would give a wild scale. Fall back to scale-only.
    ok = det > eps * (a00 * a11).clamp(min=1e-12)
    det_safe = torch.where(ok, det, torch.ones_like(det))
    s_scale_only = torch.where(a00 > 0, b0 / a00.clamp(min=1e-12), torch.ones_like(a00))
    s = torch.where(ok, (a11 * b0 - a01 * b1) / det_safe, s_scale_only)
    t = torch.where(ok, (-a01 * b0 + a00 * b1) / det_safe, torch.zeros_like(det))
    return s.view(-1, 1, 1, 1), t.view(-1, 1, 1, 1)


def normalize_target(target: torch.Tensor, mask: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Per-image (target - median) / mean|target - median| over valid pixels (MiDaS).

    Teacher disparities (tens) and ground-truth disparities (1/m, below 1) live on very
    different scales; without this the loss is in target units, so depth swamps the
    segmentation terms and teacher-labelled images outweigh ground-truth ones.
    """
    m = mask.bool()
    flat = torch.where(m, target, torch.full_like(target, float("nan"))).flatten(1)
    med = flat.nanmedian(dim=1).values.nan_to_num(0.0).view(-1, 1, 1, 1)
    dev = ((target - med).abs() * m).sum((1, 2, 3)) / m.sum((1, 2, 3)).clamp(min=1)
    return torch.where(m, (target - med) / dev.clamp(min=eps).view(-1, 1, 1, 1), torch.zeros_like(target))


def ssi_loss(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Affine-invariant MAE (MiDaS / Depth Anything), averaged over images with any valid pixel.

    Prediction and target are each normalized per image (median, mean abs deviation) and compared.
    Not least-squares alignment: that admits a degenerate s -> 0 fit whose gradient also scales
    with s, and on real data depth sank into it (SSI ~0.9, raw output ~0). A normalized prediction
    always has unit spread, so there is no such escape.
    """
    target = normalize_target(target, mask)
    m = mask.float()
    err = (normalize_target(pred, mask) - target).abs() * m
    n = m.sum((1, 2, 3))
    has = n > 0
    if not has.any():
        return pred.sum() * 0.0
    per = err.sum((1, 2, 3))[has] / n[has]
    return per.mean()


def anchor_loss(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Unaligned L1 to the normalized target.

    The SSI and gradient terms are blind to the output's scale, shift and sign, so without a
    weak anchor the raw output drifts (on the first real run it drifted until the activation
    saturated and depth died at epoch 14). Kept small so the invariant terms still lead.
    """
    m = mask.float()
    n = m.sum((1, 2, 3))
    has = n > 0
    if not has.any():
        return pred.sum() * 0.0
    err = ((pred - normalize_target(target, mask)).abs() * m).sum((1, 2, 3))
    return (err[has] / n[has]).mean()


def gradient_matching_loss(
    pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor, scales: int = 4
) -> torch.Tensor:
    """Multi-scale gradient matching on the normalized residual (sharp, correctly placed edges).

    Same per-image normalization as ssi_loss (no least-squares scale, which let this term buy a
    smaller residual by ignoring the prediction).
    """
    residual = (normalize_target(pred, mask) - normalize_target(target, mask)) * mask.float()
    m = mask.float()
    total = pred.sum() * 0.0
    for k in range(scales):
        if k > 0:
            residual = residual[..., ::2, ::2]
            m = m[..., ::2, ::2]
        if residual.shape[-1] < 2 or residual.shape[-2] < 2:
            break
        gx = (residual[..., :, 1:] - residual[..., :, :-1]).abs() * (m[..., :, 1:] * m[..., :, :-1])
        gy = (residual[..., 1:, :] - residual[..., :-1, :]).abs() * (m[..., 1:, :] * m[..., :-1, :])
        n = m.sum().clamp(min=1.0)
        total = total + (gx.sum() + gy.sum()) / n
    return total


def depth_to_disparity(depth: torch.Tensor, min_depth: float = 1e-3) -> tuple[torch.Tensor, torch.Tensor]:
    valid = depth > min_depth
    disp = torch.where(valid, 1.0 / depth.clamp(min=min_depth), torch.zeros_like(depth))
    return disp, valid


def topk_kl_loss(
    logits: torch.Tensor, topk_idx: torch.Tensor, topk_prob: torch.Tensor, temperature: float = 2.0
) -> torch.Tensor:
    """KL(teacher || student) on the teacher's top-k classes.

    The teacher's k probabilities are renormalised and softened with the temperature; the
    student is read at the same k classes from its own softened log-softmax. Scaled by T^2
    (Hinton et al.) so gradients keep the same magnitude as the hard-label loss.
    """
    log_p = F.log_softmax(logits / temperature, dim=1)
    log_p_k = log_p.gather(1, topk_idx)
    q = topk_prob.clamp(min=1e-8) ** (1.0 / temperature)
    q = q / q.sum(1, keepdim=True)
    valid = topk_prob.sum(1) > 0
    kl = (q * (q.clamp(min=1e-8).log() - log_p_k)).sum(1)
    if not valid.any():
        return logits.sum() * 0.0
    return kl[valid].mean() * temperature**2


class UncertaintyWeighting(nn.Module):
    """Kendall et al. homoscedastic uncertainty weighting: sum exp(-s_i) L_i + s_i."""

    def __init__(self, tasks: list[str]):
        super().__init__()
        self.log_vars = nn.ParameterDict({t: nn.Parameter(torch.zeros(())) for t in tasks})

    def forward(self, losses: dict[str, torch.Tensor]) -> torch.Tensor:
        return sum(torch.exp(-self.log_vars[k]) * v + self.log_vars[k] for k, v in losses.items())


class FeatureAdapter(nn.Module):
    """1x1 projection from a student feature map to a teacher feature width."""

    def __init__(self, cin: int, cout: int):
        super().__init__()
        self.proj = nn.Conv2d(cin, cout, 1)

    def forward(self, f: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        p = self.proj(f)
        if p.shape[-2:] != target.shape[-2:]:
            p = F.interpolate(p, size=target.shape[-2:], mode="bilinear", align_corners=False)
        return 1.0 - F.cosine_similarity(p, target, dim=1).mean()


class DistillLoss(nn.Module):
    """Combines all task losses for one batch from mixed sources.

    Depth target per image: ground-truth disparity where the sample has GT depth, otherwise the
    teacher's disparity. Seg: CE on GT labels where present + KL to teacher where cached.
    """

    def __init__(
        self,
        w_depth: float = 1.0,
        w_grad: float = 0.5,
        w_anchor: float = 0.1,
        w_ce: float = 1.0,
        w_kl: float = 1.0,
        temperature: float = 2.0,
        uncertainty: bool = False,
        tasks: tuple[str, ...] = ("depth", "seg"),
    ):
        super().__init__()
        self.w = {"depth": w_depth, "grad": w_grad, "anchor": w_anchor, "ce": w_ce, "kl": w_kl}
        self.temperature = temperature
        self.tasks = tasks
        self.uncertainty = UncertaintyWeighting(list(tasks)) if uncertainty else None

    def depth_target(self, batch: dict) -> tuple[torch.Tensor, torch.Tensor]:
        gt_disp, gt_valid = depth_to_disparity(batch["depth"])
        has_gt = batch["has_depth"].view(-1, 1, 1, 1)
        has_t = batch["has_teacher"].view(-1, 1, 1, 1)
        t_disp = batch["teacher_disp"]
        t_valid = (t_disp > 0) & has_t
        target = torch.where(has_gt, gt_disp, t_disp)
        mask = torch.where(has_gt, gt_valid, t_valid)
        return target, mask

    def forward(self, out: dict, batch: dict) -> tuple[torch.Tensor, dict[str, float]]:
        parts: dict[str, torch.Tensor] = {}
        task_losses: dict[str, torch.Tensor] = {}
        if "depth" in self.tasks and "depth" in out:
            target, mask = self.depth_target(batch)
            pred = out["depth"]
            parts["ssi"] = ssi_loss(pred, target, mask)
            parts["grad"] = gradient_matching_loss(pred, target, mask)
            parts["anchor"] = anchor_loss(pred, target, mask)
            task_losses["depth"] = (
                self.w["depth"] * parts["ssi"]
                + self.w["grad"] * parts["grad"]
                + self.w["anchor"] * parts["anchor"]
            )
        if "seg" in self.tasks and "seg" in out:
            logits = out["seg"]
            seg = batch["seg"].clone()
            seg[~batch["has_seg"]] = IGNORE_INDEX
            if (seg != IGNORE_INDEX).any():
                parts["ce"] = F.cross_entropy(logits, seg, ignore_index=IGNORE_INDEX)
            else:
                parts["ce"] = logits.sum() * 0.0
            has_t = batch["has_teacher"]
            if has_t.any():
                parts["kl"] = topk_kl_loss(
                    logits[has_t], batch["teacher_idx"][has_t], batch["teacher_prob"][has_t], self.temperature
                )
            else:
                parts["kl"] = logits.sum() * 0.0
            task_losses["seg"] = self.w["ce"] * parts["ce"] + self.w["kl"] * parts["kl"]
        if self.uncertainty is not None:
            total = self.uncertainty(task_losses)
        else:
            total = sum(task_losses.values())
        logs = {k: float(v.detach()) for k, v in parts.items()}
        logs["total"] = float(total.detach())
        return total, logs
