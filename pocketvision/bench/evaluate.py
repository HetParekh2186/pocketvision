"""Offline evaluation on the three eval sets, for any predictor (PyTorch, ONNX, LiteRT, Core ML).

A predictor is a callable taking a normalised Bx3xHxW float tensor and returning
{"depth": Bx1xhxw disparity, "seg": BxCxhxw logits or Bxhxw class ids}.
"""

from __future__ import annotations

import logging
from collections.abc import Callable

import torch
from torch.utils.data import DataLoader, Subset

from pocketvision.data.datasets import FolderDataset, SyntheticDataset, collate
from pocketvision.data.transforms import EvalTransform

from .metrics import DepthMeter, SegMeter, depth_boundary_fscore, seg_boundary_fscore

log = logging.getLogger(__name__)
Predictor = Callable[[torch.Tensor], dict]


def torch_predictor(model: torch.nn.Module, device: torch.device) -> Predictor:
    model = model.to(device).eval()

    @torch.no_grad()
    def predict(x: torch.Tensor) -> dict:
        out = model(x.to(device))
        return {k: v.float().cpu() for k, v in out.items() if k in ("depth", "seg")}

    return predict


def build_eval_sets(cfg: dict, limit: int | None = None) -> dict[str, tuple[torch.utils.data.Dataset, dict]]:
    data = cfg["data"]
    size = tuple(data["size"])
    sets = {}
    for key, spec in data.get("eval", {}).items():
        if data.get("synthetic"):
            ds = SyntheticDataset(n=limit or 8, size=size, seed=1000 + len(sets))
            # Synthetic images are already normalised at the right size.
        else:
            try:
                ds = FolderDataset(
                    data["root"],
                    spec["name"],
                    spec["split"],
                    transform=EvalTransform(size),
                    teacher_cache=data.get("teacher_cache") if spec.get("pseudo_gt") else None,
                )
            except FileNotFoundError as e:
                log.warning("skipping eval set %s: %s", key, e)
                continue
        if limit and len(ds) > limit:
            ds = Subset(ds, range(limit))
        sets[key] = (ds, spec)
    return sets


def pseudo_targets(batch: dict) -> dict:
    """For held-out own frames: teacher outputs stand in for ground truth (reported as 'vs teacher')."""
    disp = batch["teacher_disp"]
    med = disp.flatten(1).median(1).values.clamp(min=1e-6).view(-1, 1, 1, 1)
    depth = torch.where(disp > 0, 2.5 * med / disp.clamp(min=1e-6), torch.zeros_like(disp))
    seg = batch["teacher_idx"][:, 0].clone()
    seg[~batch["has_teacher"]] = 255
    depth[~batch["has_teacher"]] = 0
    return {"depth": depth, "seg": seg, "has_depth": batch["has_teacher"], "has_seg": batch["has_teacher"]}


@torch.no_grad()
def evaluate_predictor(predict: Predictor, cfg: dict, limit: int | None = None, batch_size: int = 4) -> dict:
    results: dict[str, dict] = {}
    for key, (ds, spec) in build_eval_sets(cfg, limit).items():
        # Native-resolution targets differ in size between images: batch only when they match.
        loader = DataLoader(
            ds, batch_size=batch_size if cfg["data"].get("synthetic") else 1, collate_fn=collate
        )
        dm = DepthMeter(mode=spec.get("depth_mode", "relative"), eigen_crop=bool(spec.get("eigen_crop")))
        sm = SegMeter()
        bf_seg, bf_depth, n_bf = 0.0, 0.0, 0
        for batch in loader:
            out = predict(batch["image"])
            tgt = pseudo_targets(batch) if spec.get("pseudo_gt") else batch
            hd, hs = tgt["has_depth"].bool(), tgt["has_seg"].bool()
            if "depth" in out and hd.any():
                dm.update(out["depth"][hd], tgt["depth"][hd])
            if "seg" in out and hs.any():
                seg_pred = out["seg"][hs]
                sm.update(seg_pred, tgt["seg"][hs])
                ids = seg_pred if seg_pred.dim() == 3 else seg_pred.argmax(1)
                if ids.shape[-2:] != tgt["seg"].shape[-2:]:
                    ids = torch.nn.functional.interpolate(
                        ids[:, None].float(), size=tgt["seg"].shape[-2:], mode="nearest"
                    )[:, 0].long()
                bf_seg += seg_boundary_fscore(ids.long(), tgt["seg"][hs])
                n_bf += 1
                if "depth" in out and hd.all():
                    d = out["depth"]
                    if d.shape[-2:] != tgt["depth"].shape[-2:]:
                        d = torch.nn.functional.interpolate(
                            d, size=tgt["depth"].shape[-2:], mode="bilinear", align_corners=False
                        )
                    gt_disp = torch.where(
                        tgt["depth"] > 0, 1 / tgt["depth"].clamp(min=1e-3), torch.zeros_like(tgt["depth"])
                    )
                    bf_depth += depth_boundary_fscore(d.clamp(min=1e-6), gt_disp)
        r: dict = {}
        if dm.n:
            r["depth"] = dm.compute()
        if sm.confusion.sum():
            r["seg"] = sm.compute()
        if n_bf:
            r["boundary_f_seg"] = bf_seg / n_bf
            r["boundary_f_depth"] = bf_depth / n_bf
        r["pseudo_gt"] = bool(spec.get("pseudo_gt"))
        results[key] = r
    return results


def summarize(results: dict) -> dict[str, float]:
    """Flat headline numbers for tables and logs."""
    flat = {}
    for key, r in results.items():
        if "depth" in r:
            flat[f"{key}/abs_rel"] = r["depth"]["abs_rel"]
            flat[f"{key}/d1"] = r["depth"]["d1"]
            flat[f"{key}/rmse"] = r["depth"]["rmse"]
        if "seg" in r:
            flat[f"{key}/miou"] = r["seg"]["miou"] * 100
    return flat
