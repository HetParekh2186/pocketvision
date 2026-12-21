"""Stage 0: run both teachers once over every training image and cache the outputs.

This is the biggest GPU cost of the project and is paid once. Per image we store, at
`teachers.cache_size`:
    disp       HxW float16   Depth Anything V2 relative disparity
    metric     HxW float16   metric depth in metres (only with --metric)
    topk_idx   KxHxW uint8   top-k of the 12 merged SegFormer classes
    topk_prob  KxHxW float16 their probabilities
Re-running skips images that already have a cache file, so an interrupted run resumes.
"""

from __future__ import annotations

import logging
import random
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

from pocketvision.data.datasets import read_rgb
from pocketvision.utils import get_device

from .models import DepthTeacher, SegTeacher

log = logging.getLogger(__name__)


def _image_paths(root: Path, name: str, split: str) -> list[Path]:
    d = root / name / split / "rgb"
    return sorted(p for p in d.iterdir() if p.suffix.lower() in {".jpg", ".png"})


def build_teachers(cfg: dict, metric: bool = False):
    t = cfg["teachers"]
    device = get_device(cfg.get("device", "auto"))
    depth = DepthTeacher(t["depth"], device, fp16=t.get("fp16", True))
    seg = SegTeacher(t["seg"], device, fp16=t.get("fp16", True))
    metric_t = DepthTeacher(t["depth_metric"], device, fp16=t.get("fp16", True)) if metric else None
    return depth, seg, metric_t


@torch.no_grad()
def teacher_outputs(depth, seg, metric_t, img_u8: torch.Tensor, size: tuple[int, int], topk: int) -> dict:
    rgb01 = img_u8[None].float() / 255.0
    out = {"disp": depth(rgb01, size)[0, 0].cpu().numpy().astype(np.float16)}
    probs = seg(rgb01, size)[0]
    p, i = probs.topk(topk, dim=0)
    out["topk_idx"] = i.cpu().numpy().astype(np.uint8)
    out["topk_prob"] = p.cpu().numpy().astype(np.float16)
    if metric_t is not None:
        out["metric"] = metric_t(rgb01, size)[0, 0].cpu().numpy().astype(np.float16)
    return out


def cache_teachers(
    cfg: dict, sets: list[dict] | None = None, metric: bool = False, limit: int | None = None
) -> dict:
    data, t = cfg["data"], cfg["teachers"]
    root, cache = Path(data["root"]), Path(data["teacher_cache"])
    size = tuple(t["cache_size"])
    sets = sets or list(data["train"]) + [v for v in data["eval"].values() if v.get("pseudo_gt")] + [
        data["calib"]
    ]
    depth, seg, metric_t = build_teachers(cfg, metric)
    counts = {}
    for spec in sets:
        name, split = spec["name"], spec["split"]
        try:
            paths = _image_paths(root, name, split)
        except FileNotFoundError:
            log.warning("no images for %s/%s, skipping", name, split)
            continue
        paths = paths[:limit] if limit else paths
        out_dir = cache / name / split
        out_dir.mkdir(parents=True, exist_ok=True)
        done = 0
        for p in tqdm(paths, desc=f"teachers {name}/{split}"):
            dst = out_dir / f"{p.stem}.npz"
            if dst.exists():
                continue
            np.savez_compressed(
                dst, **teacher_outputs(depth, seg, metric_t, read_rgb(p), size, t.get("topk", 3))
            )
            done += 1
        counts[f"{name}/{split}"] = {"total": len(paths), "new": done}
    return counts


def verify_cache(cfg: dict, n: int = 20, seed: int = 0) -> dict:
    """Teacher sanity check: cached pseudo-labels must match a fresh teacher run."""
    data, t = cfg["data"], cfg["teachers"]
    root, cache = Path(data["root"]), Path(data["teacher_cache"])
    cached = sorted(cache.rglob("*.npz"))
    if not cached:
        raise FileNotFoundError(f"no cached teacher outputs under {cache}")
    picks = random.Random(seed).sample(cached, min(n, len(cached)))
    depth, seg, _ = build_teachers(cfg)
    size = tuple(t["cache_size"])
    worst_disp, agree = 0.0, []
    for c in picks:
        rel = c.relative_to(cache)
        name, split = rel.parts[0], rel.parts[1]
        img_dir = root / name / split / "rgb"
        img = next(p for p in img_dir.glob(f"{c.stem}.*"))
        fresh = teacher_outputs(depth, seg, None, read_rgb(img), size, t.get("topk", 3))
        old = np.load(c)
        d_old, d_new = old["disp"].astype(np.float32), fresh["disp"].astype(np.float32)
        worst_disp = max(worst_disp, float(np.abs(d_old - d_new).max() / max(np.abs(d_new).max(), 1e-6)))
        agree.append(float((old["topk_idx"][0] == fresh["topk_idx"][0]).mean()))
    result = {
        "images": len(picks),
        "max_rel_disp_err": worst_disp,
        "min_seg_agreement": min(agree),
        "mean_seg_agreement": float(np.mean(agree)),
    }
    result["ok"] = result["max_rel_disp_err"] < 0.02 and result["min_seg_agreement"] > 0.99
    return result
