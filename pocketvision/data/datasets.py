"""Datasets in one canonical on-disk layout.

Every source (NYU Depth V2, ADE20K, SUN RGB-D, own phone videos) is converted once by a
`pv prepare-*` command into:

    <root>/<name>/<split>/rgb/<id>.jpg      RGB image
    <root>/<name>/<split>/depth/<id>.png    uint16 depth in millimetres, 0 = invalid   (optional)
    <root>/<name>/<split>/seg/<id>.png      uint8 12-class ids, 255 = ignore           (optional)

Cached teacher outputs live next to it (see pocketvision.teachers.cache):

    <cache>/<name>/<split>/<id>.npz  with  disp (HxW f16), topk_idx (KxHxW u8), topk_prob (KxHxW f16)

Each sample is a dict. Fields a source does not have are filled with zeros and flagged with
has_depth / has_seg / has_teacher so batches from mixed sources collate cleanly.
"""

from __future__ import annotations

import math
import random
from collections.abc import Callable
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import ConcatDataset, Dataset

from .labels import IGNORE_INDEX, NUM_CLASSES

DEPTH_SCALE = 1000.0  # png value / DEPTH_SCALE = metres
TOPK = 3


def read_rgb(path: Path) -> torch.Tensor:
    arr = np.asarray(Image.open(path).convert("RGB"), dtype=np.uint8)
    return torch.from_numpy(arr.copy()).permute(2, 0, 1)  # 3xHxW uint8


def read_depth(path: Path) -> torch.Tensor:
    arr = np.asarray(Image.open(path), dtype=np.float32) / DEPTH_SCALE
    return torch.from_numpy(arr.copy())[None]  # 1xHxW metres


def read_seg(path: Path) -> torch.Tensor:
    arr = np.asarray(Image.open(path), dtype=np.uint8)
    return torch.from_numpy(arr.copy()).long()  # HxW


def write_depth(path: Path, depth_m: np.ndarray) -> None:
    mm = np.clip(np.nan_to_num(depth_m) * DEPTH_SCALE, 0, 65535).astype(np.uint16)
    Image.fromarray(mm).save(path)


def write_seg(path: Path, seg: np.ndarray) -> None:
    Image.fromarray(seg.astype(np.uint8)).save(path)


class FolderDataset(Dataset):
    """One canonical dataset split, optionally joined with its cached teacher outputs."""

    def __init__(
        self,
        root: str | Path,
        name: str,
        split: str,
        transform: Callable[[dict], dict] | None = None,
        teacher_cache: str | Path | None = None,
        limit: int | None = None,
        ids: list[str] | None = None,
    ):
        self.dir = Path(root) / name / split
        self.name = f"{name}/{split}"
        if not (self.dir / "rgb").is_dir():
            raise FileNotFoundError(f"{self.dir}/rgb not found; run the matching `pv prepare-*` command")
        if ids is None:
            ids = sorted(p.stem for p in (self.dir / "rgb").iterdir() if p.suffix.lower() in {".jpg", ".png"})
        self.ids = ids[:limit] if limit else ids
        self.transform = transform
        self.teacher_dir = Path(teacher_cache) / name / split if teacher_cache else None
        self._rgb_ext = {p.stem: p.suffix for p in (self.dir / "rgb").iterdir()}

    def __len__(self) -> int:
        return len(self.ids)

    def load_raw(self, idx: int) -> dict:
        sid = self.ids[idx]
        image = read_rgb(self.dir / "rgb" / f"{sid}{self._rgb_ext.get(sid, '.jpg')}")
        h, w = image.shape[-2:]
        sample: dict = {"image": image, "id": f"{self.name}/{sid}"}

        dpath = self.dir / "depth" / f"{sid}.png"
        sample["has_depth"] = dpath.exists()
        sample["depth"] = read_depth(dpath) if dpath.exists() else torch.zeros(1, h, w)

        spath = self.dir / "seg" / f"{sid}.png"
        sample["has_seg"] = spath.exists()
        sample["seg"] = (
            read_seg(spath) if spath.exists() else torch.full((h, w), IGNORE_INDEX, dtype=torch.long)
        )

        tpath = self.teacher_dir / f"{sid}.npz" if self.teacher_dir else None
        sample["has_teacher"] = bool(tpath and tpath.exists())
        if sample["has_teacher"]:
            t = np.load(tpath)
            disp = torch.from_numpy(t["disp"].astype(np.float32))[None]
            idx_t = torch.from_numpy(t["topk_idx"].astype(np.int64))
            prob = torch.from_numpy(t["topk_prob"].astype(np.float32))
            # Teacher cache may be stored at a lower resolution: bring it to image size.
            from .transforms import _resize

            sample["teacher_disp"] = _resize(disp, (h, w), "teacher_disp")
            sample["teacher_idx"] = _resize(idx_t, (h, w), "teacher_idx")
            sample["teacher_prob"] = _resize(prob, (h, w), "teacher_prob")
        else:
            sample["teacher_disp"] = torch.zeros(1, h, w)
            sample["teacher_idx"] = torch.zeros(TOPK, h, w, dtype=torch.long)
            sample["teacher_prob"] = torch.zeros(TOPK, h, w)
        return sample

    def __getitem__(self, idx: int) -> dict:
        sample = self.load_raw(idx)
        if self.transform is not None:
            sample = self.transform(sample)
        sample["has_depth"] = torch.tensor(sample["has_depth"])
        sample["has_seg"] = torch.tensor(sample["has_seg"])
        sample["has_teacher"] = torch.tensor(sample["has_teacher"])
        return sample


class SyntheticDataset(Dataset):
    """Procedural indoor-ish scenes with exact depth and labels.

    Used by unit tests, the overfit test and CI: no downloads, deterministic, and learnable
    (floor plane with a depth gradient, back wall, ceiling, and a few boxes of known class).
    """

    def __init__(
        self, n: int = 8, size: tuple[int, int] = (128, 128), seed: int = 0, with_teacher: bool = True
    ):
        self.n = n
        self.size = size
        self.seed = seed
        self.with_teacher = with_teacher

    def __len__(self) -> int:
        return self.n

    def __getitem__(self, idx: int) -> dict:
        from .transforms import normalize

        rng = np.random.default_rng(self.seed * 9973 + idx)
        h, w = self.size
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        horizon = int(h * rng.uniform(0.35, 0.55))
        ceil_line = int(horizon * rng.uniform(0.25, 0.45))
        seg = np.full((h, w), 1, dtype=np.uint8)  # wall
        seg[:ceil_line] = 2  # ceiling
        seg[horizon:] = 0  # floor
        wall_depth = rng.uniform(3.0, 6.0)
        depth = np.full((h, w), wall_depth, dtype=np.float32)
        rows = np.maximum(yy[horizon:] - horizon + 1, 1)
        depth[horizon:] = np.minimum(wall_depth, 1.2 * (h - horizon) / rows)
        rows_c = np.maximum(ceil_line - yy[:ceil_line], 1)
        depth[:ceil_line] = np.minimum(wall_depth, 1.0 * ceil_line / rows_c)
        image = np.zeros((h, w, 3), dtype=np.float32)
        base = {0: (0.45, 0.35, 0.25), 1: (0.8, 0.8, 0.75), 2: (0.95, 0.95, 0.95)}
        for c, col in base.items():
            image[seg == c] = col
        for _ in range(rng.integers(1, 4)):
            cls = int(rng.choice([5, 6, 7, 9]))  # table, chair, sofa, person
            bh, bw = int(h * rng.uniform(0.15, 0.35)), int(w * rng.uniform(0.1, 0.3))
            bottom = int(rng.uniform(horizon + 2, h))
            left = int(rng.uniform(0, w - bw))
            top = max(0, bottom - bh)
            d = float(depth[min(bottom, h - 1), left])
            seg[top:bottom, left : left + bw] = cls
            depth[top:bottom, left : left + bw] = d
            image[top:bottom, left : left + bw] = rng.uniform(0.1, 0.9, size=3)
        image = image * (0.7 + 0.3 * (1.0 / (1.0 + depth[..., None] / 4.0)))
        image += rng.normal(0, 0.01, image.shape).astype(np.float32)
        image = np.clip(image, 0, 1)
        img_t = torch.from_numpy(image).permute(2, 0, 1)
        depth_t = torch.from_numpy(depth)[None]
        seg_t = torch.from_numpy(seg).long()
        sample = {
            "image": normalize(img_t),
            "depth": depth_t,
            "seg": seg_t,
            "has_depth": torch.tensor(True),
            "has_seg": torch.tensor(True),
            "id": f"synthetic/{idx}",
        }
        # A perfect "teacher": disparity and one-hot top-k probabilities.
        disp = 1.0 / depth_t
        topk_idx = torch.zeros(TOPK, h, w, dtype=torch.long)
        topk_idx[0] = seg_t
        topk_idx[1] = (seg_t + 1) % NUM_CLASSES
        topk_idx[2] = (seg_t + 2) % NUM_CLASSES
        topk_prob = torch.zeros(TOPK, h, w)
        topk_prob[0] = 0.9
        topk_prob[1] = 0.07
        topk_prob[2] = 0.03
        sample["teacher_disp"] = disp
        sample["teacher_idx"] = topk_idx
        sample["teacher_prob"] = topk_prob
        sample["has_teacher"] = torch.tensor(self.with_teacher)
        return sample


def collate(batch: list[dict]) -> dict:
    out: dict = {}
    for k in batch[0]:
        vals = [b[k] for b in batch]
        out[k] = torch.stack(vals) if isinstance(vals[0], torch.Tensor) else vals
    return out


def split_ids(ids: list[str], fractions: dict[str, float], seed: int = 0) -> dict[str, list[str]]:
    """Deterministic split of ids, e.g. {"train": .8, "heldout": .2}."""
    ids = sorted(ids)
    random.Random(seed).shuffle(ids)
    out, start = {}, 0
    names = list(fractions)
    for i, name in enumerate(names):
        n = len(ids) - start if i == len(names) - 1 else int(math.floor(fractions[name] * len(ids)))
        out[name] = sorted(ids[start : start + n])
        start += n
    return out


def build_mixed(datasets: list[Dataset]) -> Dataset:
    return datasets[0] if len(datasets) == 1 else ConcatDataset(datasets)
