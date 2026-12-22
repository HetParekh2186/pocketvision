"""Convert raw datasets into the canonical layout described in pocketvision.data.datasets.

Sources and where to get them (check each licence before publishing weights):
  NYU Depth V2 labeled set : nyu_depth_v2_labeled.mat (+ optional splits.mat for the standard
                             795/654 split) from https://cs.nyu.edu/~fergus/datasets/nyu_depth_v2.html
  ADE20K SceneParsing      : ADEChallengeData2016.zip from http://sceneparsing.csail.mit.edu/
  Own phone videos         : any .mp4/.mov you record in the rooms you will demo in
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
from PIL import Image
from tqdm import tqdm

from .datasets import split_ids, write_depth, write_seg
from .labels import ADE20K_INDOOR_SCENES, build_nyu_lut, map_ade20k

log = logging.getLogger(__name__)


def _mkdirs(base: Path, *subs: str) -> None:
    for s in subs:
        (base / s).mkdir(parents=True, exist_ok=True)


def _write_manifest(out: Path, info: dict) -> None:
    out.mkdir(parents=True, exist_ok=True)
    (out / "MANIFEST.json").write_text(json.dumps(info, indent=2), encoding="utf-8")


def prepare_nyu(mat_path: str | Path, out_root: str | Path, splits_mat: str | Path | None = None) -> dict:
    """NYU Depth V2 labeled .mat (1449 frames, 480x640) -> nyu/{train,test}."""
    import h5py

    out = Path(out_root) / "nyu"
    with h5py.File(mat_path, "r") as f:
        n = f["images"].shape[0]
        names = ["".join(chr(int(c)) for c in f[ref][:].flatten()) for ref in f["names"][0]]
        lut = build_nyu_lut(names)
        if splits_mat:
            from scipy.io import loadmat

            s = loadmat(splits_mat)
            split_of = {int(i) - 1: "train" for i in s["trainNdxs"].flatten()}
            split_of.update({int(i) - 1: "test" for i in s["testNdxs"].flatten()})
            split_source = "official splits.mat (795 train / 654 test)"
        else:
            parts = split_ids([str(i) for i in range(n)], {"train": 795 / 1449, "test": 654 / 1449})
            split_of = {int(i): k for k, v in parts.items() for i in v}
            split_source = "deterministic seed-0 split (NOT the official split; pass --splits)"
        for split in ("train", "test"):
            _mkdirs(out / split, "rgb", "depth", "seg")
        for i in tqdm(range(n), desc="nyu"):
            split = split_of.get(i)
            if split is None:
                continue
            rgb = np.asarray(f["images"][i]).transpose(2, 1, 0)  # HxWx3
            depth = np.asarray(f["depths"][i]).T.astype(np.float32)
            labels = np.asarray(f["labels"][i]).T.astype(np.int64)
            sid = f"{i:05d}"
            Image.fromarray(rgb.astype(np.uint8)).save(out / split / "rgb" / f"{sid}.jpg", quality=95)
            write_depth(out / split / "depth" / f"{sid}.png", depth)
            write_seg(out / split / "seg" / f"{sid}.png", lut[labels])
    info = {"source": str(mat_path), "frames": n, "split": split_source, "classes_from_names": len(names)}
    _write_manifest(out, info)
    return info


def prepare_ade20k(ade_root: str | Path, out_root: str | Path, indoor_only: bool = True) -> dict:
    """ADEChallengeData2016 -> ade20k/{train,val}, merged to 12 classes, indoor scenes only."""
    root = Path(ade_root)
    scenes: dict[str, str] = {}
    scene_file = root / "sceneCategories.txt"
    if scene_file.exists():
        for line in scene_file.read_text(encoding="utf-8").splitlines():
            if line.strip():
                sid, scene = line.split()[:2]
                scenes[sid] = scene
    elif indoor_only:
        raise FileNotFoundError(f"{scene_file} is needed to select indoor scenes")
    out = Path(out_root) / "ade20k"
    counts = {}
    for src_split, dst_split in (("training", "train"), ("validation", "val")):
        _mkdirs(out / dst_split, "rgb", "seg")
        imgs = sorted((root / "images" / src_split).glob("*.jpg"))
        kept = 0
        for p in tqdm(imgs, desc=f"ade20k/{dst_split}"):
            if indoor_only and scenes.get(p.stem) not in ADE20K_INDOOR_SCENES:
                continue
            ann = np.asarray(Image.open(root / "annotations" / src_split / f"{p.stem}.png"))
            (out / dst_split / "rgb" / p.name).write_bytes(p.read_bytes())
            write_seg(out / dst_split / "seg" / f"{p.stem}.png", map_ade20k(ann))
            kept += 1
        counts[dst_split] = kept
    info = {"source": str(root), "indoor_only": indoor_only, "counts": counts}
    _write_manifest(out, info)
    return info


def extract_video_frames(
    videos: list[str | Path],
    out_root: str | Path,
    every_n: int = 10,
    heldout: int = 300,
    calib: int = 500,
    max_side: int = 640,
    seed: int = 0,
) -> dict:
    """Own phone videos -> own/{train,heldout,calib}. Held-out frames are never trained on.

    Frames are assigned per video segment (blocks of 30 sampled frames) rather than per frame
    so near-duplicate neighbours do not leak between train and held-out.
    """
    import cv2

    out = Path(out_root) / "own"
    tmp: list[tuple[str, np.ndarray]] = []
    for v in videos:
        cap = cv2.VideoCapture(str(v))
        k = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if k % every_n == 0:
                h, w = frame.shape[:2]
                s = max_side / max(h, w)
                if s < 1:
                    frame = cv2.resize(frame, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
                tmp.append((f"{Path(v).stem}_{k:06d}", frame))
            k += 1
        cap.release()
    blocks: dict[str, list[int]] = {}
    for i, (name, _) in enumerate(tmp):
        blocks.setdefault(f"{name.rsplit('_', 1)[0]}_{i // 30}", []).append(i)
    order = sorted(blocks)
    rng = np.random.default_rng(seed)
    rng.shuffle(order)
    assign: dict[int, str] = {}
    n_held = n_cal = 0
    for b in order:
        idxs = blocks[b]
        if n_held < heldout:
            split = "heldout"
            n_held += len(idxs)
        elif n_cal < calib:
            split = "calib"
            n_cal += len(idxs)
        else:
            split = "train"
        for i in idxs:
            assign[i] = split
    for split in ("train", "heldout", "calib"):
        _mkdirs(out / split, "rgb")
    counts = {"train": 0, "heldout": 0, "calib": 0}
    for i, (name, frame) in enumerate(tmp):
        split = assign[i]
        cv2.imwrite(str(out / split / "rgb" / f"{name}.jpg"), frame, [cv2.IMWRITE_JPEG_QUALITY, 92])
        counts[split] += 1
    info = {"videos": [str(v) for v in videos], "every_n": every_n, "counts": counts}
    _write_manifest(out, info)
    return info
