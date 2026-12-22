"""Canonical on-disk layout: loader, teacher-cache join, and the on-device eval round trip."""

import numpy as np
import torch
from PIL import Image

from pocketvision.bench.device_eval import score_device_outputs, stage_eval_images
from pocketvision.config import apply_overrides, load_config
from pocketvision.data.datasets import FolderDataset, collate, write_depth, write_seg
from pocketvision.data.transforms import AugmentConfig, TrainTransform


def _make_dataset(root, name="nyu", split="test", n=3, h=48, w=64):
    d = root / name / split
    for sub in ("rgb", "depth", "seg"):
        (d / sub).mkdir(parents=True)
    rng = np.random.default_rng(0)
    for i in range(n):
        Image.fromarray(rng.integers(0, 255, (h, w, 3), dtype=np.uint8)).save(d / "rgb" / f"{i:03d}.jpg")
        write_depth(d / "depth" / f"{i:03d}.png", np.full((h, w), 2.0 + i, dtype=np.float32))
        seg = np.zeros((h, w), dtype=np.uint8)
        seg[: h // 2] = 1
        write_seg(d / "seg" / f"{i:03d}.png", seg)
    return d


def test_folder_dataset_reads_and_joins_teacher(tmp_path):
    _make_dataset(tmp_path / "datasets", split="train")
    cache = tmp_path / "cache" / "nyu" / "train"
    cache.mkdir(parents=True)
    np.savez_compressed(cache / "000.npz", disp=np.ones((24, 32), np.float16),
                        topk_idx=np.zeros((3, 24, 32), np.uint8), topk_prob=np.full((3, 24, 32), 1 / 3, np.float16))  # fmt: skip
    ds = FolderDataset(tmp_path / "datasets", "nyu", "train", TrainTransform(AugmentConfig(size=(32, 32))),
                       teacher_cache=tmp_path / "cache")  # fmt: skip
    a, b = ds[0], ds[1]
    assert a["has_teacher"] and not b["has_teacher"] and a["has_depth"] and a["has_seg"]
    assert abs(float(a["depth"].max()) - 2.0) < 1e-3  # millimetre png round trip
    batch = collate([a, b])
    assert batch["image"].shape == (2, 3, 32, 32) and batch["teacher_prob"].shape == (2, 3, 32, 32)


def test_device_eval_round_trip(tmp_path):
    root = tmp_path / "datasets"
    _make_dataset(root)
    cfg = apply_overrides(
        load_config("configs/default.yaml"), [f"data.root={root.as_posix()}", "data.size=[24,32]"]
    )
    staged = tmp_path / "staged"
    ids = stage_eval_images(cfg, "nyu", staged)
    assert len(ids) == 3 and Image.open(staged / "000.png").size == (32, 24)
    # Fake what the app writes: perfect disparity + perfect seg at stride 4 of a 24x32 input.
    out = tmp_path / "eval_out"
    out.mkdir()
    for i, sid in enumerate(ids):
        (np.full((6, 8), 1.0 / (2.0 + i), dtype="<f4")).tofile(out / f"{sid}.depth.f32")
        seg = np.zeros((6, 8), np.uint8)
        seg[:3] = 1
        seg.tofile(out / f"{sid}.seg.u8")
    (out / "meta.txt").write_text("width=8\nheight=6\nunit=GPU\n", encoding="utf-8")
    r = score_device_outputs(cfg, "nyu", out)
    assert r["images"] == 3 and r["unit"] == "GPU"
    assert r["seg"]["miou"] == 1.0
    assert r["depth"]["d1"] == 1.0
    assert torch.isfinite(torch.tensor(r["depth"]["abs_rel"]))
