"""On-device accuracy: score the outputs the app exported against the same ground truth.

    pv push-eval configs/default.yaml --set nyu      # stage + adb push eval images
    (app: long-press stats -> "On-device eval: export outputs")
    adb pull /sdcard/Android/data/dev.pocketvision/files/eval_out/<model> runs/device_eval/
    pv device-eval configs/default.yaml runs/device_eval/<model> --set nyu

Images are staged at exactly the model input size, so the app's centre crop is a no-op and
preprocessing matches the offline eval (which resizes the full frame).
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from pocketvision.data.datasets import FolderDataset

from .evaluate import pseudo_targets
from .metrics import DepthMeter, SegMeter

APP_DIR = "/sdcard/Android/data/dev.pocketvision/files"


def stage_eval_images(cfg: dict, set_key: str, out_dir: str | Path, limit: int | None = None) -> list[str]:
    data = cfg["data"]
    spec = data["eval"][set_key]
    h, w = data["size"]
    ds = FolderDataset(data["root"], spec["name"], spec["split"], limit=limit)
    out = Path(out_dir)
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    ids = []
    for i, sid in enumerate(ds.ids):
        img = ds.load_raw(i)["image"].permute(1, 2, 0).numpy()
        Image.fromarray(img).resize((w, h), Image.BILINEAR).save(out / f"{sid}.png")
        ids.append(sid)
    return ids


def push(staged: str | Path) -> None:
    adb = shutil.which("adb") or "adb"
    subprocess.run([adb, "shell", "rm", "-rf", f"{APP_DIR}/eval"], check=False)
    subprocess.run([adb, "shell", "mkdir", "-p", f"{APP_DIR}/eval"], check=True)
    for p in sorted(Path(staged).iterdir()):
        subprocess.run([adb, "push", str(p), f"{APP_DIR}/eval/{p.name}"], check=True, capture_output=True)


def read_outputs(out_dir: str | Path) -> tuple[dict[str, tuple[np.ndarray, np.ndarray]], dict]:
    out_dir = Path(out_dir)
    meta = dict(
        line.split("=", 1)
        for line in (out_dir / "meta.txt").read_text(encoding="utf-8").split()
        if "=" in line
    )
    w, h = int(meta["width"]), int(meta["height"])
    outs = {}
    for f in sorted(out_dir.glob("*.depth.f32")):
        sid = f.name[: -len(".depth.f32")]
        depth = np.fromfile(f, dtype="<f4").reshape(h, w)
        seg = np.fromfile(out_dir / f"{sid}.seg.u8", dtype=np.uint8).reshape(h, w)
        outs[sid] = (depth, seg)
    return outs, meta


def score_device_outputs(cfg: dict, set_key: str, out_dir: str | Path) -> dict:
    data = cfg["data"]
    spec = data["eval"][set_key]
    outs, meta = read_outputs(out_dir)
    ds = FolderDataset(data["root"], spec["name"], spec["split"], ids=sorted(outs),
                       teacher_cache=data.get("teacher_cache") if spec.get("pseudo_gt") else None)  # fmt: skip
    dm = DepthMeter(mode=spec.get("depth_mode", "relative"), eigen_crop=bool(spec.get("eigen_crop")))
    sm = SegMeter()
    for i, sid in enumerate(ds.ids):
        s = ds[i]
        batch = {k: (v[None] if isinstance(v, torch.Tensor) else [v]) for k, v in s.items()}
        tgt = pseudo_targets(batch) if spec.get("pseudo_gt") else batch
        depth, seg = outs[sid]
        if bool(tgt["has_depth"][0]):
            dm.update(torch.from_numpy(depth)[None, None], tgt["depth"])
        if bool(tgt["has_seg"][0]):
            sm.update(torch.from_numpy(seg.astype(np.int64))[None], tgt["seg"])
    res = {"images": len(ds), "unit": meta.get("unit")}
    if dm.n:
        res["depth"] = dm.compute()
    if sm.confusion.sum():
        res["seg"] = sm.compute()
    return res
