"""Golden-image regression: 30 fixed hard cases (glass, mirrors, dark rooms, stairs) with saved
expected outputs. A new checkpoint fails if it drifts past a threshold on them.

Layout:  golden/<case>.jpg  (+ golden/expected/<case>.npz written by `pv golden --update`)
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from pocketvision.data.datasets import read_rgb
from pocketvision.data.transforms import EvalTransform
from pocketvision.train.losses import align_scale_shift


def _images(golden_dir: Path) -> list[Path]:
    return sorted(p for p in golden_dir.iterdir() if p.suffix.lower() in {".jpg", ".png"})


@torch.no_grad()
def _predict(predict, path: Path, size: tuple[int, int]) -> dict:
    x = EvalTransform(size)({"image": read_rgb(path)})["image"][None]
    out = predict(x)
    seg = out["seg"] if out["seg"].dim() == 3 else out["seg"].argmax(1)
    return {"depth": out["depth"][0, 0].numpy(), "seg": seg[0].numpy().astype(np.uint8)}


def update_golden(predict, golden_dir: str | Path, size: tuple[int, int]) -> int:
    golden_dir = Path(golden_dir)
    (golden_dir / "expected").mkdir(parents=True, exist_ok=True)
    imgs = _images(golden_dir)
    for p in imgs:
        np.savez_compressed(golden_dir / "expected" / f"{p.stem}.npz", **_predict(predict, p, size))
    return len(imgs)


def check_golden(predict, golden_dir: str | Path, size: tuple[int, int], min_seg_agreement: float = 0.90,
                 max_depth_rel_err: float = 0.10) -> dict:  # fmt: skip
    golden_dir = Path(golden_dir)
    rows, failed = [], []
    for p in _images(golden_dir):
        exp_path = golden_dir / "expected" / f"{p.stem}.npz"
        if not exp_path.exists():
            continue
        exp = np.load(exp_path)
        got = _predict(predict, p, size)
        agree = float((exp["seg"] == got["seg"]).mean())
        ref = torch.from_numpy(exp["depth"].astype(np.float32))[None, None]
        new = torch.from_numpy(got["depth"].astype(np.float32))[None, None]
        mask = ref > 1e-6
        s, t = align_scale_shift(new, ref, mask)
        rel = float((((s * new + t) - ref).abs() / ref.clamp(min=1e-6))[mask].mean()) if mask.any() else 0.0
        ok = agree >= min_seg_agreement and rel <= max_depth_rel_err
        rows.append({"case": p.stem, "seg_agreement": agree, "depth_rel_err": rel, "ok": ok})
        if not ok:
            failed.append(p.stem)
    return {"cases": len(rows), "failed": failed, "passed": not failed and bool(rows), "rows": rows}
