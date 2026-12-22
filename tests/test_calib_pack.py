"""Packed calibration images (a release asset) must reproduce the dataset calibration batches."""

import torch

from pocketvision.config import apply_overrides
from pocketvision.pipeline import calibration_batches, pack_calibration


def test_pack_calibration_round_trip(ci_cfg, tmp_path):
    out = pack_calibration(ci_cfg, tmp_path / "calib.npz", count=6)
    ref = torch.cat(calibration_batches(ci_cfg, count=6))
    packed = torch.cat(
        calibration_batches(apply_overrides(ci_cfg, [f"data.calib_npz={out}"]), count=6, batch_size=4)
    )
    assert packed.shape == ref.shape
    # uint8 storage: within half a grey level after normalization (std ~0.225 -> 1/255/0.225/2)
    assert (packed - ref).abs().max() < 0.01
