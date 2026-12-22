"""The full training loop must be able to drive the loss near zero on 8 images (spec: overfit test)."""

import pytest
import torch

from pocketvision.config import apply_overrides
from pocketvision.data.datasets import SyntheticDataset, collate
from pocketvision.train.trainer import build_loss, build_model, train


@pytest.mark.slow
def test_overfit_eight_images(ci_cfg):
    cfg = apply_overrides(
        ci_cfg,
        [
            "train.limit_train=8",
            "train.batch_size=8",
            "train.epochs=150",
            "train.lr=3e-3",
            "train.warmup_epochs=0",
            "train.backbone_lr_mult=1.0",
            "train.eval_every=1000",
            "train.log_every=1000",
            "train.weight_decay=0",
        ],
    )
    model = build_model(cfg)
    criterion = build_loss(cfg)
    batch = collate([SyntheticDataset(8, tuple(cfg["data"]["size"]), seed=cfg["seed"])[i] for i in range(8)])
    model.eval()
    with torch.no_grad():
        start, _ = criterion(model(batch["image"]), batch)
    model, ckpt, metrics = train(cfg, model=model, stage="overfit")
    model.cpu().eval()
    with torch.no_grad():
        end, logs = criterion(model(batch["image"]), batch)
    assert ckpt.exists()
    assert float(end) < 0.15 * float(start), (float(start), logs)
    # Each task must actually learn: a depth prediction uncorrelated with the target scores ~1.0
    # (normalized units), which once hid behind a falling total.
    assert logs["ssi"] < 0.3, logs
    assert logs["ce"] < 0.5, logs
    assert metrics["summary"]  # evaluation ran on the synthetic eval sets
