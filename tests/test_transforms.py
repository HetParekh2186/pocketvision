import random

import torch

from pocketvision.data.transforms import (
    AugmentConfig,
    TrainTransform,
    crop_sample,
    hflip_sample,
    resize_sample,
)


def _sample(h=60, w=80):
    # Encode the x coordinate in every field so misalignment is detectable.
    xs = torch.arange(w).float().expand(h, w)
    return {
        "image": torch.stack([xs, xs, xs]).to(torch.uint8),
        "depth": (xs + 1)[None].clone(),
        "seg": (xs.long() % 12).clone(),
        "teacher_disp": (xs + 1)[None].clone(),
        "teacher_idx": (xs.long() % 12)[None].repeat(3, 1, 1),
        "teacher_prob": torch.ones(3, h, w) / 3,
    }


def test_flip_keeps_fields_aligned():
    s = hflip_sample(_sample())
    assert s["depth"][0, 0, 0] == 80 and s["seg"][0, 0] == 79 % 12
    assert s["image"][0, 0, 0] == 79 and s["teacher_idx"][0, 0, 0] == 79 % 12


def test_crop_then_resize_alignment():
    s = crop_sample(_sample(), 10, 20, 30, 40)
    assert s["depth"].shape[-2:] == (30, 40) and s["seg"][0, 0] == 20 % 12
    s = resize_sample(s, (15, 20))
    # Nearest-resized seg and depth stay consistent with each other.
    assert torch.equal((s["depth"][0] - 1).long() % 12, s["seg"])
    assert set(s["seg"].unique().tolist()) <= set(range(12))


def test_train_transform_shapes_and_alignment():
    t = TrainTransform(AugmentConfig(size=(32, 48), color_jitter=0.0), rng=random.Random(3))
    for _ in range(5):
        s = t(_sample())
        assert s["image"].shape == (3, 32, 48) and s["image"].dtype == torch.float32
        assert s["depth"].shape == (1, 32, 48) and s["seg"].shape == (32, 48)
        assert torch.equal((s["depth"][0] - 1).long() % 12, s["seg"])
        assert torch.equal(s["teacher_idx"][0], s["seg"])
