import torch

from pocketvision.data.datasets import SyntheticDataset, collate
from pocketvision.train.losses import (
    DistillLoss,
    align_scale_shift,
    anchor_loss,
    gradient_matching_loss,
    normalize_target,
    ssi_loss,
    topk_kl_loss,
)


def test_alignment_recovers_scale_and_shift():
    target = torch.rand(2, 1, 8, 8) + 0.5
    pred = (target - 0.3) / 2.0
    s, t = align_scale_shift(pred, target, torch.ones_like(target, dtype=torch.bool))
    assert torch.allclose(s.flatten(), torch.tensor([2.0, 2.0]), atol=1e-4)
    assert torch.allclose(t.flatten(), torch.tensor([0.3, 0.3]), atol=1e-4)


def test_ssi_zero_when_equal_and_ignores_global_scale():
    target = torch.rand(3, 1, 16, 16) + 0.1
    mask = torch.ones_like(target, dtype=torch.bool)
    assert ssi_loss(target, target, mask) < 1e-5
    assert ssi_loss(7.0 * target + 2.0, target, mask) < 1e-4
    assert gradient_matching_loss(3.0 * target, target, mask) < 1e-4
    assert ssi_loss(torch.rand_like(target), target, mask) > 1e-2


def test_ssi_respects_mask_and_empty_masks():
    target = torch.rand(2, 1, 8, 8)
    pred = target.clone()
    pred[..., :4] = 100.0
    mask = torch.zeros_like(target, dtype=torch.bool)
    mask[..., 4:] = True
    assert ssi_loss(pred, target, mask) < 1e-5
    assert ssi_loss(pred, target, torch.zeros_like(mask)) == 0


def test_topk_kl_zero_when_student_matches_teacher():
    idx = torch.tensor([0, 1, 2]).view(1, 3, 1, 1).expand(1, 3, 4, 4).contiguous()
    prob = torch.tensor([0.7, 0.2, 0.1]).view(1, 3, 1, 1).expand(1, 3, 4, 4).contiguous()
    logits = torch.full((1, 12, 4, 4), -30.0)
    logits[:, :3] = prob[:, :3].log()
    assert topk_kl_loss(logits, idx, prob, temperature=1.0) < 1e-4
    assert topk_kl_loss(torch.zeros(1, 12, 4, 4), idx, prob, temperature=1.0) > 0.1


def test_distill_loss_runs_on_mixed_batch():
    batch = collate([SyntheticDataset(2, (32, 32))[i] for i in range(2)])
    batch["has_depth"][1] = False  # second sample uses teacher depth
    batch["has_seg"][0] = False
    out = {
        "depth": torch.rand(2, 1, 32, 32, requires_grad=True),
        "seg": torch.randn(2, 12, 32, 32, requires_grad=True),
    }
    loss, logs = DistillLoss(uncertainty=True)(out, batch)
    loss.backward()
    assert torch.isfinite(loss) and {"ssi", "grad", "ce", "kl", "total"} <= logs.keys()
    assert out["depth"].grad is not None and out["seg"].grad is not None


def test_alignment_degenerate_constant_prediction_is_stable():
    # Constant prediction: the 2x2 normal equations are singular. Must not return a wild scale.
    target = torch.full((3, 1, 40, 50), 0.25) + torch.arange(3).view(3, 1, 1, 1) * 0.1
    pred = target.clone()
    s, t = align_scale_shift(pred, target, torch.ones_like(target, dtype=torch.bool))
    assert torch.allclose(s * pred + t, target, atol=1e-5)


def test_depth_losses_are_unitless():
    # Teacher disparity (tens) and GT disparity (1/m, below 1) must give the same loss
    # for the same structure, or depth swamps segmentation and the two sources are unbalanced.
    torch.manual_seed(0)
    pred = torch.rand(2, 1, 16, 16)
    target = torch.rand(2, 1, 16, 16)
    mask = torch.ones_like(target, dtype=torch.bool)
    mask[:, :, :2] = False
    for fn in (ssi_loss, gradient_matching_loss):
        base = fn(pred, target, mask)
        assert torch.allclose(fn(pred, target * 50 + 3, mask), base, rtol=1e-4, atol=1e-5)
        assert torch.allclose(fn(pred, target * 0.02, mask), base, rtol=1e-4, atol=1e-5)


def test_anchor_pins_scale_and_sign():
    # SSI/gradient terms are blind to scale and sign; the anchor is not, which stops drift.
    torch.manual_seed(0)
    target = torch.rand(2, 1, 16, 16) + 0.1
    mask = torch.ones_like(target, dtype=torch.bool)
    good = normalize_target(target, mask)
    assert anchor_loss(good, target, mask) < 1e-5
    assert ssi_loss(3 * good + 7, target, mask) < 1e-4  # invariant terms cannot tell
    assert anchor_loss(3 * good + 7, target, mask) > 1.0  # the anchor can
    assert ssi_loss(-good, target, mask) > 1.0  # but a flipped (far = near) prediction is penalized


def test_depth_loss_has_no_shrink_escape():
    # A near-constant prediction must score like a bad prediction, not get a free pass.
    torch.manual_seed(0)
    target = torch.rand(2, 1, 16, 16) + 0.1
    mask = torch.ones_like(target, dtype=torch.bool)
    tiny = 1e-4 * torch.rand_like(target)
    pred = tiny.clone().requires_grad_()
    ssi_loss(pred, target, mask).backward()
    assert pred.grad.abs().mean() > 1.0  # gradient grows, not vanishes, as the output shrinks
