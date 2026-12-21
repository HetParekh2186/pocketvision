import numpy as np
import torch

from pocketvision.bench.metrics import DepthMeter, SegMeter, boundary_fscore, seg_boundary_fscore


def test_depth_meter_perfect_relative_prediction():
    gt = torch.rand(2, 1, 20, 20) * 5 + 0.5
    m = DepthMeter(mode="relative")
    m.update(3.0 / gt + 0.01, gt)  # disparity up to scale and shift
    r = m.compute()
    assert r["abs_rel"] < 1e-3 and r["d1"] == 1.0 and r["n"] == 2


def test_depth_meter_metric_known_error():
    gt = torch.full((1, 1, 4, 4), 2.0)
    m = DepthMeter(mode="metric")
    m.update(torch.full((1, 1, 4, 4), 2.2), gt)
    assert abs(m.compute()["abs_rel"] - 0.1) < 1e-5


def test_seg_meter_miou():
    gt = torch.tensor([[[0, 0, 1, 1]]])
    pred = torch.tensor([[[0, 1, 1, 1]]])
    m = SegMeter()
    m.update(pred, gt)
    r = m.compute()
    # class 0: IoU 1/2; class 1: IoU 2/3; absent classes excluded
    assert abs(r["miou"] - (0.5 + 2 / 3) / 2) < 1e-6
    assert r["per_class_iou"]["floor"] == 0.5 and r["per_class_iou"]["bed"] is None


def test_seg_meter_ignores_void():
    m = SegMeter()
    m.update(torch.tensor([[[3, 3]]]), torch.tensor([[[3, 255]]]))
    assert m.compute()["miou"] == 1.0 and m.confusion.sum() == 1


def test_boundary_fscore():
    a = torch.zeros(1, 10, 10, dtype=torch.long)
    a[:, :, 5:] = 1
    assert seg_boundary_fscore(a, a) == 1.0
    b = torch.zeros(1, 10, 10, dtype=torch.long)
    b[:, :, 6:] = 1
    assert seg_boundary_fscore(b, a, tolerance=1) == 1.0
    gt_edges = torch.zeros(1, 4, 4, dtype=torch.bool)
    gt_edges[:, :, 2] = True
    assert boundary_fscore(torch.zeros(1, 4, 4, dtype=torch.bool), gt_edges) == 0.0
    assert np.isfinite(seg_boundary_fscore(b, a, tolerance=0))
