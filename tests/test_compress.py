import torch

from pocketvision.compress.prune import macs_and_params, prune_once, run_pruning
from pocketvision.compress.quantsim import QuantSim, layer_sensitivity, output_error, simulate_int8
from pocketvision.models.student import Student, StudentConfig, count_params


def _model():
    return Student(StudentConfig(backbone="mobilenetv3_small_100", pretrained=False, decoder_width=32)).eval()


def test_prune_reduces_params_and_keeps_output_shapes():
    m = _model()
    p = prune_once(m, (64, 64), ratio=0.3)
    assert count_params(p) < 0.85 * count_params(m)
    out = p(torch.randn(1, 3, 64, 64))
    assert out["depth"].shape == (1, 1, 64, 64) and out["seg"].shape == (1, 12, 64, 64)
    assert count_params(m) == count_params(_model())  # original untouched
    macs, params = macs_and_params(p, (64, 64))
    assert macs > 0 and params == count_params(p)


def test_taylor_prune_uses_gradients():
    m = _model()
    x = torch.randn(2, 3, 64, 64)
    p = prune_once(m, (64, 64), ratio=0.3, loss_fn=lambda mm: sum(v.square().mean() for v in mm(x).values()))
    assert count_params(p) < 0.85 * count_params(m)
    assert all(q.grad is None for q in p.parameters())
    assert p(x)["seg"].shape == (2, 12, 64, 64)


def test_run_pruning_stops_on_budget(ci_cfg):
    cfg = dict(ci_cfg)
    cfg["prune"] = dict(cfg["prune"], rounds=3, ratio_per_round=0.2, max_miou_drop=3.0, max_absrel_rise=0.01)
    cfg["data"] = dict(cfg["data"], size=[64, 64])
    accs = iter([{"miou": 50.0, "abs_rel": 0.10}, {"miou": 45.0, "abs_rel": 0.10}])  # mIoU in points
    recs = run_pruning(
        cfg, _model(), {"miou": 50.0, "abs_rel": 0.10}, finetune=lambda m, r: m, evaluate=lambda m: next(accs)
    )
    assert [r["accepted"] for r in recs] == [True, False]
    assert recs[1]["stop_reason"] == "accuracy budget"


def test_quantsim_int8_is_close_and_removable():
    m = _model()
    xs = [torch.randn(2, 3, 64, 64) for _ in range(3)]
    with torch.no_grad():
        ref = m(xs[0])
    sim = simulate_int8(m, xs)
    with torch.no_grad():
        q = m(xs[0])
    err = output_error(ref, q)
    assert 0 < err["depth_rel_err"] < 0.5 and err["seg_disagree"] < 0.5
    sim.remove()
    with torch.no_grad():
        assert torch.allclose(m(xs[0])["depth"], ref["depth"])


def test_quantsim_gradients_flow_for_qat():
    m = _model().train()
    sim = QuantSim(m)
    sim.calibrate([torch.randn(2, 3, 64, 64)])
    sim.enable()
    m.train()
    out = m(torch.randn(2, 3, 64, 64))
    (out["depth"].mean() + out["seg"].mean()).backward()
    assert m.backbone.conv_stem.weight.grad is not None
    sim.remove()


def test_layer_sensitivity_ranks_every_layer():
    m = _model()
    xs = [torch.randn(1, 3, 64, 64) for _ in range(2)]
    rows = layer_sensitivity(m, xs, xs[:1])
    assert len(rows) == len(QuantSim(m).layers)
    assert rows[0]["score"] >= rows[-1]["score"]
