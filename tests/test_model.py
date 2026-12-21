import pytest
import torch

from pocketvision.models.student import DeployWrapper, Student, StudentConfig, count_params


@pytest.mark.parametrize("backbone", ["mobilenetv3_small_100", "mobilenetv3_large_100"])
def test_student_output_shapes(backbone):
    m = Student(StudentConfig(backbone=backbone, pretrained=False, decoder_width=32)).eval()
    out = m(torch.randn(2, 3, 96, 128))
    assert out["depth"].shape == (2, 1, 96, 128) and out["seg"].shape == (2, 12, 96, 128)
    assert (out["depth"] >= 0).all()
    low = m(torch.randn(1, 3, 96, 128), upsample=False)
    assert low["depth"].shape[-2:] == (24, 32)


def test_deploy_wrapper_folds_normalisation():
    m = Student(StudentConfig(backbone="mobilenetv3_small_100", pretrained=False, decoder_width=16)).eval()
    w = DeployWrapper(m, seg_output="argmax", upsample=True).eval()
    raw = torch.rand(1, 3, 64, 64) * 255
    mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
    with torch.no_grad():
        d, s = w(raw)
        ref = m((raw / 255 - mean) / std)
    assert torch.allclose(d, ref["depth"], atol=1e-4)
    assert torch.equal(s[:, 0].long(), ref["seg"].argmax(1))


def test_single_task_and_param_count():
    m = Student(StudentConfig(backbone="mobilenetv3_small_100", pretrained=False, tasks=["depth"]))
    assert "seg" not in m(torch.randn(1, 3, 64, 64)) and count_params(m) < 3e6
