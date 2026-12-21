import pytest
import torch

from pocketvision.config import load_config


@pytest.fixture(autouse=True)
def _seed():
    torch.manual_seed(0)


@pytest.fixture
def ci_cfg(tmp_path):
    cfg = load_config("configs/ci.yaml", [f"runs_dir={tmp_path.as_posix()}/runs"])
    return cfg
