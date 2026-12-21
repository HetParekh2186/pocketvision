from pocketvision.config import apply_overrides, fingerprint, get, load_config


def test_extends_and_overrides():
    cfg = load_config(
        "configs/ci.yaml", ["train.epochs=7", "model.backbone=mobileone_s1", "data.size=[64,64]"]
    )
    assert cfg["train"]["epochs"] == 7 and cfg["model"]["backbone"] == "mobileone_s1"
    assert cfg["data"]["size"] == [64, 64]
    assert cfg["loss"]["temperature"] == 2.0  # inherited from default.yaml
    assert get(cfg, "export.opset") == 17 and get(cfg, "nope.x", 3) == 3


def test_fingerprint_changes_with_config():
    a = {"x": 1}
    assert fingerprint(a) != fingerprint(apply_overrides(a, ["x=2"]))
