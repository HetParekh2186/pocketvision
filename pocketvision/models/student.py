"""Two-headed student: one shared backbone, one light FPN-style decoder per task.

Only ops that Core ML / LiteRT accelerators handle well are used: conv, depthwise conv,
batch norm (folded at export), ReLU/hardswish, bilinear resize with align_corners=False, add.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import timm
import torch
import torch.nn as nn
import torch.nn.functional as F

from pocketvision.data.labels import NUM_CLASSES

# Backbone candidates from the spec. out_indices pick the stride 4/8/16/32 feature maps.
BACKBONES: dict[str, dict] = {
    "mobilenetv3_large_100": {"out_indices": (1, 2, 3, 4)},
    "mobilenetv3_small_100": {"out_indices": (1, 2, 3, 4)},
    "mobileone_s0": {"out_indices": (1, 2, 3, 4)},
    "mobileone_s1": {"out_indices": (1, 2, 3, 4)},
    "efficientvit_b1": {"out_indices": (0, 1, 2, 3)},
    "resnet18": {"out_indices": (1, 2, 3, 4)},  # reference only
}


def conv_bn_act(cin: int, cout: int, k: int = 3, groups: int = 1) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(cin, cout, k, padding=k // 2, groups=groups, bias=False),
        nn.BatchNorm2d(cout),
        nn.ReLU(inplace=True),
    )


class SepConv(nn.Sequential):
    """Depthwise 3x3 + pointwise 1x1, both with BN + ReLU."""

    def __init__(self, cin: int, cout: int):
        super().__init__(conv_bn_act(cin, cin, 3, groups=cin), conv_bn_act(cin, cout, 1))


class FPNDecoder(nn.Module):
    """Lightweight top-down FPN that fuses all levels at stride 4."""

    def __init__(self, in_channels: list[int], width: int, out_channels: int):
        super().__init__()
        self.lateral = nn.ModuleList(conv_bn_act(c, width, 1) for c in in_channels)
        self.smooth = nn.ModuleList(SepConv(width, width) for _ in in_channels)
        self.fuse = SepConv(width, width)
        self.head = nn.Conv2d(width, out_channels, 1)

    def forward(self, feats: list[torch.Tensor]) -> torch.Tensor:
        laterals = [lat(f) for lat, f in zip(self.lateral, feats, strict=True)]
        x = laterals[-1]
        outs = [self.smooth[-1](x)]
        for i in range(len(laterals) - 2, -1, -1):
            x = laterals[i] + F.interpolate(
                x, size=laterals[i].shape[-2:], mode="bilinear", align_corners=False
            )
            outs.append(self.smooth[i](x))
        size = outs[-1].shape[-2:]
        fused = outs[-1]
        for o in outs[:-1]:
            fused = fused + F.interpolate(o, size=size, mode="bilinear", align_corners=False)
        return self.head(self.fuse(fused))


@dataclass
class StudentConfig:
    backbone: str = "mobilenetv3_large_100"
    pretrained: bool = True
    decoder_width: int = 64
    seg_decoder_width: int | None = None
    num_classes: int = NUM_CLASSES
    tasks: list[str] = field(default_factory=lambda: ["depth", "seg"])
    feature_distill: bool = False


class Student(nn.Module):
    """Returns {"depth": Bx1xHxW (relative disparity, normalized units: per-image median ~0, mean
    abs deviation ~1, bigger = nearer), "seg": BxCxHxW logits, "feats": [...]}."""

    def __init__(self, cfg: StudentConfig | None = None, **overrides):
        super().__init__()
        cfg = cfg or StudentConfig()
        for k, v in overrides.items():
            setattr(cfg, k, v)
        self.cfg = cfg
        spec = BACKBONES.get(cfg.backbone, {"out_indices": (1, 2, 3, 4)})
        self.backbone = timm.create_model(
            cfg.backbone, pretrained=cfg.pretrained, features_only=True, out_indices=spec["out_indices"]
        )
        chs = list(self.backbone.feature_info.channels())
        self.feature_channels = chs
        self.depth_head = FPNDecoder(chs, cfg.decoder_width, 1) if "depth" in cfg.tasks else None
        sw = cfg.seg_decoder_width or cfg.decoder_width
        self.seg_head = FPNDecoder(chs, sw, cfg.num_classes) if "seg" in cfg.tasks else None

    def forward(self, x: torch.Tensor, upsample: bool = True) -> dict[str, torch.Tensor]:
        feats = self.backbone(x)
        out: dict[str, torch.Tensor] = {}
        size = x.shape[-2:]
        if self.depth_head is not None:
            d = self.depth_head(feats)
            if upsample:
                d = F.interpolate(d, size=size, mode="bilinear", align_corners=False)
            # Linear output in normalized disparity units (see losses.normalize_target). A ReLU or
            # softplus here died on real data: with a scale-invariant loss nothing pins the output
            # range, it drifted negative and the gradient vanished. The anchor loss pins it instead;
            # DeployWrapper shifts it positive for the apps.
            out["depth"] = d
        if self.seg_head is not None:
            s = self.seg_head(feats)
            if upsample:
                s = F.interpolate(s, size=size, mode="bilinear", align_corners=False)
            out["seg"] = s
        if self.cfg.feature_distill:
            out["feats"] = feats
        return out


class DeployWrapper(nn.Module):
    """What gets exported: raw RGB in [0, 255] (NCHW float) -> (depth, seg).

    Normalisation is folded into the graph so the app only resizes. seg_output="argmax"
    returns class ids as float (1 channel, 12x less output traffic); "probs" returns softmax.
    upsample=False keeps outputs at stride 4 and lets the GPU shader upsample for free.
    """

    def __init__(self, model: Student, seg_output: str = "argmax", upsample: bool = False):
        super().__init__()
        self.model = model
        self.seg_output = seg_output
        self.upsample = upsample
        mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1) * 255.0
        std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1) * 255.0
        self.register_buffer("mean", mean)
        self.register_buffer("inv_std", 1.0 / std)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = (x - self.mean) * self.inv_std
        out = self.model(x, upsample=self.upsample)
        # Apps want positive disparity (bigger = nearer); shift each frame so its minimum is ~0.
        depth = out["depth"]
        depth = depth - depth.amin(dim=(2, 3), keepdim=True) + 1e-3
        seg = out["seg"]
        if self.seg_output == "argmax":
            seg = seg.argmax(1, keepdim=True).float()
        elif self.seg_output == "probs":
            seg = seg.softmax(1)
        return depth, seg


def build_student(cfg: dict | StudentConfig | None = None) -> Student:
    if isinstance(cfg, dict):
        cfg = StudentConfig(**cfg)
    return Student(cfg)


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
