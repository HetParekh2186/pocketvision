"""Stage 3: structured channel pruning (whole channels, which phones can actually speed up).

Each round removes `ratio_per_round` of the prunable channels, ranked by first-order Taylor
importance (|weight x gradient| of the distillation loss on a few training batches, grouped across
coupled layers by torch-pruning's dependency graph), rounded to multiples of 8 so the result
maps cleanly onto accelerator tiles, then fine-tunes. Output heads are never pruned, and
neither are narrow layers (< MIN_PRUNE_CHANNELS): rounding a 16-channel layer to a multiple of
8 can only halve it, so a nominal 5% round halved the stem and cost ~36 mIoU before fine-tuning.

Why Taylor: MobileNetV3 has folded-in BN and SE gates, so weight magnitude says little about how
much a channel matters. At 10% with no fine-tune, magnitude pruning left 8/8 mIoU (NYU/ADE) and
Taylor 24/30. Without a loss function (unit tests) it falls back to L2 magnitude.
"""

from __future__ import annotations

import copy
import logging
from collections.abc import Callable

import torch
import torch.nn as nn

log = logging.getLogger(__name__)

MIN_PRUNE_CHANNELS = 64  # with round_to=8 the rounding error stays <= 12.5%


def head_layers(model: nn.Module) -> list[nn.Module]:
    """Final 1x1 convs that produce depth / seg outputs: their output width is fixed."""
    return [
        m.head
        for m in (getattr(model, "depth_head", None), getattr(model, "seg_head", None))
        if m is not None
    ]


def protected_layers(model: nn.Module, min_channels: int = MIN_PRUNE_CHANNELS) -> list[nn.Module]:
    """Output heads plus every conv / linear narrower than `min_channels`."""
    narrow = [
        m
        for m in model.modules()
        if (isinstance(m, nn.Conv2d) and m.out_channels < min_channels)
        or (isinstance(m, nn.Linear) and m.out_features < min_channels)
    ]
    return head_layers(model) + narrow


def macs_and_params(model: nn.Module, size: tuple[int, int]) -> tuple[int, int]:
    import torch_pruning as tp

    was_training = model.training
    model.eval()
    device = next(model.parameters()).device
    macs, params = tp.utils.count_ops_and_params(model, torch.randn(1, 3, *size, device=device))
    model.train(was_training)
    return int(macs), int(params)


LossFn = Callable[[nn.Module], torch.Tensor]


def prune_once(
    model: nn.Module, size: tuple[int, int], ratio: float, round_to: int = 8, loss_fn: LossFn | None = None
) -> nn.Module:
    """Return a pruned copy of `model` with ~ratio of channels removed in each prunable group.

    loss_fn(model) -> scalar loss enables Taylor importance; gradients are accumulated from it
    once before the pruning step.
    """
    import torch_pruning as tp

    model = copy.deepcopy(model).eval()
    device = next(model.parameters()).device
    example = torch.randn(1, 3, *size, device=device)
    if loss_fn is not None:
        importance = tp.importance.GroupTaylorImportance()
    else:
        importance = tp.importance.GroupMagnitudeImportance(p=2)
    pruner = tp.pruner.MetaPruner(
        model,
        example,
        importance=importance,
        pruning_ratio=ratio,
        ignored_layers=protected_layers(model),
        round_to=round_to,
        global_pruning=False,
    )
    if loss_fn is not None:
        model.zero_grad(set_to_none=True)
        loss_fn(model).backward()
        for prm in model.parameters():  # layers the loss never reached rank as unimportant, not crash
            if prm.grad is None:
                prm.grad = torch.zeros_like(prm)
    pruner.step()
    model.zero_grad(set_to_none=True)
    return model


def run_pruning(
    cfg: dict,
    student: nn.Module,
    baseline: dict,
    finetune,
    evaluate,
    latency_fn=None,
    loss_fn: LossFn | None = None,
) -> list[dict]:
    """Iterative prune -> fine-tune -> evaluate, stopping on budget or when latency stops dropping.

    finetune(model, round_idx) -> model; evaluate(model) -> {"miou": points 0-100, "abs_rel": ..};
    latency_fn(model) -> ms (proxy or on-device); loss_fn(model) -> loss enables Taylor importance. Returns one record per round (incl. rejected).
    """
    pc = cfg["prune"]
    size = tuple(cfg["data"]["size"])
    records = []
    current = student
    prev_latency = latency_fn(current) if latency_fn else None
    for r in range(pc["rounds"]):
        candidate = prune_once(current, size, pc["ratio_per_round"], loss_fn=loss_fn)
        candidate = finetune(candidate, r)
        acc = evaluate(candidate)
        macs, params = macs_and_params(candidate, size)
        lat = latency_fn(candidate) if latency_fn else None
        miou_drop = (baseline.get("miou", 0) - acc.get("miou", 0)) if "miou" in baseline else 0.0
        absrel_rise = (acc.get("abs_rel", 0) - baseline.get("abs_rel", 0)) if "abs_rel" in baseline else 0.0
        rec = {"round": r + 1, "macs": macs, "params": params, "latency_ms": lat, **acc,
               "miou_drop": miou_drop, "absrel_rise": absrel_rise, "model": candidate}  # fmt: skip
        over_budget = miou_drop > pc["max_miou_drop"] or absrel_rise > pc["max_absrel_rise"]
        stalled = lat is not None and prev_latency is not None and lat > 0.97 * prev_latency
        rec["accepted"] = not over_budget and not stalled
        rec["stop_reason"] = (
            "accuracy budget" if over_budget else ("latency stopped dropping" if stalled else None)
        )
        records.append(rec)
        log.info("prune round %d: params=%.2fM macs=%.2fG %s accepted=%s", r + 1, params / 1e6, macs / 1e9,
                 {k: v for k, v in acc.items()}, rec["accepted"])  # fmt: skip
        if not rec["accepted"]:
            break
        current, prev_latency = candidate, lat
    return records
