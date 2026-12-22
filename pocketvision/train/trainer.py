"""Training loop shared by distillation (stage 2), pruning fine-tunes (stage 3) and QAT (stage 4)."""

from __future__ import annotations

import logging
import math
import random
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset

from pocketvision.bench.evaluate import evaluate_predictor, summarize, torch_predictor
from pocketvision.data.datasets import FolderDataset, SyntheticDataset, build_mixed, collate
from pocketvision.data.transforms import AugmentConfig, TrainTransform
from pocketvision.models.student import Student, StudentConfig, count_params
from pocketvision.utils import Tracker, get_device, save_checkpoint, seed_everything

from .losses import DistillLoss

log = logging.getLogger(__name__)


def build_train_set(cfg: dict) -> torch.utils.data.Dataset:
    data, tr = cfg["data"], cfg["train"]
    size = tuple(data["size"])
    if data.get("synthetic"):
        ds = SyntheticDataset(n=tr.get("limit_train") or 64, size=size, seed=cfg.get("seed", 0))
    else:
        transform = TrainTransform(AugmentConfig(size=size), rng=random.Random(cfg.get("seed", 0)))
        cache = data.get("teacher_cache") if tr.get("distill", True) else None
        parts = []
        for spec in data["train"]:
            try:
                parts.append(
                    FolderDataset(data["root"], spec["name"], spec["split"], transform, teacher_cache=cache)
                )
            except FileNotFoundError as e:
                log.warning("skipping train set %s/%s: %s", spec["name"], spec["split"], e)
        if not parts:
            raise RuntimeError("no training data found; run `pv prepare-*` first or set data.synthetic=true")
        ds = build_mixed(parts)
    limit = tr.get("limit_train")
    if limit and len(ds) > limit:
        ds = Subset(ds, range(limit))
    return ds


def build_model(cfg: dict) -> Student:
    m = cfg["model"]
    return Student(
        StudentConfig(
            backbone=m["backbone"],
            pretrained=m.get("pretrained", True),
            decoder_width=m.get("decoder_width", 64),
            tasks=list(m.get("tasks", ["depth", "seg"])),
        )
    )


def build_loss(cfg: dict) -> DistillLoss:
    lc = cfg["loss"]
    distill = cfg["train"].get("distill", True)
    return DistillLoss(
        w_depth=lc["w_depth"],
        w_grad=lc["w_grad"],
        w_anchor=lc.get("w_anchor", 0.1),
        w_ce=lc["w_ce"],
        w_kl=lc["w_kl"] if distill else 0.0,
        temperature=lc["temperature"],
        uncertainty=lc.get("uncertainty", False),
        tasks=tuple(cfg["model"].get("tasks", ["depth", "seg"])),
    )


def _param_groups(
    model: torch.nn.Module, loss: torch.nn.Module, lr: float, backbone_mult: float, wd: float
) -> list[dict]:
    backbone, rest = [], []
    for name, p in model.named_parameters():
        if p.requires_grad:
            (backbone if name.startswith("backbone.") else rest).append(p)
    groups = [{"params": backbone, "lr": lr * backbone_mult}, {"params": rest, "lr": lr}]
    extra = [p for p in loss.parameters() if p.requires_grad]
    if extra:
        groups.append({"params": extra, "lr": lr, "weight_decay": 0.0})
    return [g for g in groups if g["params"]]


def _batch_to(batch: dict, device: torch.device) -> dict:
    return {
        k: (v.to(device, non_blocking=True) if isinstance(v, torch.Tensor) else v) for k, v in batch.items()
    }


def train(
    cfg: dict,
    model: torch.nn.Module | None = None,
    epochs: int | None = None,
    stage: str = "student",
    out_dir: str | Path | None = None,
    lr_scale: float = 1.0,
    step_hook=None,
    save: bool = True,
) -> tuple[torch.nn.Module, Path | None, dict]:
    """Train (or fine-tune) and return (model, checkpoint path, final eval metrics)."""
    seed_everything(cfg.get("seed", 0))
    tr = cfg["train"]
    device = get_device(cfg.get("device", "auto"))
    out_dir = Path(out_dir or Path(cfg.get("runs_dir", "runs")) / stage)
    out_dir.mkdir(parents=True, exist_ok=True)

    model = (model or build_model(cfg)).to(device)
    criterion = build_loss(cfg).to(device)
    ds = build_train_set(cfg)
    loader = DataLoader(
        ds,
        batch_size=tr["batch_size"],
        shuffle=True,
        num_workers=tr.get("num_workers", 0),
        collate_fn=collate,
        drop_last=len(ds) > tr["batch_size"],
        pin_memory=device.type == "cuda",
        persistent_workers=tr.get("num_workers", 0) > 0,
    )
    epochs = epochs if epochs is not None else tr["epochs"]
    lr = tr["lr"] * lr_scale
    opt = torch.optim.AdamW(
        _param_groups(model, criterion, lr, tr.get("backbone_lr_mult", 1.0), tr["weight_decay"]),
        lr=lr,
        weight_decay=tr["weight_decay"],
    )
    total_steps = max(1, epochs * len(loader))
    warmup = int(tr.get("warmup_epochs", 0) * len(loader))

    def lr_lambda(step: int) -> float:
        if step < warmup:
            return (step + 1) / max(1, warmup)
        progress = (step - warmup) / max(1, total_steps - warmup)
        return 0.5 * (1 + math.cos(math.pi * min(1.0, progress)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    use_amp = bool(tr.get("amp")) and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    tracker = Tracker(cfg, stage)
    log.info(
        "stage=%s params=%.2fM train_samples=%d epochs=%d device=%s",
        stage,
        count_params(model) / 1e6,
        len(ds),
        epochs,
        device,
    )

    step, metrics = 0, {}
    history = []
    for epoch in range(epochs):
        model.train()
        t0 = time.time()
        for batch in loader:
            batch = _batch_to(batch, device)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                out = model(batch["image"])
            out = {k: (v.float() if isinstance(v, torch.Tensor) else v) for k, v in out.items()}
            loss, logs = criterion(out, batch)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            if tr.get("grad_clip"):
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), tr["grad_clip"])
            scaler.step(opt)
            scaler.update()
            sched.step()
            if step_hook is not None:
                step_hook(model, step)
            if step % tr.get("log_every", 50) == 0:
                log.info(
                    "[%s] epoch %d step %d loss %.4f %s",
                    stage,
                    epoch,
                    step,
                    logs["total"],
                    {k: round(v, 4) for k, v in logs.items() if k != "total"},
                )
                tracker.log({"train": logs, "lr": sched.get_last_lr()[-1]}, step)
            history.append({"step": step, **logs})
            step += 1
        log.info("[%s] epoch %d done in %.1fs", stage, epoch, time.time() - t0)
        if (epoch + 1) % tr.get("eval_every", 1) == 0 or epoch == epochs - 1:
            results = evaluate_predictor(torch_predictor(model, device), cfg, limit=tr.get("limit_eval"))
            metrics = {"results": results, "summary": summarize(results), "epoch": epoch}
            tracker.log({"eval": metrics["summary"]}, step)
            log.info("[%s] eval %s", stage, {k: round(v, 4) for k, v in metrics["summary"].items()})
            model.to(device)
    tracker.finish()
    ckpt = None
    if save:  # QAT passes save=False: fake-quant hooks are not picklable
        ckpt = save_checkpoint(
            out_dir / f"{stage}.pt",
            model,
            cfg,
            stage,
            metrics,
            params=count_params(model),
            loss_history=history[-200:],
        )
    model.to(device)
    return model, ckpt, metrics
