from __future__ import annotations

import json
import logging
import os
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

log = logging.getLogger("pocketvision")


def setup_logging(level: int = logging.INFO) -> None:
    logging.basicConfig(
        level=level, format="%(asctime)s %(levelname)s %(name)s: %(message)s", datefmt="%H:%M:%S"
    )


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)  # noqa: NPY002 - seeds third-party code that uses the legacy API
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


def get_device(name: str = "auto") -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def save_checkpoint(
    path: str | Path, model: torch.nn.Module, cfg: dict, stage: str, metrics: dict | None = None, **extra: Any
) -> Path:
    """Saves the full module (pruned models change shape, so a bare state_dict is not enough)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model": model.cpu(),
            "cfg": cfg,
            "stage": stage,
            "metrics": metrics or {},
            "time": time.time(),
            **extra,
        },
        path,
    )
    (path.with_suffix(".json")).write_text(
        json.dumps(
            {"stage": stage, "metrics": metrics or {}, **{k: v for k, v in extra.items() if _jsonable(v)}},
            indent=2,
            default=str,
        ),
        encoding="utf-8",
    )
    return path


def load_checkpoint(path: str | Path, map_location: str | torch.device = "cpu") -> dict:
    return torch.load(path, map_location=map_location, weights_only=False)


def _jsonable(v: Any) -> bool:
    try:
        json.dumps(v, default=str)
        return True
    except (TypeError, ValueError):
        return False


def file_size_mb(path: str | Path) -> float:
    p = Path(path)
    if p.is_dir():
        return sum(f.stat().st_size for f in p.rglob("*") if f.is_file()) / 1e6
    return p.stat().st_size / 1e6


class Tracker:
    """Thin wrapper so W&B / MLflow are optional."""

    def __init__(self, cfg: dict, run_name: str):
        t = cfg.get("tracking", {})
        self.backend = t.get("backend", "none")
        self.run = None
        if self.backend == "wandb":
            import wandb

            self.run = wandb.init(project=t.get("project", "pocketvision"), name=run_name, config=cfg)
        elif self.backend == "mlflow":
            import mlflow

            mlflow.set_experiment(t.get("project", "pocketvision"))
            self.run = mlflow.start_run(run_name=run_name)
            mlflow.log_params({k: str(v) for k, v in _flatten(cfg).items()})

    def log(self, metrics: dict, step: int) -> None:
        flat = {k: v for k, v in _flatten(metrics).items() if isinstance(v, int | float)}
        if self.backend == "wandb":
            import wandb

            wandb.log(flat, step=step)
        elif self.backend == "mlflow":
            import mlflow

            mlflow.log_metrics(flat, step=step)

    def finish(self) -> None:
        if self.backend == "wandb":
            import wandb

            wandb.finish()
        elif self.backend == "mlflow":
            import mlflow

            mlflow.end_run()


def _flatten(d: dict, prefix: str = "") -> dict:
    out = {}
    for k, v in d.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            out.update(_flatten(v, key + "/"))
        else:
            out[key] = v
    return out
