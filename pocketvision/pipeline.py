"""Stage functions. Each stage writes a versioned checkpoint/export under runs/<stage>/ and
appends a benchmarked record to runs/stages.json before the next stage starts.

    stage 0  cache_teachers     (pocketvision.teachers.cache)
    stage 1  backbones          export untrained candidates, time them
    stage 2  distill            train the two-headed student
    stage 3  prune              prune + fine-tune rounds
    stage 4  quantize           sensitivity, INT8 simulation, optional QAT
    stage 5  export             ONNX / LiteRT / Core ML + parity
    stage 6  on-device tuning   (resolution sweep via data.size override + app benchmark mode)
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from pocketvision.bench.evaluate import evaluate_predictor, summarize, torch_predictor
from pocketvision.bench.report import append_stage, write_report
from pocketvision.config import fingerprint
from pocketvision.data.datasets import FolderDataset, SyntheticDataset, collate
from pocketvision.data.transforms import EvalTransform, denormalize
from pocketvision.models.student import BACKBONES, Student, StudentConfig, count_params
from pocketvision.utils import file_size_mb, get_device, load_checkpoint, save_checkpoint

log = logging.getLogger(__name__)


def runs(cfg: dict) -> Path:
    return Path(cfg.get("runs_dir", "runs"))


def stages_file(cfg: dict) -> Path:
    return runs(cfg) / "stages.json"


def calibration_batches(cfg: dict, count: int | None = None, batch_size: int = 8) -> list[torch.Tensor]:
    """Normalised calibration images (own-video frames by spec; synthetic in CI)."""
    data = cfg["data"]
    size = tuple(data["size"])
    count = count or data.get("calib", {}).get("count", 500)
    if data.get("calib_npz"):  # packed by `pv pack-calib`: lets CI export without the datasets
        from pocketvision.data.transforms import normalize

        imgs = torch.from_numpy(load_calib_npz(data["calib_npz"]))[:count].float() / 255.0
        return [normalize(b) for b in imgs.split(batch_size)]
    if data.get("synthetic"):
        ds = SyntheticDataset(min(count, 16), size, seed=4242)
    else:
        spec = data["calib"]
        ds = FolderDataset(data["root"], spec["name"], spec["split"], EvalTransform(size), limit=count)
    loader = DataLoader(ds, batch_size=batch_size, collate_fn=collate)
    return [b["image"] for b in loader]


def pack_calibration(cfg: dict, out: str | Path, count: int = 128) -> Path:
    """Save calibration images as uint8 NCHW in an .npz (a release asset for the macOS Core ML export)."""
    import numpy as np

    imgs = torch.cat([(denormalize(b) * 255).round().clamp(0, 255) for b in calibration_batches(cfg, count)])
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, images=imgs.to(torch.uint8).numpy())
    return out


def load_calib_npz(path: str | Path):
    import numpy as np

    with np.load(path) as z:
        return z["images"]


def latency_for(cfg: dict, stage: str, onnx_path: Path | None = None) -> dict | None:
    """Prefer an on-device measurement saved by `pv bench-device`; fall back to the desktop proxy."""
    dev = runs(cfg) / "device" / f"{stage}.json"
    if dev.exists():
        d = json.loads(dev.read_text(encoding="utf-8"))
        p50 = d.get("median_ms") or d.get("p50") or d.get("avg_ms")
        return {"p50": p50, "p95": d.get("p95_ms") or d.get("p95"), "where": d.get("where", "device")}
    if onnx_path is not None and onnx_path.exists():
        from pocketvision.bench.latency import desktop_latency

        lat = desktop_latency(onnx_path, tuple(cfg["data"]["size"]), runs=50, warmup=5)
        return {"p50": lat["p50"], "p95": lat["p95"], "where": lat["where"]}
    return None


def record(cfg: dict, stage: str, model: torch.nn.Module | None, summary: dict, size_mb: float | None,
           latency: dict | None, **extra) -> dict:  # fmt: skip
    rec = {"stage": stage, "size_mb": size_mb, "params_m": count_params(model) / 1e6 if model is not None else None,
           "latency": latency, "config": fingerprint(cfg), **summary, **extra}  # fmt: skip
    append_stage(stages_file(cfg), rec)
    return rec


def _quick_onnx(cfg: dict, model: torch.nn.Module, path: Path) -> Path | None:
    try:
        from pocketvision.export.onnx_export import export_onnx

        e = cfg["export"]
        return export_onnx(
            model, path, tuple(cfg["data"]["size"]), e["seg_output"], e["upsample"], e["opset"]
        )
    except ImportError:
        log.warning("onnx not installed; skipping size/latency proxy")
        return None


# ---------------------------------------------------------------- stage 1
def stage_backbones(cfg: dict, candidates: list[str] | None = None, device_bench: bool = False) -> list[dict]:
    """Export untrained candidates and time them before training anything."""
    candidates = candidates or [
        "mobilenetv3_large_100",
        "mobileone_s1",
        "efficientvit_b1",
        "mobilenetv3_small_100",
    ]
    out_dir = runs(cfg) / "backbones"
    rows = []
    size = tuple(cfg["data"]["size"])
    for name in candidates:
        if name not in BACKBONES:
            log.warning("unknown backbone %s", name)
        model = Student(
            StudentConfig(backbone=name, pretrained=False, decoder_width=cfg["model"]["decoder_width"])
        ).eval()
        row = {"backbone": name, "params_m": count_params(model) / 1e6}
        onnx = _quick_onnx(cfg, model, out_dir / f"{name}.onnx")
        if onnx:
            from pocketvision.bench.latency import desktop_latency

            row["onnx_mb"] = file_size_mb(onnx)
            row["desktop_proxy"] = desktop_latency(onnx, size, runs=50, warmup=5)
        try:
            from pocketvision.export.litert import export_litert

            tfl = export_litert(model, out_dir / f"{name}.tflite", size, "fp32")
            row["tflite"] = str(tfl)
            if device_bench:
                from pocketvision.bench.latency import android_benchmark

                row["device_gpu"] = android_benchmark(tfl, "gpu")
        except RuntimeError as e:
            row["tflite"] = f"skipped: {e}".splitlines()[0]
        rows.append(row)
        log.info("backbone %s: %s", name, {k: v for k, v in row.items() if k != "backbone"})
    (out_dir / "backbones.json").write_text(json.dumps(rows, indent=2, default=str), encoding="utf-8")
    return rows


# ---------------------------------------------------------------- stage 2
def stage_distill(cfg: dict, baseline: bool = False) -> Path:
    from pocketvision.config import apply_overrides
    from pocketvision.train.trainer import train

    stage = "baseline-no-distill" if baseline else "student"
    if baseline:
        cfg = apply_overrides(cfg, ["train.distill=false"])
    model, ckpt, metrics = train(cfg, stage=stage)
    onnx = _quick_onnx(cfg, model, runs(cfg) / stage / f"{stage}.onnx")
    record(cfg, f"{stage}-fp32", model, metrics.get("summary", {}), file_size_mb(onnx) if onnx else None,
           latency_for(cfg, f"{stage}-fp32", onnx), checkpoint=str(ckpt))  # fmt: skip
    return ckpt


def _headline(summary: dict) -> dict:
    """The two numbers pruning budgets against (mIoU in points)."""
    out = {}
    miou = [v for k, v in summary.items() if k.endswith("/miou") and not k.startswith("own")]
    absrel = [v for k, v in summary.items() if k.endswith("/abs_rel") and not k.startswith("own")]
    if miou:
        out["miou"] = sum(miou) / len(miou)
    if absrel:
        out["abs_rel"] = sum(absrel) / len(absrel)
    return out


# ---------------------------------------------------------------- stage 3
def _taylor_loss_fn(cfg: dict, n_batches: int = 4):
    """Distillation loss over a fixed handful of training batches, for Taylor channel importance.

    Runs on CPU in eval mode (BN statistics frozen), like the pruner's own dependency tracing.
    Returns None when there is no training data, which falls back to magnitude importance.
    """
    from torch.utils.data import DataLoader

    from pocketvision.data.datasets import collate
    from pocketvision.train.trainer import build_loss, build_train_set

    try:
        ds = build_train_set(cfg)
    except (RuntimeError, FileNotFoundError, KeyError) as e:
        log.warning("no training data for Taylor importance (%s): using magnitude", e)
        return None
    if len(ds) == 0:
        return None
    gen = torch.Generator().manual_seed(0)
    loader = DataLoader(ds, batch_size=8, shuffle=True, generator=gen, collate_fn=collate, num_workers=0)
    batches = [b for _, b in zip(range(n_batches), loader, strict=False)]
    criterion = build_loss(cfg)

    def loss_fn(model):
        model.cpu()
        total = 0.0
        for b in batches:
            loss, _ = criterion(model(b["image"]), b)
            total = total + loss
        return total / len(batches)

    return loss_fn


def stage_prune(cfg: dict, ckpt_path: str | Path) -> Path:
    from pocketvision.compress.prune import run_pruning
    from pocketvision.train.trainer import train

    ck = load_checkpoint(ckpt_path)
    student = ck["model"]
    device = get_device(cfg.get("device", "auto"))
    baseline = _headline(ck["metrics"].get("summary", {}))
    limit = cfg["train"].get("limit_eval")

    def finetune(m, r):
        m, _, _ = train(cfg, model=m, epochs=cfg["prune"]["finetune_epochs"], stage=f"prune-r{r + 1}-ft",
                        out_dir=runs(cfg) / "prune", lr_scale=cfg["prune"].get("finetune_lr_scale", 0.1))  # fmt: skip
        return m.cpu()

    def evaluate(m):
        return _headline(summarize(evaluate_predictor(torch_predictor(m, device), cfg, limit=limit)))

    def latency(m):
        tmp = runs(cfg) / "prune" / "_latency.onnx"
        p = _quick_onnx(cfg, m.cpu(), tmp)
        lat = latency_for(cfg, "_none_", p)
        return lat["p50"] if lat else None

    records = run_pruning(cfg, student, baseline, finetune, evaluate, latency, loss_fn=_taylor_loss_fn(cfg))
    best = student
    for rec in records:
        m = rec.pop("model")
        stage = f"pruned-r{rec['round']}"
        onnx = _quick_onnx(cfg, m, runs(cfg) / "prune" / f"{stage}.onnx")
        summ = summarize(evaluate_predictor(torch_predictor(m, device), cfg, limit=limit))
        record(cfg, f"{stage}-fp32", m, summ, file_size_mb(onnx) if onnx else None, latency_for(cfg, f"{stage}-fp32", onnx),
               accepted=rec["accepted"], stop_reason=rec["stop_reason"], macs_g=rec["macs"] / 1e9)  # fmt: skip
        if rec["accepted"]:
            best = m
    metrics = {"summary": summarize(evaluate_predictor(torch_predictor(best, device), cfg, limit=limit))}
    out = save_checkpoint(runs(cfg) / "prune" / "pruned.pt", best, cfg, "pruned", metrics,
                          rounds=[{k: v for k, v in r.items()} for r in records])  # fmt: skip
    return out


# ---------------------------------------------------------------- stage 4
def stage_quantize(cfg: dict, ckpt_path: str | Path) -> Path:
    """Sensitivity analysis -> INT8 simulation -> optional QAT. The exported INT8 file comes from stage 5."""
    from pocketvision.compress.quantsim import QuantSim, layer_sensitivity, simulate_int8
    from pocketvision.train.trainer import train

    qc = cfg["quant"]
    ck = load_checkpoint(ckpt_path)
    model = ck["model"]
    device = get_device(cfg.get("device", "auto"))
    limit = cfg["train"].get("limit_eval")
    calib = calibration_batches(cfg)
    rows = layer_sensitivity(model, calib[:8], calib[:2], device=device)
    fp16_layers = list(qc.get("fp16_layers") or []) or [
        r["layer"] for r in rows[: qc.get("sensitivity_top", 3)]
    ]
    out_dir = runs(cfg) / "quant"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "sensitivity.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    log.info("most sensitive layers (kept in float): %s", fp16_layers)

    if qc.get("method") == "qat":
        sim = QuantSim(model.to(device))
        sim.calibrate(calib, device)
        sim.enable(skip=fp16_layers)
        model, _, _ = train(
            cfg,
            model=model,
            epochs=qc.get("qat_epochs", 3),
            stage="qat",
            out_dir=out_dir,
            lr_scale=0.05,
            save=False,
        )
        sim.remove()

    float_summary = summarize(evaluate_predictor(torch_predictor(model, device), cfg, limit=limit))
    sim = simulate_int8(model, calib, skip=fp16_layers, device=device)
    int8_summary = summarize(evaluate_predictor(torch_predictor(model, device), cfg, limit=limit))
    sim.remove()
    sim_all = simulate_int8(model, calib, device=device)
    int8_all_summary = summarize(evaluate_predictor(torch_predictor(model, device), cfg, limit=limit))
    sim_all.remove()
    report = {
        "float": float_summary,
        "int8_sim_mixed": int8_summary,
        "int8_sim_all": int8_all_summary,
        "fp16_layers": fp16_layers,
    }
    (out_dir / "quant_sim.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return save_checkpoint(out_dir / "quant_ready.pt", model, cfg, "quant_ready", {"summary": float_summary},
                           fp16_layers=fp16_layers, int8_sim=int8_summary)  # fmt: skip


# ---------------------------------------------------------------- stage 5
def stage_export(cfg: dict, ckpt_path: str | Path, tag: str | None = None) -> dict:
    from pocketvision.export.parity import FP16_MAX_REL_ERR, MAX_REL_ERR, compare, reference_predictor

    e = cfg["export"]
    ck = load_checkpoint(ckpt_path)
    model = ck["model"].cpu().eval()
    fp16_layers = ck.get("fp16_layers", [])
    size = tuple(cfg["data"]["size"])
    tag = tag or ck["stage"]
    out_dir = runs(cfg) / "export"
    out_dir.mkdir(parents=True, exist_ok=True)
    limit = cfg["train"].get("limit_eval")
    images = calibration_batches(cfg, count=e["parity_images"], batch_size=1)
    ref = reference_predictor(model, e["seg_output"], e["upsample"])
    calib = calibration_batches(cfg)
    raw_calib = [(denormalize(x) * 255).clamp(0, 255) for x in calib]
    results: dict = {}

    def finish(name: str, path: Path, predict, budget_check: bool, imgs=None) -> None:
        # Core ML int8 is weight-only: it computes in FP16 like the fp16 variant
        fp16_math = "fp16" in name or (name.startswith("coreml") and not name.endswith("fp32"))
        tol = FP16_MAX_REL_ERR if fp16_math else MAX_REL_ERR
        parity = compare(ref, predict, imgs or images, max_rel_err=tol)
        # a model exported at another input size cannot take the eval sets' fixed-size images
        summ = summarize(evaluate_predictor(predict, cfg, limit=limit)) if imgs is None else {}
        stage = f"{tag}-{name}"
        results[stage] = {
            "file": str(path),
            "size_mb": file_size_mb(path),
            "parity": parity.to_dict(),
            "eval": summ,
        }
        onnx_for_latency = path if path.suffix == ".onnx" else None
        record(cfg, stage, model, summ, file_size_mb(path), latency_for(cfg, stage, onnx_for_latency),
               parity=parity.to_dict(), file=str(path))  # fmt: skip
        if budget_check and not parity.passed:
            log.error("PARITY FAILED for %s: %s", stage, parity)

    if "onnx" in e["formats"]:
        from pocketvision.export.onnx_export import export_onnx, onnx_predictor, quantize_onnx_int8

        fp32 = export_onnx(
            model, out_dir / f"{tag}_fp32.onnx", size, e["seg_output"], e["upsample"], e["opset"]
        )
        finish("onnx-fp32", fp32, onnx_predictor(fp32), True)
        int8 = quantize_onnx_int8(
            fp32,
            out_dir / f"{tag}_int8.onnx",
            [x.numpy() for b in raw_calib for x in b.split(1)],
            # no float exclusions: the QuantSim-ranked layers did not predict ORT's real error,
            # and excluding them cut NYU mIoU from 29 to 10 (v0.1.0)
        )
        finish("onnx-int8", int8, onnx_predictor(int8), False)
    if "tflite" in e["formats"]:
        try:
            from pocketvision.export.litert import export_litert, tflite_predictor

            for variant in ("fp32", "fp16", "int8"):
                try:
                    p = export_litert(model, out_dir / f"{tag}_{variant}.tflite", size, variant, calib=raw_calib,
                                      fp16_layers=fp16_layers, seg_output=e["seg_output"], upsample=e["upsample"])  # fmt: skip
                except RuntimeError as err:
                    if variant == "fp32":
                        raise
                    log.warning("LiteRT %s skipped: %s", variant, str(err).splitlines()[0])
                    results[f"{tag}-tflite-{variant}"] = f"skipped: {err}"
                    continue
                finish(f"tflite-{variant}", p, tflite_predictor(p), variant == "fp32")
        except RuntimeError as err:
            log.warning("LiteRT export skipped: %s", str(err).splitlines()[0])
            results["tflite"] = f"skipped: {err}"
    if "coreml" in e["formats"]:
        try:
            import platform

            from pocketvision.export.coreml import coreml_predictor, export_coreml

            # The phone camera is 9:16 portrait; a square input would only see the middle 56% of
            # the frame (the floor at the bottom never reaches the model). The network is fully
            # convolutional, so the same weights run at a portrait size. Parity images are resized
            # to it (content distortion is irrelevant: both sides see the same input).
            ml_size = tuple(e.get("coreml_size") or size)
            ml_imgs = ml_calib = None
            if ml_size != size:

                def _rs(x):
                    return torch.nn.functional.interpolate(
                        x, size=ml_size, mode="bilinear", align_corners=False
                    )

                ml_imgs = [_rs(x) for x in images]
                ml_calib = [_rs(x) for x in raw_calib]
            for variant in ("fp16", "int8"):
                p = export_coreml(model, out_dir / f"{tag}_{variant}.mlpackage", ml_size, variant,
                                  calib=ml_calib or raw_calib, seg_output=e["seg_output"], upsample=e["upsample"],
                                  fp16_layers=fp16_layers)  # fmt: skip
                if platform.system() == "Darwin":  # Core ML predictions only run on macOS
                    finish(f"coreml-{variant}", p, coreml_predictor(p), variant == "fp16", ml_imgs)
                else:
                    results[f"{tag}-coreml-{variant}"] = {
                        "file": str(p),
                        "size_mb": file_size_mb(p),
                        "parity": "needs macOS",
                    }
        except (ImportError, RuntimeError) as err:
            log.warning("Core ML export skipped: %s", err)
    (out_dir / f"{tag}_export.json").write_text(json.dumps(results, indent=2, default=str), encoding="utf-8")
    _write_manifest(out_dir, cfg)
    return results


def _write_manifest(out_dir: Path, cfg: dict) -> None:
    """models.json: what the app downloads by release tag (see app/android README)."""
    files = sorted(p.name for p in out_dir.glob("*.tflite")) + sorted(
        p.name for p in out_dir.glob("*.mlpackage")
    )
    manifest = {"input": {"height": cfg["data"]["size"][0], "width": cfg["data"]["size"][1], "layout": "NHWC", "range": [0, 255]},
                "outputs": {"depth": "relative disparity, stride 4" if not cfg["export"]["upsample"] else "relative disparity",
                            "seg": cfg["export"]["seg_output"]},
                "classes": list(__import__("pocketvision.data.labels", fromlist=["CLASSES"]).CLASSES),
                "models": files}  # fmt: skip
    (out_dir / "models.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def run_all(cfg: dict, from_stage: str = "distill") -> dict:
    order = ["distill", "prune", "quantize", "export", "report"]
    start = order.index(from_stage)
    ck = runs(cfg) / "student" / "student.pt"
    if start <= 0:
        ck = stage_distill(cfg)
    if start <= 1:
        ck = stage_prune(cfg, ck)
    else:
        ck = runs(cfg) / "prune" / "pruned.pt"
    if start <= 2:
        ck = stage_quantize(cfg, ck)
    else:
        ck = runs(cfg) / "quant" / "quant_ready.pt"
    if start <= 3:
        stage_export(cfg, ck, tag="final")
    return write_report(stages_file(cfg), runs(cfg) / "report")
