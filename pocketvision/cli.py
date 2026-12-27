"""`pv` command line. Every command takes a config and optional key=value overrides:

pv train configs/default.yaml train.epochs=5 model.backbone=mobileone_s1
pv pipeline configs/default.yaml                 # distill -> prune -> quantize -> export -> report
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

from pocketvision.config import dump, load_config
from pocketvision.utils import setup_logging

log = logging.getLogger("pv")


def _print(obj) -> None:
    print(json.dumps(obj, indent=2, default=str))


def _cfg(args) -> dict:
    cfg = load_config(args.config, args.overrides)
    Path(cfg.get("runs_dir", "runs")).mkdir(parents=True, exist_ok=True)
    (Path(cfg.get("runs_dir", "runs")) / "last_config.yaml").write_text(dump(cfg), encoding="utf-8")
    return cfg


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="pv", description="PocketVision pipeline")
    sub = p.add_subparsers(dest="cmd", required=True)

    def add(name: str, help: str, config: bool = True) -> argparse.ArgumentParser:
        sp = sub.add_parser(name, help=help)
        if config:
            sp.add_argument("config")
            sp.add_argument("overrides", nargs="*", help="key.sub=value")
        return sp

    sp = add("prepare-nyu", "NYU Depth V2 labeled .mat -> canonical layout", config=False)
    sp.add_argument("mat")
    sp.add_argument("--splits", help="official splits.mat")
    sp.add_argument("--out", default="datasets")
    sp = add("prepare-ade20k", "ADEChallengeData2016 -> canonical layout (indoor scenes)", config=False)
    sp.add_argument("root")
    sp.add_argument("--out", default="datasets")
    sp.add_argument("--all-scenes", action="store_true")
    sp = add("prepare-own", "own phone videos -> train / heldout / calib frames", config=False)
    sp.add_argument("videos", nargs="+")
    sp.add_argument("--out", default="datasets")
    sp.add_argument("--every", type=int, default=10)

    sp = add("cache-teachers", "stage 0: run teachers once and cache pseudo-labels")
    sp.add_argument("--metric", action="store_true", help="also cache metric-indoor depth")
    sp.add_argument("--limit", type=int)
    add("verify-teachers", "teacher sanity check on 20 cached images")
    add("eval-teachers", "score the teachers on the eval sets (baseline row)")
    sp = add("backbones", "stage 1: export untrained candidates and time them")
    sp.add_argument("--candidates", nargs="*")
    sp.add_argument("--device", action="store_true", help="also time on a USB-connected Android phone")
    sp = add("train", "stage 2: distill the two-headed student")
    sp.add_argument("--baseline", action="store_true", help="no distillation (ground truth only)")
    sp = add("prune", "stage 3: structured pruning + fine-tune")
    sp.add_argument("--ckpt", required=True)
    sp = add("quantize", "stage 4: sensitivity, INT8 simulation, optional QAT")
    sp.add_argument("--ckpt", required=True)
    sp = add("export", "stage 5: ONNX / LiteRT / Core ML + parity")
    sp.add_argument("--ckpt", required=True)
    sp.add_argument("--tag")
    sp = add("pack-calib", "save calibration images to an .npz (CI exports Core ML from it)")
    sp.add_argument("--out", required=True)
    sp.add_argument("--count", type=int, default=128)
    sp = add("evaluate", "evaluate a checkpoint or exported model")
    sp.add_argument("--ckpt")
    sp.add_argument("--onnx")
    sp.add_argument("--tflite")
    sp = add("bench-device", "time a .tflite on the connected phone (LiteRT benchmark_model)")
    sp.add_argument("tflite")
    sp.add_argument("--stage", required=True, help="stage name to attach the timing to")
    sp.add_argument("--delegate", default="gpu", choices=["gpu", "nnapi", "cpu"])
    sp = add("sweep-report", "markdown table from iOS compute-sweep JSON files", config=False)
    sp.add_argument("sweeps", nargs="+")
    sp = add("device-csv", "summarise app benchmark-mode CSVs (median of runs)", config=False)
    sp.add_argument("csvs", nargs="+")
    sp.add_argument("--baseline", help="previous summary json for the 10%% p95 regression gate")
    sp.add_argument("--chart", help="write the frame-time-over-run chart here")
    sp = add("push-eval", "stage eval images at model size and adb push them to the app")
    sp.add_argument("--set", dest="set_key", default="nyu")
    sp.add_argument("--limit", type=int)
    sp.add_argument("--no-push", action="store_true")
    sp = add("device-eval", "score outputs exported by the app's on-device eval")
    sp.add_argument("outputs")
    sp.add_argument("--set", dest="set_key", default="nyu")
    sp = add("golden", "golden-image regression")
    sp.add_argument("--ckpt", required=True)
    sp.add_argument("--dir", default="golden")
    sp.add_argument("--update", action="store_true")
    add("report", "write stage table + charts from runs/stages.json")
    sp = add("pipeline", "distill -> prune -> quantize -> export -> report")
    sp.add_argument(
        "--from",
        dest="from_stage",
        default="distill",
        choices=["distill", "prune", "quantize", "export", "report"],
    )

    args = p.parse_args(argv)
    setup_logging()

    if args.cmd == "prepare-nyu":
        from pocketvision.data.prepare import prepare_nyu

        _print(prepare_nyu(args.mat, args.out, args.splits))
    elif args.cmd == "prepare-ade20k":
        from pocketvision.data.prepare import prepare_ade20k

        _print(prepare_ade20k(args.root, args.out, indoor_only=not args.all_scenes))
    elif args.cmd == "prepare-own":
        from pocketvision.data.prepare import extract_video_frames

        _print(extract_video_frames(args.videos, args.out, every_n=args.every))
    elif args.cmd == "cache-teachers":
        from pocketvision.teachers.cache import cache_teachers

        _print(cache_teachers(_cfg(args), metric=args.metric, limit=args.limit))
    elif args.cmd == "verify-teachers":
        from pocketvision.teachers.cache import verify_cache

        r = verify_cache(_cfg(args))
        _print(r)
        return 0 if r["ok"] else 1
    elif args.cmd == "eval-teachers":
        from pocketvision.bench.evaluate import evaluate_predictor, summarize
        from pocketvision.pipeline import record
        from pocketvision.teachers.cache import build_teachers
        from pocketvision.teachers.models import teacher_predictor

        cfg = _cfg(args)
        depth, seg, _ = build_teachers(cfg)
        res = evaluate_predictor(
            teacher_predictor(depth, seg), cfg, limit=cfg["train"].get("limit_eval"), batch_size=1
        )
        record(cfg, "teachers", None, summarize(res), None, None, note="Depth Anything V2-L + SegFormer-B5")
        _print(res)
    elif args.cmd == "backbones":
        from pocketvision.pipeline import stage_backbones

        _print(stage_backbones(_cfg(args), args.candidates, args.device))
    elif args.cmd == "train":
        from pocketvision.pipeline import stage_distill

        print(stage_distill(_cfg(args), baseline=args.baseline))
    elif args.cmd == "prune":
        from pocketvision.pipeline import stage_prune

        print(stage_prune(_cfg(args), args.ckpt))
    elif args.cmd == "quantize":
        from pocketvision.pipeline import stage_quantize

        print(stage_quantize(_cfg(args), args.ckpt))
    elif args.cmd == "export":
        from pocketvision.pipeline import stage_export

        _print(stage_export(_cfg(args), args.ckpt, args.tag))
    elif args.cmd == "pack-calib":
        from pocketvision.pipeline import pack_calibration

        print(pack_calibration(_cfg(args), args.out, args.count))
    elif args.cmd == "evaluate":
        from pocketvision.bench.evaluate import evaluate_predictor, torch_predictor
        from pocketvision.utils import get_device, load_checkpoint

        cfg = _cfg(args)
        if args.ckpt:
            pred = torch_predictor(load_checkpoint(args.ckpt)["model"], get_device(cfg.get("device", "auto")))
        elif args.onnx:
            from pocketvision.export.onnx_export import onnx_predictor

            pred = onnx_predictor(args.onnx)
        elif args.tflite:
            from pocketvision.export.litert import tflite_predictor

            pred = tflite_predictor(args.tflite)
        else:
            p.error("give --ckpt, --onnx or --tflite")
        _print(evaluate_predictor(pred, cfg, limit=cfg["train"].get("limit_eval")))
    elif args.cmd == "bench-device":
        from pocketvision.bench.latency import android_benchmark
        from pocketvision.pipeline import runs

        cfg = _cfg(args)
        r = android_benchmark(args.tflite, args.delegate)
        out = runs(cfg) / "device" / f"{args.stage}.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(r, indent=2), encoding="utf-8")
        _print(r)
    elif args.cmd == "sweep-report":
        from pocketvision.bench.device import sweep_table

        print(sweep_table(args.sweeps))
    elif args.cmd == "device-csv":
        from pocketvision.bench.device import median_of_runs, read_device_csv, regression_check

        s = median_of_runs(args.csvs)
        if args.chart:
            from pocketvision.bench.report import thermal_chart

            cols = read_device_csv(s["file"])
            thermal_chart(s, list(cols["frame_ms"]), list(cols["t_ms"]), args.chart)
        if args.baseline:
            s["regression"] = regression_check(s, json.loads(Path(args.baseline).read_text(encoding="utf-8")))
        _print(s)
        if args.baseline and not s["regression"]["passed"]:
            return 1
    elif args.cmd == "push-eval":
        from pocketvision.bench.device_eval import push, stage_eval_images
        from pocketvision.pipeline import runs

        cfg = _cfg(args)
        staged = runs(cfg) / "device_eval" / f"staged_{args.set_key}"
        ids = stage_eval_images(cfg, args.set_key, staged, args.limit)
        if not args.no_push:
            push(staged)
        print(f"staged {len(ids)} images in {staged}")
    elif args.cmd == "device-eval":
        from pocketvision.bench.device_eval import score_device_outputs

        _print(score_device_outputs(_cfg(args), args.set_key, args.outputs))
    elif args.cmd == "golden":
        from pocketvision.bench.evaluate import torch_predictor
        from pocketvision.bench.golden import check_golden, update_golden
        from pocketvision.utils import get_device, load_checkpoint

        cfg = _cfg(args)
        pred = torch_predictor(load_checkpoint(args.ckpt)["model"], get_device(cfg.get("device", "auto")))
        size = tuple(cfg["data"]["size"])
        if args.update:
            print(f"wrote {update_golden(pred, args.dir, size)} expected outputs")
        else:
            r = check_golden(pred, args.dir, size)
            _print(r)
            return 0 if r["passed"] else 1
    elif args.cmd == "report":
        from pocketvision.bench.report import write_report
        from pocketvision.pipeline import runs, stages_file

        cfg = _cfg(args)
        _print(write_report(stages_file(cfg), runs(cfg) / "report"))
    elif args.cmd == "pipeline":
        from pocketvision.pipeline import run_all

        _print(run_all(_cfg(args), args.from_stage))
    return 0


if __name__ == "__main__":
    sys.exit(main())
