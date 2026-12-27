# PocketVision

[![CI](https://github.com/HetParekh2186/pocketvision/actions/workflows/ci.yml/badge.svg)](https://github.com/HetParekh2186/pocketvision/actions/workflows/ci.yml)

One small neural network that runs on a phone at 30+ fps and outputs, for every camera frame,
a **depth map** and a **12-class semantic segmentation map** (floor, wall, ceiling, door, window,
table, chair, sofa, bed, person, stairs, other). The Android demo app uses both to show live
distance to the nearest obstacle and a walkable-floor overlay.

The point is the gap between a research model and a shipped one: distill Depth Anything V2 and
SegFormer-B5 into a ~50x smaller two-headed student, prune and quantize it, export it to the
phone's accelerator, and measure what every step cost and gained, on a real device.

> **Status:** trained on NYU Depth V2 + ADE20K and running on an iPhone 17 Pro: about 7 ms per
> frame with 99% of ops on the Neural Engine, 30 fps live, 0.122 AbsRel on NYU and 55.0 mIoU on
> ADE20K. Results, the INT8 analysis and limits are in [docs/WRITEUP.md](docs/WRITEUP.md). The
> trained models and the iOS app are on the [v0.1.0 release](../../releases/tag/v0.1.0).

## How it works

```mermaid
flowchart LR
  subgraph offline["Offline, on a GPU"]
    D[Datasets<br/>NYU, ADE20K, own videos] --> T[Teachers once<br/>DA-V2 + SegFormer, cached]
    T --> S[Distill student<br/>shared backbone, 2 heads]
    S --> P[Prune channels<br/>+ fine-tune]
    P --> Q[INT8<br/>PTQ / QAT, FP16 fallback]
    Q --> E[Export + parity<br/>LiteRT / ONNX / Core ML]
  end
  subgraph phone["On the phone, every frame"]
    C[CameraX frame] --> R[Resize] --> M[Model on GPU / NPU] --> G[Shader overlay] --> V[Display + stats]
  end
  E -- one .tflite file --> M
```

| Stage | Command | Output |
|---|---|---|
| 0 Cache teachers | `pv cache-teachers configs/default.yaml` | `cache/teachers/**.npz` |
| 1 Pick backbone by latency | `pv backbones configs/default.yaml --device` | `runs/backbones/backbones.json` |
| 2 Distill | `pv train configs/default.yaml` (`--baseline` = no distillation) | `runs/student/student.pt` |
| 3 Prune | `pv prune configs/default.yaml --ckpt runs/student/student.pt` | `runs/prune/pruned.pt` |
| 4 Quantize | `pv quantize configs/default.yaml --ckpt runs/prune/pruned.pt` | sensitivity + INT8 sim |
| 5 Export + parity | `pv export configs/default.yaml --ckpt runs/quant/quant_ready.pt` | `runs/export/*.tflite` |
| 6 On device | app benchmark mode, `pv device-csv`, `pv bench-device` | CSVs, timings |
| All of 2-5 | `pv pipeline configs/default.yaml` | `runs/stages.json`, `runs/report/` |

Every stage appends a record to `runs/stages.json`: size, parameters, p50/p95 latency **and where
it was measured** (phone vs desktop proxy), accuracy on all three eval sets, and the config
fingerprint. `pv report` turns it into the stage table and the accuracy-vs-latency chart.

## Quick start

```bash
python -m venv .venv && . .venv/bin/activate         # Windows: .venv\Scripts\activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124   # or /whl/cpu
pip install -e ".[all]"

pytest -m "not slow"                                   # ~5 s
pv pipeline configs/ci.yaml runs_dir=runs-smoke        # whole pipeline on synthetic data, ~1 min CPU
```

Real run (see [docs/DATA.md](docs/DATA.md) for downloads):

```bash
pv prepare-nyu nyu_depth_v2_labeled.mat --splits splits.mat
pv prepare-ade20k ADEChallengeData2016
pv prepare-own my_videos/*.mp4                        # train / 300 held-out / 500 calibration frames
pv cache-teachers configs/default.yaml && pv verify-teachers configs/default.yaml
pv eval-teachers configs/default.yaml data.size=[480,640]
pv pipeline configs/default.yaml
```

LiteRT export uses `ai-edge-torch`, which runs on Linux and macOS. On Windows, run `pv export` in WSL
(`pip install -e ".[litert]"`) or let CI do it. ONNX export and ONNX Runtime INT8 work everywhere.

## Apps

**iPhone** (`app/ios`): SwiftUI, Core ML through Vision (GPU crop and scale), and a Metal overlay. The
Neural Engine op share is reported live via `MLComputePlan`. No Mac needed: CI builds an unsigned IPA
and you install it from Windows with Sideloadly. See [app/ios/README.md](app/ios/README.md).

**Android** (`app/android`): Kotlin, CameraX, LiteRT (GPU, then NNAPI, then CPU fallback), and a GLES 3 shader overlay.
It shows depth, segmentation or walkable-floor overlays with a blend slider, the nearest-obstacle
distance, a floor-ends or stairs warning, a stats overlay (fps, model and frame p50/p95, compute
unit) and a live model switcher. Long-press the stats for benchmark mode (fixed video to per-frame CSV)
and on-device eval export. See [app/android/README.md](app/android/README.md).

## Repo layout

| Path | What |
|---|---|
| `pocketvision/data/` | 12-class label mapping, canonical dataset layout, paired augmentations, prepare commands |
| `pocketvision/teachers/` | Depth Anything V2 + SegFormer wrappers, pseudo-label cache, sanity check |
| `pocketvision/models/` | two-headed student (timm backbone + FPN decoders), deploy wrapper |
| `pocketvision/train/` | SSI + gradient-matching depth loss, CE + top-k KL seg loss, trainer |
| `pocketvision/compress/` | structured pruning, INT8 simulation, layer sensitivity, QAT |
| `pocketvision/export/` | ONNX (+ORT INT8), LiteRT, Core ML exporters, parity checks |
| `pocketvision/bench/` | metrics, evaluation, on-device latency/CSV parsing, golden images, report charts |
| `app/ios/` | iPhone app (Swift, Core ML, Metal) + `PocketVisionCore` Swift package |
| `app/android/` | Android app (Kotlin, LiteRT, GLES) |
| `tests/` | pytest suite (CI); app logic tests live in `app/android/app/src/test` |
| `configs/` | `default.yaml` (real run), `ci.yaml` (synthetic, CPU) |
| `docs/` | data, benchmark protocol, plan, write-up template |

## CI/CD

* **CI** (every push / PR): ruff; unit + export-parity tests on Ubuntu (3.11, 3.12) and Windows;
  the overfit test and an end-to-end pipeline run on CPU with report artifacts; LiteRT export
  parity with litert-torch; Android JUnit, lint and debug APK.
* **iOS** (every push, macOS runner): Core ML fp32/fp16/int8 parity, `swift test`, unsigned IPA artifact.
* **Release** (tag `v*`): full test suite, wheel and sdist, release APK and IPA, GitHub release.
* **CD with models**: `scripts/release_models.sh vX.Y.Z` attaches the stage models to the release;
  a workflow rebuilds the APK and IPA with exactly those models bundled and attaches them.

## License

Code: MIT. Model weights inherit the licences of the teachers and datasets used to train them
(see [docs/DATA.md](docs/DATA.md)); check them before publishing weights.
