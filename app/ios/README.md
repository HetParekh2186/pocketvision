# PocketVision iOS app

SwiftUI + AVFoundation + Core ML (through Vision) + Metal. iOS 17+, iPhone with an A14 chip or newer
recommended (Neural Engine). No Mac needed: GitHub Actions builds it on a macOS runner.

## Install on your iPhone from Windows (free Apple ID)

1. Download the IPA: the **pocketvision-ios-unsigned-ipa** artifact of the latest
   [iOS workflow run](https://github.com/HetParekh2186/pocketvision/actions/workflows/ios.yml), or the
   `PocketVision-vX.Y.Z-unsigned.ipa` asset of a release (that one has the trained models bundled).
2. Install [iTunes for Windows (the non-Store build)](https://www.apple.com/itunes/download/win64) so Windows
   can talk to the phone, and [Sideloadly](https://sideloadly.io/).
3. Plug in the iPhone, open Sideloadly, drop the `.ipa` in, enter your Apple ID, Start. Sideloadly signs it
   with a free development certificate.
4. On the phone: Settings > Privacy & Security > **Developer Mode** on (restart), then Settings > General >
   VPN & Device Management > trust your Apple ID.
5. Free-account installs expire after **7 days**: re-run Sideloadly (it can auto-refresh over Wi-Fi).

CI builds the app with demo models: the real student architecture, but with synthetic weights, so
the overlays are meaningless while the **timings are representative**. Release IPAs bundle the trained
models.

## Using it

* **Depth / Classes / Floor** overlay, **Blend**, **Model** picker (FP16 vs INT8 live), **Compute** picker:
  `ALL`, `ANE+CPU`, `GPU+CPU`, `CPU`. Comparing `ANE+CPU` with `GPU+CPU` shows what the Neural Engine buys.
* The stats pill shows fps, model and frame p50/p95, the compute choice, and the **MLComputePlan op
  breakdown** (share of ops Core ML plans on the Neural Engine, GPU and CPU). That is the spec's
  "compute-unit share", with no Xcode needed.
* Centre: nearest obstacle (NEAR / MEDIUM / FAR, or metres after **Calibrate 1 m** at one metre from a wall).
* Warning pill: stairs ahead, floor ends, no walkable floor. The floor check scans the bottom-centre
  of the frame, so hold the phone in portrait and tilt it down slightly, as if scanning the path ahead.
  Release models take a 448x256 portrait input (~9:16) so they see the whole camera frame; a square
  model would only see the middle 56% and miss the floor near your feet.
* **Long-press the stats** for benchmark mode and on-device eval export.

## Files (Files app > On My iPhone > PocketVision)

| Put / find | What |
|---|---|
| `bench.mp4` (you put) | the fixed 60 s benchmark video |
| `bench/*.csv` (app writes) | per-frame benchmark CSV, same columns as Android; run `pv device-csv` on it |
| `models/*.mlpackage` (you put, optional) | extra models without reinstalling |
| `eval/*.png` (you put) | images from `pv push-eval configs/default.yaml --set nyu --no-push` (staged under `runs/device_eval/`) |
| `eval_out/<model>/` (app writes) | outputs for `pv device-eval` |

Move files between the phone and PC with iCloud Drive, or with iTunes File Sharing on Windows.

## Benchmark protocol on iPhone

Charge above 80%, unplug, airplane mode, brightness at 50%, close other apps, let the phone cool. Then
long-press the stats and pick "Benchmark: 1000 frames", three times per model and compute choice. Then:

```bash
pv device-csv bench/final_int8_ALL_*.csv --chart runs/report/frame_time_iphone.png
```

`thermal_status` is iOS `ProcessInfo.thermalState` (0 nominal, 1 fair, 2 serious, 3 critical).
Vision does the crop and scale inside the model call, so `preprocess_ms` is 0 and `model_ms` includes it.

## Layout

| Path | What |
|---|---|
| `PocketVisionCore/` | Swift package: obstacle math, floor edge, stats, CSV (`swift test`) |
| `PocketVision/PerceptionModel.swift` | Core ML via Vision, fp16/fp32 strided output decoding, compute plan |
| `PocketVision/OverlayRenderer.swift`, `Shaders.metal` | Metal overlay |
| `PocketVision/CameraController.swift` | AVCaptureSession, late frames dropped |
| `PocketVision/BenchmarkRunner.swift` | benchmark mode + eval export |
| `project.yml` | XcodeGen spec (`brew install xcodegen && xcodegen generate` on a Mac) |
