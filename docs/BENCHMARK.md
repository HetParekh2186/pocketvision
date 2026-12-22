# Benchmark protocol

Every number in the write-up comes from this fixed protocol, so stages are comparable and anyone
can rerun them.

## Accuracy

* **Depth** (NYU Depth V2 test, Eigen crop): AbsRel, RMSE, δ1. The student predicts relative
  disparity, so each image is aligned to ground truth with a least-squares scale and shift in
  disparity space before AbsRel and δ1 are computed in metres (clipped to 10 m). Say so in the write-up.
* **Segmentation** (ADE20K indoor val; NYU test): mIoU over the 12 classes, per-class IoU (floor
  and stairs matter most), boundary F-score.
* **Own held-out frames**: scored against teacher pseudo-labels and reported as "vs teacher".
* Exported models are scored through the same code (`pv evaluate --tflite ...`), and on the phone
  with `pv push-eval` / app eval export / `pv device-eval`.

## Efficiency

| Metric | How |
|---|---|
| Model latency p50/p95 | `pv bench-device <model>.tflite --stage <name>` (LiteRT benchmark_model, 1000 runs after 50 warm-up), or app benchmark mode `model_ms` |
| End-to-end frame time p50/p95 | app benchmark mode `frame_ms`: frame in to overlay submitted. The live stats overlay measures camera frame to GL draw |
| fps | live: stats overlay / `PocketVisionStats` logcat. Benchmark mode: `pipeline_fps` = 1000 / mean frame time (its wall-clock `fps` also counts video decode) |
| Sustained fps, thermal | 10-minute benchmark run; `pv device-csv run*.csv --chart frame_time.png` |
| Size | file size of the exported model |
| Peak memory | `peak_mem_overall_mb` from benchmark_model, heap columns in the CSV, Android Studio profiler |
| Compute-unit share | iOS: `MLComputePlan` op breakdown in the stats pill + timing with each compute choice. Android: `compute_unit` column; GPU delegate logs list ops that fell back to CPU |

Desktop ONNX Runtime timings are labelled `desktop-onnxruntime-cpu (proxy)` and never reported as
phone latency.

## Procedure

1. Same phone, charged above 80%, unplugged, airplane mode, brightness fixed at 50%, no other apps.
2. Cool to room temperature between runs.
3. Benchmark mode plays the same 60-second recorded video every time
   (`adb push bench.mp4 /sdcard/Android/data/dev.pocketvision/files/bench/bench.mp4`).
4. The first 50 frames are discarded as warm-up.
5. Three runs per configuration, scripted so the phone is not touched between runs:
   `adb shell am start -n dev.pocketvision/.ui.MainActivity --ei benchmark 1050 --es model final_int8`
   (wait for `PocketVisionBench: DONE` in logcat), then pull the CSVs.
   `pv device-csv a.csv b.csv c.csv` reports the median run plus
   p50 and p95 within it.
6. Accuracy on NYU Depth V2 test, the ADE20K indoor val subset, and the own held-out frames.

Regression gate per release build: `pv device-csv new*.csv --baseline last_release.json` exits
non-zero if p95 frame time rose more than 10%.
