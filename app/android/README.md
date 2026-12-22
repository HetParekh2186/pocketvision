# PocketVision Android app

Kotlin + CameraX + LiteRT + OpenGL ES 3. Min SDK 29 (Android 10), target 35.

## Build and run

```bash
cd app/android
./gradlew assembleDebug                         # bundles ../../runs/export/*.tflite if present
./gradlew assembleDebug -PmodelsTag=v0.1.0 -PmodelsRepo=HetParekh2186/pocketvision   # models from a release
./gradlew testDebugUnitTest                     # obstacle / floor-edge / stats logic (JVM)
adb install -r -g app/build/outputs/apk/debug/app-debug.apk
```

You can also add models without rebuilding:
`adb push final_int8.tflite /sdcard/Android/data/dev.pocketvision/files/models/`. The app expects the
default export (`export.seg_output=argmax`): NHWC float input in [0, 255] and two 1-channel outputs
(disparity, class ids). INT8 outputs that are quantised get dequantised automatically.

## Using it

* **Depth / Classes / Floor** toggle, **Blend** slider, **model picker** (switches live, so the demo video
  can show FP32 vs INT8).
* Centre readout: nearest obstacle. Relative models show NEAR / MEDIUM / FAR until you stand 1 m from a
  wall and tap **Calibrate 1 m**. Metric models (name contains `metric`) show metres directly.
* Warning pill: *Stairs ahead*, *Floor ends ahead*, *No walkable floor*.
* Stats (top left): fps, model and frame p50/p95, preprocessing time, active compute unit. Also logged
  every 2 s to `adb logcat -s PocketVisionStats`.
* **Long-press the stats** for benchmark tools: 1000-frame benchmark, 10-minute sustained run,
  on-device eval export, and switching compute unit (GPU, then NNAPI, then CPU).

## Benchmark mode (scriptable)

```bash
adb push bench.mp4 /sdcard/Android/data/dev.pocketvision/files/bench/bench.mp4     # your fixed 60 s video
adb shell am start -n dev.pocketvision/.ui.MainActivity --ei benchmark 1050 --es model final_int8
adb logcat -s PocketVisionBench          # wait for DONE <path>
adb pull /sdcard/Android/data/dev.pocketvision/files/bench/ runs/device_csv/
pv device-csv runs/device_csv/bench/final_int8_*.csv --chart runs/report/frame_time.png
```

On-device accuracy: `pv push-eval configs/default.yaml --set nyu`, then
`adb shell am start -n dev.pocketvision/.ui.MainActivity --ez eval_export true`, then
`adb pull .../files/eval_out/<model>` and run `pv device-eval configs/default.yaml <dir> --set nyu`.

## Layout

| Package | What |
|---|---|
| `core/` | pure Kotlin, unit-tested: class table, obstacle math, floor-edge logic, rolling stats, CSV |
| `ml/` | LiteRT wrapper with delegate fallback, allocation-free preprocessor |
| `render/` | GLES 3 overlay renderer (colormap, palette, floor tint, blending in the shader) |
| `bench/` | benchmark runner, device state (thermal, memory, battery), eval exporter |
| `ui/` | `MainActivity` |
