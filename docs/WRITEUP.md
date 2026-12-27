# PocketVision: depth and segmentation in one 10 MB network on an iPhone

**Result.** A single 2.5M-parameter network predicts a depth map and a 12-class segmentation map
for every camera frame on an iPhone 17 Pro. The model runs in about 7 ms with 99% of its 264 ops
on the Neural Engine, and the app holds the camera's 30 fps. Its accuracy is 0.122 AbsRel depth
on NYU Depth V2 and 55.0 mIoU on ADE20K indoor scenes. It was distilled from Depth Anything V2
Large and SegFormer-B5, about 420M parameters between them, so it is roughly 165x smaller.

Every number below comes from the protocol in [BENCHMARK.md](BENCHMARK.md). Each one says what
it was measured on. Desktop timings are labelled as a proxy and never reported as phone latency.

## 1. Why on device

The app is meant for walking guidance: how far away the nearest obstacle is, and whether the floor
ahead continues. A server round trip adds latency and needs a network, and it means streaming
someone's home to a server. Running on device avoids all three. The cost is a hard limit: the
whole budget is one camera frame, 33 ms, and preprocessing, the overlay and the UI have to fit in
it too.

## 2. Teachers and student

| | Depth teacher | Segmentation teacher | Student |
|---|---|---|---|
| Model | Depth Anything V2 Large | SegFormer-B5 (ADE20K) | MobileNetV3-Large + two FPN heads |
| Parameters | ~335M | ~85M | 3.17M (2.54M after pruning) |
| Output | relative disparity | 150 ADE classes, mapped to 12 | both, from one shared backbone |

The teachers run once over the training set, and their outputs are cached
(`pv cache-teachers`). The training set is the 795 NYU Depth V2 train images and 6,304 indoor
ADE20K images. Training never runs a teacher, so a 6 GB laptop RTX 3060 can train the student at
batch size 8.

**Depth loss.** Teacher disparity has no fixed scale, so the loss compares shapes rather than raw
values. It normalizes the prediction and the target independently (median and mean absolute
deviation). On top of that comes a gradient-matching term for sharp edges and a weak L1 anchor.
An early version normalized the prediction with the target's statistics, which let the network
shrink its output range and still score well. The independent normalization removes that
shortcut.

**Segmentation loss.** Cross-entropy on ground-truth labels where the dataset has them, plus KL
divergence to the teacher's top-k class probabilities, softened at temperature 2 and mapped to
the 12 classes.

## 3. Results by stage

Accuracy on NYU Depth V2 test (Eigen crop, scale and shift aligned in disparity) and ADE20K
indoor val. Latency in this table is the desktop ONNX Runtime CPU proxy. Phone latency is in
section 4.

| Stage | Size (MB) | Params (M) | GMACs | NYU AbsRel ↓ | NYU δ1 ↑ | NYU mIoU ↑ | ADE20K mIoU ↑ |
|---|---|---|---|---|---|---|---|
| Student (distilled) | 12.7 | 3.17 | – | 0.116 | 0.859 | 50.6 | 57.5 |
| Pruned, round 1 (kept) | 10.2 | 2.54 | 0.34 | 0.122 | 0.847 | 48.0 | 55.0 |
| Pruned, round 2 (rejected) | 8.2 | 2.04 | 0.30 | 0.129 | 0.830 | 45.8 | 53.1 |
| Export: ONNX FP32 | 10.2 | 2.54 | 0.34 | 0.122 | 0.847 | 47.7 | 54.6 |
| Export: ONNX INT8 | 3.1 | 2.54 | 0.34 | 0.130 | 0.829 | 40.5 | 48.5 |
| **Export: Core ML FP16, 448x256 (shipped)** | ~5 | 2.54 | ~0.60 | parity ✓ | | | |

![Accuracy vs latency per stage](../runs/report/accuracy_vs_latency.png)

### Pruning

Structured channel pruning uses torch-pruning, with Taylor importance computed from the
distillation loss gradients on four training batches. Each round removes 10% of channels in
multiples of 8 (better for the accelerator), skips the two heads and any layer narrower than 64
channels, and fine-tunes for 5 epochs. A round is kept only if accuracy stays within budget.
Round 1 cut 20% of parameters for 2.5 ADE mIoU. Round 2 broke the budget and was rolled back.

Taylor importance was chosen by measurement. Right after a round and before fine-tuning,
magnitude pruning left 8 mIoU on both NYU and ADE20K, while Taylor left 24 and 30. Weight
magnitude doesn't say which channels the loss depends on.

### INT8: where the accuracy went

Static INT8 at first dropped ADE mIoU from 54.6 to 42.7. Quantizing one part of the network at
a time, with the rest left in float (150 images), located the loss:

| Quantized to INT8 | NYU mIoU | ADE mIoU |
|---|---|---|
| nothing (FP32) | 40.5 | 57.5 |
| decoder heads only | 40.5 | 57.4 |
| backbone depthwise convs only | 34.6 | 52.1 |
| backbone pointwise convs only | 32.3 | 46.6 |
| weights INT8, activations 16-bit | 40.0 | 57.3 |
| weights 16-bit, activations INT8 | 32.1 | 48.9 |

The weights quantize almost for free. The loss comes from the backbone's **activations**.
MobileNetV3's hard-swish layers have long-tailed activations, and a min/max INT8 range wastes
most of its 256 levels on rare outliers. Entropy calibration gave the same numbers as min/max.
Calibrating to the 99.99th percentile recovered 6 to 8 mIoU and cut AbsRel from 0.140 to 0.130,
but the result still fails parity. The real fix is quantization-aware training (section 7).

On Core ML, INT8 is weight-only (per-channel INT8 weights, FP16 compute). It still failed the
parity gate at 98.2% segmentation agreement and 7.8% p99 depth error, so the app does not ship it.
The shipped model is FP16.

### Parity gate

Every exported file goes through the same evaluation code as PyTorch and is compared with it on
100 images. It passes if at least 99% of segmentation pixels agree and the worst image's 99th
percentile depth error is at most 2% of the depth range. Exports that compute in FP16 get 5%.
Core ML FP16 measures 3.5%, the same model in PyTorch FP16 on CUDA measures 0.84%, and the
broken INT8 builds measured 64% to 81%. CI bundles only models that pass. An early app build, from before this
rule, shipped an INT8 model that labelled almost everything as wall. The gate now rejects it.

## 4. On the phone

iPhone 17 Pro (A19 Pro), iOS 26, Core ML FP16, input 448x256 (portrait).

**Live, from the app's stats overlay** (camera running, rolling window, one reading each):

| Compute units | Ops placed (ANE / GPU / CPU) | Model p50 (ms) | p95 | Frame p50 (ms) | fps |
|---|---|---|---|---|---|
| ALL | 99% / 0 / 0 | 7.1–7.3 | 7.5–8.3 | 19.6–21.4 | 30.0 |
| ANE + CPU | 99% / 0 / 0 | 6.5 | 7.3 | 29.2 | 30.0 |
| GPU + CPU | 0 / 100% / 0 | 6.4 | 7.4 | 16.8 | 29.6 |
| CPU only | 0 / 0 / 100% | 7.2 | 11.8 | 17.6 | 30.0 |

"Model" here is the app's full per-frame path: Vision centre-crops and scales the 1280x720
camera frame, runs the model, and the outputs are copied out. "Frame" runs from the camera frame
to the overlay drawn on screen.

**The four compute units come out almost the same.** At 0.6 GMACs the network is small enough
that the A19 Pro's CPU, GPU and Neural Engine all finish it in a few milliseconds. What's left is
fixed per-frame cost: the Vision crop and scale, dispatch, and the output copy. Even CPU-only
holds 30 fps, though its p95 is the worst. The compute sweep below separates the two parts.

**Compute sweep** (app: long-press stats → *Compute sweep*; `pv sweep-report sweep*.json`).
Bare `MLModel.prediction` vs the full Vision path, 50 warm-up and 300 timed calls per unit,
camera off:

*Pending: sweep JSONs from the phone.*

**Sustained run, fixed video** (protocol: 60 s clip, 3 runs per unit, first 50 frames discarded,
median run reported):

*Pending: benchmark CSVs from the phone.*

## 5. The app

SwiftUI, AVFoundation camera at 1280x720 portrait, Core ML through Vision, Metal overlay.

* **Depth view.** Turbo colormap. The centre readout gives the nearest obstacle's distance and
  class. The student predicts relative disparity, so distance is calibrated once: point at
  something 1 m away and tap *Calibrate 1 m*.
* **Classes view.** The 12-class palette.
* **Floor view.** Scans a bottom-centre walking corridor upward and warns when the floor ends
  close ahead, when there is no floor, or when stairs appear (stairs are checked first). The first
  build only looked at the middle 56% of the frame (a square crop of a 9:16 image) and missed the
  floor. Exporting at 448x256 portrait fixed it, at a cost of 4 points of floor IoU on NYU (0.758
  to 0.718). A second fix makes the scan skip the bottom 10% of the frame (the user's feet) and
  tolerate single noisy rows.

## 6. Failure cases and limits

* **Relative depth.** Metres come from a one-tap calibration and drift when the scene's depth
  range changes a lot.
* **Class confusions.** Hands and objects held close come out as *other*, which is correct for
  the 12-class set but uninformative. Glass, mirrors and screens get plausible but wrong depth,
  as they do for the teachers.
* **Training data.** All of it comes from public datasets: 795 NYU images is a small depth set,
  and no frames from this phone's camera were used. A held-out set of own-video frames is
  planned but not built.
* **INT8.** INT8 doesn't pass parity on either runtime yet, so the shipped model is FP16.
* **Android.** The Android app (Kotlin, LiteRT) shares the floor and obstacle logic and passes
  CI, but its release build doesn't yet bundle the trained model.

## 7. What I'd do next

1. **Quantization-aware training** for the backbone activations, so INT8 passes parity on Core
   ML and LiteRT.
2. **Own-camera data.** Fine-tune and evaluate on frames from this phone.
3. **Temporal smoothing** of depth and of the floor warning, which flickers at boundaries.
4. **Trained Android build** with LiteRT export in CI.

## Reproduce

```bash
pv pipeline configs/public.yaml      # cache teachers → distill → prune → quantize → export → report
pv report configs/public.yaml        # stage table + chart
pv sweep-report bench/sweep_*.json   # phone compute sweep table
pv device-csv bench/final_fp16_ALL_*.csv --chart frame_time.png
```
