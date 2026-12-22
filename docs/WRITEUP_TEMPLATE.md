# PocketVision: write-up template

Fill in only with numbers the benchmark protocol produced (`runs/stages.json`, `runs/report/`).

1. **Result in one sentence.** "A [X] MB two-headed network runs depth + segmentation at [X] fps
   (p95 [X] ms) on [phone], at [X]% of teacher mIoU and AbsRel [X] on NYU Depth V2."
2. **Why on-device.** Latency, privacy, no network.
3. **Teachers, student, backbone choice.** Include `runs/backbones/backbones.json` phone timings.
4. **One section per stage.** What changed, accuracy, latency (paste `runs/report/stages.md`).
5. **The two charts.** `runs/report/accuracy_vs_latency.png` and the 10-minute frame-time chart.
6. **Failure cases and limits.** Dark scenes, motion blur, covered lens, mirrors, glass, a person
   filling the frame; the worst outputs from the golden set.
7. **What I'd do next.**

## Resume bullets (fill in from the protocol only)

* Distilled Depth Anything V2 and SegFormer into a [X]M-parameter two-headed student for
  real-time depth and segmentation on [phone], reaching [X] fps at [X]% of teacher mIoU.
* Cut on-device latency from [X] ms to [X] ms with structured pruning and INT8 quantization,
  holding accuracy loss to [X] mIoU and [X] AbsRel.
* Built an export and benchmark pipeline (LiteRT / ONNX / Core ML) with parity tests against
  PyTorch and a fixed on-device protocol; shipped a Kotlin app with live obstacle distance.
