# Plan and status

Eight weeks at roughly 15-20 hours a week. Done = in the repo and covered by tests or CI.

| Week | Goal | Code | Needs you |
|---|---|---|---|
| 1 | Setup and baselines | ✅ repo, configs, CI, loaders, 12-class mapping, teacher eval command | download NYU + ADE20K, run `pv eval-teachers` |
| 2 | Latency first | ✅ bare apps (iOS + Android), `pv backbones` (untrained candidates to phone), teacher caching | phone over USB, LiteRT `benchmark_model` binary, run caching on GPU |
| 3 | First student | ✅ distillation training, FP32 export + parity, app runs any exported model | train (GPU), re-set accuracy targets |
| 4 | Make it good | ✅ loss options (uncertainty weighting, feature adapter), golden-image tooling, benchmark mode | tune; pick 30 golden hard cases |
| 5 | Pruning | ✅ iterative channel pruning with budget and latency stop | run on phone each round |
| 6 | INT8 | ✅ PTQ, QAT, layer sensitivity, FP16 fallback, ORT and LiteRT INT8 | hit 30 fps |
| 7 | Product polish | ✅ obstacle distance, walkable floor, model switcher, stats overlay | 30-minute stability run; GPU preprocessing if needed |
| 8 | Ship it | ✅ report charts, release + CD workflows | full protocol, write-up numbers, demo video |

## Decision checkpoints

* **End of week 2:** no backbone under ~15 ms on the phone? Drop to 224x224 (`data.size=[224,224]`)
  or ship depth only (`model.tasks=[depth]`) before training anything.
* **End of week 3:** live app not working? Stop adding features and fix the export path.
* **End of week 6:** INT8 far off budget? Ship FP16 (`*_fp16.tflite`) and write up why INT8 failed.

## Known gaps / next steps

* Preprocessing (crop + resize) runs on the CPU in the app (~1 ms at 256x256, allocation-free).
  Moving it to a GPU shader is a stage-6 tuning step.
* LiteRT INT8 mixed precision: litert-torch's PT2E quantizer cannot keep chosen layers in float
  yet, so sensitive layers stay INT8 in `*_int8.tflite` (logged). The ONNX INT8 export honours the
  list. Next step: an `ai-edge-quantizer` recipe with per-op regex scopes.
* The SUN RGB-D prep script is not written yet.
* iOS: installed by sideloading with a free Apple ID (re-sign every 7 days). TestFlight would need the
  $99/yr Apple Developer Program. Xcode Instruments is not available without a Mac, so thermal and memory
  numbers come from the app's own CSV (`thermalState`, physical footprint).
* Metric depth: `pv cache-teachers --metric` caches the metric-indoor teacher, but the student is
  trained on relative depth only. Until a metric head exists, the app uses one-tap calibration or
  near/medium/far bands.
