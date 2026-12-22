# Data

All sources are converted once into one canonical layout (see `pocketvision/data/datasets.py`):

    datasets/<name>/<split>/rgb/<id>.jpg     depth/<id>.png (uint16 mm)     seg/<id>.png (12-class, 255 = ignore)

| Dataset | Get it | Prepare | Used for |
|---|---|---|---|
| NYU Depth V2 (labeled, 1449 frames) | `nyu_depth_v2_labeled.mat` and `splits.mat` from the [NYU page](https://cs.nyu.edu/~fergus/datasets/nyu_depth_v2.html) | `pv prepare-nyu nyu_depth_v2_labeled.mat --splits splits.mat` | main depth + seg eval (654 test), training (795) |
| ADE20K SceneParsing | `ADEChallengeData2016.zip` from [MIT](http://sceneparsing.csail.mit.edu/) | `pv prepare-ade20k ADEChallengeData2016` | seg training + eval (indoor scenes only) |
| SUN RGB-D | [Princeton](https://rgbd.cs.princeton.edu/) | convert to the canonical layout (prep script is future work) | extra training data, cross-dataset check |
| Own phone videos | record the rooms you will demo in | `pv prepare-own videos/*.mp4` | pseudo-labelled training, 300 held-out frames, 500 calibration frames |

**Label mapping.** ADE20K's 150 classes map by index (`ADE20K_LUT`), NYU's 894 free-text names
by rule (`nyu_name_to_class`). Both are unit-tested. Stairs only come from ADE20K (NYU has none).

**Held-out own frames.** Assigned per video segment (blocks of 30 sampled frames) so near-
duplicate neighbours never leak into training. Never train on them. Hand-check a sample of the
teacher labels on them and note glass, mirrors and dark corners in the write-up.

**Without `splits.mat`** `prepare-nyu` falls back to a deterministic split and says so in
`datasets/nyu/MANIFEST.json`. Use the official split for any reported number.

## Licences (check before publishing weights)

* NYU Depth V2: research use; cite Silberman et al., ECCV 2012.
* ADE20K: see the MIT CSAIL terms (images come from LabelMe/SUN with their own terms).
* SUN RGB-D: research use; cite Song et al., CVPR 2015.
* Depth Anything V2: the **Small** model is Apache-2.0; **Base/Large/Giant are CC-BY-NC-4.0**,
  so a student distilled from Large is safest treated as non-commercial.
* SegFormer (NVIDIA): NVIDIA Source Code License, non-commercial.

Record the exact versions and splits you used in `datasets/*/MANIFEST.json` (written automatically).
