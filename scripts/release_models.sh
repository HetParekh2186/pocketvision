#!/usr/bin/env bash
# Attach the exported stage models + report to a GitHub release (models never go in git).
# The "CD: APK with models" workflow then builds an APK with exactly these models bundled.
# It also uploads the final checkpoint and packed calibration images, so the iOS workflow can
# export (and parity-check) Core ML on macOS when this machine cannot (coremltools has no Windows build).
#   scripts/release_models.sh v0.1.0 [runs_dir] [config]
set -euo pipefail
TAG="${1:?usage: release_models.sh <tag> [runs_dir] [config]}"
RUNS="${2:-runs}"
CONFIG="${3:-configs/default.yaml}"
shopt -s nullglob
if [ -f "$RUNS/quant/quant_ready.pt" ]; then
  cp "$RUNS/quant/quant_ready.pt" "$RUNS/export/final.pt"
  pv pack-calib "$CONFIG" "runs_dir=$RUNS" --out "$RUNS/export/calib.npz"
fi
# .mlpackage is a directory: zip each one so it can be a release asset (iOS workflow unzips them).
for pkg in "$RUNS"/export/*.mlpackage; do
  (cd "$(dirname "$pkg")" && zip -qry "$(basename "$pkg").zip" "$(basename "$pkg")")
done
files=("$RUNS"/export/*.mlpackage.zip "$RUNS"/export/*.tflite "$RUNS"/export/*.onnx "$RUNS"/export/final.pt "$RUNS"/export/calib.npz "$RUNS"/export/models.json "$RUNS"/stages.json "$RUNS"/report/*)
[ ${#files[@]} -gt 0 ] || { echo "nothing to upload under $RUNS"; exit 1; }
gh release view "$TAG" >/dev/null 2>&1 || gh release create "$TAG" --title "PocketVision $TAG" --generate-notes
gh release upload "$TAG" "${files[@]}" --clobber
echo "uploaded ${#files[@]} files to $TAG"
