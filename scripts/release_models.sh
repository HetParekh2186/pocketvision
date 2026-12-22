#!/usr/bin/env bash
# Attach the exported stage models + report to a GitHub release (models never go in git).
# The "CD: APK with models" workflow then builds an APK with exactly these models bundled.
#   scripts/release_models.sh v0.1.0 [runs_dir]
set -euo pipefail
TAG="${1:?usage: release_models.sh <tag> [runs_dir]}"
RUNS="${2:-runs}"
shopt -s nullglob
# .mlpackage is a directory: zip each one so it can be a release asset (iOS workflow unzips them).
for pkg in "$RUNS"/export/*.mlpackage; do
  (cd "$(dirname "$pkg")" && zip -qry "$(basename "$pkg").zip" "$(basename "$pkg")")
done
files=("$RUNS"/export/*.mlpackage.zip "$RUNS"/export/*.tflite "$RUNS"/export/models.json "$RUNS"/stages.json "$RUNS"/report/*)
[ ${#files[@]} -gt 0 ] || { echo "nothing to upload under $RUNS"; exit 1; }
gh release view "$TAG" >/dev/null 2>&1 || gh release create "$TAG" --title "PocketVision $TAG" --generate-notes
gh release upload "$TAG" "${files[@]}" --clobber
echo "uploaded ${#files[@]} files to $TAG"
