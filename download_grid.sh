#!/usr/bin/env bash
# Downloads the GRID corpus (videos + word alignments) into data/grid.
# GRID: Cooke et al., "An audio-visual corpus for speech perception and automatic speech
# recognition", JASA 2006. Hosted by the University of Sheffield - check the corpus page
# for current URLs and terms of use before downloading:
#   https://spandh.dcs.shef.ac.uk/gridcorpus/
# Speaker s21 does not exist in the corpus.
# Tip: set SPEAKERS="1 2 3 4" to test the pipeline on a small subset first.
set -euo pipefail

BASE="https://spandh.dcs.shef.ac.uk/gridcorpus"
OUT="data/grid"
SPEAKERS="${SPEAKERS:-$(seq 1 34 | grep -vx 21)}"
mkdir -p "$OUT/alignments" "$OUT/_tmp"

for i in $SPEAKERS; do
  echo "== speaker s$i =="
  curl -fL "$BASE/s$i/video/s$i.mpg_vcd.zip" -o "$OUT/_tmp/s$i.zip"
  unzip -q -o "$OUT/_tmp/s$i.zip" -d "$OUT"
  curl -fL "$BASE/s$i/align/s$i.tar" -o "$OUT/_tmp/s$i.tar"
  mkdir -p "$OUT/alignments/s$i"
  tar -xf "$OUT/_tmp/s$i.tar" -C "$OUT/alignments/s$i"
  # flatten if the archive contains a nested folder
  find "$OUT/alignments/s$i" -mindepth 2 -name '*.align' -exec mv -t "$OUT/alignments/s$i" {} + || true
done
rm -rf "$OUT/_tmp"
echo "Done. Next: python preprocess.py --grid-root $OUT --out data/cache"
