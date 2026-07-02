#!/usr/bin/env bash
# 01_prep_audio.sh
# Resample every raw .wav to 16 kHz / mono / 16-bit PCM (what MMS-TTS expects).
# Your transcripts stay as-is; we only touch the audio here.
#
# Layout expected:
#   raw/   1_April_Female_clean.wav, 1_April_Female.tsv, 2_April_Female_clean.wav, ...
# Produces:
#   wav16k/  1_April_Female_clean.wav, ...   (16 kHz mono)
#
# Usage:  bash 01_prep_audio.sh

set -euo pipefail
RAW_DIR="${1:-raw}"
OUT_DIR="${2:-wav16k}"
mkdir -p "$OUT_DIR"

shopt -s nullglob
for f in "$RAW_DIR"/*.wav; do
  base=$(basename "$f")
  echo "Resampling $base ..."
  ffmpeg -y -loglevel error -i "$f" -ac 1 -ar 16000 -sample_fmt s16 "$OUT_DIR/$base"
done
echo "Done. 16 kHz mono files are in $OUT_DIR/"
