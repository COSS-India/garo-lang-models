#!/usr/bin/env python3
"""
03_inference.py  -- test your finetuned Garo voice.

Run inside the TRAINING venv.

Usage:
  python 03_inference.py \
      --model ./runs/mms-grt-female-news \
      --text "Khoborangko poraitenggipa BG Sangma." \
      --out sample.wav
"""
import argparse, scipy.io.wavfile
import torch
from transformers import VitsModel, AutoTokenizer

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True, help="path to finetuned model dir")
ap.add_argument("--text", required=True)
ap.add_argument("--out", default="sample.wav")
args = ap.parse_args()

device = "cuda" if torch.cuda.is_available() else "cpu"
model = VitsModel.from_pretrained(args.model).to(device)
tok = AutoTokenizer.from_pretrained(args.model)

# NOTE: if your base checkpoint required uroman (the training script will have
# told you), you must romanize args.text the same way before tokenizing.
inputs = tok(args.text, return_tensors="pt").to(device)
with torch.no_grad():
    wav = model(**inputs).waveform

scipy.io.wavfile.write(
    args.out, rate=model.config.sampling_rate,
    data=wav.squeeze().cpu().float().numpy())
print("wrote", args.out)
