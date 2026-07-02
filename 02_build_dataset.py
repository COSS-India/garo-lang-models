#!/usr/bin/env python3
"""
02_build_dataset.py
-------------------
For each (wav16k/<name>.wav, raw/<name>.tsv) pair:
  1. Read ONLY the Garo Transcript column (ignore the bogus timestamps + English).
  2. Normalize the text lightly.
  3. Forced-align the Garo text to the audio with the MMS forced aligner.
  4. Cut the audio into 3-14 s clips on sentence / pause boundaries.
  5. Save clips to clips/ and collect (clip_path, text) rows.
Finally: build a HuggingFace audio dataset, split train/eval, and push it
(private) to the Hub so the finetuning script can load it.

Run inside the DATA-PREP venv (see README, step 2). Needs a GPU for speed.

Usage:
  python 02_build_dataset.py \
      --wav_dir wav16k --tsv_dir raw \
      --out_clips clips \
      --hub_id <your-hf-username>/garo-news-female

If you do not want to use the Hub, pass --save_local dataset_garo instead of
--hub_id and read the note at the bottom of the README.
"""
import argparse, csv, os, re, glob, math, json
import torch, torchaudio
from ctc_forced_aligner import (
    load_audio, load_alignment_model, generate_emissions,
    preprocess_text, get_alignments, get_spans, postprocess_results,
)

LANG = "grt"          # ISO-639-3 for Garo
SR = 16000
MIN_DUR = 2.0         # seconds  (drop / merge clips shorter than this)
MAX_DUR = 14.0        # seconds  (force a cut before exceeding this)
GAP_SPLIT = 0.45      # a silence gap (s) >= this is a good place to cut
PUNCT_END = tuple(".?!:")


def normalize_garo(text: str) -> str:
    """Light, reversible-enough cleanup. Garo here has NO digits, so we don't
    expand numbers. We just collapse whitespace and tidy quotes/spacing.
    We deliberately keep the original orthography (hyphens, apostrophes)."""
    text = text.replace("\u2019", "'").replace("\u2018", "'")
    text = text.replace("\u201c", '"').replace("\u201d", '"')
    text = re.sub(r"\s+", " ", text).strip()
    return text


def read_garo_text(tsv_path: str) -> str:
    rows = []
    with open(tsv_path, encoding="utf-8") as f:
        r = csv.DictReader(f, delimiter="\t")
        for row in r:
            g = (row.get("Garo Transcript") or "").strip()
            if g:
                rows.append(g)
    return normalize_garo(" ".join(rows))


def align_words(model, tokenizer, wav_path: str, text: str):
    """Return list of {'text','start','end'} for each ORIGINAL word."""
    waveform = load_audio(wav_path, model.dtype, model.device)
    emissions, stride = generate_emissions(model, waveform, batch_size=8)
    tokens_starred, text_starred = preprocess_text(
        text, romanize=True, language=LANG,
    )
    segments, scores, blank = get_alignments(emissions, tokens_starred, tokenizer)
    spans = get_spans(tokens_starred, segments, blank)
    ts = postprocess_results(text_starred, spans, stride, scores)  # romanized words + times

    # The aligner returns romanized words 1:1 with original words (whitespace split).
    orig_words = text.split()
    aligned = [w for w in ts if w.get("text", "").strip() and w["text"] != "<star>"]
    if len(aligned) != len(orig_words):
        print(f"  ! word-count mismatch ({len(aligned)} aligned vs "
              f"{len(orig_words)} original) in {os.path.basename(wav_path)} "
              f"- will trust alignment order, mapping by index.")
    n = min(len(aligned), len(orig_words))
    out = []
    for i in range(n):
        out.append({"text": orig_words[i],
                    "start": float(aligned[i]["start"]),
                    "end": float(aligned[i]["end"])})
    return out


def group_into_clips(words):
    """Greedy: accumulate words; cut after a word that ends a sentence OR is
    followed by a real pause, and always cut before exceeding MAX_DUR."""
    clips, cur = [], []
    for i, w in enumerate(words):
        cur.append(w)
        seg_start = cur[0]["start"]
        seg_end = w["end"]
        dur = seg_end - seg_start
        nxt_gap = (words[i + 1]["start"] - w["end"]) if i + 1 < len(words) else 99
        ends_sentence = w["text"].rstrip().endswith(PUNCT_END)
        good_boundary = ends_sentence or nxt_gap >= GAP_SPLIT
        if (dur >= MAX_DUR) or (dur >= MIN_DUR and good_boundary):
            clips.append(cur); cur = []
    if cur:
        clips.append(cur)

    # merge any sub-MIN_DUR clip into the previous one
    merged = []
    for c in clips:
        d = c[-1]["end"] - c[0]["start"]
        if merged and d < MIN_DUR:
            merged[-1].extend(c)
        else:
            merged.append(c)
    return merged


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wav_dir", default="wav16k")
    ap.add_argument("--tsv_dir", default="raw")
    ap.add_argument("--out_clips", default="clips")
    ap.add_argument("--hub_id", default=None, help="e.g. user/garo-news-female")
    ap.add_argument("--save_local", default=None, help="dir to save_to_disk instead of hub")
    ap.add_argument("--eval_frac", type=float, default=0.04)
    args = ap.parse_args()

    os.makedirs(args.out_clips, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Loading MMS forced-alignment model on", device)
    model, tokenizer = load_alignment_model(
        device, dtype=torch.float16 if device == "cuda" else torch.float32)

    rows = []  # {"path":..., "text":...}
    pad = 0.04  # 40 ms padding around each clip
    for wav_path in sorted(glob.glob(os.path.join(args.wav_dir, "*.wav"))):
        name = os.path.splitext(os.path.basename(wav_path))[0]
        # tsv name may differ (e.g. *_clean.wav vs *.tsv) -> match on prefix
        tsv_candidates = glob.glob(os.path.join(args.tsv_dir, name.replace("_clean", "") + "*.tsv")) \
            or glob.glob(os.path.join(args.tsv_dir, name + "*.tsv"))
        if not tsv_candidates:
            print(f"!! no TSV for {name}, skipping"); continue
        tsv_path = tsv_candidates[0]
        print(f"\n=== {name} ===  (tsv: {os.path.basename(tsv_path)})")

        text = read_garo_text(tsv_path)
        words = align_words(model, tokenizer, wav_path, text)
        if not words:
            print("  no aligned words, skipping"); continue
        clips = group_into_clips(words)
        print(f"  -> {len(clips)} clips")

        wav, sr = torchaudio.load(wav_path)
        assert sr == SR, f"{wav_path} is {sr} Hz, expected {SR}. Run 01_prep_audio.sh."
        total = wav.shape[1] / sr
        for k, c in enumerate(clips):
            s = max(0.0, c[0]["start"] - pad)
            e = min(total, c[-1]["end"] + pad)
            i0, i1 = int(s * sr), int(e * sr)
            seg = wav[:, i0:i1]
            ctext = normalize_garo(" ".join(w["text"] for w in c))
            out_path = os.path.join(args.out_clips, f"{name}_{k:04d}.wav")
            torchaudio.save(out_path, seg, sr)
            rows.append({"path": os.path.abspath(out_path), "text": ctext})

    print(f"\nTotal clips: {len(rows)}")
    durs = []
    for r in rows:
        import soundfile as sf; durs.append(sf.info(r["path"]).duration)
    print(f"Total audio: {sum(durs)/60:.1f} min | mean clip {sum(durs)/len(durs):.1f}s "
          f"| min {min(durs):.1f}s | max {max(durs):.1f}s")

    # ---- build HF dataset ----
    from datasets import Dataset, Audio
    ds = Dataset.from_dict(
        {"audio": [r["path"] for r in rows], "text": [r["text"] for r in rows]}
    ).cast_column("audio", Audio(sampling_rate=SR))
    ds = ds.train_test_split(test_size=args.eval_frac, seed=42)

    if args.hub_id:
        print("Pushing to hub:", args.hub_id)
        ds.push_to_hub(args.hub_id, private=True)
        print("Done. Use dataset_name =", args.hub_id, "in the training config.")
    elif args.save_local:
        ds.save_to_disk(args.save_local)
        print("Saved to disk at", args.save_local,
              "(see README note about load_from_disk).")
    else:
        print("No --hub_id / --save_local given; nothing exported.")


if __name__ == "__main__":
    main()
