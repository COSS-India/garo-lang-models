# Fine-tuning MMS-Garo TTS on your g5.xlarge — full runbook

Goal: take ~2 h of one female anchor's Garo audio + transcripts and fine-tune the
existing **`facebook/mms-tts-grt`** VITS model into a natural-sounding Garo voice
that speaks any Garo text you give it.

Your box: g5.xlarge = 1× NVIDIA A10G (24 GB), 4 vCPU, ~16 GB RAM, Ubuntu.
VITS is tiny (~83 M params), so 24 GB is plenty.

Why this model: it is the *only* option that already pronounces Garo. You are not
teaching a language from scratch (which needs 10 h+); you are adapting voice and
naturalness, which 2 h does well.

The single thing that decides success: **data prep**. Your TSV timestamps are
wrong (they run to 11:00 on a 7:55 file), so we discard them and re-derive timing
by forced-aligning the Garo *text* to the audio. Everything below is built around
that.

---

## 0. Folder layout

```
~/tts-model-finetuning/
├── raw/                      # put ALL your originals here
│   ├── 1_April_Female_clean.wav
│   ├── 1_April_Female.tsv
│   ├── 2_April_Female_clean.wav
│   ├── 2_April_Female.tsv
│   └── ...
├── 01_prep_audio.sh
├── 02_build_dataset.py
├── 03_inference.py
└── finetuning_config.json
```

Drop the 5 provided files (the 4 scripts + this README) into `~/tts-model-finetuning/`.

---

## 1. System packages

```bash
sudo apt-get update && sudo apt-get install -y ffmpeg git build-essential
# Verify the GPU is visible:
nvidia-smi
```

Use **two separate virtualenvs** — the aligner and the trainer pin conflicting
torch/transformers versions, and mixing them is the #1 cause of breakage.

```bash
python3 -m venv ~/venv-prep      # data prep + alignment
python3 -m venv ~/venv-train     # finetuning
```

---

## 2. Data-prep environment + alignment tool

```bash
source ~/venv-prep/bin/activate
pip install --upgrade pip
pip install torch torchaudio                       # CUDA build for your driver
pip install "datasets>=2.18" soundfile scipy huggingface_hub
pip install git+https://github.com/MahmoudAshraf97/ctc-forced-aligner.git
huggingface-cli login          # paste a token from hf.co/settings/tokens
```

The aligner uses Meta's MMS-300M forced-alignment model (multilingual, uroman-based),
which handles Garo via the ISO code `grt` with `romanize=True`. First run downloads
~1.2 GB.

---

## 3. Resample audio → 16 kHz mono

MMS-TTS is 16 kHz. Your files are 48 kHz stereo.

```bash
bash 01_prep_audio.sh raw wav16k
```

Produces `wav16k/` with 16 kHz mono copies. (Verified on your `1_April` file:
duration preserved exactly, 48000→16000, stereo→mono.)

---

## 4. Align + segment + build the dataset  ← the important step

```bash
source ~/venv-prep/bin/activate
python 02_build_dataset.py \
    --wav_dir wav16k --tsv_dir raw \
    --out_clips clips \
    --hub_id <your-hf-username>/garo-news-female
```

What it does per file:
- reads **only** the `Garo Transcript` column (ignores timestamps + English),
- forced-aligns the Garo words to the audio to get *real* per-word times,
- cuts into 3–14 s clips, preferring sentence ends and natural pauses,
- writes clips to `clips/` and pushes a private HF dataset `{audio, text}`.

It prints a duration report at the end. Sanity targets for ~2 h of data:
roughly 600–900 clips, mean clip 5–9 s, none under ~1.5 s or over ~15 s.

**Inspect before training.** Open 8–10 clips and confirm the audio matches the
text and isn't cut mid-word. If clips are consistently a hair early/late, nudge
`pad` in the script. If many are too long, lower `MAX_DUR`. Garbage clips here =
garbage voice later, so spend 15 minutes on this.

A couple of data facts I confirmed on your file that make this easier: the Garo
column has **no digits** (numbers are already spelled as words, so no number
expansion needed), and the only English bits are sparse abbreviations (PAN, MoU,
CBSE…). You can leave those; the model learns whatever the anchor actually says.

---

## 5. Training environment + the finetune repo

```bash
source ~/venv-train/bin/activate
pip install --upgrade pip
git clone https://github.com/ylacombe/finetune-hf-vits.git
cd finetune-hf-vits
pip install -r requirements.txt
pip install huggingface_hub
huggingface-cli login

# Build the Cython monotonic-alignment-search (REQUIRED; pure-python is unusably slow)
cd monotonic_align
mkdir -p monotonic_align
python setup.py build_ext --inplace
cd ..
```

---

## 6. Convert MMS-Garo into a *trainable* checkpoint

Inference checkpoints have no discriminator; training needs one. Convert it:

```bash
# still inside finetune-hf-vits/, training venv
mkdir -p ../models
python convert_original_discriminator_checkpoint.py \
    --language_code grt \
    --pytorch_dump_folder_path ../models/mms-grt-train
# (omit --push_to_hub to keep it local)
```

You now have a trainable Garo checkpoint at `models/mms-grt-train`.

**uroman:** the training script will tell you if this checkpoint needs uroman
preprocessing. Garo is Latin-script so it usually does not, but set it up anyway
to be safe:

```bash
git clone https://github.com/isi-nlp/uroman.git ~/uroman
export UROMAN=~/uroman      # the training script picks this up automatically
```

---

## 7. Edit the config, then train

Open `finetuning_config.json` and set three things:
- `model_name_or_path` → `../models/mms-grt-train` (or absolute path)
- `dataset_name` → your `…/garo-news-female` hub id from step 4
- `hub_model_id` / `output_dir` → whatever you like

The hyperparameters in it are tuned for ~2 h, single speaker, 24 GB:
batch 16, lr 2e-5, 200 epochs, fp16, VITS loss weights (mel 35, disc 3, kl 1.5).
If you hit CUDA OOM, drop `per_device_train_batch_size` to 8 and set
`gradient_accumulation_steps` to 2.

Run it:

```bash
# from inside finetune-hf-vits/
accelerate launch run_vits_finetuning.py ../finetuning_config.json
# (first run: `accelerate config` once, or just `python run_vits_finetuning.py ...`)
```

On an A10G this is on the order of a few hours. Watch the periodic generated
samples (and wandb if you enable `report_to`). With this little data, **overfitting
is the real risk** — if late samples start sounding worse/buzzier than mid-training
ones, keep an earlier checkpoint. Start by listening around epoch ~60–120 rather
than assuming more is better.

---

## 8. Test the voice

```bash
source ~/venv-train/bin/activate
python 03_inference.py \
    --model ./finetune-hf-vits/runs/mms-grt-female-news \
    --text "Khoborangko poraitenggipa BG Sangma." \
    --out sample.wav
```

If step 6 said the checkpoint needs uroman, romanize the input text the same way
before synthesis (note in the script).

---

## Quick troubleshooting

- **Word-count mismatch warning in step 4** on a file: usually fine (the script
  maps by index). If a file warns badly, its transcript probably doesn't match its
  audio — pull that file and check.
- **OOM in training:** batch 8 + grad-accum 2; keep `fp16: true`.
- **Robotic / buzzy output:** almost always too few/too-noisy clips or training too
  long. Re-check clip quality and try an earlier checkpoint first.
- **Mispronounced English abbreviations:** optional — expand them in the transcripts
  to how the anchor says them, then rebuild the dataset.

## License note
MMS checkpoints are **CC-BY-NC 4.0 (non-commercial)**, and anything you fine-tune
from them inherits that. Fine for research/personal/community use; get proper
licensing advice before any commercial deployment.

## If you skip the Hub (offline dataset)
Run step 4 with `--save_local dataset_garo` instead of `--hub_id`. Then in
`run_vits_finetuning.py`, the `load_dataset(dataset_name)` call needs to become
`datasets.load_from_disk(dataset_name)` (one-line change), and point
`dataset_name` at that folder. The Hub route avoids this edit, which is why it's
the default above.
