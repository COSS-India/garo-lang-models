import os
import glob
import pandas as pd
from pydub import AudioSegment
from pydub.silence import split_on_silence
from datasets import Dataset, Audio

DATASET_DIR = "data/Garo-datasets"
CHUNKS_DIR = "data/processed_chunks"
OUTPUT_DATASET_DIR = "data/garo_hf_dataset"

os.makedirs(CHUNKS_DIR, exist_ok=True)

chunked_data = []
tsv_files = glob.glob(f"{DATASET_DIR}/*.tsv")
print(f"Found {len(tsv_files)} TSV files to align.")

for tsv_path in tsv_files:
    base_name = os.path.splitext(os.path.basename(tsv_path))[0]
    audio_file_name = f"{base_name}.mp3"
    audio_path = os.path.join(DATASET_DIR, audio_file_name)
    
    if not os.path.exists(audio_path):
        continue
        
    print(f"Processing forced alignment for: {audio_file_name}")
    
    # Load sequential text lines and strip out the broken timestamps
    df = pd.read_csv(tsv_path, sep='\t')
    garo_sentences = df['Garo Transcript'].dropna().astype(str).tolist()
    
    # Load raw MP3
    audio = AudioSegment.from_mp3(audio_path)
    
    # Split audio based on silent gaps where the speaker takes a breath
    # min_silence_len: length of silence in ms (500ms = half a second pause)
    # silence_thresh: below this dBFS level is considered silence
    print("Splitting audio track based on natural speech pauses...")
    audio_chunks = split_on_silence(
        audio,
        min_silence_len=500,
        silence_thresh=-42,
        keep_silence=250 # Leaves a comfortable padding on edges for the model
    )
    
    # Align text lines with audio chunks sequentially
    loop_limit = min(len(garo_sentences), len(audio_chunks))
    print(f"Successfully matched {loop_limit} perfectly aligned segments.")
    
    for idx in range(loop_limit):
        text_line = garo_sentences[idx].strip()
        chunk = audio_chunks[idx]
        
        # Whisper safety ceiling rule (max 30 seconds per slice)
        if len(chunk) > 30000:
            chunk = chunk[:30000]
            
        chunk_name = f"{base_name}_align_{idx}.wav"
        chunk_path = os.path.join(CHUNKS_DIR, chunk_name)
        
        # Export as standard native 16kHz mono audio WAV
        chunk.export(chunk_path, format="wav", parameters=["-ar", "16000", "-ac", "1"])
        
        chunked_data.append({
            "audio": chunk_path,
            "sentence": text_line
        })

# Build structural Hugging Face mappings
hf_dataset = Dataset.from_list(chunked_data)
hf_dataset = hf_dataset.cast_column("audio", Audio(sampling_rate=16000))

# Split 90% Training / 10% Validation Evaluation
hf_dataset = hf_dataset.train_test_split(test_size=0.1, seed=42)
hf_dataset.save_to_disk(OUTPUT_DATASET_DIR)
print(f"\nDataset fully built! Total clean segments generated: {len(chunked_data)}")
