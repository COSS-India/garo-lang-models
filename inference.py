import torch
import librosa
from transformers import WhisperProcessor, WhisperForConditionalGeneration, GenerationConfig

device = "cuda" if torch.cuda.is_available() else "cpu"

# Path to your best checkpoint folder
model_dir = "./whisper-small-garo-asr/checkpoint-320"

processor = WhisperProcessor.from_pretrained("openai/whisper-small", language="english", task="transcribe")
model = WhisperForConditionalGeneration.from_pretrained(model_dir).to(device)

# Set up a generation configuration that explicitly prevents text looping
generation_config = GenerationConfig.from_pretrained("openai/whisper-small")
generation_config.no_repeat_ngram_size = 4   # Slam the brakes if it repeats a 4-word phrase
generation_config.num_beams = 3              # Reliable beam search beam width
generation_config.max_length = 225

# The target file you are testing
audio_filepath = "data/processed_chunks/1_March_Female_align_3.wav"
audio_array, sampling_rate = librosa.load(audio_filepath, sr=16000)

input_features = processor(audio_array, sampling_rate=sampling_rate, return_tensors="pt").input_features.to(device)

print("Decoding audio safely with anti-loop suppression...")
with torch.no_grad():
    predicted_ids = model.generate(
        input_features, 
        generation_config=generation_config,
        forced_decoder_ids=processor.get_decoder_prompt_ids(language="english", task="transcribe")
    )

garo_output = processor.batch_decode(predicted_ids, skip_special_tokens=True)[0]

print("\n================== FIXED GARO LATIN TRANSCRIPTION ==================")
print(garo_output)
print("=======================================================================\n")
