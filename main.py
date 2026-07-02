import os
import torch
import librosa
from fastapi import FastAPI, UploadFile, File, HTTPException
from transformers import WhisperProcessor, WhisperForConditionalGeneration, GenerationConfig

app = FastAPI(
    title="Garo Native ASR Production API",
    description="High-performance asynchronous Speech-to-Text API for the Garo Language PoC.",
    version="1.0.0"
)

# 1. Load Whisper weights into GPU VRAM on application startup
device = "cuda" if torch.cuda.is_available() else "cpu"
model_dir = "./whisper-small-garo-asr/checkpoint-320"

print(f"Initializing model matrices on hardware target: {device}")
processor = WhisperProcessor.from_pretrained("openai/whisper-small", language="english", task="transcribe")
model = WhisperForConditionalGeneration.from_pretrained(model_dir).to(device)

# 2. Configure our structural loop-suppression parameters
generation_config = GenerationConfig.from_pretrained("openai/whisper-small")
generation_config.no_repeat_ngram_size = 4
generation_config.num_beams = 3
generation_config.max_length = 225

@app.post("/api/v1/transcribe", tags=["Transcription"])
async def transcribe_audio(file: UploadFile = File(...)):
    """
    Accepts an audio file via multipart form data, normalizes it to 16kHz, 
    and returns a loop-suppressed Garo Latin script transcription string.
    """
    # Create a unique temporary path for the incoming audio stream
    temp_path = f"temp_incoming_{file.filename}"
    
    try:
        # Asynchronously stream the uploaded binary content to disk
        content = await file.read()
        with open(temp_path, "wb") as buffer:
            buffer.write(content)
            
        # Load and normalize the audio wave to Whisper's native 16kHz Mono specification
        audio_array, sampling_rate = librosa.load(temp_path, sr=16000)
        input_features = processor(audio_array, sampling_rate=sampling_rate, return_tensors="pt").input_features.to(device)
        
        # Execute non-blocking deep learning inference on Tensor Cores
        with torch.no_grad():
            predicted_ids = model.generate(
                input_features, 
                generation_config=generation_config,
                forced_decoder_ids=processor.get_decoder_prompt_ids(language="english", task="transcribe")
            )
            
        garo_output = processor.batch_decode(predicted_ids, skip_special_tokens=True)[0]
        
        return {
            "status": "success",
            "language": "Garo (Latin Script)",
            "filename": file.filename,
            "transcription": garo_output.strip()
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Inference Engine Error: {str(e)}")
        
    finally:
        # Context guard to guarantee temporary local files are always destroyed
        if os.path.exists(temp_path):
            os.remove(temp_path)
