import os
import uuid
import torch
from fastapi import FastAPI, UploadFile, File, HTTPException
from transformers import pipeline

app = FastAPI(title="Garo Whisper Medium ASR API - Permanent Local")

device = "cuda" if torch.cuda.is_available() else "cpu"
torch_dtype = torch.float16 if torch.cuda.is_available() else torch.float32

# Point to your local folder
LOCAL_MODEL_PATH = "./garo_model_local"

print(f"--- Loading permanent local model from {LOCAL_MODEL_PATH} on {device.upper()} ---")

try:
    # Initialize pipeline entirely locally
    asr_pipeline = pipeline(
        "automatic-speech-recognition",
        model=LOCAL_MODEL_PATH,
        device=device,
        torch_dtype=torch_dtype
    )
    print("--- Local Model loaded successfully and ready! ---")
except Exception as e:
    print(f"Error loading local model: {e}")
    asr_pipeline = None

@app.post("/transcribe")
async def transcribe_audio(file: UploadFile = File(...)):
    if not asr_pipeline:
        raise HTTPException(status_code=500, detail="Model pipeline is not initialized.")

    temp_filename = f"temp_{uuid.uuid4()}.wav"

    try:
        with open(temp_filename, "wb") as buffer:
            buffer.write(await file.read())

        result = asr_pipeline(temp_filename)
        return {"transcription": result["text"]}

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Inference failed: {str(e)}")

    finally:
        if os.path.exists(temp_filename):
            os.remove(temp_filename)
