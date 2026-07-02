#!/usr/bin/env python3
"""
garo_tts_api.py -- serve the finetuned Garo TTS model over HTTP.

Run (inside venv-train, on the server):
    pip install fastapi "uvicorn[standard]" scipy
    uvicorn garo_tts_api:app --host 0.0.0.0 --port 8000

Endpoints:
    GET  /                -> tiny browser test page (text box + play)
    GET  /health          -> {"status":"ok", ...}
    POST /tts  {"text":..}-> returns audio/wav
    GET  /tts?text=...    -> returns audio/wav  (easiest for curl / browser)
"""
import io
import threading
import numpy as np
import torch
import scipy.io.wavfile
from fastapi import FastAPI, Query, HTTPException
from fastapi.responses import Response, HTMLResponse
from pydantic import BaseModel
from transformers import VitsModel, AutoTokenizer

MODEL_DIR = "/home/ubuntu/tts-model-finetuning/runs/mms-grt-female-news"
MAX_CHARS = 600  # guard against runaway-long inputs

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"[garo-tts] loading model on {device} from {MODEL_DIR} ...")
model = VitsModel.from_pretrained(MODEL_DIR).to(device)
model.eval()
tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
SR = int(model.config.sampling_rate)
_lock = threading.Lock()  # VITS forward isn't guaranteed thread-safe
print(f"[garo-tts] ready. sampling_rate={SR}")

app = FastAPI(title="Garo TTS", description="Finetuned MMS-Garo voice")


def synth(text: str) -> bytes:
    text = (text or "").strip()
    if not text:
        raise HTTPException(status_code=400, detail="text is empty")
    if len(text) > MAX_CHARS:
        raise HTTPException(status_code=400,
                            detail=f"text too long (>{MAX_CHARS} chars); split it up")
    inputs = tokenizer(text, return_tensors="pt").to(device)
    with _lock, torch.no_grad():
        wav = model(**inputs).waveform.squeeze().cpu().numpy()
    wav = np.clip(wav, -1.0, 1.0)
    pcm = (wav * 32767.0).astype(np.int16)
    buf = io.BytesIO()
    scipy.io.wavfile.write(buf, SR, pcm)
    return buf.getvalue()


class TTSRequest(BaseModel):
    text: str


@app.get("/health")
def health():
    return {"status": "ok", "device": device, "sampling_rate": SR}


@app.post("/tts")
def tts_post(req: TTSRequest):
    audio = synth(req.text)
    return Response(content=audio, media_type="audio/wav",
                    headers={"Content-Disposition": 'attachment; filename="garo.wav"'})


@app.get("/tts")
def tts_get(text: str = Query(..., description="Garo text to speak")):
    audio = synth(text)
    return Response(content=audio, media_type="audio/wav",
                    headers={"Content-Disposition": 'attachment; filename="garo.wav"'})


@app.get("/", response_class=HTMLResponse)
def home():
    return """
<!doctype html><html><head><meta charset="utf-8"><title>Garo TTS</title>
<style>body{font-family:system-ui;max-width:640px;margin:60px auto;padding:0 16px}
textarea{width:100%;height:120px;font-size:16px;padding:10px}
button{font-size:16px;padding:10px 20px;margin-top:10px;cursor:pointer}
audio{width:100%;margin-top:16px}</style></head>
<body>
<h2>Garo TTS — test</h2>
<textarea id="t">Khoborangko poraitenggipa BG Sangma.</textarea>
<button onclick="go()">Speak</button>
<audio id="a" controls></audio>
<p id="s" style="color:#888"></p>
<script>
async function go(){
  const s=document.getElementById('s'); s.textContent='generating...';
  const txt=document.getElementById('t').value;
  const r=await fetch('/tts?text='+encodeURIComponent(txt));
  if(!r.ok){s.textContent='error: '+(await r.text());return;}
  const b=await r.blob();
  document.getElementById('a').src=URL.createObjectURL(b);
  document.getElementById('a').play(); s.textContent='';
}
</script>
</body></html>
"""
