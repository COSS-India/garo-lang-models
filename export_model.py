import torch
from transformers import WhisperProcessor, WhisperForConditionalGeneration

print("Loading model from cache...")
model = WhisperForConditionalGeneration.from_pretrained("MWirelabs/ne-asr")
processor = WhisperProcessor.from_pretrained("MWirelabs/ne-asr")

print("Saving files permanently to local folder './garo_model_local'...")
model.save_pretrained("./garo_model_local")
processor.save_pretrained("./garo_model_local")

print("Export Complete! You now have a permanent local backup.")
