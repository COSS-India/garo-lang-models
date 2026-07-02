import torch
import evaluate
from datasets import load_from_disk
from transformers import WhisperProcessor, WhisperForConditionalGeneration, GenerationConfig
from tqdm import tqdm

# 1. Setup device and load your evaluation metrics
device = "cuda" if torch.cuda.is_available() else "cpu"
wer_metric = evaluate.load("wer")
cer_metric = evaluate.load("cer")

print("Loading dataset and model checkpoints...")
dataset_dir = "./data/garo_hf_dataset"
model_dir = "./whisper-small-garo-asr/checkpoint-320"

# Load the 'test' split
test_dataset = load_from_disk(dataset_dir)["test"] 
processor = WhisperProcessor.from_pretrained("openai/whisper-small", language="english", task="transcribe")
model = WhisperForConditionalGeneration.from_pretrained(model_dir).to(device)

# 2. Configure the exact generation settings used during inference
generation_config = GenerationConfig.from_pretrained("openai/whisper-small")
generation_config.no_repeat_ngram_size = 4
generation_config.num_beams = 3
generation_config.max_length = 225

predictions = []
references = []

print(f"Running inference over {len(test_dataset)} test samples...")
for batch in tqdm(test_dataset):
    # 3. Extract the raw audio array and sampling rate dynamically
    audio_array = batch["audio"]["array"]
    sampling_rate = batch["audio"]["sampling_rate"]
    
    # Compute Log-Mel features on the fly
    input_features = processor(audio_array, sampling_rate=sampling_rate, return_tensors="pt").input_features.to(device)
    
    # Generate the prediction
    with torch.no_grad():
        predicted_ids = model.generate(
            input_features,
            generation_config=generation_config,
            forced_decoder_ids=processor.get_decoder_prompt_ids(language="english", task="transcribe")
        )
    
    # 4. Decode prediction text and fetch the reference text from 'sentence' column
    pred_text = processor.batch_decode(predicted_ids, skip_special_tokens=True)[0].strip()
    ref_text = batch["sentence"].strip()
    
    predictions.append(pred_text)
    references.append(ref_text)

# 5. Compute final overall accuracy metrics
final_wer = wer_metric.compute(predictions=predictions, references=references)
final_cer = cer_metric.compute(predictions=predictions, references=references)

print("\n================================")
print("     FINAL ASR POE METRICS      ")
print("================================")
print(f"Word Error Rate (WER):      {final_wer * 100:.2f}%")
print(f"Character Error Rate (CER): {final_cer * 100:.2f}%")
print(f"Model Accuracy (1 - WER):   {(1 - final_wer) * 100:.2f}%")
print("================================")
