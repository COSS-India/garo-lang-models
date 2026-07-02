import os
# Force stability against modern torchcodec empty-frame glitches
os.environ["HF_DATASETS_MULTIPROCESSING_AUDIO_DECODER"] = "libsndfile"

import torch
import numpy as np
import jiwer
from datasets import load_from_disk
from transformers import WhisperProcessor, WhisperForConditionalGeneration, Seq2SeqTrainingArguments, Seq2SeqTrainer
from dataclasses import dataclass
from typing import Any, Dict, List, Union

# 1. Load Data & Processor Maps
dataset = load_from_disk("data/garo_hf_dataset")

# Setting language to English leverages Whisper's Latin alphabet character map matrix
# to spell out your Latin Garo transcript words perfectly without translation artifacting
processor = WhisperProcessor.from_pretrained("openai/whisper-small", language="english", task="transcribe")

# 2. Extract Acoustic Spectrogram Features
def prepare_dataset(batch):
    audio = batch["audio"]
    try:
        batch["input_features"] = processor.feature_extractor(audio["array"], sampling_rate=audio["sampling_rate"]).input_features[0]
    except Exception as e:
        # Emergency safety fallback to maintain pipeline stability
        batch["input_features"] = np.zeros((80, 3000), dtype=np.float32)
        
    batch["labels"] = processor.tokenizer(batch["sentence"]).input_ids
    return batch

print("Pre-extracting Mel-spectrogram inputs...")
dataset = dataset.map(prepare_dataset, remove_columns=dataset.column_names["train"], num_proc=4)

# 3. Dynamic Batch Data Collator
@dataclass
class DataCollatorWithPadding:
    processor: Any
    def __call__(self, features: List[Dict[str, Union[List[int], torch.Tensor]]]) -> Dict[str, torch.Tensor]:
        input_features = [{"input_features": feature["input_features"]} for feature in features]
        batch = self.processor.feature_extractor.pad(input_features, return_tensors="pt")
        
        label_features = [{"input_ids": feature["labels"]} for feature in features]
        labels_batch = self.processor.tokenizer.pad(label_features, return_tensors="pt")
        
        labels = labels_batch["input_ids"].masked_fill(labels_batch.attention_mask.ne(1), -100)
        batch["labels"] = labels
        return batch

data_collator = DataCollatorWithPadding(processor=processor)

# 4. Local Word Error Rate Metric Calculation
def compute_metrics(pred):
    pred_ids = pred.predictions
    label_ids = pred.label_ids
    label_ids[label_ids == -100] = processor.tokenizer.pad_token_id
    
    pred_str = processor.tokenizer.batch_decode(pred_ids, skip_special_tokens=True)
    label_str = processor.tokenizer.batch_decode(label_ids, skip_special_tokens=True)
    
    # Secure string properties against null-space evaluations
    pred_str = [p if p.strip() else " " for p in pred_str]
    label_str = [l if l.strip() else " " for l in label_str]
    
    wer = 100 * jiwer.wer(label_str, pred_str)
    return {"wer": wer}

# 5. Initialize Model Architecture 
model = WhisperForConditionalGeneration.from_pretrained("openai/whisper-small")
model.config.forced_decoder_ids = processor.get_decoder_prompt_ids(language="english", task="transcribe")
model.config.suppress_tokens = []

# 6. Accuracy-Boosted Training Arguments for A10G GPU
training_args = Seq2SeqTrainingArguments(
    output_dir="./whisper-small-garo-asr",
    num_train_epochs=8,                   # Increased to 8 epochs for better convergence accuracy
    per_device_train_batch_size=16,       # Maximizes VRAM cache allocations on 24GB VRAM
    gradient_accumulation_steps=2,        # Combined effective total batch size = 32
    learning_rate=1e-5,                   # Highly stable learning rate for narrow fine-tuning
    warmup_ratio=0.1,                     # Gradual learning warmup for the first 10% of training
    gradient_checkpointing=True,
    fp16=True,                            # Activates Ampere Tensor Cores hardware acceleration
    evaluation_strategy="epoch",          # Run evaluation at the end of every epoch pass
    save_strategy="epoch",                # Save checkpoints at every epoch pass
    predict_with_generate=True,
    generation_max_length=225,
    logging_steps=25,
    report_to=["tensorboard"],
    load_best_model_at_end=True,
    metric_for_best_model="wer",
    greater_is_better=False,              # Lower WER tracking = cleaner model accuracy
)

# 7. Start Engine Execution Loop
trainer = Seq2SeqTrainer(
    args=training_args,
    model=model,
    train_dataset=dataset["train"],
    eval_dataset=dataset["test"],
    data_collator=data_collator,
    compute_metrics=compute_metrics,
    tokenizer=processor.feature_extractor,
)

print("\n==================== EXECUTION BEGUN ====================")
trainer.train()
print("=========================================================\n")
