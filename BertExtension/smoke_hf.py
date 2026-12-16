"""Одноминутная проверка Hugging Face Trainer на 64 примерах до полного запуска."""
import shutil
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, DataCollatorWithPadding, Trainer, TrainingArguments, pipeline

from bert_utils import load_tokenizer
from config import ID2LABEL, LABEL2ID, MODELS_DIR, pretrained_path
from train_bert_hf import compute_metrics, make_dataset

out = MODELS_DIR / "smoke_hf"
if out.exists():
    shutil.rmtree(out)
texts = ["обычное сообщение о встрече", "срочно получите деньги и приз", "невероятная история вы не поверите"] * 22
labels = np.array([0, 1, 2] * 22)
tokenizer = load_tokenizer()
model = AutoModelForSequenceClassification.from_pretrained(pretrained_path(), num_labels=3, id2label=ID2LABEL, label2id=LABEL2ID)
args = TrainingArguments(output_dir=str(out / "checkpoints"), learning_rate=3e-5, num_train_epochs=1, per_device_train_batch_size=8, per_device_eval_batch_size=8, eval_strategy="epoch", save_strategy="epoch", load_best_model_at_end=True, metric_for_best_model="macro_f1", greater_is_better=True, report_to="none", use_cpu=True)
trainer = Trainer(model=model, args=args, train_dataset=make_dataset(texts[:48], labels[:48], tokenizer), eval_dataset=make_dataset(texts[48:], labels[48:], tokenizer), data_collator=DataCollatorWithPadding(tokenizer), compute_metrics=compute_metrics, processing_class=tokenizer)
trainer.train()
trainer.save_model(out / "final")
tokenizer.save_pretrained(out / "final")
result = pipeline("text-classification", model=str(out / "final"), tokenizer=str(out / "final"), device=-1)("Обычное сообщение", truncation=True, max_length=128)
print(result)
shutil.rmtree(out)
print("HF TRAINER SMOKE OK")
