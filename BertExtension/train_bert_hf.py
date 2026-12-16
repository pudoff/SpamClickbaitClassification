"""Готовые классы Hugging Face по разделу 7: Trainer + pipeline."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from datasets import Dataset
from sklearn.metrics import accuracy_score, f1_score
from transformers import (
    AutoModelForSequenceClassification,
    DataCollatorWithPadding,
    EarlyStoppingCallback,
    Trainer,
    TrainingArguments,
    pipeline,
)

from bert_utils import load_tokenizer
from config import (
    BATCH_SIZE,
    ID2LABEL,
    LABEL2ID,
    MAX_LENGTH,
    model_dir,
    pretrained_path,
    set_seed,
)
from metrics import classification_metrics
from prepare_data import get_part, load_splits


def compute_metrics(eval_prediction):
    logits, labels = eval_prediction
    predictions = logits.argmax(axis=-1)
    return {
        "accuracy": accuracy_score(labels, predictions),
        "macro_f1": f1_score(labels, predictions, average="macro"),
    }


def make_dataset(texts, labels, tokenizer):
    dataset = Dataset.from_dict({"text": list(texts), "labels": np.asarray(labels, dtype=int).tolist()})
    return dataset.map(
        lambda batch: tokenizer(batch["text"], truncation=True, max_length=MAX_LENGTH),
        batched=True,
        remove_columns=["text"],
        desc="Токенизация",
    )


def latest_checkpoint(directory: Path):
    checkpoints = list(directory.glob("checkpoints/checkpoint-*"))
    if not checkpoints:
        return None
    return str(max(checkpoints, key=lambda path: int(path.name.split("-")[-1])))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--learning-rate", type=float, default=3e-5)
    parser.add_argument("--threads", type=int, default=16)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    set_seed()
    directory = model_dir("bert_hf")
    if (directory / "model_meta.json").exists() and (directory / "test_proba.npy").exists():
        print("SKIP Hugging Face BERT", flush=True)
        return
    frame, summary = load_splits()
    train_texts, _, y_train = get_part(frame, "fit")
    dev_texts, _, y_dev = get_part(frame, "dev")
    test_texts, _, y_test = get_part(frame, "test")
    tokenizer = load_tokenizer()
    final_dir = directory / "final"
    model_source = str(final_dir) if (final_dir / "config.json").exists() else pretrained_path()
    model = AutoModelForSequenceClassification.from_pretrained(
        model_source, num_labels=3, id2label=ID2LABEL, label2id=LABEL2ID
    )
    train_dataset = make_dataset(train_texts, y_train, tokenizer)
    dev_dataset = make_dataset(dev_texts, y_dev, tokenizer)
    test_dataset = make_dataset(test_texts, y_test, tokenizer)
    train_args = TrainingArguments(
        output_dir=str(directory / "checkpoints"),
        learning_rate=args.learning_rate,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=BATCH_SIZE,
        per_device_eval_batch_size=BATCH_SIZE,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="macro_f1",
        greater_is_better=True,
        save_total_limit=2,
        report_to="none",
        seed=42,
        data_seed=42,
        dataloader_num_workers=0,
        use_cpu=not torch.cuda.is_available(),
    )
    trainer = Trainer(
        model=model,
        args=train_args,
        train_dataset=train_dataset,
        eval_dataset=dev_dataset,
        data_collator=DataCollatorWithPadding(tokenizer),
        compute_metrics=compute_metrics,
        processing_class=tokenizer,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=2)],
    )
    started = time.perf_counter()
    training_summary_path = directory / "training_summary.json"
    if not (final_dir / "config.json").exists():
        checkpoint = latest_checkpoint(directory)
        print(f"HF train; resume={checkpoint}", flush=True)
        trainer.train(resume_from_checkpoint=checkpoint)
        trainer.save_model(final_dir)
        tokenizer.save_pretrained(final_dir)
        training_summary = {
            "best_checkpoint": trainer.state.best_model_checkpoint,
            "last_epoch": trainer.state.epoch,
            "global_step": trainer.state.global_step,
        }
        best_state_path = Path(str(trainer.state.best_model_checkpoint)) / "trainer_state.json"
        if best_state_path.exists():
            best_state = json.loads(best_state_path.read_text(encoding="utf-8"))
            training_summary["best_epoch"] = best_state.get("epoch")
            training_summary["best_metric"] = best_state.get("best_metric")
        training_summary_path.write_text(json.dumps(training_summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    training_summary = json.loads(training_summary_path.read_text(encoding="utf-8"))
    fit_seconds = time.perf_counter() - started
    pd.DataFrame(trainer.state.log_history).to_csv(directory / "history.csv", index=False)

    # Модель уже зафиксирована по val; test не участвует в выборе.
    dev_output = trainer.predict(dev_dataset)
    test_output = trainer.predict(test_dataset)
    dev_proba = torch.softmax(torch.from_numpy(dev_output.predictions), dim=-1).numpy()
    test_proba = torch.softmax(torch.from_numpy(test_output.predictions), dim=-1).numpy()
    np.save(directory / "dev_proba.npy", dev_proba)
    np.save(directory / "test_proba.npy", test_proba)

    classifier = pipeline(
        "text-classification",
        model=str(final_dir),
        tokenizer=str(final_dir),
        device=0 if torch.cuda.is_available() else -1,
    )
    examples = [
        "Срочно переведите деньги и получите гарантированный приз!",
        "Вы не поверите, что произошло с этой известной актрисой!",
        "Совет состоится во вторник в десять утра.",
    ]
    pipeline_results = classifier(examples, truncation=True, max_length=MAX_LENGTH)
    (directory / "pipeline_examples.json").write_text(
        json.dumps(pipeline_results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    trainable = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
    metadata = {
        "model_id": "bert_hf",
        "title": "RuBERT-tiny2 Hugging Face Trainer",
        "family": "transformer_hf",
        "base_model": "cointegrated/rubert-tiny2",
        "max_length": MAX_LENGTH,
        "batch_size": BATCH_SIZE,
        "learning_rate": args.learning_rate,
        "optimizer": "AdamW (Trainer)",
        "epochs_max": args.epochs,
        "best_checkpoint": training_summary.get("best_checkpoint") or str(final_dir),
        "best_epoch": training_summary.get("best_epoch"),
        "last_epoch": training_summary.get("last_epoch"),
        "selection_metric": "dev macro-F1; load_best_model_at_end=True",
        "trainable_parameters": int(trainable),
        "fine_tuned_parameters": "Весь BertModel, включая pooler, и стандартная классификационная голова BertForSequenceClassification.",
        "split_id": summary["split"]["split_id"],
        "fit_seconds": float(fit_seconds),
        "val_metrics": classification_metrics(y_dev, dev_proba),
        "test_metrics": classification_metrics(y_test, test_proba),
        "inference": "pipeline('text-classification', model=final_dir, tokenizer=final_dir)",
    }
    (directory / "model_meta.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"DONE HF BERT: dev macro-F1={metadata['val_metrics']['macro_f1']:.4f}; test macro-F1={metadata['test_metrics']['macro_f1']:.4f}", flush=True)


if __name__ == "__main__":
    main()
