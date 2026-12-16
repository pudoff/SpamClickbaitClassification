"""Fine-tuning rubert-tiny2 по разделам 4–6 seminar_bert_finetuning.

Все параметры энкодера и линейной головы обучаются; pooler не участвует.
Лучший из пяти чекпойнтов выбирается только по dev macro-F1.
"""
from __future__ import annotations

import argparse
import copy
import json
import time

import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import f1_score
from transformers import AutoModel

from bert_utils import load_tokenizer, make_loader, predict_manual
from config import BATCH_SIZE, MAX_LENGTH, model_dir, pretrained_path, set_seed
from metrics import classification_metrics
from models import BertClassifier
from prepare_data import get_part, load_splits


def train_epoch(model, loader, optimizer, device):
    model.train()
    total_loss = 0.0
    for batch_number, (inputs, labels) in enumerate(loader, start=1):
        inputs = inputs.to(device)
        labels = labels.to(device)
        optimizer.zero_grad()
        logits = model(inputs)
        loss = F.cross_entropy(logits, labels)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        total_loss += loss.item() * len(labels)
        if batch_number % 500 == 0:
            print(f"Manual BERT batch={batch_number}/{len(loader)} loss={total_loss / (batch_number * loader.batch_size):.4f}", flush=True)
    return total_loss / len(loader.dataset)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--learning-rate", type=float, default=3e-5)
    parser.add_argument("--threads", type=int, default=16)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    set_seed()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    directory = model_dir("bert_manual")
    if (directory / "model_meta.json").exists() and (directory / "test_proba.npy").exists():
        print("SKIP manual BERT", flush=True)
        return

    frame, summary = load_splits()
    train_texts, _, y_train = get_part(frame, "fit")
    dev_texts, _, y_dev = get_part(frame, "dev")
    test_texts, _, y_test = get_part(frame, "test")
    tokenizer = load_tokenizer()
    tokenizer.save_pretrained(directory)
    encoder = AutoModel.from_pretrained(pretrained_path())
    model = BertClassifier(encoder, num_classes=3).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    trainable = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
    head_params = sum(parameter.numel() for parameter in model.head.parameters())
    print(f"Manual BERT: trainable={trainable:,}; head={head_params:,}; device={device}", flush=True)

    initial_query_path = directory / "initial_query.pt"
    query_weight = model.encoder.encoder.layer[0].attention.self.query.weight
    if initial_query_path.exists():
        query_before = torch.load(initial_query_path, map_location="cpu", weights_only=True)
    else:
        query_before = query_weight.detach().cpu().clone()
        torch.save(query_before, initial_query_path)

    start_epoch, best_f1, history = 0, -1.0, []
    last_path = directory / "last.pt"
    if last_path.exists():
        checkpoint = torch.load(last_path, map_location=device, weights_only=False)
        model.load_state_dict(checkpoint["model_state"])
        optimizer.load_state_dict(checkpoint["optimizer_state"])
        start_epoch = checkpoint["epoch"] + 1
        best_f1 = checkpoint["best_f1"]
        history = checkpoint["history"]
        print(f"RESUME manual BERT с эпохи {start_epoch + 1}", flush=True)

    dev_loader = make_loader(dev_texts, y_dev, tokenizer, batch_size=BATCH_SIZE)
    for epoch in range(start_epoch, args.epochs):
        train_loader = make_loader(train_texts, y_train, tokenizer, shuffle=True, batch_size=BATCH_SIZE, seed=42 + epoch)
        epoch_started = time.perf_counter()
        train_loss = train_epoch(model, train_loader, optimizer, device)
        dev_proba = predict_manual(model, dev_loader, device)
        val_predictions = dev_proba.argmax(axis=1)
        val_f1 = f1_score(y_dev, val_predictions, average="macro")
        elapsed = time.perf_counter() - epoch_started
        history.append({"epoch": epoch + 1, "train_loss": train_loss, "val_macro_f1": val_f1, "epoch_seconds": elapsed})
        print(f"Manual BERT epoch={epoch+1}/{args.epochs}: loss={train_loss:.4f}, dev macro-F1={val_f1:.4f}, {elapsed/60:.1f} мин", flush=True)
        if val_f1 > best_f1:
            best_f1 = val_f1
            torch.save({"epoch": epoch + 1, "model_state": copy.deepcopy(model.state_dict()), "val_macro_f1": val_f1}, directory / "best.pt")
        torch.save({"epoch": epoch, "model_state": model.state_dict(), "optimizer_state": optimizer.state_dict(), "best_f1": best_f1, "history": history}, last_path)
        pd.DataFrame(history).to_csv(directory / "history.csv", index=False)

    best = torch.load(directory / "best.pt", map_location=device, weights_only=False)
    model.load_state_dict(best["model_state"])
    dev_proba = predict_manual(model, dev_loader, device)
    test_loader = make_loader(test_texts, y_test, tokenizer, batch_size=BATCH_SIZE)
    test_proba = predict_manual(model, test_loader, device)
    import numpy as np

    np.save(directory / "dev_proba.npy", dev_proba)
    np.save(directory / "test_proba.npy", test_proba)
    query_change = (query_weight.detach().cpu() - query_before).abs().mean().item()
    metadata = {
        "model_id": "bert_manual",
        "title": "RuBERT-tiny2 manual fine-tuning ([CLS] + Linear)",
        "family": "transformer_manual",
        "base_model": "cointegrated/rubert-tiny2",
        "max_length": MAX_LENGTH,
        "batch_size": BATCH_SIZE,
        "learning_rate": args.learning_rate,
        "optimizer": "AdamW",
        "loss": "CrossEntropyLoss over logits",
        "epochs_max": args.epochs,
        "best_epoch": int(best["epoch"]),
        "selection_metric": "dev macro-F1",
        "trainable_parameters": int(trainable),
        "head_parameters": int(head_params),
        "fine_tuned_parameters": "Все embeddings, все 3 encoder-слоя и новая Linear(312,3); pooler не участвует и не обучается градиентно.",
        "query_weight_mean_absolute_change": float(query_change),
        "split_id": summary["split"]["split_id"],
        "fit_seconds": float(sum(row["epoch_seconds"] for row in history)),
        "val_metrics": classification_metrics(y_dev, dev_proba),
        "test_metrics": classification_metrics(y_test, test_proba),
    }
    (directory / "model_meta.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"DONE manual BERT: best epoch={best['epoch']}; dev macro-F1={best_f1:.4f}; ΔW_Q={query_change:.8f}", flush=True)


if __name__ == "__main__":
    main()
