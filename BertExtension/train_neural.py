"""Полное переобучение BiGRU/char-CNN и отдельной char-CNN на общем split."""
from __future__ import annotations

import argparse
import copy
import json
import re
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from config import LABELS, model_dir, set_seed
from metrics import classification_metrics
from models import CharCNN, SpamClickbaitNet
from prepare_data import get_part, load_splits

WORD_RE = re.compile(r"[a-zа-я]+(?:'[a-zа-я]+)?")
CYR = set("а-я")
VOCAB_LIMIT = 60_000
MIN_FREQ = 2
MAX_LEN = 256
MAX_CHARS = 256
N_SURF = 12


def word_ngrams(text):
    words = WORD_RE.findall(text)
    return words + [words[i] + "_" + words[i + 1] for i in range(len(words) - 1)]


def build_vocabs(train_texts, directory: Path):
    vocab_path = directory / "vocab.json"
    char_path = directory / "char_vocab.json"
    if vocab_path.exists() and char_path.exists():
        return (
            json.loads(vocab_path.read_text(encoding="utf-8")),
            json.loads(char_path.read_text(encoding="utf-8")),
        )
    started = time.perf_counter()
    counter = Counter()
    for text in train_texts:
        counter.update(word_ngrams(text))
    vocab = {"<pad>": 0, "<unk>": 1}
    for token, count in sorted(counter.items(), key=lambda item: -item[1]):
        if count >= MIN_FREQ and len(vocab) < VOCAB_LIMIT:
            vocab[token] = len(vocab)
    char_freq = Counter()
    for text in train_texts[:100000]:
        char_freq.update(text[:MAX_CHARS])
    char_vocab = {"<pad>": 0, "<unk>": 1}
    for char, _ in sorted(char_freq.items(), key=lambda item: -item[1]):
        if len(char_vocab) < 500:
            char_vocab[char] = len(char_vocab)
    vocab_path.write_text(json.dumps(vocab, ensure_ascii=False), encoding="utf-8")
    char_path.write_text(json.dumps(char_vocab, ensure_ascii=False), encoding="utf-8")
    print(f"Словари: word={len(vocab):,}, char={len(char_vocab)}; {time.perf_counter()-started:.1f} с", flush=True)
    return vocab, char_vocab


def encode_texts(texts, tok_fn, lookup, max_len, dtype=np.int32):
    n = len(texts)
    ids = np.zeros((n, max_len), dtype=dtype)
    lens = np.zeros(n, dtype=np.int16)
    surf = np.zeros((n, N_SURF), dtype=np.float32)
    for i, text in enumerate(texts):
        tokens = tok_fn(text)[:max_len]
        row = [lookup.get(token, 1) for token in tokens]
        ids[i, : len(row)] = row
        lens[i] = min(len(row), max_len)
        nchar = max(len(text), 1)
        letters = [char for char in text if char.isalpha()] or ["a"]
        nl = len(letters)
        words = text.split() or ["a"]
        word_lengths = [len(word) for word in words]
        surf[i] = [
            np.log1p(len(text)),
            np.log1p(len(words)),
            np.mean(word_lengths),
            max(word_lengths),
            sum(char in CYR for char in letters) / nl,
            sum(char.isascii() and char.isalpha() for char in letters) / nl,
            sum(char.isdigit() for char in text) / nchar,
            sum(char.isupper() for char in letters) / nl,
            float(" url " in text),
            len(set(words)) / len(words),
            np.log1p(text.count(" ")),
            text.count("!"),
        ]
    return ids, lens, surf


def encode_all(train_texts, dev_texts, test_texts, vocab, char_vocab, cache_tag):
    from config import DATA_DIR

    arrays = {}
    cache = DATA_DIR / f"encoded_{cache_tag}"
    cache.mkdir(parents=True, exist_ok=True)
    for name, texts in (("train", train_texts), ("dev", dev_texts), ("test", test_texts)):
        paths = {kind: cache / f"{kind}_{name}.npy" for kind in ("word", "char", "surf")}
        if all(path.exists() for path in paths.values()):
            print(f"Загружено кодирование {name}: {len(texts):,}", flush=True)
            for kind, path in paths.items():
                arrays[f"{kind}_{name}"] = np.load(path)
            continue
        print(f"Кодирование {name}: {len(texts):,}", flush=True)
        arrays[f"word_{name}"], _, arrays[f"surf_{name}"] = encode_texts(texts, word_ngrams, vocab, MAX_LEN)
        arrays[f"char_{name}"], _, _ = encode_texts(
            texts, lambda text: text[:MAX_CHARS], char_vocab, MAX_CHARS, dtype=np.int16
        )
        for kind in ("word", "char", "surf"):
            np.save(paths[kind], arrays[f"{kind}_{name}"])
    return arrays


@torch.no_grad()
def predict_hybrid(model, word_ids, char_ids, surf, device, batch_size=512):
    model.eval()
    output = []
    for start in range(0, len(word_ids), batch_size):
        logits = model(
            torch.from_numpy(word_ids[start : start + batch_size]).long().to(device),
            torch.from_numpy(char_ids[start : start + batch_size]).long().to(device),
            torch.from_numpy(surf[start : start + batch_size]).to(device),
        )
        output.append(torch.softmax(logits, dim=1).cpu().numpy())
    return np.concatenate(output)


@torch.no_grad()
def predict_char(model, char_ids, surf, device, batch_size=512):
    model.eval()
    output = []
    for start in range(0, len(char_ids), batch_size):
        logits = model(
            torch.from_numpy(char_ids[start : start + batch_size]).long().to(device),
            torch.from_numpy(surf[start : start + batch_size]).to(device),
        )
        output.append(torch.softmax(logits, dim=1).cpu().numpy())
    return np.concatenate(output)


def save_meta(directory, model_id, title, best_epoch, fit_seconds, y_dev, dev_proba, y_test, test_proba, extra=None):
    metadata = {
        "model_id": model_id,
        "title": title,
        "family": "pytorch",
        "selection_metric": "dev macro-F1",
        "best_epoch": int(best_epoch),
        "fit_seconds": float(fit_seconds),
        "val_metrics": classification_metrics(y_dev, dev_proba),
        "test_metrics": classification_metrics(y_test, test_proba),
        **(extra or {}),
    }
    (directory / "model_meta.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def train_hybrid(arrays, y_train, y_dev, y_test, vocab, char_vocab, device, epochs):
    directory = model_dir("hybrid_bigru")
    if (directory / "test_proba.npy").exists() and (directory / "model_meta.json").exists():
        print("SKIP hybrid BiGRU", flush=True)
        return
    set_seed()
    model = SpamClickbaitNet(len(vocab), len(char_vocab)).to(device)
    counts = np.bincount(y_train, minlength=len(LABELS))
    class_weights = np.array([len(y_train) / (len(LABELS) * counts[0]), 1.0, 1.0])
    criterion = nn.CrossEntropyLoss(weight=torch.tensor(class_weights, dtype=torch.float32, device=device))
    loader = DataLoader(
        TensorDataset(
            torch.from_numpy(arrays["word_train"]).long(),
            torch.from_numpy(arrays["char_train"]).long(),
            torch.from_numpy(arrays["surf_train"]),
            torch.from_numpy(y_train).long(),
        ),
        batch_size=256,
        shuffle=True,
        drop_last=True,
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=3e-3, epochs=epochs, steps_per_epoch=len(loader), pct_start=0.3
    )
    start_epoch, best_f1, history = 0, -1.0, []
    last_path = directory / "last.pt"
    if last_path.exists():
        checkpoint = torch.load(last_path, map_location=device, weights_only=False)
        model.load_state_dict(checkpoint["model_state"])
        optimizer.load_state_dict(checkpoint["optimizer_state"])
        scheduler.load_state_dict(checkpoint["scheduler_state"])
        start_epoch = checkpoint["epoch"] + 1
        best_f1 = checkpoint["best_f1"]
        history = checkpoint["history"]
        print(f"RESUME hybrid с эпохи {start_epoch + 1}", flush=True)
    started = time.perf_counter()
    for epoch in range(start_epoch, epochs):
        model.train()
        epoch_started = time.perf_counter()
        running_loss, batches = 0.0, 0
        for word_b, char_b, surf_b, y_b in loader:
            optimizer.zero_grad()
            loss = criterion(model(word_b.to(device), char_b.to(device), surf_b.to(device)), y_b.to(device))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            running_loss += loss.item()
            batches += 1
            if batches % 200 == 0:
                print(f"BiGRU epoch={epoch+1} batch={batches}/{len(loader)} loss={running_loss/batches:.4f}", flush=True)
        dev_proba = predict_hybrid(model, arrays["word_dev"], arrays["char_dev"], arrays["surf_dev"], device)
        metrics = classification_metrics(y_dev, dev_proba)
        row = {"epoch": epoch + 1, "loss": running_loss / batches, "epoch_minutes": (time.perf_counter()-epoch_started)/60, **metrics}
        row.pop("per_class", None)
        history.append(row)
        if metrics["macro_f1"] > best_f1:
            best_f1 = metrics["macro_f1"]
            torch.save({"epoch": epoch + 1, "model_state": copy.deepcopy(model.state_dict()), "metrics": metrics}, directory / "best.pt")
        torch.save({"epoch": epoch, "model_state": model.state_dict(), "optimizer_state": optimizer.state_dict(), "scheduler_state": scheduler.state_dict(), "best_f1": best_f1, "history": history}, last_path)
        pd.DataFrame(history).to_csv(directory / "history.csv", index=False)
        print(f"BiGRU epoch={epoch+1}: dev macro-F1={metrics['macro_f1']:.4f}; best={best_f1:.4f}", flush=True)
    best = torch.load(directory / "best.pt", map_location=device, weights_only=False)
    model.load_state_dict(best["model_state"])
    dev_proba = predict_hybrid(model, arrays["word_dev"], arrays["char_dev"], arrays["surf_dev"], device)
    test_proba = predict_hybrid(model, arrays["word_test"], arrays["char_test"], arrays["surf_test"], device)
    np.save(directory / "dev_proba.npy", dev_proba)
    np.save(directory / "test_proba.npy", test_proba)
    save_meta(directory, "hybrid_bigru", "Hybrid BiGRU + attention + char-CNN", best["epoch"], sum(row["epoch_minutes"] for row in history) * 60, y_dev, dev_proba, y_test, test_proba, {"class_weights": class_weights.tolist(), "epochs_max": epochs})


def train_char(arrays, y_train, y_dev, y_test, char_vocab, device, epochs):
    directory = model_dir("char_cnn")
    if (directory / "test_proba.npy").exists() and (directory / "model_meta.json").exists():
        print("SKIP char-CNN", flush=True)
        return
    set_seed()
    model = CharCNN(len(char_vocab)).to(device)
    counts = np.bincount(y_train, minlength=len(LABELS))
    weights = np.array([len(y_train) / (len(LABELS) * counts[0]), 1.0, 1.0])
    criterion = nn.CrossEntropyLoss(weight=torch.tensor(weights, dtype=torch.float32, device=device))
    loader = DataLoader(TensorDataset(torch.from_numpy(arrays["char_train"]).long(), torch.from_numpy(arrays["surf_train"]), torch.from_numpy(y_train).long()), batch_size=512, shuffle=True, drop_last=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    start_epoch, best_f1, history = 0, -1.0, []
    last_path = directory / "last.pt"
    if last_path.exists():
        checkpoint = torch.load(last_path, map_location=device, weights_only=False)
        model.load_state_dict(checkpoint["model_state"])
        optimizer.load_state_dict(checkpoint["optimizer_state"])
        start_epoch = checkpoint["epoch"] + 1
        best_f1 = checkpoint["best_f1"]
        history = checkpoint["history"]
    started = time.perf_counter()
    for epoch in range(start_epoch, epochs):
        model.train()
        running_loss, batches = 0.0, 0
        epoch_started = time.perf_counter()
        for char_b, surf_b, y_b in loader:
            optimizer.zero_grad()
            loss = criterion(model(char_b.to(device), surf_b.to(device)), y_b.to(device))
            loss.backward()
            optimizer.step()
            running_loss += loss.item()
            batches += 1
        dev_proba = predict_char(model, arrays["char_dev"], arrays["surf_dev"], device)
        metrics = classification_metrics(y_dev, dev_proba)
        history.append({"epoch": epoch + 1, "loss": running_loss / batches, "epoch_minutes": (time.perf_counter()-epoch_started)/60, "accuracy": metrics["accuracy"], "macro_f1": metrics["macro_f1"], "weighted_f1": metrics["weighted_f1"]})
        if metrics["macro_f1"] > best_f1:
            best_f1 = metrics["macro_f1"]
            torch.save({"epoch": epoch + 1, "model_state": copy.deepcopy(model.state_dict()), "metrics": metrics}, directory / "best.pt")
        torch.save({"epoch": epoch, "model_state": model.state_dict(), "optimizer_state": optimizer.state_dict(), "best_f1": best_f1, "history": history}, last_path)
        pd.DataFrame(history).to_csv(directory / "history.csv", index=False)
        print(f"char-CNN epoch={epoch+1}: dev macro-F1={metrics['macro_f1']:.4f}", flush=True)
    best = torch.load(directory / "best.pt", map_location=device, weights_only=False)
    model.load_state_dict(best["model_state"])
    dev_proba = predict_char(model, arrays["char_dev"], arrays["surf_dev"], device)
    test_proba = predict_char(model, arrays["char_test"], arrays["surf_test"], device)
    np.save(directory / "dev_proba.npy", dev_proba)
    np.save(directory / "test_proba.npy", test_proba)
    save_meta(directory, "char_cnn", "Char-CNN + surface features", best["epoch"], sum(row["epoch_minutes"] for row in history) * 60, y_dev, dev_proba, y_test, test_proba, {"class_weights": weights.tolist(), "epochs_max": epochs})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs-bigru", type=int, default=3)
    parser.add_argument("--epochs-char", type=int, default=4)
    parser.add_argument("--threads", type=int, default=16)
    parser.add_argument("--prepare-only", action="store_true", help="Только словари и кэш кодирования")
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    frame, summary = load_splits()
    _, train_texts, y_train = get_part(frame, "fit")
    _, dev_texts, y_dev = get_part(frame, "dev")
    _, test_texts, y_test = get_part(frame, "test")
    shared = model_dir("hybrid_bigru")
    vocab, char_vocab = build_vocabs(train_texts, shared)
    arrays = encode_all(train_texts, dev_texts, test_texts, vocab, char_vocab, summary["split"]["split_id"][:12])
    if args.prepare_only:
        print("Словари и кодирование сохранены; обучение не запускалось", flush=True)
        return
    train_hybrid(arrays, y_train, y_dev, y_test, vocab, char_vocab, device, args.epochs_bigru)
    train_char(arrays, y_train, y_dev, y_test, char_vocab, device, args.epochs_char)


if __name__ == "__main__":
    main()
