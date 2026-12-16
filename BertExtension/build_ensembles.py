"""Подбор весов старого и расширенного ансамблей только по dev macro-F1."""
from __future__ import annotations

import itertools
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score

from config import MODELS_DIR, model_dir
from metrics import classification_metrics
from prepare_data import get_part, load_splits


def load_ready(model_id: str):
    directory = MODELS_DIR / model_id
    meta_path = directory / "model_meta.json"
    if not meta_path.exists():
        return None
    return {
        "id": model_id,
        "meta": json.loads(meta_path.read_text(encoding="utf-8")),
        "dev": np.load(directory / "dev_proba.npy"),
        "test": np.load(directory / "test_proba.npy"),
    }


def simplex_weights(n: int, step=0.1):
    units = round(1 / step)
    for cuts in itertools.product(range(units + 1), repeat=n - 1):
        used = sum(cuts)
        if used <= units:
            yield np.asarray([*cuts, units - used], dtype=float) / units


def tune_weights(components, y_dev, step=0.1):
    best = None
    for weights in simplex_weights(len(components), step):
        blend = sum(weight * model["dev"] for weight, model in zip(weights, components, strict=True))
        score = f1_score(y_dev, blend.argmax(axis=1), average="macro")
        candidate = (float(score), float(accuracy := (blend.argmax(axis=1) == y_dev).mean()), weights)
        if best is None or (candidate[0], candidate[1]) > (best[0], best[1]):
            best = candidate
    return best


def build_one(model_id, title, components, y_dev, y_test):
    score, accuracy, weights = tune_weights(components, y_dev)
    dev_proba = sum(weight * model["dev"] for weight, model in zip(weights, components, strict=True))
    test_proba = sum(weight * model["test"] for weight, model in zip(weights, components, strict=True))
    directory = model_dir(model_id)
    np.save(directory / "dev_proba.npy", dev_proba)
    np.save(directory / "test_proba.npy", test_proba)
    metadata = {
        "model_id": model_id,
        "title": title,
        "family": "ensemble",
        "selection_metric": "dev macro-F1; simplex grid step=0.1",
        "dev_macro_f1_at_weight_selection": score,
        "dev_accuracy_at_weight_selection": accuracy,
        "best_epoch": None,
        "components": [model["id"] for model in components],
        "weights": [float(weight) for weight in weights],
        "val_metrics": classification_metrics(y_dev, dev_proba),
        "test_metrics": classification_metrics(y_test, test_proba),
    }
    (directory / "model_meta.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"{model_id}: weights={metadata['weights']}; dev macro-F1={score:.4f}", flush=True)


def main():
    frame, _ = load_splits()
    _, _, y_dev = get_part(frame, "dev")
    _, _, y_test = get_part(frame, "test")
    ready = {path.name: load_ready(path.name) for path in MODELS_DIR.iterdir() if path.is_dir()}
    ready = {name: value for name, value in ready.items() if value is not None and value["meta"].get("family") != "ensemble"}
    legacy_ids = ["tfidf_exp4", "hybrid_bigru", "char_cnn"]
    if all(name in ready for name in legacy_ids):
        build_one("ensemble_legacy", "Legacy ensemble: LR + BiGRU + char-CNN", [ready[name] for name in legacy_ids], y_dev, y_test)
    classical = [value for name, value in ready.items() if name.startswith("tfidf_")]
    required = ["hybrid_bigru", "char_cnn", "bert_manual", "bert_hf"]
    if classical and all(name in ready for name in required):
        best_classical = max(classical, key=lambda model: model["meta"]["val_metrics"]["macro_f1"])
        extended = [best_classical, *[ready[name] for name in required]]
        build_one("ensemble_extended", "Extended ensemble: best LR + BiGRU + char-CNN + 2 BERT", extended, y_dev, y_test)
    ready = {path.name: load_ready(path.name) for path in MODELS_DIR.iterdir() if path.is_dir()}
    candidates = [value for value in ready.values() if value is not None]
    if not candidates:
        raise RuntimeError("Нет готовых моделей")
    winner = max(candidates, key=lambda model: (model["meta"]["val_metrics"]["macro_f1"], model["meta"]["val_metrics"]["accuracy"]))
    selection = {
        "model_id": winner["id"],
        "title": winner["meta"]["title"],
        "selection_rule": "max dev macro-F1; tie-break dev accuracy; test не участвовал",
        "dev_macro_f1": winner["meta"]["val_metrics"]["macro_f1"],
        "dev_accuracy": winner["meta"]["val_metrics"]["accuracy"],
        "components": winner["meta"].get("components", []),
        "weights": winner["meta"].get("weights", []),
    }
    (MODELS_DIR / "selection.json").write_text(json.dumps(selection, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("SELECTED FOR BOT:", json.dumps(selection, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
