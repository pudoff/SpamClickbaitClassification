"""Переобучение девяти исторических и demo TF-IDF/LR конфигураций на общем split."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import sklearn

from config import MODELS_DIR, PROJECT_ROOT, model_dir, set_seed
from metrics import classification_metrics
from prepare_data import get_part, load_splits

sys.path.insert(0, str(PROJECT_ROOT / "inference-api"))
from training.train import CONFIGS, build_pipeline  # noqa: E402
sys.path.insert(0, str(PROJECT_ROOT / "FinalProject"))
from demo.models import CONFIGS as DEMO_CONFIGS, build_pipeline as build_demo_pipeline  # noqa: E402

TITLES = {
    "baseline": "TF-IDF word+char + LR (baseline)",
    "exp1": "TF-IDF word+char + LR (exp1)",
    "exp2": "TF-IDF word 1–3 + char + LR (exp2)",
    "exp3": "TF-IDF word 1–3 + char 2–6 + LR (exp3)",
    "exp4": "TF-IDF weighted word+char + LR (exp4)",
    "exp5": "TF-IDF weighted + LR, damped clickbait (exp5)",
    "word_only": "Demo TF-IDF word-only + LR",
    "char_only": "Demo TF-IDF char-only + LR",
    "union_weighted": "Demo TF-IDF 50k word+char + LR",
}
ALL_CONFIGS = {**CONFIGS, **DEMO_CONFIGS}


def save_json(path: Path, value) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def train_one(name: str, train_texts, y_train, dev_texts, y_dev, test_texts, y_test):
    directory = model_dir(f"tfidf_{name}")
    meta_path = directory / "model_meta.json"
    if all((directory / filename).exists() for filename in ("dev_proba.npy", "test_proba.npy", "model.joblib")):
        print(f"SKIP {name}: артефакты уже готовы", flush=True)
        return
    set_seed()
    config = ALL_CONFIGS[name]
    print(f"START {name}: train={len(y_train):,}; {config}", flush=True)
    started = time.perf_counter()
    model = build_pipeline(config, y_train) if name in CONFIGS else build_demo_pipeline(name)
    model.fit(train_texts, y_train)
    fit_seconds = time.perf_counter() - started
    print(f"FIT {name}: {fit_seconds / 60:.1f} мин; predict dev/test", flush=True)
    dev_proba = model.predict_proba(dev_texts)
    test_proba = model.predict_proba(test_texts)
    np.save(directory / "dev_proba.npy", dev_proba)
    np.save(directory / "test_proba.npy", test_proba)
    joblib.dump(model, directory / "model.joblib", compress=3)
    val_metrics = classification_metrics(y_dev, dev_proba)
    test_metrics = classification_metrics(y_test, test_proba)
    metadata = {
        "model_id": f"tfidf_{name}",
        "title": TITLES[name],
        "family": "classical",
        "source": "inference-api/training/train.py" if name in CONFIGS else "FinalProject/demo/models.py",
        "config_name": name,
        "config": config,
        "selection_metric": "dev macro-F1",
        "best_epoch": None,
        "fit_seconds": fit_seconds,
        "sklearn_version": sklearn.__version__,
        "val_metrics": val_metrics,
        "test_metrics": test_metrics,
    }
    save_json(meta_path, metadata)
    print(f"DONE {name}: dev macro-F1={val_metrics['macro_f1']:.4f}; test macro-F1={test_metrics['macro_f1']:.4f}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--configs", nargs="+", choices=list(ALL_CONFIGS), default=list(ALL_CONFIGS))
    args = parser.parse_args()
    frame, _ = load_splits()
    _, train_texts, y_train = get_part(frame, "fit")
    _, dev_texts, y_dev = get_part(frame, "dev")
    _, test_texts, y_test = get_part(frame, "test")
    for name in args.configs:
        train_one(name, train_texts, y_train, dev_texts, y_dev, test_texts, y_test)


if __name__ == "__main__":
    main()
