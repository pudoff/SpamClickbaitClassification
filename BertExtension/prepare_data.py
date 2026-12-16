"""Воспроизвести полный grouped fit/dev/test без изменения исходного df.csv.

Запуск из BertExtension: python prepare_data.py
"""
from __future__ import annotations

import hashlib
import json
import re
import sys
import time

import numpy as np
import pandas as pd

from config import (
    DATASET_PATH,
    LABEL_NAMES,
    PROJECT_ROOT,
    SPLITS_PATH,
    SPLIT_SUMMARY_PATH,
)

SCRIPTS_DIR = PROJECT_ROOT / "Datasets" / "scripts"
sys.path.insert(0, str(SCRIPTS_DIR))
from dataset_filtering import filter_dataset  # noqa: E402
from dataset_splitting import make_data_splits  # noqa: E402
sys.path.insert(0, str(PROJECT_ROOT / "inference-api"))
from training.data import load_fixed_csv  # noqa: E402

URL_RE = re.compile(r"https?://\S+|www\.\S+|<link>")
HTML_RE = re.compile(r"<[^>]+>")
MENTION_RE = re.compile(r"[@#]\w+")
DIGIT_RE = re.compile(r"\d+([.,]\d+)?")
SPACE_RE = re.compile(r"\s+")


def normalize_text(text: str, fix_yo: bool = True) -> str:
    """Копия нормализации ноутбука 2_RNN_CNN_LR, включая порядок операций."""
    text = str(text)
    text = HTML_RE.sub(" ", text)
    text = URL_RE.sub(" URL ", text)
    text = MENTION_RE.sub(" ", text)
    text = text.lower()
    if fix_yo:
        text = text.replace("ё", "е")
    text = DIGIT_RE.sub(" NUM ", text)
    text = re.sub(r"[^a-zA-Zа-яА-Я\s]", " ", text)
    return SPACE_RE.sub(" ", text).strip()


def sha256(path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def prepare_data(force: bool = False):
    if SPLITS_PATH.exists() and SPLIT_SUMMARY_PATH.exists() and not force:
        frame = pd.read_pickle(SPLITS_PATH)
        summary = json.loads(SPLIT_SUMMARY_PATH.read_text(encoding="utf-8"))
        print(f"Загружен готовый split: {len(frame):,} строк", flush=True)
        return frame, summary

    started = time.perf_counter()
    print(f"Чтение {DATASET_PATH}", flush=True)
    # Тот же loader, что в ноутбуке: strip('"') снимает крайние кавычки.
    # Это важно для побайтного воспроизведения опубликованного split_id.
    texts, labels, load_issues = load_fixed_csv(DATASET_PATH)
    valid = pd.DataFrame({"text": texts, "is_spam1_or_clickbait2": labels})
    load_stats = {"recovered_records": len(valid), "skipped": dict(load_issues)}
    print(f"Допустимые метки: {len(valid):,}; фильтрация...", flush=True)
    filtered, _, filtering_stats = filter_dataset(valid)
    deduplicated = filtered.drop_duplicates()
    conflict_counts = deduplicated.groupby("text")["is_spam1_or_clickbait2"].nunique()
    conflicting_texts = conflict_counts[conflict_counts > 1].index
    clean = deduplicated[~deduplicated["text"].isin(conflicting_texts)].reset_index(drop=True)
    print(f"После дедупликации и конфликтов: {len(clean):,}; grouped split...", flush=True)

    split = make_data_splits(clean, normalize_text, random_state=42, test_size=0.2, dev_size=0.1)
    clean["clean_text"] = clean["text"].map(normalize_text)
    clean["label"] = clean["is_spam1_or_clickbait2"].astype(np.int8)
    clean["partition"] = ""
    for name in ("fit", "dev", "test"):
        clean.loc[split[name], "partition"] = name
    clean["group_hash"] = (
        split["keys"].map(lambda key: hashlib.sha256(key.encode("utf-8")).hexdigest()).to_numpy()
    )
    result = clean[["text", "clean_text", "label", "partition", "group_hash"]]
    result.to_pickle(SPLITS_PATH)

    summary = {
        "source": {
            "file": "Datasets/df.csv",
            "sha256": sha256(DATASET_PATH),
            "description": "Объединение примерно восьми корпусов Kaggle; преимущественно английские источники, машинно переведённые на русский Helsinki-NLP/opus-mt-en-ru.",
            "language": "Преимущественно русский (машинный перевод с английского); встречаются латиница и смешанные фрагменты.",
        },
        "classes": {str(key): LABEL_NAMES[key] for key in LABEL_NAMES},
        "raw_valid_class_counts": {
            str(key): int(value) for key, value in valid["is_spam1_or_clickbait2"].value_counts().sort_index().items()
        },
        "prepared_class_counts": {
            str(key): int(value) for key, value in clean["label"].value_counts().sort_index().items()
        },
        "load": load_stats,
        "filtering": filtering_stats,
        "deduplicated_rows_before_conflicts": int(len(deduplicated)),
        "conflicting_raw_texts": int(len(conflicting_texts)),
        "split": split["summary"],
        "preparation_seconds": time.perf_counter() - started,
    }
    SPLIT_SUMMARY_PATH.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    profile_rows = []
    for partition, part in result.groupby("partition", sort=True):
        for label, class_part in part.groupby("label"):
            profile_rows.append({"partition": partition, "label": int(label), "class": LABEL_NAMES[int(label)], "n": len(class_part)})
    pd.DataFrame(profile_rows).to_csv(SPLITS_PATH.parent / "class_counts.csv", index=False, encoding="utf-8-sig")
    print(json.dumps(split["summary"]["partitions"], ensure_ascii=False, indent=2), flush=True)
    print(f"Сохранено: {SPLITS_PATH}; {time.perf_counter() - started:.1f} с", flush=True)
    return result, summary


def load_splits():
    if not SPLITS_PATH.exists():
        prepare_data()
    frame = pd.read_pickle(SPLITS_PATH)
    summary = json.loads(SPLIT_SUMMARY_PATH.read_text(encoding="utf-8"))
    groups = {name: set(frame.loc[frame.partition.eq(name), "group_hash"]) for name in ("fit", "dev", "test")}
    assert not (groups["fit"] & groups["dev"] or groups["fit"] & groups["test"] or groups["dev"] & groups["test"])
    return frame, summary


def get_part(frame, name: str):
    part = frame.loc[frame.partition.eq(name)]
    return part["text"].tolist(), part["clean_text"].tolist(), part["label"].to_numpy(dtype=int)


if __name__ == "__main__":
    prepare_data()
