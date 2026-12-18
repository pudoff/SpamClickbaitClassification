"""Сверка вероятностей релиза с BertExtension на сохранённых примерах ошибок.

Запуск из inference-api: python -m training.verify_bert_ensemble
Выборка служит для проверки переноса модели, по ней нельзя оценивать качество.
"""

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.model import load_model

API_DIR = Path(__file__).resolve().parents[1]
COMPONENTS = ("tfidf_exp5", "char_cnn", "bert_manual", "bert_hf")
ENSEMBLE = "ensemble_extended"
LABELS = ("Обычное", "Спам", "Кликбейт")
# Отпечаток 107 уникальных пар (test_row, полный текст) из декабрьского выпуска.
# Порядок записей, BOM и переводы строк между записями CSV на него не влияют.
SAMPLE_SHA256 = "48e1e3bb6180c9e548a749b74b82a3b3a4ce166b2eaedc821ec6bb06a3d18ac1"


def load_reference(extension: Path):
    with (extension / "results/error_examples.csv").open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream, strict=True))
    samples = {}
    for row in rows:
        index, text = int(row["test_row"]), row["text"]
        if index < 0 or not text or samples.setdefault(index, text) != text:
            raise ValueError(f"Некорректный индекс или разные тексты для test_row={index}")
    pairs = sorted(samples.items())
    encoded = json.dumps(pairs, ensure_ascii=False).encode("utf-8")
    if hashlib.sha256(encoded).hexdigest() != SAMPLE_SHA256:
        raise ValueError("Состав примеров, тексты или индексы test_row отличаются от исходного выпуска")

    indices = [index for index, _ in pairs]
    reference = {}
    for name in (*COMPONENTS, ENSEMBLE):
        path = extension / "artifacts/models" / name / "test_proba.npy"
        matrix = np.load(path, mmap_mode="r", allow_pickle=False)
        if matrix.shape != (86_830, len(LABELS)):
            raise ValueError(f"{name}: неверная форма test_proba.npy {matrix.shape}")
        values = matrix[indices]
        if not np.isfinite(values).all() or (values < 0).any() or not np.allclose(values.sum(axis=1), 1):
            raise ValueError(f"{name}: некорректные эталонные вероятности")
        for row in rows:
            if row["model_id"] != name:
                continue
            index = int(row["test_row"])
            predicted, true = LABELS.index(row["predicted_label"]), LABELS.index(row["true_label"])
            expected = [float(row["predicted_confidence"]), float(row["true_class_probability"])]
            actual = matrix[index, [predicted, true]]
            if matrix[index].argmax() != predicted or not np.allclose(actual, expected, rtol=0, atol=1e-7):
                raise ValueError(f"{name}: CSV и test_proba.npy расходятся для test_row={index}")
        reference[name] = values
    return indices, [text for _, text in pairs], reference


def verify(extension: Path, manifest: Path, atol: float) -> None:
    if not np.isfinite(atol) or atol < 0:
        raise ValueError("Допуск должен быть конечным неотрицательным числом")
    indices, texts, reference = load_reference(extension)
    model = load_model(manifest, manifest.with_name("model_meta.json"), num_threads=2)
    outputs = {name: [] for name in reference}
    for start in range(0, len(texts), 32):
        batch = texts[start : start + 32]
        parts = model.pipeline.component_probabilities(batch)
        if set(parts) != set(COMPONENTS):
            raise ValueError(f"Неожиданный состав ансамбля: {sorted(parts)}")
        for name, probabilities in parts.items():
            outputs[name].append(probabilities)
        outputs[ENSEMBLE].append(model.pipeline.predict_proba(batch))

    failed = []
    for name, expected in reference.items():
        actual = np.concatenate(outputs[name])
        if actual.shape != expected.shape or not np.isfinite(actual).all():
            raise ValueError(f"{name}: некорректный массив предсказаний {actual.shape}")
        errors = np.abs(actual - expected).max(axis=1)
        worst = errors.argmax()
        matches = int((actual.argmax(axis=1) == expected.argmax(axis=1)).sum())
        print(f"{name}: max_abs={errors[worst]:.9g}, test_row={indices[worst]}, argmax={matches}/{len(texts)}")
        if errors[worst] > atol or matches != len(texts):
            failed.append(name)
    if failed:
        raise ValueError(f"Нарушено совпадение классов или допуск {atol:g} для {', '.join(failed)}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--extension", type=Path, default=API_DIR.parent / "BertExtension")
    parser.add_argument("--manifest", type=Path, default=API_DIR / "models" / ENSEMBLE / "manifest.json")
    parser.add_argument("--atol", type=float, default=1e-5, help="Допуск абсолютной ошибки (по умолчанию 1e-5)")
    args = parser.parse_args()
    verify(args.extension, args.manifest, args.atol)


if __name__ == "__main__":
    main()
