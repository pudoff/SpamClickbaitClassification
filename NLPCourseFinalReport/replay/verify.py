"""Пересчитать метрики 15 моделей на dev и test по сохранённым вероятностям."""

import csv
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, average_precision_score, confusion_matrix, f1_score, roc_auc_score

HERE = Path(__file__).resolve().parent
MODELS = HERE.parent.parent / "BertExtension/artifacts/models"
SIZES = {"dev": 34521, "test": 86830}
ATOL = 1e-12


def verify():
    with (HERE / "metrics_test.csv").open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    ids = {row["model_id"] for row in rows}
    if len(rows) != 15 or len(ids) != 15:
        raise ValueError("Ожидалось 15 разных моделей")

    diffs = {}
    matrices = 0
    with np.load(HERE / "metrics.npz", allow_pickle=False) as data:
        expected = {f"y_{part}" for part in SIZES} | {f"{part}__{name}" for name in ids for part in SIZES}
        if set(data.files) != expected or len(data.files) != len(expected):
            raise ValueError("Состав архива не соответствует таблице")
        for part, size in SIZES.items():
            y = data[f"y_{part}"]
            if y.dtype != np.uint8 or y.shape != (size,) or np.unique(y).tolist() != [0, 1, 2]:
                raise ValueError(f"Некорректная разметка {part}")
            binary = y[:, None] == np.arange(3)
            for row in rows:
                name = row["model_id"]
                p = data[f"{part}__{name}"]
                if p.shape != (size, 3) or not np.all((0 <= p) & (p <= 1)) or not np.allclose(p.sum(1), 1):
                    raise ValueError(f"Некорректные вероятности {part} {name}")
                pred = p.argmax(axis=1)
                scores = {
                    "accuracy": accuracy_score(y, pred),
                    "macro_f1": f1_score(y, pred, average="macro"),
                    "weighted_f1": f1_score(y, pred, average="weighted"),
                }
                if part == "test":
                    scores["pr_auc_macro_ovr"] = average_precision_score(binary, p, average="macro")
                    scores["roc_auc_macro_ovr"] = roc_auc_score(binary, p, average="macro")
                for metric, score in scores.items():
                    column = "val_" + metric if part == "dev" else metric
                    diffs[name, column] = abs(score - float(row[column]))

                meta = MODELS / name / "model_meta.json"
                if meta.is_file():
                    section = "val_metrics" if part == "dev" else "test_metrics"
                    reference = json.loads(meta.read_text(encoding="utf-8"))[section]["confusion_matrix"]
                    if not np.array_equal(confusion_matrix(y, pred, labels=[0, 1, 2]), reference):
                        raise ValueError(f"Расхождение матрицы ошибок {part} {name}")
                    matrices += 1

    if not np.isfinite(list(diffs.values())).all():
        raise ValueError("В метриках есть NaN или бесконечность")
    worst = max(diffs, key=diffs.get)
    print(f"Моделей {len(ids)}, метрик {len(diffs)}, сверено матриц ошибок {matrices}/30")
    print(f"Максимальное абсолютное отклонение от CSV {diffs[worst]:.3g}")
    if diffs[worst] > ATOL:
        raise ValueError(f"Превышен допуск {ATOL:g} для {worst}")


if __name__ == "__main__":
    verify()
