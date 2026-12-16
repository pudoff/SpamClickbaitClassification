"""Единые метрики multiclass-классификации для всех моделей."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    roc_auc_score,
)

from config import LABEL_NAMES, LABELS


def classification_metrics(y_true, probabilities) -> dict:
    y_true = np.asarray(y_true, dtype=int)
    probabilities = np.asarray(probabilities, dtype=float)
    if probabilities.ndim != 2 or probabilities.shape != (len(y_true), len(LABELS)):
        raise ValueError(f"Ожидалась матрица [n, 3], получено {probabilities.shape}")
    if not np.all(np.isfinite(probabilities)):
        raise ValueError("Вероятности содержат NaN/inf")
    y_pred = probabilities.argmax(axis=1)
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=LABELS, average=None, zero_division=0
    )
    pr_auc = {}
    roc_auc = {}
    for label in LABELS:
        binary = (y_true == label).astype(int)
        pr_auc[str(label)] = float(average_precision_score(binary, probabilities[:, label]))
        roc_auc[str(label)] = float(roc_auc_score(binary, probabilities[:, label]))
    return {
        "n": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=LABELS, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, labels=LABELS, average="weighted", zero_division=0)),
        # Для трёх классов: macro one-vs-rest average precision, равный вес классов.
        "pr_auc_macro_ovr": float(np.mean(list(pr_auc.values()))),
        "roc_auc_macro_ovr": float(np.mean(list(roc_auc.values()))),
        "pr_auc_per_class": pr_auc,
        "roc_auc_per_class": roc_auc,
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=LABELS).tolist(),
        "per_class": {
            LABEL_NAMES[label]: {
                "precision": float(precision[index]),
                "recall": float(recall[index]),
                "f1": float(f1[index]),
                "support": int(support[index]),
                "pr_auc": pr_auc[str(label)],
                "roc_auc": roc_auc[str(label)],
            }
            for index, label in enumerate(LABELS)
        },
    }
