"""Финальная проверка согласованности артефактов и генерация NEW_FILES.md."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from config import EXTENSION_DIR, FIGURES_DIR, MODELS_DIR, RESULTS_DIR
from prepare_data import load_splits

EXPECTED = [
    *[f"tfidf_{name}" for name in ("baseline", "exp1", "exp2", "exp3", "exp4", "exp5", "word_only", "char_only", "union_weighted")],
    "hybrid_bigru",
    "char_cnn",
    "bert_manual",
    "bert_hf",
    "ensemble_legacy",
    "ensemble_extended",
]
EXPECTED_FIGURES = [
    "dataset_overview.png",
    "model_comparison.png",
    "per_class_f1.png",
    "confusion_matrices.png",
    "training_histories.png",
    "pr_curves_selected.png",
]


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main():
    frame, summary = load_splits()
    assert summary["split"]["split_id"] == "8fcc58bc420af8aed5a8d3b514aafc8bcb6c70188ab60b0a97e8fc16cd563acd"
    assert len(frame) == 433371
    assert all(value == 0 for value in summary["split"]["overlapping_normalized_groups"].values())
    for model_id in EXPECTED:
        directory = MODELS_DIR / model_id
        metadata = json.loads((directory / "model_meta.json").read_text(encoding="utf-8"))
        for split, n in (("dev", 34521), ("test", 86830)):
            proba = np.load(directory / f"{split}_proba.npy")
            assert proba.shape == (n, 3), (model_id, split, proba.shape)
            assert np.isfinite(proba).all(), model_id
            assert np.allclose(proba.sum(axis=1), 1.0, atol=1e-5), model_id
            assert metadata["val_metrics" if split == "dev" else "test_metrics"]["n"] == n
    metrics = pd.read_csv(RESULTS_DIR / "metrics_test.csv")
    assert set(metrics.model_id) == set(EXPECTED)
    assert metrics[["accuracy", "macro_f1", "weighted_f1", "pr_auc_macro_ovr"]].notna().all().all()
    for name in EXPECTED_FIGURES:
        path = FIGURES_DIR / name
        assert path.stat().st_size > 10_000, name
    assert (EXTENSION_DIR / "REPORT.md").stat().st_size > 5_000
    notebook = json.loads((EXTENSION_DIR / "bert_finetuning_extension.ipynb").read_text(encoding="utf-8"))
    assert notebook["nbformat"] == 4 and len(notebook["cells"]) >= 10

    code_files = []
    for pattern in ("*.py", "*.md", "*.txt", "*.ipynb"):
        code_files.extend(EXTENSION_DIR.glob(pattern))
    code_files = sorted(set(code_files))
    manifest = {path.name: {"sha256": sha256(path), "bytes": path.stat().st_size} for path in code_files}
    (RESULTS_DIR / "code_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    lines = [
        "# Новые файлы расширения",
        "",
        "Все существующие файлы базового проекта оставлены неизменными. Расширение находится в `BertExtension/`.",
        "",
        "## Код, ноутбук и документация",
        "",
        "| Файл | Назначение |",
        "|---|---|",
    ]
    purposes = {
        "config.py": "Пути, классы, seed и настройки BERT",
        "prepare_data.py": "Очистка и воспроизведение общего grouped split",
        "metrics.py": "Единые метрики и PR-AUC macro OvR",
        "models.py": "BiGRU, char-CNN и ручная BERT-голова",
        "train_classical.py": "Девять конфигураций TF-IDF/LR",
        "train_neural.py": "Полное обучение BiGRU и char-CNN с resume",
        "bert_utils.py": "Динамический padding и батчевый инференс",
        "train_bert_manual.py": "Ручной fine-tuning по разделу 4 семинара",
        "train_bert_hf.py": "Trainer, готовые классы HF и pipeline",
        "build_ensembles.py": "Веса ансамблей и выбор модели по dev",
        "predict.py": "Инференс любой или выбранной модели",
        "evaluate.py": "Метрики, ошибки, графики и REPORT.md",
        "validate.py": "Проверка артефактов и этот список",
        "test_extension.py": "Unit/smoke-тесты",
        "smoke_hf.py": "Мини-проверка Trainer и pipeline",
        "create_notebook.py": "Генератор нового notebook",
        "bert_finetuning_extension.ipynb": "Демонстрационный notebook по разделам 4–7",
        "requirements.txt": "Зафиксированные версии библиотек",
        "README.md": "Установка, полный запуск и инференс",
        "REPORT.md": "Итоговый отчёт с реальными результатами",
        "LEGACY_REVIEW.md": "Что скорректировать в старой версии, без правок",
        "NEW_FILES.md": "Этот перечень",
    }
    for path in code_files:
        if path.name == "NEW_FILES.md":
            continue
        lines.append(f"| `{path.name}` | {purposes.get(path.name, 'Вспомогательный файл')} |")
    lines += [
        "",
        "## Данные и результаты",
        "",
        "- `artifacts/data/split_summary.json`, `class_counts.csv` — источник, классы, объёмы, отсутствие пересечений.",
        "- `artifacts/data/splits.pkl` и `encoded_8fcc58bc420a/` — общий split и кэш кодирования (большие локальные файлы).",
        "- `artifacts/models/<model>/model_meta.json` — настройки, лучшая эпоха, val/test метрики.",
        "- `artifacts/models/<model>/dev_proba.npy`, `test_proba.npy` — вероятности на одном split.",
        "- `artifacts/models/selection.json` — модель для бота по dev.",
        "- `artifacts/models/bert_hf/final/` — сохранённые model/tokenizer для `pipeline`.",
        "- `results/metrics_test.csv`, `per_class_test.csv`, `confusion_pairs.csv`, `error_examples.csv`.",
        "- `results/figures/` — шесть итоговых графиков.",
        "- `results/code_manifest.json` — SHA-256 новых исходных файлов.",
        "- `artifacts/*.log` — журналы фактического обучения.",
        "",
        "Каталог `artifacts/hf_cache/` не относится к созданному коду: он уже присутствовал в исходной копии и использован как локальный кэш rubert-tiny2.",
    ]
    (EXTENSION_DIR / "NEW_FILES.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"VALIDATION OK: {len(EXPECTED)} моделей, {len(EXPECTED_FIGURES)} графиков, split без пересечений")


if __name__ == "__main__":
    main()
