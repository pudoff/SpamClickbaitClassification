"""Сводные метрики, профессиональные графики, ошибки и итоговый Markdown-отчёт."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import precision_recall_curve

from config import FIGURES_DIR, LABEL_NAMES, LABELS, MODELS_DIR, RESULTS_DIR
from metrics import classification_metrics
from prepare_data import get_part, load_splits

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.titleweight": "bold"})
sns.set_theme(style="whitegrid", font="DejaVu Sans")


def format_integer(value) -> str:
    return f"{int(value):,}".replace(",", " ")


def markdown_table(frame: pd.DataFrame) -> str:
    columns = [str(column) for column in frame.columns]
    rows = ["| " + " | ".join(columns) + " |", "|" + "|".join(["---"] * len(columns)) + "|"]
    for row in frame.itertuples(index=False, name=None):
        rows.append("| " + " | ".join(" ".join(str(value).split()).replace("|", "\\|") for value in row) + " |")
    return "\n".join(rows)


def collect(frame):
    _, _, y_dev = get_part(frame, "dev")
    _, _, y_test = get_part(frame, "test")
    models = []
    for directory in sorted(MODELS_DIR.iterdir()):
        meta_path = directory / "model_meta.json"
        if not meta_path.exists() or not (directory / "test_proba.npy").exists():
            continue
        metadata = json.loads(meta_path.read_text(encoding="utf-8"))
        dev_proba = np.load(directory / "dev_proba.npy")
        test_proba = np.load(directory / "test_proba.npy")
        val_metrics = classification_metrics(y_dev, dev_proba)
        test_metrics = classification_metrics(y_test, test_proba)
        models.append({"id": directory.name, "dir": directory, "meta": metadata, "dev": dev_proba, "test": test_proba, "val": val_metrics, "test_metrics": test_metrics})
    if not models:
        raise RuntimeError("Нет завершённых моделей")
    return models


def save_tables(models):
    rows, class_rows, pair_rows = [], [], []
    for model in models:
        val, test = model["val"], model["test_metrics"]
        rows.append({
            "model_id": model["id"], "model": model["meta"]["title"], "family": model["meta"]["family"],
            "best_epoch": model["meta"].get("best_epoch"),
            "val_accuracy": val["accuracy"], "val_macro_f1": val["macro_f1"], "val_weighted_f1": val["weighted_f1"],
            "accuracy": test["accuracy"], "macro_f1": test["macro_f1"], "weighted_f1": test["weighted_f1"],
            "pr_auc_macro_ovr": test["pr_auc_macro_ovr"], "roc_auc_macro_ovr": test["roc_auc_macro_ovr"],
        })
        for class_name, values in test["per_class"].items():
            class_rows.append({"model_id": model["id"], "model": model["meta"]["title"], "class": class_name, **values})
        matrix = np.asarray(test["confusion_matrix"])
        for true_label in LABELS:
            for pred_label in LABELS:
                if true_label != pred_label:
                    pair_rows.append({
                        "model_id": model["id"], "true_class": LABEL_NAMES[true_label],
                        "predicted_class": LABEL_NAMES[pred_label], "count": int(matrix[true_label, pred_label]),
                        "share_of_all_errors": float(matrix[true_label, pred_label] / max((matrix.sum()-np.trace(matrix)), 1)),
                    })
    pd.DataFrame(rows).sort_values("macro_f1", ascending=False).to_csv(RESULTS_DIR / "metrics_test.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(class_rows).to_csv(RESULTS_DIR / "per_class_test.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(pair_rows).to_csv(RESULTS_DIR / "confusion_pairs.csv", index=False, encoding="utf-8-sig")
    return pd.DataFrame(rows).sort_values("macro_f1", ascending=False), pd.DataFrame(class_rows), pd.DataFrame(pair_rows)


def plot_dataset(frame):
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.5))
    counts = frame.groupby(["partition", "label"]).size().unstack(fill_value=0).reindex(["fit", "dev", "test"])
    counts = counts.rename(columns=LABEL_NAMES)
    counts.plot(kind="bar", stacked=True, ax=axes[0], color=["#2A9D8F", "#E76F51", "#E9C46A"], width=0.72)
    axes[0].set_title("Общий grouped split: состав классов")
    axes[0].set_xlabel("Выборка")
    axes[0].set_ylabel("Число примеров")
    axes[0].tick_params(axis="x", rotation=0)
    axes[0].legend(title="Класс")
    for container in axes[0].containers:
        labels = [f"{bar.get_height():,.0f}" if bar.get_height() >= 10000 else "" for bar in container]
        axes[0].bar_label(container, labels=labels, fontsize=8, label_type="center")
    for index, total in enumerate(counts.sum(axis=1)):
        axes[0].text(index, total + 5000, f"{total:,.0f}", ha="center", fontweight="bold")
    axes[0].set_ylim(0, counts.sum(axis=1).max() * 1.08)
    lengths = frame["text"].str.len().clip(lower=1)
    bins = np.logspace(0, np.log10(lengths.max()), 70)
    for label, color in zip(LABELS, ["#2A9D8F", "#E76F51", "#E9C46A"], strict=True):
        values = lengths[frame.label.eq(label)]
        axes[1].hist(values, bins=bins, density=True, histtype="step", linewidth=2, label=LABEL_NAMES[label], color=color)
    axes[1].set_xscale("log")
    axes[1].set_title("Длина текстов по классам (плотность)")
    axes[1].set_xlabel("Символов, логарифмическая шкала")
    axes[1].set_ylabel("Плотность")
    axes[1].legend()
    fig.suptitle("Датасет: 433 371 очищенный пример, 3 класса", fontsize=15, fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "dataset_overview.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_comparison(metrics):
    ordered = metrics.sort_values("macro_f1", ascending=True)
    fig, ax = plt.subplots(figsize=(12, max(6, len(ordered) * 0.65)))
    y = np.arange(len(ordered))
    height = 0.19
    for offset, column, label, color in [
        (-1.5*height, "accuracy", "Accuracy", "#264653"),
        (-0.5*height, "macro_f1", "Macro-F1", "#2A9D8F"),
        (0.5*height, "weighted_f1", "Weighted-F1", "#E9C46A"),
        (1.5*height, "pr_auc_macro_ovr", "PR-AUC macro OvR", "#E76F51"),
    ]:
        bars = ax.barh(y + offset, ordered[column], height, label=label, color=color)
        ax.bar_label(bars, fmt="%.3f", padding=2, fontsize=7)
    ax.set_yticks(y, ordered["model_id"])
    ax.set_xlim(0, 1.08)
    ax.set_xlabel("Значение метрики на общем test")
    fig.suptitle("Сравнение всех переобученных моделей", fontsize=15, fontweight="bold", y=0.997)
    ax.legend(ncol=4, loc="lower center", bbox_to_anchor=(0.5, 1.005))
    fig.tight_layout(rect=(0, 0, 1, 0.965))
    fig.savefig(FIGURES_DIR / "model_comparison.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_per_class(class_rows):
    pivot = class_rows.pivot(index="model_id", columns="class", values="f1").reindex(columns=list(LABEL_NAMES.values()))
    fig, ax = plt.subplots(figsize=(9, max(5, len(pivot)*0.55)))
    sns.heatmap(pivot, annot=True, fmt=".3f", cmap="YlGnBu", vmin=0, vmax=1, linewidths=0.5, ax=ax)
    ax.set_title("F1 по классам на общем test")
    ax.set_xlabel("Класс")
    ax.set_ylabel("Модель")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "per_class_f1.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_confusions(models):
    columns = 3
    rows = int(np.ceil(len(models) / columns))
    fig, axes = plt.subplots(rows, columns, figsize=(15, 4.5 * rows), squeeze=False)
    for ax, model in zip(axes.flat, models, strict=False):
        matrix = np.asarray(model["test_metrics"]["confusion_matrix"], dtype=float)
        normalized = matrix / matrix.sum(axis=1, keepdims=True)
        sns.heatmap(normalized, annot=matrix.astype(int), fmt="d", cmap="Blues", cbar=False, xticklabels=list(LABEL_NAMES.values()), yticklabels=list(LABEL_NAMES.values()), ax=ax)
        ax.set_title(model["id"])
        ax.set_xlabel("Прогноз")
        ax.set_ylabel("Истинный класс")
    for ax in list(axes.flat)[len(models):]:
        ax.axis("off")
    fig.suptitle("Матрицы ошибок: цвет — доля внутри истинного класса, числа — объекты", fontsize=15, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.98))
    fig.savefig(FIGURES_DIR / "confusion_matrices.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_histories(models):
    available = [model for model in models if (model["dir"] / "history.csv").exists()]
    if not available:
        return
    fig, axes = plt.subplots(1, len(available), figsize=(5 * len(available), 4.2), squeeze=False)
    for ax, model in zip(axes[0], available, strict=True):
        history = pd.read_csv(model["dir"] / "history.csv")
        for numeric_column in ("epoch", "val_macro_f1", "eval_macro_f1", "macro_f1", "train_loss", "loss"):
            if numeric_column in history:
                history[numeric_column] = pd.to_numeric(history[numeric_column], errors="coerce")
        if "val_macro_f1" in history:
            ax.plot(history["epoch"], history["val_macro_f1"], marker="o", label="Dev macro-F1")
        elif "eval_macro_f1" in history:
            valid = history.dropna(subset=["eval_macro_f1"])
            ax.plot(valid["epoch"], valid["eval_macro_f1"], marker="o", label="Dev macro-F1")
        elif "macro_f1" in history:
            ax.plot(history["epoch"], history["macro_f1"], marker="o", label="Dev macro-F1")
        loss_column = "train_loss" if "train_loss" in history else "loss"
        if loss_column in history:
            loss_history = history.dropna(subset=[loss_column])
            ax2 = ax.twinx()
            ax2.plot(loss_history.get("epoch", loss_history.index + 1), loss_history[loss_column], color="#E76F51", alpha=0.65, label="Train loss")
            ax2.set_ylabel("Loss")
        ax.set_title(model["id"])
        ax.set_xlabel("Эпоха")
        ax.set_ylabel("Macro-F1")
        ax.set_ylim(0, 1)
        ax.legend(loc="lower right")
    fig.suptitle("Выбор эпохи по валидации", fontsize=15, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(FIGURES_DIR / "training_histories.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_pr_curve(selected, y_test):
    fig, ax = plt.subplots(figsize=(7.5, 6))
    for label, color in zip(LABELS, ["#2A9D8F", "#E76F51", "#E9C46A"], strict=True):
        binary = (y_test == label).astype(int)
        precision, recall, _ = precision_recall_curve(binary, selected["test"][:, label])
        ap = selected["test_metrics"]["pr_auc_per_class"][str(label)]
        ax.plot(recall, precision, linewidth=2, label=f"{LABEL_NAMES[label]}: AP={ap:.3f}", color=color)
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.set_title(f"One-vs-rest PR-кривые: {selected['id']}")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "pr_curves_selected.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def error_reason(text, true_label, pred_label):
    words = len(text.split())
    lowered = text.lower()
    notes = []
    if words <= 5:
        notes.append("очень короткий текст: мало контекста")
    if len(text) > 1000:
        notes.append("длинный текст: сигнал может быть усечён или размыт")
    if "http" in lowered or "www." in lowered:
        notes.append("ссылка может стать ложным признаком спама")
    pair = (true_label, pred_label)
    pair_notes = {
        (2, 0): "нейтральный заголовочный стиль без явной интриги; возможна неоднозначная исходная разметка",
        (0, 2): "вопрос, эмоциональность или заголовочная форма могут быть приняты за кликбейт",
        (1, 0): "рекламные/мошеннические маркеры слабы или похожи на обычный деловой текст",
        (0, 1): "коммерческая лексика, призыв к действию или контакты могут быть приняты за спам",
        (2, 1): "агрессивная интрига и призыв к действию пересекаются с рекламным стилем",
        (1, 2): "спам содержит заголовочную интригу, характерную также для кликбейта",
    }
    notes.append(pair_notes[pair])
    return "; ".join(notes) + ". Гипотеза по тексту, не доказанное причинное объяснение."


def save_errors(models, frame):
    test = frame.loc[frame.partition.eq("test"), ["text", "label"]].reset_index(drop=True)
    records = []
    for model in models:
        probabilities = model["test"]
        predictions = probabilities.argmax(axis=1)
        matrix = np.asarray(model["test_metrics"]["confusion_matrix"])
        pairs = [(i, j) for i in LABELS for j in LABELS if i != j]
        pairs.sort(key=lambda pair: matrix[pair[0], pair[1]], reverse=True)
        for true_label, pred_label in pairs:
            candidates = np.flatnonzero((test.label.to_numpy() == true_label) & (predictions == pred_label))
            if not len(candidates):
                continue
            # Три уверенные ошибки каждого частого направления: их полезно разбирать вручную.
            chosen = candidates[np.argsort(-probabilities[candidates, pred_label])[:3]]
            for index in chosen:
                records.append({
                    "model_id": model["id"], "test_row": int(index), "text": test.iloc[index]["text"],
                    "true_label": LABEL_NAMES[true_label], "predicted_label": LABEL_NAMES[pred_label],
                    "predicted_confidence": float(probabilities[index, pred_label]),
                    "true_class_probability": float(probabilities[index, true_label]),
                    "possible_reason": error_reason(test.iloc[index]["text"], true_label, pred_label),
                })
    errors = pd.DataFrame(records)
    errors.to_csv(RESULTS_DIR / "error_examples.csv", index=False, encoding="utf-8-sig")
    return errors


def write_report(summary, models, metrics, class_rows, pair_rows, errors):
    selection_path = MODELS_DIR / "selection.json"
    if selection_path.exists():
        selection = json.loads(selection_path.read_text(encoding="utf-8"))
    else:
        best = max(models, key=lambda model: model["val"]["macro_f1"])
        selection = {"model_id": best["id"], "title": best["meta"]["title"], "dev_macro_f1": best["val"]["macro_f1"], "selection_rule": "max dev macro-F1"}
    selected = next(model for model in models if model["id"] == selection["model_id"])
    split_rows = []
    for name in ("fit", "dev", "test"):
        part = summary["split"]["partitions"][name]
        split_rows.append({"Выборка": name, "Всего": part["rows"], "Обычное": part["class_counts"]["0"], "Спам": part["class_counts"]["1"], "Кликбейт": part["class_counts"]["2"], "Группы": part["groups"]})
    metric_view = metrics[["model_id", "val_macro_f1", "accuracy", "macro_f1", "weighted_f1", "pr_auc_macro_ovr", "roc_auc_macro_ovr"]].copy()
    metric_view.columns = ["Модель", "Val macro-F1", "Accuracy", "Macro-F1", "Weighted-F1", "PR-AUC macro OvR", "ROC-AUC macro OvR"]
    for column in metric_view.columns[1:]:
        metric_view[column] = metric_view[column].map(lambda value: f"{value:.4f}")
    best_pairs = pair_rows[pair_rows.model_id.eq(selected["id"])].sort_values("count", ascending=False).head(6).copy()
    best_pairs["share_of_all_errors"] = best_pairs["share_of_all_errors"].map(lambda value: f"{value:.1%}")
    best_pairs = best_pairs[["true_class", "predicted_class", "count", "share_of_all_errors"]]
    best_pairs.columns = ["Истинный", "Прогноз", "Ошибок", "Доля всех ошибок"]
    error_view = errors[errors.model_id.eq(selected["id"])].head(12)[["text", "true_label", "predicted_label", "predicted_confidence", "possible_reason"]].copy()
    error_view["text"] = error_view["text"].map(lambda text: str(text)[:280] + ("…" if len(str(text)) > 280 else ""))
    error_view["predicted_confidence"] = error_view["predicted_confidence"].map(lambda value: f"{value:.3f}")
    error_view.columns = ["Текст", "Верный", "Прогноз", "Уверенность", "Возможная причина"]
    manual = next((model for model in models if model["id"] == "bert_manual"), None)
    manual_text = "Ручной BERT ещё не завершён." if manual is None else (
        f"Дообучались все embeddings, три encoder-слоя и `Linear(312,3)`; pooler не участвует. "
        f"Обучаемых параметров: **{format_integer(manual['meta']['trainable_parameters'])}**, головы: **{format_integer(manual['meta']['head_parameters'])}**. "
        f"Лучшая эпоха: **{manual['meta']['best_epoch']}**. Среднее |ΔW_Q| первого слоя: **{manual['meta']['query_weight_mean_absolute_change']:.8f}**."
    )
    hf = next((model for model in models if model["id"] == "bert_hf"), None)
    hf_text = "Hugging Face BERT ещё не завершён." if hf is None else (
        f"В варианте Hugging Face обучаемых параметров: **{format_integer(hf['meta']['trainable_parameters'])}**. "
        f"{hf['meta']['fine_tuned_parameters']} Лучшая эпоха: **{hf['meta']['best_epoch']}**."
    )
    if selection.get("components"):
        selection_details = "Состав выбранного ансамбля: " + ", ".join(
            f"`{component}` × **{weight:.1f}**"
            for component, weight in zip(selection["components"], selection["weights"], strict=True)
        ) + "."
    else:
        selection_details = "Выбрана одиночная модель; дополнительные веса ансамбля не используются."
    if selection.get("components") and any(weight == 0 for weight in selection["weights"]):
        selection_details += " Компоненты с нулевым весом фактически не участвуют в итоговом предсказании."
    epoch_rows = []
    for model in models:
        if model["id"] not in {"hybrid_bigru", "char_cnn", "bert_manual", "bert_hf"}:
            continue
        history = pd.read_csv(model["dir"] / "history.csv")
        metric_column = next(column for column in ("val_macro_f1", "macro_f1", "eval_macro_f1") if column in history)
        for _, row in history.dropna(subset=[metric_column]).iterrows():
            epoch = int(round(float(row["epoch"])))
            epoch_rows.append({
                "Модель": model["id"],
                "Эпоха": epoch,
                "Dev macro-F1": f"{float(row[metric_column]):.4f}",
                "Выбрана": "да" if epoch == int(round(float(model["meta"]["best_epoch"]))) else "нет",
            })
    epoch_table = markdown_table(pd.DataFrame(epoch_rows))
    report = f"""# Расширение SpamClickbaitClassification: общий split, нейросети и BERT

## 1. Данные

Источник: `Datasets/df.csv`, SHA-256 `{summary['source']['sha256']}`. Это объединение примерно восьми корпусов Kaggle; преимущественно англоязычные источники машинно переведены на русский `Helsinki-NLP/opus-mt-en-ru`. Язык итогового корпуса преимущественно русский, с латиницей и смешанными фрагментами. Классы: `0 — Обычное`, `1 — Спам`, `2 — Кликбейт`.

До очистки: 641 737 записей с допустимыми метками; обычные — 370 272, спам — 157 100, кликбейт — 114 365. После фильтрации, дедупликации и удаления точечных конфликтов: 433 371 запись; обычные — {format_integer(summary['prepared_class_counts']['0'])}, спам — {format_integer(summary['prepared_class_counts']['1'])}, кликбейт — {format_integer(summary['prepared_class_counts']['2'])}.

{markdown_table(pd.DataFrame(split_rows))}

Протокол `{summary['split']['protocol']}`, seed=42, split_id `{summary['split']['split_id']}`. Дубликаты нормализованного текста удерживаются в одной выборке. Пересечения fit/dev, fit/test, dev/test равны нулю. TF-IDF, словари, модели и веса строятся только на fit/dev; test не используется для выбора.

![Состав и длины](results/figures/dataset_overview.png)

## 2. Модели и выбор по валидации

Переобучены девять конфигураций TF-IDF/LR (baseline, exp1–exp5 и три demo), hybrid BiGRU + attention + char-CNN, отдельная char-CNN, ручной BERT и Hugging Face BERT. Старые сохранённые веса нейросетей отсутствовали, а старые LR обучались на другом split; поэтому исторические числа не смешиваются с новым test.

{manual_text}

{hf_text}

Ручной цикл повторяет раздел 4 семинара: динамический padding, max_length=128, AdamW, lr=3e-5, CrossEntropyLoss по логитам, пять эпох и лучший чекпойнт по dev macro-F1. Вариант раздела 7 использует `AutoModelForSequenceClassification`, `DataCollatorWithPadding`, `Trainer`, `load_best_model_at_end=True`, сохранение в `final/` и проверку через `pipeline`.

{epoch_table}

**Модель для бота:** `{selection['model_id']}` — {selection['title']}; dev macro-F1 **{selection['dev_macro_f1']:.4f}**. Правило: {selection['selection_rule']}. Для ансамблей веса выбраны на dev сеткой 0.1. Это выбор по валидации, а не по итоговому test.

{selection_details}

![История обучения](results/figures/training_histories.png)

## 3. Сравнение на одном test

PR-AUC — macro one-vs-rest average precision с равным весом трёх классов; дополнительно сохранены AP каждого класса. ROC-AUC также macro one-vs-rest, хотя для multiclass он не обязателен. Все вероятности в исходном порядке классов 0/1/2.

{markdown_table(metric_view)}

![Сравнение моделей](results/figures/model_comparison.png)

![F1 по классам](results/figures/per_class_f1.png)

## 4. Матрицы и характерные ошибки

Строки матрицы — истинные классы, столбцы — прогнозы; цвет нормирован по строке, подписи — абсолютные числа.

![Матрицы ошибок](results/figures/confusion_matrices.png)

Для выбранной модели наиболее частые направления ошибок:

{markdown_table(best_pairs)}

![PR-кривые выбранной модели](results/figures/pr_curves_selected.png)

### Примеры ошибок выбранной модели

Причины ниже — проверяемые гипотезы по тексту и направлению ошибки, а не доказанная атрибуция модели. Полный набор примеров для каждой модели: `results/error_examples.csv`.

{markdown_table(error_view)}

## 5. Ограничения

- Одинаковые нормализованные тексты разделены, но близкие парафразы и общие шаблоны могут остаться в разных частях.
- Машинный перевод, разные исходные источники и жанры ограничивают перенос на естественные голосовые Telegram.
- BERT обрезает тексты после 128 WordPiece-токенов; BiGRU/char-CNN используют максимум 256 элементов.
- Confidence без отдельной калибровки не является гарантированной вероятностью правильности.
- Старые отчёты описывают другие split и не служат доказательством новых метрик.

Все машинные таблицы находятся в `results/metrics_test.csv`, `results/per_class_test.csv`, `results/confusion_pairs.csv`; инференс выбранной модели — `python predict.py --text "..."`.
"""
    (Path(__file__).resolve().parent / "REPORT.md").write_text(report, encoding="utf-8")


def main():
    frame, summary = load_splits()
    _, _, y_test = get_part(frame, "test")
    models = collect(frame)
    metrics, class_rows, pair_rows = save_tables(models)
    plot_dataset(frame)
    plot_comparison(metrics)
    plot_per_class(class_rows)
    plot_confusions(models)
    plot_histories(models)
    selection_path = MODELS_DIR / "selection.json"
    selected_id = json.loads(selection_path.read_text(encoding="utf-8"))["model_id"] if selection_path.exists() else max(models, key=lambda model: model["val"]["macro_f1"])["id"]
    selected = next(model for model in models if model["id"] == selected_id)
    plot_pr_curve(selected, y_test)
    errors = save_errors(models, frame)
    write_report(summary, models, metrics, class_rows, pair_rows, errors)
    print(f"Готово: {len(models)} моделей; отчёт BertExtension/REPORT.md", flush=True)


if __name__ == "__main__":
    main()
