"""Создать новый демонстрационный notebook, не меняя исходные ноутбуки."""
import json
from pathlib import Path


def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text.splitlines(keepends=True)}


def code(text):
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": text.splitlines(keepends=True)}


cells = [
    md("# Spam/Clickbait: общий split и fine-tuning BERT\n\nНовый notebook по мотивам разделов 4–7 `seminar_bert_finetuning`. Исходные ноутбуки не изменяются. Запускать из каталога `BertExtension`; полное CPU-обучение занимает много часов."),
    md("## 1. Данные и единый split\n\nСуществующие правила фильтрации + grouped fit/dev/test. Одинаковые нормализованные тексты остаются в одной части."),
    code("from prepare_data import prepare_data\nframe, summary = prepare_data()\nprint(summary['split']['partitions'])"),
    md("## 2. Классические и существующие нейросетевые модели\n\nДевять конфигураций LR, hybrid BiGRU и char-CNN обучаются на том же fit; чекпойнты выбираются по dev macro-F1."),
    code("# В терминале из корня проекта:\n# .venv/Scripts/python.exe BertExtension/train_classical.py\n# .venv/Scripts/python.exe BertExtension/train_neural.py"),
    md("## 3. Fine-tuning BERT: своя голова и цикл\n\n`BertClassifier`: `AutoModel → last_hidden_state[:,0] → Linear(312,3)`. CrossEntropyLoss получает логиты. Дообучаются embeddings, все три encoder-слоя и голова; pooler не вызывается. AdamW, lr=3e-5, max_length=128, пять эпох, лучший чекпойнт по dev macro-F1."),
    code("import torch\nfrom transformers import AutoModel\nfrom models import BertClassifier\nfrom config import pretrained_path\nmodel = BertClassifier(AutoModel.from_pretrained(pretrained_path()))\nprint('Голова:', sum(p.numel() for p in model.head.parameters()))\nprint('Все обучаемые:', sum(p.numel() for p in model.parameters() if p.requires_grad))"),
    code("# Полный запуск из каталога BertExtension:\n# ../.venv/Scripts/python.exe train_bert_manual.py\n# После обучения history.csv содержит loss и dev macro-F1 каждой эпохи."),
    md("## 4. Метрики и ошибки\n\nПосле всех моделей выполняется `build_ensembles.py`, затем `evaluate.py`. Test используется только после фиксации чекпойнтов и весов."),
    code("# ../.venv/Scripts/python.exe build_ensembles.py\n# ../.venv/Scripts/python.exe evaluate.py"),
    md("## 5. Готовые классы Hugging Face\n\n`AutoModelForSequenceClassification`, `DataCollatorWithPadding`, `Trainer`, `TrainingArguments`; лучший чекпойнт по dev macro-F1; инференс через `pipeline`."),
    code("# ../.venv/Scripts/python.exe train_bert_hf.py\n# Сохранённая модель: artifacts/models/bert_hf/final"),
    code("from transformers import pipeline\nfrom pathlib import Path\nfinal = Path('artifacts/models/bert_hf/final')\nif (final / 'config.json').exists():\n    classifier = pipeline('text-classification', model=str(final), tokenizer=str(final), device=-1)\n    print(classifier('Совещание состоится завтра в десять.', truncation=True, max_length=128))"),
    md("## 6. Итоговое сравнение и инференс для бота"),
    code("import pandas as pd\nfrom pathlib import Path\npath = Path('results/metrics_test.csv')\nif path.exists():\n    display(pd.read_csv(path).round(4))"),
    code("# Из корня проекта:\n# .venv/Scripts/python.exe BertExtension/predict.py --text \"Ваш текст\""),
]
notebook = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python", "version": "3.12"}}, "nbformat": 4, "nbformat_minor": 5}
path = Path(__file__).resolve().parent / "bert_finetuning_extension.ipynb"
path.write_text(json.dumps(notebook, ensure_ascii=False, indent=1), encoding="utf-8")
print(path)
