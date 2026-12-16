# Новые файлы расширения

Все существующие файлы базового проекта оставлены неизменными. Расширение находится в `BertExtension/`.

## Код, ноутбук и документация

| Файл | Назначение |
|---|---|
| `bert_finetuning_extension.ipynb` | Демонстрационный notebook по разделам 4–7 |
| `bert_utils.py` | Динамический padding и батчевый инференс |
| `build_ensembles.py` | Веса ансамблей и выбор модели по dev |
| `config.py` | Пути, классы, seed и настройки BERT |
| `create_notebook.py` | Генератор нового notebook |
| `evaluate.py` | Метрики, ошибки, графики и REPORT.md |
| `LEGACY_REVIEW.md` | Что скорректировать в старой версии, без правок |
| `metrics.py` | Единые метрики и PR-AUC macro OvR |
| `models.py` | BiGRU, char-CNN и ручная BERT-голова |
| `predict.py` | Инференс любой или выбранной модели |
| `prepare_data.py` | Очистка и воспроизведение общего grouped split |
| `README.md` | Установка, полный запуск и инференс |
| `REPORT.md` | Итоговый отчёт с реальными результатами |
| `requirements.txt` | Зафиксированные версии библиотек |
| `smoke_hf.py` | Мини-проверка Trainer и pipeline |
| `test_extension.py` | Unit/smoke-тесты |
| `train_bert_hf.py` | Trainer, готовые классы HF и pipeline |
| `train_bert_manual.py` | Ручной fine-tuning по разделу 4 семинара |
| `train_classical.py` | Девять конфигураций TF-IDF/LR |
| `train_neural.py` | Полное обучение BiGRU и char-CNN с resume |
| `validate.py` | Проверка артефактов и этот список |

## Данные и результаты

- `artifacts/data/split_summary.json`, `class_counts.csv` — источник, классы, объёмы, отсутствие пересечений.
- `artifacts/data/splits.pkl` и `encoded_8fcc58bc420a/` — общий split и кэш кодирования (большие локальные файлы).
- `artifacts/models/<model>/model_meta.json` — настройки, лучшая эпоха, val/test метрики.
- `artifacts/models/<model>/dev_proba.npy`, `test_proba.npy` — вероятности на одном split.
- `artifacts/models/selection.json` — модель для бота по dev.
- `artifacts/models/bert_hf/final/` — сохранённые model/tokenizer для `pipeline`.
- `results/metrics_test.csv`, `per_class_test.csv`, `confusion_pairs.csv`, `error_examples.csv`.
- `results/figures/` — шесть итоговых графиков.
- `results/code_manifest.json` — SHA-256 новых исходных файлов.
- `artifacts/*.log` — журналы фактического обучения.

Каталог `artifacts/hf_cache/` не относится к созданному коду: он уже присутствовал в исходной копии и использован как локальный кэш rubert-tiny2.
