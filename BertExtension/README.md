# BertExtension

Независимое расширение проекта. Существующие файлы репозитория не изменяются и не удаляются. Можно пользоваться базовым проектом отдельно или запускать этот каталог.

## Что добавлено

- Полный корпус `Datasets/df.csv`: очистка существующими правилами и единый grouped fit/dev/test 72/8/20, seed=42.
- Девять конфигураций TF-IDF + LogisticRegression: baseline, exp1–exp5 и три демо-варианта word-only, char-only, weighted union.
- Существующие архитектуры hybrid BiGRU + attention + char-CNN и отдельная char-CNN, переобученные на том же split.
- Ручной fine-tuning `cointegrated/rubert-tiny2` по разделу 4 семинара: `AutoModel → [CLS] → Linear(312,3)`, AdamW, пять эпох, лучший чекпойнт по dev macro-F1.
- Hugging Face по разделу 7: `AutoModelForSequenceClassification`, `DataCollatorWithPadding`, `Trainer`, сохранение и `pipeline`.
- Legacy и расширенный ансамбли, веса на dev; выбор модели для бота по dev macro-F1.
- Accuracy, macro/weighted-F1, PR-AUC macro one-vs-rest, ROC-AUC macro one-vs-rest, метрики классов, матрицы ошибок, PR-кривые, примеры ошибок и графики.

## Установка

Из корня скопированного проекта:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r BertExtension\requirements.txt
```

В Linux используйте `.venv/bin/python`. При наличии CUDA можно установить подходящую сборку PyTorch вместо CPU.

## Полный запуск

Команды выполняются из корня проекта. Каждая завершённая модель сохраняет `dev_proba.npy`, `test_proba.npy`, чекпойнт и `model_meta.json`; повторный запуск пропускает готовые модели. Нейросети также сохраняют `last.pt` для продолжения после прерывания.

```powershell
.\.venv\Scripts\python.exe BertExtension\prepare_data.py
.\.venv\Scripts\python.exe BertExtension\train_classical.py
.\.venv\Scripts\python.exe BertExtension\train_neural.py
.\.venv\Scripts\python.exe BertExtension\train_bert_manual.py
.\.venv\Scripts\python.exe BertExtension\train_bert_hf.py
.\.venv\Scripts\python.exe BertExtension\build_ensembles.py
.\.venv\Scripts\python.exe BertExtension\evaluate.py
```

Полный CPU-запуск длителен: сотни тысяч примеров, две нейросети и два независимых fine-tuning BERT. Для отдельных LR:

```powershell
.\.venv\Scripts\python.exe BertExtension\train_classical.py --configs exp4 exp5
```

## Инференс для бота

Основной API использует отдельный [экспорт ensemble_extended](../inference-api/README.md#1-подготовить-комплект-ансамбля). Сервису достаточно каталога `inference-api/models/ensemble_extended/`. Для сравнения с исследовательской версией ниже приведены команды исходного CLI. Зависимости обучения устанавливайте в отдельное окружение.

После `build_ensembles.py` файл `artifacts/models/selection.json` содержит победителя, выбранного только по dev:

```powershell
.\.venv\Scripts\python.exe BertExtension\predict.py --text "Срочно получите ваш приз" "Совещание завтра в десять"
```

Можно указать конкретную модель:

```powershell
.\.venv\Scripts\python.exe BertExtension\predict.py --model bert_hf --text "Вы не поверите, что случилось"
```

## Проверки

```powershell
.\.venv\Scripts\python.exe -m pytest -q BertExtension\test_extension.py
.\.venv\Scripts\python.exe -m py_compile BertExtension\*.py
```

`smoke_hf.py` — необязательная короткая проверка `Trainer → save → pipeline` на 66 синтетических строках; временные веса после неё удаляются.

## Результаты

- `REPORT.md` — итоговый анализ и обоснование выбора.
- `results/metrics_test.csv` — сравнение моделей на общем test.
- `results/per_class_test.csv` — precision/recall/F1/AP/ROC-AUC по классам.
- `results/confusion_pairs.csv` — частоты всех направлений ошибок.
- `results/error_examples.csv` — текст, истина, прогноз, вероятности и гипотеза причины.
- `results/figures/` — наглядные графики и матрицы.
- `NEW_FILES.md` — перечень добавленных файлов и исходные модули, на которых они основаны.

PR-AUC здесь — среднее одно-vs-rest average precision по трём классам с равными весами (`macro OvR`). Для multiclass ROC-AUC приведён дополнительно тем же способом.
