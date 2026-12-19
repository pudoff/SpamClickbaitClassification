# Проверка результатов 15 моделей

В `metrics.npz` сохранены метки и вероятности для всех примеров dev и test декабрьской серии `BertExtension`. Комплект позволяет пересчитать метрики без обучения, весов и доступа к сети. В нём нет текстов сообщений, данных fit и объектов pickle.

## Запуск проверки

Из каталога `replay` выполните команду в окружении с NumPy и scikit-learn. Проверено с Python 3.12.10, NumPy 2.3.5 и scikit-learn 1.8.0.

```bash
python verify.py
```

Скрипт сопоставляет с `metrics_test.csv` 120 значений. На dev и test проверяются Accuracy, macro-F1 и weighted-F1. На test дополнительно проверяются усреднённые по трём классам average precision и ROC-AUC по схеме «один против остальных». Колонка `pr_auc_macro_ovr` содержит именно average precision. Префикс `val_` обозначает dev. Допуск абсолютной ошибки равен `1e-12`. При расхождении скрипт завершается с ошибкой.

При наличии `BertExtension/artifacts/models/<model_id>/model_meta.json` в проекте скрипт также сверяет матрицы ошибок на dev и test. Строки соответствуют истинным меткам, столбцы — прогнозам. Для отдельной копии каталога `replay` ожидаемо сообщение `0/30` о числе сверенных матриц. В проекте проверены 30 из 30 матриц, максимальное абсолютное отклонение от CSV равно нулю.

## Происхождение и порядок строк

- Эталон `metrics_test.csv` скопирован из `BertExtension/results/metrics_test.csv`.
- Метки взяты из локального `Datasets/outputs/validation/2_RNN_CNN_LR/split/manifest.csv`. Для каждой части выбраны строки с соответствующим `partition`, сохранён исходный порядок `prepared_row`. Это нумерация очищенной таблицы до разделения. Проверены последовательность индексов, размеры, частоты классов и отсутствие пересечений нормализованных групп между fit, dev и test.
- Сводка `summary.json` из того же каталога полностью совпадает с разделом `split` в `BertExtension/artifacts/data/split_summary.json`. Протокол `grouped-fit-dev-test-macro-v1`, seed 42, идентификатор разбиения `8fcc58bc420af8aed5a8d3b514aafc8bcb6c70188ab60b0a97e8fc16cd563acd`. При его вычислении учитываются порядок подготовленных строк, метки, нормализованные тексты и назначение частей.
- В `BertExtension/prepare_data.py` функция `get_part` сохраняет этот же порядок строк внутри каждой части. Матрицы взяты из `BertExtension/artifacts/models/<model_id>/{dev,test}_proba.npy`. После упаковки каждая матрица сверена с исходной побайтово.

Архив содержит 32 массива. `y_dev` и `y_test` имеют тип `uint8`, длины 34 521 и 86 830 соответственно. Для каждого `model_id` из CSV есть `dev__<model_id>` и `test__<model_id>` размера `(N, 3)`. Столбцы идут в порядке 0 — обычное сообщение, 1 — спам, 2 — кликбейт. Для `bert_manual`, `bert_hf`, `hybrid_bigru` и `char_cnn` сохранён исходный `float32`, для девяти TF-IDF/LR и двух ансамблей — `float64`.

## Пример пересчёта

```python
import numpy as np
from sklearn.metrics import confusion_matrix, f1_score

with np.load("metrics.npz", allow_pickle=False) as data:
    y = data["y_test"]
    pred = data["test__ensemble_extended"].argmax(axis=1)
    print(f1_score(y, pred, average="macro"))  # 0.8647787177141836
    print(confusion_matrix(y, pred, labels=[0, 1, 2]))
```

Для нового подбора весов используйте только ключи `dev__*` и `y_dev`. Оценку на test проводите после фиксации весов.

Размер `metrics.npz` составляет 35 586 331 байт. SHA-256 архива `b459875db1af93c87ce9c5378f320d48e75138e541618151753bedbc8b826493`.
