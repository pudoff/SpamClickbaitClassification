# FinalProject — итоговые материалы курса «Интеграция ИИ в разработку»

Новые материалы итоговой защиты проекта **SpamClickbaitClassification**
(команда «Великолепная четвёрка»). Материалы включают демонстрационный пайплайн и документы; реализация API и бота находится в `inference-api/`.

## Состав

| Путь | Что это |
|---|---|
| `README.md` | этот файл: навигация и инструкции запуска |
| `demo/` | Python-пакет демонстрационного пайплайна (данные, валидация, сплит, модели, политика, дрейф) |
| `data/demo_sample.csv` | стратифицированная выборка 15 000 строк из `Datasets/df.csv` для ноутбука/Colab |
| `experiments/run_experiments.py` | скрипт серии экспериментов E0–E4 + дрейф-тест, трекинг в MLflow |
| `experiments/EXPERIMENTS.md` | протокол и результаты экспериментов с выводами |
| `experiments/results/` | JSON/CSV/PNG результаты последнего запуска |
| `experiments/mlflow.db` | локальное хранилище MLflow (sqlite, как в Datasets/outputs/mlflow.db) |
| `notebooks/demo_solution.ipynb` | самодостаточный демонстрационный ноутбук для локального запуска и Colab; предобработка синхронизируется с demo/data.py |
| `tests/test_pipeline.py` | pytest-тесты демонстрационного пайплайна |
| `docs/ARCHITECTURE.md` | архитектура: реализовано сейчас + целевая схема, обоснование решений |
| `docs/API_CONTRACT.md` | контракт текущего текстового API и целевого аудио-API |
| `docs/DATA_VALIDATION.md` | валидация данных, найденные проблемы и риски |
| `docs/TEST_PLAN.md` | тест-план: уровни, сценарии, ворота качества, найденные проблемы |
| `docs/DEPLOYMENT.md` | деплой и контейнеризация + честный учебный маршрут запуска |
| `docs/MONITORING.md` | план мониторинга: метрики, ≥3 аллерта, действия при отклонениях |
| `report/Отчёт_итоговый_проект.docx` | отчёт 5–7 страниц |
| `presentation/Защита_SpamClickbaitClassification.pptx` | презентация 14 слайдов |
| `speech/Выступление_5_минут.md` | текст выступления на 5 минут |

Опорные материалы проекта (не изменялись): корневой `README.md`, `MODEL_CARD.md`,
`inference-api/` (FastAPI-сервис, Dockerfile, тесты API/ASR и бота), `Datasets/` (ноутбуки, EDA,
скрипты очистки/сплитов), `ConceptAndArchitecture/после ревью/.../v2/` (концепт,
архитектура, OpenAPI-контракт, MLOps-профиль).

## Быстрый запуск (локально, Windows)

**P03, 19.11.2026:** предобработка в `demo/data.py` и ноутбуке переведена на pandas
(`demo-pandas-v2`); добавлены удаление повторяющихся фрагментов и проверка минимум
трёх русских слов. CSV-адаптер отвечает только за восстановление структуры;
фильтрация, нормализация и глобальная дедупликация выполняются в DataFrame.
Подробности — `docs/DATA_VALIDATION.md`. Прежние результаты серии в experiments/results относятся к demo-clean-v1.
Новые запуски фиксируют demo-pandas-v2; старые метрики не переносятся на новый протокол.
Исходная `data/demo_sample.csv` сохранена: из её 15 000 записей новый загрузчик
оставляет 14 689. При обновлении выборки в P07 этот объём и метрики нужно пересчитать.

Используется `.venv` на Python 3.12. Из корня установите зависимости:

```powershell
.\.venv\Scripts\python.exe -m pip install -r inference-api/requirements-dev.txt
.\.venv\Scripts\python.exe -m pip install -r FinalProject/requirements-demo.txt
```

Для аудиотестов нужны `ffmpeg` и `ffprobe`: в системном PATH или в `.venv/Scripts`.
На текущем компьютере они установлены локально в `.venv/Scripts`.
Команды запуска:

```powershell
# 1. Все локальные проверки: API, ASR, бот и демо
.\.venv\Scripts\python.exe tools/test_local.py

# 2. Серия экспериментов E0–E4 + дрейф (~10–15 мин, CPU, 60 тыс. строк)
.\.venv\Scripts\python.exe FinalProject\experiments\run_experiments.py

# 3. Откройте FinalProject/notebooks/demo_solution.ipynb в VS Code
# и выберите ядро .venv (Python 3.12), затем выполните все ячейки.
```

Результаты экспериментов: `FinalProject/experiments/results/` и MLflow UI:

```powershell
.\.venv\Scripts\python.exe -m mlflow ui --backend-store-uri sqlite:///FinalProject/experiments/mlflow.db --port 5000
# http://localhost:5000
```

## Запуск в Colab

1. Откройте `notebooks/demo_solution.ipynb` в Google Colab.
2. Загрузите `data/demo_sample.csv` (ячейка загрузки предлагает `files.upload()`),
   либо ноутбук автоматически найдёт его в репозитории при локальном запуске.
3. Выполните все ячейки: установка зависимостей в Colab выполняется первой ячейкой.

Полный датасет `Datasets/df.csv` (~380 МБ, Git LFS) для Colab не требуется:
демо работает на репрезентативной выборке 15 000 строк.

## Демонстрация сервиса (существующая часть проекта)

```powershell
docker compose up -d --build inference-api   # нужен комплект моделей, см. inference-api/README.md
# Swagger: http://localhost:8000/docs
```

Без Docker и без весов ансамбля минимальный сценарий «обучение → API → запрос»
показан в ноутбуке (FastAPI + TestClient, по образцу практики В12 курса).

## Синхронизация кода ноутбука

Изменяйте предобработку в `demo/data.py`, затем выполняйте:

```powershell
.\.venv\Scripts\python.exe FinalProject/tools/sync_notebook_data.py
.\.venv\Scripts\python.exe FinalProject/tools/sync_notebook_data.py --check
```

Команда генерации очищает устаревшие outputs; после неё выполните ноутбук заново.
CSV читается порциями, но конфликты и дубли удаляются глобально. Для `max_rows`
возвращается ровно указанное число записей, если их достаточно после очистки.
Предобработка рабочего ансамбля в `inference-api/app/text.py` этим изменением не меняется.

## Проверено 05.12.2026

167 тестов и 15 под-тестов API/ASR/бота/демо прошли. Ноутбук выполнен целиком: 10 кодовых ячеек, 14 689 записей после очистки. Отчёт и область проверки: [verification.md](../Reviews/2026-12-05/local-test-fixes/verification.md).
