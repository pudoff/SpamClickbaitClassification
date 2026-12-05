"""Самодостаточная предобработка демо/Colab; не меняет нормализацию рабочего ансамбля."""

from __future__ import annotations

import csv
import re
from collections import Counter
from dataclasses import asdict, dataclass, field
from functools import lru_cache

import numpy as np
import pandas as pd

LABELS = (0, 1, 2)
LABEL_NAMES = {0: "normal", 1: "spam", 2: "clickbait"}
SEED = 42
PREPROCESSING_VERSION = "demo-pandas-v2"

_URL_RE = re.compile(r"(https?://\S+|www\.\S+)", re.IGNORECASE)
_HTML_RE = re.compile(r"<[^>]{1,200}>")
_NUM_RE = re.compile(r"\d+")
_WS_RE = re.compile(r"\s+")
_CYR_RE = re.compile(r"[А-Яа-яЁё]")
_CYR_WORD_RE = re.compile(r"[А-Яа-яЁё]+(?:[-‐‑][А-Яа-яЁё]+)*")
_TOKEN_EDGE_RE = re.compile(r"^[\W_]+|[\W_]+$")


def _normalize_column(texts: pd.Series) -> pd.Series:
    """Векторная нормализация; текстовые NA не превращаются в пропуски."""
    return (
        texts.astype("string")
        .fillna("")
        .str.lower()
        .str.replace("ё", "е", regex=False)
        .str.replace(_URL_RE, " url ", regex=True)
        .str.replace(_HTML_RE, " ", regex=True)
        .str.replace(_NUM_RE, " num ", regex=True)
        .str.replace(_WS_RE, " ", regex=True)
        .str.strip()
    )


def clean_text(text: str) -> str:
    """Скалярный эквивалент нормализации, применяемой к столбцу DataFrame."""
    text = str(text).lower().replace("ё", "е")
    text = _URL_RE.sub(" url ", text)
    text = _HTML_RE.sub(" ", text)
    text = _NUM_RE.sub(" num ", text)
    return _WS_RE.sub(" ", text).strip()


@lru_cache(maxsize=65536)
def _token_body(token: str) -> str:
    return _TOKEN_EDGE_RE.sub("", token)


@lru_cache(maxsize=65536)
def _token_key(token: str) -> str:
    return (_token_body(token) or token).casefold().replace("ё", "е")


def _inspect_text(text: str) -> tuple[str, int, int]:
    """Те же правила, что Datasets/scripts/dataset_filtering.inspect_text.

    Серии из четырёх одинаковых токенов удаляются целиком. Затем считаются
    отдельные слова на кириллице; ru/en и буквенно-цифровые токены не считаются.
    Реализация включается в самодостаточный ноутбук без импорта из репозитория.
    """
    if not isinstance(text, str):
        text = ""
    tokens = text.split()
    runs, fragments = [], 0
    start = 0
    while start < len(tokens):
        end = start + 1
        key = _token_key(tokens[start])
        while end < len(tokens) and _token_key(tokens[end]) == key:
            end += 1
        if end - start > 3:
            fragments += 1
        else:
            current = tokens[start:end]
            if runs and runs[-1][0] == key:
                current = runs.pop()[1] + current
            if len(current) > 3:
                fragments += 1
            else:
                runs.append((key, current))
        start = end
    kept = [token for _, run in runs for token in run]
    cleaned = " ".join(kept) if fragments else text
    words = sum(_CYR_WORD_RE.fullmatch(_token_body(token)) is not None for token in kept)
    return cleaned, words, fragments


def template_key(cleaned: str) -> str:
    """Группа шаблонов: числа после нормализации не разделяют одинаковые сообщения."""
    return _WS_RE.sub(" ", re.sub(r"\bnum\b", " ", cleaned)).strip()


@dataclass
class LoadReport:
    # n_lines — логические CSV-записи, а не физические строки многострочного поля.
    n_lines: int = 0
    n_parsed: int = 0
    skipped: Counter = field(default_factory=Counter)
    n_duplicates_removed: int = 0
    n_conflict_texts_removed: int = 0
    n_short_removed: int = 0
    n_recovered_records: int = 0
    n_conflict_rows_removed: int = 0
    n_rows_with_removed_repeats: int = 0
    n_removed_repeat_fragments: int = 0
    n_corrected_retained_rows: int = 0
    quality_reasons: Counter = field(default_factory=Counter)
    n_rows_before_sample: int = 0
    n_rows_selected: int = 0
    preprocessing_version: str = PREPROCESSING_VERSION

    def as_dict(self) -> dict:
        result = asdict(self)
        result["skipped"] = dict(self.skipped)
        result["quality_reasons"] = dict(self.quality_reasons)
        return result


def _prepare_chunk(records, report: LoadReport) -> pd.DataFrame:
    frame = pd.DataFrame(records, columns=["raw", "label"])
    header = frame["raw"].str.strip().str.lower().eq("text")
    report.skipped["embedded_header"] += int(header.sum())
    frame = frame.loc[~header].copy()
    labels = pd.to_numeric(frame["label"].str.strip(), errors="coerce")
    numeric = labels.notna() & np.isfinite(labels)
    report.skipped["no_integer_label"] += int((~numeric).sum())
    allowed = labels.isin(LABELS)
    report.skipped["invalid_label"] += int((numeric & ~allowed).sum())
    frame = frame.loc[allowed].copy()
    frame["label"] = labels.loc[allowed].astype("int64")
    if frame.empty:
        return pd.DataFrame(columns=["raw", "label", "clean"])
    inspected = pd.DataFrame(
        frame["raw"].map(_inspect_text).tolist(), index=frame.index, columns=["quality_text", "words", "fragments"]
    )
    frame = pd.concat([frame, inspected], axis=1)
    no_cyrillic = ~frame["quality_text"].str.contains(_CYR_RE, regex=True)
    too_short = frame["words"].lt(3)
    report.quality_reasons["no_cyrillic"] += int(no_cyrillic.sum())
    report.quality_reasons["fewer_than_3_cyrillic_words"] += int(too_short.sum())
    report.n_rows_with_removed_repeats += int(frame["fragments"].gt(0).sum())
    report.n_removed_repeat_fragments += int(frame["fragments"].sum())
    keep = ~(no_cyrillic | too_short)
    report.n_short_removed += int((~keep).sum())
    report.n_corrected_retained_rows += int((keep & frame["fragments"].gt(0)).sum())
    frame = frame.loc[keep].copy()
    report.n_parsed += len(frame)
    frame["clean"] = _normalize_column(frame["quality_text"])
    return frame[["raw", "label", "clean"]]


def load_dataset(path, max_rows: int | None = None, seed: int = SEED, chunksize: int = 50_000):
    """CSV → DataFrame: качество → нормализация → глобальные конфликты/дубли → выборка.

    csv.reader восстанавливает структуру (включая multiline, BOM и ';'), а не
    фильтрует данные. chunksize ограничивает порцию предобработки; дедупликация
    и конфликтующие метки проверяются по всему файлу, независимо от границ порций.
    Возвращает исходные тексты, очищенные тексты, целые метки и отчёт счётчиков.
    """
    if not isinstance(chunksize, int) or isinstance(chunksize, bool) or chunksize < 1:
        raise ValueError("chunksize должен быть положительным целым числом")
    if max_rows is not None and (not isinstance(max_rows, int) or isinstance(max_rows, bool) or max_rows < 0):
        raise ValueError("max_rows должен быть неотрицательным целым числом")
    report = LoadReport()
    frames, records = [], []
    with open(path, encoding="utf-8-sig", newline="") as stream:
        for row in csv.reader(stream):
            report.n_lines += 1
            if len(row) == 1 and ";" in row[0]:
                row = row[0].rsplit(";", 1)
                report.n_recovered_records += 1
            if len(row) != 2:
                report.skipped["bad_column_count"] += 1
                continue
            records.append(row)
            if len(records) >= chunksize:
                frames.append(_prepare_chunk(records, report))
                records = []
    if records:
        frames.append(_prepare_chunk(records, report))
    frames = [f for f in frames if not f.empty]
    if not frames:
        return [], [], np.array([], dtype=int), report
    frame = pd.concat(frames, ignore_index=True)
    conflicts = frame.groupby("clean", sort=False)["label"].transform("nunique").gt(1)
    report.n_conflict_texts_removed = int(frame.loc[conflicts, "clean"].nunique())
    report.n_conflict_rows_removed = int(conflicts.sum())
    frame = frame.loc[~conflicts].copy()
    duplicates = frame.duplicated("clean")
    report.n_duplicates_removed = int(duplicates.sum())
    frame = frame.loc[~duplicates].sort_values("clean", kind="stable").reset_index(drop=True)
    report.n_rows_before_sample = len(frame)
    if max_rows is not None and max_rows < len(frame):
        counts = frame["label"].value_counts().reindex(LABELS, fill_value=0).to_numpy()
        exact = max_rows * counts / len(frame)
        quota = np.floor(exact).astype(int)
        # Метод наибольших остатков даёт ровно max_rows, без прежней ошибки ±1.
        remainder = max_rows - int(quota.sum())
        order = sorted(range(len(LABELS)), key=lambda i: (-(exact[i] - quota[i]), LABELS[i]))
        for i in order[:remainder]:
            quota[i] += 1
        rng = np.random.default_rng(seed)
        positions = []
        for label, take in zip(LABELS, quota, strict=True):
            pool = np.flatnonzero(frame["label"].to_numpy() == label)
            positions.extend(rng.choice(pool, size=int(take), replace=False))
        frame = frame.iloc[sorted(positions)]
    report.n_rows_selected = len(frame)
    return frame["raw"].tolist(), frame["clean"].tolist(), frame["label"].to_numpy(dtype=int), report


def validate_dataset(texts_clean: list[str], y: np.ndarray) -> dict:
    """Валидатор возвращает проблемы разметки вместо KeyError на неизвестном классе."""
    y = np.asarray(y)
    if y.ndim != 1 or len(texts_clean) != len(y):
        raise ValueError("тексты и метки должны быть одномерными и одинаковой длины")
    issues = []
    n = len(texts_clean)
    lengths = np.array([len(t.split()) for t in texts_clean])
    class_counts = {LABEL_NAMES[label]: int(np.count_nonzero(y == label)) for label in LABELS}
    if not n:
        issues.append("пустой датасет")
    if not np.isin(y, LABELS).all():
        issues.append("недопустимые метки")
    missing = [LABEL_NAMES[label] for label in LABELS if not class_counts[LABEL_NAMES[label]]]
    if missing:
        issues.append("отсутствуют классы: " + ", ".join(missing))
    if len(set(texts_clean)) != n:
        issues.append("остались точные дубликаты после очистки")
    key_labels = {}
    for text, label in zip(texts_clean, y, strict=True):
        key_labels.setdefault(template_key(text), set()).add(str(label))
    conflicts = sum(len(labels) > 1 for labels in key_labels.values())
    if conflicts:
        issues.append(f"{conflicts} шаблонных групп со смешанными метками")
    short_share = float((lengths < 4).mean()) if n else 0.0
    if short_share > 0.05:
        issues.append(f"доля очень коротких текстов (<4 слов): {short_share:.1%}")
    minority = min(class_counts.values()) / n if n else 0.0
    if minority < 0.10:
        issues.append(f"сильный дисбаланс классов: миноритарный класс {minority:.1%}")
    return {
        "n_rows": n,
        "class_counts": class_counts,
        "n_template_groups": len(key_labels),
        "n_conflict_groups": conflicts,
        "words": {
            "mean": round(float(lengths.mean()), 1) if n else 0,
            "median": float(np.median(lengths)) if n else 0,
            "p95": float(np.percentile(lengths, 95)) if n else 0,
            "max": int(lengths.max()) if n else 0,
        },
        "short_share_lt4_words": round(short_share, 4),
        "issues": issues,
    }


def group_split(texts_clean: list[str], y: np.ndarray, seed: int = SEED):
    """Групповой fit/dev/test ≈72/8/20; небольшие классы не гарантируют три части."""
    y = np.asarray(y)
    if y.ndim != 1 or len(y) != len(texts_clean) or not np.isin(y, LABELS).all():
        raise ValueError("нужны тексты и метки 0/1/2 одинаковой длины")
    groups = {}
    for i, text in enumerate(texts_clean):
        groups.setdefault(template_key(text), []).append(i)
    by_class = {label: [] for label in LABELS}
    for key, indices in groups.items():
        counts = Counter(int(y[i]) for i in indices)
        label = min(counts, key=lambda c: (-counts[c], c))
        by_class[label].append(key)
    rng = np.random.default_rng(seed)
    parts = {"fit": [], "dev": [], "test": []}
    for label in LABELS:
        keys = sorted(by_class[label])
        rng.shuffle(keys)
        n_test = max(1, round(0.20 * len(keys)))
        n_dev = max(1, round(0.10 * (len(keys) - n_test)))
        for key in keys[:n_test]:
            parts["test"].extend(groups[key])
        for key in keys[n_test : n_test + n_dev]:
            parts["dev"].extend(groups[key])
        for key in keys[n_test + n_dev :]:
            parts["fit"].extend(groups[key])
    return tuple(np.array(sorted(parts[name]), dtype=int) for name in ("fit", "dev", "test"))
