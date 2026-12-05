"""Регрессии P03: повреждённый CSV, качество текстов и независимость от порций."""

import importlib.util
import json
import sys
import types
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from demo import data


@pytest.fixture(scope="module", params=["module", "notebook"])
def implementation(request):
    if request.param == "module":
        return data
    path = Path(__file__).resolve().parents[1] / "notebooks" / "demo_solution.ipynb"
    notebook = json.loads(path.read_text(encoding="utf-8"))
    source = "".join(notebook["cells"][3]["source"]).split("# Поиск выборки:", 1)[0]
    module = types.ModuleType("p03_notebook_data")
    sys.modules[module.__name__] = module
    exec(compile(source, str(path) + ":cell3", "exec"), module.__dict__)
    return module


@pytest.fixture
def dirty_csv(tmp_path):
    path = tmp_path / "данные с пробелами.csv"
    path.write_text(
        "text,label\n"
        '"привет, возьми хлеба домой",0\n'
        '"КУПИ СЕЙЧАС выгодный товар HTTP://EXAMPLE.COM/12",1\n'
        '"ты не поверишь этой новости";2\n'
        '"первая строка сообщения\nвторая строка сообщения",0\n'
        '"голова ijsri nwz",1\n'
        '"найти хитрые хитрые хитрые хитрые хитрые",2\n'
        '"привет хороший русский текст d d d d d",0\n'
        '"большая скидка на товар 10",1\n'
        '"запись с конфликтом меток",0\n'
        '"пустая метка записи здесь",\n'
        '"случай неверной метки здесь",2000\n'
        '"случай дробной метки здесь",1.5\n'
        '"случай буквенной метки здесь",abc\n'
        '"NA",1\n'
        '"no russian words",1\n'
        '"неверное количество колонок",0,extra\n'
        "\n"
        "text,label\n"
        '"большая скидка на товар 20",1\n'
        '"запись с конфликтом меток",2\n',
        encoding="utf-8-sig",
    )
    return path


def test_csv_recovery_quality_and_accounting(implementation, dirty_csv):
    raw, clean, y, report = implementation.load_dataset(dirty_csv, chunksize=2)
    assert set(clean) == {
        "привет, возьми хлеба домой",
        "купи сейчас выгодный товар url",
        "ты не поверишь этой новости",
        "первая строка сообщения вторая строка сообщения",
        "привет хороший русский текст",
        "большая скидка на товар num",
    }
    assert set(y) == {0, 1, 2}
    assert "привет хороший русский текст d d d d d" in raw
    assert report.n_recovered_records == 1
    assert report.n_duplicates_removed == 1
    assert report.n_conflict_texts_removed == 1
    assert report.n_conflict_rows_removed == 2
    assert report.n_rows_with_removed_repeats == 2
    assert report.n_removed_repeat_fragments == 2
    assert report.n_corrected_retained_rows == 1
    assert report.n_short_removed == 4
    assert report.skipped["bad_column_count"] == 2
    assert report.skipped["embedded_header"] == 2
    assert report.skipped["no_integer_label"] == 2
    assert report.skipped["invalid_label"] == 2
    assert report.n_lines == sum(report.skipped.values()) + report.n_short_removed + report.n_parsed
    assert report.n_parsed == report.n_conflict_rows_removed + report.n_duplicates_removed + len(clean)
    assert report.n_rows_selected == report.n_rows_before_sample == len(clean)


def test_chunk_boundaries_do_not_hide_bad_fields_or_conflicts(implementation, dirty_csv):
    expected = implementation.load_dataset(dirty_csv, chunksize=1)
    for chunksize in (2, 7, 50_000):
        actual = implementation.load_dataset(dirty_csv, chunksize=chunksize)
        assert actual[:2] == expected[:2]
        np.testing.assert_array_equal(actual[2], expected[2])
        assert actual[3].as_dict() == expected[3].as_dict()


def test_exact_deterministic_sampling(implementation, tmp_path):
    path = tmp_path / "sample.csv"
    # Различающиеся русскими буквами тексты остаются разными после маскирования чисел.
    texts = [f"обычный проверочный текст вариант{chr(1072 + i)}" for i in range(30)]
    pd.DataFrame({"text": texts, "label": [0] * 18 + [1] * 7 + [2] * 5}).to_csv(path, index=False)
    first = implementation.load_dataset(path, max_rows=11, seed=42, chunksize=2)
    second = implementation.load_dataset(path, max_rows=11, seed=42, chunksize=9)
    assert len(first[0]) == 11
    assert first[:2] == second[:2]
    np.testing.assert_array_equal(first[2], second[2])
    assert first[3].as_dict() == second[3].as_dict()
    _, counts = np.unique(first[2], return_counts=True)
    assert counts.tolist() == [7, 2, 2]


@pytest.mark.parametrize("content", ["", "text,label\n", '"голова ijsri nwz",1\n', '"нет разрешенной метки",2000\n'])
def test_empty_result_preserves_return_types(implementation, tmp_path, content):
    path = tmp_path / "empty.csv"
    path.write_text(content, encoding="utf-8")
    raw, clean, y, report = implementation.load_dataset(path, chunksize=2)
    assert raw == clean == []
    assert y.dtype.kind == "i" and y.shape == (0,)
    assert report.n_rows_selected == 0


def test_literal_na_and_multiline_are_preserved(implementation, tmp_path):
    path = tmp_path / "literal.csv"
    pd.DataFrame({"text": ["NA обычный русский текст", "первая строка\nи вторая строка"], "label": [0, 1]}).to_csv(
        path, index=False
    )
    raw, clean, _, _ = implementation.load_dataset(path, chunksize=1)
    assert "NA обычный русский текст" in raw
    assert "na обычный русский текст" in clean
    assert "первая строка\nи вторая строка" in raw


def test_scalar_and_series_normalization_agree(implementation):
    texts = pd.Series(
        ["HTTP://EXAMPLE.COM/123 Ёлка 20 <b>готова</b>", "пунктуация, текст\nс пробелами", ""], dtype="string"
    )
    assert implementation._normalize_column(texts).tolist() == texts.map(implementation.clean_text).tolist()


def test_repeat_rules_match_main_dataset_filter(implementation):
    path = Path(__file__).resolve().parents[2] / "Datasets" / "scripts" / "dataset_filtering.py"
    spec = importlib.util.spec_from_file_location("p03_dataset_filter", path)
    original = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(original)
    examples = [
        "найти хитрые хитрые хитрые хитрые хитрые",
        "привет хороший русский текст d d d d d",
        "голова ijsri nwz",
        "Это по-прежнему хорошие новости!",
        "да, ДА да! да увидимся завтра вечером",
        "да да x x x x да да увидимся завтра вечером",
        "слово123 словоabc нормальный текст",
    ]
    for text in examples:
        cleaned, words, fragments, _ = original.inspect_text(text)
        assert implementation._inspect_text(text) == (cleaned, words, len(fragments))


def test_validator_reports_invalid_and_missing_classes(implementation):
    report = implementation.validate_dataset(["один обычный русский текст"], np.array([2000]))
    assert "недопустимые метки" in report["issues"]
    assert report["class_counts"] == {"normal": 0, "spam": 0, "clickbait": 0}
    report = implementation.validate_dataset(["один обычный русский текст"], np.array([0]))
    assert any("отсутствуют классы" in issue for issue in report["issues"])
    with pytest.raises(ValueError, match="одинаковой длины"):
        implementation.validate_dataset(["текст"], np.array([0, 1]))
