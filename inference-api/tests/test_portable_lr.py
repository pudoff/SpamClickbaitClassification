"""Проверка переноса tfidf_exp5 с сохранением порядка признаков и вероятностей."""

import numpy as np
import pytest

from app.portable_lr import load_lr
from training.portable_lr import save_lr
from training.train import EXP5_CONFIG, build_pipeline


@pytest.fixture
def exp5(toy_texts, toy_labels):
    return build_pipeline(EXP5_CONFIG, toy_labels).fit(toy_texts, toy_labels)


def test_portable_lr_roundtrip(tmp_path, exp5, toy_texts):
    path = tmp_path / "lr.npz"
    save_lr(exp5, path)
    restored = load_lr(path)
    texts = [*toy_texts[:9], "ссылка ссылка кредит NUM сегодня", "foo url", "", "шок шок шок"]
    np.testing.assert_array_equal(restored.classes_, [0, 1, 2])
    np.testing.assert_allclose(restored.predict_proba(texts), exp5.predict_proba(texts), atol=1e-12, rtol=0)


@pytest.mark.parametrize("damage", ["order", "analyzer", "weight", "classes"])
def test_export_rejects_incompatible_pipeline(tmp_path, exp5, damage):
    union = exp5["tfidf"]
    if damage == "order":
        union.transformer_list.reverse()
    elif damage == "analyzer":
        union.transformer_list[1][1].analyzer = "char"
    elif damage == "weight":
        union.transformer_weights = {"word": 1.0, "char": 0.9}
    else:
        exp5["clf"].classes_ = np.array([0, 2, 1])
    with pytest.raises(ValueError):
        save_lr(exp5, tmp_path / "lr.npz")


@pytest.mark.parametrize("damage", ["missing", "coef", "idf", "classes", "pickle"])
def test_load_rejects_invalid_archive(tmp_path, exp5, damage):
    path = tmp_path / "lr.npz"
    save_lr(exp5, path)
    with np.load(path, allow_pickle=False) as archive:
        arrays = dict(archive)
    if damage == "missing":
        del arrays["intercept"]
    elif damage == "coef":
        arrays["coef"] = arrays["coef"][:, :-1]
    elif damage == "idf":
        arrays["word_idf"][0] = np.nan
    elif damage == "classes":
        arrays["classes"] = np.array([2, 1, 0])
    else:
        arrays["word_terms"] = np.asarray(["foo"], dtype=object)
    np.savez(path, **arrays)
    with pytest.raises(ValueError):
        load_lr(path)
