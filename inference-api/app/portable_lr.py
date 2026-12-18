"""Параметры TF-IDF и LR из tfidf_exp5 без сериализованных объектов sklearn."""

import json
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, Pipeline

from app.labels import CLASS_IDS, N_CLASSES

# Формат фиксирует порядок столбцов, обработку текста и масштаб ветвей при инференсе.
FORMAT = "tfidf-exp5-v1"
BRANCHES = {
    "word": {"analyzer": "word", "ngram_range": (1, 3), "sublinear_tf": True},
    "char": {"analyzer": "char_wb", "ngram_range": (2, 6), "sublinear_tf": True},
}
WEIGHTS = {"word": 1.0, "char": 0.6}


def _check_array(values, shape, name):
    if values.shape != shape or values.dtype.kind != "f" or not np.isfinite(values).all():
        raise ValueError(f"некорректный массив {name}, ожидается форма {shape}")


def restore_lr(arrays) -> Pipeline:
    keys = {"format", "classes", "coef", "intercept", "word_terms", "word_idf", "char_terms", "char_idf"}
    if set(arrays) != keys or arrays["format"].item() != FORMAT:
        raise ValueError("неподдерживаемый формат TF-IDF/LR")
    classes = arrays["classes"]
    if classes.dtype.kind not in "iu" or not np.array_equal(classes, CLASS_IDS):
        raise ValueError("классы LR должны идти в порядке [0, 1, 2]")

    branches = []
    size = 0
    for name, params in BRANCHES.items():
        terms = json.loads(arrays[f"{name}_terms"].item())
        if not isinstance(terms, list) or not terms or not all(isinstance(t, str) and t for t in terms):
            raise ValueError(f"некорректный словарь {name}")
        idf = arrays[f"{name}_idf"]
        _check_array(idf, (len(terms),), f"{name}_idf")
        if (idf <= 0).any():
            raise ValueError(f"ожидаются положительные значения IDF для {name}")
        vectorizer = TfidfVectorizer(vocabulary=terms, **params)
        vectorizer.idf_ = idf  # sklearn проверяет уникальность терминов и порядок индексов
        branches.append((name, vectorizer))
        size += len(terms)

    coef, intercept = arrays["coef"], arrays["intercept"]
    _check_array(coef, (N_CLASSES, size), "coef")
    _check_array(intercept, (N_CLASSES,), "intercept")
    clf = LogisticRegression(solver="lbfgs")
    clf.classes_, clf.coef_, clf.intercept_, clf.n_features_in_ = classes, coef, intercept, size
    return Pipeline([("tfidf", FeatureUnion(branches, transformer_weights=WEIGHTS.copy())), ("clf", clf)])


def load_lr(path: Path) -> Pipeline:
    with np.load(path, allow_pickle=False) as arrays:
        return restore_lr(arrays)
