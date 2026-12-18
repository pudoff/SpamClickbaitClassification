"""Экспорт обученного tfidf_exp5 в числовые массивы и словари для сервиса."""

import json
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, Pipeline

from app.portable_lr import BRANCHES, FORMAT, WEIGHTS, restore_lr


def save_lr(pipeline: Pipeline, path: Path) -> None:
    if not isinstance(pipeline, Pipeline) or [name for name, _ in pipeline.steps] != ["tfidf", "clf"]:
        raise ValueError("ожидается Pipeline из tfidf и clf")
    union, clf = pipeline["tfidf"], pipeline["clf"]
    if not isinstance(clf, LogisticRegression) or clf.solver != "lbfgs":
        raise ValueError("ожидается LogisticRegression с lbfgs")
    if not isinstance(union, FeatureUnion) or union.transformer_weights != WEIGHTS:
        raise ValueError("ожидается FeatureUnion с весами tfidf_exp5")
    if [name for name, _ in union.transformer_list] != list(BRANCHES):
        raise ValueError("ожидаются ветви word и char в указанном порядке")

    arrays = {
        "format": np.asarray(FORMAT),
        "classes": clf.classes_,
        "coef": clf.coef_,
        "intercept": clf.intercept_,
    }
    for name, vectorizer in union.transformer_list:
        expected = TfidfVectorizer(**BRANCHES[name]).get_params()
        # Отбор признаков при обучении уже отражён в сохранённом словаре.
        for key in ("min_df", "max_df", "max_features", "vocabulary"):
            del expected[key]
        if not isinstance(vectorizer, TfidfVectorizer) or any(getattr(vectorizer, k) != v for k, v in expected.items()):
            raise ValueError(f"параметры TF-IDF ветви {name} не соответствуют tfidf_exp5")
        # Строка UTF-8 исключает дополнение всех терминов до длины самого длинного.
        terms = vectorizer.get_feature_names_out().tolist()
        arrays[f"{name}_terms"] = np.asarray(json.dumps(terms, ensure_ascii=False).encode("utf-8"))
        arrays[f"{name}_idf"] = vectorizer.idf_
    restore_lr(arrays)  # проверяем комплект до записи
    np.savez_compressed(path, allow_pickle=False, **arrays)
