"""Сборка комплекта из доверенных артефактов BertExtension без обучения и сетевых запросов."""

import argparse
import json
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
import numpy as np
import sklearn
import torch
from safetensors.torch import save_file

from app.artifacts import sha256_of
from app.bert_ensemble import BUNDLE_FILES, COMPONENTS, FORMAT, ID_TO_LABEL, MAX_LENGTH, release_version
from app.labels import CLASS_IDS
from app.text import NORMALIZER_V1, RAW_TEXT
from training.portable_lr import save_lr

API_DIR = Path(__file__).resolve().parents[1]
NAME = "ensemble_extended"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def release_metadata(artifacts):
    models = artifacts / "models"
    selection = read_json(models / "selection.json")
    ensemble = read_json(models / NAME / "model_meta.json")
    summary = read_json(artifacts / "data/split_summary.json")
    split = summary["split"]
    if summary["classes"] != {str(k): v for k, v in ID_TO_LABEL.items()}:
        raise ValueError("порядок классов не соответствует API")
    if selection["model_id"] != NAME or any(
        selection[key] != ensemble[key] for key in ("model_id", "components", "weights")
    ):
        raise ValueError("selection.json и метаданные ensemble_extended не согласованы")
    weights = dict(zip(selection["components"], selection["weights"], strict=True))
    if (
        len(weights) != len(selection["components"])
        or weights.pop("hybrid_bigru", None) != 0
        or set(weights) != set(COMPONENTS)
    ):
        raise ValueError("выпуск поддерживает только смесь без BiGRU")
    if not np.isclose(sum(weights.values()), 1) or min(weights.values()) <= 0:
        raise ValueError("неверные веса ensemble_extended")
    for name in COMPONENTS:
        meta = read_json(models / name / "model_meta.json")
        if meta["model_id"] != name or meta.get("split_id", split["split_id"]) != split["split_id"]:
            raise ValueError(f"{name}: неверная модель или разбиение")
        if name.startswith("bert_") and (
            meta["max_length"] != MAX_LENGTH or meta["base_model"] != "cointegrated/rubert-tiny2"
        ):
            raise ValueError(f"{name}: требуется RuBERT-tiny2 с длиной входа {MAX_LENGTH}")
        if name == "tfidf_exp5" and meta["sklearn_version"] != sklearn.__version__:
            raise ValueError(
                f"для экспорта LR нужен scikit-learn {meta['sklearn_version']}, установлен {sklearn.__version__}"
            )
    test = ensemble["test_metrics"]
    if test["n"] != split["partitions"]["test"]["rows"]:
        raise ValueError("объём тестовой выборки не совпадает с метаданными")
    return {
        "name": NAME,
        "framework": "PyTorch + Transformers + scikit-learn",
        "metrics": {"f1_macro": test["macro_f1"], "accuracy": test["accuracy"]},
        "dataset": {"source_sha256": summary["source"]["sha256"], **split},
        "config": {
            "weights": weights,
            "normalizer": RAW_TEXT,
            "lr_char_normalizer": NORMALIZER_V1,
            "max_length": MAX_LENGTH,
            "selection_split": "dev",
            "dev_macro_f1": selection["dev_macro_f1"],
            "base_model": "cointegrated/rubert-tiny2",
            "lr_training_sklearn": sklearn.__version__,
        },
    }


def export(artifacts: Path, out: Path) -> Path:
    if out.exists():
        raise FileExistsError(f"{out} уже существует. Для нового выпуска задайте другой --out.")
    meta = release_metadata(artifacts)
    models = artifacts / "models"
    final = models / "bert_hf/final"
    config = read_json(final / "config.json")
    if (
        config["model_type"] != "bert"
        or config["id2label"] != read_json(artifacts / "data/split_summary.json")["classes"]
    ):
        raise ValueError("неверная архитектура или порядок классов RuBERT")
    # При обучении отличаются настройки батча, при инференсе обе ветви используют 128 токенов.
    tokenizer = read_json(final / "tokenizer.json")
    manual = read_json(models / "bert_manual/tokenizer.json")
    for data in (tokenizer, manual):
        data.pop("padding", None)
        data.pop("truncation", None)
    if manual != tokenizer:
        raise ValueError("у двух RuBERT разные токенизаторы")

    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as temp:
        folder = Path(temp) / "bundle"
        folder.mkdir()
        paths = {key: folder / name for key, name in BUNDLE_FILES.items()}
        shutil.copyfile(final / "model.safetensors", paths["bert_hf"])
        shutil.copyfile(final / "config.json", paths["config"])
        shutil.copyfile(final / "tokenizer.json", paths["tokenizer"])
        shutil.copyfile(models / "hybrid_bigru/char_vocab.json", paths["char_vocab"])
        for name in ("char_cnn", "bert_manual"):
            state = torch.load(models / name / "best.pt", map_location="cpu", weights_only=True)
            if state["epoch"] != read_json(models / name / "model_meta.json")["best_epoch"]:
                raise ValueError(f"{name}: номер эпохи не совпадает с лучшей моделью")
            save_file(state["model_state"], paths[name])

        # Единственное чтение pickle — при экспорте с исходной версией sklearn.
        save_lr(joblib.load(models / "tfidf_exp5/model.joblib"), paths["tfidf_exp5"])
        files = {key: {"path": path.name, "sha256": sha256_of(path)} for key, path in paths.items()}
        manifest = {"format": FORMAT, "classes": list(CLASS_IDS), "files": files, "meta": meta}
        meta["version"] = release_version(manifest)
        (folder / "manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        folder.rename(out)
    return out / "manifest.json"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts", type=Path, default=API_DIR.parent / "BertExtension/artifacts")
    parser.add_argument("--out", type=Path, default=API_DIR / "models" / NAME)
    args = parser.parse_args()
    print(export(args.artifacts, args.out))


if __name__ == "__main__":
    main()
