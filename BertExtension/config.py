"""Пути, классы и воспроизводимые настройки расширения."""
from __future__ import annotations

import os
import random
from pathlib import Path

import numpy as np

EXTENSION_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = EXTENSION_DIR.parent
ARTIFACTS_DIR = EXTENSION_DIR / "artifacts"
DATA_DIR = ARTIFACTS_DIR / "data"
MODELS_DIR = ARTIFACTS_DIR / "models"
RESULTS_DIR = EXTENSION_DIR / "results"
FIGURES_DIR = RESULTS_DIR / "figures"
HF_CACHE_DIR = ARTIFACTS_DIR / "hf_cache"
DATASET_PATH = PROJECT_ROOT / "Datasets" / "df.csv"
SPLITS_PATH = DATA_DIR / "splits.pkl"
SPLIT_SUMMARY_PATH = DATA_DIR / "split_summary.json"

# До импорта transformers: используем уже скачанный rubert-tiny2 и локальный кэш.
os.environ.setdefault("HF_HOME", str(HF_CACHE_DIR))
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

MODEL_NAME = "cointegrated/rubert-tiny2"
LABELS = [0, 1, 2]
LABEL_NAMES = {0: "Обычное", 1: "Спам", 2: "Кликбейт"}
ID2LABEL = {index: LABEL_NAMES[index] for index in LABELS}
LABEL2ID = {name: index for index, name in ID2LABEL.items()}
SEED = 42
MAX_LENGTH = 128
BATCH_SIZE = 32

for directory in (DATA_DIR, MODELS_DIR, RESULTS_DIR, FIGURES_DIR, HF_CACHE_DIR):
    directory.mkdir(parents=True, exist_ok=True)


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def pretrained_path() -> str:
    """Локальный снимок, если он полон; иначе имя модели Hugging Face."""
    pattern = f"models--{MODEL_NAME.replace('/', '--')}/snapshots/*"
    for snapshot in HF_CACHE_DIR.glob(pattern):
        if (snapshot / "model.safetensors").is_file() and (snapshot / "config.json").is_file():
            return str(snapshot)
    return MODEL_NAME


def model_dir(name: str) -> Path:
    path = MODELS_DIR / name
    path.mkdir(parents=True, exist_ok=True)
    return path
