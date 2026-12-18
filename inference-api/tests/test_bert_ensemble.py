"""Автономный комплект с двумя маленькими BERT, char-CNN и обученной TF-IDF/LR."""

import json
from dataclasses import replace
from unittest.mock import Mock

import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient
from safetensors.torch import save_file
from tokenizers import Tokenizer, models, pre_tokenizers, processors
from transformers import BertConfig, BertForSequenceClassification

from app.artifacts import sha256_of
from app.bert_ensemble import BUNDLE_FILES, FORMAT, ManualBert, release_version
from app.ensemble import CharCNN, encode_chars
from app.main import create_app
from app.model import load_model
from app.text import NORMALIZER_V1, NORMALIZER_V2, RAW_TEXT
from audio_module.schemas import ASRResult
from training.portable_lr import save_lr
from training.train import EXP5_CONFIG, build_pipeline

TEXT = "Скидка Я 123 HTTP://КРЕДИТ.RU"
CLEANED = "скидка я NUM http кредит ru"  # в v1 адрес в верхнем регистре не маскируется
WEIGHTS = {"tfidf_exp5": 0.3, "char_cnn": 0.1, "bert_manual": 0.4, "bert_hf": 0.2}


@pytest.fixture
def bert_bundle(tmp_path, toy_texts, toy_labels):
    paths = {key: tmp_path / name for key, name in BUNDLE_FILES.items()}
    save_lr(build_pipeline(EXP5_CONFIG, toy_labels).fit(toy_texts, toy_labels), paths["tfidf_exp5"])
    chars = ["<pad>", "<unk>", *sorted(set(CLEANED))]
    paths["char_vocab"].write_text(json.dumps({c: i for i, c in enumerate(chars)}), encoding="utf-8")

    tokens = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", *TEXT.split()]
    tokenizer = Tokenizer(models.WordLevel({t: i for i, t in enumerate(tokens)}, unk_token="[UNK]"))
    tokenizer.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tokenizer.post_processor = processors.TemplateProcessing(
        single="[CLS] $A [SEP]", special_tokens=[("[CLS]", 2), ("[SEP]", 3)]
    )
    tokenizer.save(str(paths["tokenizer"]))
    labels = {0: "Обычное", 1: "Спам", 2: "Кликбейт"}
    bert = BertConfig(
        vocab_size=len(tokens),
        hidden_size=12,
        num_attention_heads=2,
        num_hidden_layers=1,
        intermediate_size=24,
        max_position_embeddings=128,
        pad_token_id=0,
        id2label=labels,
        label2id={name: i for i, name in labels.items()},
    )
    bert.to_json_file(paths["config"])
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        save_file(CharCNN(len(chars)).state_dict(), str(paths["char_cnn"]))
        save_file(ManualBert(bert).state_dict(), str(paths["bert_manual"]))
        save_file(BertForSequenceClassification(bert).state_dict(), str(paths["bert_hf"]))

    config = {"weights": WEIGHTS, "normalizer": RAW_TEXT, "lr_char_normalizer": NORMALIZER_V1, "max_length": 128}
    manifest = {
        "format": FORMAT,
        "classes": [0, 1, 2],
        "files": {key: {"path": path.name, "sha256": sha256_of(path)} for key, path in paths.items()},
        "meta": {"name": "ensemble_extended", "config": config},
    }
    manifest["meta"]["version"] = release_version(manifest)
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(manifest), encoding="utf-8")
    return path


@torch.inference_mode()
def test_bert_inputs_and_weighted_probabilities(bert_bundle):
    model = load_model(bert_bundle, bert_bundle.with_name("unused.json"))
    pipeline = model.pipeline
    # Исходные четыре токена с учётом регистра, числа и адреса между CLS и SEP.
    ids = torch.tensor([[2, 4, 5, 6, 7, 3]])
    inputs = {"input_ids": ids, "attention_mask": torch.ones_like(ids)}
    chars, surf = encode_chars([CLEANED], pipeline.char_vocab, cyr=set("а-я"))
    assert surf[0, 4] == pytest.approx(2 / 22)  # в обучении учитывались только «а» и «я»
    expected = {
        "tfidf_exp5": pipeline.lr.predict_proba([CLEANED]),
        "char_cnn": pipeline.char(torch.from_numpy(chars), torch.from_numpy(surf)).softmax(-1).numpy(),
        "bert_manual": pipeline.manual(**inputs).softmax(-1).numpy(),
        "bert_hf": pipeline.hf(**inputs).logits.softmax(-1).numpy(),
    }
    parts = pipeline.component_probabilities([TEXT])
    for key in expected:
        np.testing.assert_allclose(parts[key], expected[key], atol=1e-7)
    mixed = sum(weight * expected[key] for key, weight in WEIGHTS.items())
    scores = model.predict_proba(TEXT)
    np.testing.assert_allclose([scores[key] for key in ("normal", "spam", "clickbait")], mixed[0], atol=1e-7)
    batch = pipeline.predict_proba([TEXT, "Я " * 200])
    np.testing.assert_allclose(batch[0], mixed[0], atol=1e-6)
    np.testing.assert_allclose(batch.sum(axis=1), 1)


def test_bert_text_and_audio_api(bert_bundle, make_settings, monkeypatch):
    asr = Mock()
    asr.transcribe.return_value = ASRResult("ok", None, TEXT, "ru")
    monkeypatch.setattr("app.main.load_stt", lambda _: asr)
    settings = replace(make_settings(bert_bundle), asr_enabled=True, tau=0, tau_spam=0)
    with TestClient(create_app(settings)) as client:
        assert client.get("/healthcheck").status_code == 200
        info = client.get("/model-info").json()
        assert info["model_version"].startswith("ensemble_extended@rubert-tiny2-")
        assert info["artifact_sha256"] == sha256_of(bert_bundle)
        assert info["config"]["weights"] == WEIGHTS
        text = client.post("/predict", json={"text": TEXT}).json()
        audio = client.post("/v1/classifications", files={"audio": ("voice.ogg", b"test")}).json()
        assert audio["models"]["classifier_model"] == text["model_version"] == info["model_version"]
        assert audio["transcript"] == TEXT
        assert text["status"] == "classified"
        for field in ("scores", "confidence", "status", "label"):
            assert audio[field] == text[field]
        assert client.post("/predict", json={"text": TEXT, "threshold": 1}).json()["status"] == "uncertain"


@pytest.mark.parametrize(
    "damage", ["checksum", "missing", "weights", "normalizer", "lr_char_normalizer", "labels", "version"]
)
def test_invalid_bert_bundle_is_unavailable(bert_bundle, make_settings, damage):
    manifest = json.loads(bert_bundle.read_text(encoding="utf-8"))
    config = manifest["meta"]["config"]
    if damage == "checksum":
        manifest["files"]["bert_hf"]["sha256"] = "0" * 64
    elif damage == "missing":
        del manifest["files"]["bert_manual"]
    elif damage == "weights":
        config["weights"]["char_cnn"] = -0.1
    elif damage == "version":
        config["weights"].update(bert_manual=0.2, bert_hf=0.4)
    elif damage == "normalizer":
        config["normalizer"] = NORMALIZER_V1
    elif damage == "labels":
        path = bert_bundle.parent / manifest["files"]["config"]["path"]
        bert = json.loads(path.read_text(encoding="utf-8"))
        bert["id2label"]["1"], bert["id2label"]["2"] = bert["id2label"]["2"], bert["id2label"]["1"]
        path.write_text(json.dumps(bert), encoding="utf-8")
        manifest["files"]["config"]["sha256"] = sha256_of(path)
        manifest["meta"]["version"] = release_version(manifest)
    else:
        config["lr_char_normalizer"] = NORMALIZER_V2
    bert_bundle.write_text(json.dumps(manifest), encoding="utf-8")
    with TestClient(create_app(make_settings(bert_bundle))) as client:
        assert client.get("/healthcheck").status_code == 503
        assert client.get("/model-info").status_code == 503
        assert client.post("/predict", json={"text": TEXT}).status_code == 503
