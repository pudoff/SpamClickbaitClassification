"""Автономный CPU-инференс ensemble_extended из BertExtension."""

import hashlib
import json

import numpy as np
import torch
from torch import nn

from app.ensemble import CharCNN, encode_chars
from app.labels import CLASS_IDS, N_CLASSES
from app.portable_lr import load_lr
from app.text import NORMALIZER_V1, RAW_TEXT, clean_text

FORMAT = "spam-clickbait-bert-ensemble-v1"
MAX_LENGTH = 128
ID_TO_LABEL = {0: "Обычное", 1: "Спам", 2: "Кликбейт"}
COMPONENTS = ("tfidf_exp5", "char_cnn", "bert_manual", "bert_hf")
BUNDLE_FILES = {
    "tfidf_exp5": "lr.npz",
    "char_cnn": "char_cnn.safetensors",
    "char_vocab": "char_vocab.json",
    "bert_manual": "bert_manual.safetensors",
    "bert_hf": "bert_hf.safetensors",
    "config": "config.json",
    "tokenizer": "tokenizer.json",
}
# Точно как set("а-я") в BertExtension/train_neural.py при обучении char-CNN.
CHAR_FEATURE_LETTERS = frozenset("а-я")


def release_version(manifest):
    """Версия связывает веса смеси, хеши всех файлов и метаданные выпуска."""
    meta = {key: value for key, value in manifest["meta"].items() if key != "version"}
    content = json.dumps({**manifest, "meta": meta}, sort_keys=True).encode()
    return "rubert-tiny2-" + hashlib.sha256(content).hexdigest()[:12]


class ManualBert(nn.Module):
    """В ручном fine-tuning линейная голова получает последний CLS до pooler."""

    def __init__(self, config):
        super().__init__()
        from transformers import BertModel

        self.encoder = BertModel(config)
        self.head = nn.Linear(config.hidden_size, N_CLASSES)

    def forward(self, **inputs):
        return self.head(self.encoder(**inputs).last_hidden_state[:, 0])


class BertEnsemble:
    classes_ = np.array(CLASS_IDS)

    def __init__(self, lr, char, char_vocab, tokenizer, manual, hf, weights):
        self.lr, self.char, self.char_vocab = lr, char.eval(), char_vocab
        self.tokenizer, self.manual, self.hf = tokenizer, manual.eval(), hf.eval()
        self.weights = weights

    @torch.inference_mode()
    def component_probabilities(self, texts):
        # Обе BERT обучены на исходном тексте. Маски URL и NUM нужны только LR и CNN.
        cleaned = [clean_text(text) for text in texts]
        chars, surf = encode_chars(cleaned, self.char_vocab, cyr=CHAR_FEATURE_LETTERS)
        char_logits = self.char(torch.from_numpy(chars), torch.from_numpy(surf))
        tokens = self.tokenizer.encode_batch(texts)
        inputs = {
            "input_ids": torch.tensor([row.ids for row in tokens]),
            "attention_mask": torch.tensor([row.attention_mask for row in tokens]),
        }
        return {
            "tfidf_exp5": self.lr.predict_proba(cleaned),
            "char_cnn": char_logits.softmax(dim=-1).numpy(),
            "bert_manual": self.manual(**inputs).softmax(dim=-1).numpy(),
            "bert_hf": self.hf(**inputs).logits.softmax(dim=-1).numpy(),
        }

    def predict_proba(self, texts):
        probabilities = np.empty((len(texts), N_CLASSES), dtype=np.float64)
        for start in range(0, len(texts), 32):
            batch = texts[start : start + 32]
            parts = self.component_probabilities(batch)
            probabilities[start : start + len(batch)] = sum(
                np.float64(self.weights[name]) * parts[name] for name in COMPONENTS
            )
        if (
            not np.isfinite(probabilities).all()
            or (probabilities < 0).any()
            or not np.allclose(probabilities.sum(axis=1), 1)
        ):
            raise ValueError("ансамбль RuBERT вернул некорректные вероятности")
        # Float32 softmax отдельных сетей может дать сумму чуть больше единицы.
        return probabilities / probabilities.sum(axis=1, keepdims=True)


def load_predictor(manifest, paths):
    from safetensors.torch import load_file
    from tokenizers import Tokenizer
    from transformers import BertConfig, BertForSequenceClassification

    config = manifest["meta"]["config"]
    weights = config["weights"]
    if set(weights) != set(COMPONENTS) or set(manifest["files"]) != set(BUNDLE_FILES):
        raise ValueError("неверный состав ансамбля RuBERT")
    values = np.asarray(list(weights.values()))
    if not np.isfinite(values).all() or (values <= 0).any() or not np.isclose(values.sum(), 1):
        raise ValueError("веса активных компонентов должны быть положительными и в сумме давать 1")
    if config["normalizer"] != RAW_TEXT or config["lr_char_normalizer"] != NORMALIZER_V1:
        raise ValueError("неверная нормализация ансамбля RuBERT")
    if config["max_length"] != MAX_LENGTH:
        raise ValueError("неверная длина входа RuBERT")
    if manifest["meta"]["version"] != release_version(manifest):
        raise ValueError("версия RuBERT не соответствует содержимому манифеста")

    vocab = json.loads(paths["char_vocab"].read_text(encoding="utf-8"))
    if vocab.get("<pad>") != 0 or vocab.get("<unk>") != 1 or sorted(vocab.values()) != list(range(len(vocab))):
        raise ValueError("неверный словарь char-CNN")
    bert = BertConfig.from_json_file(str(paths["config"]))
    tokenizer = Tokenizer.from_file(str(paths["tokenizer"]))
    if bert.id2label != ID_TO_LABEL or bert.max_position_embeddings < MAX_LENGTH:
        raise ValueError("неверный порядок классов или длина входа RuBERT")
    if bert.vocab_size != tokenizer.get_vocab_size() or tokenizer.token_to_id("[PAD]") != bert.pad_token_id:
        raise ValueError("словарь RuBERT не совпадает с конфигурацией")
    tokenizer.enable_padding(pad_id=bert.pad_token_id, pad_token="[PAD]")
    tokenizer.enable_truncation(max_length=MAX_LENGTH)
    char = CharCNN(len(vocab))
    manual = ManualBert(bert)
    hf = BertForSequenceClassification(bert)
    for key, model in (("char_cnn", char), ("bert_manual", manual), ("bert_hf", hf)):
        model.load_state_dict(load_file(str(paths[key])), strict=True)
    return BertEnsemble(load_lr(paths["tfidf_exp5"]), char, vocab, tokenizer, manual, hf, weights)
