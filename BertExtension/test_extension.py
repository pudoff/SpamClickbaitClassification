"""Быстрые unit/smoke-тесты расширения; не используют test для обучения."""
from __future__ import annotations

import numpy as np
import torch


def test_metrics_and_confusion():
    from metrics import classification_metrics

    y = np.array([0, 1, 2, 0])
    proba = np.array([[0.8, 0.1, 0.1], [0.1, 0.8, 0.1], [0.1, 0.1, 0.8], [0.7, 0.2, 0.1]])
    result = classification_metrics(y, proba)
    assert result["accuracy"] == 1.0
    assert result["macro_f1"] == 1.0
    assert np.asarray(result["confusion_matrix"]).trace() == 4
    assert 0.99 < result["pr_auc_macro_ovr"] <= 1.0


def test_neural_shapes():
    from models import CharCNN, SpamClickbaitNet

    hybrid = SpamClickbaitNet(vocab_size=20, char_vocab_size=15)
    word = torch.randint(1, 20, (2, 12))
    char = torch.randint(1, 15, (2, 12))
    surf = torch.rand(2, 12)
    assert hybrid(word, char, surf).shape == (2, 3)
    assert CharCNN(15)(char, surf).shape == (2, 3)


def test_manual_bert_head_and_pooler_gradient():
    from transformers import AutoModel

    from bert_utils import BatchCollator, load_tokenizer
    from models import BertClassifier
    from config import pretrained_path

    encoder = AutoModel.from_pretrained(pretrained_path())
    model = BertClassifier(encoder)
    tokenizer = load_tokenizer()
    inputs, labels = BatchCollator(tokenizer)([("Обычное короткое сообщение", 0), ("Срочно получите деньги", 1)])
    loss = torch.nn.functional.cross_entropy(model(inputs), labels)
    loss.backward()
    assert model(inputs).shape == (2, 3)
    assert sum(p.numel() for p in model.head.parameters()) == 939
    assert encoder.pooler.dense.weight.grad is None


def test_saved_group_split():
    from prepare_data import SPLITS_PATH, load_splits

    if not SPLITS_PATH.exists():
        return
    frame, summary = load_splits()
    assert len(frame) == 433371
    assert summary["split"]["split_id"] == "8fcc58bc420af8aed5a8d3b514aafc8bcb6c70188ab60b0a97e8fc16cd563acd"
    assert all(value == 0 for value in summary["split"]["overlapping_normalized_groups"].values())


def test_simplex_weights():
    from build_ensembles import simplex_weights

    weights = list(simplex_weights(3))
    assert len(weights) == 66
    assert all(np.isclose(weight.sum(), 1.0) for weight in weights)


def test_hf_classification_head():
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    from config import ID2LABEL, LABEL2ID, pretrained_path

    tokenizer = AutoTokenizer.from_pretrained(pretrained_path())
    model = AutoModelForSequenceClassification.from_pretrained(
        pretrained_path(), num_labels=3, id2label=ID2LABEL, label2id=LABEL2ID
    )
    inputs = tokenizer(["Заголовок новости"], return_tensors="pt")
    with torch.no_grad():
        assert model(**inputs).logits.shape == (1, 3)
