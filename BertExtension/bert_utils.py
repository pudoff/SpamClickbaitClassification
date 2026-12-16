"""Токенизация и инференс BERT, общие для ручного цикла и Hugging Face."""
from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

from config import BATCH_SIZE, MAX_LENGTH, pretrained_path


def load_tokenizer():
    return AutoTokenizer.from_pretrained(pretrained_path())


class BatchCollator:
    """Аналог collate_batch семинара: динамический padding до длины батча."""

    def __init__(self, tokenizer, max_length=MAX_LENGTH):
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __call__(self, rows):
        texts, labels = zip(*rows)
        inputs = self.tokenizer(
            list(texts), padding=True, truncation=True, max_length=self.max_length, return_tensors="pt"
        )
        return inputs, torch.tensor(labels, dtype=torch.long)


def make_loader(texts, labels, tokenizer, *, shuffle=False, batch_size=BATCH_SIZE, seed=42):
    rows = list(zip(texts, labels, strict=True))
    generator = torch.Generator()
    generator.manual_seed(seed)
    return DataLoader(
        rows,
        batch_size=batch_size,
        shuffle=shuffle,
        collate_fn=BatchCollator(tokenizer),
        generator=generator,
        num_workers=0,
    )


@torch.no_grad()
def predict_manual(model, loader, device):
    model.eval()
    probabilities = []
    for inputs, _ in loader:
        inputs = inputs.to(device)
        logits = model(inputs)
        probabilities.append(logits.softmax(dim=-1).cpu().numpy())
    return np.concatenate(probabilities)
