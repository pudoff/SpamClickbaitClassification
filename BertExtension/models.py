"""Новые модули на основе архитектур проекта и раздела 4 семинара BERT."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

N_SURF = 12
N_CLASSES = 3


class AttentionPool(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.proj = nn.Linear(dim, dim)
        self.score = nn.Linear(dim, 1)

    def forward(self, hidden, mask):
        scores = self.score(torch.tanh(self.proj(hidden))).squeeze(-1)
        scores = scores.masked_fill(~mask, -1e9)
        weights = torch.softmax(scores, dim=1)
        context = torch.bmm(weights.unsqueeze(1), hidden).squeeze(1)
        return context, weights


class SpamClickbaitNet(nn.Module):
    """Существующая архитектура: word BiGRU + attention + char CNN + 12 признаков."""

    def __init__(
        self,
        vocab_size,
        char_vocab_size,
        emb_dim=128,
        hidden=128,
        char_channels=128,
        use_char=True,
        dropout=0.4,
    ):
        super().__init__()
        self.use_char = use_char
        self.embedding = nn.Embedding(vocab_size, emb_dim, padding_idx=0)
        self.gru = nn.GRU(emb_dim, hidden, batch_first=True, bidirectional=True)
        self.attention = AttentionPool(hidden * 2)
        d_word = hidden * 2
        if use_char:
            self.char_emb = nn.Embedding(char_vocab_size, 32, padding_idx=0)
            self.char_conv1 = nn.Conv1d(32, char_channels, 5, padding=2)
            self.char_bn1 = nn.BatchNorm1d(char_channels)
            self.char_conv2 = nn.Conv1d(char_channels, char_channels, 5, padding=2)
            self.char_bn2 = nn.BatchNorm1d(char_channels)
            d_char = char_channels
        else:
            d_char = 0
        self.head = nn.Sequential(
            nn.Linear(d_word + d_char + N_SURF, 128),
            nn.ReLU(),
            nn.BatchNorm1d(128),
            nn.Dropout(dropout),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.classifier = nn.Linear(64, N_CLASSES)

    def forward(self, word_ids, char_ids, surf, return_attention=False):
        mask = word_ids != 0
        emb = self.embedding(word_ids) * mask.unsqueeze(-1).float()
        seq_out, _ = self.gru(emb)
        word_ctx, attn_w = self.attention(seq_out, mask)
        parts = [word_ctx, surf]
        if self.use_char:
            c_emb = self.char_emb(char_ids).transpose(1, 2)
            c_emb = F.relu(self.char_bn1(self.char_conv1(c_emb)))
            c_emb = F.relu(self.char_bn2(self.char_conv2(c_emb)))
            parts.append(c_emb.max(dim=2).values)
        logits = self.classifier(self.head(torch.cat(parts, dim=1)))
        return (logits, attn_w) if return_attention else logits


class CharCNN(nn.Module):
    """Существующая трёхслойная char-CNN с global max-pooling."""

    def __init__(self, vocab_size, channels=128, n_classes=N_CLASSES, dropout=0.3):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, 64, padding_idx=0)
        self.features = nn.Sequential(
            nn.Conv1d(64, channels, 5, padding=2),
            nn.BatchNorm1d(channels),
            nn.ReLU(),
            nn.Conv1d(channels, channels, 5, padding=2),
            nn.BatchNorm1d(channels),
            nn.ReLU(),
            nn.Conv1d(channels, channels, 5, padding=2),
            nn.BatchNorm1d(channels),
            nn.ReLU(),
        )
        self.head = nn.Sequential(
            nn.Linear(channels + N_SURF, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, n_classes),
        )

    def forward(self, char_ids, surf):
        x = self.emb(char_ids).transpose(1, 2)
        x = self.features(x).max(dim=2).values
        return self.head(torch.cat([x, surf], dim=1))


class BertClassifier(nn.Module):
    """Точная схема раздела 4: AutoModel -> последний [CLS] -> Linear.

    Pooler не вызывается и потому не получает градиент. Softmax не нужен в forward:
    CrossEntropyLoss принимает сырые логиты. Дообучаются энкодер и новая голова.
    """

    def __init__(self, encoder, num_classes=N_CLASSES):
        super().__init__()
        self.encoder = encoder
        self.head = nn.Linear(encoder.config.hidden_size, num_classes)

    def forward(self, inputs):
        hidden_states = self.encoder(**inputs).last_hidden_state
        cls_vector = hidden_states[:, 0, :]
        return self.head(cls_vector)
