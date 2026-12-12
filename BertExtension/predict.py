"""Инференс любой новой модели или выбранной по dev модели для бота.

python predict.py --text "Ваш текст"
python predict.py --model bert_hf --text "Ваш текст"
"""
from __future__ import annotations

import argparse
import functools
import json

import numpy as np
import torch

from config import LABEL_NAMES, MODELS_DIR, pretrained_path


@functools.lru_cache(maxsize=8)
def load_base(model_id: str):
    directory = MODELS_DIR / model_id
    if model_id.startswith("tfidf_"):
        import joblib

        from prepare_data import normalize_text

        model = joblib.load(directory / "model.joblib")
        return lambda texts: model.predict_proba([normalize_text(text) for text in texts])
    if model_id == "bert_manual":
        from transformers import AutoModel

        from bert_utils import load_tokenizer, make_loader, predict_manual
        from models import BertClassifier

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = BertClassifier(AutoModel.from_pretrained(pretrained_path())).to(device)
        state = torch.load(directory / "best.pt", map_location=device, weights_only=False)
        model.load_state_dict(state["model_state"])
        tokenizer = load_tokenizer()

        def predict(texts):
            labels = np.zeros(len(texts), dtype=int)
            return predict_manual(model, make_loader(texts, labels, tokenizer), device)

        return predict
    if model_id == "bert_hf":
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        source = directory / "final"
        model = AutoModelForSequenceClassification.from_pretrained(source).to(device).eval()
        tokenizer = AutoTokenizer.from_pretrained(source)

        def predict(texts):
            output = []
            for start in range(0, len(texts), 32):
                batch = texts[start : start + 32]
                inputs = tokenizer(batch, padding=True, truncation=True, max_length=128, return_tensors="pt").to(device)
                with torch.no_grad():
                    output.append(model(**inputs).logits.softmax(dim=-1).cpu().numpy())
            return np.concatenate(output)

        return predict
    if model_id in {"hybrid_bigru", "char_cnn"}:
        from models import CharCNN, SpamClickbaitNet
        from train_neural import encode_texts, predict_char, predict_hybrid, word_ngrams, MAX_CHARS, MAX_LEN

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        shared = MODELS_DIR / "hybrid_bigru"
        vocab = json.loads((shared / "vocab.json").read_text(encoding="utf-8"))
        char_vocab = json.loads((shared / "char_vocab.json").read_text(encoding="utf-8"))
        if model_id == "hybrid_bigru":
            model = SpamClickbaitNet(len(vocab), len(char_vocab)).to(device)
        else:
            model = CharCNN(len(char_vocab)).to(device)
        state = torch.load(directory / "best.pt", map_location=device, weights_only=False)
        model.load_state_dict(state["model_state"])

        def predict(texts):
            from prepare_data import normalize_text

            cleaned = [normalize_text(text) for text in texts]
            char_ids, _, surf = encode_texts(cleaned, lambda text: text[:MAX_CHARS], char_vocab, MAX_CHARS, dtype=np.int16)
            if model_id == "char_cnn":
                return predict_char(model, char_ids, surf, device)
            word_ids, _, _ = encode_texts(cleaned, word_ngrams, vocab, MAX_LEN)
            return predict_hybrid(model, word_ids, char_ids, surf, device)

        return predict
    raise ValueError(f"Неизвестная базовая модель: {model_id}")


def predict_proba(model_id: str, texts: list[str]) -> np.ndarray:
    meta_path = MODELS_DIR / model_id / "model_meta.json"
    metadata = json.loads(meta_path.read_text(encoding="utf-8"))
    if metadata.get("family") == "ensemble":
        return sum(
            weight * predict_proba(component, texts)
            for component, weight in zip(metadata["components"], metadata["weights"], strict=True)
            if weight != 0.0
        )
    return load_base(model_id)(texts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=None)
    parser.add_argument("--text", required=True, nargs="+")
    args = parser.parse_args()
    model_id = args.model
    if model_id is None:
        selection = json.loads((MODELS_DIR / "selection.json").read_text(encoding="utf-8"))
        model_id = selection["model_id"]
    probabilities = predict_proba(model_id, args.text)
    results = []
    for text, row in zip(args.text, probabilities, strict=True):
        label = int(row.argmax())
        results.append({
            "text": text,
            "model": model_id,
            "label_id": label,
            "label": LABEL_NAMES[label],
            "confidence": float(row[label]),
            "scores": {LABEL_NAMES[index]: float(value) for index, value in enumerate(row)},
        })
    print(json.dumps(results, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
