import argparse

import torch

from src.baseline import load_baseline
from src.transformer_model import load_model, load_tokenizer, predict_texts

LABELS = {0: "negative", 1: "positive"}


def predict_baseline(model, text):
    """Return (label, positive_probability) from the sklearn pipeline."""
    prob = float(model.predict_proba([text])[0][1])
    return int(prob >= 0.5), prob


def main():
    parser = argparse.ArgumentParser(description="Predict sentiment for one or more texts")
    parser.add_argument("text", nargs="+", help="text(s) to classify")
    parser.add_argument("--backend", choices=["baseline", "transformer"], default="baseline")
    parser.add_argument("--model-path", default="artifacts/baseline.pkl")
    args = parser.parse_args()
    if args.backend == "baseline":
        model = load_baseline(args.model_path)
        for text in args.text:
            label, prob = predict_baseline(model, text)
            print(f"{LABELS[label]} ({prob:.3f}): {text}")
    else:
        tokenizer = load_tokenizer(args.model_path)
        model = load_model(args.model_path)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        preds = predict_texts(model, tokenizer, args.text, device=device)
        for text, label in zip(args.text, preds):
            print(f"{LABELS[label]}: {text}")


if __name__ == "__main__":
    main()
