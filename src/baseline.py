import argparse
import os
import pickle

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from src.dataset import load_reviews, train_val_test_split
from src.metrics import accuracy
from src.preprocess import clean_text


def build_pipeline(C=1.0, max_features=5000, ngram_range=(1, 2)):
    """TF-IDF features + logistic regression classifier."""
    return Pipeline([
        ("tfidf", TfidfVectorizer(preprocessor=clean_text, ngram_range=ngram_range, max_features=max_features)),
        ("clf", LogisticRegression(C=C, max_iter=1000)),
    ])


def train_baseline(train_texts, train_labels, C=1.0, max_features=5000):
    model = build_pipeline(C=C, max_features=max_features)
    model.fit(train_texts, train_labels)
    return model


def save_baseline(model, path):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(model, f)


def load_baseline(path):
    with open(path, "rb") as f:
        return pickle.load(f)


def main():
    parser = argparse.ArgumentParser(description="Train the TF-IDF + logistic regression baseline")
    parser.add_argument("--data", default="data/sample_reviews.csv")
    parser.add_argument("--output", default="artifacts/baseline.pkl")
    parser.add_argument("--C", type=float, default=1.0)
    args = parser.parse_args()
    texts, labels = load_reviews(args.data)
    (tr_x, tr_y), (va_x, va_y), (te_x, te_y) = train_val_test_split(texts, labels)
    model = train_baseline(tr_x, tr_y, C=args.C)
    save_baseline(model, args.output)
    print(f"train accuracy: {accuracy(tr_y, model.predict(tr_x)):.3f}")
    print(f"val accuracy:   {accuracy(va_y, model.predict(va_x)):.3f}")
    print(f"test accuracy:  {accuracy(te_y, model.predict(te_x)):.3f}")
    print("saved model to", args.output)


if __name__ == "__main__":
    main()
