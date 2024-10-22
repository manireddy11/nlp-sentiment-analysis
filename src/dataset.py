import csv

import numpy as np


def load_reviews(path):
    """Load a CSV with 'text' and 'label' columns into lists/arrays."""
    texts, labels = [], []
    with open(path, "r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            texts.append(row["text"].strip())
            labels.append(int(row["label"]))
    return texts, np.asarray(labels, dtype=int)

from collections import Counter


def train_val_test_split(texts, labels, val_ratio=0.15, test_ratio=0.15, seed=42):
    """Shuffle and split texts/labels into (train, val, test) pairs."""
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(texts))
    n_test = int(len(texts) * test_ratio)
    n_val = int(len(texts) * val_ratio)
    test_idx = idx[:n_test]
    val_idx = idx[n_test:n_test + n_val]
    train_idx = idx[n_test + n_val:]

    def pick(indices):
        return [texts[i] for i in indices], labels[indices]

    return pick(train_idx), pick(val_idx), pick(test_idx)


def label_distribution(labels):
    """Return {label: count} for the given labels."""
    return dict(sorted(Counter(np.asarray(labels).tolist()).items()))
