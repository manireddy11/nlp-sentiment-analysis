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
