from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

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
