from src.baseline import build_pipeline, train_baseline
from src.metrics import accuracy


def test_baseline_pipeline_smoke():
    train_texts = ["great product love it", "excellent service very happy",
                   "bad product hate it", "terrible service very sad"] * 5
    train_labels = [1, 1, 0, 0] * 5
    model = train_baseline(train_texts, train_labels)
    preds = model.predict(["great product", "terrible service"])
    assert list(preds) == [1, 0]
    assert accuracy(train_labels, model.predict(train_texts)) >= 0.9
