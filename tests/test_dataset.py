from src.dataset import label_distribution, load_reviews, train_val_test_split


def test_load_reviews_and_split():
    texts, labels = load_reviews("data/sample_reviews.csv")
    assert len(texts) == len(labels) > 20
    assert set(labels.tolist()) == {0, 1}
    (tr_x, tr_y), (va_x, va_y), (te_x, te_y) = train_val_test_split(texts, labels)
    assert len(tr_x) + len(va_x) + len(te_x) == len(texts)
    dist = label_distribution(labels)
    assert dist[0] > 0 and dist[1] > 0
