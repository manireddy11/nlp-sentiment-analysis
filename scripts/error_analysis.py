"""Print misclassified examples of the baseline on the test split."""
from src.baseline import load_baseline
from src.dataset import load_reviews, train_val_test_split

LABELS = {0: "negative", 1: "positive"}


def main(data_path="data/sample_reviews.csv", model_path="artifacts/baseline.pkl"):
    texts, labels = load_reviews(data_path)
    (_, _), (_, _), (te_x, te_y) = train_val_test_split(texts, labels)
    model = load_baseline(model_path)
    preds = model.predict(te_x)
    errors = [(t, int(y), int(p)) for t, y, p in zip(te_x, te_y, preds) if int(y) != int(p)]
    print(f"{len(errors)} errors out of {len(te_x)} test examples")
    for text, true, pred in errors:
        print(f"- true={LABELS[true]} pred={LABELS[pred]} | {text}")


if __name__ == "__main__":
    main()
