import argparse

from src.baseline import load_baseline
from src.dataset import load_reviews, train_val_test_split
from src.metrics import accuracy, confusion_matrix, precision_recall_f1


def print_report(name, y_true, y_pred):
    """Print accuracy, precision/recall/F1 and confusion matrix."""
    print(f"== {name} ==")
    print(f"accuracy: {accuracy(y_true, y_pred):.3f}")
    metrics = precision_recall_f1(y_true, y_pred)
    print(f"precision: {metrics['precision']:.3f} recall: {metrics['recall']:.3f} f1: {metrics['f1']:.3f}")
    print("confusion matrix:")
    print(confusion_matrix(y_true, y_pred))


def main():
    parser = argparse.ArgumentParser(description="Evaluate the baseline model on the test split")
    parser.add_argument("--data", default="data/sample_reviews.csv")
    parser.add_argument("--model", default="artifacts/baseline.pkl")
    args = parser.parse_args()
    texts, labels = load_reviews(args.data)
    (_, _), (_, _), (te_x, te_y) = train_val_test_split(texts, labels)
    model = load_baseline(args.model)
    print_report("baseline (test split)", te_y, model.predict(te_x))


if __name__ == "__main__":
    main()
