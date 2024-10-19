"""Generate a small balanced synthetic sentiment dataset (positive=1, negative=0)."""
import csv
import os
import random

SUBJECTS = ["the movie", "this product", "the app", "the delivery", "the support team",
            "the book", "this restaurant", "the service"]
POS_ADJ = ["great", "fantastic", "reliable", "impressive", "excellent", "wonderful", "delightful", "amazing"]
POS_END = ["loved it", "worked perfectly", "highly recommend it", "exceeded my expectations",
           "will use it again", "made my day"]
NEG_ADJ = ["terrible", "awful", "unreliable", "disappointing", "poor", "horrible", "frustrating", "useless"]
NEG_END = ["hated it", "broke immediately", "would not recommend", "wasted my money",
           "will not buy again", "ruined my day"]
TEMPLATES = ["{s} was {a} and I {e}", "{s} is {a}; I {e}",
             "Really {a} experience with {s} - I {e}", "{s} turned out {a} and {e}"]


def generate(path="data/sample_reviews.csv", n_per_class=40, seed=11):
    rng = random.Random(seed)
    rows = []
    for _ in range(n_per_class):
        rows.append((rng.choice(TEMPLATES).format(s=rng.choice(SUBJECTS), a=rng.choice(POS_ADJ), e=rng.choice(POS_END)), 1))
        rows.append((rng.choice(TEMPLATES).format(s=rng.choice(SUBJECTS), a=rng.choice(NEG_ADJ), e=rng.choice(NEG_END)), 0))
    rng.shuffle(rows)
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["text", "label"])
        writer.writerows(rows)
    print(f"wrote {len(rows)} rows to {path}")


if __name__ == "__main__":
    generate()
