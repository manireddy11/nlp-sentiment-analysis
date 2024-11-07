#!/usr/bin/env bash
set -euo pipefail

python scripts/make_sample_data.py
python -m src.baseline --data data/sample_reviews.csv --output artifacts/baseline.pkl
python -m src.evaluate --data data/sample_reviews.csv --model artifacts/baseline.pkl

# optional transformer fine-tune (downloads distilbert-base-uncased)
# python -m src.train_transformer --data data/sample_reviews.csv --epochs 2
