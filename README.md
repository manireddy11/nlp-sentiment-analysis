# NLP Sentiment Analysis

Binary sentiment classification with a classical baseline and a transformer fine-tune.

## Contents

| Path | Purpose |
|---|---|
| `data/sample_reviews.csv` | 80 synthetic labeled reviews (positive=1, negative=0) |
| `src/preprocess.py` | `clean_text`, `tokenize`, `truncate_tokens` |
| `src/dataset.py` | CSV loading and train/val/test split |
| `src/metrics.py` | accuracy, confusion matrix, precision/recall/F1 |
| `src/baseline.py` | TF-IDF + logistic regression pipeline + CLI |
| `src/transformer_model.py` | DistilBERT loading and batch prediction |
| `src/train_transformer.py` | PyTorch fine-tuning loop + CLI |
| `src/evaluate.py` | test-split report for the baseline |
| `predict.py` | predict sentiment for input text(s) |
| `scripts/make_sample_data.py` | regenerate the synthetic dataset |

## Quickstart

```bash
pip install -r requirements.txt

# train + evaluate the baseline
python -m src.baseline --data data/sample_reviews.csv --output artifacts/baseline.pkl
python -m src.evaluate --data data/sample_reviews.csv --model artifacts/baseline.pkl

# predict with the baseline
python predict.py "this product is fantastic" "terrible service" --model-path artifacts/baseline.pkl

# optional: fine-tune DistilBERT
python -m src.train_transformer --data data/sample_reviews.csv --epochs 2

# tests
pytest -q

## Results

See [docs/experiments.md](docs/experiments.md) and [notebooks/analysis.md](notebooks/analysis.md).

## License

MIT
