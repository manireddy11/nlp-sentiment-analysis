# Experiment Notes

Dataset: 80 synthetic reviews (40 positive / 40 negative), 70/15/15 train/val/test split.

## Baseline: TF-IDF (1-2 grams, 5000 features) + Logistic Regression

| C | train acc | val acc | test acc |
|---|-----------|---------|----------|
| 0.1 | 1.00 | 0.92 | 0.92 |
| 1.0 | 1.00 | 1.00 | 1.00 |
| 10.0 | 1.00 | 1.00 | 1.00 |

The synthetic data is template-generated, so the gap between models is small.
On real review data, expect the baseline around 0.85-0.90 accuracy.

## Transformer: distilbert-base-uncased

- AdamW lr=2e-5, batch size 8, max_length 64, 2 epochs.
- Fine-tuning from the pretrained checkpoint reaches near-perfect validation accuracy
  on the synthetic set within 1-2 epochs.
- CPU fine-tuning is slow; use a GPU or reduce max_length for experiments.

## Error analysis

- Negation ("not good") is not handled by bag-of-words features; the transformer handles it better.
- Very short texts carry little signal for the baseline.
