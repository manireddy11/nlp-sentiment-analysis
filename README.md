# NLP Sentiment Analysis

Binary sentiment classification with two approaches:

1. A fast classical baseline: TF-IDF + logistic regression (scikit-learn)
2. A transformer fine-tune: DistilBERT (Hugging Face Transformers + PyTorch)

Includes preprocessing utilities, metrics, a synthetic sample dataset and CLI scripts.

## Planned features

- text cleaning and tokenization helpers
- CSV dataset loading and train/val/test splitting
- baseline training + evaluation
- DistilBERT fine-tuning script
- unified prediction CLI
