# Analysis Notes

## Why a baseline first?

- TF-IDF + logistic regression trains in under a second on this dataset and gives a
  strong reference point before reaching for a transformer.
- Inspecting top weighted tokens (`vectorizer.get_feature_names_out()` and
  `clf.coef_`) is a quick sanity check for spurious features.

## Preprocessing choices

- Lowercasing and punctuation stripping help the bag-of-words baseline.
- The transformer uses its own tokenizer, so raw (lightly cleaned) text is fed to it.
- `truncate_tokens(max_tokens=64)` is handy for keeping very long inputs short.

## Ideas for real datasets

- Replace the synthetic CSV with IMDB / Yelp / Sentiment140.
- Add class balancing or focal loss if one class dominates.
- Track macro-F1 in addition to accuracy.
- Try `roberta-base` or `distilroberta-base` and average multiple seeds.
