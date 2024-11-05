import torch

from src.hf_dataset import SentimentDataset


class DummyTokenizer:
    def __call__(self, texts, padding=None, truncation=None, max_length=None, return_tensors=None):
        n = len(texts)
        return {
            "input_ids": torch.ones((n, max_length), dtype=torch.long),
            "attention_mask": torch.ones((n, max_length), dtype=torch.long),
        }


def test_sentiment_dataset_items():
    dataset = SentimentDataset(["good movie", "bad movie"], [1, 0], DummyTokenizer(), max_length=8)
    assert len(dataset) == 2
    item = dataset[0]
    assert item["input_ids"].shape == (8,)
    assert item["attention_mask"].shape == (8,)
    assert item["labels"].item() == 1
