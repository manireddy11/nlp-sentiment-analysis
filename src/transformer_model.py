from transformers import AutoModelForSequenceClassification, AutoTokenizer

DEFAULT_MODEL = "distilbert-base-uncased"


def load_tokenizer(model_name=DEFAULT_MODEL):
    return AutoTokenizer.from_pretrained(model_name)


def load_model(model_name=DEFAULT_MODEL, num_labels=2):
    return AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=num_labels)

import torch


def encode_texts(tokenizer, texts, max_length=64):
    """Tokenize a batch of texts into padded tensors."""
    return tokenizer(list(texts), padding=True, truncation=True,
                     max_length=max_length, return_tensors="pt")


@torch.no_grad()
def predict_texts(model, tokenizer, texts, batch_size=16, device=None, max_length=64):
    """Return predicted labels for a list of texts."""
    device = device or torch.device("cpu")
    model.eval().to(device)
    preds = []
    for start in range(0, len(texts), batch_size):
        batch = list(texts[start:start + batch_size])
        encoded = encode_texts(tokenizer, batch, max_length=max_length)
        encoded = {k: v.to(device) for k, v in encoded.items()}
        logits = model(**encoded).logits
        preds.extend(logits.argmax(dim=1).cpu().tolist())
    return preds
