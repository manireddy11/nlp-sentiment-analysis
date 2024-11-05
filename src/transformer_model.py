from transformers import AutoModelForSequenceClassification, AutoTokenizer

DEFAULT_MODEL = "distilbert-base-uncased"


def load_tokenizer(model_name=DEFAULT_MODEL):
    return AutoTokenizer.from_pretrained(model_name)


def load_model(model_name=DEFAULT_MODEL, num_labels=2):
    return AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=num_labels)
