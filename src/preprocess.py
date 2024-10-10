import re
import string

URL_RE = re.compile(r"https?://\S+|www\.\S+")
MENTION_RE = re.compile(r"[@#]\w+")
WHITESPACE_RE = re.compile(r"\s+")
PUNCT_TABLE = str.maketrans("", "", string.punctuation)


def clean_text(text):
    """Lowercase, remove URLs/mentions/punctuation and squeeze whitespace."""
    text = str(text).lower()
    text = URL_RE.sub(" ", text)
    text = MENTION_RE.sub(" ", text)
    text = text.translate(PUNCT_TABLE)
    return WHITESPACE_RE.sub(" ", text).strip()

def tokenize(text):
    """Simple whitespace tokenizer over cleaned text."""
    return clean_text(text).split()


def truncate_tokens(text, max_tokens=64):
    """Keep at most max_tokens tokens and join them back into a string."""
    return " ".join(tokenize(text)[:max_tokens])
