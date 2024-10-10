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
