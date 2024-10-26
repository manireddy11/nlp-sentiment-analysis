from src.preprocess import clean_text, tokenize, truncate_tokens


def test_clean_text_removes_urls_and_punctuation():
    text = "Check https://example.com NOW! @user #tag, it's GREAT!!!"
    cleaned = clean_text(text)
    assert "http" not in cleaned
    assert "!" not in cleaned and "," not in cleaned
    assert cleaned == cleaned.lower()


def test_tokenize_and_truncate():
    assert tokenize("Hello, WORLD!") == ["hello", "world"]
    long_text = " ".join(f"w{i}" for i in range(20))
    assert len(tokenize(truncate_tokens(long_text, max_tokens=5))) == 5


def test_clean_text_handles_empty():
    assert clean_text("   ") == ""
