from input_handler import extract_context, normalize, normalize_and_tokenize


def test_normalize_keeps_apostrophes():
    assert normalize("Hello, don't STOP!!") == "hello don't stop"


def test_extract_context_partial_word():
    partial, context = extract_context("The quick bro")
    assert partial == "bro"
    assert context == ["the", "quick"]


def test_extract_context_on_word_boundary():
    partial, context = extract_context("The quick brown ")
    assert partial == ""
    assert context == ["quick", "brown"]


def test_normalize_and_tokenize_handles_spacing():
    assert normalize_and_tokenize("  Multi   space\ttext ") == ["multi", "space", "text"]
