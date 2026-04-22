"""
input_handler.py — Text Normalization and Tokenization Module
=============================================================
File 1 of 12 in the Adaptive Context-Aware Predictive Text System.

This module provides all text preprocessing utilities used by the
prediction engine. It normalizes raw user input into a clean token
stream suitable for TST prefix lookup, Trigram context extraction,
and BK-Tree fuzzy matching.

Key Operations:
    - Case folding (lowercase normalization)
    - Punctuation stripping (preserving apostrophes in contractions)
    - Whitespace normalization
    - Tokenization into word list
    - Sentence boundary detection for Trigram training

Complexity:
    All operations are O(n) where n = length of input string.
    No external NLP libraries — pure Python string processing.
"""

import re
import string
from typing import List, Tuple


# ──────────────────────────────────────────────────────────────────────
# Constants
# ──────────────────────────────────────────────────────────────────────

# Regex: match any character that is NOT alphanumeric, whitespace, or apostrophe
# Apostrophes are kept so contractions like "don't", "I'm" survive normalization
_PUNCT_PATTERN = re.compile(r"[^\w\s']", re.UNICODE)

# Regex: collapse multiple whitespace characters into a single space
_WHITESPACE_PATTERN = re.compile(r"\s+")

# Regex: detect sentence boundaries (period, question mark, exclamation mark
# followed by whitespace or end-of-string)
_SENTENCE_BOUNDARY = re.compile(r"[.!?]+(?:\s|$)")

# Characters that should be stripped from the start/end of individual tokens
_STRIP_CHARS = " \t\n\r'" + string.punctuation


def normalize(text: str) -> str:
    """
    Normalize raw text input for prediction lookup.

    Applies the following transformations in order:
        1. Convert to lowercase (case folding)           — O(n)
        2. Remove punctuation except apostrophes          — O(n)
        3. Collapse whitespace                            — O(n)
        4. Strip leading/trailing whitespace              — O(1)

    Args:
        text: Raw user input string.

    Returns:
        Cleaned, lowercase string with single-space word separators.

    Examples:
        >>> normalize("Hello, World!  How's it going??")
        "hello world how's it going"
        >>> normalize("   Multiple   spaces   here   ")
        "multiple spaces here"
    """
    # Step 1: Case fold to lowercase — ensures case-insensitive matching
    # This is O(n) where n is the string length
    text = text.lower()

    # Step 2: Remove all punctuation EXCEPT apostrophes
    # Apostrophes are preserved for contractions (don't, can't, I'm)
    # Regex substitution scans the string once — O(n)
    text = _PUNCT_PATTERN.sub(" ", text)

    # Step 3: Collapse runs of whitespace into a single space
    # Handles tabs, newlines, and multiple spaces — O(n)
    text = _WHITESPACE_PATTERN.sub(" ", text)

    # Step 4: Strip leading and trailing whitespace — O(1) amortized
    text = text.strip()

    return text


def tokenize(text: str) -> List[str]:
    """
    Tokenize normalized text into a list of clean word tokens.

    Each token is stripped of residual punctuation and empty strings
    are filtered out. This is the primary tokenizer for all downstream
    data structures (TST, BK-Tree, Trigram Model).

    Args:
        text: Normalized text string (output of normalize()).

    Returns:
        List of non-empty word tokens.

    Complexity:
        O(n) where n = number of characters in text.
        Split is O(n), filter pass is O(w) where w = word count.

    Examples:
        >>> tokenize("hello world how's it going")
        ['hello', 'world', "how's", 'it', 'going']
    """
    # Split on whitespace — produces list of raw tokens — O(n)
    raw_tokens = text.split()

    # Strip residual punctuation from each token's edges and filter empties
    # This handles edge cases like trailing apostrophes: "word'" → "word"
    # List comprehension: O(w) where w = number of tokens
    clean_tokens = []
    for token in raw_tokens:
        # Strip punctuation from both ends of token
        stripped = token.strip(_STRIP_CHARS)
        if stripped:  # Only keep non-empty tokens
            clean_tokens.append(stripped)

    return clean_tokens


def normalize_and_tokenize(text: str) -> List[str]:
    """
    Convenience function: normalize then tokenize in one call.

    This is the standard preprocessing pipeline used by PredictionEngine
    before feeding input to the data structures.

    Args:
        text: Raw user input string.

    Returns:
        List of clean, lowercase word tokens.

    Complexity:
        O(n) — two linear passes over the input.

    Examples:
        >>> normalize_and_tokenize("Hello, World! How ARE you?")
        ['hello', 'world', 'how', 'are', 'you']
    """
    return tokenize(normalize(text))


def extract_context(text: str) -> Tuple[str, List[str]]:
    """
    Extract the current partial word and context words from user input.

    This is the key function called by PredictionEngine.predict() to
    determine what the user is currently typing and what came before.

    Logic:
        - If text ends with a space → user finished a word, partial = ""
        - If text does NOT end with a space → last token is partial (incomplete)
        - Context = the 2 words before the partial (for Trigram lookup)

    Args:
        text: Raw user input string (NOT pre-normalized).

    Returns:
        Tuple of (partial_word, context_words) where:
            - partial_word: the incomplete word being typed (or "" if none)
            - context_words: list of up to 2 preceding complete words

    Complexity:
        O(n) for normalization + O(1) for slicing.

    Examples:
        >>> extract_context("The quick bro")
        ('bro', ['the', 'quick'])
        >>> extract_context("The quick brown ")
        ('', ['quick', 'brown'])
        >>> extract_context("Hello ")
        ('', ['hello'])
        >>> extract_context("He")
        ('he', [])
    """
    if not text or not text.strip():
        # Empty input — nothing to extract
        return ("", [])

    # Normalize the text for consistent processing
    normalized = normalize(text)
    tokens = tokenize(normalized)

    if not tokens:
        return ("", [])

    # Determine if user is mid-word or has finished a word
    # Check the ORIGINAL text (not normalized) for trailing space
    # because normalization strips trailing spaces
    if text[-1] == " " or text[-1] in string.punctuation:
        # User pressed space or punctuation → last word is complete
        # The partial word is empty (waiting for new word)
        partial = ""
        # Context is the last 2 complete words (for trigram lookup)
        context = tokens[-2:] if len(tokens) >= 2 else tokens[:]
    else:
        # User is mid-word → last token is the partial word
        partial = tokens[-1]
        # Context is the 2 words BEFORE the partial
        preceding = tokens[:-1]
        context = preceding[-2:] if len(preceding) >= 2 else preceding[:]

    return (partial, context)


def split_sentences(text: str) -> List[str]:
    """
    Split text into individual sentences for Trigram model training.

    Uses punctuation-based boundary detection. Each sentence is
    normalized and returned as a separate string.

    This is used by corpus_builder.py to extract training sentences
    from the Brown corpus.

    Args:
        text: Raw text potentially containing multiple sentences.

    Returns:
        List of normalized sentence strings.

    Complexity:
        O(n) where n = total characters in text.

    Examples:
        >>> split_sentences("Hello world. How are you? I'm fine!")
        ['hello world', 'how are you', "i'm fine"]
    """
    # Split on sentence boundaries — O(n)
    raw_sentences = _SENTENCE_BOUNDARY.split(text)

    # Normalize each sentence and filter out empty results
    sentences = []
    for sent in raw_sentences:
        normalized = normalize(sent)
        if normalized and len(normalized) > 1:  # Skip single-char fragments
            sentences.append(normalized)

    return sentences


def get_last_word(text: str) -> str:
    """
    Extract the last complete or partial word from raw input.

    Useful for quick BK-Tree lookups when only the current word matters.

    Args:
        text: Raw user input string.

    Returns:
        The last word token, or empty string if none.

    Complexity:
        O(n) for normalization, O(1) for extraction.
    """
    tokens = normalize_and_tokenize(text)
    if not tokens:
        return ""
    return tokens[-1]


def is_word_boundary(text: str) -> bool:
    """
    Check if the user just finished typing a word (pressed space/punctuation).

    Used by the engine to decide whether to trigger learn() for the
    previously completed word.

    Args:
        text: Raw user input string.

    Returns:
        True if the text ends with a word boundary character.

    Complexity:
        O(1) — only checks the last character.
    """
    if not text:
        return False
    # A word boundary is a space or punctuation at the end of input
    return text[-1] == " " or text[-1] in ".!?,:;"


# input_handler.py: 210 lines | Key DS: Regex + String Processing | Complexity: O(n) all operations
