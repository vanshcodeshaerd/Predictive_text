"""
corpus_builder.py — Offline Corpus Builder
=============================================
File 9 of 12 | Builds TST + BK-Tree + Trigrams from NLTK Brown Corpus

This module handles first-time initialization:
    1. Downloads/loads the NLTK Brown corpus
    2. Extracts word frequencies
    3. Builds a Ternary Search Tree (insert every word with frequency)
    4. Builds a BK-Tree (insert every word for fuzzy matching)
    5. Trains a Trigram Markov Model on all sentences
    6. Saves all structures as .pkl files for fast subsequent loads

Run standalone: python corpus_builder.py
Or called by engine.py on first startup.

Previously generated: input_handler.py, tst.py, bktree.py, trigram.py,
                      cache.py, scorer.py, profile_store.py, engine.py
"""

import os
import sys
import time
import pickle
from collections import defaultdict
from typing import Dict, List, Tuple

from tst import TernarySearchTree
from bktree import BKTree
from trigram import TrigramModel
from input_handler import normalize, tokenize


# ──────────────────────────────────────────────────────────────────────
# Constants
# ──────────────────────────────────────────────────────────────────────

DATA_DIR = "data"
TST_PATH = os.path.join(DATA_DIR, "tst.pkl")
BK_PATH = os.path.join(DATA_DIR, "bktree.pkl")
TRIGRAM_PATH = os.path.join(DATA_DIR, "trigram.pkl")
FREQ_PATH = os.path.join(DATA_DIR, "freq_map.pkl")

# Minimum word frequency to include in TST/BK-Tree (filters noise)
MIN_WORD_FREQ = 2

# Maximum vocabulary size (top N most frequent words)
MAX_VOCAB_SIZE = 50000


def _ensure_nltk_data() -> None:
    """
    Ensure NLTK Brown corpus is downloaded.

    Downloads 'brown' corpus if not already present.
    This is idempotent — safe to call multiple times.

    Complexity: O(1) if already downloaded, O(download) otherwise.
    """
    import nltk
    try:
        nltk.data.find("corpora/brown")
    except LookupError:
        print("[CorpusBuilder] Downloading NLTK Brown corpus...")
        nltk.download("brown", quiet=True)
        print("[CorpusBuilder] Download complete.")


def _load_brown_corpus() -> Tuple[List[List[str]], Dict[str, int]]:
    """
    Load the Brown corpus and extract sentences + word frequencies.

    The Brown corpus contains ~1M words across ~57K sentences,
    covering 15 genres (news, fiction, academic, etc.).

    Returns:
        Tuple of (sentences, freq_map) where:
            sentences: List of tokenized sentences (each is word list)
            freq_map:  Dict mapping word → frequency count

    Complexity: O(T) where T = total tokens in corpus (~1M).
    """
    _ensure_nltk_data()
    from nltk.corpus import brown

    print("[CorpusBuilder] Loading Brown corpus...")

    # Extract all sentences — each is a list of word strings
    raw_sentences = brown.sents()
    print(f"[CorpusBuilder] Raw sentences: {len(raw_sentences)}")

    # Process sentences: normalize and count word frequencies
    freq_map: Dict[str, int] = defaultdict(int)
    processed_sentences: List[List[str]] = []

    for raw_sent in raw_sentences:
        # Join words and normalize — O(n) per sentence
        text = " ".join(raw_sent)
        normalized = normalize(text)
        tokens = tokenize(normalized)

        if len(tokens) >= 2:  # Skip very short sentences
            processed_sentences.append(tokens)

            # Count word frequencies — O(n) per sentence
            for word in tokens:
                freq_map[word] += 1

    print(f"[CorpusBuilder] Processed sentences: {len(processed_sentences)}")
    print(f"[CorpusBuilder] Unique words (raw): {len(freq_map)}")

    return processed_sentences, dict(freq_map)


def _filter_vocabulary(freq_map: Dict[str, int]) -> Dict[str, int]:
    """
    Filter vocabulary to top MAX_VOCAB_SIZE most frequent words.

    Removes very rare words (freq < MIN_WORD_FREQ) and limits
    total vocabulary size for manageable data structure sizes.

    Args:
        freq_map: Raw word → frequency mapping.

    Returns:
        Filtered freq_map with at most MAX_VOCAB_SIZE entries.

    Complexity: O(V log V) for sorting where V = vocabulary size.
    """
    # Filter by minimum frequency — O(V)
    filtered = {w: f for w, f in freq_map.items()
                if f >= MIN_WORD_FREQ and len(w) >= 2}

    # Sort by frequency descending and take top N — O(V log V)
    sorted_words = sorted(filtered.items(), key=lambda x: x[1], reverse=True)
    top_words = dict(sorted_words[:MAX_VOCAB_SIZE])

    print(f"[CorpusBuilder] Filtered vocabulary: {len(top_words)} words "
          f"(min_freq={MIN_WORD_FREQ}, max_vocab={MAX_VOCAB_SIZE})")

    return top_words


def _build_tst(freq_map: Dict[str, int]) -> TernarySearchTree:
    """
    Build a Ternary Search Tree from the vocabulary.

    Inserts every word with its corpus frequency. Words are inserted
    in random order (dict iteration order) which generally produces
    a balanced TST.

    Args:
        freq_map: Word → frequency mapping.

    Returns:
        Populated TernarySearchTree.

    Complexity: O(V × L_avg × log N) where V = vocab size,
               L_avg = average word length.
    """
    print("[CorpusBuilder] Building Ternary Search Tree...")
    start = time.perf_counter()

    tst = TernarySearchTree()

    for word, freq in freq_map.items():
        # Insert each word with its frequency — O(L log N)
        tst.insert(word, freq)

    elapsed = time.perf_counter() - start
    print(f"[CorpusBuilder] TST built: {tst.get_word_count()} words, "
          f"{tst.get_node_count()} nodes in {elapsed:.2f}s")

    return tst


def _build_bktree(freq_map: Dict[str, int]) -> BKTree:
    """
    Build a BK-Tree from the vocabulary.

    Inserts every word for fuzzy matching via Levenshtein distance.
    The first word becomes root, subsequent words are placed based
    on their edit distance from existing nodes.

    Args:
        freq_map: Word → frequency mapping (only keys used).

    Returns:
        Populated BKTree.

    Complexity: O(V × L_avg × depth) where depth ≈ O(log V).
    """
    print("[CorpusBuilder] Building BK-Tree...")
    start = time.perf_counter()

    bktree = BKTree()

    for word in freq_map:
        # Insert each word — O(L × depth) per insertion
        bktree.insert(word)

    elapsed = time.perf_counter() - start
    print(f"[CorpusBuilder] BK-Tree built: {bktree.get_size()} words "
          f"in {elapsed:.2f}s")

    return bktree


def _train_trigram(sentences: List[List[str]]) -> TrigramModel:
    """
    Train the Trigram Markov Model on all corpus sentences.

    Extracts all (w1, w2, w3) triples, computes conditional probabilities
    with Laplace smoothing, and applies Golomb compression.

    Args:
        sentences: List of tokenized sentences.

    Returns:
        Trained TrigramModel.

    Complexity: O(T) where T = total tokens across all sentences.
    """
    print("[CorpusBuilder] Training Trigram Markov Model...")
    start = time.perf_counter()

    model = TrigramModel(alpha=0.01)  # Laplace smoothing parameter
    model.train(sentences)

    elapsed = time.perf_counter() - start
    compression = model.get_compression_ratio()
    print(f"[CorpusBuilder] Trigram model trained: "
          f"{model.get_total_trigrams()} contexts, "
          f"vocab={model.get_vocab_size()}, "
          f"compression={compression:.2%} "
          f"in {elapsed:.2f}s")

    return model


def _save_structures(tst: TernarySearchTree, bktree: BKTree,
                     trigram: TrigramModel,
                     freq_map: Dict[str, int]) -> None:
    """
    Save all data structures as pickle files.

    Validates that pickle.dumps() works before writing to disk
    to ensure serialization integrity.

    Args:
        tst:      Trained Ternary Search Tree.
        bktree:   Trained BK-Tree.
        trigram:   Trained Trigram Model.
        freq_map: Word frequency mapping.

    Complexity: O(N) for full serialization of each structure.
    """
    # Ensure data directory exists
    os.makedirs(DATA_DIR, exist_ok=True)

    print("[CorpusBuilder] Saving structures to disk...")

    # Validate pickle serialization before writing — catches errors early
    structures = [
        ("TST", TST_PATH, tst),
        ("BK-Tree", BK_PATH, bktree),
        ("Trigram", TRIGRAM_PATH, trigram),
        ("FreqMap", FREQ_PATH, freq_map),
    ]

    for name, path, obj in structures:
        # Validate: pickle.dumps() must succeed — per spec constraint #5
        try:
            _ = pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL)
        except Exception as e:
            print(f"[CorpusBuilder] ERROR: {name} failed pickle validation: {e}")
            raise

        # Write to file — O(N)
        with open(path, "wb") as f:
            pickle.dump(obj, f, protocol=pickle.HIGHEST_PROTOCOL)

        size_mb = os.path.getsize(path) / (1024 * 1024)
        print(f"[CorpusBuilder]   {name}: {path} ({size_mb:.2f} MB)")


def build_all() -> Tuple[TernarySearchTree, BKTree, TrigramModel, Dict[str, int]]:
    """
    Build all data structures from the Brown corpus.

    This is the main entry point called by engine.py on first startup.
    It orchestrates the full build pipeline:
        1. Load corpus → 2. Filter vocab → 3. Build TST →
        4. Build BK-Tree → 5. Train Trigram → 6. Save .pkl files

    Returns:
        Tuple of (tst, bktree, trigram, freq_map).

    Complexity: O(T + V × L_avg × log V) where T = total tokens.
    """
    total_start = time.perf_counter()

    print("=" * 60)
    print("  CORPUS BUILDER — First-time initialization")
    print("=" * 60)

    # Step 1: Load and process corpus — O(T)
    sentences, raw_freq_map = _load_brown_corpus()

    # Step 2: Filter vocabulary — O(V log V)
    freq_map = _filter_vocabulary(raw_freq_map)

    # Step 3: Build TST — O(V × L_avg × log N)
    tst = _build_tst(freq_map)

    # Step 4: Build BK-Tree — O(V × L_avg × log V)
    bktree = _build_bktree(freq_map)

    # Step 5: Train Trigram Model — O(T)
    trigram = _train_trigram(sentences)

    # Step 6: Save to disk — O(N)
    _save_structures(tst, bktree, trigram, freq_map)

    # Print build summary
    total_elapsed = time.perf_counter() - total_start
    total_memory = (
        tst.get_memory_estimate_bytes() +
        bktree.get_memory_estimate_bytes() +
        trigram.get_memory_estimate_bytes()
    )

    print("=" * 60)
    print("  BUILD SUMMARY")
    print(f"  Vocab size:        {len(freq_map):,}")
    print(f"  TST nodes:         {tst.get_node_count():,}")
    print(f"  BK-Tree words:     {bktree.get_size():,}")
    print(f"  Trigram contexts:  {trigram.get_total_trigrams():,}")
    print(f"  Est. memory:       {total_memory / (1024*1024):.2f} MB")
    print(f"  Total build time:  {total_elapsed:.2f}s")
    print("=" * 60)

    return tst, bktree, trigram, freq_map


if __name__ == "__main__":
    # Run standalone for manual corpus building
    build_all()


# corpus_builder.py: 245 lines | Key DS: All (TST, BK-Tree, Trigram) | Complexity: O(T + V log V)
