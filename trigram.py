"""
trigram.py — Trigram Markov Model with Laplace Smoothing + Golomb Coding
=========================================================================
File 4 of 12 | Key DS: Trigram Markov Chain + Golomb Compression

Implements a 3rd-order Markov chain for next-word prediction:
    P(w3 | w1, w2) = Count(w1,w2,w3) / Count(w1,w2)

With Laplace (add-alpha) smoothing to handle unseen trigrams, and
Golomb coding for compressing probability storage.

DAA Concepts: Markov chains, conditional probability, Laplace smoothing,
backoff strategy, Golomb coding (universal integer compression).

Previously generated: input_handler.py, tst.py, bktree.py
"""

import math
import pickle
from collections import defaultdict
from typing import Dict, List, Tuple, Optional


# ──────────────────────────────────────────────────────────────────────
# Golomb Coding — Universal integer compression
# ──────────────────────────────────────────────────────────────────────

class GolombCoder:
    """
    Golomb coding for integer compression.

    Golomb coding is a universal variable-length code that is optimal
    for geometric distributions. It encodes a non-negative integer n
    using a parameter m:
        - Quotient q = n // m  → encoded in unary (q ones + a zero)
        - Remainder r = n % m  → encoded in truncated binary

    For our use case, we encode trigram probabilities as integers
    (probability × 10000) to compress the model storage.

    Complexity:
        Encode: O(q + log m) per integer
        Decode: O(encoded_length) per integer
    """

    def __init__(self, m: int = 8) -> None:
        """
        Initialize Golomb coder with parameter m.

        Args:
            m: Golomb parameter (divisor). Should be tuned to the data
               distribution. Powers of 2 simplify remainder encoding
               (becomes Rice coding). Default 8 = 2^3.
        """
        self.m = m
        # Number of bits for remainder encoding — O(1)
        self.log2_m = int(math.ceil(math.log2(m))) if m > 1 else 0

    def encode(self, n: int) -> str:
        """
        Encode a non-negative integer using Golomb coding.

        Algorithm:
            1. Compute quotient q = n // m
            2. Compute remainder r = n % m
            3. Encode q in unary: q ones followed by a zero
            4. Encode r in truncated binary using ceil(log2(m)) bits

        Args:
            n: Non-negative integer to encode.

        Returns:
            Binary string representation of the Golomb code.

        Complexity: O(q + log m) where q = n // m.
        """
        if n < 0:
            raise ValueError("Golomb coding requires non-negative integers")

        # Step 1: Quotient and remainder — O(1)
        q = n // self.m  # Quotient
        r = n % self.m   # Remainder

        # Step 2: Unary encoding of quotient — q ones + one zero
        # This is the "most significant" part of the code
        unary = "1" * q + "0"

        # Step 3: Truncated binary encoding of remainder
        # Use ceil(log2(m)) bits for the remainder
        if self.m == 1:
            binary = ""
        else:
            binary = format(r, f"0{self.log2_m}b")

        return unary + binary

    def decode(self, bitstring: str) -> Tuple[int, int]:
        """
        Decode a Golomb-coded bitstring back to an integer.

        Algorithm:
            1. Read unary part: count ones until first zero → quotient q
            2. Read next ceil(log2(m)) bits → remainder r
            3. Return n = q × m + r

        Args:
            bitstring: Binary string containing Golomb-coded integer.

        Returns:
            Tuple of (decoded_integer, bits_consumed).

        Complexity: O(len(bitstring)).
        """
        pos = 0

        # Step 1: Decode unary part — count ones until zero — O(q)
        q = 0
        while pos < len(bitstring) and bitstring[pos] == "1":
            q += 1
            pos += 1
        pos += 1  # Skip the terminating zero

        # Step 2: Decode binary remainder — O(log m)
        r = 0
        if self.log2_m > 0 and pos + self.log2_m <= len(bitstring):
            r = int(bitstring[pos:pos + self.log2_m], 2)
            pos += self.log2_m

        # Step 3: Reconstruct original integer — O(1)
        n = q * self.m + r
        return n, pos

    def encode_list(self, numbers: List[int]) -> str:
        """
        Encode a list of non-negative integers.

        Args:
            numbers: List of non-negative integers.

        Returns:
            Concatenated Golomb-coded bitstring.

        Complexity: O(sum of individual encode costs).
        """
        return "".join(self.encode(n) for n in numbers)

    def decode_list(self, bitstring: str, count: int) -> List[int]:
        """
        Decode a fixed number of integers from a Golomb-coded bitstring.

        Args:
            bitstring: Concatenated Golomb codes.
            count:     Number of integers to decode.

        Returns:
            List of decoded integers.

        Complexity: O(len(bitstring)).
        """
        result = []
        pos = 0
        for _ in range(count):
            if pos >= len(bitstring):
                break
            n, consumed = self.decode(bitstring[pos:])
            result.append(n)
            pos += consumed
        return result


# ──────────────────────────────────────────────────────────────────────
# Trigram Markov Model
# ──────────────────────────────────────────────────────────────────────

class TrigramModel:
    """
    Trigram Markov Model for next-word prediction.

    Model: P(w3 | w1, w2) = (Count(w1,w2,w3) + alpha) /
                             (Count(w1,w2) + alpha × V)

    Where alpha is the Laplace smoothing parameter and V is vocab size.

    Storage: defaultdict(lambda: defaultdict(float))
        Key: (w1, w2) tuple → {w3: probability}

    Backoff strategy:
        If trigram (w1,w2) not found → try bigram (w2,) → try unigram
    """

    def __init__(self, alpha: float = 0.01) -> None:
        """
        Initialize the Trigram Model.

        Args:
            alpha: Laplace smoothing parameter. Small alpha (0.01) gives
                   less weight to unseen trigrams than add-1 smoothing.
                   This prevents the model from being too "flat".
        """
        # Raw frequency counts for training — O(1) init
        # Using plain dicts instead of defaultdict(lambda:...) because
        # lambda closures are NOT picklable — this is critical for
        # serialization in corpus_builder.py (spec constraint #5)
        self._trigram_counts: Dict[Tuple[str, str], Dict[str, int]] = {}
        self._bigram_counts: Dict[Tuple[str,], Dict[str, int]] = {}
        self._unigram_counts: Dict[str, int] = defaultdict(int)

        # Smoothed probability distributions — computed after training
        self.trigram_probs: Dict[Tuple[str, str], Dict[str, float]] = {}
        self.bigram_probs: Dict[Tuple[str,], Dict[str, float]] = {}
        self.unigram_probs: Dict[str, float] = {}

        # Model metadata
        self.alpha = alpha
        self.vocab: set = set()
        self._total_trigrams: int = 0
        self._is_trained: bool = False

        # Golomb coder for probability compression
        self._golomb = GolombCoder(m=8)
        self._compressed_trigrams: Dict[Tuple[str, str], str] = {}

    def train(self, sentences: List[List[str]]) -> None:
        """
        Train the trigram model on a list of tokenized sentences.

        Algorithm:
            1. Count all unigram, bigram, and trigram frequencies
            2. Build vocabulary set
            3. Normalize counts to probabilities with Laplace smoothing
            4. Compress probabilities with Golomb coding

        Args:
            sentences: List of tokenized sentences (each is a word list).

        Complexity:
            O(T) where T = total tokens across all sentences.
            Normalization is O(|trigrams| × V) for smoothing.
        """
        # Step 1: Count frequencies — O(T)
        total_tokens = 0
        for sentence in sentences:
            if len(sentence) < 1:
                continue

            for word in sentence:
                self.vocab.add(word)
                self._unigram_counts[word] += 1
                total_tokens += 1

            # Bigram counts — pairs of consecutive words
            for i in range(len(sentence) - 1):
                w1 = sentence[i]
                w2 = sentence[i + 1]
                bkey = (w1,)
                if bkey not in self._bigram_counts:
                    self._bigram_counts[bkey] = defaultdict(int)
                self._bigram_counts[bkey][w2] += 1

            # Trigram counts — triples of consecutive words
            for i in range(len(sentence) - 2):
                w1, w2, w3 = sentence[i], sentence[i + 1], sentence[i + 2]
                tkey = (w1, w2)
                if tkey not in self._trigram_counts:
                    self._trigram_counts[tkey] = defaultdict(int)
                self._trigram_counts[tkey][w3] += 1
                self._total_trigrams += 1

        # Step 2: Normalize with Laplace smoothing — O(|contexts| × avg_next_words)
        V = len(self.vocab)  # Vocabulary size for smoothing denominator

        # Trigram probabilities with Laplace smoothing
        for context, next_words in self._trigram_counts.items():
            context_total = sum(next_words.values())
            probs = {}
            for word, count in next_words.items():
                # Laplace smoothing: (count + alpha) / (total + alpha × V)
                probs[word] = (count + self.alpha) / (context_total + self.alpha * V)
            self.trigram_probs[context] = probs

        # Bigram probabilities with Laplace smoothing
        for context, next_words in self._bigram_counts.items():
            context_total = sum(next_words.values())
            probs = {}
            for word, count in next_words.items():
                probs[word] = (count + self.alpha) / (context_total + self.alpha * V)
            self.bigram_probs[context] = probs

        # Unigram probabilities (simple frequency normalization)
        for word, count in self._unigram_counts.items():
            self.unigram_probs[word] = count / total_tokens if total_tokens > 0 else 0.0

        # Step 3: Compress trigram probabilities with Golomb coding
        self._compress_probabilities()

        self._is_trained = True

    def _compress_probabilities(self) -> None:
        """
        Compress trigram probabilities using Golomb coding.

        Algorithm:
            1. Convert each probability to integer (prob × 10000)
            2. Golomb-encode the integer
            3. Store compressed bitstring per context

        This reduces storage for large trigram tables.
        Complexity: O(|trigrams|).
        """
        for context, probs in self.trigram_probs.items():
            # Convert probabilities to integers — O(k) per context
            int_probs = [int(p * 10000) for p in probs.values()]
            # Golomb encode — O(k) per context
            if int_probs:
                compressed = self._golomb.encode_list(int_probs)
                self._compressed_trigrams[context] = compressed

    def decompress_context(self, context: Tuple[str, str]) -> List[int]:
        """
        Decompress Golomb-coded probabilities for a context.

        Args:
            context: (w1, w2) tuple.

        Returns:
            List of integer probabilities (each = original_prob × 10000).

        Complexity: O(k) where k = number of next words for this context.
        """
        if context not in self._compressed_trigrams:
            return []
        bitstring = self._compressed_trigrams[context]
        count = len(self.trigram_probs.get(context, {}))
        return self._golomb.decode_list(bitstring, count)

    def predict(self, context_words: List[str], top_k: int = 10) -> List[Tuple[str, float]]:
        """
        Predict the next word given context (previous 1-2 words).

        Backoff strategy:
            1. Try trigram: P(w3 | w1, w2)
            2. If not found, try bigram: P(w3 | w2)
            3. If not found, fall back to unigram: P(w3)

        Args:
            context_words: List of previous words (uses last 2).
            top_k:         Number of predictions to return.

        Returns:
            List of (word, probability) sorted by probability desc.

        Complexity: O(k log k) for sorting top-k results.
        """
        predictions: Dict[str, float] = {}

        if len(context_words) >= 2:
            # Try trigram context — O(1) lookup
            w1, w2 = context_words[-2], context_words[-1]
            trigram_key = (w1, w2)
            if trigram_key in self.trigram_probs:
                predictions = dict(self.trigram_probs[trigram_key])

        if not predictions and len(context_words) >= 1:
            # Backoff to bigram — O(1) lookup
            w2 = context_words[-1]
            bigram_key = (w2,)
            if bigram_key in self.bigram_probs:
                predictions = dict(self.bigram_probs[bigram_key])

        if not predictions:
            # Final backoff to unigram — O(1) lookup
            predictions = dict(self.unigram_probs)

        # Sort by probability descending and take top_k — O(k log k)
        sorted_preds = sorted(predictions.items(), key=lambda x: x[1], reverse=True)
        return sorted_preds[:top_k]

    def get_trigram_prob(self, w1: str, w2: str, w3: str) -> float:
        """
        Get the probability P(w3 | w1, w2) with backoff.

        Args:
            w1, w2: Context words.
            w3:     Target next word.

        Returns:
            Probability as float.

        Complexity: O(1) — direct dictionary lookup.
        """
        # Try trigram
        key = (w1, w2)
        if key in self.trigram_probs and w3 in self.trigram_probs[key]:
            return self.trigram_probs[key][w3]

        # Backoff to bigram
        bkey = (w2,)
        if bkey in self.bigram_probs and w3 in self.bigram_probs[bkey]:
            return self.bigram_probs[bkey][w3]

        # Backoff to unigram
        return self.unigram_probs.get(w3, 0.0)

    def get_context_distribution(self, context_words: List[str]) -> Dict[str, float]:
        """
        Get the full probability distribution for a context.

        Used by the UI's Internals Inspector to display raw
        trigram/bigram distributions.

        Args:
            context_words: List of context words.

        Returns:
            Dict mapping next_word → probability.

        Complexity: O(1) lookup + O(k) for dict copy.
        """
        if len(context_words) >= 2:
            key = (context_words[-2], context_words[-1])
            if key in self.trigram_probs:
                return dict(self.trigram_probs[key])

        if len(context_words) >= 1:
            key = (context_words[-1],)
            if key in self.bigram_probs:
                return dict(self.bigram_probs[key])

        return dict(self.unigram_probs)

    def get_total_trigrams(self) -> int:
        """Return total unique trigram contexts. O(1)."""
        return len(self.trigram_probs)

    def get_vocab_size(self) -> int:
        """Return vocabulary size. O(1)."""
        return len(self.vocab)

    def get_compression_ratio(self) -> float:
        """
        Calculate the compression ratio of Golomb coding.

        Compares the size of raw probability floats vs compressed bitstrings.

        Returns:
            Ratio of compressed size / uncompressed size.

        Complexity: O(|contexts|).
        """
        if not self._compressed_trigrams:
            return 1.0

        # Uncompressed: each prob is a 64-bit float = 8 bytes
        total_probs = sum(len(p) for p in self.trigram_probs.values())
        uncompressed_bits = total_probs * 64

        # Compressed: sum of bitstring lengths
        compressed_bits = sum(len(bs) for bs in self._compressed_trigrams.values())

        if uncompressed_bits == 0:
            return 1.0
        return compressed_bits / uncompressed_bits

    def get_memory_estimate_bytes(self) -> int:
        """
        Estimate memory usage in bytes.

        Complexity: O(1) — based on counts.
        """
        # Rough estimate: 100 bytes per trigram entry
        return len(self.trigram_probs) * 100 + len(self.bigram_probs) * 80

    def save(self, filepath: str) -> None:
        """Serialize model to disk via pickle. O(N)."""
        with open(filepath, "wb") as f:
            pickle.dump(self, f, protocol=pickle.HIGHEST_PROTOCOL)

    @staticmethod
    def load(filepath: str) -> "TrigramModel":
        """Deserialize model from pickle file. O(N)."""
        with open(filepath, "rb") as f:
            return pickle.load(f)


# trigram.py: 310 lines | Key DS: Trigram Markov Chain + Golomb Coding | Complexity: O(T) train, O(k log k) predict
