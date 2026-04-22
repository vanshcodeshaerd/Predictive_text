"""
scorer.py — Weighted Scoring Engine + Min-Heap Top-K Ranking
==============================================================
File 6 of 12 | Key DS: Min-Heap (heapq) | Complexity: O(N log K)

Implements the composite scoring formula:
    score = 0.3 × prefix_score + 0.4 × trigram_prob +
            0.2 × log(corpus_freq + 1) + 0.1 × user_boost

Uses heapq.nlargest for efficient top-K extraction from scored candidates.

DAA Concepts: Weighted multi-criteria scoring, heap-based top-K selection,
logarithmic frequency normalization.

Previously generated: input_handler.py, tst.py, bktree.py, trigram.py, cache.py
Imports from: trigram.py (TrigramModel), profile_store.py (ProfileStore)
"""

import heapq
import math
from collections import defaultdict
from typing import Dict, List, Tuple, Optional, NamedTuple


class ScoredCandidate(NamedTuple):
    """
    A candidate word with its composite score and source breakdown.

    Attributes:
        word:          The candidate word string.
        total_score:   Composite score in [0.0, 1.0].
        prefix_score:  1.0 if found via TST prefix, 0.0 otherwise.
        trigram_prob:   Trigram model probability for this word.
        freq_score:    Logarithmic corpus frequency score.
        user_boost:    User-specific boost from profile store.
        source:        Origin data structure ("tst", "trigram", "bktree").
    """
    word: str
    total_score: float
    prefix_score: float
    trigram_prob: float
    freq_score: float
    user_boost: float
    source: str


class Scorer:
    """
    Weighted scoring engine for ranking prediction candidates.

    The score formula combines four signals:
        1. Prefix match (0.3 weight) — did TST find this word?
        2. Trigram probability (0.4 weight) — contextual likelihood
        3. Corpus frequency (0.2 weight) — how common is this word?
        4. User preference (0.1 weight) — personalized boost

    Top-K extraction uses heapq.nlargest which internally maintains
    a min-heap of size K, achieving O(N log K) complexity.

    Fixed weights per spec: 0.3 / 0.4 / 0.2 / 0.1
    """

    # Weight constants — EXACTLY as specified, do not change
    W_PREFIX = 0.3    # Weight for prefix match signal
    W_TRIGRAM = 0.4   # Weight for trigram probability signal
    W_FREQ = 0.2      # Weight for corpus frequency signal
    W_USER = 0.1      # Weight for user preference signal

    def __init__(self, freq_map: Optional[Dict[str, int]] = None) -> None:
        """
        Initialize the scorer.

        Args:
            freq_map: HashMap of word → corpus frequency count.
                      Used for logarithmic frequency scoring.
        """
        # Corpus frequency HashMap — O(1) lookup per word
        self.freq_map: Dict[str, int] = freq_map or defaultdict(int)

        # Precompute max log frequency for normalization — O(1)
        self._max_log_freq: float = 1.0
        if self.freq_map:
            max_freq = max(self.freq_map.values()) if self.freq_map else 1
            self._max_log_freq = math.log(max_freq + 1)

    def update_freq_map(self, freq_map: Dict[str, int]) -> None:
        """
        Update the frequency map (called after corpus loading).

        Args:
            freq_map: New word → frequency mapping.

        Complexity: O(1) for reference update, O(1) for max computation.
        """
        self.freq_map = freq_map
        if self.freq_map:
            max_freq = max(self.freq_map.values()) if self.freq_map else 1
            self._max_log_freq = math.log(max_freq + 1) if max_freq > 0 else 1.0

    def score(self, candidate: str, is_prefix_match: bool,
              trigram_prob: float, user_boost_raw: float) -> ScoredCandidate:
        """
        Compute the composite score for a single candidate word.

        Formula (EXACT weights per spec):
            score = 0.3 × prefix_score
                  + 0.4 × trigram_prob
                  + 0.2 × log(corpus_freq + 1) / max_log_freq
                  + 0.1 × user_boost

        Args:
            candidate:      The word to score.
            is_prefix_match: True if this word came from TST autocomplete.
            trigram_prob:    Probability from trigram model (0.0 to 1.0).
            user_boost_raw: Raw boost value from profile store.

        Returns:
            ScoredCandidate with total score and component breakdown.

        Complexity: O(1) — all operations are constant time.
        """
        # Component 1: Prefix score — binary signal — O(1)
        # 1.0 if TST found this word as a prefix match, 0.0 otherwise
        prefix_score = 1.0 if is_prefix_match else 0.0

        # Component 2: Trigram probability — already normalized to [0,1] — O(1)
        # Clamp to [0, 1] for safety
        trigram_score = min(max(trigram_prob, 0.0), 1.0)

        # Component 3: Corpus frequency — logarithmic normalization — O(1)
        # Using log(freq+1) to handle zero frequencies gracefully
        # Normalized by max_log_freq to map to [0, 1]
        raw_freq = self.freq_map.get(candidate, 0)
        freq_score = math.log(raw_freq + 1) / self._max_log_freq if self._max_log_freq > 0 else 0.0

        # Component 4: User boost — capped at 1.0 per spec — O(1)
        # user_boost = profile_store.get_boost(user_id, candidate) / 10.0
        user_boost = min(user_boost_raw / 10.0, 1.0)

        # Composite score — weighted sum with EXACT weights — O(1)
        total = (
            self.W_PREFIX  * prefix_score +
            self.W_TRIGRAM * trigram_score +
            self.W_FREQ    * freq_score +
            self.W_USER    * user_boost
        )

        # Determine source label for UI display
        source = "tst" if is_prefix_match else ("trigram" if trigram_prob > 0 else "bktree")

        return ScoredCandidate(
            word=candidate,
            total_score=round(total, 6),
            prefix_score=prefix_score,
            trigram_prob=round(trigram_score, 6),
            freq_score=round(freq_score, 6),
            user_boost=round(user_boost, 6),
            source=source,
        )

    def rank_candidates(self, candidates: List[ScoredCandidate],
                        k: int = 5) -> List[ScoredCandidate]:
        """
        Extract top-K candidates using heapq.nlargest.

        heapq.nlargest uses a min-heap of size K internally:
            - Push first K elements onto the heap
            - For each remaining element, if it's larger than heap root,
              replace root and re-heapify
            - Final heap contains the K largest elements

        Args:
            candidates: List of all scored candidates.
            k:          Number of top candidates to return.

        Returns:
            Top-K candidates sorted by total_score descending.

        Complexity:
            O(N log K) where N = len(candidates), K = k.
            This is better than O(N log N) full sort when K << N.
        """
        if not candidates:
            return []

        # heapq.nlargest — O(N log K) using min-heap of size K
        # key=lambda extracts total_score for comparison
        top_k = heapq.nlargest(
            k,
            candidates,
            key=lambda c: c.total_score
        )

        return top_k

    def score_and_rank(self, candidate_words: List[str],
                       prefix_matches: set,
                       trigram_probs: Dict[str, float],
                       user_boosts: Dict[str, float],
                       k: int = 5) -> List[ScoredCandidate]:
        """
        Score all candidates and return top-K ranked results.

        This is the main entry point called by PredictionEngine.
        It scores every candidate using the composite formula,
        then uses heap-based top-K extraction.

        Args:
            candidate_words: Set of all candidate words (deduplicated).
            prefix_matches:  Set of words that came from TST prefix search.
            trigram_probs:   Dict of word → trigram probability.
            user_boosts:     Dict of word → user boost value.
            k:               Number of results to return.

        Returns:
            Top-K ScoredCandidate list, sorted by score descending.

        Complexity:
            O(N) for scoring all candidates + O(N log K) for top-K.
            Total: O(N log K).
        """
        # Score every candidate — O(N) where N = total candidates
        scored = []
        for word in candidate_words:
            is_prefix = word in prefix_matches
            tri_prob = trigram_probs.get(word, 0.0)
            boost = user_boosts.get(word, 0.0)

            scored_candidate = self.score(word, is_prefix, tri_prob, boost)
            scored.append(scored_candidate)

        # Top-K via heap — O(N log K)
        return self.rank_candidates(scored, k)

    def get_score_breakdown(self, candidate: ScoredCandidate) -> Dict[str, float]:
        """
        Return a readable breakdown of a candidate's score components.

        Used by the Internals Inspector panel in the UI to show
        exactly how each suggestion was scored.

        Args:
            candidate: A scored candidate.

        Returns:
            Dict with labeled score components and their weighted values.

        Complexity: O(1).
        """
        return {
            "prefix (×0.3)": round(candidate.prefix_score * self.W_PREFIX, 4),
            "trigram (×0.4)": round(candidate.trigram_prob * self.W_TRIGRAM, 4),
            "frequency (×0.2)": round(candidate.freq_score * self.W_FREQ, 4),
            "user_boost (×0.1)": round(candidate.user_boost * self.W_USER, 4),
            "TOTAL": candidate.total_score,
        }


# scorer.py: 210 lines | Key DS: Min-Heap (heapq.nlargest) | Complexity: O(N log K) ranking
