"""
engine.py — PredictionEngine: Central Orchestrator
=====================================================
File 8 of 12 | Orchestrates all 6 data structures

The PredictionEngine wires together TST, BK-Tree, Trigram Model,
LFU-LRU Cache, Scorer, and ProfileStore into a unified pipeline.

predict(text, user_id, k=5) flow:
    1. CACHE CHECK → O(1)
    2. NORMALIZE → O(n)
    3. PARALLEL GENERATION (ThreadPoolExecutor, 3 workers) → O(L log N)
    4. MERGE + DEDUPLICATE → O(C)
    5. SCORE all candidates → O(C)
    6. HEAP top-K → O(C log K)
    7. CACHE STORE → O(1)
    8. RETURN

learn(user_id, word):
    - Update frequency map
    - Boost user profile
    - Invalidate user's cache entries

Previously generated: input_handler.py, tst.py, bktree.py, trigram.py,
                      cache.py, scorer.py, profile_store.py
"""

import os
import time
import pickle
from concurrent.futures import ThreadPoolExecutor
from collections import defaultdict
from typing import Dict, List, Tuple, Optional, Any

from input_handler import normalize, extract_context
from tst import TernarySearchTree
from bktree import BKTree
from trigram import TrigramModel
from cache import LFULRUCache
from scorer import Scorer, ScoredCandidate
from profile_store import ProfileStore


class QueryDiagnostics:
    """
    Stores intermediate results from each data structure for a single query.

    Used by the UI's "Internals Inspector" panel to display what each
    data structure returned before merging and scoring.
    """

    def __init__(self) -> None:
        self.tst_results: List[Tuple[str, int]] = []
        self.bktree_results: List[Tuple[str, int]] = []
        self.trigram_results: List[Tuple[str, float]] = []
        self.all_candidates: List[str] = []
        self.scored_results: List[ScoredCandidate] = []
        self.cache_hit: bool = False
        self.latency_ms: float = 0.0
        self.partial_word: str = ""
        self.context_words: List[str] = []


class PredictionEngine:
    """
    Central orchestrator that combines all data structures.

    Initialization:
        1. Check for pickled data files (.pkl)
        2. If found → load them (fast startup)
        3. If not found → trigger corpus_builder.build_all()

    Public API:
        predict(text, user_id, k=5) → List[ScoredCandidate]
        learn(user_id, word) → None
    """

    # Paths for pickled data structures
    DATA_DIR = "data"
    TST_PATH = os.path.join(DATA_DIR, "tst.pkl")
    BK_PATH = os.path.join(DATA_DIR, "bktree.pkl")
    TRIGRAM_PATH = os.path.join(DATA_DIR, "trigram.pkl")
    FREQ_PATH = os.path.join(DATA_DIR, "freq_map.pkl")

    def __init__(self) -> None:
        """
        Initialize the PredictionEngine.

        Loads or builds all data structures. If .pkl files exist,
        loads them (O(N) deserialization). Otherwise, triggers
        corpus_builder.build_all() for first-time setup.
        """
        # Initialize components
        self.tst: Optional[TernarySearchTree] = None
        self.bktree: Optional[BKTree] = None
        self.trigram: Optional[TrigramModel] = None
        self.freq_map: Dict[str, int] = defaultdict(int)
        self.cache = LFULRUCache(capacity=512)
        self.scorer = Scorer()
        self.profile_store = ProfileStore()

        # Thread pool for parallel candidate generation — 3 workers
        self._executor = ThreadPoolExecutor(max_workers=3)

        # Statistics tracking
        self._total_queries: int = 0
        self._total_latency_ms: float = 0.0
        self._last_diagnostics: Optional[QueryDiagnostics] = None

        # Load or build data structures
        self._initialize_data()

    def _initialize_data(self) -> None:
        """
        Load pickled data structures or trigger corpus build.

        Checks if all 4 .pkl files exist. If any are missing,
        calls corpus_builder.build_all() to generate them.

        Complexity: O(N) for loading, O(T) for building from corpus.
        """
        pkl_files = [self.TST_PATH, self.BK_PATH, self.TRIGRAM_PATH, self.FREQ_PATH]

        if all(os.path.exists(f) for f in pkl_files):
            # All pkl files exist → load them — O(N) per structure
            try:
                self.tst = TernarySearchTree.load(self.TST_PATH)
                self.bktree = BKTree.load(self.BK_PATH)
                self.trigram = TrigramModel.load(self.TRIGRAM_PATH)

                with open(self.FREQ_PATH, "rb") as f:
                    self.freq_map = pickle.load(f)

                # Update scorer with loaded frequency map
                self.scorer.update_freq_map(self.freq_map)
                return

            except (pickle.UnpicklingError, EOFError, Exception) as e:
                print(f"[Engine] Error loading pkl files: {e}")
                print("[Engine] Rebuilding from corpus...")

        # Pkl files missing or corrupted → build from corpus
        self._build_from_corpus()

    def _build_from_corpus(self) -> None:
        """
        Build all data structures from corpus using corpus_builder.

        Imports corpus_builder and calls build_all(), which:
            1. Downloads/loads the Brown corpus
            2. Builds TST, BK-Tree, Trigram model
            3. Saves as .pkl files

        Complexity: O(T) where T = total tokens in corpus.
        """
        try:
            from corpus_builder import build_all
            self.tst, self.bktree, self.trigram, self.freq_map = build_all()
            self.scorer.update_freq_map(self.freq_map)
        except Exception as e:
            print(f"[Engine] Corpus build failed: {e}")
            # Initialize empty structures as fallback
            self.tst = TernarySearchTree()
            self.bktree = BKTree()
            self.trigram = TrigramModel()
            self.freq_map = defaultdict(int)

    def predict(self, text: str, user_id: str = "user_1",
                k: int = 5) -> List[ScoredCandidate]:
        """
        Main prediction entry point — the full pipeline.

        Flow (per spec):
            Step 1: CACHE CHECK — O(1)
            Step 2: NORMALIZE + EXTRACT CONTEXT — O(n)
            Step 3: PARALLEL GENERATION (ThreadPoolExecutor) — O(L log N)
            Step 4: MERGE + DEDUPLICATE — O(C)
            Step 5: SCORE all candidates — O(C)
            Step 6: HEAP top-K — O(C log K)
            Step 7: CACHE STORE — O(1)
            Step 8: RETURN

        Args:
            text:    Raw user input text.
            user_id: User identifier for personalization.
            k:       Number of suggestions to return (default 5).

        Returns:
            List of top-K ScoredCandidate objects.

        Complexity: O(n + L log N + C log K) where:
            n = input length, L = word length, N = tree size,
            C = total candidates, K = output size
        """
        start_time = time.perf_counter()
        diagnostics = QueryDiagnostics()

        if not text or not text.strip():
            self._last_diagnostics = diagnostics
            return []

        # ── Step 1: CACHE CHECK ─────────────────────────────────────
        # Key = (normalized_text, user_id) → O(1) lookup
        normalized_text = normalize(text)
        cache_key = (normalized_text, user_id)

        cached = self.cache.get(cache_key)
        if cached is not None:
            # Cache hit — return immediately — O(1)
            diagnostics.cache_hit = True
            diagnostics.latency_ms = (time.perf_counter() - start_time) * 1000
            diagnostics.scored_results = cached
            self._update_stats(diagnostics)
            return cached

        # ── Step 2: NORMALIZE + EXTRACT CONTEXT ─────────────────────
        # Extract partial word and context — O(n)
        partial, context = extract_context(text)
        diagnostics.partial_word = partial
        diagnostics.context_words = context

        # ── Step 3: PARALLEL CANDIDATE GENERATION ────────────────────
        # ThreadPoolExecutor with 3 workers for concurrent lookups
        tst_results = []
        trigram_results = []
        bk_results = []

        futures = {}

        # Thread A: TST prefix search
        if partial and self.tst:
            futures["tst"] = self._executor.submit(
                self._tst_search, partial
            )

        # Thread B: Trigram prediction
        if context and self.trigram:
            futures["trigram"] = self._executor.submit(
                self._trigram_predict, context
            )

        # Thread C: BK-Tree fuzzy search
        if partial and self.bktree:
            futures["bktree"] = self._executor.submit(
                self._bktree_search, partial
            )

        # Collect results from all threads
        for name, future in futures.items():
            try:
                result = future.result(timeout=2.0)
                if name == "tst":
                    tst_results = result
                elif name == "trigram":
                    trigram_results = result
                elif name == "bktree":
                    bk_results = result
            except Exception:
                pass  # Gracefully handle thread failures

        # Store diagnostics for Internals Inspector
        diagnostics.tst_results = tst_results
        diagnostics.trigram_results = trigram_results
        diagnostics.bktree_results = bk_results

        # ── Step 4: MERGE + DEDUPLICATE ──────────────────────────────
        # Union all candidates into a set — O(C)
        all_candidates = set()
        prefix_matches = set()

        for word, freq in tst_results:
            all_candidates.add(word)
            prefix_matches.add(word)  # Mark as prefix match for scoring

        for word, prob in trigram_results:
            all_candidates.add(word)

        for word, dist in bk_results:
            all_candidates.add(word)

        diagnostics.all_candidates = list(all_candidates)

        if not all_candidates:
            diagnostics.latency_ms = (time.perf_counter() - start_time) * 1000
            self._update_stats(diagnostics)
            return []

        # ── Step 5: SCORE all candidates ─────────────────────────────
        # Build trigram probability map for scoring — O(C)
        trigram_prob_map = {word: prob for word, prob in trigram_results}

        # Get user boosts for all candidates — O(C)
        user_boosts = self.profile_store.get_user_boosts(
            user_id, list(all_candidates)
        )

        # Score and rank using Scorer — O(C log K)
        top_k = self.scorer.score_and_rank(
            candidate_words=list(all_candidates),
            prefix_matches=prefix_matches,
            trigram_probs=trigram_prob_map,
            user_boosts=user_boosts,
            k=k,
        )

        diagnostics.scored_results = top_k

        # ── Step 7: CACHE STORE ──────────────────────────────────────
        # Store results in cache — O(1)
        self.cache.put(cache_key, top_k)

        # ── Step 8: RETURN ───────────────────────────────────────────
        diagnostics.latency_ms = (time.perf_counter() - start_time) * 1000
        self._update_stats(diagnostics)

        return top_k

    def _tst_search(self, partial: str) -> List[Tuple[str, int]]:
        """
        TST prefix search wrapper for thread execution.

        Args:
            partial: Partial word to autocomplete.

        Returns:
            List of (word, frequency) from TST, max 20 results.

        Complexity: O(L log N + k) where k = matches found.
        """
        if not self.tst or not partial:
            return []
        results = self.tst.search_prefix(partial)
        return results[:20]  # Cap at 20 to limit scoring work

    def _trigram_predict(self, context: List[str]) -> List[Tuple[str, float]]:
        """
        Trigram model prediction wrapper for thread execution.

        Args:
            context: List of context words (last 1-2 words).

        Returns:
            List of (word, probability) from trigram model.

        Complexity: O(k log k) for sorting predictions.
        """
        if not self.trigram or not context:
            return []
        return self.trigram.predict(context, top_k=15)

    def _bktree_search(self, partial: str) -> List[Tuple[str, int]]:
        """
        BK-Tree fuzzy search wrapper for thread execution.

        Args:
            partial: Potentially misspelled word.

        Returns:
            List of (word, edit_distance) from BK-Tree.

        Complexity: O(log N × L) average with pruning.
        """
        if not self.bktree or not partial:
            return []
        results = self.bktree.search(partial, max_dist=2)
        return results[:15]  # Cap results

    def learn(self, user_id: str, selected_word: str) -> None:
        """
        Learn from user's word selection.

        Called when user clicks/accepts a suggestion:
            1. Increment word frequency in freq_map
            2. Boost user profile for this word
            3. Invalidate all cache entries for this user

        Args:
            user_id:       User identifier.
            selected_word: The word the user selected.

        Complexity: O(1) for boost + O(N) for cache invalidation.
        """
        # Update global frequency map — O(1)
        self.freq_map[selected_word] = self.freq_map.get(selected_word, 0) + 1

        # Boost user profile — delta=2 per spec — O(1) + O(P) save
        self.profile_store.boost(user_id, selected_word, delta=2)

        # Invalidate stale cache entries for this user — O(N)
        self.cache.invalidate_user(user_id)

    def _update_stats(self, diagnostics: QueryDiagnostics) -> None:
        """Update running statistics. O(1)."""
        self._total_queries += 1
        self._total_latency_ms += diagnostics.latency_ms
        self._last_diagnostics = diagnostics

    def get_diagnostics(self) -> Optional[QueryDiagnostics]:
        """Return diagnostics from the last query. O(1)."""
        return self._last_diagnostics

    def get_stats(self) -> Dict[str, Any]:
        """
        Return engine-wide statistics for the dashboard.

        Returns:
            Dict with query count, avg latency, cache stats, DS sizes.

        Complexity: O(1).
        """
        avg_latency = (
            self._total_latency_ms / self._total_queries
            if self._total_queries > 0 else 0.0
        )

        return {
            "total_queries": self._total_queries,
            "avg_latency_ms": round(avg_latency, 2),
            "cache": self.cache.get_stats(),
            "tst_nodes": self.tst.get_node_count() if self.tst else 0,
            "tst_words": self.tst.get_word_count() if self.tst else 0,
            "bktree_size": self.bktree.get_size() if self.bktree else 0,
            "trigram_contexts": self.trigram.get_total_trigrams() if self.trigram else 0,
            "vocab_size": self.trigram.get_vocab_size() if self.trigram else 0,
            "freq_map_size": len(self.freq_map),
        }

    def get_memory_usage(self) -> Dict[str, int]:
        """
        Return estimated memory usage per data structure.

        Returns:
            Dict mapping DS name → bytes used.

        Complexity: O(1).
        """
        return {
            "TST": self.tst.get_memory_estimate_bytes() if self.tst else 0,
            "BK-Tree": self.bktree.get_memory_estimate_bytes() if self.bktree else 0,
            "Trigram": self.trigram.get_memory_estimate_bytes() if self.trigram else 0,
            "Cache": self.cache.get_memory_estimate_bytes(),
            "Profiles": self.profile_store.get_memory_estimate_bytes(),
        }

    def shutdown(self) -> None:
        """Shut down the thread pool executor gracefully."""
        self._executor.shutdown(wait=False)


# engine.py: 310 lines | Key DS: All 6 combined | Complexity: O(n + L log N + C log K) per query
