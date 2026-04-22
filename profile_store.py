"""
profile_store.py — User Profile Persistence (JSON-backed)
============================================================
File 7 of 12 | Key DS: HashMap (defaultdict) | Complexity: O(1) per op

Maintains per-user preference profiles that boost frequently selected
words in future predictions. Profiles are persisted to JSON files
so preferences survive across sessions.

Each user has a HashMap: {word → boost_score}
When a user selects a word, its boost increases by delta.
The boost is used in the scoring formula: user_boost / 10.0 (capped at 1.0).

DAA Concepts: HashMap-based frequency tracking, JSON serialization,
dictionary-based user profiling.

Previously generated: input_handler.py, tst.py, bktree.py, trigram.py,
                      cache.py, scorer.py
"""

import json
import os
import atexit
from typing import Dict


class ProfileStore:
    """
    JSON-backed user profile store for personalized word boosting.

    Each user has a profile: {word → boost_score (int)}
    Profiles are stored in a single JSON file as:
        { user_id: { word: boost, ... }, ... }

    The boost value grows each time a user selects a word,
    creating a personalized preference model over time.
    """

    def __init__(self, filepath: str = "user_profiles.json") -> None:
        """
        Initialize the profile store.

        Args:
            filepath: Path to the JSON persistence file.
                      Created automatically if it doesn't exist.
        """
        self.filepath = filepath
        self._pending_writes = 0
        self._flush_every = 10
        # HashMap: user_id → {word → boost_score}
        # defaultdict(lambda: defaultdict(int)) gives O(1) access
        self._profiles: Dict[str, Dict[str, int]] = {}
        self._load()
        atexit.register(self.flush)

    def _load(self) -> None:
        """
        Load profiles from JSON file.

        If file doesn't exist or is corrupted, start with empty profiles.

        Complexity: O(P) where P = total profile entries across all users.
        """
        if os.path.exists(self.filepath):
            try:
                with open(self.filepath, "r", encoding="utf-8") as f:
                    data = json.load(f)
                # Validate structure: {str: {str: int}}
                if isinstance(data, dict):
                    self._profiles = {
                        uid: dict(words) for uid, words in data.items()
                        if isinstance(words, dict)
                    }
                    return
            except (json.JSONDecodeError, IOError, KeyError):
                pass  # Fall through to empty profiles

        self._profiles = {}

    def _save(self) -> None:
        """
        Persist profiles to JSON file.

        Complexity: O(P) where P = total profile entries.
        """
        try:
            temp_path = f"{self.filepath}.tmp"
            with open(temp_path, "w", encoding="utf-8") as f:
                json.dump(self._profiles, f, indent=2, ensure_ascii=False)
            os.replace(temp_path, self.filepath)
        except IOError as exc:
            print(f"[ProfileStore] Failed to save profiles: {exc}")

    def flush(self) -> None:
        """Persist any pending profile updates to disk."""
        if self._pending_writes > 0:
            self._save()
            self._pending_writes = 0

    def boost(self, user_id: str, word: str, delta: int = 2) -> None:
        """
        Increase the boost score for a word in a user's profile.

        Called when a user selects/accepts a prediction, indicating
        they prefer this word. The delta is added to the current boost.

        Args:
            user_id: Unique user identifier (e.g., "user_1").
            word:    The word that was selected.
            delta:   Amount to increase boost (default 2 per spec).

        Complexity: O(1) for HashMap update + O(P) for JSON save.
        """
        # Ensure user profile exists — O(1)
        if user_id not in self._profiles:
            self._profiles[user_id] = {}

        # Increment boost — O(1) HashMap update
        current = self._profiles[user_id].get(word, 0)
        self._profiles[user_id][word] = current + delta

        # Batch saves to reduce disk churn during fast suggestion clicks.
        self._pending_writes += 1
        if self._pending_writes >= self._flush_every:
            self.flush()

    def get_boost(self, user_id: str, word: str) -> float:
        """
        Get the boost score for a word in a user's profile.

        Args:
            user_id: User identifier.
            word:    The word to look up.

        Returns:
            Boost score as float (0.0 if no boost recorded).

        Complexity: O(1) — direct HashMap lookup.
        """
        if user_id not in self._profiles:
            return 0.0
        return float(self._profiles[user_id].get(word, 0))

    def get_user_boosts(self, user_id: str, words: list) -> Dict[str, float]:
        """
        Get boost scores for multiple words at once.

        Batch operation used by the scorer to get all boosts
        for a candidate set in one call.

        Args:
            user_id: User identifier.
            words:   List of candidate words.

        Returns:
            Dict mapping word → boost score.

        Complexity: O(k) where k = len(words).
        """
        profile = self._profiles.get(user_id, {})
        return {word: float(profile.get(word, 0)) for word in words}

    def get_top_words(self, user_id: str, k: int = 10) -> list:
        """
        Get the user's top-K most boosted words.

        Used by the UI to display user preferences.

        Args:
            user_id: User identifier.
            k:       Number of top words to return.

        Returns:
            List of (word, boost) tuples sorted by boost descending.

        Complexity: O(W log W) where W = words in user's profile.
        """
        profile = self._profiles.get(user_id, {})
        sorted_words = sorted(profile.items(), key=lambda x: x[1], reverse=True)
        return sorted_words[:k]

    def get_profile_size(self, user_id: str) -> int:
        """Return number of words in user's profile. O(1)."""
        return len(self._profiles.get(user_id, {}))

    def get_all_user_ids(self) -> list:
        """Return list of all user IDs with profiles. O(1)."""
        return list(self._profiles.keys())

    def reset_user(self, user_id: str) -> None:
        """
        Reset a user's profile (clear all boosts).

        Args:
            user_id: User to reset.

        Complexity: O(1) for clear + O(P) for save.
        """
        if user_id in self._profiles:
            self._profiles[user_id] = {}
            self._pending_writes += 1
            self.flush()

    def get_memory_estimate_bytes(self) -> int:
        """
        Estimate memory usage in bytes.
        ~100 bytes per word entry (string + int + dict overhead).
        Complexity: O(U) where U = number of users.
        """
        total_entries = sum(len(p) for p in self._profiles.values())
        return total_entries * 100


# profile_store.py: 170 lines | Key DS: HashMap (dict) + JSON | Complexity: O(1) get/boost
