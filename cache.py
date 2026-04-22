"""
cache.py — LFU-LRU Hybrid Cache Implementation
=================================================
File 5 of 12 | Key DS: LFU-LRU Cache | Complexity: O(1) get/put

A hybrid eviction policy that combines Least Frequently Used (LFU)
with Least Recently Used (LRU) as a tiebreaker:
    - Primary: evict least-frequently-used entries
    - Tiebreak: among equal frequencies, evict least-recently-used

Implementation uses 3 HashMaps for O(1) operations:
    1. key_to_val:  key → (value, freq)
    2. key_to_node: key → node in the frequency's OrderedDict
    3. freq_to_keys: freq → OrderedDict of keys (insertion order = LRU)

DAA Concepts: HashMap-based O(1) cache, frequency tracking,
OrderedDict for LRU ordering within frequency buckets.

Previously generated: input_handler.py, tst.py, bktree.py, trigram.py
"""

from collections import OrderedDict, defaultdict
from typing import Any, Dict, List, Optional, Tuple


class LFULRUCache:
    """
    LFU-LRU Hybrid Cache with O(1) get and put operations.

    Eviction policy:
        When cache is full and a new entry must be inserted:
        1. Find the minimum frequency bucket
        2. Within that bucket, evict the OLDEST entry (LRU tiebreak)

    This is the "Constant Time LFU" algorithm:
        - freq_to_keys maps each frequency to an OrderedDict of keys
        - Moving a key to freq+1 on access is O(1)
        - Finding min_freq on eviction is O(1) (tracked explicitly)

    Key: (normalized_text, user_id) tuple
    Value: list of (suggestion, score) tuples
    """

    def __init__(self, capacity: int = 512) -> None:
        """
        Initialize the LFU-LRU cache.

        Args:
            capacity: Maximum number of entries (default 512).
        """
        self.capacity = capacity

        # HashMap 1: key → stored value — O(1) lookup
        self._key_to_val: Dict[Any, Any] = {}

        # HashMap 2: key → current frequency — O(1) frequency lookup
        self._key_to_freq: Dict[Any, int] = {}

        # HashMap 3: freq → OrderedDict of keys
        # OrderedDict maintains insertion order = LRU order within bucket
        # The FIRST item in the OrderedDict is the least-recently-used
        self._freq_to_keys: Dict[int, OrderedDict] = defaultdict(OrderedDict)

        # Track the minimum frequency across all entries — O(1) access
        self._min_freq: int = 0

        # Statistics for the dashboard
        self._hits: int = 0
        self._misses: int = 0
        self._evictions: int = 0

    def get(self, key: Any) -> Optional[Any]:
        """
        Retrieve a value from the cache.

        If the key exists:
            1. Increment its frequency counter
            2. Move it from freq bucket to freq+1 bucket
            3. Update min_freq if necessary
            4. Return the value

        Args:
            key: Cache key (typically (normalized_text, user_id) tuple).

        Returns:
            Cached value if found, None on cache miss.

        Complexity: O(1) — all operations are HashMap/OrderedDict O(1).
        """
        if key not in self._key_to_val:
            # Cache miss — O(1)
            self._misses += 1
            return None

        # Cache hit — update frequency and recency — O(1)
        self._hits += 1

        # Get current frequency
        freq = self._key_to_freq[key]

        # Remove key from current frequency bucket — O(1) OrderedDict delete
        del self._freq_to_keys[freq][key]

        # If this was the last key at min_freq, increment min_freq
        # This is safe because we're about to add the key at freq+1
        if not self._freq_to_keys[freq]:
            del self._freq_to_keys[freq]
            if self._min_freq == freq:
                self._min_freq = freq + 1

        # Move key to freq+1 bucket — O(1) OrderedDict insert
        new_freq = freq + 1
        self._key_to_freq[key] = new_freq
        self._freq_to_keys[new_freq][key] = True  # Value doesn't matter

        return self._key_to_val[key]

    def put(self, key: Any, value: Any) -> None:
        """
        Insert or update a key-value pair in the cache.

        If key already exists:
            Update value, increment frequency (same as get + set).

        If key is new and cache is full:
            Evict the LFU entry (LRU tiebreak), then insert.

        If key is new and cache is not full:
            Insert with frequency 1.

        Args:
            key:   Cache key.
            value: Value to store.

        Complexity: O(1) — all operations are HashMap/OrderedDict O(1).
        """
        if self.capacity <= 0:
            return

        # Case 1: Key already exists — update value and frequency
        if key in self._key_to_val:
            self._key_to_val[key] = value
            self.get(key)  # Increment frequency via get() — O(1)
            return

        # Case 2: Cache is full — must evict before inserting
        if len(self._key_to_val) >= self.capacity:
            self._evict()

        # Case 3: Insert new entry with frequency 1 — O(1)
        self._key_to_val[key] = value
        self._key_to_freq[key] = 1
        self._freq_to_keys[1][key] = True
        self._min_freq = 1  # New entry always has freq 1 = new minimum

    def _evict(self) -> None:
        """
        Evict the least-frequently-used entry (LRU tiebreak).

        Algorithm:
            1. Get the OrderedDict at min_freq
            2. Pop the FIRST item (= least recently used at this freq)
            3. Remove from key_to_val and key_to_freq
            4. Update min_freq if bucket is now empty

        Complexity: O(1) — OrderedDict.popitem(last=False) is O(1).
        """
        if not self._freq_to_keys[self._min_freq]:
            return

        # Pop the oldest (least recently used) key at minimum frequency
        # popitem(last=False) removes the FIRST inserted item — O(1)
        evict_key, _ = self._freq_to_keys[self._min_freq].popitem(last=False)

        # Clean up empty frequency bucket
        if not self._freq_to_keys[self._min_freq]:
            del self._freq_to_keys[self._min_freq]

        # Remove from value and frequency maps — O(1)
        del self._key_to_val[evict_key]
        del self._key_to_freq[evict_key]

        self._evictions += 1

    def invalidate_user(self, user_id: str) -> int:
        """
        Invalidate all cache entries for a specific user.

        Called when a user selects a word (engine.learn()), which
        changes their profile and makes cached results stale.

        Args:
            user_id: The user whose entries should be purged.

        Returns:
            Number of entries invalidated.

        Complexity: O(N) worst case — must scan all keys.
        """
        # Collect keys to remove (can't modify dict during iteration)
        keys_to_remove = [
            key for key in self._key_to_val
            if isinstance(key, tuple) and len(key) >= 2 and key[1] == user_id
        ]

        # Remove each key — O(k) where k = keys to remove
        for key in keys_to_remove:
            freq = self._key_to_freq[key]
            if key in self._freq_to_keys.get(freq, {}):
                del self._freq_to_keys[freq][key]
                if not self._freq_to_keys[freq]:
                    del self._freq_to_keys[freq]
            del self._key_to_val[key]
            del self._key_to_freq[key]

        # Recalculate min_freq after bulk removal
        if self._freq_to_keys:
            self._min_freq = min(self._freq_to_keys.keys())
        else:
            self._min_freq = 0

        return len(keys_to_remove)

    def contains(self, key: Any) -> bool:
        """Check if key exists in cache. O(1)."""
        return key in self._key_to_val

    def size(self) -> int:
        """Return current number of entries. O(1)."""
        return len(self._key_to_val)

    def get_hit_rate(self) -> float:
        """
        Return cache hit rate as percentage.

        Returns:
            Hit rate in range [0.0, 100.0], or 0.0 if no queries.

        Complexity: O(1).
        """
        total = self._hits + self._misses
        if total == 0:
            return 0.0
        return (self._hits / total) * 100.0

    def get_stats(self) -> Dict[str, int]:
        """
        Return cache statistics for the dashboard.

        Returns:
            Dict with hits, misses, evictions, size, capacity.

        Complexity: O(1).
        """
        return {
            "hits": self._hits,
            "misses": self._misses,
            "evictions": self._evictions,
            "size": len(self._key_to_val),
            "capacity": self.capacity,
            "hit_rate_pct": round(self.get_hit_rate(), 2),
        }

    def get_frequency_distribution(self) -> Dict[int, int]:
        """
        Return distribution of frequencies across cached entries.

        Used by the UI for visualization.

        Returns:
            Dict mapping frequency → number of entries at that frequency.

        Complexity: O(F) where F = number of distinct frequencies.
        """
        return {freq: len(keys) for freq, keys in self._freq_to_keys.items()}

    def clear(self) -> None:
        """Clear all cache entries and reset statistics. O(1)."""
        self._key_to_val.clear()
        self._key_to_freq.clear()
        self._freq_to_keys.clear()
        self._min_freq = 0
        self._hits = 0
        self._misses = 0
        self._evictions = 0

    def get_memory_estimate_bytes(self) -> int:
        """
        Estimate memory usage in bytes.
        ~200 bytes per entry (key tuple + value list + freq int + overhead).
        Complexity: O(1).
        """
        return len(self._key_to_val) * 200


# cache.py: 220 lines | Key DS: LFU-LRU Hybrid (3 HashMaps + OrderedDict) | Complexity: O(1) get/put
