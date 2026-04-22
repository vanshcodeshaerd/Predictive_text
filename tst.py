"""
tst.py — Ternary Search Tree Implementation
=============================================
File 2 of 12 | Key DS: Ternary Search Tree | Complexity: O(L log N)

A TST is a trie-variant where each node has 3 children: left (less),
middle (equal), right (greater). This makes TSTs ~3x more memory
efficient than standard 26-way tries.

DAA Concepts: Recursive 3-way branching, DFS traversal, frequency ranking.
"""

from dataclasses import dataclass, field
from typing import List, Optional, Tuple
import pickle


@dataclass
class TSTNode:
    """
    Single node in the Ternary Search Tree.

    Attributes:
        char:      Character stored at this node.
        left:      Pointer to left child (chars < this char).
        mid:       Pointer to middle child (chars == this char, advance index).
        right:     Pointer to right child (chars > this char).
        is_end:    True if this node marks end of a complete word.
        frequency: Corpus frequency count for the word ending here.
    """
    char: str
    left: Optional["TSTNode"] = field(default=None, repr=False)
    mid: Optional["TSTNode"] = field(default=None, repr=False)
    right: Optional["TSTNode"] = field(default=None, repr=False)
    is_end: bool = False
    frequency: int = 0


class TernarySearchTree:
    """
    TST for prefix-based autocomplete with frequency ranking.

    Supports: insert, exact search, prefix autocomplete, serialization.
    """

    def __init__(self) -> None:
        """Initialize an empty Ternary Search Tree."""
        self.root: Optional[TSTNode] = None
        self._node_count: int = 0
        self._word_count: int = 0

    def insert(self, word: str, freq: int = 1) -> None:
        """
        Insert a word into the TST with its corpus frequency.

        Algorithm: Compare char → go left/right/middle accordingly.
        At end of word, mark node as endpoint with frequency.

        Args:
            word: The word to insert (non-empty string).
            freq: Corpus frequency count (default 1).

        Complexity: O(L log N) where L=len(word), N=branching factor.
        """
        if not word or not isinstance(word, str):
            return
        self.root = self._insert(self.root, word, 0, freq)

    def _insert(self, node: Optional[TSTNode], word: str,
                index: int, freq: int) -> TSTNode:
        """
        Recursive TST insertion helper.

        Comparison logic at each level:
            word[index] < node.char  → recurse left  (same index)
            word[index] > node.char  → recurse right (same index)
            word[index] == node.char → recurse mid   (index + 1)

        Complexity: O(L log N) time, O(L) stack depth worst case.
        """
        char = word[index]

        if node is None:
            # Create new node — O(1)
            node = TSTNode(char=char)
            self._node_count += 1

        if char < node.char:
            # Char smaller → go left, index stays same
            node.left = self._insert(node.left, word, index, freq)
        elif char > node.char:
            # Char larger → go right, index stays same
            node.right = self._insert(node.right, word, index, freq)
        elif index < len(word) - 1:
            # Char matches, more chars remain → go mid, advance index
            node.mid = self._insert(node.mid, word, index + 1, freq)
        else:
            # Char matches, last char → mark end of word
            if not node.is_end:
                self._word_count += 1
            node.is_end = True
            node.frequency = freq

        return node

    def search(self, word: str) -> Optional[int]:
        """
        Exact word lookup. Returns frequency if found, None otherwise.

        Complexity: O(L log N) where L = len(word).
        """
        if not word:
            return None
        node = self._search_node(self.root, word, 0)
        if node is not None and node.is_end:
            return node.frequency
        return None

    def _search_node(self, node: Optional[TSTNode], word: str,
                     index: int) -> Optional[TSTNode]:
        """
        Recursive helper: find node at last character of word.

        Same traversal as _insert but without creating nodes.
        Complexity: O(L log N).
        """
        if node is None:
            return None

        char = word[index]

        if char < node.char:
            return self._search_node(node.left, word, index)
        elif char > node.char:
            return self._search_node(node.right, word, index)
        elif index < len(word) - 1:
            return self._search_node(node.mid, word, index + 1)
        else:
            return node

    def search_prefix(self, prefix: str) -> List[Tuple[str, int]]:
        """
        Find all words starting with the given prefix.

        Algorithm:
            1. Navigate to prefix's terminal node — O(L log N)
            2. If terminal is end-of-word, include prefix itself
            3. DFS the middle subtree collecting completions — O(k)
            4. Sort results by frequency descending — O(k log k)

        Args:
            prefix: The prefix to autocomplete.

        Returns:
            List of (word, frequency) tuples, sorted by frequency desc.

        Complexity: O(L log N + k log k) where k = number of matches.
        """
        if not prefix:
            return []

        results: List[Tuple[str, int]] = []

        # Step 1: Find the node at end of prefix path — O(L log N)
        node = self._search_node(self.root, prefix, 0)
        if node is None:
            return []

        # Step 2: Include prefix if it's a complete word
        if node.is_end:
            results.append((prefix, node.frequency))

        # Step 3: DFS through middle subtree for all continuations — O(k)
        self._collect_words(node.mid, prefix, results)

        # Step 4: Sort by frequency descending — O(k log k)
        results.sort(key=lambda x: x[1], reverse=True)
        return results

    def _collect_words(self, node: Optional[TSTNode], current_prefix: str,
                       results: List[Tuple[str, int]]) -> None:
        """
        In-order DFS to collect all words from a subtree.

        Traversal order: left → current → middle → right.
        Each node visited exactly once → O(k).
        """
        if node is None:
            return

        # Traverse left subtree (smaller characters)
        self._collect_words(node.left, current_prefix, results)

        # Process current: append char to prefix
        new_prefix = current_prefix + node.char
        if node.is_end:
            results.append((new_prefix, node.frequency))

        # Traverse middle subtree (continue building word)
        self._collect_words(node.mid, new_prefix, results)

        # Traverse right subtree (larger characters)
        self._collect_words(node.right, current_prefix, results)

    def contains(self, word: str) -> bool:
        """Check if word exists in TST. O(L log N)."""
        return self.search(word) is not None

    def get_node_count(self) -> int:
        """Total nodes in tree. O(1) — maintained incrementally."""
        return self._node_count

    def get_word_count(self) -> int:
        """Total words stored. O(1) — maintained incrementally."""
        return self._word_count

    def get_memory_estimate_bytes(self) -> int:
        """
        Estimate memory usage in bytes.

        Each TSTNode ≈ 130 bytes (char + 3 pointers + bool + int + overhead).
        Complexity: O(1).
        """
        return self._node_count * 130

    def save(self, filepath: str) -> None:
        """Serialize TST to disk via pickle. O(N)."""
        with open(filepath, "wb") as f:
            pickle.dump(self, f, protocol=pickle.HIGHEST_PROTOCOL)

    @staticmethod
    def load(filepath: str) -> "TernarySearchTree":
        """Deserialize TST from pickle file. O(N)."""
        with open(filepath, "rb") as f:
            return pickle.load(f)


# tst.py: 195 lines | Key DS: Ternary Search Tree | Complexity: O(L log N) insert/search
