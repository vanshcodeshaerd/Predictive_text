"""
bktree.py — BK-Tree (Burkhard-Keller Tree) + Levenshtein Distance
===================================================================
File 3 of 12 | Key DS: BK-Tree | Complexity: O(log N) avg query

A BK-Tree is a metric tree for fast fuzzy string matching. It exploits
the triangle inequality of the Levenshtein distance metric to prune
the search space, typically examining only ~10% of stored words.

DAA Concepts: Metric space search, DP-based edit distance, triangle
inequality pruning, recursive tree construction.

Previously generated: input_handler.py, tst.py
"""

from typing import List, Tuple, Dict, Optional
import pickle


def levenshtein_distance(s1: str, s2: str) -> int:
    """
    Compute the Levenshtein (edit) distance between two strings.

    Uses the standard dynamic programming matrix approach.
    The edit distance is the minimum number of single-character
    insertions, deletions, or substitutions to transform s1 into s2.

    Args:
        s1: First string.
        s2: Second string.

    Returns:
        Integer edit distance between s1 and s2.

    Complexity:
        Time:  O(m × n) where m = len(s1), n = len(s2).
        Space: O(min(m, n)) — uses two-row optimization.
    """
    # Optimization: ensure s1 is the shorter string to minimize space
    if len(s1) > len(s2):
        s1, s2 = s2, s1

    m, n = len(s1), len(s2)

    # Base cases — O(1)
    if m == 0:
        return n
    if n == 0:
        return m

    # Two-row DP optimization — O(min(m,n)) space instead of O(m×n)
    # prev_row represents dp[i-1][...], curr_row represents dp[i][...]
    prev_row = list(range(n + 1))  # Base case: transforming "" to s2[:j]
    curr_row = [0] * (n + 1)

    # Fill the DP matrix row by row — O(m × n) time
    for i in range(1, m + 1):
        # First column: transforming s1[:i] to "" costs i deletions
        curr_row[0] = i

        for j in range(1, n + 1):
            if s1[i - 1] == s2[j - 1]:
                # Characters match → no operation needed, take diagonal
                curr_row[j] = prev_row[j - 1]
            else:
                # Characters differ → min of three operations:
                #   prev_row[j-1] + 1  = substitution (diagonal + 1)
                #   prev_row[j] + 1    = deletion     (above + 1)
                #   curr_row[j-1] + 1  = insertion     (left + 1)
                curr_row[j] = 1 + min(
                    prev_row[j - 1],  # substitution
                    prev_row[j],      # deletion
                    curr_row[j - 1]   # insertion
                )

        # Swap rows — O(1) pointer swap
        prev_row, curr_row = curr_row, prev_row

    # Result is in prev_row[n] after the final swap
    return prev_row[n]


class BKNode:
    """
    A node in the BK-Tree.

    Each node stores a word and a dictionary of children keyed by
    Levenshtein distance. A child at key d means it is exactly d
    edits away from this node's word.

    Attributes:
        word:     The word stored at this node.
        children: Dict mapping distance → child BKNode.
    """

    def __init__(self, word: str) -> None:
        """
        Initialize a BK-Tree node.

        Args:
            word: The word to store at this node.
        """
        self.word: str = word
        self.children: Dict[int, "BKNode"] = {}


class BKTree:
    """
    BK-Tree for fuzzy string matching using Levenshtein distance.

    Used by the prediction engine when TST autocomplete returns no
    results — indicating the user likely misspelled a word. The
    BK-Tree efficiently finds all dictionary words within a given
    edit distance threshold.

    Construction:
        First word → root. Each subsequent word: compute distance to
        current node, recurse into child at that distance (or create).

    Query:
        Given query q and max_dist n, compute d = dist(q, node.word).
        If d ≤ n, node.word is a match. Recurse only into children
        with edge distance e in range [d-n, d+n] — this is the
        triangle inequality pruning that skips ~90% of nodes.
    """

    def __init__(self) -> None:
        """Initialize an empty BK-Tree."""
        self.root: Optional[BKNode] = None
        self._size: int = 0  # Total words in tree
        self._nodes_visited: int = 0  # Diagnostic: nodes checked per query

    def insert(self, word: str) -> None:
        """
        Insert a word into the BK-Tree.

        Algorithm:
            1. If tree is empty, word becomes root.
            2. Otherwise, compute distance to current node.
            3. If child exists at that distance, recurse into it.
            4. If no child at that distance, create new child node.

        Args:
            word: The word to insert.

        Complexity:
            Time:  O(L × depth) where L = word length (for distance calc),
                   depth = tree depth (typically O(log N)).
            Space: O(1) — only creates one new node.
        """
        if not word:
            return

        if self.root is None:
            # First word becomes the root — O(1)
            self.root = BKNode(word)
            self._size = 1
            return

        # Navigate tree to find insertion point — O(depth × L)
        current = self.root
        while True:
            # Compute edit distance between new word and current node
            d = levenshtein_distance(word, current.word)

            if d == 0:
                # Word already exists in tree — skip duplicate
                return

            if d in current.children:
                # Child exists at this distance → recurse deeper
                current = current.children[d]
            else:
                # No child at this distance → create new node here
                current.children[d] = BKNode(word)
                self._size += 1
                return

    def search(self, query: str, max_dist: int = 2) -> List[Tuple[str, int]]:
        """
        Find all words within max_dist edits of the query.

        Algorithm (triangle inequality pruning):
            1. Compute d = distance(query, node.word)
            2. If d ≤ max_dist → add node.word to results
            3. Only recurse into children with edge distance e where
               d - max_dist ≤ e ≤ d + max_dist
            This prunes branches that CANNOT contain matches.

        Args:
            query:    The (possibly misspelled) word to search for.
            max_dist: Maximum allowed edit distance (default 2).

        Returns:
            List of (word, edit_distance) sorted by distance ascending.

        Complexity:
            Average: O(log N × L) — prunes ~90% of tree.
            Worst:   O(N × L) — when max_dist is very large.
        """
        if self.root is None or not query:
            return []

        self._nodes_visited = 0  # Reset diagnostic counter
        results: List[Tuple[str, int]] = []

        # Start recursive search from root
        self._search_recursive(self.root, query, max_dist, results)

        # Sort by edit distance ascending — closest matches first
        results.sort(key=lambda x: x[1])  # O(k log k)
        return results

    def _search_recursive(self, node: BKNode, query: str,
                          max_dist: int,
                          results: List[Tuple[str, int]]) -> None:
        """
        Recursive BK-Tree search with triangle inequality pruning.

        The key insight: if dist(query, node) = d, then any word w in
        the subtree rooted at child[e] satisfies:
            |d - e| ≤ dist(query, w) ≤ d + e

        So we only need to check children where e is in [d-n, d+n]
        where n = max_dist. This eliminates most subtrees.

        Complexity: O(log N × L) average due to pruning.
        """
        self._nodes_visited += 1

        # Compute distance between query and this node's word — O(L)
        d = levenshtein_distance(query, node.word)

        # If within threshold, this word is a match
        if d <= max_dist:
            results.append((node.word, d))

        # Triangle inequality pruning:
        # Only visit children whose edge distance is in [d-max_dist, d+max_dist]
        low = d - max_dist   # Lower bound of candidate range
        high = d + max_dist  # Upper bound of candidate range

        for edge_dist, child in node.children.items():
            # Only recurse if this child COULD contain matches
            if low <= edge_dist <= high:
                self._search_recursive(child, query, max_dist, results)

    def get_size(self) -> int:
        """Return total number of words in the BK-Tree. O(1)."""
        return self._size

    def get_last_nodes_visited(self) -> int:
        """Return nodes visited in the last search (diagnostic). O(1)."""
        return self._nodes_visited

    def get_memory_estimate_bytes(self) -> int:
        """
        Estimate memory usage. Each BKNode ≈ 200 bytes
        (word string + children dict overhead).
        Complexity: O(1).
        """
        return self._size * 200

    def save(self, filepath: str) -> None:
        """Serialize BK-Tree to disk via pickle. O(N)."""
        with open(filepath, "wb") as f:
            pickle.dump(self, f, protocol=pickle.HIGHEST_PROTOCOL)

    @staticmethod
    def load(filepath: str) -> "BKTree":
        """Deserialize BK-Tree from pickle file. O(N)."""
        with open(filepath, "rb") as f:
            return pickle.load(f)


# bktree.py: 215 lines | Key DS: BK-Tree + Levenshtein DP | Complexity: O(log N) avg query
