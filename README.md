# NeuralType 2.2 - Backend Technical Deep Dive

This document is a complete, presentation-ready backend analysis of the project:

- what each file does
- where each data structure is implemented and used
- full API-to-engine execution flow
- time/space complexity of each step
- design trade-offs and implementation rationale

---

## 1) Problem Statement and Technical Goal

NeuralType is a real-time predictive text backend that combines:

1. **prefix completion** (fast exact structure-driven lookup)
2. **fuzzy correction** (edit-distance tolerance)
3. **context prediction** (probabilistic language model)
4. **personalization** (user learning signal)
5. **query optimization** (cache and top-K heap extraction)

The backend is intentionally built with classical DAA-focused data structures instead of deep learning frameworks to demonstrate algorithmic engineering.

---

## 2) High-Level Backend Architecture

```text
Client UI
  -> FastAPI /predict
      -> PredictionEngine.predict()
          1) Input normalization + context extraction
          2) Cache lookup (LFU-LRU)
          3) Parallel candidate generation:
               - TST prefix search
               - Trigram next-word prediction
               - BK-tree fuzzy matching
          4) Candidate merge + dedup
          5) Weighted scoring
          6) Min-heap top-K selection
          7) Cache store
      -> JSON response

Client suggestion click
  -> FastAPI /learn
      -> PredictionEngine.learn()
          - update frequency map
          - update user profile boost
          - invalidate user cache
```

---

## 3) File-by-File Backend Responsibilities

### `server.py` (API boundary and runtime orchestration)

- Defines FastAPI app and CORS policy (`CORS_ORIGINS` env-based allowlist).
- Maintains global engine state:
  - `_engine`: singleton `PredictionEngine`
  - `_status`: `"Offline" | "Loading" | "Ready" | "Error: ..."`
- Startup behavior:
  - spawns a background loader thread to initialize heavy data structures without blocking API boot.
- Endpoints:
  - `GET /health`: readiness and status
  - `GET /predict`: query inference (`q`, `user`)
  - `POST /learn`: user feedback ingestion (`user`, `word`)
- Uses `run_in_threadpool` for CPU-heavy engine calls to protect async event loop throughput.

### `engine.py` (core orchestrator, the heart of backend logic)

- Owns all backend components:
  - `TernarySearchTree`
  - `BKTree`
  - `TrigramModel`
  - `LFULRUCache`
  - `Scorer`
  - `ProfileStore`
- Performs lazy model loading:
  - if pickles exist: deserialize quickly
  - else: build using `corpus_builder.build_all()`
- Implements end-to-end prediction pipeline and diagnostics capture.
- Implements online learning update path (`learn`) and cache invalidation.

### `input_handler.py` (text normalization and context extraction)

- Normalizes raw text (case-fold, punctuation cleanup, whitespace normalization).
- Tokenizes into clean words.
- Extracts:
  - **partial current token** (for autocomplete/fuzzy search)
  - **previous context tokens** (for trigram model)
- Supports sentence splitting utilities used in corpus preparation.

### `tst.py` (Ternary Search Tree implementation)

- Implements memory-efficient trie variant with nodes:
  - `left` (< char), `mid` (= char), `right` (> char)
- Supports:
  - insert(word, freq)
  - exact search(word)
  - prefix completion search_prefix(prefix)
- Returns prefix matches with corpus frequency metadata.

### `bktree.py` (BK-tree + Levenshtein DP)

- Implements edit-distance metric tree for fuzzy matching.
- Core metric: `levenshtein_distance(s1, s2)` using 2-row DP optimization.
- Uses triangle inequality pruning during query to skip impossible branches.
- Returns candidate words with edit-distance values.

### `trigram.py` (Markov language model + compression utilities)

- Trains trigram probabilities:
  - `P(w3 | w1, w2)`
- Maintains backoff chain:
  - trigram -> bigram -> unigram
- Applies Laplace smoothing (`alpha=0.01`).
- Includes a full Golomb coder implementation to compress stored integerized probabilities.
- Predicts top-k next-word probabilities for context.

### `cache.py` (LFU-LRU hybrid query cache)

- O(1) `get`/`put` cache with:
  - frequency-based eviction (LFU)
  - recency tie-break (LRU within same frequency bucket)
- Tracks hit/miss/eviction stats.
- Supports per-user invalidation after personalization updates.

### `scorer.py` (multi-signal ranking and top-K extraction)

- Calculates final score from 4 weighted signals:
  - prefix match
  - trigram probability
  - log-normalized corpus frequency
  - user preference boost
- Uses min-heap based `heapq.nlargest` for O(N log K) ranking efficiency.

### `profile_store.py` (persistent personalization model)

- Stores user profile as:
  - `user_id -> {word -> boost}`
- Persists to JSON (`user_profiles.json`).
- Supports:
  - incremental boosts (`boost`)
  - batch retrieval (`get_user_boosts`)
  - reset/top words/statistics methods
- Write optimization:
  - batched flush strategy with atomic temp-file replacement.

### `corpus_builder.py` (offline model/data bootstrap pipeline)

- First-time initialization stage:
  - loads NLTK Brown corpus
  - computes frequency map
  - filters vocabulary
  - builds TST and BK-tree
  - trains trigram model
  - saves all artifacts to `data/*.pkl`
- Called automatically by engine if pickle artifacts are absent/corrupt.

---

## 4) Data Structures: Where and Why They Are Used

### A) Ternary Search Tree (TST)

- **Defined in**: `tst.py`
- **Built in**: `corpus_builder.py::_build_tst`
- **Used at runtime in**: `engine.py::_tst_search`
- **Purpose**: ultra-fast prefix completion (e.g., `"hel"` -> `help, held, hello`)
- **Why this DS**:
  - lower memory than fixed alphabet trie
  - fast character-wise branching
  - natural for prefix completions
- **Key complexity**:
  - insert/search: approx O(L log N)
  - prefix query: O(L log N + k log k) with frequency sort

### B) BK-tree

- **Defined in**: `bktree.py`
- **Built in**: `corpus_builder.py::_build_bktree`
- **Used at runtime in**: `engine.py::_bktree_search`
- **Purpose**: typo tolerance (`"accomodate"` -> `"accommodate"`)
- **Why this DS**:
  - metric-tree pruning with triangle inequality
  - avoids brute-force distance check against entire vocabulary
- **Key complexity**:
  - average query near O(log N * L), worst O(N * L)

### C) Trigram Markov Model

- **Defined in**: `trigram.py`
- **Trained in**: `corpus_builder.py::_train_trigram`
- **Used at runtime in**: `engine.py::_trigram_predict`
- **Purpose**: contextual next-word prediction from preceding tokens
- **Why this DS/model**:
  - explainable probabilistic behavior
  - lightweight and deterministic
  - easy backoff for sparse contexts
- **Key complexity**:
  - training O(T)
  - prediction O(k log k) for sorted top candidates

### D) HashMaps (dict/defaultdict) across modules

- **`profile_store.py`**: user preference map
- **`engine.py`**: global frequency map
- **`trigram.py`**: n-gram count/probability tables
- **`cache.py`**: key/frequency mappings
- **Purpose**: O(1)-average lookup/update everywhere on hot path.

### E) LFU-LRU Hybrid Cache

- **Defined in**: `cache.py`
- **Owned and used in**: `engine.py::predict`, `engine.py::learn`
- **Purpose**: avoid recomputation for repeated `(normalized_query, user)` calls
- **Eviction policy**:
  - least frequently used first
  - among equal frequency, evict least recently used
- **Key complexity**: O(1) get/put/evict (amortized design target)

### F) Min-Heap Top-K

- **Used in**: `scorer.py::rank_candidates`
- **Purpose**: efficiently keep only top K suggestions from potentially many candidates
- **Why heap over full sort**:
  - O(N log K) vs O(N log N), better when K is small (K=5).

### G) Regex and String Processing

- **Defined in**: `input_handler.py`
- **Purpose**: deterministic preprocessing pipeline for robust matching.

### H) Golomb Coding (compression utility)

- **Defined in**: `trigram.py::GolombCoder`
- **Used in**: trigram probability compression/decompression routines
- **Purpose**: compact storage representation for large probability tables.

---

## 5) End-to-End Runtime Flow (Request Lifecycle)

### 5.1 API startup path

1. `server.py` starts FastAPI.
2. Startup event launches a background thread (`background_load`).
3. Thread instantiates `PredictionEngine`.
4. Engine tries to load serialized data structures from `data/*.pkl`.
5. If missing/corrupt, engine calls `corpus_builder.build_all()` to build artifacts.
6. Status transitions:
   - `Offline` -> `Loading` -> `Ready` (or `Error: ...`).

### 5.2 `GET /predict` path

1. API validates readiness.
2. CPU-bound engine prediction is executed via threadpool.
3. `engine.predict` does:
   - empty input short-circuit
   - normalize + cache lookup
   - if miss: extract context and run TST/BK/trigram in parallel
   - merge + dedupe candidates
   - gather boosts + frequency + trigram scores
   - score + heap top-K
   - cache result
4. API returns `[{word, source, score}, ...]`.

### 5.3 `POST /learn` path

1. API accepts `user` and selected `word`.
2. Calls `engine.learn`:
   - increments global word frequency
   - increments user profile boost
   - invalidates that user’s cache entries
3. Future predictions adapt to this signal.

---

## 6) PredictionEngine: Minute Technical Breakdown

`PredictionEngine.predict(text, user_id, k)` is intentionally staged:

1. **Timing + diagnostics object**  
   Captures intermediary outputs for inspection/debugging.

2. **Input guard**
   Returns early for empty/whitespace text.

3. **Cache key strategy**
   Uses `(normalize(text), user_id)` tuple:
   - same textual intent maps to same key
   - user identity isolates personalization state.

4. **Cache fast path**
   On hit, returns in O(1), updates diagnostics and aggregate latency stats.

5. **Context extraction**
   `extract_context` returns:
   - `partial`: current in-progress token
   - `context`: previous 1-2 words for trigram signal.

6. **Parallel candidate generation**
   Thread pool dispatch:
   - TST only if partial exists
   - BK-tree only if partial exists
   - Trigram only if context exists
   Each future has timeout isolation to avoid single-source stalls.

7. **Candidate merge**
   Union set removes duplicates from overlapping structures.
   A separate `prefix_matches` set preserves source signal for scoring.

8. **Feature map preparation**
   Builds:
   - trigram probability map
   - user boost map
   - frequency map is already owned by scorer.

9. **Scoring and ranking**
   Scorer computes weighted score per candidate and extracts top-k with heap.

10. **Cache write-back + stats**
    Result memoized, latency recorded, diagnostics persisted.

---

## 7) Scoring Mathematics and Signal Engineering

Final score is:

```text
score =
  0.3 * prefix_score +
  0.4 * trigram_prob +
  0.2 * normalized_log_frequency +
  0.1 * normalized_user_boost
```

Signal normalization details:

- `prefix_score` is binary (1 if candidate came from prefix search else 0)
- `trigram_prob` clamped in `[0,1]`
- frequency uses `log(freq + 1) / max_log_freq` to avoid raw-frequency dominance
- user boost uses `(raw_boost / 10)` capped at `1.0`

This balances:
- deterministic lexical fit
- contextual probability
- corpus prior
- user personalization

---

## 8) Corpus Builder Deep Analysis

`corpus_builder.py` implements offline training/bootstrap.

Pipeline:

1. Ensure NLTK corpus availability.
2. Load Brown sentences.
3. Normalize/tokenize each sentence.
4. Build raw frequency map.
5. Filter vocabulary by:
   - minimum frequency threshold
   - max vocab cap.
6. Build TST and BK-tree from filtered vocabulary.
7. Train trigram model on processed sentences.
8. Validate picklability before file write.
9. Persist all structures in `data/`.

Design rationale:

- first boot is heavier, later boots are fast (artifact reuse)
- filtering controls memory/time footprint
- serialization validation catches hard failures early.

---

## 9) Complexity Summary (Backend)

- `input_handler.normalize/tokenize/extract_context`: O(n)
- `cache.get/put`: O(1) average target
- `tst.search_prefix`: O(L log N + k log k)
- `bktree.search`: average ~O(log N * L), worst O(N * L)
- `trigram.predict`: O(k log k)
- `scorer.score_and_rank`: O(C log K)
- `engine.predict`: O(n + parallel_generation + C log K)
- `engine.learn`: O(1) updates + O(N) user-cache invalidation

---

## 10) Reliability and Production-Oriented Decisions

Implemented engineering choices that are good for a viva/demo:

- asynchronous API with CPU offload (`run_in_threadpool`)
- non-blocking engine startup with readiness status endpoint
- structured failover from prebuilt artifacts to full corpus rebuild
- per-user cache invalidation after learning updates
- batched and atomic profile persistence
- explicit diagnostics tracking for explainability

---

## 11) Technical Story You Can Present

Use this sequence in your presentation:

1. **Why classical DAA over ML**: explainability, deterministic behavior, academic rigor.
2. **Hybrid architecture**: lexical + fuzzy + probabilistic + personalized.
3. **Execution pipeline**: from API call to final top-5 suggestions.
4. **Data structure justification**: each DS solves a different failure mode.
5. **Complexity-aware design**: O(1) cache, O(N log K) ranking, pruned fuzzy search.
6. **System engineering**: startup strategy, serialization, concurrency, persistence.
7. **Learning loop**: user feedback modifies future ranking.
8. **Trade-offs**: first build cost vs fast later startup, memory vs quality.

---

## 12) Backend Files Quick Reference

- `server.py` - API endpoints, CORS, readiness, threadpool call boundary.
- `engine.py` - central orchestrator and pipeline controller.
- `input_handler.py` - preprocessing and context extraction.
- `tst.py` - prefix autocomplete data structure.
- `bktree.py` - fuzzy typo correction structure.
- `trigram.py` - probabilistic context model + compression utility.
- `cache.py` - LFU-LRU query memoization.
- `scorer.py` - weighted scoring and heap top-K ranking.
- `profile_store.py` - JSON-backed personalization layer.
- `corpus_builder.py` - first-run artifact generation/training pipeline.

---

## 13) Suggested Viva Questions You Can Answer

1. Why TST instead of Trie or HashSet for autocomplete?
2. How does BK-tree pruning reduce search work?
3. Why log-transform corpus frequency?
4. Why do we still use unigram fallback in trigram model?
5. Why is top-K done with heap instead of full sorting?
6. What stale-result issue does `invalidate_user` solve?
7. Why do we build once and persist `.pkl` artifacts?
8. What would break if normalization was inconsistent across modules?

---

## 14) Conclusion

NeuralType backend is a deliberate DAA system where each component contributes a distinct algorithmic capability:

- **TST** handles speed for prefix queries
- **BK-tree** handles typo tolerance
- **Trigram model** handles context prediction
- **Cache + heap + hashmaps** enforce runtime efficiency
- **Profile store + learn API** close the personalization loop
- **Corpus builder** provides reproducible offline model initialization

This is not just a predictive text demo; it is a structured integration of core data structures, probabilistic modeling, and systems design choices suitable for strong academic evaluation.
