"""Lexical reranking helpers.

These use a character n-gram hash vectorizer and a fuzzy ratio to reorder
semantic search results. Both work on plain NumPy, so no scikit-learn.
"""
from __future__ import annotations

from typing import List, Sequence, Tuple
from zlib import crc32

import numpy as np
from rapidfuzz import fuzz

N_FEATURES = 64
NGRAM_RANGE = (1, 6)

#: Keeps the autocut ratio finite when a score sits at zero.
EPSILON = 1e-9


def hash_features(
    text: str, n_features: int = N_FEATURES, ngram_range: Tuple[int, int] = NGRAM_RANGE
) -> np.ndarray:
    """Hash the character n-grams of ``text`` into a fixed-size count vector."""
    if n_features <= 0:
        raise ValueError(f"n_features must be >= 1, got {n_features}.")
    low, high = ngram_range
    if low <= 0 or high < low:
        raise ValueError(f"ngram_range must satisfy 1 <= low <= high, got {ngram_range!r}.")
    counts = [0] * n_features
    mask = n_features - 1
    is_pow2 = (n_features & mask) == 0
    _crc32 = crc32

    if text.isascii():
        data = text.encode("ascii")
        n = len(data)
        upper = min(high, n)
        if is_pow2:
            for size in range(low, upper + 1):
                for start in range(n - size + 1):
                    counts[_crc32(data[start : start + size]) & mask] += 1
        else:
            for size in range(low, upper + 1):
                for start in range(n - size + 1):
                    counts[_crc32(data[start : start + size]) % n_features] += 1
    else:
        # Encode once and slice UTF-8 byte offsets so multi-byte characters
        # produce bit-identical hashes without encoding every n-gram separately.
        encoded = text.encode("utf-8", errors="surrogatepass")
        offsets = [0]
        pos = 0
        for ch in text:
            pos += len(ch.encode("utf-8", errors="surrogatepass"))
            offsets.append(pos)
        n = len(text)
        upper = min(high, n)
        if is_pow2:
            for size in range(low, upper + 1):
                for start in range(n - size + 1):
                    counts[_crc32(encoded[offsets[start] : offsets[start + size]]) & mask] += 1
        else:
            for size in range(low, upper + 1):
                for start in range(n - size + 1):
                    counts[_crc32(encoded[offsets[start] : offsets[start + size]]) % n_features] += 1

    return np.array(counts, dtype=np.float32)


def _unit(vector: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(vector)
    return vector / norm if norm else vector


def text_hash_scores(query: str, documents: Sequence[str]) -> np.ndarray:
    """Cosine similarity between hashed character n-grams of query and documents."""
    if not documents:
        return np.zeros(0, dtype=np.float32)
    query_vector = hash_features(query)
    q_norm = float(np.linalg.norm(query_vector))
    if q_norm == 0.0:
        return np.zeros(len(documents), dtype=np.float32)
    query_vector = query_vector / q_norm

    matrix = np.vstack([hash_features(doc) for doc in documents])
    norms = np.linalg.norm(matrix, axis=1)
    scores = matrix @ query_vector
    np.divide(scores, norms, out=scores, where=norms > 0)
    return scores.astype(np.float32, copy=False)


def fuzzy_scores(query: str, documents: Sequence[str]) -> np.ndarray:
    """Fuzzy partial-match ratios, scaled to ``[0, 1]``."""
    return np.array([fuzz.partial_ratio(query, doc) / 100.0 for doc in documents], dtype=np.float32)


def hybrid_rerank(
    sentences: Sequence[str],
    search_scores: Sequence[float],
    query: str,
    k: int = 5,
    weights: Tuple[float, float, float] = (0.80, 0.15, 0.05),
) -> Tuple[List[str], List[float]]:
    """Blend semantic, hashed n-gram and fuzzy scores, then keep the top ``k``.

    All three components live in ``[0, 1]``, so ``weights`` behaves as the
    proportions it looks like.
    """
    sentences = list(sentences)
    search_scores = np.asarray(search_scores, dtype=np.float32).reshape(-1)
    if not sentences or k <= 0:
        return [], []
    if search_scores.size != len(sentences):
        # A single score would otherwise be broadcast across every sentence,
        # ranking them all as though they had scored alike.
        raise ValueError(
            f"Got {len(sentences)} sentences and {search_scores.size} scores; they must match."
        )

    search_weight, hash_weight, fuzzy_weight = weights
    combined = (
        search_weight * search_scores
        + hash_weight * text_hash_scores(query, sentences)
        + fuzzy_weight * fuzzy_scores(query, sentences)
    )
    order = np.argsort(-combined, kind="stable")[:k]
    return [sentences[i] for i in order], [float(combined[i]) for i in order]


def autocut(scores: Sequence[float], threshold: float = 0.2) -> List[int]:
    """Indexes to drop after the largest relative drop in a descending score list.

    Returns an empty list when no drop exceeds ``threshold``. Inspired by
    Weaviate's autocut.
    """
    scores = list(scores)
    if len(scores) < 2:
        return []
    # Measured against the size of the previous score, not its value: cosine
    # similarity may be negative, and dividing by a negative would turn a
    # collapse into a negative "drop" that no threshold ever catches.
    drops = [
        (scores[i - 1] - scores[i]) / max(abs(scores[i - 1]), EPSILON)
        for i in range(1, len(scores))
    ]
    largest = max(drops)
    if largest > threshold:
        return list(range(drops.index(largest) + 1, len(scores)))
    return []
