"""BM25 keyword search over chunks.jsonl (built in memory once per process)."""
import re

import numpy as np
from rank_bm25 import BM25Okapi

from retrieval.index import load_chunks

TOKEN_RE = re.compile(r"[a-z0-9]+")

_bm25 = None
_chunks = None


def tokenize(text: str) -> list[str]:
    """Lowercase words and numbers; punctuation dropped."""
    return TOKEN_RE.findall(text.lower())


def _load() -> tuple[BM25Okapi, list[dict]]:
    """Build the BM25 index on first use, then reuse it."""
    global _bm25, _chunks
    if _bm25 is None:
        _chunks = load_chunks()
        # IDF and document-length statistics are computed here, once per process
        _bm25 = BM25Okapi([tokenize(c["text"]) for c in _chunks])
    return _bm25, _chunks


def bm25_search(question: str, n: int = 50) -> list[dict]:
    """Top-n chunks by BM25 score, best first (chunk dicts + "score")."""
    query = tokenize(question)
    if not query:                                   # nothing to match on, e.g. only punctuation
        return []
    bm25, chunks = _load()
    scores = bm25.get_scores(query)                 # one score per chunk, same order as chunks
    top = np.argsort(scores)[::-1][:n]              # indices of the highest scores, best first
    return [{**chunks[i], "score": float(scores[i])} for i in top if scores[i] > 0]   # 0 = no query word matched