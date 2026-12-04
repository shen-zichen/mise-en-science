"""Hybrid retrieve(): dense (bge + Qdrant) and BM25, fused by reciprocal rank, capped per source document."""
import atexit
from collections import Counter, defaultdict

from sentence_transformers import SentenceTransformer

from retrieval.bm25 import bm25_search
from retrieval.index import COLLECTION, MODEL_NAME, QUERY_INSTRUCTION, get_client, pick_device

RRF_K = 60                  # smoothing constant from the original RRF paper

_model = None
_client = None


def _get_model() -> SentenceTransformer:
    """Load bge once per process, then reuse it."""
    global _model
    if _model is None:
        _model = SentenceTransformer(MODEL_NAME, device=pick_device())
    return _model


def _get_client():
    """One Qdrant client per process (local mode allows only one)."""
    global _client
    if _client is None:
        _client = get_client()
        atexit.register(_client.close)            # close before Python starts tearing down
    return _client


def dense_search(question: str, n: int = 50) -> list[dict]:
    """Top-n chunks by embedding similarity, best first (chunk dicts + "score")."""
    vec = _get_model().encode(QUERY_INSTRUCTION + question, normalize_embeddings=True)
    hits = _get_client().query_points(COLLECTION, query=vec.tolist(), limit=n).points
    return [{**h.payload, "score": h.score} for h in hits]


def rrf_fuse(rankings: list[list[dict]], k_rrf: int = RRF_K) -> list[dict]:
    """Merge ranked lists by reciprocal rank; best first, "score" = fused score."""
    # cosine (~0.7) and BM25 (~10) scores are on different scales, so only ranks are combined
    scores, chunks = defaultdict(float), {}
    for ranking in rankings:
        for rank, chunk in enumerate(ranking, start=1):
            scores[chunk["id"]] += 1 / (k_rrf + rank)   # a chunk missing from a list adds nothing
            chunks[chunk["id"]] = chunk
    # sorted() is stable: ties keep first-seen order (dense before BM25), so results are repeatable
    return sorted(
        ({**chunks[cid], "score": score} for cid, score in scores.items()),
        key=lambda c: c["score"],
        reverse=True,
    )


SLOTS = {"official": 1, "peer_reviewed": 2}   # reserved places, filled only from the candidate pool


def select(ranked: list[dict], k: int, per_doc: int = 2, slots: dict | None = SLOTS) -> list[dict]:
    """Top-k with reserved places for authoritative sources that made the candidate pool."""
    doc_counts, chosen, chosen_ids = Counter(), [], set()

    def take(chunk: dict) -> bool:
        """Add a chunk unless it is already chosen, its source document is full, or k is reached."""
        doc = (chunk["source_type"], chunk["title"])
        if chunk["id"] in chosen_ids or doc_counts[doc] >= per_doc or len(chosen) >= k:
            return False
        chosen.append(chunk)
        chosen_ids.add(chunk["id"])
        doc_counts[doc] += 1
        return True

    # 1. reserved places: only chunks already in `ranked` qualify, so being in the candidate
    #   pool (top-n of a retriever) is the relevance floor; nothing irrelevant is forced in
    for source_type, n in (slots or {}).items():
        if n <= 0:                                   # a zero slot means "reserve nothing"
            continue
        taken = 0
        for chunk in ranked:
            if chunk["source_type"] == source_type and take(chunk):
                taken += 1
                if taken == n:
                    break

    # 2. everything else in fused order; unfilled reserved places go to the next-best chunks
    for chunk in ranked:
        if len(chosen) >= k:
            break
        take(chunk)

    # 3. back to relevance order, so citation numbers follow the ranking rather than the slot order
    pos = {c["id"]: i for i, c in enumerate(ranked)}
    return sorted(chosen, key=lambda c: pos[c["id"]])


def retrieve(question: str, k: int = 5, mode: str = "hybrid", candidates: int = 50,
             per_doc: int = 2, slots: dict | None = SLOTS) -> list[dict]:
    """Top-k chunks. mode = "dense" (baseline), "bm25", or "hybrid"; slots=None disables reserved places."""
    if mode == "dense":
        ranked = dense_search(question, candidates)
    elif mode == "bm25":
        ranked = bm25_search(question, candidates)
    elif mode == "hybrid":
        ranked = rrf_fuse([dense_search(question, candidates), bm25_search(question, candidates)])
    else:
        raise ValueError(f"unknown mode: {mode}")
    return select(ranked, k, per_doc, slots)