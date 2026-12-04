"""Dense-only retrieve() for the mmmvp: bge query vector -> Qdrant -> per-document cap."""
from collections import Counter

from networkx import hits
from sentence_transformers import SentenceTransformer

from retrieval.index import COLLECTION, MODEL_NAME, QUERY_INSTRUCTION, get_client, pick_device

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
    return _client


def retrieve(question: str, k: int = 5, candidates: int = 20, per_doc: int = 2) -> list[dict]:
    """Top-k chunks for a question; at most per_doc chunks from the same source document."""
    vec = _get_model().encode(QUERY_INSTRUCTION + question, normalize_embeddings=True)
    hits = _get_client().query_points(COLLECTION, query=vec.tolist(), limit=candidates).points
    results, per_doc_count = [], Counter()
    for h in hits:
        doc = (h.payload["source_type"], h.payload["title"])   # title identifies the question / paper
        # TODO: skip if this doc already has per_doc chunks; otherwise count it
        if per_doc_count[doc] >= per_doc:
            continue
        per_doc_count[doc] += 1
        # TODO: append {**h.payload, "score": h.score}; stop when len(results) == k
        results.append({**h.payload, "score": h.score})
        if len(results) == k:
            break
    return results