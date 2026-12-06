"""Hybrid retrieve(): dense (bge + Qdrant) and BM25, fused by reciprocal rank, capped per source document."""
import atexit
import re
from collections import Counter, defaultdict

from qdrant_client.models import FieldCondition, Filter, MatchValue, SearchParams
from sentence_transformers import SentenceTransformer

from retrieval.bm25 import bm25_search
from retrieval.index import COLLECTION, MODEL_NAME, QUERY_INSTRUCTION, get_client, pick_device

RRF_K = 60                  # smoothing constant from the original RRF paper
# exact (brute-force) search everywhere: local mode, used for evaluation, is always exact, while the
# server defaults to approximate HNSW, which on the VM missed top passages and refused 2 real questions;
# exact costs ~28 ms instead of ~12 ms per query on the L4
EXACT = SearchParams(exact=True)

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
    hits = _get_client().query_points(COLLECTION, query=vec.tolist(), limit=n, search_params=EXACT).points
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


# strong signals: any one marks a safety question (plain words and how people actually ask)
SAFETY_RE = re.compile(
    r"\b(safe|safety|unsafe|food poisoning|poison\w*|sick|bacteria|salmonella|e\.? ?coli|listeria|botulism"
    r"|raw|rare|pink|undercook\w*|internal temp\w*|temperature\w*|degrees?"
    r"|leftover\w*|thaw\w*|spoil\w*|expir\w*|mou?ld\w*|slimy|film|fuzz\w*"
    r"|smells? (off|bad|sour|funny|weird)|go(ne)? bad|went bad|still (good|ok|okay)"
    r"|left (it |them )?out|sat out|on the counter|room temp\w*"
    r"|canning|canned|pressure can\w*|curing|cured|nitrite\w*)\b",
    re.IGNORECASE,
)
# weak signals: cold storage alone is often about technique (cold-proofed dough), so it
# counts only together with a shelf-life or safety question
STORAGE_RE = re.compile(r"\b(fridge|refrigerat\w*|freez\w*|frozen)\b", re.IGNORECASE)
STORAGE_CONTEXT_RE = re.compile(r"\b(how long|how many days|last|keep|still|safe|eat it)\b", re.IGNORECASE)


def is_safety_question(question: str) -> bool:
    """Strong signal alone, or cold storage together with a shelf-life question."""
    if SAFETY_RE.search(question):
        return True
    return bool(STORAGE_RE.search(question) and STORAGE_CONTEXT_RE.search(question))


def official_search(question: str, n: int = 1) -> list[dict]:
    """Best official chunks for a question, searched among official chunks only."""
    vec = _get_model().encode(QUERY_INSTRUCTION + question, normalize_embeddings=True)
    # the filter searches the few hundred official chunks directly, so their rank among
    # all ~85k chunks no longer matters
    only_official = Filter(must=[FieldCondition(key="source_type", match=MatchValue(value="official"))])
    hits = _get_client().query_points(
        COLLECTION, query=vec.tolist(), limit=n, query_filter=only_official, search_params=EXACT
    ).points
    return [{**h.payload, "score": h.score} for h in hits]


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
    #    pool (top-n of a retriever) is the relevance floor; nothing irrelevant is forced in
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
             per_doc: int = 2, slots: dict | None = SLOTS, safety: bool | None = None,
             force_official: bool = False) -> list[dict]:
    """Top-k chunks. mode = "dense" (baseline), "bm25", or "hybrid".
    slots=None disables reserved places; safety=None auto-detects, True/False forces it;
    force_official=False keeps the safety rule inside the candidate pool (no out-of-pool official chunk)
    (for an eval baseline use mode="dense", slots=None, safety=False)."""
    if mode == "dense":
        ranked = dense_search(question, candidates)
    elif mode == "bm25":
        ranked = bm25_search(question, candidates)
    elif mode == "hybrid":
        ranked = rrf_fuse([dense_search(question, candidates), bm25_search(question, candidates)])
    else:
        raise ValueError(f"unknown mode: {mode}")
    chosen = select(ranked, k, per_doc, slots)

    if safety is None:
        safety = is_safety_question(question)
    if safety:
        # with force_official=False, safety only reorders: an official chunk must already be in the
        # candidate pool (same relevance floor as the slots), so an irrelevant page is never forced in
        if force_official and not any(c["source_type"] == "official" for c in chosen):
            forced = official_search(question, 1)
            if forced:
                if len(chosen) >= k:
                    chosen[-1] = forced[0]
                else:
                    chosen.append(forced[0])
        chosen.sort(key=lambda c: c["source_type"] != "official")
    return chosen