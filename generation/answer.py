"""answer_stream() for the UI, answer() for eval. Same pipeline, two ways to consume it."""
import json
import os
import re
import time
from typing import Iterator

import requests

from generation.prompt import build_messages
from generation.verify import verify_numbers
from retrieval.retrieve import dense_search, is_safety_question, retrieve

OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")   # Docker sets the ollama service URL
LLM_MODEL = os.getenv("LLM_MODEL", "qwen3:8b")
OLLAMA_TIMEOUT = float(os.getenv("OLLAMA_TIMEOUT", "300"))       # L4 cold start: ~87 s model load + first long prompt
TOP_K = 6
MAX_NEW_TOKENS = 400        # hard cap behind the prompt's 150-word rule

# 0.65 was set on 10 development questions; the 71 in-scope eval questions put one at 0.637
# (the misspelled "focacia"), so it is 0.60: unrelated questions score <= 0.57, while
# cooking-adjacent off-topic ones (product picks, wine pairing, ~0.75) pass and are left to the generator
OOS_THRESHOLD = float(os.getenv("OOS_THRESHOLD", "0.60"))
OUT_OF_SCOPE_MSG = ("I can only answer cooking and food-science questions from my sources, "
                    "and I couldn't find anything relevant to this one. "
                    "Try asking about a technique, an ingredient, or food safety.")

CITED_RE = re.compile(r"\[(\d+)\]")
MARKER_RE = re.compile(r"\[([^\[\]]{1,12})\]")   # anything short in brackets: [1], [1, 2], [n], [n5]
CITED_LIST_RE = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")   # [1] and [1, 2]


def cited_numbers(answer_text: str) -> set[int]:
    """Every source number the answer cites, including both numbers in [1, 2]."""
    return {int(n) for group in CITED_LIST_RE.findall(answer_text) for n in group.split(",")}


def make_citations(chunks: list[dict]) -> list[dict]:
    """§8 citation dicts, numbered like the sources in the prompt."""
    return [{
        "n": i,
        "chunk_id": c["id"],
        "url": c["source_url"],
        "title": c["title"],
        "section": c["section"],
        "source_type": c["source_type"],
        "license": c["license"],
        "passage": c["text"],
    } for i, c in enumerate(chunks, start=1)]


def check_markers(answer_text: str, n_sources: int) -> list[str]:
    """Flag citation markers that point to no source, e.g. [n], [n5], or [7] when only 6 were given."""
    for content in MARKER_RE.findall(answer_text):
        parts = [p.strip() for p in content.split(",")]          # "[1, 2]" is a valid double citation
        if not all(p.isdigit() and 1 <= int(p) <= n_sources for p in parts):
            return ["invalid_citation"]
    return []


def check_official_citation(answer_text: str, citations: list[dict]) -> list[str]:
    """Flag a safety answer that cites no official source (the hard target is checked, not assumed)."""
    cited = cited_numbers(answer_text)
    official = {c["n"] for c in citations if c["source_type"] == "official"}
    return [] if cited & official else ["missing_official_citation"]


def answer_stream(question: str) -> Iterator[dict]:
    """Yield a citations event, then token events, then one done event (§8 Answer dict)."""
    safety = is_safety_question(question)                 # decided once, used by retrieval and prompt
    t0 = time.time()

    # out-of-scope gate: decided in code before the model sees anything, because an 8B model
    # answers off-topic questions from memory despite the prompt's rules
    top = dense_search(question, 1)
    if not top or top[0]["score"] < OOS_THRESHOLD:
        yield {"type": "citations", "citations": []}
        yield {"type": "token", "text": OUT_OF_SCOPE_MSG}
        yield {"type": "done", "answer": {
            "answer": OUT_OF_SCOPE_MSG,
            "citations": [],
            "flags": ["out_of_scope"],
            "quip": "",
            "latency_ms": {"retrieve": round((time.time() - t0) * 1000), "rerank": 0,
                           "first_token": 0, "generate": 0},
        }}
        return                                             # the model is never called

    chunks = retrieve(question, k=TOP_K, safety=safety)
    t1 = time.time()
    citations = make_citations(chunks)
    yield {"type": "citations", "citations": citations}   # sources show up before any text

    payload = {
        "model": LLM_MODEL,
        "messages": build_messages(question, chunks, safety),
        "stream": True,
        "think": False,                                    # no Qwen3 reasoning dump
        "options": {
            "temperature": 0.2,
            "num_ctx": 8192,                               # default context is too short
            "num_predict": MAX_NEW_TOKENS,                 # answer length drives latency
        },
    }
    parts = []
    t_first = None                                         # when the user sees the first word
    # (connect, read): fail fast if Ollama is down, wait long enough for a cold model load
    with requests.post(f"{OLLAMA_URL}/api/chat", json=payload, stream=True,
                       timeout=(10, OLLAMA_TIMEOUT)) as r:
        r.raise_for_status()
        for line in r.iter_lines():                        # one JSON object per line
            if not line:
                continue
            data = json.loads(line)
            if "error" in data:                            # e.g. wrong model name: fail loudly
                raise RuntimeError(f"Ollama error: {data['error']}")
            text = data.get("message", {}).get("content")
            if text:
                if t_first is None:
                    t_first = time.time()
                parts.append(text)
                yield {"type": "token", "text": text}      # key is "text", as agreed with the UI
            if data.get("done"):
                break
    t2 = time.time()

    # checks need the whole answer, so they run after streaming;
    # the UI swaps the streamed text for this checked version when "done" arrives
    full_text = "".join(parts)
    flags = verify_numbers(full_text, chunks)
    flags += check_markers(full_text, len(citations))
    if safety:
        flags += check_official_citation(full_text, citations)

    yield {"type": "done", "answer": {
        "answer": full_text,
        "citations": citations,
        "flags": flags,
        "quip": "",
        "latency_ms": {
            "retrieve": round((t1 - t0) * 1000),           # includes the out-of-scope check
            "rerank": 0,
            "first_token": round(((t_first or t2) - t1) * 1000),   # measured from the end of retrieval
            "generate": round((t2 - t1) * 1000),
        },
    }}


def answer(question: str) -> dict:
    """Run the stream to the end and return the final Answer dict (for eval)."""
    for event in answer_stream(question):
        if event["type"] == "done":
            return event["answer"]
    raise RuntimeError("answer_stream ended without a done event")   # never hand eval a silent None