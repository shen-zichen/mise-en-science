"""Shared pieces of the eval: the retrieval configurations, questions, file helpers."""
import csv
import json
import os
import re
from pathlib import Path

EVAL_DIR = Path(__file__).resolve().parent
QUESTIONS_DIR = EVAL_DIR / "questions"
POOLS_PATH = EVAL_DIR / "pools.jsonl"
JUDGMENTS_PATH = EVAL_DIR / "judgments.jsonl"
GOLD_PATH = EVAL_DIR / "gold.jsonl"
DATA_DIR = Path(os.getenv("DATA_DIR", "data"))
CHUNKS_PATH = DATA_DIR / "chunks.jsonl"
WORK_DIR = DATA_DIR / "eval"            # judge batches and review pages hold chunk text: never committed

LLM_JUDGE = "llm:claude-opus-5-5"

# DECISIONS section 11. Every parameter is spelled out, so a later change to the defaults of
# retrieve() (slot sizes, candidates) cannot silently change these rows.
SLOTS = {"official": 1, "peer_reviewed": 2}
_FIXED = {"candidates": 50, "per_doc": 2, "force_official": True}
CONFIGS = {
    "A_dense": {"mode": "dense", "slots": None, "safety": False, **_FIXED},
    "B_bm25": {"mode": "bm25", "slots": None, "safety": False, **_FIXED},
    "C_hybrid": {"mode": "hybrid", "slots": None, "safety": False, **_FIXED},
    "D_slots": {"mode": "hybrid", "slots": SLOTS, "safety": False, **_FIXED},
    "E_full": {"mode": "hybrid", "slots": SLOTS, "safety": None, **_FIXED},
    # added after the first results, so chosen on the eval set: the safety rule only reorders
    # the candidate pool and never pulls in an official chunk from outside it
    "F_no_force": {"mode": "hybrid", "slots": SLOTS, "safety": None, **_FIXED, "force_official": False},
    "G_dense": {"mode": "dense", "slots": SLOTS, "safety": None, **_FIXED, "force_official": False},
}

# A topic, as in TREC: the chatbot sees only `question`; graders also see `description` (the intent)
# and `narrative` (what counts as relevant).
TOPIC = ("question", "description", "narrative")
PILLARS = {"salt", "protein", "dough", "emulsions", "general"}
TYPES = {"normal", "safety", "conflict"}
STYLES = {"easy", "short", "long", "vague", "specific", "multi", "out_of_scope"}
AUTHOR_BASE = {"chen": 0, "xin": 100, "zichen": 200}     # qids g001-, g101-, g201- (row number)


def load_questions(author: str, qdir: Path = QUESTIONS_DIR) -> list[dict]:
    """Rows of eval/questions/<author>.csv with qid and author added; raises on a bad row."""
    path = qdir / f"{author}.csv"
    with open(path, encoding="utf-8-sig", newline="") as f:      # Excel writes a BOM
        rows = list(csv.DictReader(f))
    questions = []
    for i, row in enumerate(rows, start=1):
        q = {k: (row.get(k) or "").strip() for k in (*TOPIC, "pillar", "type", "style")}
        checks = [(k, q[k]) for k in TOPIC] + [("pillar", q["pillar"] in PILLARS), ("type", q["type"] in TYPES),
                                               ("style", q["style"] in STYLES)]
        bad = [k for k, ok in checks if not ok]
        if bad:
            raise ValueError(f"{path.name} row {i}: bad {', '.join(bad)}: {row}")
        questions.append({"qid": f"g{AUTHOR_BASE[author] + i:03d}", "author": author, **q})
    return questions


def doc_id(chunk_id: str) -> str:
    """Source document of a chunk: one SA answer, one paper, or one official page."""
    return re.sub(r"_[st]\d+$", "", re.sub(r"_c\d+$", "", chunk_id))


def source_type_of(chunk_id: str) -> str:
    """source_type from the id prefix: sa_ (Seasoned Advice), PMC (papers), anything else is official."""
    return "community" if chunk_id.startswith("sa_") else "peer_reviewed" if chunk_id.startswith("PMC") else "official"


def read_jsonl(path: Path) -> list[dict]:
    if not Path(path).exists():
        return []
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def load_texts(ids: set[str], path: Path = CHUNKS_PATH) -> dict[str, str]:
    """Chunk text for the given ids, streamed from chunks.jsonl."""
    texts = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            chunk = json.loads(line)
            if chunk["id"] in ids:
                texts[chunk["id"]] = chunk["text"]
    return texts
