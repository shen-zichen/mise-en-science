"""Embed every chunk with bge-base and load it into Qdrant (rebuilt from scratch each run)."""
import json
import os
import uuid
from pathlib import Path

import torch
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams
from sentence_transformers import SentenceTransformer

DATA_DIR = Path(os.getenv("DATA_DIR", "data"))
CHUNKS_PATH = DATA_DIR / "chunks.jsonl"
QDRANT_PATH = DATA_DIR / "qdrant"                 # local mode folder (gitignored with data/)
QDRANT_URL = os.getenv("QDRANT_URL")              # set in Docker -> server mode
COLLECTION = "chunks"
MODEL_NAME = "BAAI/bge-base-en-v1.5"
QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "  # queries only
MAX_TOKENS = 512                                  # bge-base input limit, special tokens included
UPSERT_BATCH = 512


def pick_device() -> str:
    """cuda on the GCP VM, mps on a Mac, else cpu."""
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def get_client() -> QdrantClient:
    """Server mode if QDRANT_URL is set, otherwise local mode on disk."""
    if QDRANT_URL:
        return QdrantClient(url=QDRANT_URL)
    return QdrantClient(path=str(QDRANT_PATH))


def load_chunks(path: Path = CHUNKS_PATH) -> list[dict]:
    """Read chunks.jsonl into a list of dicts."""
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def point_id(chunk_id: str) -> str:
    """Stable UUID for a chunk id (same input -> same UUID, every rebuild)."""
    return str(uuid.uuid5(uuid.NAMESPACE_URL, chunk_id))


def report_lengths(model: SentenceTransformer, texts: list[str]) -> None:
    """Warn about chunks the model would silently truncate."""
    lengths = [len(ids) for ids in model.tokenizer(texts)["input_ids"]]   # one batched call
    too_long = sum(n > MAX_TOKENS for n in lengths)
    print(f"tokens: max {max(lengths)}, over {MAX_TOKENS}: {too_long} of {len(texts)}")


def build_index() -> None:
    chunks = load_chunks()
    device = pick_device()
    print(f"{len(chunks)} chunks, embedding on {device}")

    model = SentenceTransformer(MODEL_NAME, device=device)
    texts = [c["text"] for c in chunks]
    report_lengths(model, texts)

    # unit-length vectors, so cosine similarity only compares direction (meaning)
    vectors = model.encode(texts, batch_size=64, normalize_embeddings=True, show_progress_bar=True)

    client = get_client()
    if client.collection_exists(COLLECTION):
        client.delete_collection(COLLECTION)      # always rebuild: index == current chunks.jsonl
    client.create_collection(
        collection_name=COLLECTION,
        vectors_config=VectorParams(size=vectors.shape[1], distance=Distance.COSINE),
    )

    # encode() keeps input order, so chunk i lines up with vector i
    for i in range(0, len(chunks), UPSERT_BATCH):
        points = [
            PointStruct(id=point_id(c["id"]), vector=v.tolist(), payload=c)
            for c, v in zip(chunks[i:i + UPSERT_BATCH], vectors[i:i + UPSERT_BATCH])
        ]
        client.upsert(collection_name=COLLECTION, points=points)

    print(f"indexed {client.count(COLLECTION).count} chunks into '{COLLECTION}'")
    client.close()                                # release the local-mode folder lock


if __name__ == "__main__":
    build_index()