"""Turn raw sources into retrieval chunks (data/chunks.jsonl)."""
import html
import re
import os
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path


DATA_DIR = Path(os.getenv("DATA_DIR", "data"))
SA_POSTS = DATA_DIR / "raw" / "seasoned_advice" / "Posts.xml"


def clean_html(raw: str) -> str:
    """HTML -> plain text: tags become spaces, entities decoded, whitespace collapsed."""
    # Remove tags, but leave a space where they were so words don't run together.
    text = re.sub(r"<[^>]+>", " ", raw)
    # Decode HTML entities like &amp; and &lt;.
    text = html.unescape(text)
    # Collapse whitespace to single spaces, and strip leading/trailing whitespace.
    text = re.sub(r"\s+", " ", text).strip()
    return text


def split_words(text: str, size: int = 300, overlap: int = 50) -> list[str]:
    """Split text into windows of `size` words; consecutive windows share `overlap` words."""
    # edge case
    if overlap >= size:
        raise ValueError("overlap must be less than size")
    words = text.split()
    chunks = []
    for start in range(0, len(words), size - overlap):
        end = start + size
        chunk = " ".join(words[start:end])
        chunks.append(chunk)
        if end >= len(words):
            break
    return chunks


def load_seasoned_advice(path: Path = SA_POSTS) -> tuple[dict, dict]:
    """Stream Posts.xml once. Return (questions by Id, answers grouped by question Id)."""
    questions, answers = {}, defaultdict(list)
    for _, el in ET.iterparse(path):
        if el.tag != "row":
            continue
        post_type = el.get("PostTypeId")
        if post_type == "1":                                  # a question
            questions[el.get("Id")] = {
                "title": el.get("Title") or "",
                "body": clean_html(el.get("Body") or ""),
                "tags": re.findall(r"<([^>]+)>", el.get("Tags") or ""),
                "accepted_id": el.get("AcceptedAnswerId"),     # None when nothing was accepted
                "license": el.get("ContentLicense") or "unknown",
            }
        elif post_type == "2":                                # an answer, filed under its question
            answers[el.get("ParentId")].append({
                "id": el.get("Id"),
                "body": clean_html(el.get("Body") or ""),
                "score": int(el.get("Score") or 0),            # XML attributes are always strings
                "license": el.get("ContentLicense") or "unknown",
            })
        el.clear()                                            # drop the row once its fields are copied
    return questions, answers