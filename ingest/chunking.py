"""Turn raw sources into retrieval chunks (data/chunks.jsonl)."""
import html
import re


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