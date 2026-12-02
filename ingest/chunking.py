"""Turn raw sources into retrieval chunks (data/chunks.jsonl)."""
import html
import re
import os
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path


DATA_DIR = Path(os.getenv("DATA_DIR", "data"))
SA_POSTS = DATA_DIR / "raw" / "seasoned_advice" / "Posts.xml"

# Order matters: a question matching several pillars gets the first one listed.
TAG_PILLARS = {
    "salt":      {"brining", "pickling", "curing", "salt", "marinade"},
    "protein":   {"meat", "beef", "steak", "pork", "chicken", "maillard", "searing", "sous-vide", "grilling", "roasting"},
    "dough":     {"bread", "dough", "sourdough", "yeast", "kneading"},
    "emulsions": {"sauce", "emulsion", "mayonnaise", "stock", "broth", "gelatin", "soup", "vinaigrette"},
}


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

def pick_answers(question: dict, answer_list: list[dict], top_k: int = 2) -> list[dict]:
    """Best answers for one question: score >= 1, top_k by score, plus the accepted answer."""
    good = [a for a in answer_list if a["score"] >= 1]       # new name; answer_list stays intact
    good.sort(key=lambda a: a["score"], reverse=True)
    picked = good[:top_k]

    accepted_id = question.get("accepted_id")
    picked_ids = [a["id"] for a in picked]
    if accepted_id and accepted_id not in picked_ids:
        # search the full list, so an accepted answer with score 0 can still be found
        accepted = next((a for a in answer_list if a["id"] == accepted_id), None)
        if accepted and accepted["score"] >= 0:               # skip it only if downvoted
            picked.append(accepted)
    return picked


def pillar_from_tags(tags: list[str]) -> str:
    """First pillar (in TAG_PILLARS order) that shares a tag with the question, else 'general'."""
    tag_set = set(tags)
    for pillar, pillar_tags in TAG_PILLARS.items():
        if tag_set & pillar_tags:                 # non-empty overlap counts as a match
            return pillar
    return "general"


def chunk_seasoned_advice(questions: dict, answers: dict) -> list[dict]:
    """One card per window of each picked answer, each window prefixed with its question."""
    chunks = []
    for qid, question in questions.items():
        pillar = pillar_from_tags(question["tags"])
        excerpt = " ".join(question["body"].split()[:60])      # enough context, inside the token budget
        for answer in pick_answers(question, answers.get(qid, [])):
            # split only the answer, so every window carries the full title + excerpt
            windows = split_words(answer["body"], size=220, overlap=40)
            for n, window in enumerate(windows):
                chunks.append({
                    "id": f"sa_{answer['id']}_c{n}",
                    "text": f"{question['title']}\n\nQ: {excerpt}\n\nA: {window}",
                    "source_url": f"https://cooking.stackexchange.com/a/{answer['id']}",
                    "title": question["title"],
                    "section": "answer",
                    "source_type": "community",
                    "pillar": pillar,
                    "license": answer["license"],               # the answer is what gets cited
                })
    return chunks