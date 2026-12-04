"""Seasoned Advice: read Posts.xml, pick answers, tag pillars, one paragraph group per answer."""
import re
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path

from cleaning import html_blocks, normalize_text


# Order matters: a question matching several pillars gets the first one listed.
TAG_PILLARS = {
    "salt":      {"brining", "pickling", "curing", "salt", "marinade"},
    "protein":   {"meat", "beef", "steak", "pork", "chicken", "maillard", "searing", "sous-vide", "grilling", "roasting"},
    "dough":     {"bread", "dough", "sourdough", "yeast", "kneading"},
    "emulsions": {"sauce", "emulsion", "mayonnaise", "stock", "broth", "gelatin", "soup", "vinaigrette"},
}


def question_text(raw: str) -> str:
    """Question body as plain text for the excerpt, read like an answer: inline tags leave no space ("Pyrex."
    not "Pyrex ."); paragraphs joined by spaces, table cells by "; "."""
    return " ".join(v if isinstance(v, str) else "; ".join(v) for _, v in html_blocks(raw, root_owns_text=True) if v)


def load_seasoned_advice(path: Path) -> tuple[dict, dict]:
    """Stream Posts.xml once. Return (questions by Id, answers grouped by question Id)."""
    questions, answers = {}, defaultdict(list)
    for _, el in ET.iterparse(path):
        if el.tag != "row":
            continue
        post_type = el.get("PostTypeId")
        if post_type == "1":                                  # a question
            questions[el.get("Id")] = {
                "title": el.get("Title") or "",
                "body": question_text(el.get("Body") or ""),
                "tags": re.findall(r"<([^>]+)>", el.get("Tags") or ""),
                "accepted_id": el.get("AcceptedAnswerId"),     # None when nothing was accepted
                "license": el.get("ContentLicense") or "unknown",
            }
        elif post_type == "2":                                # an answer, filed under its question
            answers[el.get("ParentId")].append({
                "id": el.get("Id"),
                "body": el.get("Body") or "",                   # HTML, split into paragraphs later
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


def sa_groups(questions: dict, answers: dict) -> list[dict]:
    """One group per picked answer that has text. The prefix ends with "A:" so every chunk reads Q then A."""
    groups = []
    for qid, question in questions.items():
        title = normalize_text(question["title"])
        excerpt = normalize_text(" ".join(question["body"].split()[:60]))  # enough context, inside the budget
        pillar = pillar_from_tags(question["tags"])
        for answer in pick_answers(question, answers.get(qid, [])):
            # headings are plain paragraphs here; an empty one is skipped
            paragraphs = [v for _, v in html_blocks(answer["body"], root_owns_text=True) if v]
            if paragraphs:
                groups.append({
                    "source": "sa", "doc_id": answer["id"], "kind": "prose", "index": None, "section": "answer",
                    "prefix": f"{title}\n\nQ: {excerpt}\n\nA:",
                    "paragraphs": paragraphs,  # no dedupe: repeats here are list items and values
                    "meta": {"title": question["title"],
                             "source_url": f"https://cooking.stackexchange.com/a/{answer['id']}",
                             "pillar": pillar, "license": answer["license"],  # the answer is what gets cited
                             "source_type": "community"}})
    return groups
