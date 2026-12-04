"""Number verifier: every number in an answer must appear in a retrieved source."""
import re

CITATION_RE = re.compile(r"\[\d+\]")                 # [1], [12] — citation markers, not data
NUMBER_RE = re.compile(r"\d+(?:,\d{3})*(?:\.\d+)?")  # 145 · 62.8 · 1,000


def extract_numbers(text: str) -> list[str]:
    """All numbers in a text, in order (citation markers removed first)."""
    cleaned_text = CITATION_RE.sub("", text)
    return NUMBER_RE.findall(cleaned_text)


def normalize(num: str) -> float:
    """'1,000' -> 1000.0, '62.80' -> 62.8, so different spellings compare equal."""
    return float(num.replace(",", ""))


def verify_numbers(answer_text: str, chunks: list[dict]) -> list[str]:
    """Flags like 'unverified_number:54' for numbers found in no retrieved chunk."""
    source_values = {normalize(n) for chunk in chunks for n in extract_numbers(chunk["text"])}

    flags = []
    seen = set()
    for n in extract_numbers(answer_text):
        normalized = normalize(n)
        if normalized not in source_values and normalized not in seen:
            flags.append(f"unverified_number:{n}")
            seen.add(normalized)
    return flags