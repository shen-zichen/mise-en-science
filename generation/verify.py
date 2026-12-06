"""Number verifier: every number in an answer must appear in a retrieved source,
or be a °F/°C conversion (computed here, not by the model) of a temperature in one."""
import re

CITATION_RE = re.compile(r"\[\d+(?:\s*,\s*\d+)*\]")   # [1], [12], [1, 2] — citation markers, not data
NUMBER_RE = re.compile(r"\d+(?:,\d{3})*(?:\.\d+)?")  # 145 · 62.8 · 1,000 (unsigned: "-18" yields "18")
TEMP_RE = re.compile(r"(-?\d+(?:\.\d+)?)\s*°?\s*([FC])\b")   # 145°F · 73.8 °C · 450 F · -18°C


def extract_numbers(text: str) -> list[str]:
    """All numbers in a text, in order (citation markers removed first)."""
    cleaned_text = CITATION_RE.sub("", text)
    return NUMBER_RE.findall(cleaned_text)


def normalize(num: str) -> float:
    """'1,000' -> 1000.0, '62.80' -> 62.8, so different spellings compare equal."""
    return float(num.replace(",", ""))


def temperature_conversions(text: str) -> set[float]:
    """°F <-> °C conversions of every temperature written in a source, rounded the ways a model writes them.

    Only numbers followed by a temperature unit are converted, so "10 minutes" never admits 50.
    """
    out = set()
    for value, unit in TEMP_RE.findall(text):
        v = float(value)
        converted = (v - 32) * 5 / 9 if unit == "F" else v * 9 / 5 + 32
        for r in (round(converted), round(converted, 1)):
            out.add(float(r))
            out.add(abs(float(r)))   # answers are read unsigned, so -18 must also match "18"
    return out


def verify_numbers(answer_text: str, chunks: list[dict]) -> list[str]:
    """Flags like 'unverified_number:54' for numbers found in no retrieved chunk."""
    source_values = {normalize(n) for chunk in chunks for n in extract_numbers(chunk["text"])}
    # the "calculator" in our rule: conversions done by code count as sourced;
    # a conversion the model gets wrong still fails
    for chunk in chunks:
        source_values |= temperature_conversions(chunk["text"])

    flags = []
    seen = set()
    for n in extract_numbers(answer_text):
        normalized = normalize(n)
        if normalized not in source_values and normalized not in seen:
            flags.append(f"unverified_number:{n}")
            seen.add(normalized)
    return flags