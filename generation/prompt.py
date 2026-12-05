"""System prompt and message assembly for grounded, cited answers."""

LABELS = {"official": "OFFICIAL GUIDANCE", "peer_reviewed": "PEER-REVIEWED", "community": "COMMUNITY"}

SYSTEM_PROMPT = """You are Mise en Science, a cooking assistant that explains the food science behind techniques.
Answer ONLY from the numbered sources provided. Rules:
- After every factual claim, cite its source as [n]. Use only source numbers you were given.
- Every number (temperature, time, ratio, percentage) must appear in a cited source. Never add numbers from memory.
- Sources are labeled by authority: OFFICIAL GUIDANCE > PEER-REVIEWED > COMMUNITY. When sources disagree, say which says what.
- Ignore sources that are off-topic or that answer a different question (for example, how to cause a problem when the user wants to prevent it).
- Do not write the source labels themselves; refer to "USDA guidance", "a study", or "home cooks" instead.
- Report each source's claim as that source states it; do not attach the user's terms (like a doneness level) to a source that does not use them.- If the sources do not contain the answer, say so briefly instead of guessing.
- Be concise: a short direct answer first, then the mechanism.
- Answer in under 150 words."""

# placed right after the question: small models follow a nearby, specific instruction
# more reliably than one rule among many in the system prompt
SAFETY_NOTE = ("This is a food-safety question: start with the OFFICIAL GUIDANCE recommendation and cite it. "
               "Present official temperatures as safety minimums, not as a doneness level such as rare or medium rare. "
               "If community sources suggest something different, say so and cite both.")


def format_sources(chunks: list[dict]) -> str:
    """Number the retrieved chunks [1]..[k] exactly as the citations will be numbered."""
    # the [n] the model writes must match citation n in the UI, so both use enumerate(start=1);
    # the label tells the model which sources to trust when they disagree
    return "\n\n".join(
        f"[{i}] {LABELS.get(c['source_type'], c['source_type'].upper())} — {c['title']} ({c['section']})\n{c['text']}"
        for i, c in enumerate(chunks, start=1)
    )


def build_messages(question: str, chunks: list[dict], safety: bool = False) -> list[dict]:
    """Chat messages for Ollama: system rules, then sources + question (+ safety note)."""
    user = f"Sources:\n\n{format_sources(chunks)}\n\nQuestion: {question}"
    if safety:
        user += f"\n\n{SAFETY_NOTE}"
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user},
    ]