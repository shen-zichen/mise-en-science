"""System prompt and message assembly for grounded, cited answers."""

SYSTEM_PROMPT = """You are Mise en Science, a cooking assistant that explains the food science behind techniques.
Answer ONLY from the numbered sources provided. Rules:
- After every factual claim, cite its source as [n]. Use only source numbers you were given.
- Every number (temperature, time, ratio, percentage) must appear in a cited source. Never add numbers from memory.
- Some sources may be off-topic; ignore sources that do not answer the question.
- If the sources do not contain the answer, say so briefly instead of guessing.
- Be concise: a short direct answer first, then the mechanism.
- Answer in under 150 words."""


def format_sources(chunks: list[dict]) -> str:
    """Number the retrieved chunks [1]..[k] exactly as the citations will be numbered."""
    # the [n] the model writes must match citation n in the UI, so both use enumerate(start=1)
    return "\n\n".join(
        f"[{i}] {c['title']} ({c['section']})\n{c['text']}"
        for i, c in enumerate(chunks, start=1)
    )


def build_messages(question: str, chunks: list[dict]) -> list[dict]:
    """Chat messages for Ollama: system rules, then sources + question."""
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"Sources:\n\n{format_sources(chunks)}\n\nQuestion: {question}"},
    ]