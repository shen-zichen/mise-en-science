"""Smoke test: run a fixed set of varied questions through answer() and print one line each.

Run after any change (prompt, retrieval, merges) and on the VM before grading:
    PYTHONPATH=. python scripts/smoke.py
Stop the Streamlit app first: Qdrant local mode allows only one process.
"""
import json
import time
from collections import Counter
from pathlib import Path

from generation.answer import CITED_RE, answer
from retrieval.retrieve import is_safety_question

# distinct questions on purpose: Ollama caches identical prompts, so repeats would fake low latency
QUESTIONS = [
    "what internal temperature should I cook a steak to for medium rare",   # safety + conflict
    "is it safe to eat leftover rice",                                      # safety
    "how should I thaw a frozen chicken",                                   # safety
    "why does dry brining make a steak juicier",                            # mechanism
    "why does a seared steak turn brown",                                   # Maillard vs "brown"
    "how does water content affect gluten development in bread dough",      # dough science
    "how do I keep mayonnaise from splitting",                              # emulsion
    "why does my butter sauce break and turn greasy",                       # emulsion
    "how do I sharpen a kitchen knife",                                     # weak coverage
    "what is the capital of France",                                        # off-topic: should decline
]
OUT_DIR = Path("data/smoke")


def median(values: list[float]) -> float:
    values = sorted(values)
    return values[len(values) // 2] if values else 0.0


def run() -> list[dict]:
    rows = []
    print(f"{'':2} {'cited sources':<40} {'flags':<45} {'words':>5} {'first':>6} {'total':>6}  question")
    for q in QUESTIONS:
        a = answer(q)
        cited = {int(n) for n in CITED_RE.findall(a["answer"])}
        # count only sources the answer actually cites, not everything that was retrieved
        cited_types = Counter(c["source_type"] for c in a["citations"] if c["n"] in cited)
        row = {
            "question": q,
            "safety": is_safety_question(q),
            "cited_types": dict(cited_types),
            "flags": a["flags"],
            "words": len(a["answer"].split()),
            "first_token_ms": a["latency_ms"]["first_token"],
            "generate_ms": a["latency_ms"]["generate"],
            "answer": a["answer"],
        }
        rows.append(row)
        types = ", ".join(f"{t}:{n}" for t, n in sorted(cited_types.items())) or "none"
        flags = ",".join(a["flags"]) or "-"
        print(f"{'S' if row['safety'] else '-':2} {types:<40} {flags[:45]:<45} {row['words']:>5} "
              f"{row['first_token_ms'] / 1000:5.1f}s {row['generate_ms'] / 1000:5.1f}s  {q[:50]}")
    return rows


def summarize(rows: list[dict]) -> None:
    safety = [r for r in rows if r["safety"]]
    no_official = [r for r in safety if not r["cited_types"].get("official")]
    print()
    warnings = [r for r in rows if any(f != "out_of_scope" for f in r["flags"])]
    print(f"answers with a warning flag:        {len(warnings)} / {len(rows)}")
    print(f"answers refused as out of scope:    {sum(1 for r in rows if 'out_of_scope' in r['flags'])} / {len(rows)}")    
    print(f"safety questions citing official:   {len(safety) - len(no_official)} / {len(safety)}")
    print(f"answers citing a peer-reviewed src: {sum(1 for r in rows if r['cited_types'].get('peer_reviewed'))} / {len(rows)}")
    print(f"median first token: {median([r['first_token_ms'] for r in rows]) / 1000:.1f} s   "
          f"median generate: {median([r['generate_ms'] for r in rows]) / 1000:.1f} s")


if __name__ == "__main__":
    rows = run()
    summarize(rows)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / f"smoke_{time.strftime('%Y%m%d_%H%M%S')}.json"
    out.write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"saved {out}")