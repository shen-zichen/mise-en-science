"""Retrieval eval (DECISIONS section 11): the configurations in eval/common.py, Hit@k / MRR@k with intervals,
paired tests, and the safety-rule checks. Writes eval/results/retrieval.json and retrieval_runs.jsonl.
Generation eval: every question through answer() plus a no-retrieval baseline (on the VM), then the
automatic answer metrics (anywhere). Writes eval/results/answers.jsonl, baseline.jsonl, generation.json.

Run from the repo root (Qdrant local mode: stop the app first):
    PYTHONPATH=. python eval/run_eval.py retrieval
    PYTHONPATH=. python eval/run_eval.py retrieval --k 5,6,8 --tuned NAME '{"mode": "hybrid", ...}'
    PYTHONPATH=. python eval/run_eval.py answers          # metrics on eval/results/answers.jsonl

On the VM, inside the app image (Qdrant and Ollama as compose services):
    git pull && docker compose build app
    docker compose run --rm -e COMMIT=$(git rev-parse --short HEAD) \
        -e GPU="$(nvidia-smi --query-gpu=name --format=csv,noheader)" \
        -v "$PWD/eval/results:/code/eval/results" app python eval/run_eval.py generate
"""
import hashlib
import json
import os
import re
import subprocess
import sys
import time
import unicodedata
from collections import defaultdict
from datetime import datetime, timezone

import numpy as np
import requests

from eval.common import (AUTHOR_BASE, CHUNKS_PATH, CONFIGS, EVAL_DIR, GOLD_PATH, JUDGMENTS_PATH, POOLS_PATH,
                         load_questions, load_texts, read_jsonl, source_type_of, write_jsonl)
from eval.metrics import (bootstrap_ci, clopper_pearson, condensed, doc_hit_at_k, hit_at_k, judged_at_k, mrr_at_k,
                          paired_bootstrap_ci, precision_at_k, randomization_test)
from eval.pool import final_grades, refresh_metadata
from generation.verify import NUMBER_RE, extract_numbers, normalize, temperature_conversions, verify_numbers

RESULTS_DIR = EVAL_DIR / "results"
SEED = 0
PAIRS = [("A_dense", "C_hybrid"), ("A_dense", "E_full"), ("E_full", "F_no_force"), ("F_no_force", "G_dense")]
SOURCES = ("community", "peer_reviewed", "official")


def mean_ci(values) -> dict:
    lo, hi = bootstrap_ci(values, seed=SEED)
    return {"mean": float(np.mean(values)), "ci95": [lo, hi], "n": len(values)}


def proportion(successes: int, n: int) -> dict:
    lo, hi = clopper_pearson(successes, n)
    return {"rate": successes / n if n else None, "ci95": [lo, hi], "successes": successes, "n": n}


def gold_sources(gold: set[str]) -> str:
    return "+".join(s for s in SOURCES if any(source_type_of(c) == s for c in gold)) or "none"


def per_question(ranked: list[str], gold: set[str], lenient: set[str], judged: set[str], k: int) -> dict:
    kept = condensed(ranked, judged)
    return {"hit": hit_at_k(ranked, gold, k), "mrr": mrr_at_k(ranked, gold, k),
            "precision": precision_at_k(ranked, gold, k),
            "doc_hit": doc_hit_at_k(ranked, gold, k), "hit_lenient": hit_at_k(ranked, lenient, k),
            "judged": judged_at_k(ranked, judged, k),
            "hit_condensed": hit_at_k(kept, gold, k), "mrr_condensed": mrr_at_k(kept, gold, k)}


def summarize(rows: list[dict], questions: dict, k: int) -> dict:
    """rows: per-question scores with "qid" and "ranked"; out_of_scope questions are not scored."""
    scored = [r for r in rows if questions[r["qid"]]["style"] != "out_of_scope"]
    out = {m: mean_ci([r[m] for r in scored]) for m in ("hit", "mrr", "precision", "doc_hit", "hit_lenient",
                                                        "hit_condensed", "mrr_condensed")}
    out["judged_mean"] = float(np.mean([r["judged"] for r in scored]))
    out["judged_min"] = float(min(r["judged"] for r in scored))
    top = [source_type_of(c) for r in scored for c in r["ranked"][:k]]
    out["source_mix"] = {s: top.count(s) / len(top) for s in SOURCES}
    groups = defaultdict(lambda: defaultdict(list))
    for r in scored:
        q = questions[r["qid"]]
        for field in ("type", "pillar", "style", "gold_sources"):
            groups[field][q[field]].append(r)
    out["groups"] = {field: {value: {"n": len(rs), **{m: float(np.mean([r[m] for r in rs]))
                                                      for m in ("hit", "mrr", "precision")}}
                             for value, rs in sorted(vals.items())} for field, vals in groups.items()}
    return out


def paired(rows_a: list[dict], rows_b: list[dict], questions: dict) -> dict:
    """b minus a, over the scored questions, paired by qid."""
    keep = [i for i, r in enumerate(rows_a) if questions[r["qid"]]["style"] != "out_of_scope"]
    out = {}
    for m in ("hit", "mrr", "precision"):
        a = [rows_a[i][m] for i in keep]
        b = [rows_b[i][m] for i in keep]
        out[m] = {"diff": float(np.mean(b) - np.mean(a)), "ci95": list(paired_bootstrap_ci(b, a, seed=SEED)),
                  "p_randomization": randomization_test(b, a, seed=SEED), "n": len(keep)}
    return out


def safety_checks(questions: dict, runs: dict, configs: dict, is_safety, k: int = 6) -> dict:
    """Detector recall / false positives, and official chunks in the top k of every configuration
    that runs the safety rule."""
    safety = [q for q in questions.values() if q["type"] == "safety"]
    other = [q for q in questions.values() if q["type"] != "safety"]
    out = {
        "detector_recall": proportion(sum(is_safety(q["question"]) for q in safety), len(safety)),
        "detector_false_positive": proportion(sum(is_safety(q["question"]) for q in other), len(other)),
    }
    for name, params in configs.items():
        if params["safety"] is not False:
            top = {r["qid"]: r["ranked"] for r in runs[(name, k)]}
            out[f"official_in_top{k}_{name}"] = proportion(
                sum(any(source_type_of(c) == "official" for c in top[q["qid"]]) for q in safety), len(safety))
    return out


def meta(configs: dict, ks: list[int], n: int) -> dict:
    sha = hashlib.sha256(CHUNKS_PATH.read_bytes()).hexdigest()
    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    dirty = bool(subprocess.run(["git", "status", "--porcelain", "--", "eval", "retrieval"],
                                capture_output=True, text=True).stdout.strip())
    return {"date": datetime.now(timezone.utc).isoformat(timespec="seconds"), "chunks_sha256": sha[:16],
            "commit": commit, "dirty": dirty, "seed": SEED, "questions": n, "ks": ks, "configs": configs}


def load_questions_with_gold() -> dict:
    """qid -> question fields + gold, lenient gold (final grade >= 1) and the judged chunk ids."""
    pools = {p["qid"]: p for p in refresh_metadata(read_jsonl(POOLS_PATH))}    # style as in the CSVs now
    final = defaultdict(dict)
    for (qid, cid), grade in final_grades(read_jsonl(JUDGMENTS_PATH))[0].items():
        final[qid][cid] = grade
    questions = {}
    for g in read_jsonl(GOLD_PATH):
        p = pools[g["qid"]]
        gold = set(g["gold_chunk_ids"])
        questions[g["qid"]] = {**g, "pillar": p["pillar"], "type": p["type"], "style": p["style"],
                               "gold": gold, "gold_sources": gold_sources(gold),
                               "lenient": {c for c, v in final[g["qid"]].items() if v >= 1},
                               "judged": set(final[g["qid"]])}
    return questions


def cmd_retrieval(*args: str) -> None:
    from retrieval.retrieve import is_safety_question, retrieve
    ks = [int(x) for x in args[args.index("--k") + 1].split(",")] if "--k" in args else [5, 6]
    configs = dict(CONFIGS)
    if "--tuned" in args:
        i = args.index("--tuned")
        configs[args[i + 1] + " (tuned on the eval set)"] = json.loads(args[i + 2])
    questions = load_questions_with_gold()
    runs, run_rows = {}, []
    for name, params in configs.items():
        for k in ks:
            rows = []
            for qid, q in questions.items():
                ranked = [c["id"] for c in retrieve(q["question"], k=k, **params)]
                rows.append({"qid": qid, "ranked": ranked,
                             **per_question(ranked, q["gold"], q["lenient"], q["judged"], k)})
                run_rows.append({"config": name, "k": k, "qid": qid, "ids": ranked})
            runs[(name, k)] = rows
    result = {
        "meta": meta(configs, ks, len(questions)),
        "configs": {name: {str(k): summarize(runs[(name, k)], questions, k) for k in ks} for name in configs},
        "paired": {f"{b} vs {a}": {str(k): paired(runs[(a, k)], runs[(b, k)], questions) for k in ks}
                   for a, b in PAIRS},
        "safety": safety_checks(questions, runs, configs, is_safety_question) if 6 in ks else None,
        "excluded_out_of_scope": sorted(q for q, v in questions.items() if v["style"] == "out_of_scope"),
    }
    RESULTS_DIR.mkdir(exist_ok=True)
    (RESULTS_DIR / "retrieval.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    write_jsonl(RESULTS_DIR / "retrieval_runs.jsonl", run_rows)
    for name in configs:
        for k in ks:
            s = result["configs"][name][str(k)]
            print(f"{name:34} k={k}  Hit {s['hit']['mean']:.3f} [{s['hit']['ci95'][0]:.2f}, {s['hit']['ci95'][1]:.2f}]"
                  f"  MRR {s['mrr']['mean']:.3f}  P {s['precision']['mean']:.3f}  doc-hit {s['doc_hit']['mean']:.3f}"
                  f"  judged {s['judged_mean']:.3f} (min {s['judged_min']:.2f})  n={s['hit']['n']}")


# ---------- generation ----------

BASELINE_SYSTEM = "You are a cooking assistant. Answer the question directly. Answer in under 150 words."
MARKERS_RE = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")    # [1] and [1, 2], as answer.check_markers accepts
NUMBER_WORDS = {w: i for i, w in enumerate(
    "one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen "
    "seventeen eighteen nineteen twenty".split(), start=1)}
FRACTION_CHARS = "½⅓⅔¼¾⅕⅖⅗⅘⅙⅚⅐⅛⅜⅝⅞⅑⅒"
# the verifier reads digits only; this also reads 1 1/2, 1/2, 1½ and ½ as one value each, and one to twenty
WIDE_RE = re.compile(r"(\d+)\s(\d+)/(\d+)|(\d+(?:\.\d+)?)?\s?([" + FRACTION_CHARS + r"])|(\d+)/(\d+)"
                     r"|\b(" + "|".join(NUMBER_WORDS) + r")\b|" + NUMBER_RE.pattern, re.IGNORECASE)


def wide_numbers(text: str) -> list[tuple[str, float]]:
    """(mention, value) for every number in a text, citation markers removed first."""
    out = []
    for m in WIDE_RE.finditer(MARKERS_RE.sub("", text)):
        mixed, mixed_num, mixed_den, whole, uni, num, den, word = m.groups()
        if mixed_den:
            value = int(mixed) + int(mixed_num) / int(mixed_den)
        elif uni:
            value = float(whole or 0) + unicodedata.numeric(uni)
        elif den:
            value = int(num) / int(den)
        elif word:
            value = float(NUMBER_WORDS[word.lower()])
        else:
            value = normalize(m.group())
        out.append((m.group().strip(), round(value, 3)))
    return out


def source_values(passages: list[str]) -> set[float]:
    """Every value a passage states (a source "1/2" states 0.5, not 1 and 2), plus °F/°C conversions."""
    values = set()
    for text in passages:
        values |= {v for _, v in wide_numbers(text)}
        values |= {round(v, 3) for v in temperature_conversions(text)}
    return values


def audit_numbers(answer_text: str, passages: list[str], flags: list[str]) -> list[str]:
    """Mentions in no passage that the verifier did not flag either: the misses of the hard target."""
    flagged = {normalize(f.split(":", 1)[1]) for f in flags if f.startswith("unverified_number:")}
    sourced = source_values(passages)
    return [mention for mention, value in wide_numbers(answer_text)
            if value not in sourced and not any(normalize(n) in flagged for n in NUMBER_RE.findall(mention))]


def cited(text: str) -> set[int]:
    return {int(n) for group in MARKERS_RE.findall(text) for n in group.split(",")}


def cites_official(a: dict) -> bool:
    return bool(cited(a["answer"]) & {c["n"] for c in a["citations"] if c["source_type"] == "official"})


def latency_summary(rows: list[dict]) -> dict:
    """p50 / p95 / max in ms over the answers the model wrote; the first one includes the model load."""
    timed = [r for r in rows if r["order"] > 0 and "out_of_scope" not in r["flags"]]
    out = {"n": len(timed), "first_question_ms": next(r["latency_ms"] for r in rows if r["order"] == 0)}
    for name, values in (("total", [r["latency_ms"]["retrieve"] + r["latency_ms"]["generate"] for r in timed]),
                         ("first_token", [r["latency_ms"]["first_token"] for r in timed])):
        out[name] = {"p50": float(np.percentile(values, 50)), "p95": float(np.percentile(values, 95)),
                     "max": max(values)}
    return out


def answer_metrics(rows: list[dict], questions: dict, gold_texts: dict, baseline: list[dict]) -> dict:
    """Automatic metrics on every answer (evaluation plan 4.2 and 4.3)."""
    answered = [r for r in rows if "out_of_scope" not in r["flags"]]
    unverified = {r["qid"]: [f.split(":", 1)[1] for f in r["flags"] if f.startswith("unverified_number:")]
                  for r in answered}
    numbers = sum(len({normalize(n) for n in extract_numbers(r["answer"])}) for r in answered)
    audit = {r["qid"]: audit_numbers(r["answer"], [c["passage"] for c in r["citations"]], r["flags"]) for r in answered}
    safety = [r for r in rows if questions[r["qid"]]["type"] == "safety"]
    passages = {r["qid"]: [c["passage"] for c in r["citations"]] + gold_texts.get(r["qid"], []) for r in rows}
    base_flags = {b["qid"]: verify_numbers(b["answer"], [{"text": t} for t in passages[b["qid"]]]) for b in baseline}
    return {
        "questions": len(rows),
        "refused_by_gate": {r["qid"]: questions[r["qid"]]["style"] for r in rows if "out_of_scope" in r["flags"]},
        "answers_with_unverified_number": proportion(sum(bool(v) for v in unverified.values()), len(answered)),
        "unverified_numbers": {"flagged": sum(len(v) for v in unverified.values()), "numbers": numbers},
        "audit_unsourced_unflagged": {q: m for q, m in audit.items() if m},
        "answers_without_citation": sorted(r["qid"] for r in answered if not cited(r["answer"])),
        "invalid_citation": sorted(r["qid"] for r in rows if "invalid_citation" in r["flags"]),
        "safety_cites_official": {**proportion(sum(cites_official(r) for r in safety), len(safety)),
                                  "misses": sorted(r["qid"] for r in safety if not cites_official(r))},
        "baseline_answers_with_unverified_number": proportion(
            sum(any(f.startswith("unverified_number:") for f in v) for v in base_flags.values()), len(base_flags)),
        "latency": latency_summary(rows),
    }


def all_questions() -> list[dict]:
    return [q for author in AUTHOR_BASE for q in load_questions(author)]


def run_answers(questions: list[dict], answer_fn) -> list[dict]:
    rows = []
    for i, q in enumerate(questions):
        a = answer_fn(q["question"])
        rows.append({"qid": q["qid"], "order": i, "question": q["question"], **a})
        print(f"{q['qid']}: {a['latency_ms']}, flags {a['flags']}", flush=True)
    return rows


def baseline_answer(question: str) -> dict:
    """Same model and options as answer(), no sources."""
    from generation.answer import LLM_MODEL, MAX_NEW_TOKENS, OLLAMA_TIMEOUT, OLLAMA_URL
    t0 = time.time()
    r = requests.post(f"{OLLAMA_URL}/api/chat", timeout=(10, OLLAMA_TIMEOUT), json={
        "model": LLM_MODEL, "stream": False, "think": False,
        "messages": [{"role": "system", "content": BASELINE_SYSTEM}, {"role": "user", "content": question}],
        "options": {"temperature": 0.2, "num_ctx": 8192, "num_predict": MAX_NEW_TOKENS}})
    r.raise_for_status()
    return {"answer": r.json()["message"]["content"], "latency_ms": round((time.time() - t0) * 1000)}


def cmd_generate() -> None:
    """VM only: answers.jsonl and baseline.jsonl for every question, one run each (temperature 0.2)."""
    from generation.answer import LLM_MODEL, OOS_THRESHOLD, TOP_K, answer
    questions = all_questions()
    RESULTS_DIR.mkdir(exist_ok=True)
    meta = {"date": datetime.now(timezone.utc).isoformat(timespec="seconds"), "commit": os.environ["COMMIT"],
            "gpu": os.environ["GPU"], "model": LLM_MODEL, "top_k": TOP_K, "oos_threshold": OOS_THRESHOLD,
            "chunks_sha256": hashlib.sha256(CHUNKS_PATH.read_bytes()).hexdigest()[:16], "questions": len(questions)}
    (RESULTS_DIR / "generation_meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    write_jsonl(RESULTS_DIR / "answers.jsonl", run_answers(questions, answer))
    write_jsonl(RESULTS_DIR / "baseline.jsonl",
                [{"qid": q["qid"], "question": q["question"], **baseline_answer(q["question"])} for q in questions])


def cmd_answers() -> None:
    questions = {q["qid"]: q for q in all_questions()}
    rows = read_jsonl(RESULTS_DIR / "answers.jsonl")
    gold = {g["qid"]: g["gold_chunk_ids"] for g in read_jsonl(GOLD_PATH)}
    texts = load_texts({c for ids in gold.values() for c in ids})
    result = {"meta": json.loads((RESULTS_DIR / "generation_meta.json").read_text(encoding="utf-8")),
              **answer_metrics(rows, questions, {q: [texts[c] for c in ids] for q, ids in gold.items()},
                               read_jsonl(RESULTS_DIR / "baseline.jsonl"))}
    (RESULTS_DIR / "generation.json").write_text(json.dumps(result, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k != "audit_unsourced_unflagged"}, indent=1))


if __name__ == "__main__":
    {"retrieval": cmd_retrieval, "generate": cmd_generate, "answers": cmd_answers}[sys.argv[1]](*sys.argv[2:])
