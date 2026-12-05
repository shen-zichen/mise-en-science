"""Retrieval eval (DECISIONS section 11): the configurations in eval/common.py, Hit@k / MRR@k with intervals,
paired tests, and the safety-rule checks. Writes eval/results/retrieval.json and retrieval_runs.jsonl.

Run from the repo root (Qdrant local mode: stop the app first):
    PYTHONPATH=. python eval/run_eval.py retrieval
    PYTHONPATH=. python eval/run_eval.py retrieval --k 5,6,8 --tuned NAME '{"mode": "hybrid", ...}'
"""
import hashlib
import json
import subprocess
import sys
from collections import defaultdict
from datetime import datetime, timezone

import numpy as np

from eval.common import (CHUNKS_PATH, CONFIGS, EVAL_DIR, GOLD_PATH, JUDGMENTS_PATH, POOLS_PATH, read_jsonl,
                         source_type_of, write_jsonl)
from eval.metrics import (bootstrap_ci, clopper_pearson, condensed, doc_hit_at_k, hit_at_k, judged_at_k, mrr_at_k,
                          paired_bootstrap_ci, precision_at_k, randomization_test)
from eval.pool import final_grades, refresh_metadata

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


if __name__ == "__main__":
    {"retrieval": cmd_retrieval}[sys.argv[1]](*sys.argv[2:])
