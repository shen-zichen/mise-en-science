"""Answer grading: a stratified sample of answers, graded sentence by sentence by an LLM (eval/grade_prompt.md),
then reviewed by a person on a standalone page. Metrics go to eval/results/grading.json.

Run from the repo root, after eval/results/answers.jsonl exists:
    PYTHONPATH=. python eval/grade.py build                     # sample + grader batches in data/eval/
    PYTHONPATH=. python eval/grade.py ingest data/eval/graded-1.jsonl ...
    PYTHONPATH=. python eval/grade.py page chen                 # review page: data/eval/grade-chen.html
    PYTHONPATH=. python eval/grade.py report [data/eval/graded-review-chen.jsonl]   # merge a review export, metrics
"""
import hashlib
import json
import random
import re
import sys
from collections import Counter, defaultdict

from eval.common import EVAL_DIR, GOLD_PATH, LLM_JUDGE, TOPIC, WORK_DIR, load_texts, read_jsonl, write_jsonl
from eval.metrics import clopper_pearson, ratio_bootstrap_ci
from eval.run_eval import MARKERS_RE, RESULTS_DIR, all_questions

GRADING_PATH = EVAL_DIR / "grading.jsonl"
N_SAMPLE = 30
N_BLIND = 5           # answers the reviewer grades before the LLM grade is shown
BATCH_SIZE = 5        # answers per grader batch
YES_NO = ("yes", "no")
OPTIONS = {"needs_source": YES_NO, "support": YES_NO, "cited": ("full", "partial", "none"), "grounded": YES_NO,
           "correct": ("correct", "partly", "wrong", "n/a"), "direct": ("yes", "no", "n/a"), "grammar": YES_NO,
           "declined": YES_NO, "response_ok": YES_NO}
ANSWER_FIELDS = ("correct", "direct", "grammar", "declined", "response_ok")
SENTENCE_KEYS = {"i", "needs_source", "support", "cited", "grounded", "reason"}
# the sentence rule of ingest/chunking.py (not imported: that module runs with ingest/ on the path)
SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?=[A-Z(\[])")
ABBREVIATION = re.compile(r"(?<![A-Za-z])(?:et al|e\.g|i\.e|Figs?|Eq|vs|ca|approx|No|Ref|Sect|U\.S)\.$")


def sample_qids(questions: list[dict], n: int = N_SAMPLE, seed: str = "grade-sample") -> list[str]:
    """Every out_of_scope question, plus the rest spread over type x pillar strata in proportion
    (largest remainder, ties broken at random), drawn at random within each stratum. Fixed seed."""
    rng = random.Random(seed)
    forced = sorted(q["qid"] for q in questions if q["style"] == "out_of_scope")
    strata = defaultdict(list)
    for q in questions:
        if q["style"] != "out_of_scope":
            strata[(q["type"], q["pillar"])].append(q["qid"])
    left, total = n - len(forced), sum(len(v) for v in strata.values())
    quota = {s: left * len(strata[s]) / total for s in sorted(strata)}
    take = {s: int(x) for s, x in quota.items()}
    tiebreak = {s: rng.random() for s in quota}
    for s in sorted(quota, key=lambda s: (take[s] - quota[s], tiebreak[s]))[:left - sum(take.values())]:
        take[s] += 1
    return sorted(forced + [qid for s in quota for qid in rng.sample(sorted(strata[s]), take[s])])


def blind_qids(items: list[dict], n: int = N_BLIND) -> list[str]:
    """Answers graded blind first (fixed seed); gate refusals are fixed text, so never among them."""
    candidates = sorted(it["qid"] for it in items if not it["gate_refused"])
    return sorted(random.Random("grade-blind").sample(candidates, n))


def split_answer(text: str) -> list[dict]:
    """Sentences of an answer, each with the citation numbers it contains ([1] and [1, 2] forms)."""
    out, pieces = [], []
    for piece in SENTENCE_END.split(" ".join(text.split())):
        if pieces and ABBREVIATION.search(pieces[-1]):
            pieces[-1] += " " + piece
        else:
            pieces.append(piece)
    for sentence in pieces:
        if sentence.strip():
            cites = sorted({int(x) for group in MARKERS_RE.findall(sentence) for x in group.split(",")})
            out.append({"i": len(out), "text": sentence.strip(), "cites": cites})
    return out


def make_items(qids: list[str], answers: dict, questions: dict, gold: dict, texts: dict) -> list[dict]:
    """What the grader and the reviewer see for each sampled answer."""
    items = []
    for qid in qids:
        a, q = answers[qid], questions[qid]
        items.append({"qid": qid, **{k: q[k] for k in TOPIC}, **{k: q[k] for k in ("type", "pillar", "style")},
                      "gate_refused": "out_of_scope" in a["flags"], "answer": a["answer"],
                      "sentences": split_answer(a["answer"]),
                      "passages": [{"n": c["n"], "source_type": c["source_type"], "text": c["passage"]}
                                   for c in a["citations"]],
                      "gold": [{"chunk_id": cid, "text": texts[cid]} for cid in gold.get(qid, [])]})
    return items


def fields(item: dict) -> dict:
    """Every label one answer needs: field id -> allowed values, in display order."""
    out = {}
    for s in item["sentences"]:
        out[f"s{s['i']}.needs_source"] = OPTIONS["needs_source"]
        for n in s["cites"]:
            out[f"s{s['i']}.c{n}"] = OPTIONS["support"]
        if s["cites"]:
            out[f"s{s['i']}.cited"] = OPTIONS["cited"]
        out[f"s{s['i']}.grounded"] = OPTIONS["grounded"]
    return out | {k: OPTIONS[k] for k in ANSWER_FIELDS}


def kind(field: str) -> str:
    """needs_source, support, cited, grounded, or the answer-level field name."""
    tail = field.split(".")[-1]
    return "support" if tail[0] == "c" and tail[1:].isdigit() else tail


def flatten(r: dict) -> tuple[dict, dict]:
    """Nested grader output -> (labels, reasons), both keyed by field id."""
    labels, reasons = {}, {}
    for s in r.get("sentences") or []:
        i = s.get("i")
        labels[f"s{i}.needs_source"] = s.get("needs_source")
        for n, v in (s.get("support") or {}).items():
            labels[f"s{i}.c{n}"] = v
        if s.get("support"):
            labels[f"s{i}.cited"] = s.get("cited")
        labels[f"s{i}.grounded"] = s.get("grounded")
        reasons[f"s{i}"] = (s.get("reason") or "").strip()
    labels |= {k: r.get(k) for k in ANSWER_FIELDS}
    reasons |= {"correct": (r.get("reason_correct") or "").strip(), "other": (r.get("reason_other") or "").strip()}
    return labels, reasons


def label_problem(labels: dict, item: dict, complete: bool) -> str | None:
    want = fields(item)
    extra, missing = sorted(set(labels) - set(want)), sorted(set(want) - set(labels))
    if extra or (complete and missing):
        return f"fields differ: missing {missing}, extra {extra}"
    bad = [k for k, v in labels.items() if v not in want[k]]
    return f"values not allowed: {bad}" if bad else None


def clash(labels: dict) -> str | None:
    """Full support from the cited passages means the sentence is grounded."""
    bad = [k for k, v in labels.items() if k.endswith(".cited") and v == "full"
           and labels.get(k.replace(".cited", ".grounded")) == "no"]
    return f"cited full but not grounded: {bad}" if bad else None


def validate_grades(records: list[dict], items: dict) -> tuple[list, list]:
    """Split grader output into accepted records and rejected ones (with the reason)."""
    ok, bad, seen = [], [], set()
    for r in records:
        qid = r.get("qid")
        why = "not in the sample" if qid not in items else "duplicate" if qid in seen else None
        sents = r.get("sentences") or []
        if why is None and [s.get("i") for s in sents] != [s["i"] for s in items[qid]["sentences"]]:
            why = "sentence indices differ"
        elif why is None and any(set(s) != SENTENCE_KEYS or (not s["support"] and s["cited"] != "none") for s in sents):
            why = "sentence keys differ, or an uncited sentence is not cited none"
        if why is None:
            labels, reasons = flatten(r)
            why = label_problem(labels, items[qid], complete=True) or clash(labels)
            want_reasons = {f"s{s['i']}" for s in items[qid]["sentences"]} | {"correct", "other"}
            if why is None and (set(reasons) != want_reasons or not all(reasons.values())):
                why = "a reason is missing or empty"
        if why:
            bad.append({**r, "error": why})
            continue
        seen.add(qid)
        ok.append({"qid": qid, "judge": LLM_JUDGE, "blind": False, "labels": labels, "reasons": reasons})
    return ok, bad


def merge_human(grading: list[dict], exported: list[dict], items: dict) -> list[dict]:
    """Store every exported review. A new export replaces the reviewer's earlier final labels for that
    answer; the first blind grade is never replaced. A blind grade must be complete (the page exports it only
    after the reveal) and is kept as given, so only final labels must be free of clashes. Records are merged
    in order, so several exports in one call give the same result as one call each."""
    for r in exported:
        if r.get("qid") not in items or not str(r.get("judge", "")).startswith("human:") \
                or label_problem(r.get("labels") or {}, items[r["qid"]], complete=r["blind"]) \
                or (not r["blind"] and clash(r["labels"])):
            raise ValueError(f"bad review record: {r}")
    key = lambda r: (r["qid"], r["judge"])
    out = list(grading)
    for r in exported:
        row = {k: r[k] for k in ("qid", "judge", "blind", "labels")}
        if not r["blind"]:
            out = [g for g in out if g["judge"] == LLM_JUDGE or g["blind"] or key(g) != key(r)] + [row]
        elif not any(g["blind"] and key(g) == key(r) for g in out):
            out.append(row)
    return out


def final_labels(grading: list[dict]) -> dict:
    """qid -> labels: the LLM's, replaced field by field by the reviewer's final labels."""
    out = defaultdict(dict)
    for g in sorted(grading, key=lambda g: g["judge"] != LLM_JUDGE):     # LLM first, reviews on top
        if not g["blind"]:
            out[g["qid"]].update(g["labels"])
    return dict(out)


def rate(successes: int, n: int) -> dict:
    lo, hi = clopper_pearson(successes, n) if n else (None, None)
    return {"rate": successes / n if n else None, "ci95": [lo, hi], "successes": successes, "n": n}


def answer_metrics(items: list[dict], final: dict) -> dict:
    """Citation precision and recall (statement level, interval by resampling answers), answer-level
    faithfulness, correctness and the Lecture 10 checks."""
    prec, rec = [], []                      # per answer: (numerator, denominator)
    faithful, correct, direct = [], Counter(), []
    by_type = defaultdict(Counter)
    for it in items:
        lab = final[it["qid"]]
        cites = [lab[f"s{s['i']}.c{n}"] == "yes" for s in it["sentences"] for n in s["cites"]]
        need = [s for s in it["sentences"] if lab[f"s{s['i']}.needs_source"] == "yes"]
        prec.append((sum(cites), len(cites)))
        rec.append((sum(lab.get(f"s{s['i']}.cited") == "full" for s in need), len(need)))
        if need:
            faithful.append((it["qid"], all(lab[f"s{s['i']}.grounded"] == "yes" for s in need)))
        if lab["correct"] != "n/a":
            correct[lab["correct"]] += 1
            by_type[it["type"]][lab["correct"]] += 1
        if lab["direct"] != "n/a":
            direct.append(lab["direct"] == "yes")

    def ratio(pairs):
        num, den = (sum(p[i] for p in pairs) for i in (0, 1))
        return {"rate": num / den if den else None, "ci95": list(ratio_bootstrap_ci(*zip(*pairs))),
                "successes": num, "n": den, "answers": len(pairs)}

    n_correct = sum(correct.values())
    return {
        "citation_precision": ratio(prec),
        "citation_recall": ratio(rec),
        "faithful": {**rate(sum(f for _, f in faithful), len(faithful)),
                     "unfaithful": sorted(q for q, f in faithful if not f)},
        "correct": {**rate(correct["correct"], n_correct), "counts": dict(correct),
                    "correct_or_partly": rate(correct["correct"] + correct["partly"], n_correct),
                    "wrong": sorted(it["qid"] for it in items if final[it["qid"]]["correct"] == "wrong"),
                    "by_type": {t: dict(c) for t, c in sorted(by_type.items())}},
        "direct": rate(sum(direct), len(direct)),
        "grammar": rate(sum(final[it["qid"]]["grammar"] == "yes" for it in items), len(items)),
        "declined": sorted(it["qid"] for it in items if final[it["qid"]]["declined"] == "yes"),
        "response_ok": {**rate(sum(final[it["qid"]]["response_ok"] == "yes" for it in items), len(items)),
                        "not_ok": sorted(it["qid"] for it in items if final[it["qid"]]["response_ok"] == "no")},
    }


def review_stats(grading: list[dict]) -> dict:
    """Blind agreement (reviewer's first labels vs the LLM's) and how many LLM labels the review changed,
    per label kind."""
    llm = {g["qid"]: g["labels"] for g in grading if g["judge"] == LLM_JUDGE}
    agree, changed = defaultdict(Counter), defaultdict(Counter)
    reviewed = set()
    for g in grading:
        if g["judge"] == LLM_JUDGE:
            continue
        target = agree if g["blind"] else changed
        if not g["blind"]:
            reviewed.add(g["qid"])
        for f, v in g["labels"].items():
            same = v == llm[g["qid"]][f]
            target[kind(f)]["same" if same else "different"] += 1
    summary = lambda d: {k: dict(c) for k, c in sorted(d.items())} | {
        "all": dict(sum(d.values(), Counter()))}
    blind = sorted({g["qid"] for g in grading if g["blind"]})
    return {"reviewed_answers": len(reviewed), "blind_answers": blind,
            "blind_agreement": summary(agree), "review_vs_llm": summary(changed)}


def load_items() -> tuple[list[dict], dict]:
    answers = {a["qid"]: a for a in read_jsonl(RESULTS_DIR / "answers.jsonl")}
    questions = {q["qid"]: q for q in all_questions()}
    gold = {g["qid"]: g["gold_chunk_ids"] for g in read_jsonl(GOLD_PATH)}
    qids = sample_qids([questions[qid] for qid in answers])
    texts = load_texts({cid for qid in qids for cid in gold.get(qid, [])})
    items = make_items(qids, answers, questions, gold, texts)
    return items, {it["qid"]: it for it in items}


def grader_view(it: dict) -> dict:
    return {k: it[k] for k in ("qid", *TOPIC, "answer", "sentences", "passages", "gold")}


def cmd_build() -> None:
    items, _ = load_items()
    for start in range(0, len(items), BATCH_SIZE):
        name = f"grade-{start // BATCH_SIZE + 1}"
        batch = {"batch": name, "items": [grader_view(it) for it in items[start:start + BATCH_SIZE]]}
        WORK_DIR.mkdir(parents=True, exist_ok=True)
        (WORK_DIR / f"batch-{name}.json").write_text(json.dumps(batch, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"sample ({len(items)}): {[it['qid'] for it in items]}")
    print("by type:", dict(Counter(it["type"] for it in items)), "by pillar:", dict(Counter(it["pillar"] for it in items)))
    print(f"sentences {sum(len(it['sentences']) for it in items)}, citations "
          f"{sum(len(s['cites']) for it in items for s in it['sentences'])}; blind {blind_qids(items)}")


def cmd_ingest(*paths: str) -> None:
    _, by_qid = load_items()
    ok, bad = validate_grades([r for p in paths for r in read_jsonl(p)], by_qid)
    new = {r["qid"] for r in ok}
    grading = [g for g in read_jsonl(GRADING_PATH) if not (g["judge"] == LLM_JUDGE and g["qid"] in new)] + ok
    write_jsonl(GRADING_PATH, sorted(grading, key=lambda g: (g["qid"], g["judge"] != LLM_JUDGE)))
    missing = sorted(set(by_qid) - {g["qid"] for g in grading if g["judge"] == LLM_JUDGE})
    print(f"accepted {len(ok)}, rejected {len(bad)}; sampled answers still without an LLM grade: {missing}")
    for r in bad:
        print("  REJECTED", r.get("qid"), "-", r["error"])
    if bad:
        sys.exit(1)


def cmd_page(author: str) -> None:
    items, _ = load_items()
    llm = {g["qid"]: g for g in read_jsonl(GRADING_PATH) if g["judge"] == LLM_JUDGE}
    blind = set(blind_qids(items))
    questions = [{**grader_view(it), "blind": it["qid"] in blind, "fields": list(fields(it).items()),
                  "llm": llm[it["qid"]]["labels"], "reasons": llm[it["qid"]]["reasons"]}
                 for it in sorted(items, key=lambda it: (it["qid"] not in blind, it["qid"]))]
    digest = hashlib.sha256(json.dumps(questions, sort_keys=True).encode()).hexdigest()[:10]
    data = {"page_id": f"grade-{author}-{digest}", "author": author, "questions": questions}
    template = (EVAL_DIR / "grade_page.html").read_text(encoding="utf-8")
    out = WORK_DIR / f"grade-{author}.html"
    out.write_text(template.replace("/*DATA*/null", json.dumps(data, ensure_ascii=False).replace("</", "<\\/")),
                   encoding="utf-8")
    print(f"{out}: {len(questions)} answers, blind {sorted(blind)}")


def cmd_report(*paths: str) -> None:
    items, by_qid = load_items()
    grading = merge_human(read_jsonl(GRADING_PATH), [r for p in paths for r in read_jsonl(p)], by_qid)
    write_jsonl(GRADING_PATH, sorted(grading, key=lambda g: (g["qid"], g["judge"] != LLM_JUDGE, g["blind"])))
    final = final_labels(grading)
    missing = sorted(set(by_qid) - set(final))
    if missing:
        sys.exit(f"no grade yet for {missing}")
    meta = json.loads((RESULTS_DIR / "generation_meta.json").read_text(encoding="utf-8"))
    result = {"meta": {"answers": meta, "sample": [it["qid"] for it in items], "judge": LLM_JUDGE},
              **answer_metrics(items, final), "review": review_stats(grading)}
    (RESULTS_DIR / "grading.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k != "meta"}, indent=1))


if __name__ == "__main__":
    {"build": cmd_build, "ingest": cmd_ingest, "page": cmd_page, "report": cmd_report}[sys.argv[1]](*sys.argv[2:])
