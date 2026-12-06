"""Candidate pools, LLM-judge batches, review pages and gold labels (process in eval/README.md).

Run from the repo root (Qdrant local mode: stop the app first):
    PYTHONPATH=. python eval/pool.py build chen            # pools + judge batches for eval/questions/chen.csv
    PYTHONPATH=. python eval/pool.py build chen --replace  # rebuild: set aside chen's earlier grades first
    PYTHONPATH=. python eval/pool.py ingest data/eval/judged-chen-1.jsonl
    PYTHONPATH=. python eval/pool.py gold                  # eval/gold.jsonl from the stored grades
    PYTHONPATH=. python eval/pool.py page chen             # optional review page: data/eval/review-chen.html
    PYTHONPATH=. python eval/pool.py gold data/eval/reviewed-chen.jsonl   # merge a review export first
    PYTHONPATH=. python eval/pool.py topup NAME '{"k": 8, "mode": "hybrid", ...}'   # after tuning
"""
import hashlib
import json
import random
import sys
from collections import Counter

from eval.common import (CONFIGS, GOLD_PATH, JUDGMENTS_PATH, LLM_JUDGE, POOLS_PATH, TOPIC, WORK_DIR,
                         load_questions, load_texts, read_jsonl, write_jsonl)
from eval.metrics import cohen_kappa

POOL_K = 8            # judged depth: the reported k = 5 and 6 plus room for a TOP_K = 8 trial
OFFICIAL_EXTRA = 3    # official_search results added for safety questions
BATCH_SIZE = 5        # questions per judge batch
N_BLIND = 2           # questions per author graded before the LLM grade is shown


def build_pool(q: dict, retrieve_fn, official_fn, safety_fn, configs: dict = CONFIGS, k: int = POOL_K):
    """Union of what each configuration returns, plus official candidates for safety questions.
    Returns ({chunk_id: {source: rank}}, {chunk_id: text}), in first-seen order."""
    found, texts = {}, {}

    def add(source, chunks):
        for rank, c in enumerate(chunks, start=1):
            found.setdefault(c["id"], {})[source] = rank
            texts[c["id"]] = c["text"]

    for name, params in configs.items():
        add(name, retrieve_fn(q["question"], k=k, **params))
    if q["type"] == "safety" or safety_fn(q["question"]):
        add("official_search", official_fn(q["question"], OFFICIAL_EXTRA))
    return found, texts


def shuffled(qid: str, chunk_ids: list[str]) -> list[str]:
    """Fixed per-question order that hides which configuration found a chunk and at what rank."""
    ids = sorted(chunk_ids)
    random.Random(f"order-{qid}").shuffle(ids)
    return ids


def topic(q: dict) -> dict:
    return {"qid": q["qid"], **{k: q[k] for k in TOPIC}}


def judge_batches(name: str, items: list[dict], texts: dict) -> list[dict]:
    """Judge input: the topic (question, description, narrative) and chunk text only,
    BATCH_SIZE questions per batch."""
    batches = []
    for start in range(0, len(items), BATCH_SIZE):
        part = items[start:start + BATCH_SIZE]
        batches.append({"batch": f"{name}-{start // BATCH_SIZE + 1}", "items": [
            {**topic(it),
             "chunks": [{"chunk_id": cid, "text": texts[cid]} for cid in shuffled(it["qid"], it["chunk_ids"])]}
            for it in part]})
    return batches


def _norm(s: str) -> str:
    return " ".join(s.split())


def validate_judgments(records: list[dict], pool_ids: set[tuple], texts: dict) -> tuple[list, list]:
    """Split LLM judgments into accepted and rejected (with the reason)."""
    ok, bad, seen = [], [], set()
    for r in records:
        key = (r.get("qid"), r.get("chunk_id"))
        ev = (r.get("evidence") or "").strip()
        if key not in pool_ids:
            why = "not in the pool"
        elif key in seen:
            why = "duplicate"
        elif r.get("grade") not in (0, 1, 2):
            why = "grade must be 0, 1 or 2"
        elif not (r.get("reason") or "").strip():
            why = "empty reason"
        elif r["grade"] > 0 and not ev:
            why = "grade 1 or 2 needs evidence"
        elif ev and _norm(ev) not in _norm(texts[key[1]]):
            why = "evidence is not a verbatim part of the chunk"
        else:
            seen.add(key)
            ok.append({"qid": key[0], "chunk_id": key[1], "grade": r["grade"], "judge": LLM_JUDGE,
                       "reason": r["reason"].strip(), "evidence": ev, "blind": False})
            continue
        bad.append({**r, "error": why})
    return ok, bad


def replace_records(judgments: list[dict], new: list[dict], same) -> list[dict]:
    """Drop old records that `same(old)` matches, then append the new ones."""
    return [j for j in judgments if not same(j)] + new


def blind_qids(author: str, pools: list[dict]) -> list[str]:
    """N_BLIND random questions of an author (fixed seed), never out_of_scope."""
    candidates = sorted(p["qid"] for p in pools if p["author"] == author and p["style"] != "out_of_scope")
    return sorted(random.Random(f"blind-{author}").sample(candidates, N_BLIND))


def page_data(author: str, pools: list[dict], judgments: list[dict], texts: dict, pending_only: bool = False) -> dict:
    """What the review page shows: the topic, chunk text, and the LLM judgment. Nothing about
    source type, configuration or rank."""
    llm = {(j["qid"], j["chunk_id"]): j for j in judgments if j["judge"] == LLM_JUDGE}
    human = {(j["qid"], j["chunk_id"]) for j in judgments if j["judge"].startswith("human:") and not j["blind"]}
    mine = [p for p in pools if p["author"] == author]
    blind = set() if pending_only else set(blind_qids(author, mine))
    questions = []
    for p in sorted(mine, key=lambda p: (p["qid"] not in blind, p["qid"])):
        ids = [c["chunk_id"] for c in p["chunks"] if not (pending_only and (p["qid"], c["chunk_id"]) in human)]
        if not ids:
            continue
        missing = [cid for cid in ids if (p["qid"], cid) not in llm]
        if missing:
            raise ValueError(f"{p['qid']}: no LLM judgment for {missing}")
        questions.append({**topic(p), "blind": p["qid"] in blind, "chunks": [
            {"chunk_id": cid, "text": texts[cid],
             "llm": {k: llm[(p["qid"], cid)][k] for k in ("grade", "reason", "evidence")}}
            for cid in shuffled(p["qid"], ids)]})
    digest = hashlib.sha256(json.dumps(questions, sort_keys=True).encode()).hexdigest()[:10]
    return {"page_id": f"{author}-{digest}", "author": author, "questions": questions}


def merge_human(judgments: list[dict], exported: list[dict], pool_ids: set[tuple]) -> list[dict]:
    """Store every exported human record. A new export replaces final grades of the same chunks;
    a stored blind grade is never replaced or dropped."""
    for r in exported:
        if (r["qid"], r["chunk_id"]) not in pool_ids or r["grade"] not in (0, 1, 2) \
                or not r["judge"].startswith("human:"):
            raise ValueError(f"bad human record: {r}")
    key = lambda r: (r["qid"], r["chunk_id"], r["judge"])
    stored_blind = {key(j) for j in judgments if j["judge"].startswith("human:") and j["blind"]}
    rows = [{k: r[k] for k in ("qid", "chunk_id", "grade", "judge", "blind")} for r in exported
            if not (r["blind"] and key(r) in stored_blind)]
    finals = {key(r) for r in rows if not r["blind"]}
    return replace_records(judgments, rows, lambda j: not j["blind"] and key(j) in finals)


def refresh_metadata(pools: list[dict], load=load_questions) -> list[dict]:
    """pillar / type / style from the current question CSVs: an author may reclassify a question
    as out_of_scope after the review. The topic text must not change after pooling: the grades depend on it."""
    current = {q["qid"]: q for author in sorted({p["author"] for p in pools}) for q in load(author)}
    for p in pools:
        q = current[p["qid"]]
        changed = [k for k in TOPIC if q[k] != p[k]]
        if changed:
            raise ValueError(f"{p['qid']}: {', '.join(changed)} changed after pooling; build it again")
        p.update(pillar=q["pillar"], type=q["type"], style=q["style"])
    return pools


def final_grades(judgments: list[dict]) -> tuple[dict, dict, dict]:
    """(final, llm, human) grades by (qid, chunk_id): a reviewer's grade when one exists, else the LLM's."""
    llm = {(j["qid"], j["chunk_id"]): j["grade"] for j in judgments if j["judge"] == LLM_JUDGE}
    human = {(j["qid"], j["chunk_id"]): j["grade"] for j in judgments if j["judge"].startswith("human:") and not j["blind"]}
    return {**llm, **human}, llm, human


def make_gold(pools: list[dict], judgments: list[dict]) -> tuple[list[dict], dict]:
    """gold.jsonl rows (final grade 2 = gold) and a report. Every pooled chunk needs a grade."""
    final, llm, human = final_grades(judgments)
    first = {(j["qid"], j["chunk_id"]): j["grade"] for j in judgments if j["judge"].startswith("human:") and j["blind"]}
    missing = {p["qid"]: n for p in pools
               if (n := sum((p["qid"], c["chunk_id"]) not in final for c in p["chunks"]))}
    if missing:
        raise ValueError(f"chunks without any grade (qid: count): {missing}")
    relevant = {p["qid"]: [c["chunk_id"] for c in p["chunks"] if final[(p["qid"], c["chunk_id"])] == 2] for p in pools}
    gold = [{"qid": p["qid"], "question": p["question"],
             "gold_chunk_ids": [] if p["style"] == "out_of_scope" else relevant[p["qid"]],
             "pillar": p["pillar"], "type": p["type"], "author": p["author"]} for p in pools]
    blind_keys = sorted(first)
    changes = Counter((llm[k] == 2, final[k] == 2) for k in human if k not in first and k in llm)
    pooled = [(p["qid"], c["chunk_id"]) for p in pools for c in p["chunks"]]
    report = {
        "questions": len(gold),
        "grades_from": {"human": sum(k in human for k in pooled), "llm": sum(k not in human for k in pooled)},
        "blind_n": len(blind_keys),
        "blind_kappa": cohen_kappa([llm[k] == 2 for k in blind_keys], [first[k] == 2 for k in blind_keys])
        if blind_keys else None,
        "reviewed_n": sum(changes.values()),
        "changed_grade": sum(llm[k] != final[k] for k in human if k not in first and k in llm),
        "gold_removed": changes[(True, False)],
        "gold_added": changes[(False, True)],
        "no_gold": [g["qid"] for g, p in zip(gold, pools) if not g["gold_chunk_ids"] and p["style"] != "out_of_scope"],
        # out_of_scope but a reviewer found an answer: ask the author whether it really is out of scope
        "out_of_scope_with_grade_2": [p["qid"] for p in pools if p["style"] == "out_of_scope" and relevant[p["qid"]]],
    }
    return gold, report


# ---------- command line ----------

def _retrieval():
    from retrieval.retrieve import is_safety_question, official_search, retrieve
    return retrieve, official_search, is_safety_question


def _pool_ids(pools):
    return {(p["qid"], c["chunk_id"]) for p in pools for c in p["chunks"]}


def set_aside(judgments: list[dict], qids: set) -> tuple[list[dict], list[dict]]:
    """Split off the grades of questions that are about to be pooled again."""
    return [j for j in judgments if j["qid"] not in qids], [j for j in judgments if j["qid"] in qids]


def cmd_build(author: str, *flags: str) -> None:
    retrieve, official_search, is_safety = _retrieval()
    questions = load_questions(author)
    keep, old = set_aside(read_jsonl(JUDGMENTS_PATH), {q["qid"] for q in questions})
    if old:
        if "--replace" not in flags:
            sys.exit(f"{author} already has {len(old)} grades; run with --replace to set them aside")
        aside = WORK_DIR / f"judgments-replaced-{author}.jsonl"
        write_jsonl(aside, read_jsonl(aside) + old)
        write_jsonl(JUDGMENTS_PATH, keep)
        print(f"set aside {len(old)} earlier grades of {author}")
    pools = [p for p in read_jsonl(POOLS_PATH) if p["author"] != author]
    items, texts = [], {}
    for q in questions:
        found, t = build_pool(q, retrieve, official_search, is_safety)
        texts.update(t)
        pools.append({**q, "chunks": [{"chunk_id": cid, "found_by": src} for cid, src in found.items()]})
        items.append({**topic(q), "chunk_ids": list(found)})
        print(f"{q['qid']}: {len(found)} chunks")
    write_jsonl(POOLS_PATH, sorted(pools, key=lambda p: p["qid"]))
    for b in judge_batches(author, items, texts):
        (WORK_DIR / f"batch-{b['batch']}.json").parent.mkdir(parents=True, exist_ok=True)
        (WORK_DIR / f"batch-{b['batch']}.json").write_text(json.dumps(b, ensure_ascii=False, indent=1), encoding="utf-8")
    sizes = [len(it["chunk_ids"]) for it in items]
    print(f"{author}: {len(items)} questions, {sum(sizes)} chunks (mean {sum(sizes) / len(sizes):.1f}); "
          f"batches in {WORK_DIR}")


def cmd_ingest(*paths: str) -> None:
    pools = read_jsonl(POOLS_PATH)
    pool_ids = _pool_ids(pools)
    records = [r for path in paths for r in read_jsonl(path)]
    texts = load_texts({r.get("chunk_id") for r in records})
    ok, bad = validate_judgments(records, pool_ids, texts)
    keys = {(r["qid"], r["chunk_id"]) for r in ok}
    judgments = replace_records(read_jsonl(JUDGMENTS_PATH), ok,
                                lambda j: j["judge"] == LLM_JUDGE and (j["qid"], j["chunk_id"]) in keys)
    write_jsonl(JUDGMENTS_PATH, judgments)
    judged = {(j["qid"], j["chunk_id"]) for j in judgments if j["judge"] == LLM_JUDGE}
    print(f"accepted {len(ok)}, rejected {len(bad)}; pooled chunks still without an LLM grade: "
          f"{len(pool_ids - judged)}; grades {dict(Counter(r['grade'] for r in ok))}")
    for r in bad:
        print("  REJECTED", r.get("qid"), r.get("chunk_id"), "-", r["error"])
    if bad:
        sys.exit(1)


def cmd_page(author: str, *flags: str) -> None:
    pools = read_jsonl(POOLS_PATH)
    mine = [p for p in pools if p["author"] == author]
    texts = load_texts({c["chunk_id"] for p in mine for c in p["chunks"]})
    data = page_data(author, pools, read_jsonl(JUDGMENTS_PATH), texts, pending_only="--pending" in flags)
    template = (POOLS_PATH.parent / "review_page.html").read_text(encoding="utf-8")
    html = template.replace("/*DATA*/null", json.dumps(data, ensure_ascii=False).replace("</", "<\\/"))
    out = WORK_DIR / f"review-{author}{'-pending' if '--pending' in flags else ''}.html"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(html, encoding="utf-8")
    n = sum(len(q["chunks"]) for q in data["questions"])
    print(f"{out}: {len(data['questions'])} questions, {n} chunks, blind {[q['qid'] for q in data['questions'] if q['blind']]}")


def cmd_gold(*paths: str) -> None:
    """Gold from the stored grades, after merging any reviewed exports given as paths."""
    pools = refresh_metadata(read_jsonl(POOLS_PATH))
    write_jsonl(POOLS_PATH, pools)
    exported = [r for path in paths for r in read_jsonl(path)]
    judgments = merge_human(read_jsonl(JUDGMENTS_PATH), exported, _pool_ids(pools))
    write_jsonl(JUDGMENTS_PATH, judgments)
    gold, report = make_gold(pools, judgments)
    write_jsonl(GOLD_PATH, gold)
    print(json.dumps(report, indent=1))


def topup(pools: list[dict], name: str, results: dict, run: int) -> list[dict]:
    """Add what a tuned configuration returned ({qid: chunk dicts}) to the pools, recording `name`
    in found_by, and return judge batches for the chunks nobody has judged yet. The batch name
    reaches the judge, so it carries a run number, never the configuration."""
    items, texts = [], {}
    for p in pools:
        found = {c["chunk_id"]: c for c in p["chunks"]}
        new = []
        for rank, c in enumerate(results[p["qid"]], start=1):
            if c["id"] not in found:
                found[c["id"]] = {"chunk_id": c["id"], "found_by": {}}
                p["chunks"].append(found[c["id"]])
                texts[c["id"]] = c["text"]
                new.append(c["id"])
            found[c["id"]]["found_by"][name] = rank
        if new:
            items.append({**topic(p), "chunk_ids": new})
    return judge_batches(f"topup{run}", items, texts)


def cmd_topup(name: str, params: str) -> None:
    """Pool the chunks a tuned configuration returns that nobody has judged yet."""
    retrieve, _, _ = _retrieval()
    params = json.loads(params)
    k = params.pop("k")
    pools = read_jsonl(POOLS_PATH)
    results = {p["qid"]: retrieve(p["question"], k=k, **params) for p in pools}
    run = 1 + len(list(WORK_DIR.glob("batch-topup*-1.json")))
    batches = topup(pools, name, results, run)
    write_jsonl(POOLS_PATH, pools)
    for b in batches:
        (WORK_DIR / f"batch-{b['batch']}.json").write_text(json.dumps(b, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"{name}: {sum(len(it['chunks']) for b in batches for it in b['items'])} new chunks, "
          f"batches batch-topup{run}-*.json")


if __name__ == "__main__":
    commands = {"build": cmd_build, "ingest": cmd_ingest, "page": cmd_page, "gold": cmd_gold, "topup": cmd_topup}
    commands[sys.argv[1]](*sys.argv[2:])
