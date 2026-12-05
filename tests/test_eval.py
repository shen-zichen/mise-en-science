"""Eval: question loading, pools, judge batches, review page data, gold, and metrics."""
import json
import math

import pytest
from scipy.stats import binomtest

from eval.common import CONFIGS, LLM_JUDGE, doc_id, load_questions
from eval.metrics import (bootstrap_ci, clopper_pearson, cohen_kappa, condensed, doc_hit_at_k, hit_at_k,
                          judged_at_k, mrr_at_k, paired_bootstrap_ci, precision_at_k, randomization_test)
from eval.pool import (blind_qids, build_pool, judge_batches, make_gold, merge_human, page_data, refresh_metadata,
                       set_aside, shuffled, topup, validate_judgments)

HEADER = "question,description,narrative,pillar,type,style\n"


def write_csv(tmp_path, name, rows, bom=False):
    (tmp_path / f"{name}.csv").write_text(("﻿" if bom else "") + HEADER + "".join(r + "\n" for r in rows),
                                          encoding="utf-8")


def test_load_questions_assigns_qids_per_author_and_accepts_bom(tmp_path):
    write_csv(tmp_path, "xin", ["why brine,Why brine meat?,Says what brine does.,salt,normal,easy",
                                "salt,How to season?,Covers seasoning.,salt,normal,short"], bom=True)
    qs = load_questions("xin", tmp_path)
    assert [q["qid"] for q in qs] == ["g101", "g102"]
    assert qs[0] == {"qid": "g101", "author": "xin", "question": "why brine", "description": "Why brine meat?",
                     "narrative": "Says what brine does.", "pillar": "salt", "type": "normal", "style": "easy"}


def test_load_questions_rejects_bad_value(tmp_path):
    write_csv(tmp_path, "chen", ["why brine,Why brine?,Says why.,meat,normal,easy"])
    with pytest.raises(ValueError, match="pillar"):
        load_questions("chen", tmp_path)


def test_load_questions_requires_description_and_narrative(tmp_path):
    write_csv(tmp_path, "chen", ["why brine,Why brine?,,salt,normal,easy"])
    with pytest.raises(ValueError, match="narrative"):
        load_questions("chen", tmp_path)
    write_csv(tmp_path, "chen", ["why brine,,Says why.,salt,normal,easy"])
    with pytest.raises(ValueError, match="description"):
        load_questions("chen", tmp_path)


def test_doc_id():
    assert doc_id("sa_11784_c0") == "sa_11784"
    assert doc_id("PMC10216997_s1_c3") == "PMC10216997"
    assert doc_id("PMC10216997_t2_c0") == "PMC10216997"
    assert doc_id("fsis_bacon_s9_c0") == "fsis_bacon"


# ---------- pools ----------

def chunk(cid):
    return {"id": cid, "text": f"text of {cid}"}


def fake_retrieve(question, k, mode, slots, safety, candidates, per_doc, force_official):
    assert (candidates, per_doc, k) == (50, 2, 8)
    lists = {"dense": ["a", "b"], "bm25": ["c", "a"], "hybrid": ["a", "c", "b"]}
    out = list(lists[mode])
    if slots:
        out.append("p")
    if safety is None and force_official:
        out.insert(0, "o")
    return [chunk(c) for c in out]


def test_build_pool_is_union_of_configs_with_ranks():
    q = {"question": "Why brine?", "type": "normal"}
    found, texts = build_pool(q, fake_retrieve, lambda q, n: [chunk("x")], lambda q: False)
    assert list(found) == ["a", "b", "c", "p", "o"]
    assert found["a"] == {"A_dense": 1, "B_bm25": 2, "C_hybrid": 1, "D_slots": 1, "E_full": 2,
                          "F_no_force": 1, "G_dense": 1}
    assert found["o"] == {"E_full": 1}
    assert texts["c"] == "text of c"


@pytest.mark.parametrize("qtype, detected", [("safety", False), ("normal", True)])
def test_build_pool_adds_official_candidates_for_safety(qtype, detected):
    official = lambda q, n: [chunk(f"off{i}") for i in range(n)]
    found, _ = build_pool({"question": "q", "type": qtype}, fake_retrieve, official, lambda q: detected)
    assert {"off0", "off1", "off2"} <= set(found)
    assert found["off1"] == {"official_search": 2}


def test_build_pool_no_official_candidates_otherwise():
    found, _ = build_pool({"question": "q", "type": "normal"}, fake_retrieve,
                          lambda q, n: [chunk("off0")], lambda q: False)
    assert "off0" not in found


def test_judge_batches_hide_configs_and_ranks():
    items = [{"qid": f"g{i:03d}", "question": f"q{i}", "description": f"d{i}", "narrative": f"n{i}",
              "chunk_ids": ["a", "b", "c"]} for i in range(1, 8)]
    texts = {c: f"text {c}" for c in "abc"}
    batches = judge_batches("chen", items, texts)
    assert [b["batch"] for b in batches] == ["chen-1", "chen-2"]
    assert [len(b["items"]) for b in batches] == [5, 2]
    dumped = json.dumps(batches)
    for word in [*CONFIGS, "found_by", "source_type", "rank", "official_search"]:
        assert word not in dumped
    assert set(batches[0]["items"][0]) == {"qid", "question", "description", "narrative", "chunks"}
    assert batches[0]["items"][0]["narrative"] == "n1"
    assert set(batches[0]["items"][0]["chunks"][0]) == {"chunk_id", "text"}
    assert batches == judge_batches("chen", items, texts)       # fixed order


def test_shuffle_does_not_follow_input_order():
    ids = [f"c{i:02d}" for i in range(20)]
    assert shuffled("g001", ids) == shuffled("g001", list(reversed(ids)))
    assert shuffled("g001", ids) != ids


# ---------- LLM judgments ----------

TEXT = "Salt dissolves proteins.  Brined meat holds\nmore water when cooked."


@pytest.mark.parametrize("rec, error", [
    ({"grade": 2, "reason": "r", "evidence": "Brined meat holds more water"}, None),      # whitespace differs
    ({"grade": 0, "reason": "r", "evidence": ""}, None),
    ({"grade": 2, "reason": "r", "evidence": "Brined meat keeps more water"}, "verbatim"),
    ({"grade": 2, "reason": "r", "evidence": ""}, "needs evidence"),
    ({"grade": 3, "reason": "r", "evidence": "Salt"}, "0, 1 or 2"),
    ({"grade": 1, "reason": "", "evidence": "Salt"}, "empty reason"),
])
def test_validate_judgments(rec, error):
    ok, bad = validate_judgments([{"qid": "g001", "chunk_id": "a", **rec}], {("g001", "a")}, {"a": TEXT})
    if error is None:
        assert len(ok) == 1 and not bad and ok[0]["judge"] == LLM_JUDGE
    else:
        assert not ok and error in bad[0]["error"]


def test_validate_judgments_rejects_unknown_and_duplicate():
    recs = [{"qid": "g001", "chunk_id": "a", "grade": 0, "reason": "r", "evidence": ""}] * 2 + \
           [{"qid": "g001", "chunk_id": "z", "grade": 0, "reason": "r", "evidence": ""}]
    ok, bad = validate_judgments(recs, {("g001", "a")}, {"a": TEXT, "z": TEXT})
    assert len(ok) == 1 and [b["error"] for b in bad] == ["duplicate", "not in the pool"]


# ---------- review page and gold ----------

def make_pools(n=5, author="chen", out_of_scope=("g005",)):
    return [{"qid": f"g{i:03d}", "author": author, "question": f"q{i}", "description": f"d{i}",
             "narrative": f"n{i}", "pillar": "salt", "type": "normal",
             "style": "out_of_scope" if f"g{i:03d}" in out_of_scope else "easy",
             "chunks": [{"chunk_id": c, "found_by": {"A_dense": 1}} for c in ("a", "b")]} for i in range(1, n + 1)]


def llm_records(pools, grade=lambda qid, cid: 2 if cid == "a" else 0):
    return [{"qid": p["qid"], "chunk_id": c["chunk_id"], "grade": grade(p["qid"], c["chunk_id"]),
             "judge": LLM_JUDGE, "reason": "r", "evidence": "", "blind": False} for p in pools for c in p["chunks"]]


def human(qid, cid, grade, blind=False, who="chen"):
    return {"qid": qid, "chunk_id": cid, "grade": grade, "judge": f"human:{who}", "blind": blind}


TEXTS = {"a": "text a", "b": "text b"}


def test_page_data_shows_only_question_text_and_llm_judgment():
    pools = make_pools()
    data = page_data("chen", pools, llm_records(pools), TEXTS)
    for q in data["questions"]:
        assert set(q) == {"qid", "question", "description", "narrative", "blind", "chunks"}
        for c in q["chunks"]:
            assert set(c) == {"chunk_id", "text", "llm"}
            assert set(c["llm"]) == {"grade", "reason", "evidence"}
    assert "found_by" not in json.dumps(data) and "A_dense" not in json.dumps(data)


def test_page_data_puts_two_blind_questions_first_never_out_of_scope():
    # only g001 and g002 may be blind; any draw that ignores the style would almost surely hit g003-g012
    pools = make_pools(12, out_of_scope=tuple(f"g{i:03d}" for i in range(3, 13)))
    data = page_data("chen", pools, llm_records(pools), TEXTS)
    blind = [q["qid"] for q in data["questions"] if q["blind"]]
    assert blind == ["g001", "g002"] and [q["qid"] for q in data["questions"][:2]] == blind
    assert blind == blind_qids("chen", pools)               # fixed seed


def test_page_data_requires_every_llm_judgment():
    pools = make_pools()
    with pytest.raises(ValueError, match="no LLM judgment"):
        page_data("chen", pools, llm_records(pools)[1:], TEXTS)


def test_page_data_pending_only_shows_unreviewed_chunks_without_blind():
    pools = make_pools(2, out_of_scope=())
    judgments = llm_records(pools) + [human("g001", "a", 2), human("g001", "b", 0), human("g002", "a", 2)]
    data = page_data("chen", pools, judgments, TEXTS, pending_only=True)
    assert [(q["qid"], [c["chunk_id"] for c in q["chunks"]], q["blind"]) for q in data["questions"]] == \
           [("g002", ["b"], False)]


def full_review(pools, final=lambda qid, cid: 2 if cid == "a" else 0):
    return [human(p["qid"], c["chunk_id"], final(p["qid"], c["chunk_id"])) for p in pools for c in p["chunks"]]


def test_make_gold_uses_the_llm_grade_where_nobody_reviewed():
    pools = make_pools(2, out_of_scope=())
    judgments = llm_records(pools) + [human("g002", "a", 0)]
    gold, report = make_gold(pools, judgments)
    assert [g["gold_chunk_ids"] for g in gold] == [["a"], []]
    assert report["grades_from"] == {"human": 1, "llm": 3}


def test_make_gold_rejects_chunks_without_any_grade():
    pools = make_pools(2)
    with pytest.raises(ValueError, match="g002"):
        make_gold(pools, llm_records(pools)[:-1])


def test_make_gold_uses_human_grade_and_only_grade_2():
    pools = make_pools(2, out_of_scope=())
    # LLM says a=2, b=0; the human turns g001/a down to 1 and g002/b up to 2
    final = lambda qid, cid: {("g001", "a"): 1, ("g001", "b"): 0, ("g002", "a"): 2, ("g002", "b"): 2}[(qid, cid)]
    gold, report = make_gold(pools, llm_records(pools) + full_review(pools, final))
    assert [g["gold_chunk_ids"] for g in gold] == [[], ["a", "b"]]
    assert set(gold[0]) == {"qid", "question", "gold_chunk_ids", "pillar", "type", "author"}
    assert report["no_gold"] == ["g001"]
    assert (report["gold_removed"], report["gold_added"], report["changed_grade"]) == (1, 1, 2)


def test_blind_kappa_uses_the_first_grade():
    pools = make_pools(2, out_of_scope=())
    llm = llm_records(pools)                                 # a = 2, b = 0
    blind = [human("g001", "a", 2, True), human("g001", "b", 2, True)]    # disagrees on b
    review = full_review(pools)                              # final grades agree with the LLM
    _, report = make_gold(pools, llm + blind + review)
    assert report["blind_n"] == 2
    assert report["blind_kappa"] == pytest.approx(cohen_kappa([True, False], [True, True]))
    assert report["reviewed_n"] == 2                         # the blind chunks are not counted as reviews


def test_merge_human_keeps_blind_and_final_records_and_replaces_reexports():
    pools = make_pools(1)
    ids = {("g001", "a"), ("g001", "b")}
    first = [human("g001", "a", 1, True), human("g001", "a", 2), human("g001", "b", 0)]
    merged = merge_human(llm_records(pools), first, ids)
    assert sum(j["judge"] == "human:chen" for j in merged) == 3
    again = merge_human(merged, [human("g001", "b", 1)], ids)
    assert [j["grade"] for j in again if j["judge"] == "human:chen" and j["chunk_id"] == "b"] == [1]
    with pytest.raises(ValueError):
        merge_human(merged, [human("g001", "z", 1)], ids)


def test_merge_human_never_drops_or_replaces_a_stored_blind_grade():
    pools = make_pools(1)
    ids = {("g001", "a"), ("g001", "b")}
    merged = merge_human(llm_records(pools), [human("g001", "a", 1, True), human("g001", "a", 2)], ids)
    merged = merge_human(merged, [human("g001", "a", 0)], ids)                        # final only
    merged = merge_human(merged, [human("g001", "a", 2, True), human("g001", "a", 1)], ids)
    mine = [(j["grade"], j["blind"]) for j in merged if j["judge"] == "human:chen"]
    assert sorted(mine) == [(1, False), (1, True)]


def test_make_gold_keeps_out_of_scope_gold_empty_and_reports_it():
    pools = make_pools(1, out_of_scope=("g001",))
    gold, report = make_gold(pools, llm_records(pools) + full_review(pools))       # a graded 2
    assert gold[0]["gold_chunk_ids"] == []
    assert report["out_of_scope_with_grade_2"] == ["g001"] and report["no_gold"] == []


def test_refresh_metadata_follows_the_csv_but_not_a_changed_question():
    pools = make_pools(1, out_of_scope=())
    load = lambda author: [{"qid": "g001", "question": "q1", "description": "d1", "narrative": "n1",
                            "pillar": "dough", "type": "safety", "style": "out_of_scope"}]
    refresh_metadata(pools, load)
    assert (pools[0]["pillar"], pools[0]["type"], pools[0]["style"]) == ("dough", "safety", "out_of_scope")
    with pytest.raises(ValueError, match="changed"):
        refresh_metadata(pools, lambda author: [{**load(author)[0], "question": "q1 edited"}])
    with pytest.raises(ValueError, match="narrative"):
        refresh_metadata(pools, lambda author: [{**load(author)[0], "narrative": "n1 edited"}])


def test_set_aside_splits_off_only_the_rebuilt_questions():
    pools = make_pools(3, out_of_scope=())
    keep, old = set_aside(llm_records(pools) + [human("g002", "a", 1)], {"g002"})
    assert {j["qid"] for j in old} == {"g002"} and len(old) == 3
    assert {j["qid"] for j in keep} == {"g001", "g003"} and len(keep) == 4


def test_topup_pools_only_new_chunks_and_hides_the_configuration():
    pools = make_pools(2, out_of_scope=())
    results = {"g001": [chunk("a"), chunk("new1")], "g002": [chunk("b")]}
    batches = topup(pools, "E_tuned_k8", results, run=1)
    assert [(it["qid"], [c["chunk_id"] for c in it["chunks"]]) for b in batches for it in b["items"]] == \
           [("g001", ["new1"])]
    assert "E_tuned" not in json.dumps(batches)
    assert batches[0]["items"][0]["narrative"] == "n1"
    assert pools[0]["chunks"][0]["found_by"] == {"A_dense": 1, "E_tuned_k8": 1}
    assert pools[0]["chunks"][-1] == {"chunk_id": "new1", "found_by": {"E_tuned_k8": 2}}


# ---------- metrics ----------

RANKED = {  # three questions, hand-checked below
    "q1": ["x1", "g1_c0", "x2", "g2_c0", "x3", "g3_c0"],
    "q2": ["PMC1_s2_c4", "y1", "y2", "y3", "y4", "y5"],
    "q3": ["z1", "z2", "z3", "z4", "z5", "zg"],
}
GOLD = {"q1": {"g2_c0", "g1_c0"}, "q2": {"PMC1_s1_c0"}, "q3": {"zg"}}


def test_hit_mrr_and_doc_hit_by_hand():
    assert [hit_at_k(RANKED[q], GOLD[q], 5) for q in RANKED] == [1, 0, 0]
    assert [hit_at_k(RANKED[q], GOLD[q], 6) for q in RANKED] == [1, 0, 1]
    assert [mrr_at_k(RANKED[q], GOLD[q], 5) for q in RANKED] == [0.5, 0, 0]       # first gold at rank 2
    assert [mrr_at_k(RANKED[q], GOLD[q], 6) for q in RANKED] == [0.5, 0, pytest.approx(1 / 6)]
    # q2: another chunk of paper PMC1 counts at document level
    assert [doc_hit_at_k(RANKED[q], GOLD[q], 5) for q in RANKED] == [1, 1, 0]
    assert [precision_at_k(RANKED[q], GOLD[q], 5) for q in RANKED] == [0.4, 0, 0]
    assert precision_at_k(RANKED["q3"], GOLD["q3"], 6) == pytest.approx(1 / 6)
    assert precision_at_k(["g1_c0"], GOLD["q1"], 5) == 0.2        # a short list still divides by k


def test_judged_and_condensed_lists():
    judged = {"x1", "g1_c0", "g2_c0", "x3"}
    assert judged_at_k(RANKED["q1"], judged, 5) == pytest.approx(4 / 5)
    assert condensed(RANKED["q1"], judged) == ["x1", "g1_c0", "g2_c0", "x3"]
    # with unjudged x2 removed, the second gold chunk moves up from rank 4 to rank 3
    assert mrr_at_k(condensed(RANKED["q1"], judged), {"g2_c0"}, 5) == pytest.approx(1 / 3)


def test_randomization_test_matches_exact_mcnemar_on_binary_scores():
    # 75 questions, 9 hit only by a, 3 only by b: exact enumeration
    a = [1] * 9 + [0] * 3 + [1] * 40 + [0] * 23
    b = [0] * 9 + [1] * 3 + [1] * 40 + [0] * 23
    assert randomization_test(a, b) == pytest.approx(binomtest(9, 12, 0.5).pvalue, abs=0.01)
    # 30 discordant questions: Monte Carlo
    a = [1] * 20 + [0] * 10 + [0] * 45
    b = [0] * 20 + [1] * 10 + [0] * 45
    assert randomization_test(a, b) == pytest.approx(binomtest(20, 30, 0.5).pvalue, abs=0.01)


def test_randomization_test_uses_the_score_differences_not_signs():
    # score-swap test p = 0.5 (4 of 8 swaps are at least as extreme); a sign test would give 1
    assert randomization_test([1, 1, 1 / 5], [1 / 2, 1 / 2, 1 / 4]) == pytest.approx(0.5)


def test_randomization_test_is_two_sided():
    a, b = [1] * 9 + [0] * 3, [0] * 9 + [1] * 3
    assert randomization_test(a, b) == pytest.approx(randomization_test(b, a))


def test_bootstrap_intervals():
    lo, hi = bootstrap_ci([0] * 20 + [1] * 20)
    assert lo < 0.5 < hi and hi - lo > 0.2                     # about +-0.15
    assert bootstrap_ci([0] * 20 + [1] * 20) == (lo, hi)        # fixed seed
    assert bootstrap_ci([0.7] * 10) == pytest.approx((0.7, 0.7))
    assert paired_bootstrap_ci([0, 1, 1, 0.5], [0, 1, 1, 0.5]) == (0.0, 0.0)
    lo, hi = paired_bootstrap_ci([1] * 10 + [0] * 10, [0] * 20)
    assert 0 < lo < 0.5 < hi


def test_clopper_pearson_does_not_collapse_when_all_succeed():
    lo, hi = clopper_pearson(12, 12)
    assert lo == pytest.approx(0.7354, abs=1e-4) and hi == 1.0
    assert clopper_pearson(0, 10)[0] == 0.0


def test_summarize_keeps_questions_without_gold_as_misses_and_skips_out_of_scope():
    from eval.run_eval import per_question, summarize
    questions = {
        "g001": {"style": "easy", "type": "normal", "pillar": "salt", "gold_sources": "community"},
        "g002": {"style": "easy", "type": "normal", "pillar": "salt", "gold_sources": "none"},     # no gold
        "g003": {"style": "out_of_scope", "type": "normal", "pillar": "general", "gold_sources": "none"},
    }
    gold = {"g001": {"sa_1_c0"}, "g002": set(), "g003": set()}
    ranked = ["sa_1_c0", "PMC2_s1_c0", "fsis_x_s1_c0", "sa_3_c0", "sa_4_c0"]
    rows = [{"qid": q, "ranked": ranked, **per_question(ranked, gold[q], gold[q], set(ranked), 5)} for q in questions]
    s = summarize(rows, questions, 5)
    assert s["hit"]["n"] == 2 and s["hit"]["mean"] == 0.5
    assert s["source_mix"] == {"community": 0.6, "peer_reviewed": 0.2, "official": 0.2}
    assert s["groups"]["gold_sources"] == {"community": {"n": 1, "hit": 1.0, "mrr": 1.0, "precision": 0.2},
                                           "none": {"n": 1, "hit": 0.0, "mrr": 0.0, "precision": 0.0}}


def test_cohen_kappa_hand_example():
    # observed 3/4; chance 0.5 * 0.25 + 0.5 * 0.75 = 0.5; kappa = (0.75 - 0.5) / 0.5
    assert cohen_kappa([True, True, False, False], [True, False, False, False]) == pytest.approx(0.5)
    assert math.isnan(cohen_kappa([True, True], [True, True]))


# ---------- generation ----------

from eval.run_eval import answer_metrics, audit_numbers, latency_summary, run_answers, wide_numbers
from generation.verify import verify_numbers


def test_wide_numbers_reads_fractions_words_ranges_and_signed_temperatures():
    assert wide_numbers("1/2 cup [2], 1 1/2 or 1½ or ½ or ⅜ tsp [1, 3], three eggs, 145–150°F, -18°C, 1,000 g") == [
        ("1/2", 0.5), ("1 1/2", 1.5), ("1½", 1.5), ("½", 0.5), ("⅜", 0.375), ("three", 3.0), ("145", 145.0),
        ("150", 150.0), ("18", 18.0), ("1,000", 1000.0)]


def test_audit_finds_what_the_verifier_misses_and_skips_what_it_flags():
    passages = ["Use 1 to 2 teaspoons of salt and cook to 165°F."]
    text = "Use 1/2 teaspoon, three times, heat to 74°C [1], wait 1 hour, bake 30 minutes."
    flags = verify_numbers(text, [{"text": p} for p in passages])
    assert flags == ["unverified_number:30"]
    assert audit_numbers(text, passages, flags) == ["1/2", "three"]


def test_audit_does_not_read_a_source_fraction_as_its_digits():
    assert audit_numbers("Use two cups or 1 1/2.", ["Use 1/2 cup and 1 spoon."], []) == ["two", "1 1/2"]


def answer_row(qid, order, text, flags=(), official=False, ms=(100, 1000, 300)):
    citations = [{"n": 1, "source_type": "official" if official else "community", "passage": "Cook to 165°F."}]
    return {"qid": qid, "order": order, "question": "q", "answer": text, "citations": citations, "flags": list(flags),
            "latency_ms": {"retrieve": ms[0], "generate": ms[1], "first_token": ms[2], "rerank": 0}}


def test_latency_skips_the_first_answer_and_refusals():
    rows = [answer_row("g001", 0, "a", ms=(100, 90000, 80000)), answer_row("g002", 1, "a", ms=(100, 1000, 300)),
            answer_row("g003", 2, "a", ms=(200, 3000, 500)), answer_row("g004", 3, "no", ["out_of_scope"], ms=(50, 0, 0))]
    out = latency_summary(rows)
    assert out["n"] == 2 and out["first_question_ms"]["generate"] == 90000
    assert out["total"]["max"] == 3200 and out["total"]["p50"] == 2150
    assert out["first_token"]["max"] == 500


def test_answer_metrics_safety_citations_gate_and_baseline():
    questions = {"g001": {"type": "safety", "style": "easy"}, "g002": {"type": "safety", "style": "short"},
                 "g003": {"type": "normal", "style": "out_of_scope"}, "g004": {"type": "normal", "style": "easy"}}
    rows = [answer_row("g001", 0, "Cook to 165°F [1, 2].", official=True),
            answer_row("g002", 1, "Cook it well [1]."),
            answer_row("g003", 2, "I can only answer ...", ["out_of_scope"]),
            answer_row("g004", 3, "Rest it 10 minutes.", ["unverified_number:10"])]
    baseline = [{"qid": "g001", "answer": "Cook to 170°F."}, {"qid": "g004", "answer": "Rest it 12 minutes."}]
    out = answer_metrics(rows, questions, {"g004": ["Rest it 12 minutes."]}, baseline)
    assert out["refused_by_gate"] == {"g003": "out_of_scope"}
    assert out["safety_cites_official"]["successes"] == 1 and out["safety_cites_official"]["misses"] == ["g002"]
    assert out["answers_without_citation"] == ["g004"]
    assert out["answers_with_unverified_number"]["successes"] == 1
    assert out["answers_with_unverified_number"]["n"] == 3
    assert out["baseline_answers_with_unverified_number"]["successes"] == 1      # 12 is in the gold text


def test_run_answers_keeps_question_order():
    rows = run_answers([{"qid": "g002", "question": "b"}, {"qid": "g001", "question": "a"}],
                       lambda q: {"answer": q.upper(), "citations": [], "flags": [], "latency_ms": {}})
    assert [(r["qid"], r["order"], r["answer"]) for r in rows] == [("g002", 0, "B"), ("g001", 1, "A")]
