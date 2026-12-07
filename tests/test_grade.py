"""Answer grading: sample, sentence split, label fields, grader validation, review merge, metrics."""
import math
from collections import Counter

import pytest

from eval.common import LLM_JUDGE
from eval.grade import (answer_metrics, blind_qids, fields, final_labels, merge_human, review_stats, sample_qids,
                        split_answer, validate_grades)
from eval.metrics import ratio_bootstrap_ci


def question(qid, type_="normal", pillar="salt", style="easy"):
    return {"qid": qid, "type": type_, "pillar": pillar, "style": style}


def item(qid, answer, gate_refused=False, type_="normal"):
    return {"qid": qid, "type": type_, "gate_refused": gate_refused, "sentences": split_answer(answer)}


def grader_record(qid, sentences, **answer):
    """Grader output with every answer-level label filled; `sentences` as (support dict, cited, grounded)."""
    labels = {"correct": "correct", "direct": "yes", "grammar": "yes", "declined": "no", "response_ok": "yes"}
    return {"qid": qid, "sentences": [{"i": i, "needs_source": "yes", "support": sup, "cited": cited,
                                       "grounded": grounded, "reason": "r"}
                                      for i, (sup, cited, grounded) in enumerate(sentences)],
            **labels, **answer, "reason_correct": "rc", "reason_other": "ro"}


# ---------- sample ----------

QUESTIONS = ([question(f"g0{i:02d}", "normal", "salt") for i in range(20)]
             + [question(f"g1{i:02d}", "safety", "protein") for i in range(10)]
             + [question(f"g2{i:02d}", "conflict", "dough") for i in range(6)]
             + [question(f"g3{i:02d}", "normal", "general", "out_of_scope") for i in range(3)])


def test_sample_has_every_out_of_scope_question_and_proportional_strata():
    picked = sample_qids(QUESTIONS, n=15)
    assert len(picked) == len(set(picked)) == 15
    assert {"g300", "g301", "g302"} <= set(picked)
    counts = Counter(q["qid"][:2] for q in QUESTIONS if q["qid"] in picked and q["style"] != "out_of_scope")
    # 12 places over 36 questions: quotas 20/3, 10/3, 2
    assert counts["g0"] in (6, 7) and counts["g1"] in (3, 4) and counts["g2"] == 2
    assert sum(counts.values()) == 12


def test_sample_is_fixed():
    assert sample_qids(QUESTIONS, n=15) == sample_qids(list(reversed(QUESTIONS)), n=15)


def test_blind_answers_skip_gate_refusals_and_are_fixed():
    items = [item(f"g{i:03d}", "A. B.", gate_refused=i < 3) for i in range(12)]
    blind = blind_qids(items, n=5)
    assert len(blind) == 5 and not {"g000", "g001", "g002"} & set(blind)
    assert blind == blind_qids(list(reversed(items)), n=5)


# ---------- sentences and fields ----------

def test_split_answer_keeps_citations_per_sentence():
    s = split_answer("Salt draws water out [1]. Use 2%, e.g. Kosher salt [2, 3].\n"
                     "The U.S. Department says [n] so. Done.")
    assert [x["text"] for x in s] == ["Salt draws water out [1].", "Use 2%, e.g. Kosher salt [2, 3].",
                                      "The U.S. Department says [n] so.", "Done."]
    assert [x["cites"] for x in s] == [[1], [2, 3], [], []]
    assert [x["i"] for x in s] == [0, 1, 2, 3]


def test_fields_ask_cited_only_for_sentences_with_citations():
    f = fields(item("g001", "One [1, 2]. Two."))
    assert list(f) == ["s0.needs_source", "s0.c1", "s0.c2", "s0.cited", "s0.grounded",
                       "s1.needs_source", "s1.grounded", "correct", "direct", "grammar", "declined", "response_ok"]
    assert f["s0.cited"] == ("full", "partial", "none") and f["correct"][-1] == "n/a"


# ---------- grader output ----------

ITEMS = {"g001": item("g001", "One [1, 2]. Two.")}
GOOD = grader_record("g001", [({"1": "yes", "2": "no"}, "full", "yes"), ({}, "none", "no")])


def test_validate_accepts_a_complete_record_and_flattens_it():
    ok, bad = validate_grades([GOOD], ITEMS)
    assert bad == [] and ok[0]["judge"] == LLM_JUDGE and ok[0]["blind"] is False
    assert ok[0]["labels"]["s0.c2"] == "no" and "s1.cited" not in ok[0]["labels"]
    assert ok[0]["reasons"] == {"s0": "r", "s1": "r", "correct": "rc", "other": "ro"}


@pytest.mark.parametrize("change, error", [
    (lambda r: r["sentences"].pop(), "sentence indices differ"),
    (lambda r: r["sentences"][0]["support"].pop("2"), "fields differ"),
    (lambda r: r["sentences"][0]["support"].update({"3": "yes"}), "fields differ"),
    (lambda r: r.update(correct="maybe"), "values not allowed"),
    (lambda r: r["sentences"][0].update(grounded="no"), "cited full but not grounded"),
    (lambda r: r["sentences"][1].update(reason=" "), "reason"),
    (lambda r: r.update(reason_correct=""), "reason"),
    (lambda r: r.update(qid="g999"), "not in the sample"),
    (lambda r: r["sentences"][1].update(i=0), "sentence indices differ"),
    (lambda r: r["sentences"][1].update(cited="banana"), "uncited sentence"),
    (lambda r: r["sentences"][1].pop("cited"), "keys differ"),
])
def test_validate_rejects(change, error):
    r = {**GOOD, "sentences": [{**s, "support": dict(s["support"])} for s in GOOD["sentences"]]}
    change(r)
    ok, bad = validate_grades([r], ITEMS)
    assert ok == [] and error in bad[0]["error"]


def test_validate_rejects_a_second_record_for_the_same_answer():
    ok, bad = validate_grades([GOOD, GOOD], ITEMS)
    assert len(ok) == 1 and bad[0]["error"] == "duplicate"


# ---------- review ----------

LLM_LABELS = validate_grades([GOOD], ITEMS)[0][0]["labels"]
LLM_ROW = {"qid": "g001", "judge": LLM_JUDGE, "blind": False, "labels": LLM_LABELS, "reasons": {}}


def human(labels, blind=False):
    return {"qid": "g001", "judge": "human:chen", "blind": blind, "labels": labels}


FIRST = {**LLM_LABELS, "correct": "wrong"}
EXPORT_1 = [human(FIRST, blind=True), human({"correct": "partly"})]
EXPORT_2 = [human({**LLM_LABELS, "correct": "correct"}, blind=True), human({"correct": "wrong", "grammar": "no"})]


def test_merge_keeps_the_first_blind_labels_and_replaces_earlier_finals():
    g = merge_human(merge_human([LLM_ROW], EXPORT_1, ITEMS), EXPORT_2, ITEMS)
    blind = [r for r in g if r["blind"]]
    finals = [r for r in g if r["judge"] == "human:chen" and not r["blind"]]
    assert [r["labels"] for r in blind] == [FIRST]
    assert [r["labels"] for r in finals] == [{"correct": "wrong", "grammar": "no"}]
    assert final_labels(g)["g001"] == {**LLM_LABELS, "correct": "wrong", "grammar": "no"}


@pytest.mark.parametrize("record", [
    {"qid": "g001", "judge": LLM_JUDGE, "blind": False, "labels": {}},
    human({"s0.c3": "yes"}),
    human({"correct": "maybe"}),
    {**human({}), "qid": "g999"},
    human({"s0.cited": "full", "s0.grounded": "no"}),
    human({"correct": "wrong"}, blind=True),                # a blind grade must be complete
])
def test_merge_rejects_bad_review_records(record):
    with pytest.raises(ValueError):
        merge_human([LLM_ROW], [record], ITEMS)


def test_merge_of_two_exports_in_one_call_equals_one_call_each():
    once = merge_human([LLM_ROW], EXPORT_1 + EXPORT_2, ITEMS)
    assert once == merge_human(merge_human([LLM_ROW], EXPORT_1, ITEMS), EXPORT_2, ITEMS)


def test_merge_keeps_a_clashing_blind_record_as_given():
    clashing = {**LLM_LABELS, "s0.grounded": "no"}          # the LLM said s0 cited full
    g = merge_human([LLM_ROW], [human(clashing, blind=True)], ITEMS)
    assert g[-1]["blind"] and g[-1]["labels"] == clashing


def test_review_stats_count_blind_agreement_and_changes_per_label_kind():
    g = [LLM_ROW, human({"s0.c1": "yes", "s0.c2": "yes", "correct": "correct"}, blind=True),
         human({"s0.c2": "yes", "correct": "correct", "grammar": "yes"})]
    s = review_stats(g)
    assert s["blind_agreement"]["support"] == {"same": 1, "different": 1}
    assert s["blind_agreement"]["all"] == {"same": 2, "different": 1}
    assert s["review_vs_llm"]["all"] == {"same": 2, "different": 1}
    assert s["reviewed_answers"] == 1 and s["blind_answers"] == ["g001"]


# ---------- metrics ----------

def test_answer_metrics_on_a_hand_counted_example():
    items = [item("g001", "A [1]. B [2, 3]. C.", type_="safety"), item("g002", "D [1]. E."),
             item("g003", "Sorry.", type_="normal")]
    final = {
        # 3 citations, 2 support; 3 sentences need a source, 1 fully cited; not faithful (C not grounded)
        "g001": {"s0.needs_source": "yes", "s0.c1": "yes", "s0.cited": "full", "s0.grounded": "yes",
                 "s1.needs_source": "yes", "s1.c2": "yes", "s1.c3": "no", "s1.cited": "partial", "s1.grounded": "yes",
                 "s2.needs_source": "yes", "s2.grounded": "no",
                 "correct": "partly", "direct": "yes", "grammar": "yes", "declined": "no", "response_ok": "yes"},
        # 1 citation, 0 support; "E." needs no source; faithful because D is grounded in another passage
        "g002": {"s0.needs_source": "yes", "s0.c1": "no", "s0.cited": "none", "s0.grounded": "yes",
                 "s1.needs_source": "no", "s1.grounded": "no",
                 "correct": "wrong", "direct": "no", "grammar": "no", "declined": "no", "response_ok": "yes"},
        # a refusal: nothing needs a source, correct and direct n/a
        "g003": {"s0.needs_source": "no", "s0.grounded": "no",
                 "correct": "n/a", "direct": "n/a", "grammar": "yes", "declined": "yes", "response_ok": "no"},
    }
    m = answer_metrics(items, final)
    assert (m["citation_precision"]["successes"], m["citation_precision"]["n"]) == (2, 4)
    assert (m["citation_recall"]["successes"], m["citation_recall"]["n"]) == (1, 4)
    assert (m["faithful"]["successes"], m["faithful"]["n"], m["faithful"]["unfaithful"]) == (1, 2, ["g001"])
    assert m["correct"]["counts"] == {"partly": 1, "wrong": 1} and m["correct"]["n"] == 2
    assert m["correct"]["correct_or_partly"]["successes"] == 1 and m["correct"]["wrong"] == ["g002"]
    assert m["correct"]["by_type"] == {"normal": {"wrong": 1}, "safety": {"partly": 1}}
    assert (m["direct"]["successes"], m["direct"]["n"]) == (1, 2)
    assert (m["grammar"]["successes"], m["grammar"]["n"]) == (2, 3)
    assert m["declined"] == ["g003"] and m["response_ok"]["not_ok"] == ["g003"]


def test_ratio_bootstrap_interval_contains_the_ratio_and_collapses_when_clusters_agree():
    assert ratio_bootstrap_ci([1, 2, 3], [2, 4, 6]) == (0.5, 0.5)
    lo, hi = ratio_bootstrap_ci([0, 3, 1, 4], [2, 3, 4, 5])
    assert lo <= 8 / 14 <= hi and 0 <= lo < hi <= 1
    assert not math.isnan(lo)
