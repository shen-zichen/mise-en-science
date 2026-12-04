"""Tests for ingest/clean_sa.py and the Seasoned Advice chunks. The fixture holds rows of Posts.xml."""
from collections import Counter
from html import escape
from pathlib import Path

from chunking import HARD_CAP, build_chunks, count_tokens
from clean_sa import load_seasoned_advice, pick_answers, sa_groups

FIXTURE = Path(__file__).parent / "fixtures" / "sa_posts.xml"
GROUPS = {g["doc_id"]: g for g in sa_groups(*load_seasoned_advice(FIXTURE))}


def groups_for(answer_body, title="Brine?", question_body="How long to brine a chicken?"):
    questions = {"1": {"title": title, "body": question_body, "tags": ["brining"], "accepted_id": None,
                       "license": "CC BY-SA 4.0"}}
    answers = {"1": [{"id": "2", "body": answer_body, "score": 1, "license": "CC BY-SA 3.0"}]}
    return sa_groups(questions, answers)


def test_one_group_per_picked_answer():
    assert set(GROUPS) == {"2975", "3392", "46258", "67478"}


def test_single_br_is_a_line_break_not_a_semicolon():  # answer 2975
    text = "\n\n".join(GROUPS["2975"]["paragraphs"])
    assert "around\nthe paneer" in text and "around; the paneer" not in text


def test_headings_are_plain_paragraphs_and_repeats_are_kept():  # answer 67478
    ps = GROUPS["67478"]["paragraphs"]
    times = "Soaked: 1 1/2 - 2 hours\nUnsoaked: 2 1/4 - 2 1/2 hours"
    assert ps[ps.index("Black Beans") + 1] == times and ps[ps.index("Chickpeas") + 1] == times


def test_nested_list_keeps_the_lead_in_text():  # answer 3392
    ps = GROUPS["3392"]["paragraphs"]
    i = ps.index("Fill up your glasses half way and put them in the refrigerator to start solidifying")
    assert ps[i + 1] == "Added bonus: Tilt the glasses in the fridge"


def test_loose_text_at_the_root_is_kept():  # answer 46258
    assert any(p.startswith("As for Indian curd, also called dahi") for p in GROUPS["46258"]["paragraphs"])


def test_prefix_and_fields():
    g = GROUPS["2975"]
    assert g["prefix"].startswith("How do you make paneer?\n\nQ: I've seen the ingredient list of a brand of paneer")
    assert g["prefix"].endswith("\n\nA:") and len(g["prefix"].split("\n\nQ: ")[1].split()) == 61  # 60 words + "A:"
    c = build_chunks([g], Counter())[0]
    assert c["text"] == g["prefix"] + " " + "\n\n".join(g["paragraphs"])
    assert {k: v for k, v in c.items() if k != "text"} == {
        "id": "sa_2975_c0", "source_url": "https://cooking.stackexchange.com/a/2975", "title": "How do you make paneer?",
        "section": "answer", "source_type": "community", "pillar": "general", "license": "CC BY-SA 2.5"}


def test_title_and_excerpt_are_normalized_but_the_title_field_is_not():
    g = groups_for("<p>Yes.</p>", title="Brine at 4℃?", question_body="Is “cold” enough?")
    assert g[0]["prefix"] == 'Brine at 4°C?\n\nQ: Is "cold" enough?\n\nA:' and g[0]["meta"]["title"] == "Brine at 4℃?"


def question_body(tmp_path, html):
    posts = tmp_path / "Posts.xml"
    posts.write_text(f'<posts><row Id="1" PostTypeId="1" Title="Q?" Body="{escape(html)}" Tags="&lt;glass&gt;" />'
                     f'</posts>', encoding="utf-8")
    return load_seasoned_advice(posts)[0]["1"]["body"]


def test_question_text_has_no_space_left_by_inline_tags(tmp_path):  # answer 103726's question
    html = "<p>Made from <em>tempered</em> glass, not <a href='x'>Pyrex</a>.</p><p>Why (<code>boro</code>)?</p>"
    assert question_body(tmp_path, html) == "Made from tempered glass, not Pyrex. Why (boro)?"


def test_question_table_cells_are_joined_like_answer_rows(tmp_path):
    html = "<p>Times:</p><table><tr><th>Food</th><th>Time</th></tr><tr><td>Rice</td><td>20 min</td></tr></table>"
    assert question_body(tmp_path, html) == "Times: Food: Rice; Time: 20 min"


def test_license_is_the_answers_and_pillar_comes_from_the_question_tags():
    meta = groups_for("<p>Yes.</p>")[0]["meta"]
    assert meta["license"] == "CC BY-SA 3.0" and meta["pillar"] == "salt"


def test_top_two_by_score_plus_the_accepted_answer():
    answers = [{"id": i, "score": s} for i, s in [("2", 10), ("3", 9), ("4", 0), ("5", 8)]]
    assert [a["id"] for a in pick_answers({"accepted_id": "4"}, answers)] == ["2", "3", "4"]
    assert [a["id"] for a in pick_answers({"accepted_id": "6"}, answers + [{"id": "6", "score": -1}])] == ["2", "3"]
    assert pick_answers({"accepted_id": None}, [{"id": "2", "score": 0}]) == []


def test_every_chunk_starts_with_the_answer_marker_and_keeps_its_own_text():
    paragraphs = [f"The {' '.join([w] * 150)} end." for w in ("salt", "sugar", "water", "flour")]
    groups = groups_for("".join(f"<p>{p}</p>" for p in paragraphs), question_body=" ".join(["thermometers"] * 80))
    stats = Counter()
    chunks = build_chunks(groups, stats)
    prefix = groups[0]["prefix"] + " "
    assert len(chunks) > 1 and stats["groups with budget cut by prefix"] == 1  # the long prefix lowers the budget
    assert all(c["text"].startswith(prefix) and count_tokens(c["text"]) <= HARD_CAP for c in chunks)
    assert "\n\n".join(c["text"][len(prefix):] for c in chunks) == "\n\n".join(paragraphs)  # nothing lost or repeated


def test_table_rows_stay_in_place_one_paragraph_each():
    table = "<table><tr><th>Bean</th><th>Time</th></tr><tr><td>Black</td><td>2 h</td></tr><tr><td>Pinto</td><td>3 h</td></tr></table>"
    assert groups_for(f"<p>Intro.</p>{table}<p>Outro.</p>")[0]["paragraphs"] == [
        "Intro.", ("Bean: Black", "Time: 2 h"), ("Bean: Pinto", "Time: 3 h"), "Outro."]


def test_links_are_kept_and_empty_answers_give_no_group():
    assert groups_for('<p><a href="https://example.com">See this guide</a></p><p>Text.</p>')[0]["paragraphs"] == [
        "See this guide", "Text."]
    assert groups_for("<p> </p><h2></h2>") == []
