"""Tests for ingest/clean_official.py. Fixtures are trimmed copies of saved pages."""
from pathlib import Path

from clean_official import page_groups, read_manifest

FIXTURES = Path(__file__).parent / "fixtures" / "official"
ROWS = {r["filename"].removesuffix(".html"): r for r in read_manifest()}


def saved(stem):
    return page_groups(ROWS[stem], (FIXTURES / f"{stem}.html").read_text(encoding="utf-8"))


def section(stem, name):
    return next(g for g in saved(stem) if g["section"] == name)


def flat(groups):
    return [p if isinstance(p, str) else "; ".join(p) for g in groups for p in g["paragraphs"]]


def page(stem, html):
    row = {"filename": f"{stem}.html", "title": "Manifest Title", "url": f"https://example.gov/{stem}",
           "pillar": "protein"}
    return [(g["index"], g["section"], g["paragraphs"]) for g in page_groups(row, html)]


def fda(body):
    return f'<main><nav>Section nav</nav><article id="main-content"><h1>Eggs</h1><div role="main">{body}</div></article></main>'


def test_fsis_content_runs_from_the_main_column_to_featured_factsheets():
    html = ('<html><body><nav>Ask USDA</nav><main><div class="l-sidebar"><p>Menu link</p></div>'
            '<div class="l-sidebar__main"><h1>Bacon</h1><p>Body.</p>'
            '<section><h3>Featured Factsheets &amp; Resources</h3><p>Card.</p></section></div></main>'
            '<footer><p>Contact Us</p></footer></body></html>')
    assert page("fsis_x", html) == [(0, "Bacon", ["Body."])]


def test_foodsafety_gov_content_is_main_after_the_h1_without_loose_text():
    html = ('<html><body><header><p>Menu</p></header><main><p>Print</p><p>Share</p><h1>Temps</h1>Loose text'
            '<p>Body.</p></main><footer><p>Contact Us</p></footer></body></html>')
    assert page("foodsafetygov_x", html) == [(0, "Temps", ["Body."])]


def test_fda_content_is_the_h1_and_the_main_column():
    html = ('<html><body><main><nav><p>Section nav</p></nav><article id="main-content"><header><h1>Eggs</h1></header>'
            '<div class="tags"><p>Topic tag</p></div><div role="main"><p>Body.</p></div>'
            '<p>Content current as of 2024</p></article></main></body></html>')
    assert page("fda_x", html) == [(0, "Eggs", ["Body."])]


def test_prefix_is_the_manifest_title_and_the_heading():
    groups = page_groups({"filename": "foodsafetygov_x.html", "title": "Manifest Title", "url": "u", "pillar": "p"},
                         "<main><h1>Page H1</h1><p>Intro.</p><h3>Question?</h3><p>Answer.</p></main>")
    assert [(g["section"], g["prefix"]) for g in groups] == [("Page H1", "Manifest Title"),
                                                             ("Question?", "Manifest Title\nQuestion?")]


def test_prefix_parts_are_normalized():
    groups = page_groups({"filename": "foodsafetygov_x.html", "title": "Heat to 74℃", "url": "u", "pillar": "p"},
                         "<main><h1>Heat</h1><p>Intro.</p><h3>Hold at 60℃?</h3><p>Yes.</p></main>")
    assert [g["prefix"] for g in groups] == ["Heat to 74°C", "Heat to 74°C\nHold at 60°C?"]


def test_heading_inside_a_block_starts_a_new_group():
    html = "<main><h1>Page</h1><ul><li>Lead in.<h2>Question?</h2>Answer.</li></ul></main>"
    assert page("foodsafetygov_x", html) == [(0, "Page", ["Lead in."]), (1, "Question?", ["Answer."])]


def test_dropped_section_runs_to_the_next_heading_at_its_level_and_keeps_its_numbers():
    html = fda("<p>Intro.</p><h2>About Foodborne Illness</h2><p>Boilerplate.</p><h3>Know the Symptoms</h3><p>More.</p>"
               "<h2>Buying</h2><h3>Fresh</h3><p>Pick cold ones.</p><h2>WATCH a video</h2><p>Video.</p>")
    assert page("fda_x", html) == [(0, "Eggs", ["Intro."]), (4, "Fresh", ["Pick cold ones."])]


def test_fda_boilerplate_is_kept_on_other_sites():
    html = "<main><h1>Page</h1><h2>About Foodborne Illness</h2><p>Body.</p></main>"
    assert page("foodsafetygov_x", html) == [(1, "About Foodborne Illness", ["Body."])]


def test_link_only_paragraphs_and_duplicates_are_dropped():
    html = fda('<p>Cook it.</p><p><a href="#top">Top of Page</a></p><p>Cook it.</p><p>Chill it.</p>')
    assert page("fda_x", html) == [(0, "Eggs", ["Cook it.", "Chill it."])]


def test_temperature_chart_rows_keep_their_food():
    rows = [p for p in section("foodsafetygov_safe-minimum-internal-temperatures",
                               "Safe Minimum Internal Temperature Chart for Cooking")["paragraphs"]
            if "Type: Ground meat and sausage" in p]
    assert [r[0] for r in rows] == ["Food: Beef, bison, veal, goat, and lamb", "Food: Pork"]


def test_text_before_the_h1_is_dropped():
    assert not {"Print", "Share"} & set(flat(saved("foodsafetygov_safe-minimum-internal-temperatures")))


def test_bacon_page_has_no_top_of_page_and_a_glossary_split_into_entries():
    assert not any("Top of Page" in p for p in flat(saved("fsis_bacon")))
    glossary = section("fsis_bacon", "Glossary of Bacon Terms")["paragraphs"]
    assert len(glossary) > 20 and glossary[-1] == 'Turkey Bacon: (see "Poultry Bacon")'


def test_fda_egg_page_drops_the_foodborne_illness_section():
    groups = saved("fda_egg-safety")
    assert not any("Know the Symptoms" in t for t in flat(groups) + [g["section"] for g in groups])


def test_lead_in_sentence_stays_in_its_group_before_its_items():
    poultry = section("fsis_food-thermometers", "Poultry")["paragraphs"]
    assert poultry[0].startswith("When cooking whole poultry, check the internal temperature in three places")
    serving = section("fda_seafood", "Serving")["paragraphs"]
    i = serving.index("For party planning, keep hot seafood hot and cold seafood cold:")
    assert serving[i + 1] == "Keep cold chilled seafood refrigerated until time to serve."


def test_duplicate_chart_section_is_dropped_but_keeps_its_number():
    groups = saved("fsis_food-thermometers")
    assert "Safe Minimum Internal Temperature Chart" not in [g["section"] for g in groups]
    assert [(g["index"], g["section"]) for g in groups if g["index"] in (13, 14, 15)] == [
        (13, "Fish"), (15, "Food Thermometer Care")]


def test_fda_duplicate_chart_and_report_a_problem_are_dropped():
    assert [g["section"] for g in saved("fda_safe-food-handling")] == [
        "Safe Food Handling", "CLEAN", "SEPARATE", "COOK", "CHILL"]


def test_single_br_is_a_line_break():
    assert any(p.endswith("or less within an\nadditional 4 hours.") and ";" not in p
               for p in section("fda_raw-shell-egg-menu-items", "Cooling")["paragraphs"])
    assert any(p.startswith("Cooking\nRaw meat and poultry") for p in flat(saved("fsis_danger-zone")))


def test_duplicate_paragraph_in_a_group_is_kept_once():
    serving = section("fda_seafood", "Serving")["paragraphs"]
    assert sum(p.startswith("Follow these serving guidelines once your seafood is cooked") for p in serving) == 1


def test_broken_grilling_heading_is_repaired():
    g = section("fsis_grilling-food-safely", "Keep Everything Clean")
    assert (g["index"], g["prefix"]) == (1, "Grilling Food Safely\nKeep Everything Clean")
    assert g["paragraphs"][0] == "Be sure there are plenty of clean utensils and platters."
