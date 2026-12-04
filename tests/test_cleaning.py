"""Tests for ingest/cleaning.py: normalize_text, html_blocks and linearize_table."""
import lxml.html
import pytest

from cleaning import LINE, html_blocks, linearize_table, normalize_text


@pytest.mark.parametrize("raw, clean", [
    ("Cook to 74\N{DEGREE CELSIUS}.", "Cook to 74\N{DEGREE SIGN}C."),
    ("350\N{DEGREE FAHRENHEIT}", "350\N{DEGREE SIGN}F"),
    ("63\N{MASCULINE ORDINAL INDICATOR}C", "63\N{DEGREE SIGN}C"),
    ("160oF", "160\N{DEGREE SIGN}F"),
    ("65oC", "65\N{DEGREE SIGN}C"),
    ("150oF/65oC", "150\N{DEGREE SIGN}F/65\N{DEGREE SIGN}C"),
    ("bake at 180 oC.", "bake at 180 \N{DEGREE SIGN}C."),
    ("\N{MINUS SIGN}18 C", "-18 C"),
    ("a\N{NO-BREAK SPACE}b\N{THIN SPACE}c\N{NARROW NO-BREAK SPACE}d", "a b c d"),
    ("5 \N{MICRO SIGN}m", "5 \N{GREEK SMALL LETTER MU}m"),
    ("it\N{RIGHT SINGLE QUOTATION MARK}s \N{LEFT DOUBLE QUOTATION MARK}done\N{RIGHT DOUBLE QUOTATION MARK}",
     "it's \"done\""),
    ("cm\N{SUPERSCRIPT TWO}", "cm^2"),
    ("10\N{SUPERSCRIPT MINUS}\N{SUPERSCRIPT THREE} M", "10^-3 M"),
    ("\N{VULGAR FRACTION ONE HALF} cup", "1/2 cup"),
    ("1\N{VULGAR FRACTION ONE HALF} cups", "1 1/2 cups"),
    ("1 \N{VULGAR FRACTION ONE QUARTER} inch", "1 1/4 inch"),
    ("x\N{ZERO WIDTH SPACE}y\N{SOFT HYPHEN}z\N{INVISIBLE TIMES}w", "xyzw"),
    ("  a \n\t b  ", "a b"),
])
def test_normalize_text_changes(raw, clean):
    assert normalize_text(raw) == clean


@pytest.mark.parametrize("text", [
    "350F", "350 degrees F", "180 \N{DEGREE SIGN}C", "40 degrees", "60\N{EN DASH}70 \N{DEGREE SIGN}C",
    "5 \N{PLUS-MINUS SIGN} 0.2", "3 \N{MULTIPLICATION SIGN} 4", "10 of them", "2 oFF",
    "1\N{MASCULINE ORDINAL INDICATOR} step", "\N{LATIN SMALL LIGATURE FI}ne",  # NFKC would change the last one
])
def test_normalize_text_keeps(text):
    assert normalize_text(text) == text


def test_line_marker_becomes_newline_and_survives_whitespace_collapsing():
    assert normalize_text(f"  first  line {LINE}  second\tline {LINE}{LINE}") == "first line\nsecond line"


def texts(items):
    return [v for _, v in items]


def test_leaf_blocks_in_document_order():
    html = "<p>One.</p><ul><li>Two</li></ul><table><tr><th>A</th></tr><tr><td>x</td></tr></table><dl><dd>Three</dd></dl>"
    assert html_blocks(html, False) == [("p", "One."), ("p", "Two"), ("row", ("A: x",)), ("p", "Three")]


def test_inline_tags_join_without_space_and_entities_decode():
    assert texts(html_blocks("<p>Heat to 180<sup>o</sup>C, salt &amp; pepper.</p>", False)) == [
        "Heat to 180\N{DEGREE SIGN}C, salt & pepper."]


def test_block_holding_blocks_keeps_its_own_text_in_order():
    html = ("<ul><li>Check the temperature in three places: <ul><li>the thigh</li><li>the wing</li></ul>"
            " then let it rest.</li></ul>")
    assert texts(html_blocks(html, False)) == [
        "Check the temperature in three places:", "the thigh", "the wing", "then let it rest."]


def test_root_text_is_kept_only_when_the_root_owns_it():
    html = "ETA: I had read it wrong.<p>Brine first.</p>More loose text"
    assert texts(html_blocks(html, True)) == ["ETA: I had read it wrong.", "Brine first.", "More loose text"]
    assert texts(html_blocks(html, False)) == ["Brine first."]


def test_loose_text_belongs_to_the_nearest_block_or_to_an_owning_root():
    assert texts(html_blocks("<div>Print or Download as PDF<p>Body.</p></div>", False)) == ["Body."]
    assert texts(html_blocks("<div>Print<p>Body.</p></div>", True)) == ["Print", "Body."]
    assert texts(html_blocks("<blockquote><div>before<p>inside</p>after</div></blockquote>", False)) == [
        "before", "inside", "after"]


def test_pre_dt_and_dd_are_blocks():
    assert html_blocks("<pre>Keep  this</pre><dl><dt>Term</dt><dd>Meaning</dd></dl>", False) == [
        ("p", "Keep this"), ("p", "Term"), ("p", "Meaning")]


def test_single_br_is_a_line_break():
    assert html_blocks("<p>Cooking<br>Raw meat should be cooked.</p><p>a<br class='x'/>b</p>", False) == [
        ("p", "Cooking\nRaw meat should be cooked."), ("p", "a\nb")]


def test_two_or_more_br_split_paragraphs():
    html = "<p>Term one: a.<br><br>Term two: b.<br/> <BR />Term three.</p>"
    assert texts(html_blocks(html, False)) == ["Term one: a.", "Term two: b.", "Term three."]


def test_br_in_a_table_cell_is_a_space():
    html = ("<table><tr><th>Food</th><th>Note</th></tr>"
            "<tr><td>Eggs</td><td>or less within an<br>additional 4 hours</td></tr></table>")
    assert html_blocks(html, False) == [("row", ("Food: Eggs", "Note: or less within an additional 4 hours"))]


def test_headings_keep_their_level_and_split_blocks():
    html = "<div><p>Intro.</p><h2>Should bacon be rinsed?</h2><p>No.</p><h3>Storage<br>tips</h3></div>"
    assert html_blocks(html, False) == [
        ("p", "Intro."), ("h2", "Should bacon be rinsed?"), ("p", "No."), ("h3", "Storage\ntips")]


def test_empty_headings_are_kept_for_the_caller():  # a broken heading still starts a new section
    assert html_blocks("<h4><a name='1'> </a></h4><p>Be sure there are clean utensils.</p>", False) == [
        ("h4", ""), ("p", "Be sure there are clean utensils.")]


def test_link_only_paragraphs_are_marked():
    html = ('<p><a href="#top">Top of Page</a></p><p><a>Print</a> | <a>Share (PDF)</a></p>'
            "<p>See <a>this chart</a> for times.</p><a><p>Related article</p></a>")
    assert [k for k, _ in html_blocks(html, False)] == ["links", "links", "p", "links"]
    assert html_blocks("<p><a>Top</a><br><br>Cook safely.</p>", False) == [("links", "Top"), ("p", "Cook safely.")]


def test_scripts_styles_and_comments_are_dropped():
    assert texts(html_blocks("<p>a<!-- note -->b</p><script>var x;</script><style>p {}</style>", False)) == ["ab"]


def rows(html):
    return linearize_table(lxml.html.fragment_fromstring(html), lambda c: " ".join(c.text_content().split()))


def test_header_names_and_empty_cells_skipped():
    html = ("<table><thead><tr><th>Food</th><th>Temp</th><th>Rest</th></tr></thead>"
            "<tbody><tr><td>Beef</td><td>145 F</td><td></td></tr></tbody></table>")
    assert rows(html) == [("Food: Beef", "Temp: 145 F")]


def test_first_row_is_the_header_without_thead():
    assert rows("<table><tr><td>Food</td><td>Temp</td></tr><tr><td>Pork</td><td>145</td></tr></table>") == [
        ("Food: Pork", "Temp: 145")]


def test_leading_th_rows_are_all_header_rows_without_thead():  # as in fsis_food-thermometers and PMC4942543
    html = ("<table><tr><th colspan='2'>Food Thermometers</th></tr><tr><th>Types</th><th>Speed</th></tr>"
            "<tr><td>Oven cord</td><td>10 seconds</td></tr></table>")
    assert rows(html) == [("Food Thermometers / Types: Oven cord", "Food Thermometers / Speed: 10 seconds")]


def test_adjacent_columns_with_one_name_become_one_cell():  # PMC10024902 Table 1
    html = ("<table><tr><th colspan='3'>TBARS</th><th>Before</th></tr>"
            "<tr><td>AS</td><td>CP</td><td>0.5%</td><td>12.91</td></tr>"
            "<tr><td>AS</td><td colspan='2'>Control</td><td>11.73</td></tr></table>")
    assert rows(html) == [("TBARS: AS, CP, 0.5%", "Before: 12.91"), ("TBARS: AS, Control", "Before: 11.73")]


def test_equal_values_of_separate_cells_are_all_kept():  # PMC12073552 Table 3
    html = ("<table><tr><th>Trait</th><th colspan='4'>Asado Grill</th></tr>"
            "<tr><td>Replicates</td><td>3</td><td>3</td><td>3</td><td>3</td></tr></table>")
    assert rows(html) == [("Trait: Replicates", "Asado Grill: 3, 3, 3, 3")]


def test_cells_carried_down_by_rowspan_keep_their_own_source():
    html = ("<table><tr><th colspan='2'>A</th><th>B</th></tr>"
            "<tr><td rowspan='2'>x</td><td rowspan='2'>y</td><td>1</td></tr><tr><td>2</td></tr></table>")
    assert rows(html) == [("A: x, y", "B: 1"), ("A: x, y", "B: 2")]


def test_merged_cell_keeps_the_row_label_and_unnamed_columns_stay_apart():  # with row-label columns
    html = ("<table><tr><th></th><th colspan='2'>Day 1</th><th></th><th></th></tr>"
            "<tr><td>pH</td><td>5.6</td><td>5.7</td><td>raw</td><td>cut</td></tr></table>")
    assert rows(html) == [("pH, Day 1: 5.6, 5.7", "raw", "cut")]


def test_rowspan_repeats_the_value_down():
    html = ("<table><tr><th>Category</th><th>Food</th><th>Temp</th></tr>"
            "<tr><td rowspan='2'>Ground meat and sausage</td><td>Beef, veal and lamb</td><td>160</td></tr>"
            "<tr><td>Pork</td><td>160</td></tr></table>")
    assert rows(html) == [
        ("Category: Ground meat and sausage", "Food: Beef, veal and lamb", "Temp: 160"),
        ("Category: Ground meat and sausage", "Food: Pork", "Temp: 160")]


def test_multi_row_header_joins_levels_without_adjacent_duplicates():
    html = ("<table><thead><tr><th rowspan='2'>Food</th><th colspan='2'>Cooking method</th></tr>"
            "<tr><th>Oven</th><th>Grill</th></tr></thead>"
            "<tbody><tr><td>Chicken</td><td>40 min</td><td>25 min</td></tr></tbody></table>")
    assert rows(html) == [("Food: Chicken", "Cooking method / Oven: 40 min", "Cooking method / Grill: 25 min")]


def test_group_rows_prefix_the_rows_below_them():
    html = ("<table><tr><th>Sample</th><th>pH</th></tr>"
            "<tr><td colspan='2'>3 d of storage</td></tr><tr><td>Control</td><td>5.6</td></tr>"
            "<tr><td colspan='2'>7 d of storage</td></tr><tr><td>Control</td><td>5.4</td></tr></table>")
    assert rows(html) == [("Group: 3 d of storage", "Sample: Control", "pH: 5.6"),
                          ("Group: 7 d of storage", "Sample: Control", "pH: 5.4")]


def test_single_cell_row_under_a_rowspan_is_not_a_group_row():
    html = ("<table><tr><th>Food</th><th>Temp</th></tr>"
            "<tr><td rowspan='2'>Beef</td><td>145</td></tr><tr><td>160</td></tr></table>")
    assert rows(html) == [("Food: Beef", "Temp: 145"), ("Food: Beef", "Temp: 160")]


def test_group_row_with_no_row_below_it_keeps_its_text():
    html = ("<table><tr><th>Sample</th><th>Lead</th></tr>"
            "<tr><td colspan='2'>Meat</td></tr><tr><td colspan='2'>Beef</td></tr><tr><td>A</td><td>ND</td></tr>"
            "<tr><td colspan='2'>ND means no detection.</td></tr></table>")
    assert rows(html) == [("Meat",), ("Group: Beef", "Sample: A", "Lead: ND"), ("ND means no detection.",)]


def test_unnamed_leading_column_labels_every_cell():  # PMC10027849 Table 1
    html = ("<table><thead><tr><th rowspan='2'></th><th colspan='2'>0</th><th colspan='2'>Xylanase</th></tr>"
            "<tr><th>Regular</th><th>Oat bran</th><th>Regular</th><th>Oat bran</th></tr></thead>"
            "<tbody><tr><td>WA %</td><td>63.86</td><td>67.76</td><td>65.20</td><td>67.63</td></tr></tbody></table>")
    assert rows(html) == [("WA %, 0 / Regular: 63.86", "WA %, 0 / Oat bran: 67.76",
                           "WA %, Xylanase / Regular: 65.20", "WA %, Xylanase / Oat bran: 67.63")]


def test_several_label_columns_join_without_adjacent_duplicates():  # PMC10024902 style
    html = ("<table><tr><th></th><th></th><th></th><th>Flavour</th></tr>"
            "<tr><td colspan='2'>Control</td><td>0%</td><td>3.57</td></tr></table>")
    assert rows(html) == [("Control, 0%, Flavour: 3.57",)]


def test_unnamed_column_that_is_not_leading_gives_the_value_only():
    html = "<table><tr><th>Sample</th><th></th><th>pH</th></tr><tr><td>A</td><td>raw</td><td>5.6</td></tr></table>"
    assert rows(html) == [("Sample: A", "raw", "pH: 5.6")]


def test_row_with_only_a_label_keeps_the_label():
    assert rows("<table><tr><th></th><th>pH</th></tr><tr><td>Brined</td><td></td></tr></table>") == [("Brined",)]


def test_single_row_table_has_no_header():
    assert rows("<table><tr><td>Value of the Data: the data set covers 12 breads.</td></tr></table>") == [
        ("Value of the Data: the data set covers 12 breads.",)]
    assert rows("<table><thead><tr><th>A</th><th>B</th></tr></thead></table>") == [("A", "B")]


def test_rowspan_past_the_end_of_a_short_row_keeps_columns_aligned():
    html = ("<table><tr><th>A</th><th>B</th><th>C</th></tr>"
            "<tr><td>a1</td><td>b1</td><td rowspan='2'>c</td></tr><tr><td>a2</td></tr>"
            "<tr><td>a3</td><td>b3</td><td>c3</td></tr></table>")
    assert rows(html) == [("A: a1", "B: b1", "C: c"), ("A: a2", "C: c"), ("A: a3", "B: b3", "C: c3")]
