"""Tests for ingest/clean_pmc.py: Europe PMC sections, paragraphs, figures, tables and citations."""
from collections import Counter
from pathlib import Path

import pytest
from lxml import etree

from chunking import build_chunks, count_tokens
from clean_pmc import paper_groups, read_manifest, section_label

FIXTURES = Path(__file__).parent / "fixtures" / "pmc"
ROW = {"pmcid": "PMC1", "title": "A ℃ test paper", "source_url": "https://europepmc.org/article/PMC/PMC1",
       "pillar": "salt", "license": "cc by"}
TITLE = "A °C test paper"


def article(body="", front="", back=""):
    return etree.fromstring(f"<article><front><article-meta><title-group><article-title>x</article-title>"
                            f"</title-group>{front}</article-meta></front><body>{body}</body>{back}</article>")


def run(body="", front="", back=""):
    log = Counter()
    return paper_groups(ROW, article(body, front, back), count_tokens, log), log


def prose(body, **kw):
    """Paragraphs of all prose groups, in order."""
    groups, _ = run(body, **kw)
    return [p for g in groups if g["kind"] == "prose" for p in g["paragraphs"]]


def sec(title, inner, label=""):
    return f"<sec>{f'<label>{label}</label>' if label else ''}<title>{title}</title>{inner}</sec>"


def results(inner):
    return prose(sec("Results", inner))


def test_superscripts_and_subscripts():
    assert results("<p>Counts of 10<sup>6</sup> CFU at 1650 cm<sup>−1</sup> and CO<sub>2</sub> rose"
                   "<sup><xref ref-type='bibr' rid='b1'>12</xref></sup>.</p>") == \
        ["Counts of 10^6 CFU at 1650 cm^-1 and CO2 rose."]
    # PMC10992153 writes "0.003<sup> cd</sup>"
    assert results("<p>It was 0.108 ± 0.003<sup> cd</sup> and 2<sup> </sup> g.</p>") == ["It was 0.108 ± 0.003^cd and 2 g."]


def test_private_characters_are_glyph_images_without_text():  # an Elsevier glyph is an SVG picture
    assert results("<p>Peaks are mainly C<private-char name='E00C' description='bond, double bond'><glyph-data>"
                   "<![CDATA[<svg xmlns='http://www.w3.org/2000/svg'><metadata>potrace</metadata></svg>]]>"
                   "</glyph-data></private-char>O stretching.</p>") == ["Peaks are mainly C O stretching."]


B = "<xref ref-type='bibr' rid='b1'>{}</xref>"


@pytest.mark.parametrize("xml, text", [
    (f"Fat was firm [{B.format(12)}].", "Fat was firm."),
    (f"Fat ({B.format('Wood et al., 2004')}; {B.format('Kim, 2010')}) was firm.", "Fat was firm."),
    (f"Nitrite (NPS; {B.format('Lee and Kim, 2020')}) was low.", "Nitrite (NPS) was low."),
    (f"in polymers.{B.format(38)},{B.format(39)} Next, salt", "in polymers. Next, salt"),
    (f"after death.{B.format('4 5')} Next", "after death. Next"),  # PMC6756323
    (f"by ultrasound {B.format('[29]')}, {B.format('[31]')}, {B.format('[46]')}.", "by ultrasound."),  # PMC11141282
    (f"According to Toldra, [{B.format(12)}], the quality", "According to Toldra, the quality"),
    (f"Salt [{B.format(1)}], [{B.format(2)}] and fat", "Salt and fat"),
    (f"decay (Yusuf, {B.format(2015)}); (De Moura, {B.format(2015)}). Next", "decay. Next"),  # PMC6145253
    (f"As proposed by Wiggins {B.format(2001)}, the rule", "As proposed by Wiggins 2001, the rule"),
    (f"Regulation (EU) No {B.format(2024)}/1141 applies", "Regulation (EU) No 2024/1141 applies"),  # PMC12969278
    (f"waxes, shellac, etc., [{B.format(5)}]. Next", "waxes, shellac, etc. Next"),
    (f"beef meat ({B.format('Chae et al., 2002c')}; {B.format('Kim et al., 2015')};). With", "beef meat. With"),
    (f"{B.format('Alfaia et al. (2010')};) and Larsen", "Alfaia et al. (2010;) and Larsen"),  # PMC9720334, as written
    (f"{B.format('Locker and Daines (1974)')} reported it.", "Locker and Daines (1974) reported it."),
    (f"Wang et al. ({B.format(2022)}) found it.", "Wang et al. (2022) found it."),
    (f"Texture changed (Gul et al., {B.format(2016)}; Shi et al., {B.format(2019)}).", "Texture changed."),
    ("Braising (Cheng and Sun <xref ref-type='ref' rid='r1'>1992</xref>) helps.", "Braising helps."),
    (f"Rules apply {B.format('(European Commission, 2021)')}.", "Rules apply."),
    (f"Soy sauce (e.g., aged [{B.format(3)}]) was used.", "Soy sauce (e.g., aged) was used."),
    (f"Salt (Table 1 (b); {B.format('Wood, 2004')}) rose.", "Salt (Table 1 (b)) rose."),
    ("See Figure 2 (<xref ref-type='table' rid='t1'>Table 3</xref>) and <xref ref-type='sec' rid='s2'>"
     "Section 2</xref>.", "See Figure 2 (Table 3) and Section 2."),
    ("The mean was 5.2<xref ref-type='table-fn' rid='tf1'>a</xref> g.", "The mean was 5.2 g."),
])
def test_citations_go_and_internal_references_stay(xml, text):
    assert results(f"<p>{xml}</p>") == [text]


def test_formulas_sequences_and_block_spacing():
    dna = "ACGT" * 8
    assert results(f"<p>Loss (<inline-formula><mml:math xmlns:mml='m'><mml:mi>x</mml:mi></mml:math>"
                   f"</inline-formula>) was low.</p><disp-formula><label>(1)</label>y = x</disp-formula>"
                   f"<p>By oxidation.<disp-formula>a</disp-formula><disp-formula>b</disp-formula>where a is</p>"
                   f"<p>Read {dna} and {dna[:29]}.</p><p>consumers.</p><p>Cooking</p>") == \
        ["Loss ([formula]) was low.", "[formula]", "By oxidation. [formula] [formula] where a is",
         f"Read [sequence omitted] and {dna[:29]}.", "consumers.", "Cooking"]


def test_top_level_sections_are_kept_or_dropped_and_keep_their_numbers():
    groups, log = run("<p>Lead text.</p>"
                      + sec("Introduction", "<p>a</p>", label="1.")
                      + sec("Material and methods", "<p>b</p>", label="2")
                      + sec("Detection methods of HAAs", "<p>c</p>")
                      + sec("Appendix A. Gene Sequencing Results", "<p>d</p>")
                      + "<sec sec-type='fn-group'><title>Notes</title><p>e</p></sec>"
                      + "<sec><p>Handling Editor: Dr. X</p></sec>"
                      + sec("Data Availability", "<p>f</p>")
                      + sec("Future Perspectives", "<p>g</p>"))
    assert [(g["index"], g["section"], g["prefix"], g["paragraphs"]) for g in groups] == [
        (1, "body", TITLE, ["Lead text."]),
        (2, "introduction", f"{TITLE}\n1. Introduction", ["a"]),
        (4, "body", f"{TITLE}\nDetection methods of HAAs", ["c"]),
        (9, "body", f"{TITLE}\nFuture Perspectives", ["g"])]
    assert log == Counter({("dropped", "Material and methods"): 1, ("dropped", "Appendix A. Gene Sequencing Results"): 1,
                           ("dropped", "Notes"): 1, ("dropped", "(no title)"): 1, ("dropped", "Data Availability"): 1,
                           ("kept without keyword", "Detection methods of HAAs"): 1,
                           ("kept without keyword", "Future Perspectives"): 1})


@pytest.mark.parametrize("title, kept", [
    ("Materials and Methods", False), ("2. Material and Methods", False), ("METHODOLOGY", False),
    ("Experimental Section", False), ("III. Methods", False),
    # other forms of a Methods heading
    ("2 Methods and Materials", False), ("Materials &amp; Methods", False), ("2. Materials and methods:", False),
    ("Materials and Methodology", False), ("Methods and analysis", False), ("SUBJECTS AND METHODS", False),
    ("2. Experimental design, materials, and methods", False), ("Study design, materials and methods", False),
    ("Experimental procedures", False), ("4. Experimental Procedure", False), ("Experimentals", False),
    ("2 Experiments", False), ("2. Materials", False), ("2. Methodology of the literature review", False),
    ("Methodology of the Review and State of the Art", False), ("Subjects and Method", False),
    ("Study Design, Material and Method", False), ("Experimental Design, Material, and Method", False),
    ("Effect of cooking methods on texture", True), ("Methods for improving emulsions", True),
    ("Method details", True), ("Method validation", True), ("3. Characterization Methods", True),
    ("EVALUATION METHODS", True)])
def test_methods_are_dropped_only_in_their_fixed_forms(title, kept):
    assert bool(prose(sec(title, "<p>x</p>"))) == kept


@pytest.mark.parametrize("title", [
    "Data Availability Statement", "Availability of data and materials", "Access to Raw Data", "Sample Availability",
    "CRediT authorship contribution statement", "Authors' contributions", "Key Contribution", "ETHICAL APPROVAL",
    "STUDIES INVOLVING HUMAN SUBJECTS", "Patient and public involvement", "Consent for publication", "Disclosures",
    "Disclaimer", "Financial interests", "Generative AI statement", "Author agreement statement", "Patents",
    "List of Abbreviations", "Nomenclature", "Glossary", "Supporting Information Available", "LITERATURE CITED",
    "Further Reading", "Pre-publication history", "Correction Note", "Additional Information", "Additional Points",
    "Specifications Table", "Highlights", "Popular scientific summary"])
def test_back_matter_titles_are_dropped(title):
    assert prose(sec(title, "<p>x</p>")) == []


@pytest.mark.parametrize("heading, label", [
    ("Abstract", "abstract"), ("1. Introduction", "introduction"), ("BACKGROUND", "introduction"),
    ("3. Results and Discussion", "results"), ("RESULTS", "results"), ("4. Discussion", "discussion"),
    ("Discussion and Conclusions", "discussion"), ("5. Conclusions", "conclusion"),
    ("Discussion and Results", "results"), ("Summary and Discussion", "discussion"),  # list order, not text order
    ("Concluding remarks", "conclusion"), ("Summary", "conclusion"), ("Body", "body"), ("Nanotechnology", "body"),
    ("Effects of cooking methods on the formation of volatile compounds", "body")])
def test_section_label_comes_from_keywords_first_match_wins(heading, label):
    assert section_label(heading) == label


def test_section_label_uses_only_the_top_level_heading():
    groups, _ = run(sec("Nanotechnology", sec("Results of trials", "<p>x</p><table-wrap><label>Table 1</label>"
                                                                  "<table><tr><td>1</td></tr></table></table-wrap>")))
    assert [(g["kind"], g["section"], g["prefix"]) for g in groups] == [
        ("table", "body", f"{TITLE}\nNanotechnology > Results of trials > Table 1"),
        ("prose", "body", f"{TITLE}\nNanotechnology > Results of trials")]


def test_contribution_alone_does_not_drop_a_topic_section():
    assert prose(sec("Contribution of lipids to flavor", "<p>x</p>")) == ["x"]


@pytest.mark.parametrize("title", [
    "Materials and methods", "2.3. Material and Methods", "CRediT authorship contribution statement",
    "Conflicts of interest", "Conflict of Interest:", "Competing interests", "Financial support and sponsorship",
    "Funding", "Acknowledgements", "Author contributions", "Data availability statement", "Ethics statement",
    "Supplementary material"])
def test_methods_and_back_matter_subsections_are_dropped_on_a_whole_title_match(title):
    assert results(sec(title, "<p>x</p>") + "<p>y</p>") == ["y"]


@pytest.mark.parametrize("title", [
    "Bread Supplemented with Fermented Pitaya", "Preference for degree of doneness", "Reference Intake for Energy",
    "Method validation", "Method details", "Effects of cooking methods", "Funding of school meals"])
def test_topic_subsections_with_those_words_stay(title):
    assert results(sec(title, "<p>x</p>")) == ["x"]


def test_real_appendix_is_dropped_before_its_results_keyword():  # fixture PMC10606517
    root = etree.parse(str(FIXTURES / "PMC10606517_sections.xml")).getroot()
    groups = paper_groups(read_manifest()["PMC10606517"], root, count_tokens, Counter())
    assert [(g["index"], g["section"]) for g in groups] == [
        (1, "introduction"), (3, "results"), (4, "discussion"), (5, "conclusion")]  # 10 is back matter


def test_prefix_has_the_heading_path_and_groups_run_between_subsections():
    groups, _ = run(sec("Results", "<p>top</p>" + sec("Texture", "<p>t</p>", label="2.1")
                        + sec("Colour", "<p>c</p>") + "<p>tail</p>", label="2"))
    assert [(g["section"], g["prefix"], g["paragraphs"]) for g in groups] == [
        ("results", f"{TITLE}\n2 Results", ["top"]), ("results", f"{TITLE}\n2 Results > 2.1 Texture", ["t"]),
        ("results", f"{TITLE}\n2 Results > Colour", ["c"]), ("results", f"{TITLE}\n2 Results", ["tail"])]
    assert [c["id"] for c in build_chunks(groups, Counter())] == ["PMC1_s1_c0", "PMC1_s1_c1", "PMC1_s1_c2",
                                                                    "PMC1_s1_c3"]


def test_only_the_main_abstract_is_used_as_one_group():
    groups, _ = run("", front="<abstract abstract-type='author-highlights'><p>Highlight.</p></abstract>"
                              "<abstract><title>Abstract</title><sec><title>Background</title><p>Why.</p></sec>"
                              "<sec><title>Results</title><p>What.</p><list><list-item><p>One.</p></list-item>"
                              "</list></sec></abstract><abstract abstract-type='graphical'><p>Pic.</p></abstract>")
    assert [(g["index"], g["section"], g["prefix"], g["paragraphs"]) for g in groups] == [
        (0, "abstract", f"{TITLE}\nAbstract", ["Why.", "What.", "One."])]
    groups, _ = run("", front="<abstract abstract-type='teaser'><p>salt; meat</p></abstract>"
                              "<abstract abstract-type='main'><p>Main.</p></abstract>")
    assert [g["paragraphs"] for g in groups] == [["Main."]]
    groups, _ = run("", front="<abstract><p>Main.</p></abstract><abstract abstract-type='primary'><p>Other.</p>"
                              "</abstract>")
    assert [g["paragraphs"] for g in groups] == [["Main."]]


def test_figure_captions_stay_in_place():
    fig = "<fig id='{}'><label>{}</label><caption><title>Colour.</title><p>Means of three.</p></caption></fig>"
    assert results(fig.format("f1", "Fig. 2.") + "<p>Text cites it.<fig id='f2'><label>Figure 3</label>"
                   "<caption><p>Inside.</p></caption><graphic/></fig></p>"
                   "<fig id='f4'><caption><p>No label.</p></caption></fig>"
                   "<fig id='f5'><label>Figure 5</label><caption></caption></fig>") == \
        ["Fig. 2: Colour. Means of three.", "Text cites it.", "Figure 3: Inside.", "No label."]


def test_a_list_inside_a_paragraph_splits_it():
    assert results("<p>Steps are: <list><list-item><label>1.</label><p>Mix.</p></list-item>"
                   "<list-item><p>Bake <list><list-item><p>hot.</p></list-item></list></p></list-item></list>"
                   " Then cool.</p>") == ["Steps are:", "1. Mix.", "Bake", "hot.", "Then cool."]


FLOATS = ("<floats-group><fig id='f1'><label>Figure 1</label><caption><p>Flow.</p></caption></fig>"
          + "".join(f"<table-wrap id='t{n}'><label>Table {n}</label><table><tr><th>{h}</th></tr><tr><td>{n}</td>"
                    "</tr></table></table-wrap>" for n, h in ((1, "A"), (2, "B"), (3, "C")))
          + "</floats-group>")


def cite(rid, text):
    return f"<xref ref-type='table' rid='{rid}'>{text}</xref>"


def test_floats_go_where_first_cited_and_leave_with_a_dropped_section():
    fig, t1, t2, t3 = cite("f1", "Figure 1"), cite("t1", "Table 1"), cite("t2", "Table 2"), cite("t3", "Table 3")
    groups, _ = run(sec("Introduction", f"<p>Plain.</p><p>See {fig}.</p><p>Again {fig}.</p>", label="1.")
                    + sec("Methods", f"<p>Made as in {fig}, {t1} and {t2}.</p>"  # Figure 1: cited first above
                                     "<table-wrap id='t0'><label>Table 0</label><table><tr><td>m</td></tr></table>"
                                     "</table-wrap>")
                    + sec("Results", f"<p>Shown in {t1} and {t3}.</p>", label="3."), back=FLOATS)
    assert [(g["kind"], g["index"], g["section"], g["paragraphs"]) for g in groups] == [
        ("prose", 1, "introduction", ["Plain.", "See Figure 1.", "Figure 1: Flow.", "Again Figure 1."]),
        ("table", 3, "results", [("C: 3",)]),
        ("prose", 3, "results", ["Shown in Table 1 and Table 3."])]


def test_a_dropped_subsection_takes_its_floats_and_is_logged():
    t1 = cite("t1", "Table 1")
    groups, log = run(sec("Results", "<p>top</p>" + sec("Materials and methods", f"<p>m {t1}</p>", label="3.1")
                          + f"<p>Later {t1}.</p>"), back=FLOATS)
    assert [(g["kind"], g["paragraphs"]) for g in groups] == [("prose", ["top"]), ("prose", ["Later Table 1."])]
    assert log["dropped subsection", "Materials and methods"] == 1


def table(inner, label="<label>Table 1.</label>", caption="<caption><p>Salt by day.</p></caption>", foot=""):
    groups, _ = run(sec("Results", f"<table-wrap id='t1'>{label}{caption}{inner}{foot}</table-wrap>"))
    return [g for g in groups if g["kind"] == "table"]


def test_table_prefix_section_and_footnote():
    rows = "<table><thead><tr><th>Day</th><th>Salt</th></tr></thead><tbody><tr><td>1</td>" \
           "<td>2.1<sup><xref ref-type='table-fn' rid='a'>a</xref></sup><break/>mg</td></tr></tbody></table>"
    [g] = table(rows, foot="<table-wrap-foot><fn id='a'><label>a</label><p>Means of 3.</p></fn></table-wrap-foot>")
    assert (g["index"], g["section"], g["prefix"], g["paragraphs"]) == (
        0, "results", f"{TITLE}\nResults > Table 1: Salt by day.\na Means of 3.", [("Day: 1", "Salt: 2.1 mg")])
    [g] = table(rows, label="")
    assert (g["section"], g["prefix"]) == ("results", f"{TITLE}\nResults > Salt by day.")
    [g] = table(rows, label="", caption="")
    assert g["prefix"] == f"{TITLE}\nResults"


def test_several_tables_in_one_wrap_and_image_tables():
    two = "<table><tr><th>A</th></tr><tr><td>1</td></tr></table><table><tr><th>B</th></tr><tr><td>2</td></tr></table>"
    assert [g["paragraphs"] for g in table(two)] == [[("A: 1",), ("B: 2",)]]
    assert table("<graphic/>") == []


def words(n):
    """Footnote text of exactly n tokens, [CLS] and [SEP] included."""
    text = "Note " + " ".join(["salt"] * (n - 3))
    assert count_tokens(text) == n
    return text


def test_long_footnote_opens_the_first_chunk_only():
    body = "<tbody>" + "".join(f"<tr><td>{i}</td><td>{' '.join(['pepper'] * 60)}</td></tr>" for i in range(8)) \
           + "</tbody>"
    rows = f"<table><thead><tr><th>Day</th><th>Notes</th></tr></thead>{body}</table>"
    [g] = table(rows, foot=f"<table-wrap-foot><p>{words(120)}</p></table-wrap-foot>")
    assert g["prefix"].endswith(words(120))
    foot = words(121)
    [g] = table(rows, foot=f"<table-wrap-foot><p>{foot}</p></table-wrap-foot>")
    chunks = build_chunks([g], Counter())
    assert len(chunks) > 1 and g["paragraphs"][0] == foot
    assert chunks[0]["text"] == f"{g['prefix']}\n\n{foot}\n\n" + chunks[0]["text"].split("\n\n", 2)[2]
    assert all(foot not in c["text"] for c in chunks[1:]) and foot not in g["prefix"]


def test_real_table_with_merged_cells_two_header_rows_and_group_rows():  # fixture PMC10706749
    root = etree.parse(str(FIXTURES / "PMC10706749_table2.xml")).getroot()
    [t] = [g for g in paper_groups(read_manifest()["PMC10706749"], root, count_tokens, Counter())
           if g["kind"] == "table"]
    assert t["section"] == "results"
    assert "> 3.3.2. SDS-PAGE Patterns > Table 2: " in t["prefix"]
    assert t["paragraphs"][0][:3] == ("Group: Before digestion", "Bands Number: 1",
                                      "Relative Intensities / R: 1.527 ± 0.079 ^a")
    assert Counter(r[0] for r in t["paragraphs"]) == {"Group: Before digestion": 9, "Group: After G digestion": 7}


def test_skipped_elements_and_other_blocks():
    assert results("<p>Data in <supplementary-material><caption><p>Table S1</p></caption></supplementary-material>"
                   " the file.</p><supplementary-material><p>Click here.</p></supplementary-material>"
                   "<preformat>OCR text</preformat><ref-list><ref><mixed-citation>Ref.</mixed-citation></ref>"
                   "</ref-list><def-list><title>Abbreviations</title><def-item><term>PAH</term><def><p>polycyclic"
                   " aromatic hydrocarbon</p></def></def-item></def-list><boxed-text><caption><title>Box 1</title>"
                   "</caption><p>Boxed.</p></boxed-text><disp-quote><p>Quoted.</p></disp-quote><statement>"
                   "<label>Scheme 1</label><title>IR Spectrum</title><p>Stated.</p></statement>") == \
        ["Data in the file.", "Abbreviations", "PAH", "polycyclic aromatic hydrocarbon", "Box 1", "Boxed.",
         "Quoted.", "Scheme 1 IR Spectrum", "Stated."]


def test_nested_definition_lists_are_read():  # PMC4339234: <def-list><def-list><def-item>
    assert results("<def-list><title>Abbreviations</title><def-list><def-item><term>FO</term><def><p>Fish oil</p>"
                   "</def></def-item></def-list></def-list>") == ["Abbreviations", "FO", "Fish oil"]


def test_repeated_paragraphs_are_kept():  # PMC does not dedupe
    assert results("<p>Mix.</p><p>Mix.</p><disp-formula>a</disp-formula><disp-formula>b</disp-formula>") == \
        ["Mix.", "Mix.", "[formula]", "[formula]"]


def test_an_unhandled_block_raises():
    with pytest.raises(ValueError, match="<array> is not handled"):
        results("<array><tbody><tr><td>1</td></tr></tbody></array>")
