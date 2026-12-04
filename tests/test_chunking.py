"""Tests for ingest/chunking.py: packing, chunk assembly and validate_chunks."""
from collections import Counter

import pytest

from chunking import BUDGET, HARD_CAP, MIN_BODY, build_chunks, count_tokens, pack, split_sentences, write_chunks
from cleaning import LINE

WORDS = ("salt", "pepper", "water", "flour", "sugar")


def sentence(n, word="salt"):
    """A sentence of exactly n tokens, [CLS] and [SEP] included."""
    s = "The " + " ".join([word] * (n - 5)) + " end."
    assert count_tokens(s) == n
    return s


def run(paragraphs, prefix="Title"):
    stats = Counter()
    return pack(paragraphs, prefix, stats), stats


def test_count_includes_cls_and_sep():
    assert count_tokens("salt") == 3


def test_split_sentences_keeps_abbreviations_and_whitespace():
    text = "Wood et al. found it. See Fig. 2 for E. coli counts, e.g. Salmonella. Cooked.\nRaw meat (Table 1) differs."
    assert split_sentences(text) == [
        ("Wood et al. found it.", " "), ("See Fig. 2 for E. coli counts, e.g. Salmonella.", " "),
        ("Cooked.", "\n"), ("Raw meat (Table 1) differs.", "")]


@pytest.mark.parametrize("abbr", ["et al", "e.g", "i.e", "Fig", "Figs", "Eq", "vs", "ca", "approx", "No", "Ref", "Sect"])
def test_no_split_after_an_abbreviation_before_a_capital(abbr):
    assert split_sentences(f"See {abbr}. S1 data. Cook it.") == [(f"See {abbr}. S1 data.", " "), ("Cook it.", "")]


def test_short_paragraphs_pack_greedily_and_whole():
    a, b, c = sentence(150), sentence(150), sentence(150)
    bodies, stats = run([a, b, c])
    assert bodies == [a + "\n\n" + b, c]
    assert stats["split paragraphs"] == 0


@pytest.mark.parametrize("sep", [" ", "\n"])  # "\n" comes from a single <br> and must survive the split
def test_long_paragraph_splits_at_sentences_with_one_sentence_overlap(sep):
    s = [sentence(100, w) for w in WORDS]
    bodies, stats = run([sep.join(s)])
    assert bodies == [sep.join(s[:4]), sep.join(s[3:])]
    assert stats["split paragraphs"] == 1 and stats["overlaps dropped"] == 0


def test_overlap_is_dropped_when_it_does_not_fit():
    a, b = sentence(250), sentence(250, word="pepper")
    bodies, stats = run([a + " " + b])
    assert bodies == [a, b]
    assert stats["overlaps dropped"] == 1


def test_long_prefix_lowers_the_budget():
    prefix = sentence(200, word="title")
    paragraphs = [sentence(130), sentence(130), sentence(130)]
    assert len(run(paragraphs)[0]) == 1  # all three fit the normal budget together
    bodies, stats = run(paragraphs, prefix)
    assert bodies == [paragraphs[0] + "\n\n" + paragraphs[1], paragraphs[2]]
    assert all(count_tokens(prefix + "\n\n" + b) <= HARD_CAP for b in bodies)
    assert max(count_tokens(b) for b in bodies) <= 514 - 200
    assert stats["groups with budget cut by prefix"] == 1


def test_sentence_longer_than_the_budget_is_cut_at_spaces():
    text = " ".join(["Pork"] * 600)
    bodies, stats = run([text])
    assert all(count_tokens(b) <= BUDGET for b in bodies) and len(bodies) == 2
    assert " ".join(bodies) == text  # nothing lost, case kept, no overlap
    assert stats["hard cuts"] == 1


def test_word_longer_than_the_budget_is_cut_at_a_token_boundary():
    word = "-".join(["Pork"] * 300)  # one run without spaces, about 600 tokens
    bodies, stats = run([word])
    assert all(count_tokens(b) <= BUDGET for b in bodies) and len(bodies) == 2
    assert "".join(bodies) == word


def test_table_row_longer_than_the_budget_splits_between_cells():
    cells = ("Sample: " + sentence(150) + "; still the same cell", "pH: " + sentence(150), "Note: " + sentence(150))
    bodies, stats = run([cells])
    assert bodies == ["; ".join(cells[:2]), cells[2]]
    assert stats["split table rows"] == 1


def test_short_table_row_is_one_unit():
    assert run([("Food: Beef", "Temp: 145 F")])[0] == ["Food: Beef; Temp: 145 F"]


def test_fragment_merges_into_the_smaller_neighbour():
    big, small, mid = sentence(380), sentence(50), sentence(360, word="pepper")
    assert run([big, small, mid])[0] == [big, small + "\n\n" + mid]


def test_fragment_merges_into_the_previous_neighbour_on_a_tie():
    big, small, big2 = sentence(380), sentence(50), sentence(380, word="pepper")
    assert run([big, small, big2])[0] == [big + "\n\n" + small, big2]


def test_merge_stays_within_the_merge_cap():
    small, big, small2 = sentence(50), sentence(400, word="water"), sentence(60, word="pepper")
    assert run([small, big, small2])[0] == [small + "\n\n" + big, small2]  # 448 + 60 would make 506


def test_fragment_that_cannot_merge_does_not_stop_later_merges():
    prefix = sentence(100, word="title")  # 50 + 399 would pass 512 with this prefix; 399 + 10 would not
    a, b, c, d = sentence(50), sentence(399, word="water"), sentence(10, word="pepper"), sentence(399, word="flour")
    assert run([a, b, c, d], prefix)[0] == [a, b + "\n\n" + c, d]


def test_fragment_that_cannot_merge_is_kept():
    prefix = sentence(150, word="title")  # budget 364; merging 360 + 50 would pass 512 with this prefix
    big, small = sentence(360), sentence(50, word="pepper")
    bodies = run([big, small], prefix)[0]
    assert bodies == [big, small] and count_tokens(small) < MIN_BODY


def test_single_short_group_is_one_body():
    assert run(["Short answer."])[0] == ["Short answer."]


META = {"title": "Bacon and Food Safety", "source_url": "https://example.gov/bacon", "pillar": "protein",
        "license": "Public Domain (U.S. Government Work)", "source_type": "official"}


def group(index, paragraphs, doc_id="fsis_bacon", kind="prose"):
    return {"source": "official", "doc_id": doc_id, "kind": kind, "index": index, "section": f"Section {index}",
            "prefix": f"Bacon\nSection {index}", "paragraphs": paragraphs, "meta": META}


def test_chunks_carry_prefix_fields_and_numbers_per_id_prefix():
    groups = [group(0, ["Intro."]), group(2, ["First part."]), group(2, ["Second part."]), group(1, ["Rows."], kind="table")]
    chunks = build_chunks(groups, Counter())
    assert [c["id"] for c in chunks] == ["fsis_bacon_s0_c0", "fsis_bacon_s2_c0", "fsis_bacon_s2_c1", "fsis_bacon_t1_c0"]
    assert chunks[1] == {"id": "fsis_bacon_s2_c0", "text": "Bacon\nSection 2\n\nFirst part.", "source_url": META["source_url"],
                         "title": META["title"], "section": "Section 2", "source_type": "official",
                         "pillar": "protein", "license": META["license"]}


def chunk(**changes):
    return {"id": "fsis_bacon_s0_c0", "text": "Bacon\n\nCook bacon to 145°F.", **META, "section": "Bacon"} | changes


BAD = {  # case: (chunks, the problem the error must name)
    "513 tokens": ([chunk(text=sentence(513))], "over 512 tokens"),
    "empty text": ([chunk(text=" \n")], "empty text"),
    "duplicate id": ([chunk(), chunk()], "duplicate chunk ids"),
    "missing field": ([{k: v for k, v in chunk().items() if k != "license"}], "broken schema"),
    "extra field": ([chunk(page="fsis_bacon")], "broken schema"),
    "field not a string": ([chunk(section=None)], "broken schema"),
    "official page without chunks": ([chunk(source_url="https://example.gov/other")], "official pages without chunks"),
    "menu word": ([chunk(text="Bacon\n\nAsk USDA a question.")], "menu words"),
    "lost degree sign": ([chunk(text="Bacon\n\nCook to 160oF.")], "lost degree sign"),
    "lost degree sign after a line break": ([chunk(text="Bacon\n\nCook to 160\noF.")], "lost degree sign"),
    "br marker": ([chunk(text=f"Bacon\n\nCook{LINE}well.")], "<br> marker"),
}


@pytest.mark.parametrize("case", BAD)
def test_validate_raises_and_leaves_the_file_alone(case, tmp_path):
    chunks, problem = BAD[case]
    path = tmp_path / "chunks.jsonl"
    path.write_text("old", encoding="utf-8")
    with pytest.raises(ValueError, match=problem):
        write_chunks(chunks, [META["source_url"]], path)
    assert path.read_text(encoding="utf-8") == "old"


def test_validate_accepts_512_tokens_and_only_warns_about_long_words(tmp_path):
    long_word = "a" * 61
    chunks = [chunk(text=sentence(512)), chunk(id="fsis_bacon_s1_c0", text=f"Bacon\n\n{long_word} https://example.gov/{long_word}")]
    path = tmp_path / "chunks.jsonl"
    assert write_chunks(chunks, [META["source_url"]], path) == [long_word]
    assert len(path.read_text(encoding="utf-8").splitlines()) == 2


def test_only_links_and_dois_are_exempt_from_the_long_word_warning(tmp_path):
    word, doi_inside = "a" * 61, "x" * 30 + "doi" + "x" * 30
    text = (f"Bacon\n\n{word} {doi_inside} https://example.gov/{word} (http://example.gov/{word}) "
            f"www.example.gov/{word} doi:10.1000/{word} 10.1016/{word}")
    assert write_chunks([chunk(text=text)], [META["source_url"]], tmp_path / "chunks.jsonl") == [word, doi_inside]
