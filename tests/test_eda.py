"""Corpus statistics behind the report's data section."""
from eval.eda import corpus_stats


def chunk(source, pillar, section="answer"):
    return {"source_type": source, "pillar": pillar, "section": section}


def test_corpus_stats_counts_sources_topics_sections_and_lengths():
    chunks = [chunk("peer_reviewed", "salt", "results"), chunk("peer_reviewed", "dough", "abstract"),
              chunk("peer_reviewed", "salt", "results"), chunk("community", "general"), chunk("community", "salt"),
              chunk("official", "protein", "Thawing"), chunk("official", "protein", "Storage")]
    s = corpus_stats(chunks, [100, 300, 513, 50, 70, 20, 40])
    assert s["passages"] == {"peer_reviewed": 3, "community": 2, "official": 2}
    assert s["by_pillar"]["peer_reviewed"] == {"salt": 2, "protein": 0, "dough": 1, "emulsions": 0, "general": 0}
    assert s["paper_sections"] == {"results": 2, "abstract": 1}
    assert s["tokens"]["peer_reviewed"]["median"] == 300 and s["tokens"]["peer_reviewed"]["over_limit"] == 1
    assert s["tokens"]["community"]["max"] == 70 and s["lengths"]["official"] == [20, 40]
