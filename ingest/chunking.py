"""Turn raw sources into retrieval chunks (data/chunks.jsonl)."""
import argparse
import json
import os
import re
from collections import Counter
from pathlib import Path
from statistics import median

from tokenizers import Tokenizer

import clean_official
import clean_pmc
import clean_sa
from cleaning import LINE, PARA

DATA_DIR = Path(os.getenv("DATA_DIR", "data"))
SA_POSTS = DATA_DIR / "raw" / "seasoned_advice" / "Posts.xml"
OFFICIAL_DIR = DATA_DIR / "raw" / "official"
PMC_DIR = DATA_DIR / "raw" / "europepmc"
CHUNK_FIELDS = ["id", "text", "source_url", "title", "section", "source_type", "pillar", "license"]
CHUNKS_PATH = DATA_DIR / "chunks.jsonl"     # path fixed by DECISIONS §8
MENU_WORDS = ("Ask USDA", "Contact Us", "Español", "Skip to main content")  # site chrome
LOST_DEGREE = re.compile(r"\d\s?o[CF]\b")  # "160oF" that cleaning.py did not repair
LONG_WORD = re.compile(r"\S{61,}")
LINK_OR_DOI = re.compile(r"(?i)https?://|www\.|doi:|10\.\d{4,9}/")  # anywhere in the word, e.g. "(http://..."

# Packing, all in bge-base-en-v1.5 tokens including [CLS] and [SEP]
TOKENIZER = Tokenizer.from_pretrained("BAAI/bge-base-en-v1.5")  # the embedding model's own tokenizer
TOKENIZER.no_truncation()
TOKENIZER.no_padding()
BUDGET, MIN_BODY, MERGE_CAP, HARD_CAP = 400, 100, 500, 512
SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?=[A-Z(\[])")
ABBREVIATION = re.compile(r"(?<![A-Za-z])(?:et al|e\.g|i\.e|Figs?|Eq|vs|ca|approx|No|Ref|Sect)\.$")


def count_tokens(text: str) -> int:
    return len(TOKENIZER.encode(text).ids)


def split_sentences(text: str) -> list[tuple[str, str]]:
    """(sentence, whitespace after it) pairs; no split after abbreviations such as "et al." or "Fig."."""
    pieces, start = [], 0
    for m in SENTENCE_END.finditer(text):
        pieces.append((text[start:m.start()], m.group()))
        start = m.end()
    pieces.append((text[start:], ""))
    out = []
    for sentence, sep in pieces:
        if out and ABBREVIATION.search(out[-1][0]):
            out[-1] = (out[-1][0] + out[-1][1] + sentence, sep)
        else:
            out.append((sentence, sep))
    return out


def pack(paragraphs: list, prefix: str, stats: Counter) -> list[str]:
    """Pack one group's paragraphs (strings, or tuples of table cells) into chunk bodies.

    Every body fits the group's budget, so prefix + "\\n\\n" + body stays within HARD_CAP.
    """
    budget = min(BUDGET, HARD_CAP + 2 - count_tokens(prefix))  # the two counts share one [CLS]/[SEP]
    stats["groups"] += 1
    stats["groups with budget cut by prefix"] += budget < BUDGET
    bodies = []
    for unit in (u for p in paragraphs for u in _units(p, budget, stats)):
        if bodies and count_tokens(bodies[-1] + "\n\n" + unit) <= budget:
            bodies[-1] += "\n\n" + unit
        else:
            bodies.append(unit)
    _merge_small(bodies, prefix)
    return bodies


def _units(paragraph, budget, stats):
    """A paragraph as units of at most `budget` tokens: whole, split at sentences, or split at cells."""
    if isinstance(paragraph, tuple):  # a table row
        text = "; ".join(paragraph)
        if count_tokens(text) <= budget:
            return [text]
        stats["split table rows"] += 1
        pieces = [x for cell in paragraph for x in _cut(cell, "; ", budget, stats, overlap=False)]
    else:
        if count_tokens(paragraph) <= budget:
            return [paragraph]
        stats["split paragraphs"] += 1
        pieces = [x for s, sep in split_sentences(paragraph) for x in _cut(s, sep, budget, stats, overlap=True)]
    return [text for text, _ in _fill(pieces, budget, stats)]


def _cut(text, sep, budget, stats, overlap):
    """text as one (text, sep, may overlap) piece, or hard-cut into pieces that fit.

    Cuts fall at spaces; a single "word" longer than the budget is cut at a token boundary found
    with offsets, because decode() would lowercase the text. Hard-cut pieces never overlap.
    """
    if count_tokens(text) <= budget:
        return [(text, sep, overlap)]
    stats["hard cuts"] += 1
    words = []
    for m in re.finditer(r"(\S+)(\s*)", text):
        word = m.group(1)
        while count_tokens(word) > budget:
            cut = TOKENIZER.encode(word, add_special_tokens=False).offsets[budget - 2][0]
            words.append((word[:cut], "", False))
            word = word[cut:]
        words.append((word, m.group(2), False))
    fragments = _fill(words, budget, stats)
    return [(t, s, False) for t, s in fragments[:-1]] + [(fragments[-1][0], sep, False)]


def _fill(pieces, budget, stats):
    """Greedy: add pieces to a unit until the next would pass the budget. A new unit starts with the
    last piece of the previous one when that piece may overlap and both fit. Returns (text, sep)."""
    units, buf = [], []
    for piece in pieces:
        if buf and count_tokens(_join(buf + [piece])) > budget:
            units.append((_join(buf), buf[-1][1]))
            last, buf = buf[-1], []
            if last[2] and count_tokens(_join([last, piece])) <= budget:
                buf = [last]
            elif last[2]:
                stats["overlaps dropped"] += 1
        buf.append(piece)
    units.append((_join(buf), buf[-1][1]))
    return units


def _join(pieces):
    return "".join(text + sep for text, sep, _ in pieces[:-1]) + pieces[-1][0]


def _merge_small(bodies, prefix):
    """In place: a body under MIN_BODY joins a neighbour, the smaller one first."""
    i = 0
    while i < len(bodies):
        if len(bodies) > 1 and count_tokens(bodies[i]) < MIN_BODY:
            neighbours = sorted((j for j in (i - 1, i + 1) if 0 <= j < len(bodies)),
                                key=lambda j: count_tokens(bodies[j]))
            for j in neighbours:
                a, b = min(i, j), max(i, j)
                body = bodies[a] + "\n\n" + bodies[b]
                if count_tokens(body) <= MERGE_CAP and count_tokens(prefix + "\n\n" + body) <= HARD_CAP:
                    bodies[a:b + 1] = [body]
                    i = -1  # start again from the front
                    break
        i += 1


def build_chunks(groups: list[dict], stats: Counter) -> list[dict]:
    """Pack each paragraph group into chunks. Chunk numbers run on per ID prefix, across groups."""
    chunks, numbers = [], Counter()
    for g in groups:
        if g["source"] == "sa":
            id_prefix, sep = f"sa_{g['doc_id']}", " "  # the prefix ends with "A:"
        else:
            id_prefix, sep = f"{g['doc_id']}_{'t' if g['kind'] == 'table' else 's'}{g['index']}", "\n\n"
        m = g["meta"]
        for body in pack(g["paragraphs"], g["prefix"], stats):
            stats["bodies under 100 tokens"] += count_tokens(body) < MIN_BODY
            chunks.append({"id": f"{id_prefix}_c{numbers[id_prefix]}", "text": g["prefix"] + sep + body,
                           "source_url": m["source_url"], "title": m["title"], "section": g["section"],
                           "source_type": m["source_type"], "pillar": m["pillar"], "license": m["license"]})
            numbers[id_prefix] += 1
    return chunks


def validate_chunks(chunks: list[dict], official_urls: list[str]) -> list[str]:
    """Raise ValueError when a rule breaks; return the long words to warn about."""
    def fail(problem, items):
        if items:
            raise ValueError(f"{len(items)} {problem}, e.g. {items[:5]}")

    fail("chunks with a broken schema", [c.get("id") for c in chunks if set(c) != set(CHUNK_FIELDS)
                                         or not all(isinstance(v, str) for v in c.values())])
    fail("chunks with empty text", [c["id"] for c in chunks if not c["text"].strip()])
    fail("duplicate chunk ids", [i for i, n in Counter(c["id"] for c in chunks).items() if n > 1])
    lengths = [len(e.ids) for e in TOKENIZER.encode_batch([c["text"] for c in chunks])]
    fail(f"chunks over {HARD_CAP} tokens", [c["id"] for c, n in zip(chunks, lengths) if n > HARD_CAP])
    fail("official pages without chunks", sorted(set(official_urls) - {c["source_url"] for c in chunks}))
    fail("official chunks with menu words", [c["id"] for c in chunks if c["source_type"] == "official"
                                             and any(w in c["text"] for w in MENU_WORDS)])
    fail("chunks with a lost degree sign or a <br> marker",
         [c["id"] for c in chunks if LOST_DEGREE.search(c["text"]) or LINE in c["text"] or PARA in c["text"]])
    return [w for c in chunks for w in LONG_WORD.findall(c["text"]) if not LINK_OR_DOI.search(w)]


def write_chunks(chunks: list[dict], official_urls: list[str], path: Path) -> list[str]:
    """Validate, then write; nothing is written when validation fails. Returns the long-word warnings."""
    long_words = validate_chunks(chunks, official_urls)
    write_jsonl(chunks, path)
    return long_words


def write_jsonl(rows: list[dict], path: Path) -> None:
    """One JSON object per line, UTF-8, readable accents."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def write_tsv(counts: list, path: Path) -> None:
    """(kind, section title) counts, one per line: kind, count, title."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for (kind, title), n in counts:
            f.write(f"{kind}\t{n}\t{title}\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dump-groups", action="store_true",
                        help="also write the paragraph groups to data/clean/{source}.jsonl and the PMC section "
                             "titles to data/clean/pmc_sections.tsv")
    parser.add_argument("--pmc-dir", type=Path, default=PMC_DIR, help="read Europe PMC XML from here instead")
    args = parser.parse_args()
    rows, sections = clean_official.read_manifest(), Counter()
    sources = {"official": clean_official.load_official(OFFICIAL_DIR, rows),
               "sa": clean_sa.sa_groups(*clean_sa.load_seasoned_advice(SA_POSTS)),
               "pmc": clean_pmc.load_pmc(args.pmc_dir, count_tokens, sections)}
    if args.dump_groups:
        write_tsv(sorted(sections.items(), key=lambda kv: (kv[0][0], -kv[1], kv[0][1])),
                  DATA_DIR / "clean" / "pmc_sections.tsv")
    per_source, stats = {}, {}
    for source, groups in sources.items():
        if args.dump_groups:
            write_jsonl(groups, DATA_DIR / "clean" / f"{source}.jsonl")
        stats[source] = Counter()
        per_source[source] = build_chunks(groups, stats[source])
    chunks = [c for mine in per_source.values() for c in mine]
    long_words = write_chunks(chunks, [r["url"] for r in rows], CHUNKS_PATH)
    print(f"wrote {len(chunks)} chunks -> {CHUNKS_PATH}")
    for source, mine in per_source.items():
        lengths = sorted(len(e.ids) for e in TOKENIZER.encode_batch([c["text"] for c in mine]))
        per_doc = Counter(c["source_url"] for c in mine).values()
        print(f"{source}: {len(mine)} chunks from {len(per_doc)} documents, per document median {median(per_doc)}, "
              f"max {max(per_doc)}; tokens with prefix median {median(lengths)}, "
              f"p90 {lengths[len(lengths) * 9 // 10]}, max {lengths[-1]}")
        print(f"  packing: {dict(stats[source])}")
    for kind in ("dropped", "kept without keyword"):
        mine = Counter({title: n for (k, title), n in sections.items() if k == kind})
        print(f"pmc top-level sections {kind}: {sum(mine.values())}, most common {mine.most_common(8)}")
    nested = Counter({title: n for (k, title), n in sections.items() if k == "dropped subsection"})
    print(f"pmc subsections dropped: {sum(nested.values())}, most common {nested.most_common(8)}")
    print(f"warning: {len(long_words)} words over 60 characters", long_words[:5])


if __name__ == "__main__":
    main()