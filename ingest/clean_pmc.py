"""Europe PMC JATS articles as paragraph groups: abstract, body sections, figures and tables."""
import csv
import re
from collections import Counter
from itertools import groupby
from pathlib import Path

from lxml import etree

from cleaning import linearize_table, normalize_text

MANIFEST = Path(__file__).with_name("manifest_europepmc.csv")

# Section filter, matched against "label title"
METHODS = re.compile(
    r"(?i)^(?:[\dIVX]+(?:\.\d+)*\.?\s+)?"
    r"(?:materials?\s+(?:and|&)\s+method(?:s|ology)?|methods?\s+and\s+(?:materials?|analysis)"
    r"|(?:subjects|(?:study|experimental)\s+design,\s+materials?,?)\s+and\s+methods?"
    r"|methods?|methodology|materials?|experimental(?:s|\s+section|\s+procedures?)?|experiments"
    r"|methodology\s+of\s+the\s+(?:literature\s+review|review\s+and\s+state\s+of\s+the\s+art))\s*:?$")
DROP_WORDS = ("reference", "footnote", "associated data", "review board", "consent", "competing interest",
              "conflict", "publisher", "contributor", "declaration", "appendix", "supplement", "author contribution",
              "funding", "acknowledg",
              # more back matter, found in a full run over all papers
              "data availab", "availability of data", "access to raw data", "sample availab", "credit",
              "authors' contribution", "key contribution", "ethic", "studies involving",
              "patient and public involvement", "disclosure", "disclaimer", "financial interest", "generative ai",
              "author agreement", "patents", "abbreviation", "nomenclature", "glossary", "supporting information",
              "literature cited", "further reading", "pre-publication", "correction note", "additional information",
              "additional points", "specifications table", "highlights", "popular scientific summary")
DROP_TYPES = {"fn-group", "associated-data", "COI-statement", "contrib-info", "app", "supplementary-material"}
# Subsections: the METHODS forms and these titles, whole title only, so "Bread Supplemented with ..." stays
SUB_DROP = re.compile(
    r"(?i)^(?:[\dIVX]+(?:\.\d+)*\.?\s+)?(?:conflicts?\s+of\s+interests?|competing\s+interests?|funding"
    r"|financial\s+support(?:\s+and\s+sponsorship)?|credit\s+authorship\s+contribution\s+statement"
    r"|author\s+contributions?|acknowledge?ments?|data\s+availability(?:\s+statement)?|ethics(?:\s+statement)?"
    r"|supplementary\s+materials?)\s*:?$")
KEYWORDS = ("abstract", "intro", "background", "result", "discuss", "conclu")
# section field: label of the top-level heading, first match wins; the heading path stays in the prefix
LABELS = (("abstract", ("abstract",)), ("introduction", ("introduction", "background")), ("results", ("result",)),
          ("discussion", ("discuss",)), ("conclusion", ("conclu", "summary")))
SECTION_NUMBER = re.compile(r"^[\dIVX]+(?:\.\d+)*\.?\s+")
MAIN_ABSTRACT = "front/article-meta/abstract[not(@abstract-type)]"
TYPED_MAIN_ABSTRACT = ("front/article-meta/abstract[@abstract-type='main' or @abstract-type='normal'"
                       " or @abstract-type='primary']")  # used only when there is no untyped abstract
FOOT_LIMIT = 120  # tokens; a longer table footnote opens the table body instead of the prefix

# Elements that add no text; title and label of a container are read by its owner
SKIP = {"title", "label", "caption", "ref-list", "fn-group", "supplementary-material", "preformat", "graphic"}
BLOCKS_IN_P = {"list", "fig", "table-wrap", "table-wrap-group", "def-list", "boxed-text", "disp-quote", "statement"}
SPACED = {"p", "title", "label", "caption", "list-item", "td", "th", "fn", "term", "def"}  # spaced: words never join

# Citation removal. A citation xref is replaced by a numbered token, so brackets in its own
# text stay hidden while brackets around it are matched; CUT marks a deletion for the tidy-up afterwards.
OPEN, CLOSE, CUT = chr(0xE000), chr(0xE001), chr(0xE002)
HIDDEN = str.maketrans({"(": chr(0xE003), ")": chr(0xE004), "[": chr(0xE005), "]": chr(0xE006)})
SHOWN = str.maketrans({v: chr(k) for k, v in HIDDEN.items()})
TOKEN = re.compile(rf"{OPEN}(\d+){CLOSE}")
BRACKETS = re.compile(r"\(([^()\[\]]*)\)|\[([^()\[\]]*)\]")
LIST_SEP = r"\s*[,\N{EN DASH}\N{EM DASH}-]\s*"  # between numbers in "38,39" or "1-3"
TOKEN_RUN = re.compile(rf"{OPEN}\d+{CLOSE}(?:{LIST_SEP}{OPEN}\d+{CLOSE})*")
NUMERIC = re.compile(rf"[\[(]?\s*\d+[a-z]?(?:(?:{LIST_SEP}|\s+)\d+[a-z]?)*\s*[\])]?")  # also "4 5"
YEARS = re.compile(r"\d{4}[a-z]?(?:\s*[,;]\s*\d{4}[a-z]?)*")
SEQUENCE = re.compile(r"[ACGTUN]{30,}")


def read_manifest() -> dict[str, dict]:
    with open(MANIFEST, encoding="utf-8", newline="") as f:
        return {r["pmcid"]: r for r in csv.DictReader(f)}


def load_pmc(raw_dir: Path, count_tokens, log: Counter) -> list[dict]:
    """Groups of every {pmcid}.xml in raw_dir; count_tokens is chunking.count_tokens (for long table footnotes)."""
    rows = read_manifest()
    return [g for path in sorted(raw_dir.glob("*.xml"))
            for g in paper_groups(rows[path.stem], etree.parse(str(path)).getroot(), count_tokens, log)]


def paper_groups(row: dict, root, count_tokens, log: Counter) -> list[dict]:
    """Abstract s0, body parts s1.. by XML position (dropped ones keep their number),
    tables t0.. by XML order. Floats in <floats-group> go after the paragraph that first cites them, or are
    dropped when that citation is in a dropped section or subsection.
    section is the label of the top-level heading; the heading path goes in the prefix."""
    title = normalize_text(row["title"])
    meta = {"title": row["title"], "source_url": row["source_url"], "pillar": row["pillar"],
            "license": row["license"], "source_type": "peer_reviewed"}
    table_number = {tw: k for k, tw in enumerate(root.iter("table-wrap"))}
    floats = {f.get("id"): f for f in root.iterfind("floats-group/*")}
    groups, placed = [], set()

    def part(nodes, index, path, flat=False):
        """Groups for one body part or subsection: one per run of paragraphs between subsections."""
        heading_path, section, paragraphs = " > ".join(path), section_label(path[0]), []

        def flush():
            if paragraphs:
                groups.append({"source": "pmc", "doc_id": row["pmcid"], "kind": "prose", "index": index,
                               "section": section,
                               "prefix": title if heading_path == "Body" else f"{title}\n{heading_path}",
                               "paragraphs": paragraphs[:], "meta": meta})
                paragraphs.clear()

        def take(items):
            for kind, value, rids in items:
                if kind == "sec" and flat:  # a structured abstract stays one group
                    take(_items(value))
                elif kind == "sec":
                    flush()
                    heading = _heading(value)
                    if METHODS.match(heading) or SUB_DROP.match(heading):
                        log["dropped subsection", SECTION_NUMBER.sub("", heading)] += 1
                        placed.update(_cited(value))
                    else:
                        part(value, index, path + [heading] if heading else path)
                elif kind == "table":
                    groups.extend(_table_group(value, table_number[value], heading_path, section, title, row, meta,
                                               count_tokens))
                else:
                    paragraphs.append(value)
                    for rid in rids:
                        if rid in floats and rid not in placed:
                            placed.add(rid)
                            take(_block(floats[rid]))
        take(_items(nodes))
        flush()

    for abstract in root.xpath(MAIN_ABSTRACT) or root.xpath(TYPED_MAIN_ABSTRACT):
        part(abstract, 0, ["Abstract"], flat=True)
    index = 0
    children = [c for c in root.find("body") if isinstance(c.tag, str)]
    for is_sec, run in groupby(children, key=lambda c: c.tag == "sec"):
        if is_sec:
            for sec in run:
                index += 1
                heading = _heading(sec)
                if _keep(sec, heading, log):
                    part(sec, index, [heading])
                else:
                    placed.update(_cited(sec))
        else:  # untitled lead content before the first <sec>
            index += 1
            part(list(run), index, ["Body"])
    return groups


def _cited(el) -> set[str]:
    return {rid for x in el.iter("xref") for rid in (x.get("rid") or "").split()}


def section_label(heading: str) -> str:
    h = heading.lower()
    return next((label for label, words in LABELS if any(w in h for w in words)), "body")


def _keep(sec, heading: str, log: Counter) -> bool:
    """Keep or drop a top-level section; logs dropped titles and kept titles without a keyword."""
    bare = SECTION_NUMBER.sub("", heading)
    if (not _text(sec.find("title")) or METHODS.match(heading) or sec.get("sec-type") in DROP_TYPES
            or any(w in heading.lower() for w in DROP_WORDS)):
        log["dropped", bare or "(no title)"] += 1
        return False
    if not any(w in heading.lower() for w in KEYWORDS):
        log["kept without keyword", bare] += 1
    return True


def _heading(sec) -> str:
    """Section number and title, e.g. "2.1 Composite breads formulation"."""
    return " ".join(x for x in (_text(sec.find("label")), _text(sec.find("title"))) if x)


def _items(nodes):
    """(kind, value, rids) items in document order: "p" paragraphs, "table" table-wraps, "sec" subsections."""
    for c in nodes:
        if not isinstance(c.tag, str) or c.tag in SKIP:
            continue
        if c.tag == "p":
            yield from _paragraph(c)
        elif c.tag == "sec":
            yield "sec", c, ()
        else:
            yield from _block(c)


def _block(c):
    """Items of one block element."""
    if c.tag == "list":
        for li in c.iterfind("list-item"):
            items = list(_items(li))
            label = _text(li.find("label"))
            if label and items and items[0][0] == "p":
                items[0] = ("p", f"{label} {items[0][1]}", items[0][2])
            yield from items
    elif c.tag == "fig":
        caption = _text(c.find("caption"))
        if caption:
            label = _text(c.find("label")).rstrip(".")
            yield "p", f"{label}: {caption}" if label else caption, ()
    elif c.tag == "table-wrap":
        yield "table", c, ()
    elif c.tag == "table-wrap-group":
        for tw in c.iterfind("table-wrap"):
            yield "table", tw, ()
    elif c.tag == "disp-formula":
        yield "p", "[formula]", ()
    elif c.tag == "def-list":
        yield from _titled(c)
        for item in c:
            if item.tag == "def-list":  # nested, as in PMC4339234
                yield from _block(item)
            elif item.tag == "def-item":
                if term := _text(item.find("term")):
                    yield "p", term, ()
                yield from _items(item.find("def"))
    elif c.tag in ("boxed-text", "statement"):
        yield from _titled(c)
        yield from _items(c)
    elif c.tag == "disp-quote":
        yield from _items(c)
    else:
        raise ValueError(f"<{c.tag}> is not handled")


def _titled(c):
    """The label and caption or title of a box, statement or definition list, as one paragraph."""
    head = " ".join(x for x in (_text(c.find("label")), _text(c.find("caption")), _text(c.find("title"))) if x)
    if head:
        yield "p", head, ()


def _paragraph(p):
    """A <p> as paragraphs: its text runs, split around the blocks nested in it."""
    parts, spans, rids = [p.text or ""], [], []
    for c in p:
        if c.tag in BLOCKS_IN_P:
            yield from _finished(parts, spans, rids)
            yield from _block(c)
            parts, spans, rids = [c.tail or ""], [], []
        else:
            parts += [_inline(c, spans, rids), c.tail or ""]
    yield from _finished(parts, spans, rids)


def _finished(parts, spans, rids):
    if text := _clean("".join(parts), spans):
        yield "p", text, tuple(rids)


def _text(el) -> str:
    """Clean text of a title, label, caption, footnote or table cell; "" for a missing element."""
    if el is None:
        return ""
    spans = []
    return _clean(_inner(el, spans, []), spans)


def _inline(el, spans, rids) -> str:
    """Text of one inline element; rids collects the targets of its xrefs."""
    if not isinstance(el.tag, str):  # comment or processing instruction
        return ""
    if el.tag == "sup":
        if el.find(".//xref") is not None:
            return CUT
        text = _inner(el, spans, rids).strip()
        return f"^{text}" if text else ""
    if el.tag == "inline-formula":
        return "[formula]"
    if el.tag == "disp-formula":  # a display formula sits on its own line
        return " [formula] "
    if el.tag == "break":
        return " "
    if el.tag in ("inline-graphic", "graphic", "supplementary-material", "media", "private-char"):
        return CUT  # private-char: an Elsevier glyph stored as an SVG picture
    if el.tag == "xref":
        rids.extend((el.get("rid") or "").split())
        if el.get("ref-type") in ("fn", "table-fn"):  # footnote marker
            return CUT
        if el.get("ref-type") in ("bibr", "ref"):
            return _token(" ".join(_inner(el, spans, rids).split()), spans)
    text = _inner(el, spans, rids)
    return f" {text} " if el.tag in SPACED else text


def _inner(el, spans, rids) -> str:
    return (el.text or "") + "".join(_inline(c, spans, rids) + (c.tail or "") for c in el)


def _token(text: str, spans: list) -> str:
    """A citation as a token; an xref whose own text is a whole bracket pair keeps the brackets outside."""
    m = re.fullmatch(r"([(\[])(.*)([)\]])", text)
    head, text, tail = m.groups() if m else ("", text, "")
    spans.append(text)
    return f"{head}{OPEN}{len(spans) - 1}{CLOSE}{tail}"


def _clean(s: str, spans: list) -> str:
    """Remove citations, then sequences, then normalize_text."""
    if spans:
        while (t := BRACKETS.sub(lambda m: _bracket(m, spans), s)) != s:  # innermost brackets first
            s = t
        s = TOKEN_RUN.sub(lambda m: _run(m, spans), s)
        s = TOKEN.sub(lambda m: spans[int(m.group(1))], s)  # narrative citations stay
        s = s.translate(SHOWN)
    if CUT in s:
        s = re.sub(rf"{CUT}(?:[\s,]*{CUT})+", CUT, s)  # a run of deletions, e.g. "[29], [31], [46]"
        s = re.sub(rf"[(\[][\s,;]*{CUT}[\s,;]*[)\]]", CUT, s)  # brackets left empty
        s = re.sub(rf"\.[\s,]*{CUT}\s*(?=\.)", "", s)  # "etc., [5]." keeps one period
        s = re.sub(rf"[\s,;]*{CUT}\s*(?=[,.;:)\]])", "", s)  # deletion before punctuation, with its comma
        s = s.replace(CUT, " ")
    return normalize_text(SEQUENCE.sub("[sequence omitted]", s))


def _run(m, spans) -> str:
    """Unbracketed citation tokens: reference numbers go ("polymers.38,39"); years stay, as in a narrative
    citation written without brackets ("Wiggins 2001, the", "Regulation (EU) No 2024/1141")."""
    texts = [spans[int(i)] for i in TOKEN.findall(m.group())]
    numbers = all(NUMERIC.fullmatch(t) for t in texts) and not all(YEARS.fullmatch(t) for t in texts)
    return CUT if numbers else m.group()


def _bracket(m, spans) -> str:
    """One innermost bracket group: kept as is, kept as a narrative year, cut down to its items without
    citations, or deleted. Kept brackets are hidden so the next pass reaches the enclosing group."""
    inner = m.group(1) if m.group(1) is not None else m.group(2)
    o, c = (m.group()[0] + m.group()[-1]).translate(HIDDEN)
    cites = TOKEN.findall(inner)
    if not cites:
        return o + inner + c
    if all(YEARS.fullmatch(spans[int(i)]) for i in cites) and not TOKEN.sub("", inner).strip(" ,;"):
        return o + TOKEN.sub(lambda t: spans[int(t.group(1))], inner) + c  # "Wang et al. (2022)"
    keep = [x.strip() for x in inner.split(";") if x.strip() and not TOKEN.search(x)]  # "(a; b;)" has an empty item
    return o + "; ".join(keep) + c if keep else CUT


def _table_group(tw, k, path, section, title, row, meta, count_tokens) -> list[dict]:
    """One table as its own group of rows; no group when it has no <table> (an image)."""
    rows = [r for t in tw.iter("table") for r in linearize_table(t, _text)]
    if not rows:
        return []
    label = _text(tw.find("label")).rstrip(".")
    head = ": ".join(x for x in (label, _text(tw.find("caption"))) if x)
    prefix = f"{title}\n{path}" + (f" > {head}" if head else "")
    foot = _text(tw.find("table-wrap-foot"))
    if foot and count_tokens(foot) > FOOT_LIMIT:
        rows = [foot] + rows  # a long footnote opens the body
    elif foot:
        prefix += f"\n{foot}"
    return [{"source": "pmc", "doc_id": row["pmcid"], "kind": "table", "index": k,
             "section": section, "prefix": prefix, "paragraphs": rows, "meta": meta}]
