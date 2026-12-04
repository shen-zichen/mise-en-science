"""Cleaning tools shared by all sources: normalize_text, html_blocks, linearize_table."""
import re
import unicodedata
from itertools import groupby

import lxml.html

LINE = "\N{LINE SEPARATOR}"  # a single <br> outside table cells; normalize_text turns it into "\n"
PARA = "\N{PARAGRAPH SEPARATOR}"  # two or more <br> in a row; html_blocks splits the block there

CHARS = str.maketrans({
    "\N{DEGREE CELSIUS}": "\N{DEGREE SIGN}C",  # the tokenizer maps these two to [UNK]
    "\N{DEGREE FAHRENHEIT}": "\N{DEGREE SIGN}F",
    "\N{MINUS SIGN}": "-",
    "\N{MICRO SIGN}": "\N{GREEK SMALL LETTER MU}",
    "\N{LEFT SINGLE QUOTATION MARK}": "'", "\N{RIGHT SINGLE QUOTATION MARK}": "'",
    "\N{LEFT DOUBLE QUOTATION MARK}": '"', "\N{RIGHT DOUBLE QUOTATION MARK}": '"',
    "\N{FUNCTION APPLICATION}": "", "\N{INVISIBLE TIMES}": "", "\N{INVISIBLE SEPARATOR}": "",
    "\N{INVISIBLE PLUS}": "", "\N{ZERO WIDTH SPACE}": "", "\N{SOFT HYPHEN}": "",
})
SUPERSCRIPT_CHARS = "⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻⁼⁽⁾ⁿⁱ"
SUPERSCRIPTS = str.maketrans(SUPERSCRIPT_CHARS, "0123456789+-=()ni")
SUPERSCRIPT_RUN = re.compile(f"[{SUPERSCRIPT_CHARS}]+")
FRACTION_CHARS = "¼½¾⅐⅑⅒⅓⅔⅕⅖⅗⅘⅙⅚⅛⅜⅝⅞"
FRACTIONS = {c: unicodedata.normalize("NFKC", c).replace("\N{FRACTION SLASH}", "/") for c in FRACTION_CHARS}
FRACTION = re.compile(rf"(\d?)([{FRACTION_CHARS}])")
ORDINAL_DEGREE = re.compile("\N{MASCULINE ORDINAL INDICATOR}(?=[CF])")
LOST_DEGREE = re.compile(r"(\d)( ?)o([CF])(?![A-Za-z])")  # "160oF": a superscript degree sign saved as "o"

BLOCKS = {"p", "li", "blockquote", "pre", "dt", "dd"}
HEADINGS = {"h1", "h2", "h3", "h4"}
NESTED = ".//p|.//li|.//blockquote|.//pre|.//dt|.//dd|.//table|.//h1|.//h2|.//h3|.//h4"


def normalize_text(s: str) -> str:
    """Character fixes. Every LINE marker becomes "\\n"; all other whitespace collapses to one space."""
    return "\n".join(x for x in map(_normalize_line, s.split(LINE)) if x)


def _normalize_line(s: str) -> str:
    s = ORDINAL_DEGREE.sub("°", s.translate(CHARS))
    s = SUPERSCRIPT_RUN.sub(lambda m: "^" + m.group().translate(SUPERSCRIPTS), s)
    s = FRACTION.sub(lambda m: m.group(1) + (" " if m.group(1) else "") + FRACTIONS[m.group(2)], s)
    s = " ".join(s.split())
    return LOST_DEGREE.sub(r"\1\2°\3", s)


def linearize_table(table, cell_text) -> list[tuple[str, ...]]:
    """One tuple of "name: value" cells per body row; cell_text(cell) gives clean text."""
    rows = table.xpath("./thead/tr|./tbody/tr|./tr|./tfoot/tr")
    leading_th = next((i for i, tr in enumerate(rows) if not _all_th(tr)), len(rows))  # no <thead>: leading all-th rows
    n_head = (len(table.xpath("./thead/tr")) or max(leading_th, 1)) if len(rows) > 1 else 0  # one row: no header
    # grid cells are (text, source cell): a cell spread by colspan or rowspan keeps its source
    grid, singles, pending = [], [], {}  # pending: column -> [text, source, rows still to fill]
    for tr in rows:
        cells = tr.xpath("./td|./th")
        singles.append(len(cells) == 1 and not pending)
        row = []
        for c in cells:
            _fill_spans(row, pending, upto=None)
            text, rowspan = cell_text(c), int(c.get("rowspan") or 1)
            for _ in range(int(c.get("colspan") or 1)):
                if rowspan > 1:
                    pending[len(row)] = [text, c, rowspan - 1]
                row.append((text, c))
        _fill_spans(row, pending, upto=max(pending, default=-1))
        grid.append(row)
    width = max(map(len, grid), default=0)
    grid = [r + [("", None)] * (width - len(r)) for r in grid]
    names = [" / ".join(k for k, _ in groupby(r[i][0] for r in grid[:n_head] if r[i][0])) for i in range(width)]
    lead = next((i for i, name in enumerate(names) if name), 0)  # leading unnamed columns hold row labels

    out, group, used = [], "", True
    for r, single in zip(grid[n_head:], singles[n_head:]):
        if single and width > 1:
            if r[0][0]:
                if not used:  # a group row with no row of its own below it: keep its text
                    out.append((group,))
                group, used = r[0][0], False
            continue
        label = ", ".join(k for k, _ in groupby(t for t, _ in r[:lead] if t))
        values = []
        for name, named in groupby(zip(names[lead:], r[lead:]), key=lambda nc: nc[0]):
            cells = [c for _, c in named]
            if not name:  # unnamed columns are not merged: each value alone
                values += [t for t, _ in cells if t]
            elif texts := _merged(cells):  # adjacent columns of one name: one cell
                values.append(f"{label}, {name}: {', '.join(texts)}" if label else f"{name}: {', '.join(texts)}")
        values = values or ([label] if label else [])
        if values:
            out.append(tuple(([f"Group: {group}"] if group else []) + values))
            used = True
    if not used:
        out.append((group,))
    return out


def _all_th(tr) -> bool:
    cells = tr.xpath("./td|./th")
    return bool(cells) and all(c.tag == "th" for c in cells)


def _merged(cells) -> list[str]:
    """Texts of adjacent cells under one name. A cell spread over several columns counts once; separate cells
    with equal text all stay ("3, 3, 3, 3" in PMC12073552 Table 3)."""
    return [t for t in (next(same)[0] for _, same in groupby(cells, key=lambda c: c[1])) if t]


def _fill_spans(row, pending, upto):
    """Put cells carried down by rowspan into their columns: the next free ones, or all up to `upto`."""
    while len(row) in pending or (upto is not None and len(row) <= upto):
        text, source, left = pending.pop(len(row), ["", None, 0])
        if left > 1:
            pending[len(row)] = [text, source, left - 1]
        row.append((text, source))


def html_blocks(html: str, root_owns_text: bool) -> list[tuple[str, object]]:
    """Split an HTML fragment into (kind, value) items in document order.

    kind is "p" (a paragraph), "links" (a paragraph whose text is all link text), "h1"-"h4"
    (a heading), or "row" (a table row: a tuple of cells from linearize_table).
    """
    html = re.sub(r"(?i)(?:<br(?![a-z])[^>]*>\s*){2,}", PARA, html)
    html = re.sub(r"(?i)<br(?![a-z])[^>]*>", LINE, html)
    root = lxml.html.fragment_fromstring(html, create_parent="div")
    for bad in root.xpath(".//script|.//style|.//noscript|.//svg"):
        bad.drop_tree()
    out = []
    _visit(root, root_owns_text, False, out)
    return out


def _visit(el, owns_text, in_link, out):
    in_link = in_link or el.tag == "a"
    if el.tag in HEADINGS:
        out.append((el.tag, normalize_text(el.text_content())))
        return
    if el.tag == "table":
        out.extend(("row", r) for r in linearize_table(el, _html_cell))
        return
    if el.tag in BLOCKS and not el.xpath(NESTED):
        _add(list(_pieces(el, in_link)), out)
        return
    # a block that holds other blocks: its own text runs between them are paragraphs too, and so is
    # loose text in plain wrappers (div, span) inside it
    owns_text = owns_text or el.tag in BLOCKS
    run = [(el.text or "", in_link)]
    for c in el:
        if isinstance(c.tag, str) and _has_block(c):
            if owns_text:
                _add(run, out)
            _visit(c, owns_text, in_link, out)
            run = []
        elif isinstance(c.tag, str):
            run.extend(_pieces(c, in_link))
        run.append((c.tail or "", in_link))
    if owns_text:
        _add(run, out)


def _has_block(el) -> bool:
    return el.tag in BLOCKS or el.tag in HEADINGS or el.tag == "table" or bool(el.xpath(NESTED))


def _pieces(el, in_link):
    """(text, inside a link) pieces of el and its descendants, without el's tail; comments skipped."""
    in_link = in_link or el.tag == "a"
    yield el.text or "", in_link
    for c in el:
        if isinstance(c.tag, str):
            yield from _pieces(c, in_link)
        yield c.tail or "", in_link


def _add(run, out):
    """Turn one text run into paragraphs, split at PARA markers; a paragraph of link text only is "links"."""
    paras = [[]]
    for t, link in run:
        first, *more = t.split(PARA)
        paras[-1].append((first, link))
        paras.extend([(m, link)] for m in more)
    for para in paras:
        text = "".join(t for t, _ in para)
        rest = "".join(t for t, link in para if not link)
        kind = "links" if rest != text and not re.sub(r"[\W_]+", "", rest) else "p"
        if clean := normalize_text(text):
            out.append((kind, clean))


def _html_cell(cell) -> str:
    return normalize_text(cell.text_content().replace(LINE, " "))
