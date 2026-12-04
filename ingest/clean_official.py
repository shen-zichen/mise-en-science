"""Official pages (USDA FSIS, FoodSafety.gov, FDA) as paragraph groups, one per heading."""
import csv
import re
from pathlib import Path

import lxml.html

from cleaning import html_blocks, normalize_text

MANIFEST = Path(__file__).with_name("manifest_official.csv")
LICENSE = "Public Domain (U.S. Government Work)"
HEADINGS = {"h1", "h2", "h3", "h4"}
FDA_DROP = ("about foodborne illness", "watch a video", "report a problem")  # FDA boilerplate
DROP_SECTIONS = {  # duplicate safe-temperature tables
    "fsis_food-thermometers": {"Safe Minimum Internal Temperature Chart"},
    "fda_safe-food-handling": {"Safe Minimum Internal Temperatures"},
}
HTML_FIXES = {  # broken spots in the saved pages
    # "</h3>" was typed into the first heading, so the browser kept it as an empty <keep> tag
    "fsis_grilling-food-safely": [('<keep everything="" clean<="" h3=""></keep>', "Keep Everything Clean")],
}


def read_manifest() -> list[dict]:
    with open(MANIFEST, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def load_official(raw_dir: Path, rows: list[dict]) -> list[dict]:
    """Paragraph groups of every page in the manifest, in manifest order."""
    return [g for row in rows for g in page_groups(row, (raw_dir / row["filename"]).read_text(encoding="utf-8"))]


def locate(stem: str, raw: str) -> str:
    """The content region of a saved page as an HTML fragment, one rule per publisher."""
    main = re.search(r"(?is)<main[\s>].*?</main>", raw).group()
    if stem.startswith("fsis_"):
        start = main.rindex("<", 0, main.index('class="l-sidebar__main'))
        return main[start:main.index("Featured Factsheets")]
    if stem.startswith("fda_"):
        article = lxml.html.fromstring(main).xpath("//article[@id='main-content']")[0]
        parts = [article.xpath(".//h1")[0], article.xpath(".//div[@role='main']")[0]]
        return "".join(lxml.html.tostring(e, encoding="unicode", with_tail=False) for e in parts)
    return main


def page_groups(row: dict, raw: str) -> list[dict]:
    """The intro after the h1 is group 0, then one group per h2-h4.

    Text before the h1 is dropped. A dropped section runs to the next heading at its level or above.
    Dropped and empty groups are left out but keep their index.
    """
    stem = row["filename"].removesuffix(".html")
    for old, new in HTML_FIXES.get(stem, []):
        raw = raw.replace(old, new)
    title = normalize_text(row["title"])  # every prefix part is normalized
    meta = {"title": row["title"], "source_url": row["url"], "pillar": row["pillar"], "license": LICENSE,
            "source_type": "official"}
    groups, group, index, skip = [], None, 0, None  # skip: level of the dropped heading in effect
    for kind, value in html_blocks(locate(stem, raw), root_owns_text=False):
        if kind in HEADINGS:
            level = int(kind[1])
            if skip and level <= skip:
                skip = None
            if (stem.startswith("fda_") and value.lower().startswith(FDA_DROP)) or value in DROP_SECTIONS.get(stem, ()):
                skip = level
            index += kind != "h1"
            group = None
            if not skip:
                group = {"source": "official", "doc_id": stem, "kind": "prose", "index": index, "section": value,
                         "prefix": title if kind == "h1" else f"{title}\n{value}", "paragraphs": [],
                         "meta": meta}
                groups.append(group)
        elif group and kind != "links":
            group["paragraphs"].append(value)
    for g in groups:
        g["paragraphs"] = list(dict.fromkeys(g["paragraphs"]))  # exact duplicates: keep the first
    return [g for g in groups if g["paragraphs"]]
