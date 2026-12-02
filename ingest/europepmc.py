"""Build the Europe PMC corpus.

Stage 1 (--refresh): run each pillar query -> ingest/manifest_europepmc.csv (committed).
Stage 2 (default):   download full-text XML for every manifest row -> data/raw/europepmc/.
Run from the repo root:  python ingest/europepmc.py [--refresh]
"""
import argparse
import csv
import html
import os
import random
import time
import re
from pathlib import Path

import requests
import yaml

HERE = Path(__file__).parent                      # .../ingest, wherever the repo lives
CONFIG = HERE / "queries.yaml"
MANIFEST = HERE / "manifest_europepmc.csv"
DATA_DIR = Path(os.getenv("DATA_DIR", "data"))    # Docker overrides this
RAW_DIR = DATA_DIR / "raw" / "europepmc"
FULLTEXT_URL = "https://www.ebi.ac.uk/europepmc/webservices/rest/{pmcid}/fullTextXML"
FIELDS = ["pmcid", "pillar", "title", "year", "cited_by", "license", "doi", "source_url"]


def search_pillar(api: str, query: str, sort: str, n: int) -> list[dict]:
    """Return the top-n results (list of dicts) for one query, in API order."""
    # requests turns params into the ?query=...&format=json... part of the URL
    # and escapes the quotes and parentheses in our query strings for us.
    r = requests.get(
        api,
        params={
            "query": query,
            "format": "json",
            "resultType": "core",
            "pageSize": n,
            "sort": sort,
        },
        timeout=30,       # give up instead of hanging if the server stalls
    )
    r.raise_for_status()  # a 4xx/5xx reply stops here with a clear error
    # Reply shape: {"hitCount": 313, "resultList": {"result": [paper, paper, ...]}}
    return r.json()["resultList"]["result"]


def build_manifest(config: dict) -> list[dict]:
    """Query every pillar, dedupe by pmcid (first pillar wins), write MANIFEST."""
    random.seed(0)                 # same "random" sample every run, so printouts are comparable
    rows, seen = [], set()         # seen = every pmcid already claimed by some pillar

    for key, pillar in config["pillars"].items():
        results = search_pillar(config["api"], pillar["query"], config["sort"], config["max_per_pillar"])
        kept, no_id, dupes = [], 0, 0

        for res in results:
            pmcid = res.get("pmcid")
            if not pmcid:          # no PMC copy means no free full text to download
                no_id += 1
                continue
            if pmcid in seen:      # an earlier pillar already took this paper
                dupes += 1
                continue
            seen.add(pmcid)

            # API titles carry HTML: escapes like &amp; and tags like <i>...</i>
            title = re.sub(r"<[^>]+>", "", html.unescape(res.get("title") or ""))
            kept.append({
                "pmcid": pmcid,
                "pillar": key,                                 # "salt", not "Salt & Water"
                "title": title.strip(),
                "year": res.get("pubYear", ""),
                "cited_by": res.get("citedByCount", 0),
                "license": res.get("license") or "unknown",    # some records have none
                "doi": res.get("doi", ""),
                "source_url": f"https://europepmc.org/article/PMC/{pmcid}",
            })

        rows.extend(kept)
        print(f"{key}: kept {len(kept)} · no pmcid {no_id} · duplicate {dupes} (of {len(results)} returned)")
        for row in random.sample(kept, min(5, len(kept))):    # spot-check, fairer than the top 10
            print(f"    - [{row['year']}] {row['title'][:90]}")
        time.sleep(1)              # small pause between queries, to be polite to the API

    # newline="" stops blank lines between rows; DictWriter quotes titles that contain commas
    with open(MANIFEST, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    return rows


def fetch_xml(pmcid: str) -> bytes | None:
    """Download one paper's JATS XML. Return the bytes, or None if unavailable."""
    url = FULLTEXT_URL.format(pmcid=pmcid)
    for attempt in range(3):
        try:
            r = requests.get(url, timeout=60)
        except requests.RequestException:      # timeout or dropped connection
            time.sleep(2 ** attempt)
            continue
        if r.status_code == 200:
            # a 200 can still be an error page; real JATS has an <article> root
            return r.content if b"<article" in r.content else None
        if r.status_code == 404:
            return None                        # no XML exists; retrying won't change that
        time.sleep(2 ** attempt)               # 429 / 5xx: back off, then retry
    return None


def download_fulltext(rows: list[dict]) -> None:
    """Fetch every manifest paper into RAW_DIR, skipping ones already on disk."""
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    done, skipped, failed = 0, 0, []
    for i, row in enumerate(rows, start=1):
        pmcid = row["pmcid"]
        path = RAW_DIR / f"{pmcid}.xml"
        if path.exists() and path.stat().st_size > 0:
            skipped += 1                       # resume: already have it
        else:
            content = fetch_xml(pmcid)
            if content is None:
                failed.append(pmcid)
            else:
                tmp = path.with_suffix(".part")
                tmp.write_bytes(content)
                tmp.rename(path)               # only complete files ever get the .xml name
                done += 1
            time.sleep(0.3)                    # pause only when we actually hit the server
        if i % 50 == 0:
            print(f"{i}/{len(rows)}  downloaded {done} · skipped {skipped} · failed {len(failed)}")
    # rewritten each run, so it always lists what is still missing
    (RAW_DIR / "failed.txt").write_text("\n".join(failed) + ("\n" if failed else ""))
    print(f"done: downloaded {done} · skipped {skipped} · failed {len(failed)} (of {len(rows)})")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--refresh", action="store_true", help="re-run queries and rewrite the manifest")
    args = parser.parse_args()
    if args.refresh:
        config = yaml.safe_load(CONFIG.read_text())
        rows = build_manifest(config)
        print(f"manifest: {len(rows)} papers -> {MANIFEST}")
    # downloads always come from the manifest file, never straight from query results
    with open(MANIFEST, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    download_fulltext(rows)


if __name__ == "__main__":
    main()