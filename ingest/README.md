# Data cleaning and chunking (`ingest/`)

`python ingest/chunking.py` turns the three raw sources into `data/chunks.jsonl`, one retrieval chunk per line.
This page describes what the code does. Where it differs from the chunking table in `DECISIONS.md` §7, the
code and this page are current (see the last section).

## Run it

```bash
python ingest/chunking.py                 # about 10 minutes for all three sources
python ingest/chunking.py --dump-groups   # also writes the cleaned paragraph groups (see Outputs)
python -m pytest                          # unit tests, no data needed
```

The first run downloads the `BAAI/bge-base-en-v1.5` tokenizer from Hugging Face. `DATA_DIR` (default `data`)
moves the whole data folder; `--pmc-dir` reads the Europe PMC XML from another folder.

### Inputs

| Path | Source | How to get it |
|---|---|---|
| `data/raw/europepmc/{pmcid}.xml` | Europe PMC full text (JATS XML) | `python ingest/europepmc.py` (papers listed in `manifest_europepmc.csv`; 2 of the 1,185 could not be downloaded, PMC10194058 and PMC9546297) |
| `data/raw/seasoned_advice/Posts.xml` | Cooking Stack Exchange dump | `bash ingest/download_seasoned_advice.sh` |
| `data/raw/official/*.html` | 26 USDA FSIS, FoodSafety.gov and FDA pages | Snapshots: 20 FSIS and FoodSafety.gov pages saved by hand in a browser (those sites refuse scripted downloads), 6 FDA pages fetched by a script that is not in the repo. `manifest_official.csv` lists each file with its URL, method and save date. Copy the snapshots from the team bucket: `gcloud storage cp -r gs://mise-en-science-data-cs6120/raw/official data/raw/` |

### Outputs

- `data/chunks.jsonl`: the chunks (format below). Nothing is written if validation fails.
- With `--dump-groups`: `data/clean/{official,sa,pmc}.jsonl` (the paragraph groups before packing) and
  `data/clean/pmc_sections.tsv` (every dropped or kept-without-keyword top-level PMC section title and every
  dropped subsection title, with counts).
- The run prints chunk counts, token statistics and packing counts per source.

Result on 2026-12-03: 84,871 chunks.

| | Europe PMC | Seasoned Advice | Official pages |
|---|---|---|---|
| Chunks | 40,296 | 44,241 | 334 |
| Documents | 1,182 papers | 39,847 answers | 26 pages |
| Tokens per chunk with prefix, median / p90 / max | 377 / 468 / 512 | 236 / 435 / 512 | 138 / 357 / 496 |

1,183 papers are downloaded; one of them, PMC2603713 (a 1956 scan), gives no chunks: its body is a single block
of OCR text.

## Files

| File | Role |
|---|---|
| `chunking.py` | Entry point: loads the three sources, packs every paragraph group into chunks, validates, writes |
| `cleaning.py` | Shared tools: `normalize_text`, `html_blocks` (HTML to paragraphs), `linearize_table` (table to rows) |
| `clean_official.py` | Official pages: content region per publisher, one group per heading |
| `clean_sa.py` | Seasoned Advice: answer selection, question excerpt, one group per answer |
| `clean_pmc.py` | Europe PMC: section filter, paragraphs, figures and tables, citation removal |
| `manifest_official.csv` | The 26 official pages: URL, publisher, title, pillar, file name, save date |

## Chunk format

The fields are the frozen interface of `DECISIONS.md` §8:

```json
{"id": "PMC10024902_s3_c0", "text": "...", "source_url": "https://europepmc.org/article/PMC/PMC10024902",
 "title": "Marinated oven-grilled beef entrecôte meat from a bovine farm: ...",
 "section": "results", "source_type": "peer_reviewed",
 "pillar": "salt", "license": "cc by"}
```

| | `id` | `section` | `source_type` | `license` |
|---|---|---|---|---|
| Europe PMC | `{pmcid}_s{i}_c{n}` text, `{pmcid}_t{k}_c{n}` tables | `abstract`, `introduction`, `results`, `discussion`, `conclusion` or `body`, from the top-level heading | `peer_reviewed` | from the manifest (`cc by` for 919 of the 1,185 papers) |
| Seasoned Advice | `sa_{answer id}_c{n}` | `answer` | `community` | the answer's own license |
| Official pages | `{file stem}_s{i}_c{n}` | the heading | `official` | Public Domain (U.S. Government Work) |

- PMC `s0` is the abstract; `s1`, `s2`, ... number the top-level parts of the body in XML order: each titled
  section, and each run of text outside a section (heading `Body`). A dropped section keeps its number, so
  `s{i}` always points at the same place in the paper. `t{k}` is the k-th table in the XML.
- PMC `section` is a label for the top-level heading, from the first keyword it contains: `abstract`;
  `introduction` or `background` gives `introduction`; `result` gives `results` (so "Results and Discussion"
  is `results`); `discuss` gives `discussion`; `conclu` or `summary` gives `conclusion`; anything else,
  text outside a section included, is `body`. Subsection and table headings are in the prefix only.
  Chunks on 2026-12-03: results 27,710, body 4,057, introduction 3,990, discussion 1,976,
  abstract 1,339, conclusion 1,224.
- Official `s0` is the text under the page title, then one number per heading.
- `c{n}` counts chunks per ID prefix and runs on across the subsections of one top-level part.

Every chunk's `text` starts with a prefix, so a chunk read alone still says what it is about:

| Source | Prefix |
|---|---|
| Europe PMC text | paper title, newline, heading path, e.g. `2. Results > 2.1. Texture` (text outside a section: the title only) |
| Europe PMC table | paper title, newline, heading path ` > Table 2: caption`, newline, table footnote |
| Seasoned Advice | question title, blank line, `Q: ` first 60 words of the question, blank line, `A:` |
| Official pages | page title, newline, heading (the text under the page title has the title only) |

## Packing (all sources)

Lengths are counted in tokens of the embedding model's tokenizer (`bge-base-en-v1.5`), special tokens included.

- A chunk is prefix + body and never passes 512 tokens. The body budget is 400 tokens, lowered when a long
  prefix needs the room (budget = min(400, 514 - prefix tokens)).
- Paragraphs are added to a body in order until the next one would pass the budget. Bodies separate paragraphs
  with a blank line.
- A paragraph longer than the budget is split at sentence ends (not after "et al.", "e.g.", "Fig." and similar).
  The next piece repeats the last sentence of the previous one when both fit.
- A table row longer than the budget is split between cells.
- A single sentence or table cell longer than the budget is cut between words, and a word longer than the
  budget at a token boundary. These pieces do not overlap.
- A body under 100 tokens joins a neighbour in the same group, the smaller one first, if the result stays within
  500 tokens and within 512 with the prefix.
- Chunks never cross a group: a group is one table, one answer, one official section, or one run of PMC
  paragraphs inside a section (text before and after a nested subsection are separate groups).

## Cleaning rules shared by all sources

- **Text** (`normalize_text`): `℃`/`℉` become `°C`/`°F` (the tokenizer reads them as unknown); a degree sign
  saved as a letter (`160oF`) becomes `160°F`; curly quotes become straight; the minus sign becomes `-`;
  superscript digits become `^2`; fractions such as `½` become `1/2`; invisible characters go; whitespace collapses.
- **HTML** (`html_blocks`, for Seasoned Advice and official pages): each `<p>`, list item, heading and table row
  is a paragraph. Two or more `<br>` in a row split a paragraph; a single `<br>` stays as a line break.
- **Tables** (`linearize_table`): one paragraph per body row, cells written `column name: value` and joined by
  `; `.
  - Header rows are the `<thead>` rows; without `<thead>`, the leading rows whose cells are all `<th>`, or else
    the first row. Names from several header rows are joined with ` / `. A table of one row has no header and
    gives values only.
  - Leading columns without a name hold row labels, written into each cell: `WA %, 0 / Regular: 63.86 ± 0.12D`.
  - A row with a single cell, in a table of several columns and with no cell carried down into it, is a group
    heading, written as `Group: ...` in front of the rows under it.
  - Cells spanning several rows or columns are repeated where they apply. Adjacent columns with the same name
    become one cell, `Weight loss (%), Asado Grill: 31.6, 35.8, 29.0, 32.2`: a cell spread over several
    columns counts once, separate cells with equal values all stay.

## Europe PMC

- **Abstract**: the main abstract only (no graphical or author-summary abstracts); a structured abstract stays one
  group.
- **Sections**: every titled top-level section is kept, except
  - Methods, when the whole title (without its number, any case, singular or plural, an optional trailing
    colon) is one of the fixed forms: Materials and Methods
    (also `&`, Methodology), Methods and Materials, Methods and Analysis, Subjects and Methods, Study design,
    materials and methods, Experimental design, materials, and methods, Methods, Methodology, Materials,
    Experimental(s), Experimental section, Experimental procedure(s), Experiments, Methodology of the literature
    review, Methodology of the review and state of the art. Titles that only contain the word stay, e.g.
    "Method details" or "Effects of cooking methods on ...";
  - back matter, when the title contains one of the words in `DROP_WORDS` (references, acknowledgments, funding,
    conflicts of interest, author contributions, data availability, ethics, abbreviations, supplementary
    material, appendix and others) or the section type marks it as such;
  - untitled sections.

  Text outside any section is kept, under the heading `Body`. Subsections become their own groups under the
  heading path.
- **Subsections** are dropped only when the whole title (without its number or a trailing colon) is one of
  the Methods forms above or one of: Conflict(s) of interest, Competing interests, Funding, Financial support
  (and sponsorship), CRediT authorship contribution statement, Author contribution(s), Acknowledg(e)ments,
  Data availability (statement), Ethics (statement), Supplementary material(s). A topic title that only
  contains such a word stays, e.g. "Bread Supplemented with Fermented Pitaya" or "Method validation".
- **Figures and tables**: a figure is its caption (`Figure 2: ...`) in place. A table is a group of its own,
  with the caption in the prefix. Floats stored at the end of the XML go after the paragraph that first cites
  them. When that first citation is in a dropped section or subsection, the float is left out with it, even
  if kept text cites it later: a recipe table first cited in Materials and Methods does not move into the
  Results. A table footnote longer than 120 tokens becomes the first
  paragraph of the table instead of part of the prefix.
- **Citations** (reference links in the XML, `<xref ref-type="bibr">`): numeric citations go, with their
  brackets: `[3]`, `(4, 5)`, superscripts, `38,39`. Narrative citations stay as part of the sentence:
  `Wang et al. (2022) found ...`. Numbers typed as plain text without a link, such as `[3]`, stay. In a bracket that mixes citations
  with other text, only the citation items go. Punctuation left behind (`,,`, `()`) is tidied.
- **Other**: formulas become `[formula]`; images, footnote markers and supplementary files go; runs of 30 or more
  of the letters A, C, G, T, U, N (DNA and RNA sequences) become `[sequence omitted]`.

## Seasoned Advice

- Answers kept per question: score 1 or more, the top 2 by score, plus the accepted answer when its score is
  0 or more.
- The answer's paragraphs (headings, list items and table rows included) are packed as one group; repeated
  paragraphs stay, because in answers they are list values.
- `pillar` comes from the question's tags (first match in `TAG_PILLARS`, otherwise `general`).
- `source_url` links the answer itself: `https://cooking.stackexchange.com/a/{answer id}`.

## Official pages

- Content region per publisher: FSIS pages from the main column to "Featured Factsheets"; FDA pages the article
  title and its main body; FoodSafety.gov the `<main>` element.
- One group per heading (h2 to h4); the text under the page title is group 0.
- Left out: FDA boilerplate sections (About Foodborne Illness, Watch a video, Report a problem), two safe-
  temperature tables that repeat the chart page, paragraphs made only of link text, and exact repeats inside a
  section.

## Validation

`chunking.py` does not write `chunks.jsonl` when any check fails (the `--dump-groups` files are written before
the checks): the §8 fields, non-empty text, unique IDs, at most 512 tokens, chunks for every official page, none
of the site menu strings `Ask USDA`, `Contact Us`, `Español`, `Skip to main content` in official chunks, no
`160oF`-style degree signs or leftover `<br>` markers.
Words over 60 characters (chemical names, URLs without `http`) are printed as a warning.

## Tests

`python -m pytest` runs the tests in `tests/` (275 on 2026-12-03); `pytest.ini` puts `ingest/` on the path.
Fixtures in `tests/fixtures/`: nine saved official pages, two cut-down PMC XML files (PMC10606517 sections,
PMC10706749 Table 2) and a few `Posts.xml` rows.

## Differences from `DECISIONS.md` §7

The chunking table in `DECISIONS.md` §7 was written before this code. The code differs in these points:

- Size: a token budget (body up to 400 tokens, chunk at most 512 with the prefix) instead of word windows
  (Seasoned Advice 220 words with 40 overlap, Europe PMC 250 with 50). Overlap is one sentence, and only
  between the pieces of a paragraph that had to be split.
- Seasoned Advice: an answer is packed paragraph by paragraph instead of cut into word windows.
- Europe PMC: every titled section is kept except Methods and back matter (rules above), not only sections whose
  title has a keyword. `section` has the labels of §7 plus `body` (rule above); untitled text before the
  first section is `body`, not `introduction`. Tables are chunks of their own.
- Official pages: IDs are `{file stem}_s{i}_c{n}` (§7 leaves the format open).
- The chunk fields of §8 are unchanged.
