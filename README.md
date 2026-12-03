# Mise en Science

A fully local RAG (retrieval-augmented generation) assistant that answers cooking questions with the food science behind them: the mechanism, weight-based ratios, and a clickable citation for every claim. Every number in an answer must come from a cited passage, never from the LLM's memory.

CS 6120 Natural Language Processing, Northeastern University, Fall 2026.
Team: Zichen Shen, Yun Xin, Zhaoming Chen.

> **Status:** work in progress. Data ingestion and chunking are done; retrieval, generation, the Streamlit app, and Docker deployment are in progress. Design decisions live in [`DECISIONS.md`](DECISIONS.md).

---

## How it works

```
OFFLINE (once):  sources -> parse + chunk (~300 words) -> embed + BM25 index -> Qdrant
ONLINE (per question):  Streamlit -> hybrid retrieval (BM25 + dense, RRF) -> local LLM (Qwen3-8B via Ollama)
                        -> number verifier -> answer with clickable citations
```

No hosted LLM APIs are used. All models run locally (a Mac for development, a GCP GPU VM for the demo).

---

## Setup

Tested on macOS (Apple Silicon). Run every command from the repository root unless noted.

### 1. Prerequisites

Install [Homebrew](https://brew.sh), then:

```bash
brew install uv sevenzip
```

`uv` manages Python and the virtual environment; `sevenzip` (command `7zz`) extracts the Stack Exchange dump.
On Debian/Ubuntu, install `uv` from https://docs.astral.sh/uv/ and `sudo apt install 7zip`.

### 2. Clone and create the environment

```bash
git clone https://github.com/shen-zichen/mise-en-science.git
cd mise-en-science
uv venv                      # creates .venv with the pinned Python 3.12 (.python-version)
source .venv/bin/activate
uv pip install -r requirements.txt
```

Success: `python --version` prints `Python 3.12.x`, and your prompt starts with `(mise-en-science)`.
Run `source .venv/bin/activate` again in every new terminal.

### 3. Get the data

Raw and processed data are **not** in Git (`data/` is gitignored). Choose one option.

**Option A: rebuild everything from the original sources** (reproducible; slowest)

```bash
bash ingest/download_seasoned_advice.sh   # ~91 MB download, ~450 MB extracted
python ingest/europepmc.py                # 1,185 papers from the committed manifest; 15 min to several hours depending on server load
python ingest/chunking.py                 # writes data/chunks.jsonl
```

Success: `chunking.py` prints `wrote N chunks -> data/chunks.jsonl`.
The Europe PMC download is resumable: if it stops, run the same command again and it continues where it left off.
Papers that still fail are listed in `data/raw/europepmc/failed.txt`.

**Option B: download the prebuilt chunks** (fastest)

Download `chunks.jsonl` from the team's shared folder: `https://drive.google.com/file/d/1y1DhLlDnmpYkrDnuo2VWJ0Q23qkYApcx/view?usp=drive_link`
and place it at `data/chunks.jsonl`.

### Do not run `--refresh` to reproduce results

`python ingest/europepmc.py --refresh` re-runs the search queries and **rewrites the manifest**.
Because the literature keeps growing, this selects a slightly different set of papers, which changes chunk IDs and invalidates the evaluation labels.
Only refresh when the team deliberately decides to update the corpus, and commit the new manifest.

---

## Data

| Source                                                                                                                                                   | What we use                                | Scale                                                                          | License                                             |
| -------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------ | ------------------------------------------------------------------------------ | --------------------------------------------------- |
| [Seasoned Advice](https://cooking.stackexchange.com) (Cooking Stack Exchange data dump, community archive.org mirror, snapshot `stackexchange_20251231`) | Questions and their top answers            | 94,694 posts (28,069 questions, 65,983 answers)                                | CC BY-SA, version per post (`ContentLicense` field) |
| [Europe PMC](https://europepmc.org) open-access full text (operated by EMBL-EBI)                                                                         | Abstract, results, and discussion sections | 1,185 papers in the manifest; 1,183 retrieved (2 consistently return HTTP 500) | Per article (mostly CC BY family), stored per chunk |
| USDA FSIS / FDA food-safety pages                                                                                                                        | Safe temperatures, curing, canning         | In progress                                                                    | Public domain                                       |

**Corpus definition.** The Europe PMC corpus is defined by the committed manifest `ingest/manifest_europepmc.csv`, built from the four pillar queries in `ingest/queries.yaml` (Salt & Water, Heat & Protein, Doughs, Emulsions & Stocks), sorted by citation count, at most 300 papers per pillar.

**Chunks.** Each line of `data/chunks.jsonl` is one passage:

```json
{
  "id": "sa_6886_c0",
  "text": "...",
  "source_url": "https://cooking.stackexchange.com/a/6886",
  "title": "...",
  "section": "answer",
  "source_type": "community",
  "pillar": "protein",
  "license": "CC BY-SA 2.5"
}
```

Seasoned Advice is chunked per answer (question title + a short question excerpt + one answer window), so each citation links to the exact answer.

---

## Repository layout

```text
mise-en-science/
├── README.md
├── DECISIONS.md                  # design decisions, interfaces, decision log
├── requirements.txt              # pinned Python dependencies
├── .python-version               # Python 3.12
├── ingest/
│   ├── download_seasoned_advice.sh
│   ├── queries.yaml              # Europe PMC pillar queries (exact strings)
│   ├── manifest_europepmc.csv    # the exact papers in the corpus
│   ├── europepmc.py              # stage 1: --refresh builds manifest; stage 2: downloads full text
│   └── chunking.py               # raw sources -> data/chunks.jsonl
└── data/                         # gitignored; created by the scripts above
```

Retrieval, generation, the app, evaluation, and Docker files will be added under `retrieval/`, `generation/`, `app/`, `eval/`, and `docker/`.

---

## Attribution

Seasoned Advice content is from Cooking Stack Exchange, licensed under CC BY-SA (version per post); each citation links to the original answer.
Paper content is from Europe PMC open-access articles under their individual licenses; each citation links to the article.
