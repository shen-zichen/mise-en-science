# Mise en Science

A fully local RAG (retrieval-augmented generation) assistant that answers cooking questions with the food science behind them: the mechanism, weight-based ratios, and a clickable citation for every claim. Every number in an answer must come from a cited passage, never from the LLM's memory.

CS 6120 Natural Language Processing, Northeastern University, Fall 2026.
Team: Zichen Shen, Yun Xin, Zhaoming Chen.

> **Status:** done for the course demo (December 2026). Ingestion, retrieval, generation with checks, the Streamlit app, and the Docker deployment on a GCP GPU VM all work end to end. The live demo at http://34.55.1.116:8501 is up during live grading only. Design decisions live in [`DECISIONS.md`](DECISIONS.md).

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

Download `chunks.jsonl` (84,871 chunks, 123 MB) from the team's GCS bucket into `data/`:

```bash
mkdir -p data
curl -o data/chunks.jsonl https://storage.googleapis.com/mise-en-science-data-cs6120/chunks.jsonl
```

With the Google Cloud CLI you can use `gcloud storage cp gs://mise-en-science-data-cs6120/chunks.jsonl data/chunks.jsonl` instead.
Success: `wc -l data/chunks.jsonl` prints `84871`.

### Do not run `--refresh` to reproduce results

`python ingest/europepmc.py --refresh` re-runs the search queries and **rewrites the manifest**.
Because the literature keeps growing, this selects a slightly different set of papers, which changes chunk IDs and invalidates the evaluation labels.
Only refresh when the team deliberately decides to update the corpus, and commit the new manifest.

---

## Run

Both options need `data/chunks.jsonl` from step 3. Open http://localhost:8501 when the app is up.
The first page load warms up the models (about a minute), so later questions are fast.

### Option A: on your machine (development)

Install [Ollama](https://ollama.com) and start it, then:

```bash
ollama pull qwen3:8b                              # ~5 GB, once
python retrieval/index.py                         # dense index in data/qdrant (~30 min on an M-series Mac)
PYTHONPATH=. python -m streamlit run app/streamlit_app.py   # python -m: use the venv's Streamlit, not a global one
```

Success: the index script prints `indexed N chunks into 'chunks'`, and the page answers a question with sources.
Stop Streamlit before you rebuild the index: Qdrant local mode lets only one process open `data/qdrant`.

### Option B: with Docker Compose

`docker-compose.yml` runs three services: `app` (Streamlit), `qdrant` (vector database), and `ollama` (the LLM, on an NVIDIA GPU).
The Qdrant index, the Ollama models, and the embedding model are kept in Docker volumes, so rebuilding a container keeps them.

On a Linux machine with an NVIDIA GPU (Docker with the [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html)):

```bash
docker compose up -d --build                      # builds the app image; first time takes a few minutes
docker compose exec ollama ollama pull qwen3:8b   # once; kept in the ollama_models volume
QDRANT_URL=http://localhost:6333 python retrieval/index.py   # fill the Qdrant container (run in the venv from step 2)
```

On a Mac, Docker can't use the Apple GPU, so the app uses the Ollama running on the Mac itself (Option A's Ollama):

```bash
cp .env.example .env                              # points the app to the Mac's Ollama
docker compose up -d --build app                  # starts app + qdrant, not the ollama container
QDRANT_URL=http://localhost:6333 python retrieval/index.py
```

Success: `docker compose ps` shows the services as `running`, and the page answers a question.
After a code change, run `docker compose up -d --build app` again. Stop everything with `docker compose stop`.

### Option C: on a GCP GPU VM (the live demo)

The demo VM: `g2-standard-4` with one NVIDIA L4 (24 GB) in `us-central1-a`, the Deep Learning VM image (Ubuntu 22.04, CUDA 12.9; the NVIDIA driver and Container Toolkit are preinstalled), a 100 GB disk, and the static IP `34.55.1.116`.

1. Open the app port (once per project):

   ```bash
   gcloud compute firewall-rules create allow-streamlit-8501 --allow=tcp:8501
   ```

2. On the VM, install Docker and let it use the GPU. Then close the SSH window and connect again, so you can run `docker` without `sudo`:

   ```bash
   curl -fsSL https://get.docker.com | sudo sh
   sudo usermod -aG docker $USER
   sudo nvidia-ctk runtime configure --runtime=docker
   sudo systemctl restart docker
   ```

3. Start `nvidia-persistenced` before Docker on every boot. Without it, the `ollama` container fails with `/run/nvidia-persistenced/socket` not found:

   ```bash
   sudo mkdir -p /etc/systemd/system/docker.service.d
   printf '[Unit]\nWants=nvidia-persistenced.service\nAfter=nvidia-persistenced.service\n' | sudo tee /etc/systemd/system/docker.service.d/nvidia.conf
   sudo systemctl daemon-reload
   sudo systemctl start nvidia-persistenced
   sudo systemctl restart docker
   ```

4. Do Setup steps 2 and 3 (clone, venv, data) and Option B above. The VM's own Python is 3.10; `uv venv` installs 3.12. Indexing the 84,871 chunks on the L4 takes about 17 minutes (it prints `embedding on cuda`).

5. Warm up: open `http://<VM IP>:8501` yourself once before anyone else. The first load after a boot takes about 2 minutes (loading Qwen3 into GPU memory takes about 90 s, and the first long prompt takes longer). After that, the first words of an answer appear in about 1 s and a full answer takes about 4 s.

To update the code: `git pull && docker compose up -d --build app`.
The containers start again on their own after a reboot. Stopping the VM releases the GPU, and the L4 can be out of stock when you start it again, so start the VM well before a demo.

### Smoke test

`scripts/smoke.py` runs 10 fixed questions (safety, science, a weakly covered topic, and an off-topic one) through the full pipeline. It prints one line per question and a summary: warning flags, refusals, safety answers citing an official source, and median latency.

```bash
docker compose exec -w /tmp -e DATA_DIR=/code/data app python /code/scripts/smoke.py   # with Docker Compose
PYTHONPATH=. python scripts/smoke.py                                                    # Option A; stop Streamlit first
```

With Compose it runs inside the `app` container, because the Ollama port is not published. `-w /tmp` is needed because `data/` is mounted read-only there; the JSON log goes to `/tmp/data/smoke/` in the container.

---

## Data

| Source                                                                                                                                                   | What we use                                | Scale                                                                          | License                                             |
| -------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------ | ------------------------------------------------------------------------------ | --------------------------------------------------- |
| [Seasoned Advice](https://cooking.stackexchange.com) (Cooking Stack Exchange data dump, community archive.org mirror, snapshot `stackexchange_20251231`) | Questions and their top answers            | 94,694 posts (28,069 questions, 65,983 answers)                                | CC BY-SA, version per post (`ContentLicense` field) |
| [Europe PMC](https://europepmc.org) open-access full text (operated by EMBL-EBI)                                                                         | Abstract, results, and discussion sections | 1,185 papers in the manifest; 1,183 retrieved (2 consistently return HTTP 500) | Per article (mostly CC BY family), stored per chunk |
| USDA FSIS, FoodSafety.gov, and FDA food-safety pages                                                                                                     | Safe temperatures, thawing, storage        | 26 pages, 334 chunks                                                           | Public domain                                       |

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
├── docker-compose.yml            # app + qdrant + ollama
├── .env.example                  # Mac only: use the Mac's Ollama from Docker
├── app/
│   └── streamlit_app.py          # the web UI
├── docker/
│   └── app.Dockerfile            # image for the app
├── ingest/
│   ├── download_seasoned_advice.sh
│   ├── queries.yaml              # Europe PMC pillar queries (exact strings)
│   ├── manifest_europepmc.csv    # the exact papers in the corpus
│   ├── europepmc.py              # stage 1: --refresh builds manifest; stage 2: downloads full text
│   └── chunking.py               # raw sources -> data/chunks.jsonl
└── data/                         # gitignored; created by the scripts above
```

Retrieval and generation code is in `retrieval/` and `generation/`; evaluation is in `eval/` (see `eval/README.md`); the smoke test is `scripts/smoke.py`.

---

## Attribution

Seasoned Advice content is from Cooking Stack Exchange, licensed under CC BY-SA (version per post); each citation links to the original answer.
Paper content is from Europe PMC open-access articles under their individual licenses; each citation links to the article.
