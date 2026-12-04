# DECISIONS.md — Mise en Science

Single source of truth for the team. Update it whenever a decision changes. Newest log entries first.
**Only Zichen edits this file**; tell Zichen what to change, so it never conflicts.

## 1. Project in one paragraph

Mise en Science is a fully local RAG assistant that answers cooking questions with the food science behind them: weight-based ratios, the mechanism, and a clickable citation for every claim. Every number in an answer must come from a cited passage or a calculator, never from the LLM's memory.

- **Team:** Zichen Shen, Yun Xin, Zhaoming Chen
- **Course:** CS 6120 NLP, Fall 2026, Prof. Karl Ni
- **Proposal:** approved by Karl ("LGTM")

## 2. Dates

| What                                          | When               |
| --------------------------------------------- | ------------------ |
| Internal target: everything submitted         | Sun 12/6, night    |
| Code freeze                                   | Sun 12/6, noon     |
| Gradescope deadline (one submission per team) | Mon 12/7, 12:00 pm |
| Live grading (endpoint must be up)            | Mon 12/7, 4–7 pm   |

## 3. Hard requirements (from the project page)

- [ ] Front end (Streamlit) — PR open (Xin)
- [x] Database ≥ 10k entries: 84,871 chunks (Seasoned Advice 44,241 · Europe PMC 40,296 · official 334)
- [x] LLMs entirely local: Qwen3-8B via Ollama (Mac for dev, GCP L4 for the demo); embeddings bge-base, local
- [ ] Clickable citations to the source article and passage — backend done (`source_url` per chunk, citations in the Answer dict); UI in Xin's PR
- [ ] Systems diagram in the writeup
- [ ] Docker containerization; README.md with setup and run steps (README done; app Dockerfile + compose in Xin's PRs)
- [ ] Public endpoint reachable during live grading (an IP is fine). Static IP reserved: `34.55.1.116`; port set at deploy
- [ ] Writeup PDF in the course LaTeX template, with a contributions section
- [ ] One slide in the master deck (name, team, background, data sources, GitHub + endpoint links, example queries); **1-minute pitch** (confirmed by Karl)

**Gradescope:** Q1 (40 pts) = slide link. Q2 (60 pts) = repo link + PDF writeup. Requirements are checked against the slide, so the endpoint on the slide must be correct.

## 4. Scope

**Four pillars:** Salt & Water (brining, marinating, pickling) · Heat & Protein (Maillard, searing, doneness) · Doughs (hydration, gluten, fermentation) · Emulsions & Stocks (pan sauces, mayonnaise, gelatin-rich broths).

| Level                 | Contents                                                                                                                                                                    | Status                                          |
| --------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------- |
| **mmmvp**             | Dense-only retrieve → prompt → Ollama → `[n]` citations                                                                                                                     | ✅ 12/3                                         |
| **MVP (must)**        | Hybrid retrieval (BM25 + dense, RRF, per-document cap, source slots); number verifier; safety rule; authority labels; streaming; Streamlit UI; Docker Compose; GCP endpoint | Backend ✅ 12/3 · UI / Docker / GCP in progress |
| **Add-ons (if time)** | Cross-encoder reranker; conflict flag; ratio calculator; humor slider                                                                                                       | Not started                                     |
| **Out of scope**      | Training or fine-tuning; non-English Q&A; copyrighted books; any hosted LLM API; agent frameworks / graph orchestration                                                     | —                                               |

**Cut order if behind:** humor → conflict flag → calculator → reranker.
**Never cut:** citations, number verifier, safety rule, evaluation, deployment.

## 5. Karl's feedback → decisions

| Karl said                                                                     | Decision                                                                                                                                                            |
| ----------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 8B quantized models ignore prompt-only guardrails                             | Enforce in code: number verifier (every number must appear in a retrieved chunk) and official-citation check for safety questions; both add flags                   |
| MVP first; rewrite + rerank + 2 passes may breach 10 s; check VRAM            | No query-rewrite call; stream tokens; answers capped at 150 words / 400 tokens. Measured on L4: 5.6 GB / 23 GB VRAM, 2,400-token prompt read in 0.8 s, ~46 tokens/s |
| Show source authority when flagging conflicts                                 | `source_type` per chunk; prompt labels OFFICIAL GUIDANCE > PEER-REVIEWED > COMMUNITY; UI badge per citation; safety questions must cite an official source          |
| Data plan LGTM (~1,000 papers, ~15–25k passages + Seasoned Advice + USDA/FDA) | Final: 1,183 papers → 40,296 passages (more than planned: Introductions and review-article sections kept)                                                           |
| Pitch is 1 minute                                                             | Slide and rehearsal target 1 minute                                                                                                                                 |

## 6. Architecture

```
OFFLINE (once):  sources → clean + chunk (token budget) → embed (bge-base-en-v1.5) → Qdrant
                                                          BM25 index built in memory at first query
ONLINE (per question):  Streamlit → answer_stream(question)
   → safety = is_safety_question(question)
   → retrieve(): dense top-50 + BM25 top-50 → RRF → select() (per-document cap 2, source slots) → top 6
                 safety question: force an official chunk (filtered search) and put it first
   → prompt (authority labels, 150-word cap, safety note) → Qwen3-8B via Ollama (streamed)
   → number verifier + official-citation check → flags → UI
```

| Component         | Choice                                                                                                                                                                                                                                                  | Why                                                                                                                                                        |
| ----------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Embeddings        | `bge-base-en-v1.5` (768-dim, max 512 tokens); query-only instruction prefix; normalized, cosine                                                                                                                                                         | Small, strong, local. Chunks are built to fit 512 tokens (0 truncated)                                                                                     |
| Keyword search    | BM25 (`rank-bm25`), lowercase alphanumeric tokens, no stemming                                                                                                                                                                                          | Exact terms ("Maillard", "browning" vs "brown"). Stemming tested as a hypothesis and not needed for the failure case; candidate ablation                   |
| Merge             | Reciprocal rank fusion, k = 60, own code                                                                                                                                                                                                                | Cosine and BM25 scores are on different scales; ranks combine cleanly                                                                                      |
| Per-document cap  | ≤ 2 chunks per `(source_type, title)`                                                                                                                                                                                                                   | Chunks of one SA question / paper share a prefix and crowd the top-k                                                                                       |
| Source slots      | Reserve up to 1 official + 2 peer-reviewed places, **only from the candidate pool** (top-50 of either retriever = relevance floor); unfilled places go to the next-best chunks; final order = RRF order                                                 | Community chunks (44k, phrased like user questions) filled all 6 places in every mode; slots surface authoritative sources without forcing irrelevant ones |
| Safety rule       | Regex on the question (temperature, raw, rare, safe, bacteria, leftovers, thaw, canning, curing, …; broad on purpose). If no official chunk was selected, search official chunks only (Qdrant filter) and replace the weakest; official chunks go first | Hard target: safety answers cite official guidance                                                                                                         |
| Vector DB         | Qdrant. Dev: local mode (`data/qdrant/`); deploy: Qdrant container via `QDRANT_URL`                                                                                                                                                                     | Same client code everywhere                                                                                                                                |
| Index build       | `python retrieval/index.py` rebuilds from `chunks.jsonl` (~29 min on a Mac, minutes on the L4)                                                                                                                                                          | Reproducible; no large index artifacts to host                                                                                                             |
| Reranker (add-on) | `bge-reranker-base`, top 20 → 5                                                                                                                                                                                                                         | Not started                                                                                                                                                |
| Generator         | Qwen3-8B (4-bit) via Ollama `/api/chat`: `think: false`, `temperature 0.2`, `num_ctx 8192`, `num_predict 400`                                                                                                                                           | Default context silently truncates ~3k-token prompts; answer length drives latency                                                                         |
| Prompt            | Numbered sources with authority labels; cite every claim; numbers only from sources; ignore off-topic sources; < 150 words; safety note appended after the question for safety questions                                                                | Small models follow a nearby specific instruction better than one rule among many                                                                          |
| Verification      | Number verifier (`unverified_number:N`); official-citation check (`missing_official_citation`); run after streaming; UI replaces streamed text with the checked version                                                                                 | Streaming gives fast first words; the answer left on screen is always checked                                                                              |
| UI                | Streamlit; calls `answer_stream()` only; warm-up question at server start                                                                                                                                                                               | One integration point; no cold start for the first grader                                                                                                  |
| Serving           | `OLLAMA_KEEP_ALIVE=-1`, `OLLAMA_CONTEXT_LENGTH=8192`; warm-up with a full real question                                                                                                                                                                 | L4 cold start: 62 s model load + 38 s first long prompt                                                                                                    |
| Deploy            | Docker Compose (app + qdrant + ollama) on a GCP L4 VM (us-central1) with static IP `34.55.1.116`                                                                                                                                                        | Public endpoint for grading                                                                                                                                |

## 7. Data

| Source                                                                                                     | Role                                        | Scale                                                                                                | `source_type`   | License                                   | Owner                             |
| ---------------------------------------------------------------------------------------------------------- | ------------------------------------------- | ---------------------------------------------------------------------------------------------------- | --------------- | ----------------------------------------- | --------------------------------- |
| Europe PMC open-access full text (JATS XML; EMBL-EBI)                                                      | Mechanisms, measured ratios                 | Manifest 1,185 papers; 1,183 retrieved (PMC10194058, PMC9546297 return HTTP 500) → **40,296 chunks** | `peer_reviewed` | Per article (mostly CC BY; some BY-NC-ND) | Download: Zichen · Chunking: Chen |
| Seasoned Advice (Stack Exchange dump, community archive.org mirror, snapshot `stackexchange_20251231`)     | Kitchen language ↔ science                  | 94,694 rows (28,069 questions, 65,983 answers) → **44,241 chunks**                                   | `community`     | Per post (CC BY-SA, version by post date) | Download: Zichen · Chunking: Chen |
| USDA FSIS / FoodSafety.gov / FDA (26 saved pages; `ingest/manifest_official.csv`; snapshots in the bucket) | Safe temperatures, storage, curing, canning | **334 chunks**                                                                                       | `official`      | Public domain                             | Chen                              |

**Total: 84,871 chunks** (`chunks_2026-12-03_v2.jsonl`). 0 chunks over 512 tokens (max 512).

### Europe PMC corpus definition

- Queries: `ingest/queries.yaml` (quote verbatim). Topic terms in `TITLE_ABS:`; technique terms in `TITLE:` for Salt and Emulsions; exclusion lists for recurring off-topic clusters.
- Ranking: `sort = CITED desc`, ≤ 300 per pillar; a paper matching several pillars goes to the first pillar in config order.
- Two-stage build: `--refresh` writes the committed manifest; the default run downloads exactly the manifest's papers. **Do not refresh to reproduce results.**

### Chunking (`ingest/chunking.py`; details and test fixtures in `ingest/README.md`)

- **Token budget** in bge-base tokens: body ≤ 400, whole chunk ≤ 512 including the prefix; checked by validation.
- **Paragraph packing**: chunks start at paragraph or sentence boundaries; long paragraphs split at sentence ends with a one-sentence overlap only inside the split paragraph; small pieces merged within the same unit.
- **Seasoned Advice**: one chunk group per picked answer (score ≥ 1, top 2, plus accepted answer if score ≥ 0); prefix = question title + first 60 words of the question; `source_url` = the answer; license = the answer's.
- **Europe PMC**: every titled section kept except Methods and back matter; tables are chunks of their own (tables under Methods excluded); prefix = paper title + heading path. `section` = canonical label from the top-level heading: `abstract` 1,339 · `introduction` 3,990 · `results` 27,710 ("Results and Discussion" maps here) · `discussion` 1,976 · `conclusion` 1,224 · `body` 4,057 (review-article sections). Residual back-matter / methods leakage ≈ 105 chunks (0.26%), accepted.
- **Official pages**: one group per h2–h4 heading; publisher-specific content regions; boilerplate, menus, and duplicate safe-temperature tables removed.
- **IDs**: `sa_{answerId}_c{n}` · `{pmcid}_s{i}_c{n}` / `{pmcid}_t{i}_c{n}` (tables) · `{file stem}_s{i}_c{n}`. **Frozen on 12/4**: gold labels use these IDs.
- `pillar`: SA from tags (`TAG_PILLARS`, else `general`); papers from the manifest.
- Validation refuses to write the file on schema mismatch, empty text, duplicate IDs, > 512 tokens, missing official pages, or leftover menu / markup strings. 275 unit tests (`python -m pytest`, no data needed).

**Hosting:** raw and processed data are gitignored. GCS bucket `mise-en-science-data-cs6120` (**us-east1**) in project `cs6120-nlp-2026`: `chunks_2026-12-03_v2.jsonl`, `raw/official/`. Download with `gcloud storage cp gs://mise-en-science-data-cs6120/chunks_2026-12-03_v2.jsonl data/chunks.jsonl`. Make `chunks.jsonl` public-read before submission; add the download step to the README.

## 8. Interfaces (frozen; change only by team agreement)

```python
# Chunk — one JSON object per line in data/chunks.jsonl
{"id": "sa_6886_c0", "text": "...", "source_url": "...", "title": "...",
 "section": "answer", "source_type": "community",  # official | peer_reviewed | community
 "pillar": "protein", "license": "CC BY-SA 2.5"}
# section: answer (SA) | abstract | introduction | results | discussion | conclusion | body (papers) | page sections (official)

# Retrieval — retrieval/retrieve.py (Zichen)
retrieve(question: str, k: int = 5, mode: str = "hybrid",   # "dense" | "bm25" | "hybrid"
         candidates: int = 50, per_doc: int = 2,
         slots: dict | None = {"official": 1, "peer_reviewed": 2},
         safety: bool | None = None) -> list[dict]          # chunk dicts + "score"
# eval baseline: retrieve(q, mode="dense", slots=None, safety=False)

# Answer — generation/answer.py (Zichen). The UI calls answer_stream() only; eval calls answer().
answer_stream(question: str) -> Iterator[dict]   # events, in order:
#   {"type": "citations", "citations": [...]}      once, before generation
#   {"type": "token", "text": "..."}               many
#   {"type": "done", "answer": {...Answer dict}}   once; replaces the streamed text in the UI
answer(question: str) -> dict

# Answer dict
{"answer": "... [1] ... [2]",
 "citations": [{"n": 1, "chunk_id": "...", "url": "...", "title": "...", "section": "...",
                "source_type": "official", "license": "...", "passage": "..."}],
 "flags": ["unverified_number:54", "missing_official_citation"],
 "quip": "",
 "latency_ms": {"retrieve": 0, "rerank": 0, "first_token": 0, "generate": 0}}
# first_token and generate are measured from the end of retrieval

# Gold question — one JSON object per line in eval/gold.jsonl
{"qid": "g001", "question": "...", "gold_chunk_ids": ["sa_12345_c0"],
 "pillar": "salt", "type": "normal",   # normal | safety | conflict
 "author": "chen"}
```

- `pillar` values: `salt` · `protein` · `dough` · `emulsions` · `general`.
- A gold question is a hit if **any** listed gold chunk is retrieved.
- Flags: `unverified_number:<n>` (highlight that number); `missing_official_citation` (warning on a safety answer).

## 9. Repo layout

```text
mise-en-science/
├── README.md
├── DECISIONS.md                  # edited by Zichen only
├── requirements.txt              # pinned
├── .python-version               # 3.12
├── pytest.ini                    # puts ingest/ on the path for tests
├── docker-compose.yml            # Xin (PR)
├── ingest/
│   ├── README.md                 # chunk format, cleaning rules, differences from §7 history
│   ├── download_seasoned_advice.sh
│   ├── queries.yaml · manifest_europepmc.csv · manifest_official.csv
│   ├── europepmc.py              # manifest (--refresh) + full-text download
│   ├── cleaning.py · clean_pmc.py · clean_sa.py · clean_official.py
│   └── chunking.py               # raw sources → data/chunks.jsonl
├── retrieval/                    # index.py · bm25.py · retrieve.py
├── generation/                   # prompt.py · answer.py · verify.py
├── app/                          # streamlit_app.py (Xin, PR)
├── eval/                         # gold.jsonl · run_eval.py (Chen)
├── docker/                       # app.Dockerfile (Xin, PR)
├── tests/                        # 275 tests + fixtures
└── data/                         # gitignored
```

## 10. Roles and timeline

| Role        | Owner      | Owns                                                                                                                                   | Writeup                                   |
| ----------- | ---------- | -------------------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------- |
| Core NLP    | **Zichen** | Retrieval (index, BM25, RRF, slots, safety rule), generation (prompt, streaming), verifiers, add-ons; SA + PMC downloads; DECISIONS.md | Intro / Approach / Conclusions; the slide |
| Data & Eval | **Chen**   | Chunking for all sources, official pages, GCS data hosting, gold set, eval script, EDA                                                 | Data / Results                            |
| Infra & App | **Xin**    | Streamlit UI, Dockerfiles + Compose, GCP VM, Ollama serving, warm-up, latency logging, README upkeep                                   | Deployment                                |
| Everyone    | —          | ~25 gold questions each; demo                                                                                                          | —                                         |

| Day          | Done / plan                                                                                                                                                                                                                                                                                   |
| ------------ | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Tue 12/1     | ✅ Repo, env, GCP quota + IP; SA download; PMC queries, manifest, 1,183 papers                                                                                                                                                                                                                |
| Wed 12/2     | ✅ First chunker + index; README; roles; team access; mmmvp plan                                                                                                                                                                                                                              |
| Thu 12/3     | ✅ Zichen: dense + BM25 + RRF + slots + safety rule; answer_stream + verifiers; 150-word cap; first_token. ✅ Chen: token-budget chunker for all sources (275 tests), merged. ✅ Xin: VM benchmarks, UI PR, Dockerfile                                                                        |
| **Fri 12/4** | Rebuild index on final chunks ✅ (84,871). Merge Xin's UI + Compose PRs → **MVP end to end on the Mac**. Chen: gold questions on frozen IDs + eval script. Xin: deploy to GCP (Compose, keep-alive, warm-up, machine image). Zichen: smoke-test script, prompt polish, writeup Approach draft |
| Sat 12/5     | Eval runs (baseline vs hybrid vs slots vs safety), fixes, README tested on a fresh machine, writeup draft, slide draft                                                                                                                                                                        |
| Sun 12/6     | Code freeze at noon; writeup + slide final; repo public (or add Karl + TAs); `chunks.jsonl` public in GCS; submit Gradescope                                                                                                                                                                  |
| Mon 12/7     | **VM up in the morning** (GPU stockout risk) and kept on; smoke test; live grading 4–7 pm; stop the VM after                                                                                                                                                                                  |

## 11. Evaluation plan

- Gold set: ~75 questions (25 per person) in `eval/gold.jsonl`, labeled with the frozen 12/4 chunk IDs; include `safety` and `conflict` questions.
- **Configurations (ablation)**, all through `retrieve()`:

| Config           | Call                                      |
| ---------------- | ----------------------------------------- |
| Baseline (dense) | `mode="dense", slots=None, safety=False`  |
| BM25 only        | `mode="bm25", slots=None, safety=False`   |
| Hybrid (RRF)     | `mode="hybrid", slots=None, safety=False` |
| + source slots   | `mode="hybrid", safety=False`             |
| Full system      | defaults                                  |

- Retrieval: recall@k, MRR; breakdown by `source_type`, `pillar`, and question `type`.
- Generation: hand-graded on ~30 answers with **two separate labels**: _faithful_ (supported by the cited source) and _correct_ (true per an authoritative source); citation accuracy; flag rates (`unverified_number`, `missing_official_citation`). Baseline: same LLM without retrieval.
- Latency: p50 / p95 of `first_token` and `generate`, on **distinct** questions (Ollama's prompt cache makes repeated questions artificially fast: 0.1 s vs 3.6 s first token).
- Report n with every number (75 questions is small).

### Targets (set 12/2)

| Metric                                                    | Target                                      | Kind                                                  |
| --------------------------------------------------------- | ------------------------------------------- | ----------------------------------------------------- |
| Safety questions cite an `official` source                | 100%                                        | Hard: safety rule + `missing_official_citation` check |
| Numbers shown without a source and without a flag         | 0                                           | Hard: number verifier                                 |
| Full-answer latency p95                                   | < 10 s (first token ~1 s)                   | Hard (Karl)                                           |
| recall@5 (hybrid)                                         | ≥ 0.7, and clearly above the dense baseline | Soft                                                  |
| Faithfulness / citation accuracy (30 hand-graded answers) | ≥ 90%                                       | Soft                                                  |

Soft targets may be relaxed; every change is recorded in §14 with date and reason, and the writeup reports original target vs achieved.

## 12. Environment notes

- **Dev:** Mac (M-series, 36 GB), Ollama + `qwen3:8b`, embeddings on MPS. Warm Mac numbers: first token ~3.6 s (prompt reading), ~17 tokens/s.
- **gcloud CLI on the Mac** for bucket access (`brew install --cask gcloud-cli`, `gcloud auth login`).
- **Explorer HPC:** PyTorch embedding only (Ollama falls back to CPU on the P100 node).
- **Local setup:** see README. Windows: `.venv\Scripts\activate`; get raw data from the bucket.
- Qdrant local mode allows **one process at a time**: don't run tests while `index.py` or the Streamlit app holds `data/qdrant/`.

### GCP

| Item         | Value                                                                            |
| ------------ | -------------------------------------------------------------------------------- |
| Project      | `cs6120-nlp-2026` (Zichen = owner; Chen and Xin = editor)                        |
| Credits      | $50 one-time, valid until Sep 1, 2027                                            |
| Region       | `us-central1` (VM, IP); bucket in `us-east1` (cross-region transfer costs cents) |
| GPU quota    | `GPUS_ALL_REGIONS` = 1 · `NVIDIA_L4_GPUS` = 1 · `NVIDIA_T4_GPUS` = 1             |
| VM           | L4 in `us-central1-a`, Ollama + `qwen3:8b` installed; stopped when not in use    |
| Static IP    | `34.55.1.116`                                                                    |
| Data bucket  | `mise-en-science-data-cs6120` (us-east1)                                         |
| Budget alert | $40, alerts at 50% / 90% — [ ] set up (owner only: Zichen)                       |

**GCP rules:** stop the VM whenever not in use; every teammate's usage spends the same $50; one GPU VM at a time (delete before switching L4 ↔ T4); on-demand, not Spot, on demo day. **L4 stockouts are real** (a, b, c all failed before a retry succeeded in a, and a stopped VM releases its GPU): on 12/7 start the VM in the morning and keep it running (~$7); keep a machine image so the VM can be recreated in another zone or on a T4 with the same IP.

### Working rules

- Never commit `data/`. Never run `europepmc.py --refresh` unless the team decides to update the corpus.
- **Chunk IDs frozen from 12/4.** Any change to chunking needs team agreement, because gold labels depend on it.
- One branch per task → pull request → another teammate checks before merge. Run the tests (`python -m pytest`) and a quick end-to-end question before committing; run state-changing commands (checkout, mv) one group at a time.
- Only Zichen edits DECISIONS.md. Change §8 only by team agreement.

## 13. Open questions

- Gold matching at document level (any chunk from the same SA answer / paper counts) — proposed to Chen, not confirmed.
- Prompt polish: the model writes the label text ("the OFFICIAL GUIDANCE recommends") and once attached "for medium rare" to USDA's 145 °F; add "name the source (e.g. USDA), don't write the labels".
- Slot sizes (1 official, 2 peer-reviewed) and `TOP_K = 6`: tune in eval (prompt length drives first-token latency).
- BM25 stemming: ablation only if time.
- App image size: CUDA torch pulls several GB; CPU-only torch would do for query embedding.
- Add-ons: none started; decide Saturday based on eval.

## 14. Decision log (newest first)

| Date       | Decision                                                                                                                                                                     | Why                                                                                                                             |
| ---------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------- |
| 2026-12-04 | Index rebuilt on final chunks (84,871; 0 over 512 tokens); chunk IDs frozen; Chen starts gold                                                                                | Chen's v2 chunker merged                                                                                                        |
| 2026-12-03 | Chen's v2: `section` canonical labels; tables under Methods excluded; nested back matter mostly excluded (≈ 0.26% residual accepted)                                         | UI shows "title · section"; eval breaks down by section; more exclusion rules not worth it                                      |
| 2026-12-03 | PMC chunking keeps every titled section except Methods / back matter (not only keyword sections); tables are their own chunks                                                | Most-cited papers are often reviews without IMRaD headings                                                                      |
| 2026-12-03 | Token-budget paragraph packing for all sources (body ≤ 400, chunk ≤ 512 tokens) replaces word windows                                                                        | Word windows: 42 SA chunks over 512 (max 709); packing: 0                                                                       |
| 2026-12-03 | Safety rule: regex detection; forced official chunk via filtered search; official first; authority labels; safety note after the question; `missing_official_citation` check | Case 4: with the official chunk at [6] the model ignored it; with the rule it states USDA 145 °F first, then the culinary range |
| 2026-12-03 | Source slots (1 official, 2 peer-reviewed) from the candidate pool only; per-document cap kept                                                                               | All three retrieval modes returned 6/6 community chunks; official guidance sat at dense rank 31                                 |
| 2026-12-03 | Hybrid retrieval: dense + BM25 top-50 each, RRF k = 60; `mode` switch for ablations                                                                                          | Lexical and semantic matches complement each other (e.g. "brown" vs "browning")                                                 |
| 2026-12-03 | No BM25 stemming for now                                                                                                                                                     | The official chunk lacked "steak" / "rare" entirely: vocabulary mismatch, not word forms                                        |
| 2026-12-03 | Answers < 150 words, `num_predict` 400; `first_token` added to `latency_ms`                                                                                                  | Uncapped answers ran 900+ tokens (22 s on L4); capped ~160 tokens (4.75 s)                                                      |
| 2026-12-03 | `answer_stream()` events (citations → tokens → done); UI replaces streamed text with the checked answer; citations carry `title`, `section`, `license`                       | Streaming and verification coexist                                                                                              |
| 2026-12-03 | Serving: `OLLAMA_KEEP_ALIVE=-1`, `OLLAMA_CONTEXT_LENGTH=8192`, warm-up with a full real question                                                                             | L4 cold start 62 s + 38 s                                                                                                       |
| 2026-12-03 | Bucket stays in us-east1 (docs corrected)                                                                                                                                    | Bucket location can't change; cross-region cost is cents                                                                        |
| 2026-12-03 | Demo day: VM up in the morning and kept on; machine image as fallback                                                                                                        | L4 stockouts in all three zones                                                                                                 |
| 2026-12-02 | Roles: Chen = Data & Eval (incl. all chunking), Xin = Infra & App                                                                                                            | Decided together                                                                                                                |
| 2026-12-02 | mmmvp first, then upgrade stage by stage                                                                                                                                     | Surface integration problems on day one                                                                                         |
| 2026-12-02 | Eval targets: 2 hard + latency; soft recall@5 ≥ 0.7, faithfulness ≥ 90%; relaxable with a §14 record                                                                         | Karl gave no number; rigor matters more                                                                                         |
| 2026-12-02 | Official data hosting in GCS; index rebuilt on the VM from `chunks.jsonl`; Qdrant local mode for development                                                                 | Reproducible; no large artifacts                                                                                                |
| 2026-12-02 | Seasoned Advice chunked per answer with question prefix                                                                                                                      | 512-token limit; answer-level citations                                                                                         |
| 2026-12-02 | `chunks.jsonl` written only after validation                                                                                                                                 | Teammates depend on the file                                                                                                    |
| 2026-12-02 | `ingest/chunking.py` instead of `chunk.py`                                                                                                                                   | `chunk` is a stdlib module                                                                                                      |
| 2026-12-02 | Accept 1,183 / 1,185 papers                                                                                                                                                  | 2 consistently return HTTP 500                                                                                                  |
| 2026-12-01 | Europe PMC two-stage build: committed manifest + download                                                                                                                    | Reproducible corpus as the literature grows                                                                                     |
| 2026-12-01 | Queries: `TITLE_ABS:` / `TITLE:` restriction, citation sort, exclusions, 300 cap                                                                                             | Full-text matching and word-sense ambiguity ("dressing", "broth", "egg yolk")                                                   |
| 2026-12-01 | Seasoned Advice from the community mirror, snapshot 2025-12-31; license per post                                                                                             | Official dump needs a login                                                                                                     |
| 2026-12-01 | Static IP `34.55.1.116`; project `cs6120-nlp-2026`, us-central1, L4 / T4 fallback; one shared project                                                                        | Endpoint on the slide must not change; quota and credits live here                                                              |
| 2026-12-01 | Pitch 1 minute; data scale ~1,000 papers approved                                                                                                                            | Karl                                                                                                                            |
| 2026-12-01 | No agent framework; LangChain allowed selectively                                                                                                                            | Fixed pipeline                                                                                                                  |
| 2026-12-01 | Number verifier is MVP; no query-rewrite call; `source_type` + authority badges                                                                                              | Karl's feedback                                                                                                                 |
| 2026-11-16 | Team of three                                                                                                                                                                | Yun Xin and Zhaoming Chen joined                                                                                                |
| 2026-11-09 | Four pillars; Europe PMC + Seasoned Advice + USDA/FDA; no copyrighted books                                                                                                  | Licensing, reproducibility, scale                                                                                               |
