# DECISIONS.md — Mise en Science

Single source of truth for the team. Update it whenever a decision changes. Newest log entries first.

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

- [ ] Front end (Streamlit)
- [x] Database ≥ 10k entries: Seasoned Advice alone gives 50,479 chunks; Europe PMC chunks added on top (we satisfy both readings: documents and chunks)
- [ ] LLMs entirely local (GCP or bare metal); no external LLM APIs
- [ ] Clickable citations to the source article and passage
- [ ] Systems diagram in the writeup
- [ ] Code entirely written by us + models we serve
- [ ] Docker containerization; README.md with setup and run steps (README setup + data steps done; Docker pending)
- [ ] Public endpoint reachable during live grading (an IP is fine). Static IP reserved: `34.55.1.116`; port set at deploy
- [ ] Writeup PDF in the course LaTeX template, with a contributions section
- [ ] One slide in the master deck (name, team, background, data sources, GitHub + endpoint links, example queries); **1-minute pitch** (confirmed by Karl; overrides the project page's "≤ 3 minutes")

**Gradescope:** Q1 (40 pts) = slide link. Q2 (60 pts) = repo link + PDF writeup. Requirements are checked against the slide, so the endpoint on the slide must be correct.

## 4. Scope

**Four pillars:** Salt & Water (brining, marinating, pickling) · Heat & Protein (Maillard, searing, doneness) · Doughs (hydration, gluten, fermentation) · Emulsions & Stocks (pan sauces, mayonnaise, gelatin-rich broths).

| Level                 | Contents                                                                                                                                                                                                |
| --------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **MVP (must)**        | Ingest + chunk with metadata; hybrid retrieval (BM25 + dense); local LLM answer with `[n]` citations; programmatic number verifier; source-authority badges; Streamlit UI; Docker Compose; GCP endpoint |
| **Add-ons (if time)** | Cross-encoder reranker; conflict flag; ratio calculator; humor slider                                                                                                                                   |
| **Out of scope**      | Training or fine-tuning; non-English Q&A; copyrighted books; any hosted LLM API; agent frameworks / graph orchestration (this is a fixed pipeline, not an agent)                                        |

**Cut order if behind:** humor → conflict flag → calculator → reranker.
**Never cut:** citations, number verifier, evaluation, deployment.

## 5. Karl's feedback → decisions

| Karl said                                                                     | Decision                                                                                                                                  |
| ----------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------- |
| 8B quantized models ignore prompt-only guardrails                             | Enforce in code: regex every number in the answer and require it to appear in a retrieved chunk or calculator output; otherwise flag it   |
| MVP first; rewrite + rerank + 2 passes may breach 10 s; check VRAM            | No query-rewrite LLM call in the MVP; humor (if any) inside the same generation call; stream tokens; measure VRAM on the GCP GPU on day 1 |
| Show source authority when flagging conflicts                                 | Every chunk has `source_type`; UI badge per citation: Official > Peer-reviewed > Community; safety questions must cite an Official source |
| Data plan LGTM (~1,000 papers, ~15–25k passages + Seasoned Advice + USDA/FDA) | Data scale fixed at that level; scaling up is optional, not required                                                                      |
| Pitch is 1 minute                                                             | Slide and rehearsal target 1 minute                                                                                                       |

## 6. Architecture

```
OFFLINE (once):  sources → parse + chunk → embed (bge-base-en-v1.5) + BM25 index → Qdrant
ONLINE (per question):  Streamlit → hybrid retrieval (BM25 + dense, RRF → top 20)
                        → [add-on] rerank to top 5 → Qwen3-8B (4-bit, Ollama) → number verifier → UI
```

| Component         | Choice                                                                                           | Why                                                                             |
| ----------------- | ------------------------------------------------------------------------------------------------ | ------------------------------------------------------------------------------- |
| Embeddings        | `bge-base-en-v1.5` (768-dim, **max 512 tokens**)                                                 | Small, strong English retrieval, local. The token limit drives chunk sizes (§7) |
| Keyword search    | BM25                                                                                             | Exact terms ("Maillard", "trimethylamine")                                      |
| Merge             | Reciprocal rank fusion (RRF), own code                                                           | Simple, explainable in the writeup                                              |
| Diversity         | At most 2 chunks per source document (paper or SA question) in the final top-k                   | SA chunks of one question share a prefix and would otherwise crowd the top-k    |
| Vector DB         | Qdrant (Docker)                                                                                  | Separate service; scaling story                                                 |
| Reranker (add-on) | `bge-reranker-base`, top 20 → 5                                                                  | Accurate, run only on candidates                                                |
| Generator         | Qwen3-8B, 4-bit, Ollama                                                                          | Fits one GPU; vLLM = scaling path                                               |
| Orchestration     | Plain Python; LangChain allowed selectively (splitters, Qdrant client, Ollama calls)             | Keep merge, citation mapping, and the verifier in our own code                  |
| UI                | Streamlit                                                                                        | Course default                                                                  |
| Deploy            | Docker Compose (app + qdrant + ollama) on a GCP L4 VM (us-central1) with static IP `34.55.1.116` | Public endpoint for grading                                                     |

## 7. Data

| Source                                                                                                                           | Role                               | Scale                                                                                                                                                  | `source_type`   | License                                                                                   |
| -------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------ | --------------- | ----------------------------------------------------------------------------------------- |
| Europe PMC open-access full text (REST API, JATS XML; operated by EMBL-EBI)                                                      | Mechanisms, measured ratios        | Manifest 1,185 papers (Salt 300 · Protein 285 · Dough 300 · Emulsions 300); **1,183 retrieved** (PMC10194058, PMC9546297 consistently return HTTP 500) | `peer_reviewed` | Per article (mostly CC BY family; some BY-NC-ND); stored per chunk                        |
| Seasoned Advice (Cooking Stack Exchange data dump, `Posts.xml`; community archive.org mirror, snapshot `stackexchange_20251231`) | Kitchen language ↔ science         | 94,694 rows (28,069 questions, 65,983 answers) → 39,847 picked answers → **50,479 chunks**                                                             | `community`     | Per post (CC BY-SA, version varies by post date); read from `ContentLicense`; attribution |
| USDA FSIS / FDA pages (manual URL list)                                                                                          | Safe temperatures, curing, canning | Dozens of pages                                                                                                                                        | `official`      | Public domain                                                                             |

### Europe PMC corpus definition

- Queries: **`ingest/queries.yaml`** (exact strings; quote them in the writeup). Topic terms restricted to `TITLE_ABS:`; technique terms restricted to `TITLE:` for Salt and Emulsions; exclusion lists for recurring off-topic clusters (cultured / 3D-printed meat, animal science, gluten-free / celiac, wound dressings, hydrogels).
- Ranking: `sort = CITED desc`, at most 300 papers per pillar. A paper matching several pillars goes to the **first pillar in config order**.
- Two-stage build (`ingest/europepmc.py`): `--refresh` runs the queries and writes **`ingest/manifest_europepmc.csv` (committed)**; the default run downloads full text for exactly the manifest's papers. **Do not refresh to reproduce results.**
- Known residual noise: a few % off-topic papers (e.g. health epidemiology, pharma emulsions); see the random-sample printout. Doughs excludes gluten-free work by design.

### Chunking (`ingest/chunking.py`)

| Source          | Unit                                                                                                                                                                         | Size                                                                                   | ID                                                         | `source_url`                                     |
| --------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------- | ---------------------------------------------------------- | ------------------------------------------------ |
| Seasoned Advice | Question title + first 60 words of the question + **one answer window**. Answers: score ≥ 1, top 2 by score, plus the accepted answer if score ≥ 0                           | Answer windows 220 words, 40 overlap (≈ 300 words per chunk incl. prefix; longest 313) | `sa_{answerId}_c{n}`                                       | `https://cooking.stackexchange.com/a/{answerId}` |
| Europe PMC      | Sections kept: **Abstract, Introduction, Results, Discussion, Conclusion** (matched by keyword in the section title, e.g. "result", "discuss"); dropped: Methods, References | 300 words, 50 overlap                                                                  | `{pmcid}_{section}_c{n}` (final format set in the chunker) | `https://europepmc.org/article/PMC/{pmcid}`      |

- SA `pillar` comes from tags via `TAG_PILLARS` (first match wins; otherwise `general`). SA pillar split: general 37,691 · protein 4,933 · dough 4,010 · emulsions 2,476 · salt 1,369.
- `validate_chunks()` refuses to write the file if any chunk breaks the §8 schema, has empty text, or duplicates an ID.
- Balance note: community chunks will outnumber peer-reviewed chunks; measure the effect in eval before adding per-source quotas.

**Hosting:** raw and processed data are gitignored. Today: `chunks.jsonl` shared via the team Google Drive folder. Before submission: download script from Drive or GCS in the repo.

## 8. Interfaces (frozen; change only by team agreement)

```python
# Chunk — one JSON object per line in data/chunks.jsonl
{"id": "sa_6886_c0", "text": "...", "source_url": "...", "title": "...",
 "section": "answer", "source_type": "community",  # official | peer_reviewed | community
 "pillar": "protein", "license": "CC BY-SA 2.5"}

# Retrieval
retrieve(question: str, k: int = 5) -> list[dict]   # chunk dicts + "score"

# Answer — what the UI renders
{"answer": "... [1] ... [2]",
 "citations": [{"n": 1, "chunk_id": "...", "url": "...", "source_type": "official", "passage": "..."}],
 "flags": ["unverified_number"],
 "quip": "...",
 "latency_ms": {"retrieve": 0, "rerank": 0, "generate": 0}}

# Gold question — one JSON object per line in eval/gold.jsonl (PROPOSED; freeze on 12/2)
{"qid": "g001", "question": "...", "gold_chunk_ids": ["sa_12345_c0"],
 "pillar": "salt", "type": "normal",   # normal | safety | conflict
 "author": "xin"}
```

`pillar` values: `salt` · `protein` · `dough` · `emulsions` · `general`.

## 9. Repo layout

```text
mise-en-science/
├── README.md
├── DECISIONS.md
├── requirements.txt              # pinned (uv pip freeze)
├── .python-version               # 3.12
├── docker-compose.yml            # pending
├── .env.example                  # pending
├── ingest/
│   ├── download_seasoned_advice.sh
│   ├── queries.yaml              # Europe PMC pillar queries
│   ├── manifest_europepmc.csv    # the exact corpus papers (committed)
│   ├── europepmc.py              # manifest (--refresh) + full-text download
│   └── chunking.py               # raw sources → data/chunks.jsonl  (not chunk.py: shadows a stdlib module)
├── retrieval/     # index.py, bm25.py, retrieve.py
├── generation/    # prompt.py, answer.py, verify.py
├── app/           # streamlit_app.py
├── eval/          # gold.jsonl, run_eval.py
├── docker/        # Dockerfiles, entrypoint scripts
└── data/          # gitignored
```

## 10. Roles and timeline

| Role        | Owner             | Owns                                                                                                          |
| ----------- | ----------------- | ------------------------------------------------------------------------------------------------------------- |
| Core NLP    | Zichen            | Ingest, chunking, retrieval, generation, verifier, add-ons; writeup Intro / Approach / Conclusions; the slide |
| Data & Eval | TBD (decide 12/2) | Eval set, eval script, EDA figures, data hosting; writeup Data / Results                                      |
| Infra & App | TBD (decide 12/2) | Streamlit, Docker Compose, GCP VM, Ollama serving, latency logging, README; writeup Deployment                |
| Everyone    | —                 | ~25 gold questions each; demo                                                                                 |

| Day      | Who                            | Work                                                                                                                                                                                                                                  |
| -------- | ------------------------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Tue 12/1 | Zichen                         | ✅ Repo, env, GCP quota + static IP; ✅ Seasoned Advice download; ✅ Europe PMC queries locked, manifest, full-text download (1,183 / 1,185)                                                                                          |
| Wed 12/2 | Zichen                         | ✅ SA chunks (50,479) + validated `chunks.jsonl`; ✅ README setup. Tonight: Europe PMC chunker → regenerate `chunks.jsonl`; then embeddings + BM25 + Qdrant if time                                                                   |
| Wed 12/2 | Teammates (joined a day early) | Setup via README; roles; freeze gold format. Infra: Streamlit on a **fake `retrieve()`** (§8 format), Docker Compose skeleton, GCP VM + Qwen3-8B + VRAM / tokens-per-second check, stop VM. Data & Eval: first SA gold questions, EDA |
| Thu 12/3 | All                            | Zichen: real `retrieve()` + generation + number verifier → plug into UI. **MVP end to end (target: Thu evening)**                                                                                                                     |
| Fri 12/4 | All                            | Add-ons; eval script; deploy to GCP                                                                                                                                                                                                   |
| Sat 12/5 | All                            | Eval runs, fixes, README tested by a teammate, writeup draft                                                                                                                                                                          |
| Sun 12/6 | All                            | Code freeze at noon; writeup + slide final; repo → public (or add Karl + TAs); submit Gradescope                                                                                                                                      |
| Mon 12/7 | All                            | VM up 3:30 pm; smoke test; live grading 4–7 pm; stop the VM                                                                                                                                                                           |

## 11. Evaluation plan

- Gold set: ~75 questions (25 per person) in `eval/gold.jsonl` (§8 format), each labeled with correct chunk IDs; include `safety` and `conflict` questions. SA chunk IDs are stable, so SA questions can be written before paper chunks exist.
- Retrieval: recall@5, MRR. Baseline: dense-only, no rerank.
- Generation: citation accuracy, hand-graded faithfulness on ~30 answers, unverified-number rate. Baseline: same LLM without retrieval.
- System: latency p50 / p95 per stage; target first token ~1 s, full answer < 10 s.
- Also report: retrieval breakdown by `source_type` (community vs peer-reviewed balance) and by `pillar`.

## 12. Environment notes

- **Explorer HPC:** course folder `/courses/CS6120.202710/students/<USER>`. Ollama fell back to CPU on the P100 node in Lab 7 (driver 545 too old), so use Explorer only for PyTorch embedding; check `torch.cuda.is_available()` first.
- **Dev LLM:** Ollama + `qwen3:8b` on the Mac.
- **Local setup:** see README (Homebrew → `uv` + `sevenzip` → `uv venv` → `uv pip install -r requirements.txt`).

### GCP (set up 2026-12-01)

| Item         | Value                                                                                  |
| ------------ | -------------------------------------------------------------------------------------- |
| Project      | `cs6120-nlp-2026` (Zichen's; one shared project for the team, teammates added via IAM) |
| Credits      | $50 one-time, any service, valid until Sep 1, 2027                                     |
| Region       | `us-central1`; L4 available in zones a, b, c                                           |
| GPU quota    | `GPUS_ALL_REGIONS` = 1 · `NVIDIA_L4_GPUS` = 1 · `NVIDIA_T4_GPUS` = 1                   |
| GPU plan     | L4 (g2-standard-4, 24 GB VRAM) primary; T4 (16 GB) fallback                            |
| Static IP    | `34.55.1.116` (name `mise-en-science-ip`, regional, us-central1)                       |
| Budget alert | $40, alerts at 50% / 90% — [ ] set up                                                  |

**GCP rules:** stop the VM whenever not in use (disk and the static IP still bill while stopped, a little); only one GPU VM can exist at a time (global quota 1), so delete before switching L4 ↔ T4; on-demand, not Spot, on demo day; VM must be in `us-central1`; in Cloud Shell use `--format="csv[no-heading](...)"`.

### Working rules

- Never commit `data/`. Never run `europepmc.py --refresh` unless the team decides to update the corpus (then commit the new manifest).
- Work in your own folder (`app/`, `eval/`, `retrieval/`) and `git pull` often.
- Code is written by the team: Copilot inline completions off. Disclose AI assistance in the writeup's contributions section; confirm the AI-use policy with Karl or a TA.
- Change §8 only by team agreement.

## 13. Open questions

- Which teammate takes Data & Eval vs Infra & App? (decide 12/2)
- Freeze the gold question format (§8, proposed).
- Final Europe PMC chunk ID format (`{pmcid}_{section}_c{n}`?), set when the chunker is written.
- Does community-chunk volume crowd out peer-reviewed results? Measure in eval; per-source quotas in `retrieve()` if needed.

## 14. Decision log (newest first)

| Date       | Decision                                                                                                                                               | Why                                                                                                                                                           |
| ---------- | ------------------------------------------------------------------------------------------------------------------------------------------------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 2026-12-02 | Europe PMC chunks keep Abstract, Introduction, Results, Discussion, Conclusion (was: abstract, results, discussion); section titles matched by keyword | Introductions carry the mechanism background a "why" assistant needs; the old rule gave ~6 chunks/paper (~7k total), well under the ~15–25k passages approved |
| 2026-12-02 | `retrieve()` will cap results at 2 chunks per source document                                                                                          | SA chunks of one question share a title + excerpt prefix and would crowd the top-k                                                                            |
| 2026-12-02 | Seasoned Advice chunked per answer (title + 60-word excerpt + one 220/40 answer window), not per question                                              | Fits bge-base's 512-token limit; each citation links to the exact answer                                                                                      |
| 2026-12-02 | SA answers: score ≥ 1, top 2, plus accepted answer (score ≥ 0); pillar from tags, else `general`                                                       | Quality filter; §8 needs one pillar per chunk                                                                                                                 |
| 2026-12-02 | `chunks.jsonl` written only after schema / empty-text / duplicate-ID validation                                                                        | Teammates depend on the file; fail loudly instead of shipping bad chunks                                                                                      |
| 2026-12-02 | `ingest/chunking.py` instead of `chunk.py`                                                                                                             | `chunk` is a Python 3.12 stdlib module; ours would shadow it                                                                                                  |
| 2026-12-02 | Teammates join Wed instead of Thu; UI built on a fake `retrieve()`                                                                                     | Parallel work against the frozen §8 interface                                                                                                                 |
| 2026-12-02 | Accept 1,183 / 1,185 papers                                                                                                                            | The 2 missing return HTTP 500 consistently (server-side)                                                                                                      |
| 2026-12-01 | Europe PMC two-stage build: committed manifest + download                                                                                              | Reproducible corpus and stable chunk IDs as the literature grows                                                                                              |
| 2026-12-01 | Queries: `TITLE_ABS:` / `TITLE:` field restriction, citation sort, exclusions, 300 cap; locked in `queries.yaml`                                       | Default full-text search matched papers that mention terms only in passing; word-sense ambiguity ("dressing", "broth", "egg yolk")                            |
| 2026-12-01 | Seasoned Advice from the community archive.org mirror, snapshot 2025-12-31; license read per post                                                      | Official dump needs a login (not scriptable); a pinned snapshot keeps the corpus reproducible                                                                 |
| 2026-12-01 | Static IP `34.55.1.116` reserved in us-central1                                                                                                        | Endpoint on the slide must never change; requirements are graded from the slide                                                                               |
| 2026-12-01 | GCP project `cs6120-nlp-2026`, region us-central1, L4 primary / T4 fallback; quota already sufficient                                                  | Credits on this billing account; L4 in 3 zones; 24 GB VRAM headroom                                                                                           |
| 2026-12-01 | One shared GCP project; teammates added via IAM                                                                                                        | One VM, one IP, one bill; global GPU quota is 1                                                                                                               |
| 2026-12-01 | Pitch is 1 minute                                                                                                                                      | Confirmed by Karl (project page said ≤ 3 min)                                                                                                                 |
| 2026-12-01 | Data scale fixed at ~1,000 papers (~15–25k passages) + Seasoned Advice + USDA/FDA                                                                      | Approved by Karl; closes the 10k vs 100k question (template's 100k is guidance, rubric's bar is 10k)                                                          |
| 2026-12-01 | Zichen does ingest + retrieval Tue–Wed; others join Thu                                                                                                | Teammates unavailable Tue–Wed (superseded 12/2: they joined Wed)                                                                                              |
| 2026-12-01 | No agent framework or graph orchestration; LangChain allowed selectively                                                                               | Fixed pipeline; keep graded logic in our own code                                                                                                             |
| 2026-12-01 | Programmatic number verifier is MVP, not an add-on                                                                                                     | Karl's feedback; rubric "Accuracy" criterion                                                                                                                  |
| 2026-12-01 | No query-rewrite LLM call in MVP                                                                                                                       | Latency budget < 10 s                                                                                                                                         |
| 2026-12-01 | `source_type` field + authority badges                                                                                                                 | Karl's feedback                                                                                                                                               |
| 2026-11-16 | Team of three                                                                                                                                          | Yun Xin and Zhaoming Chen joined                                                                                                                              |
| 2026-11-09 | Four pillars; Europe PMC + Seasoned Advice + USDA/FDA; no copyrighted books                                                                            | Licensing, reproducibility, scale                                                                                                                             |
