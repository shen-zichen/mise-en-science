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
- [ ] Database ≥ 10k entries (we satisfy both readings: documents and chunks)
- [ ] LLMs entirely local (GCP or bare metal); no external LLM APIs
- [ ] Clickable citations to the source article and passage
- [ ] Systems diagram in the writeup
- [ ] Code entirely written by us + models we serve
- [ ] Docker containerization; README.md with setup and run steps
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
OFFLINE (once):  sources → parse + chunk (~300 words) → embed (bge-base-en-v1.5) + BM25 index → Qdrant
ONLINE (per question):  Streamlit → hybrid retrieval (BM25 + dense, RRF → top 20)
                        → [add-on] rerank to top 5 → Qwen3-8B (4-bit, Ollama) → number verifier → UI
```

| Component         | Choice                                                                                           | Why                                                            |
| ----------------- | ------------------------------------------------------------------------------------------------ | -------------------------------------------------------------- |
| Embeddings        | `bge-base-en-v1.5` (768-dim)                                                                     | Small, strong English retrieval, local                         |
| Keyword search    | BM25                                                                                             | Exact terms ("Maillard", "trimethylamine")                     |
| Merge             | Reciprocal rank fusion (RRF), own code                                                           | Simple, explainable in the writeup                             |
| Vector DB         | Qdrant (Docker)                                                                                  | Separate service; scaling story                                |
| Reranker (add-on) | `bge-reranker-base`, top 20 → 5                                                                  | Accurate, run only on candidates                               |
| Generator         | Qwen3-8B, 4-bit, Ollama                                                                          | Fits one GPU; vLLM = scaling path                              |
| Orchestration     | Plain Python; LangChain allowed selectively (splitters, Qdrant client, Ollama calls)             | Keep merge, citation mapping, and the verifier in our own code |
| UI                | Streamlit                                                                                        | Course default                                                 |
| Deploy            | Docker Compose (app + qdrant + ollama) on a GCP L4 VM (us-central1) with static IP `34.55.1.116` | Public endpoint for grading                                    |

## 7. Data

| Source                                                                                                                           | Role                               | Target scale                                                                               | `source_type`   | License                                                                                   |
| -------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------- | ------------------------------------------------------------------------------------------ | --------------- | ----------------------------------------------------------------------------------------- |
| Europe PMC open-access full text (REST API, `OPEN_ACCESS:Y AND HAS_FT:Y`, JATS XML)                                              | Mechanisms, measured ratios        | ~1,000 papers (~250 per pillar) → ~15–25k passages (approved by Karl); ~3,000 only if time | `peer_reviewed` | Per article (CC BY family); store it                                                      |
| Seasoned Advice (Cooking Stack Exchange data dump, `Posts.xml`; community archive.org mirror, snapshot `stackexchange_20251231`) | Kitchen language ↔ science         | All answered questions; one question + top answers per chunk (≤ ~28k chunks)               | `community`     | Per post (CC BY-SA, version varies by post date); read from `ContentLicense`; attribution |
| USDA FSIS / FDA pages (manual URL list)                                                                                          | Safe temperatures, curing, canning | Dozens of pages                                                                            | `official`      | Public domain                                                                             |

Seasoned Advice snapshot 2025-12-31: 94,694 rows (28,069 questions, 65,983 answers). Downloaded by `ingest/download_seasoned_advice.sh`.

**Raw Europe PMC hits (Nov 9, draft queries, before food filters):** Salt 1,724 · Protein 3,353 · Dough 8,931 · Emulsions 22,023. The last two are noisy (celiac papers; lab "broth"/"stock solution").

**Draft queries (add food anchors; re-check counts before downloading):**

```text
Salt:      (brining OR "dry salting" OR marination OR pickling) AND (meat OR pork OR chicken OR vegetable) AND (food OR cooking) AND OPEN_ACCESS:Y AND HAS_FT:Y
Protein:   ("Maillard reaction" OR searing OR "meat browning") AND (meat OR beef OR steak) AND (food OR cooking) AND OPEN_ACCESS:Y AND HAS_FT:Y
Dough:     (gluten OR "bread dough" OR "dough rheology") AND (hydration OR fermentation) AND (bread OR baking) AND OPEN_ACCESS:Y AND HAS_FT:Y
Emulsions: ((emulsion AND (sauce OR mayonnaise OR dressing)) OR (gelatin AND ("bone broth" OR "meat broth" OR soup))) AND (food OR cooking) AND OPEN_ACCESS:Y AND HAS_FT:Y
```

**Chunking:** keep abstract, results, discussion; drop references and methods boilerplate; ~300 words, ~50 overlap, respect section boundaries. Seasoned Advice: one question + its top answers per chunk.

**Hosting:** raw and processed data are gitignored. Processed data on Google Drive or GCS; the repo has download + rebuild scripts.

## 8. Interfaces (frozen; change only by team agreement)

```python
# Chunk — one JSON object per line in data/chunks.jsonl
{"id": "pmc123_s4_c2", "text": "...", "source_url": "...", "title": "...",
 "section": "results", "source_type": "peer_reviewed",  # official | peer_reviewed | community
 "pillar": "salt", "license": "CC BY 4.0"}

# Retrieval
retrieve(question: str, k: int = 5) -> list[dict]   # chunk dicts + "score"

# Answer — what the UI renders
{"answer": "... [1] ... [2]",
 "citations": [{"n": 1, "chunk_id": "...", "url": "...", "source_type": "official", "passage": "..."}],
 "flags": ["unverified_number"],
 "quip": "...",
 "latency_ms": {"retrieve": 0, "rerank": 0, "generate": 0}}
```

## 9. Repo layout

```text
mise-en-science/
├── README.md
├── DECISIONS.md
├── docker-compose.yml
├── .env.example
├── ingest/        # europepmc.py, seasoned_advice.py, usda.py, chunk.py
├── retrieval/     # index.py, bm25.py, retrieve.py
├── generation/    # prompt.py, answer.py, verify.py
├── app/           # streamlit_app.py
├── eval/          # gold.jsonl, run_eval.py
├── docker/        # Dockerfiles, entrypoint scripts
└── data/          # gitignored
```

## 10. Roles and timeline

| Role        | Owner  | Owns                                                                                           |
| ----------- | ------ | ---------------------------------------------------------------------------------------------- |
| Core NLP    | Zichen | Retrieval, generation, verifier, add-ons; writeup Intro / Approach / Conclusions; the slide    |
| Data & Eval | TBD    | Eval set, eval script, EDA figures, data hosting; writeup Data / Results                       |
| Infra & App | TBD    | Streamlit, Docker Compose, GCP VM, Ollama serving, latency logging, README; writeup Deployment |
| Everyone    | —      | ~25 gold questions each; demo                                                                  |

**Adjusted plan (teammates unavailable Tue–Wed):**

| Day      | Who    | Work                                                                                                                                                                                                                  |
| -------- | ------ | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Tue 12/1 | Zichen | Repo ✅; GCP quota check ✅ (already sufficient) + static IP ✅; download Seasoned Advice dump; Europe PMC ingest + chunk → `data/chunks.jsonl`                                                                       |
| Wed 12/2 | Zichen | Embeddings + Qdrant + BM25; `retrieve()`; crude generation so a cited answer works on the laptop                                                                                                                      |
| Thu 12/3 | All    | Zichen adds teammates to GCP project (IAM). Infra: UI + Docker on `retrieve()`; create the L4 VM and attach the static IP. Data & Eval: eval set + EDA. Zichen: real generation + number verifier. **MVP end to end** |
| Fri 12/4 | All    | Add-ons; eval script; deploy to GCP                                                                                                                                                                                   |
| Sat 12/5 | All    | Eval runs, fixes, README tested by a teammate, writeup draft                                                                                                                                                          |
| Sun 12/6 | All    | Code freeze at noon; writeup + slide final; submit Gradescope                                                                                                                                                         |
| Mon 12/7 | All    | VM up 3:30 pm; smoke test; live grading 4–7 pm; stop the VM                                                                                                                                                           |

## 11. Evaluation plan

- Gold set: ~75 questions (25 per person), each labeled with correct chunk IDs; include safety and conflict questions.
- Retrieval: recall@5, MRR. Baseline: dense-only, no rerank.
- Generation: citation accuracy, hand-graded faithfulness on ~30 answers, unverified-number rate. Baseline: same LLM without retrieval.
- System: latency p50 / p95 per stage; target first token ~1 s, full answer < 10 s.

## 12. Environment notes

- **Explorer HPC:** course folder `/courses/CS6120.202710/students/<USER>`. Ollama fell back to CPU on the P100 node in Lab 7 (driver 545 too old), so use Explorer only for PyTorch embedding; check `torch.cuda.is_available()` first.
- **Dev LLM:** Ollama + `qwen3:8b` on the Mac.

### GCP (set up 2026-12-01)

| Item         | Value                                                                                         |
| ------------ | --------------------------------------------------------------------------------------------- |
| Project      | `cs6120-nlp-2026` (Zichen's; one shared project for the team, teammates added via IAM on Thu) |
| Credits      | $50 one-time, any service, valid until Sep 1, 2027 (100% remaining on 12/1)                   |
| Region       | `us-central1`; L4 available in zones a, b, c                                                  |
| GPU quota    | `GPUS_ALL_REGIONS` = 1 · `NVIDIA_L4_GPUS` = 1 · `NVIDIA_T4_GPUS` = 1 (no requests needed)     |
| GPU plan     | L4 (g2-standard-4, 24 GB VRAM) primary; T4 (16 GB) fallback                                   |
| Static IP    | `34.55.1.116` (name `mise-en-science-ip`, regional, us-central1)                              |
| Budget alert | $40, alerts at 50% / 90% — [ ] set up                                                         |

**Rules:**

- **Stop the VM whenever not in use.** Disk and the static IP still bill while stopped (small).
- Global GPU quota is 1: **only one GPU VM can exist at a time**. To switch L4 ↔ T4, delete the old VM (stopping is not enough).
- On-demand VM, not Spot, on demo day (Spot can be preempted mid-grading).
- The static IP is regional: the VM must be in `us-central1` (any zone). If one zone is out of L4s, try another zone; the IP stays the same.
- Use Cloud Shell for `gcloud`; use `--format="csv[no-heading](...)"` so output stays one row per line.

## 13. Open questions

- Which teammate takes Data & Eval vs Infra & App?

## 14. Decision log (newest first)

| Date       | Decision                                                                                              | Why                                                                                                  |
| ---------- | ----------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------- |
| 2026-12-01 | Seasoned Advice from the community archive.org mirror, snapshot 2025-12-31; license read per post     | Official dump needs a login (not scriptable); a pinned snapshot keeps the corpus reproducible        |
| 2026-12-01 | Static IP `34.55.1.116` reserved in us-central1                                                       | Endpoint on the slide must never change; requirements are graded from the slide                      |
| 2026-12-01 | GCP project `cs6120-nlp-2026`, region us-central1, L4 primary / T4 fallback; quota already sufficient | Credits on this billing account; L4 in 3 zones; 24 GB VRAM headroom                                  |
| 2026-12-01 | One shared GCP project; teammates added via IAM Thu                                                   | One VM, one IP, one bill; global GPU quota is 1                                                      |
| 2026-12-01 | Pitch is 1 minute                                                                                     | Confirmed by Karl (project page said ≤ 3 min)                                                        |
| 2026-12-01 | Data scale fixed at ~1,000 papers (~15–25k passages) + Seasoned Advice + USDA/FDA                     | Approved by Karl; closes the 10k vs 100k question (template's 100k is guidance, rubric's bar is 10k) |
| 2026-12-01 | Zichen does ingest + retrieval Tue–Wed; others join Thu                                               | Teammates unavailable Tue–Wed                                                                        |
| 2026-12-01 | No agent framework or graph orchestration; LangChain allowed selectively                              | Fixed pipeline; keep graded logic in our own code                                                    |
| 2026-12-01 | Programmatic number verifier is MVP, not an add-on                                                    | Karl's feedback; rubric "Accuracy" criterion                                                         |
| 2026-12-01 | No query-rewrite LLM call in MVP                                                                      | Latency budget < 10 s                                                                                |
| 2026-12-01 | `source_type` field + authority badges                                                                | Karl's feedback                                                                                      |
| 2026-11-16 | Team of three                                                                                         | Yun Xin and Zhaoming Chen joined                                                                     |
| 2026-11-09 | Four pillars; Europe PMC + Seasoned Advice + USDA/FDA; no copyrighted books                           | Licensing, reproducibility, scale                                                                    |
