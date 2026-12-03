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

- [ ] Front end (Streamlit)
- [x] Database ≥ 10k entries: Seasoned Advice alone gives 50,479 chunks; Europe PMC and USDA/FDA chunks added on top (we satisfy both readings: documents and chunks)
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

| Level                        | Contents                                                                                                                                                                                                                                                    |
| ---------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **mmmvp (first, 12/2–12/3)** | Thinnest end-to-end path: dense-only `retrieve()` → simple prompt → Qwen3-8B via Ollama → answer with `[n]` citations → Streamlit. Every stage simplest possible; replace stages one at a time afterwards                                                   |
| **MVP (must)**               | Ingest + chunk with metadata; hybrid retrieval (BM25 + dense, RRF, per-source cap); local LLM answer with `[n]` citations; programmatic number verifier; safety rule (official source); source-authority badges; Streamlit UI; Docker Compose; GCP endpoint |
| **Add-ons (if time)**        | Cross-encoder reranker; conflict flag; ratio calculator; humor slider                                                                                                                                                                                       |
| **Out of scope**             | Training or fine-tuning; non-English Q&A; copyrighted books; any hosted LLM API; agent frameworks / graph orchestration (this is a fixed pipeline, not an agent)                                                                                            |

**Order after mmmvp:** number verifier → BM25 + RRF + per-source cap → USDA/FDA official chunks + safety rule → authority badges → eval runs → add-ons.
**Cut order if behind:** humor → conflict flag → calculator → reranker.
**Never cut:** citations, number verifier, safety rule, evaluation, deployment.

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
ONLINE (per question):  Streamlit → answer(question)
                          → retrieve(): BM25 + dense, RRF → top 20 → per-source cap → top k
                          → [add-on] rerank → Qwen3-8B (4-bit, Ollama) → number verifier → UI
```

| Component         | Choice                                                                                                                                                             | Why                                                                             |
| ----------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------ | ------------------------------------------------------------------------------- |
| Embeddings        | `bge-base-en-v1.5` (768-dim, **max 512 tokens**)                                                                                                                   | Small, strong English retrieval, local. The token limit drives chunk sizes (§7) |
| Keyword search    | BM25                                                                                                                                                               | Exact terms ("Maillard", "trimethylamine")                                      |
| Merge             | Reciprocal rank fusion (RRF), own code                                                                                                                             | Simple, explainable in the writeup                                              |
| Diversity         | At most 2 chunks per source document (paper or SA question) in the final top-k                                                                                     | SA chunks of one question share a prefix and would otherwise crowd the top-k    |
| Safety rule       | Keyword rule flags safety questions (e.g. temperature, raw, botulism, canning, "safe to eat"); flagged questions always include the best-matching `official` chunk | Hard target: safety answers cite an Official source (§11)                       |
| Vector DB         | Qdrant. **Dev: local mode** (on-disk folder, no Docker); **deploy: Qdrant container**; switched by an env variable                                                 | Same client code everywhere                                                     |
| Index build       | Rebuilt **on the GCP VM (GPU) from `chunks.jsonl`** at deploy time by an index script                                                                              | Reproducible; no large index files to host                                      |
| Reranker (add-on) | `bge-reranker-base`, top 20 → 5                                                                                                                                    | Accurate, run only on candidates                                                |
| Generator         | Qwen3-8B, 4-bit, Ollama                                                                                                                                            | Fits one GPU; vLLM = scaling path                                               |
| Orchestration     | Plain Python; LangChain allowed selectively (splitters, Qdrant client, Ollama calls)                                                                               | Keep merge, citation mapping, and the verifier in our own code                  |
| UI                | Streamlit; calls `answer()` only (§8)                                                                                                                              | Course default; one integration point                                           |
| Deploy            | Docker Compose (app + qdrant + ollama) on a GCP L4 VM (us-central1) with static IP `34.55.1.116`                                                                   | Public endpoint for grading                                                     |

## 7. Data

| Source                                                                                                                           | Role                               | Scale                                                                                                                                                  | `source_type`   | License                                                                                   | Owner                                                   |
| -------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------ | --------------- | ----------------------------------------------------------------------------------------- | ------------------------------------------------------- |
| Europe PMC open-access full text (REST API, JATS XML; operated by EMBL-EBI)                                                      | Mechanisms, measured ratios        | Manifest 1,185 papers (Salt 300 · Protein 285 · Dough 300 · Emulsions 300); **1,183 retrieved** (PMC10194058, PMC9546297 consistently return HTTP 500) | `peer_reviewed` | Per article (mostly CC BY family; some BY-NC-ND); stored per chunk                        | Download: Zichen ✅ · Chunking: Chen                    |
| Seasoned Advice (Cooking Stack Exchange data dump, `Posts.xml`; community archive.org mirror, snapshot `stackexchange_20251231`) | Kitchen language ↔ science         | 94,694 rows (28,069 questions, 65,983 answers) → 39,847 picked answers → **50,479 chunks**                                                             | `community`     | Per post (CC BY-SA, version varies by post date); read from `ContentLicense`; attribution | Zichen ✅                                               |
| USDA FSIS / FDA pages (manual URL list)                                                                                          | Safe temperatures, curing, canning | Dozens of pages                                                                                                                                        | `official`      | Public domain                                                                             | Chen (**not started**; the safety target depends on it) |

### Europe PMC corpus definition

- Queries: **`ingest/queries.yaml`** (exact strings; quote them in the writeup). Topic terms restricted to `TITLE_ABS:`; technique terms restricted to `TITLE:` for Salt and Emulsions; exclusion lists for recurring off-topic clusters (cultured / 3D-printed meat, animal science, gluten-free / celiac, wound dressings, hydrogels).
- Ranking: `sort = CITED desc`, at most 300 papers per pillar. A paper matching several pillars goes to the **first pillar in config order**.
- Two-stage build (`ingest/europepmc.py`): `--refresh` runs the queries and writes **`ingest/manifest_europepmc.csv` (committed)**; the default run downloads full text for exactly the manifest's papers. **Do not refresh to reproduce results.**
- Known residual noise: a few % off-topic papers (e.g. health epidemiology, pharma emulsions); see the random-sample printout. Doughs excludes gluten-free work by design.

### Chunking (`ingest/chunking.py`)

| Source          | Unit                                                                                                                                                                                                                                        | Size                                                                                   | ID                                                                       | `source_url`                                     |
| --------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------- | ------------------------------------------------------------------------ | ------------------------------------------------ |
| Seasoned Advice | Question title + first 60 words of the question as prefix; the answer's paragraphs (`<p>`, `<li>`, `<blockquote>`) **packed** (rule below). Answers: score ≥ 1, top 2 by score, plus the accepted answer if score ≥ 0 | Packing rule below | `sa_{answerId}_c{n}` | `https://cooking.stackexchange.com/a/{answerId}` |
| Europe PMC      | Sections kept: **Abstract, Introduction (incl. untitled opening paragraphs and "Background"), Results, Discussion, Conclusion**, matched by keyword in the section title; dropped: Methods, References, other. Paragraphs grouped by their deepest subsection; the whole abstract is one group. Prefix: paper title + section path (e.g. `3. Results > 3.2. Texture`) | Packing rule below | **`{pmcid}_s{i}_c{n}`** (`i` = section order in the paper, `n` = chunk within the section) | `https://europepmc.org/article/PMC/{pmcid}`      |
| USDA / FDA      | One page section (by HTML heading) per paragraph group; tables such as temperature charts: rule TBD (§13) | Same packing rule | Set by Chen | The page URL |

**Packing rule (all sources; `ingest/chunking.py`, Chen):**

- Inside one paragraph group, add whole paragraphs in order until the body budget is reached, then start a new chunk. A chunk never crosses a group (no crossing subsections or sections; one SA answer = one group).
- Sizes are counted in **`bge-base-en-v1.5` tokens**, not words: body budget **350**; the whole chunk incl. prefix must be **≤ 512** (bge truncates silently beyond that).
- A paragraph over the budget is split at sentence ends (regex, abbreviations such as "et al.", "e.g.", "Fig." protected); a single sentence over the budget is cut by tokens and logged.
- Overlap: none between paragraphs; **one sentence** only where one paragraph is split across two chunks.
- A chunk under 100 tokens is merged into its smaller neighbour in the same group if the result stays ≤ 450 body tokens and ≤ 512 with the prefix.
- Text extraction keeps block elements apart, keeps tables and figure captions out of the prose, and handles superscripts (cleaning rules: Chen; summary added with the chunker PR).

- `section` values for papers: `abstract` · `introduction` · `results` · `discussion` · `conclusion`. Seasoned Advice: `answer`.
- Paper `title`, `pillar`, `license`, `source_url` come from the manifest; the 2 failed papers are skipped.
- SA `pillar` comes from tags via `TAG_PILLARS` (first match wins; otherwise `general`). SA pillar split: general 37,691 · protein 4,933 · dough 4,010 · emulsions 2,476 · salt 1,369.
- `validate_chunks()` refuses to write the file if any chunk breaks the §8 schema, has empty text, duplicates an ID, or exceeds 512 bge tokens incl. prefix. SA chunk IDs are re-issued once by the packing change (no gold or index exists yet); after that they must not change when other sources are added.
- Balance note: community chunks will outnumber peer-reviewed chunks; measure the effect in eval before adding per-source quotas.

**Hosting:** raw and processed data are gitignored. **Official: GCS bucket `mise-en-science-data-cs6120` (us-central1)** in project `cs6120-nlp-2026`; `chunks.jsonl` made public-read before submission so graders can download it without access. Google Drive is a temporary channel for 12/2 only. A download script in the repo pulls from GCS.

## 8. Interfaces (frozen; change only by team agreement)

```python
# Chunk — one JSON object per line in data/chunks.jsonl
{"id": "sa_6886_c0", "text": "...", "source_url": "...", "title": "...",
 "section": "answer", "source_type": "community",  # official | peer_reviewed | community
 "pillar": "protein", "license": "CC BY-SA 2.5"}

# Retrieval — retrieval/retrieve.py (Zichen)
retrieve(question: str, k: int = 5) -> list[dict]   # chunk dicts + "score"

# Answer — generation/answer.py (Zichen); the ONLY function the UI calls
answer(question: str) -> dict                       # returns the Answer dict below

# Answer dict — what the UI renders
{"answer": "... [1] ... [2]",
 "citations": [{"n": 1, "chunk_id": "...", "url": "...", "source_type": "official", "passage": "..."}],
 "flags": ["unverified_number"],
 "quip": "...",
 "latency_ms": {"retrieve": 0, "rerank": 0, "generate": 0}}

# Gold question — one JSON object per line in eval/gold.jsonl (FROZEN 12/2)
{"qid": "g001", "question": "...", "gold_chunk_ids": ["sa_12345_c0"],
 "pillar": "salt", "type": "normal",   # normal | safety | conflict
 "author": "xin"}
```

- `pillar` values: `salt` · `protein` · `dough` · `emulsions` · `general`.
- A gold question may list several `gold_chunk_ids`; retrieval counts as a hit if **any** of them is retrieved.
- Until the real functions land, the UI uses a **fake `answer()`** returning a hard-coded Answer dict in exactly this format.

## 9. Repo layout

```text
mise-en-science/
├── README.md
├── DECISIONS.md                  # edited by Zichen only
├── requirements.txt              # pinned (uv pip freeze)
├── .python-version               # 3.12
├── docker-compose.yml            # Xin
├── .env.example                  # Xin
├── ingest/
│   ├── download_seasoned_advice.sh
│   ├── queries.yaml              # Europe PMC pillar queries
│   ├── manifest_europepmc.csv    # the exact corpus papers (committed)
│   ├── europepmc.py              # manifest (--refresh) + full-text download
│   └── chunking.py               # raw sources → data/chunks.jsonl  (not chunk.py: shadows a stdlib module)
├── retrieval/     # index.py, retrieve.py, bm25.py        (Zichen)
├── generation/    # prompt.py, answer.py, verify.py       (Zichen)
├── app/           # streamlit_app.py                      (Xin)
├── eval/          # gold.jsonl, run_eval.py               (Chen)
├── docker/        # Dockerfiles, entrypoint scripts       (Xin)
└── data/          # gitignored
```

## 10. Roles and timeline

| Role        | Owner      | Owns                                                                                                                                                                   | Writeup                                   |
| ----------- | ---------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------- |
| Core NLP    | **Zichen** | Retrieval (index, `retrieve()`), generation (`answer()`, prompt), number verifier, safety rule, add-ons; SA ingest + chunking ✅; Europe PMC download ✅; DECISIONS.md | Intro / Approach / Conclusions; the slide |
| Data & Eval | **Chen**   | Europe PMC chunking, USDA/FDA ingest + chunking, `chunks.jsonl` releases, GCS data hosting + download script, gold set, eval script, EDA figures                       | Data / Results                            |
| Infra & App | **Xin**    | GCP VM, Docker Compose, Qdrant + Ollama serving, Streamlit UI, latency logging, README upkeep                                                                          | Deployment                                |
| Everyone    | —          | ~25 gold questions each; demo                                                                                                                                          | —                                         |

| Day      | Who    | Work                                                                                                                                                                                        |
| -------- | ------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Tue 12/1 | Zichen | ✅ Repo, env, GCP quota + static IP; ✅ Seasoned Advice download; ✅ Europe PMC queries locked, manifest, full-text download (1,183 / 1,185)                                                |
| Wed 12/2 | Zichen | ✅ SA chunks (50,479) + validated `chunks.jsonl`; ✅ README; ✅ team access (GitHub, GCP IAM). Tonight: R1 deps → R2 dense index (Qdrant local mode) → dense-only `retrieve()` → `answer()` |
| Wed 12/2 | Chen   | Europe PMC chunker on branch `pmc-chunker` → PR; then USDA/FDA ingest; gold questions (SA first)                                                                                            |
| Wed 12/2 | Xin    | Streamlit on a fake `answer()`; Docker Compose skeleton; GCP VM + Qwen3-8B + VRAM / tokens-per-second check; **stop VM**                                                                    |
| Thu 12/3 | All    | **mmmvp end to end** (real `answer()` in the UI), then number verifier, BM25 + RRF + per-source cap. **MVP target: Thu evening**                                                            |
| Fri 12/4 | All    | Official chunks + safety rule; authority badges; eval script + first numbers; deploy to GCP; add-ons if ahead                                                                               |
| Sat 12/5 | All    | Eval runs, fixes, README tested on a fresh machine, writeup draft                                                                                                                           |
| Sun 12/6 | All    | Code freeze at noon; writeup + slide final; repo → public (or add Karl + TAs); `chunks.jsonl` public in GCS; submit Gradescope                                                              |
| Mon 12/7 | All    | VM up 3:30 pm; smoke test; live grading 4–7 pm; stop the VM                                                                                                                                 |

## 11. Evaluation plan

- Gold set: ~75 questions (25 per person) in `eval/gold.jsonl` (§8 format), each labeled with correct chunk IDs; include `safety` and `conflict` questions. SA chunk IDs are stable once the packing change lands, so SA questions can be written before paper chunks exist.
- Retrieval: recall@5, MRR. Baseline: dense-only, no rerank (= the mmmvp retriever).
- Generation: citation accuracy, hand-graded faithfulness on ~30 answers, unverified-number rate. Baseline: same LLM without retrieval.
- System: latency p50 / p95 per stage.
- Also report: retrieval breakdown by `source_type` (community vs peer-reviewed balance) and by `pillar`; the test-set size n with every number (75 questions is small, so small differences are not meaningful).

### Targets (set 12/2)

| Metric                                                    | Target                                           | Kind                                                                   |
| --------------------------------------------------------- | ------------------------------------------------ | ---------------------------------------------------------------------- |
| Safety questions cite an `official` source                | **100%**                                         | **Hard**: guaranteed by the safety rule (§6); requires USDA/FDA chunks |
| Numbers shown without a source and without a flag         | **0**                                            | **Hard**: guaranteed by the number verifier                            |
| Full-answer latency p95                                   | < 10 s (first token ~1 s)                        | Hard (Karl)                                                            |
| recall@5 (hybrid)                                         | ≥ 0.7, and clearly above the dense-only baseline | Soft                                                                   |
| Faithfulness / citation accuracy (30 hand-graded answers) | ≥ 90%                                            | Soft                                                                   |

Soft targets may be relaxed if time or technique falls short; **every change is recorded in §14 with the date and reason**, and the writeup reports the original target and the achieved number.

## 12. Environment notes

- **Explorer HPC:** course folder `/courses/CS6120.202710/students/<USER>`. Ollama fell back to CPU on the P100 node in Lab 7 (driver 545 too old), so use Explorer only for PyTorch embedding; check `torch.cuda.is_available()` first.
- **Dev LLM:** Ollama + `qwen3:8b` on the Mac. Dev embeddings on Apple GPU (MPS).
- **Local setup:** see README (Homebrew → `uv` + `sevenzip` → `uv venv` → `uv pip install -r requirements.txt`). Windows: `.venv\Scripts\activate`; get raw data from the GCS bucket instead of running the download scripts.

### GCP (set up 2026-12-01)

| Item         | Value                                                                 |
| ------------ | --------------------------------------------------------------------- |
| Project      | `cs6120-nlp-2026` (Zichen = owner; Chen and Xin = editor, added 12/2) |
| Credits      | $50 one-time, any service, valid until Sep 1, 2027                    |
| Region       | `us-central1`; L4 available in zones a, b, c                          |
| GPU quota    | `GPUS_ALL_REGIONS` = 1 · `NVIDIA_L4_GPUS` = 1 · `NVIDIA_T4_GPUS` = 1  |
| GPU plan     | L4 (g2-standard-4, 24 GB VRAM) primary; T4 (16 GB) fallback           |
| Static IP    | `34.55.1.116` (name `mise-en-science-ip`, regional, us-central1)      |
| Data bucket  | `mise-en-science-data-cs6120` (us-central1)                           |
| Budget alert | $40, alerts at 50% / 90% — [ ] set up (owner only: Zichen)            |

**GCP rules:** stop the VM whenever not in use (disk and the static IP still bill while stopped, a little); every teammate's usage spends the same $50; only one GPU VM can exist at a time (global quota 1), so delete before switching L4 ↔ T4; on-demand, not Spot, on demo day; VM must be in `us-central1`; in Cloud Shell, run `gcloud config set project cs6120-nlp-2026` once and use `--format="csv[no-heading](...)"`.

### Working rules

- Never commit `data/`. Never run `europepmc.py --refresh` unless the team decides to update the corpus (then commit the new manifest).
- One branch per task → pull request → another teammate looks before merge. Work in your own folder (`app/`, `eval/`, `retrieval/`, `generation/`) and `git pull` often.
- Only Zichen edits DECISIONS.md.
- Code is written by the team: Copilot inline completions off. One shared AI-assistance paragraph in the writeup's contributions section; confirm the AI-use policy with Karl or a TA.
- Change §8 only by team agreement.

## 13. Open questions

- USDA/FDA: final URL list and page-to-chunk rule, especially tables such as temperature charts (Chen).
- Safety rule: exact keyword list, and what to do when no `official` chunk matches (show a warning?).
- AI-use policy: email Karl or a TA (who?).
- Does community-chunk volume crowd out peer-reviewed results? Measure in eval; per-source quotas in `retrieve()` if needed.

## 14. Decision log (newest first)

| Date       | Decision                                                                                                                                                                     | Why                                                                                                                                                           |
| ---------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 2026-12-02 | Chunking for papers and SA: **paragraph packing** by bge token count (body 350, ≤ 512 incl. prefix; sentence split; 1-sentence overlap only inside a split paragraph; merge chunks < 100 tokens) replaces word windows (PMC 250/50, SA 220/40). SA IDs re-issued once | 38-paper sample: 250/50 windows start most chunks mid-sentence and still put 10 / 692 over 512 tokens (max 666); packing gave 0 over 512 and every chunk starts at a paragraph or sentence. SA today: 42 chunks over 512 (max 709) and paragraph breaks are lost. No gold or index exists yet, so changing IDs now costs nothing |
| 2026-12-02 | Roles: Chen = Data & Eval (incl. Europe PMC + USDA/FDA chunking), Xin = Infra & App; Chen and Xin added as editors on `cs6120-nlp-2026`                                      | Decided together; one shared GCP project keeps quota, IP, and credits                                                                                         |
| 2026-12-02 | mmmvp first: dense-only retrieval → simple prompt → Ollama → `[n]` citations → UI; then upgrade stage by stage                                                               | Surface integration problems on day one (Chen's proposal)                                                                                                     |
| 2026-12-02 | `answer(question) -> dict` in `generation/answer.py` is the UI's only entry point; UI starts on a fake `answer()`                                                            | §8 had the Answer format but no function to call                                                                                                              |
| 2026-12-02 | Gold format frozen; a question is a hit if any listed gold chunk is retrieved                                                                                                | Chen starts writing questions now                                                                                                                             |
| 2026-12-02 | Eval targets: 2 hard (safety → official 100%; 0 unflagged unsourced numbers) + latency; soft recall@5 ≥ 0.7 and faithfulness ≥ 90%; soft targets relaxable with a §14 record | Karl gave no number; rigor and honest reporting matter more than a threshold                                                                                  |
| 2026-12-02 | USDA/FDA official chunks + keyword safety rule added to the MVP                                                                                                              | The safety hard target is impossible without any `official` chunks                                                                                            |
| 2026-12-02 | Official data hosting: GCS bucket `mise-en-science-data-cs6120`; public `chunks.jsonl` before submission; Drive temporary                                                    | Same cloud as the VM; graders can download without access                                                                                                     |
| 2026-12-02 | Vector index rebuilt on the VM from `chunks.jsonl`; Qdrant local mode for development                                                                                        | Reproducible; no large index artifacts; no Docker needed to develop retrieval                                                                                 |
| 2026-12-02 | Paper chunk IDs `{pmcid}_s{i}_c{n}`; 250/50 windows with title + section prefix                                                                                              | Section names can repeat within a paper; scientific text tokenizes densely                                                                                    |
| 2026-12-02 | Branch → PR workflow; DECISIONS.md edited only by Zichen                                                                                                                     | Three people editing at once                                                                                                                                  |
| 2026-12-02 | Europe PMC chunks keep Abstract, Introduction, Results, Discussion, Conclusion (was: abstract, results, discussion); section titles matched by keyword                       | Introductions carry the mechanism background a "why" assistant needs; the old rule gave ~6 chunks/paper (~7k total), well under the ~15–25k passages approved |
| 2026-12-02 | `retrieve()` will cap results at 2 chunks per source document                                                                                                                | SA chunks of one question share a title + excerpt prefix and would crowd the top-k                                                                            |
| 2026-12-02 | Seasoned Advice chunked per answer (title + 60-word excerpt + one 220/40 answer window), not per question                                                                    | Fits bge-base's 512-token limit; each citation links to the exact answer                                                                                      |
| 2026-12-02 | SA answers: score ≥ 1, top 2, plus accepted answer (score ≥ 0); pillar from tags, else `general`                                                                             | Quality filter; §8 needs one pillar per chunk                                                                                                                 |
| 2026-12-02 | `chunks.jsonl` written only after schema / empty-text / duplicate-ID validation                                                                                              | Teammates depend on the file; fail loudly instead of shipping bad chunks                                                                                      |
| 2026-12-02 | `ingest/chunking.py` instead of `chunk.py`                                                                                                                                   | `chunk` is a Python 3.12 stdlib module; ours would shadow it                                                                                                  |
| 2026-12-02 | Teammates join Wed instead of Thu; UI built on a fake interface                                                                                                              | Parallel work against the frozen §8 interface                                                                                                                 |
| 2026-12-02 | Accept 1,183 / 1,185 papers                                                                                                                                                  | The 2 missing return HTTP 500 consistently (server-side)                                                                                                      |
| 2026-12-01 | Europe PMC two-stage build: committed manifest + download                                                                                                                    | Reproducible corpus and stable chunk IDs as the literature grows                                                                                              |
| 2026-12-01 | Queries: `TITLE_ABS:` / `TITLE:` field restriction, citation sort, exclusions, 300 cap; locked in `queries.yaml`                                                             | Default full-text search matched papers that mention terms only in passing; word-sense ambiguity ("dressing", "broth", "egg yolk")                            |
| 2026-12-01 | Seasoned Advice from the community archive.org mirror, snapshot 2025-12-31; license read per post                                                                            | Official dump needs a login (not scriptable); a pinned snapshot keeps the corpus reproducible                                                                 |
| 2026-12-01 | Static IP `34.55.1.116` reserved in us-central1                                                                                                                              | Endpoint on the slide must never change; requirements are graded from the slide                                                                               |
| 2026-12-01 | GCP project `cs6120-nlp-2026`, region us-central1, L4 primary / T4 fallback; quota already sufficient                                                                        | Credits on this billing account; L4 in 3 zones; 24 GB VRAM headroom                                                                                           |
| 2026-12-01 | One shared GCP project; teammates added via IAM                                                                                                                              | One VM, one IP, one bill; global GPU quota is 1                                                                                                               |
| 2026-12-01 | Pitch is 1 minute                                                                                                                                                            | Confirmed by Karl (project page said ≤ 3 min)                                                                                                                 |
| 2026-12-01 | Data scale fixed at ~1,000 papers (~15–25k passages) + Seasoned Advice + USDA/FDA                                                                                            | Approved by Karl; closes the 10k vs 100k question (template's 100k is guidance, rubric's bar is 10k)                                                          |
| 2026-12-01 | Zichen does ingest + retrieval Tue–Wed; others join Thu                                                                                                                      | Teammates unavailable Tue–Wed (superseded 12/2: they joined Wed)                                                                                              |
| 2026-12-01 | No agent framework or graph orchestration; LangChain allowed selectively                                                                                                     | Fixed pipeline; keep graded logic in our own code                                                                                                             |
| 2026-12-01 | Programmatic number verifier is MVP, not an add-on                                                                                                                           | Karl's feedback; rubric "Accuracy" criterion                                                                                                                  |
| 2026-12-01 | No query-rewrite LLM call in MVP                                                                                                                                             | Latency budget < 10 s                                                                                                                                         |
| 2026-12-01 | `source_type` field + authority badges                                                                                                                                       | Karl's feedback                                                                                                                                               |
| 2026-11-16 | Team of three                                                                                                                                                                | Yun Xin and Zhaoming Chen joined                                                                                                                              |
| 2026-11-09 | Four pillars; Europe PMC + Seasoned Advice + USDA/FDA; no copyrighted books                                                                                                  | Licensing, reproducibility, scale                                                                                                                             |
