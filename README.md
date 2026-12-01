# Mise en Science

A fully local RAG assistant that answers cooking questions with the food science behind them: ratios, mechanisms, and a clickable citation for every claim.

**Team:** Zichen Shen, Yun Xin, Zhaoming Chen · CS 6120 NLP, Fall 2026
**Live demo:** TODO (http://<static-ip>:8501)
**Writeup:** TODO (link to PDF)

## Architecture

TODO: systems diagram (image) + one paragraph.

## Quickstart

```bash
git clone TODO
cd mise-en-science
cp .env.example .env
docker compose up --build
# open http://localhost:8501
```

TODO: hardware requirements (GPU, VRAM), expected first-run time (model + data download).

## Data provenance

| Source | What | License | How we obtain it |
|---|---|---|---|
| Europe PMC open-access papers | TODO count | Per article (CC BY family) | `python ingest/europepmc.py` |
| Seasoned Advice (Cooking Stack Exchange) | TODO count | CC BY-SA 4.0 | TODO: dump download steps |
| USDA FSIS / FDA | TODO count | Public domain | `python ingest/usda.py` |

Rebuild the index from scratch: TODO command.
Processed data mirror: TODO link.

## Models

| Role | Model | Notes |
|---|---|---|
| Generator | Qwen3-8B, 4-bit | Served by Ollama |
| Embeddings | bge-base-en-v1.5 | 768-dim |
| Reranker | bge-reranker-base | Add-on |

## Evaluation

TODO: results table (recall@5, MRR, citation accuracy, latency p50 / p95) vs. baselines.

## Repository structure

```text
ingest/       data download, parsing, chunking
retrieval/    indexing, BM25, hybrid retrieval
generation/   prompts, answer assembly, number verifier
app/          Streamlit front end
eval/         gold questions and evaluation scripts
docker/       Dockerfiles and entrypoints
```

## Team and contributions

TODO

## Acknowledgments and licenses

Paper content from Europe PMC under each article's license. Seasoned Advice content by Stack Exchange contributors under CC BY-SA 4.0. USDA/FDA content is public domain.
