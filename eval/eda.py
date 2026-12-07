"""Corpus statistics and the three figures of report section 4.2: passages by source and topic, passage length
by source, paper passages by section. Writes eval/results/eda.json and eval/results/figures/eda_*.pdf.

Run from the repo root; matplotlib is needed only here, so it is not in the app image:
    pip install matplotlib
    PYTHONPATH=. python eval/eda.py
"""
import json
import statistics
from collections import Counter, defaultdict

from tokenizers import Tokenizer

from eval.common import CHUNKS_PATH, EVAL_DIR, read_jsonl

RESULTS_DIR = EVAL_DIR / "results"
FIGURES_DIR = RESULTS_DIR / "figures"
LIMIT = 512                          # bge-base input limit, [CLS] and [SEP] included (ingest/chunking.py HARD_CAP)
SOURCES = {"peer_reviewed": "Peer-reviewed", "community": "Community", "official": "Official"}
PILLARS = ["salt", "protein", "dough", "emulsions", "general"]

INK, MUTED, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
BLUE = "#257de0"
PILLAR_COLORS = {"salt": BLUE, "protein": "#f47230", "dough": "#00b894", "emulsions": "#f2a600",
                 "general": "#c2c2c2"}         # general is the fallback topic, so it gets the neutral gray
DARK_LABEL = {"emulsions", "general"}          # light fills take dark text


def corpus_stats(chunks: list[dict], tokens: list[int]) -> dict:
    """Counts by source and topic, paper sections, and token lengths; tokens[i] is the length of chunks[i]."""
    by_pillar, lengths, sections = defaultdict(Counter), defaultdict(list), Counter()
    for c, n in zip(chunks, tokens, strict=True):
        by_pillar[c["source_type"]][c["pillar"]] += 1
        lengths[c["source_type"]].append(n)
        if c["source_type"] == "peer_reviewed":
            sections[c["section"]] += 1
    return {
        "passages": {s: len(lengths[s]) for s in SOURCES},
        "by_pillar": {s: {p: by_pillar[s][p] for p in PILLARS} for s in SOURCES},
        "paper_sections": dict(sections.most_common()),
        "tokens": {s: {"median": statistics.median(v), "p10": statistics.quantiles(v, n=10)[0],
                       "p90": statistics.quantiles(v, n=10)[-1], "max": max(v), "over_limit": sum(x > LIMIT for x in v)}
                   for s, v in ((s, lengths[s]) for s in SOURCES)},
        "lengths": {s: lengths[s] for s in SOURCES},
    }


def style(ax) -> None:
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(AXIS)
    ax.tick_params(colors=MUTED, length=0)
    ax.set_axisbelow(True)


def plot_sources(stats: dict, path) -> None:
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6.3, 1.9))
    order = list(SOURCES)[::-1]                                       # first source on top
    for y, s in enumerate(order):
        total, left = stats["passages"][s], 0.0
        for p in PILLARS:
            share = 100 * stats["by_pillar"][s][p] / total
            ax.barh(y, share, left=left, height=0.62, color=PILLAR_COLORS[p], edgecolor="white", linewidth=1)
            if share >= 6:
                ax.text(left + share / 2, y, f"{share:.0f}%", ha="center", va="center", fontsize=8,
                        color=INK if p in DARK_LABEL else "white")
            left += share
    ax.set_yticks(range(len(order)), [f"{SOURCES[s]}\n{stats['passages'][s]:,} passages" for s in order])
    ax.set_xlim(0, 100)
    ax.xaxis.set_major_formatter(lambda x, _: f"{x:.0f}%")
    ax.xaxis.grid(True, color=GRID, linewidth=0.6)
    style(ax)
    ax.tick_params(axis="y", labelcolor=INK)
    ax.spines["left"].set_visible(False)
    handles = [plt.Rectangle((0, 0), 1, 1, color=PILLAR_COLORS[p]) for p in PILLARS]
    ax.legend(handles, PILLARS, ncol=len(PILLARS), loc="lower left", bbox_to_anchor=(0, 1.02), frameon=False,
              handlelength=1, handleheight=1, labelcolor=MUTED)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def plot_lengths(stats: dict, path) -> None:
    import matplotlib.pyplot as plt
    bins = list(range(0, LIMIT + 1, 16))                     # the last bin is closed, so 512 stays inside
    fig, axes = plt.subplots(len(SOURCES), 1, figsize=(6.3, 3.4), sharex=True)
    for ax, s in zip(axes, SOURCES):
        lengths, median = stats["lengths"][s], stats["tokens"][s]["median"]
        ax.hist(lengths, bins=bins, weights=[100 / len(lengths)] * len(lengths), color=BLUE, edgecolor="white",
                linewidth=0.8)
        ax.axvline(median, color=INK, linewidth=1)
        ax.axvline(LIMIT, color=MUTED, linewidth=1, linestyle=(0, (3, 2)))
        top = ax.get_ylim()[1]
        ax.text(median + 6, top * 0.92, f"median {median:.0f}", fontsize=8, color=INK, va="top")
        ax.set_title(f"{SOURCES[s]} ({len(lengths):,} passages)", loc="left", fontsize=9, color=INK)
        ax.yaxis.set_major_formatter(lambda y, _: f"{y:.0f}%")
        ax.yaxis.grid(True, color=GRID, linewidth=0.6)
        style(ax)
    axes[-1].text(LIMIT - 6, axes[-1].get_ylim()[1] * 0.92, f"{LIMIT}-token limit", fontsize=8, color=MUTED,
                  ha="right", va="top")
    fig.supylabel("share of each source's passages", fontsize=8.5, color=MUTED)
    axes[-1].set_xlabel("tokens per passage (bge-base, prefix and special tokens included)", color=MUTED)
    axes[-1].set_xlim(0, LIMIT + 24)
    fig.tight_layout(h_pad=0.6)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def plot_sections(stats: dict, path) -> None:
    import matplotlib.pyplot as plt
    sections = list(stats["paper_sections"].items())[::-1]           # largest on top
    fig, ax = plt.subplots(figsize=(6.3, 1.9))
    ax.barh([s for s, _ in sections], [n for _, n in sections], height=0.62, color=BLUE)
    for y, (_, n) in enumerate(sections):
        ax.text(n + 250, y, f"{n:,}", va="center", fontsize=8, color=INK)
    ax.set_xlim(0, max(n for _, n in sections) * 1.12)
    ax.xaxis.set_major_formatter(lambda x, _: f"{x:,.0f}")
    ax.xaxis.grid(True, color=GRID, linewidth=0.6)
    ax.set_xlabel("paper passages", color=MUTED)
    style(ax)
    ax.tick_params(axis="y", labelcolor=INK)
    ax.spines["left"].set_visible(False)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    import matplotlib
    matplotlib.rcParams.update({"font.size": 8.5, "pdf.fonttype": 42, "font.family": "DejaVu Sans"})
    tokenizer = Tokenizer.from_pretrained("BAAI/bge-base-en-v1.5")   # the embedding model's own tokenizer
    tokenizer.no_truncation()
    tokenizer.no_padding()
    chunks = read_jsonl(CHUNKS_PATH)
    stats = corpus_stats(chunks, [len(e.ids) for e in tokenizer.encode_batch([c["text"] for c in chunks])])
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    plot_sources(stats, FIGURES_DIR / "eda_sources.pdf")
    plot_lengths(stats, FIGURES_DIR / "eda_lengths.pdf")
    plot_sections(stats, FIGURES_DIR / "eda_sections.pdf")
    summary = {k: v for k, v in stats.items() if k != "lengths"}
    (RESULTS_DIR / "eda.json").write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(summary["tokens"], indent=1))


if __name__ == "__main__":
    main()
