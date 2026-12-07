# Draws docs/system.{png,pdf,svg}. Needs matplotlib, which the app itself does not use:
#   pip install matplotlib && python docs/system_diagram.py


import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from pathlib import Path

OUT = Path(__file__).resolve().parent   # write the figures next to this script, in docs/

C_DATA = "#dcefe3"; C_MODEL = "#dbe7f7"; C_CODE = "#fde2c8"; C_UI = "#ececec"
EDGE = "#333333"

fig, ax = plt.subplots(figsize=(15, 9.2))
ax.set_xlim(0, 150); ax.set_ylim(0, 92); ax.axis("off")

def box(x, y, w, h, title, sub="", color=C_UI, fs=10.5):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.2",
                                fc=color, ec=EDGE, lw=1.1))
    ax.text(x + w / 2, y + h - 2.6, title, ha="center", va="top", fontsize=fs, weight="bold")
    if sub:
        ax.text(x + w / 2, y + h - 6.4, sub, ha="center", va="top", fontsize=8.4, linespacing=1.35)
    return (x, y, w, h)

def arrow(p, q, style="-|>", ls="-", color=EDGE, rad=0.0):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle=style, mutation_scale=13, lw=1.2,
                                 color=color, linestyle=ls, connectionstyle=f"arc3,rad={rad}"))

def frame(x, y, w, h, label, color):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.6,rounding_size=2",
                                fc="none", ec=color, lw=1.6, linestyle="--"))
    ax.text(x + 1.5, y + h - 1.2, label, ha="left", va="top", fontsize=11, weight="bold", color=color)

# ---------------- OFFLINE ----------------
frame(1, 54, 148, 37, "OFFLINE  (built once; rebuilt from scripts)", "#2f6b45")
s1 = box(4, 77.5, 27, 8.5, "Europe PMC", "1,183 papers (committed manifest)", C_DATA)
s2 = box(4, 67, 27, 8.5, "Seasoned Advice", "94,694 posts, snapshot 2025-12-31", C_DATA)
s3 = box(4, 56.5, 27, 8.5, "USDA FSIS / FDA", "26 official pages", C_DATA)
ck = box(40, 66, 28, 14, "Clean + chunk", "token budget: body ≤ 400,\nchunk ≤ 512 tokens (0 truncated)\nvalidated; 275 unit tests")
cj = box(76, 68, 24, 10, "chunks.jsonl", "84,871 passages", C_DATA)
em = box(108, 74, 19, 9, "bge-base", "embeddings (768-d)", C_MODEL)
qd = box(131, 74, 16, 9, "Qdrant", "vector index", C_DATA)
bm = box(118, 60, 22, 9, "BM25", "in memory, at startup", C_DATA)
for s in (s1, s2, s3):
    arrow((s[0] + s[2], s[1] + s[3] / 2), (40, 73))
arrow((68, 73), (76, 73))
arrow((100, 75), (108, 78.5))
arrow((127, 78.5), (131, 78.5))
arrow((100, 71), (118, 64.5))

# ---------------- ONLINE ----------------
frame(1, 1, 148, 50, "ONLINE  (per question)  ·  GCP L4 VM  ·  Docker Compose: app + qdrant + ollama  ·  http://34.55.1.116:8501", "#1f4e8c")
ui = box(4, 28, 20, 16, "Streamlit UI", "question in;\nanswer streams out", C_UI)
gt = box(29, 28, 22, 16, "Out-of-scope gate", "top-1 similarity < 0.65\n→ fixed refusal,\nLLM never called", C_CODE)
sf = box(56, 28, 20, 16, "Safety detection", "regex: temperature, raw,\nleftovers, canning, …", C_CODE)
hr = box(81, 28, 26, 16, "Hybrid retrieval", "dense top-50 + BM25 top-50\n→ reciprocal rank fusion\n(k = 60)", C_MODEL)
se = box(112, 28, 35, 16, "Selection (top 6)", "≤ 2 chunks per source document\nslots: 1 official + 2 peer-reviewed\n(from candidate pool only)\nsafety: official forced, placed first", C_CODE)
llm = box(112, 6, 35, 17, "Qwen3-8B via Ollama", "authority-labeled prompt\n< 150 words, num_ctx 8192\nstreamed tokens", C_MODEL)
cks = box(65, 6, 40, 17, "Checks in code", "number verifier (+ °F/°C conversions)\ncitation markers exist\nsafety: an official source is cited\n→ flags", C_CODE)
out = box(4, 6, 54, 17, "Answer shown", "streamed text replaced by the checked answer\nclickable citations · authority badges\n(Official > Peer-reviewed > Community) · warnings", C_UI)

arrow((24, 36), (29, 36))
arrow((51, 36), (56, 36))
arrow((76, 36), (81, 36))
arrow((107, 36), (112, 36))
arrow((129.5, 28), (129.5, 23))
arrow((112, 14.5), (105, 14.5))
arrow((65, 14.5), (58, 14.5))
arrow((14, 23), (14, 28), ls=":")      # back to user
# indices feed the online path
arrow((134, 74), (100, 44.4), ls="--", color="#2f6b45", rad=-0.1)
arrow((125, 60), (92, 44.4), ls="--", color="#2f6b45")
arrow((132, 74), (45, 44.4), ls="--", color="#2f6b45", rad=0.08)

# legend
lx, ly = 28, 24.6
for i, (c, t) in enumerate([(C_CODE, "enforced in code"), (C_MODEL, "model"), (C_DATA, "data / index"), (C_UI, "interface")]):
    ax.add_patch(FancyBboxPatch((lx + i * 20, ly), 3, 2.4, boxstyle="round,pad=0.2", fc=c, ec=EDGE, lw=0.8))
    ax.text(lx + i * 20 + 4.2, ly + 1.2, t, va="center", fontsize=8.5)

plt.savefig(OUT / "system.png", dpi=200, bbox_inches="tight")
plt.savefig(OUT / "system.pdf", bbox_inches="tight")
plt.savefig(OUT / "system.svg", bbox_inches="tight")
print("ok")