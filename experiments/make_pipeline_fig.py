"""Draw Fig. 1 (research pipeline) -> Publish_Paper/figures/pipeline.pdf"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

OUT = Path(__file__).resolve().parent.parent / "Publish_Paper" / "figures"
OUT.mkdir(parents=True, exist_ok=True)

# drawn at the real column width (3.5 in), so font sizes are the printed sizes
fig, ax = plt.subplots(figsize=(3.5, 2.1))
fig.subplots_adjust(0, 0, 1, 1)
ax.set_xlim(0, 100)
ax.set_ylim(0, 70)
ax.axis("off")


def box(x, y, title, body, fc):
    ax.add_patch(FancyBboxPatch((x, y), 44, 19.5, boxstyle="round,pad=0.4,rounding_size=1.5", fc=fc, ec="#34495e", lw=0.8))
    ax.text(x + 22, y + 18.7, title, ha="center", va="top", fontsize=8, weight="bold")
    ax.text(x + 22, y + 13.6, body, ha="center", va="top", fontsize=7.2, linespacing=1.15)


def arrow(x0, y0, x1, y1):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=9, lw=1.0, color="#34495e"))


L, R = 0.8, 55.2
box(L, 49.5, "A. Naive data", "fake: fact-checks\nreal: news portals\n2,000 items", "#fdebd0")
box(R, 49.5, "B. Shortcut audit", "one word, style,\nevidence prefix,\nimage size, held-out", "#fadbd8")
box(R, 25.2, "C. BanJachai-26", "F1 claim, F2 match,\nF3 evidence,\nF4 images, F5 splits", "#d5f5e3")
box(L, 25.2, "D. Models", "ML, BiLSTM, CNN,\nBERT models,\nevidence, SigLIP-2", "#d6eaf8")
box(L, 0.8, "E. Evaluation", "random, LOFO, time,\nnews-style, cross-set,\nMcNemar", "#e8daef")
box(R, 0.8, "Explain (RQ4)", "SHAP (LR),\nLIME (BanglaBERT),\ncue-word share", "#fcf3cf")
arrow(45.6, 59.2, 54.4, 59.2)
arrow(77.2, 49.0, 77.2, 45.4)
arrow(54.4, 35.0, 45.6, 35.0)
arrow(22.8, 24.7, 22.8, 21.1)
arrow(45.6, 10.5, 54.4, 10.5)
fig.savefig(OUT / "pipeline.pdf")
fig.savefig(OUT / "pipeline.png", dpi=300)
print("saved")
