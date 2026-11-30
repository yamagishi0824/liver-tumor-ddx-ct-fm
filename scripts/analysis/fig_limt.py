"""Figure 4: LiMT external evaluation confusion matrices (arterial phase, 3 classes; rows = true, cols = predicted;
shade = row-normalized %, text = count (row %)). Reads $LIMT_DIR/limt_eval_preds.csv and limt_eval_merlin_preds.csv
(written by limt_eval.py / limt_eval_merlin.py). Usage: python fig_limt.py (from WORK_DIR) -> results/figs/limt_confusion.{png,pdf}
"""
import os

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

matplotlib.rcParams.update({"font.family": "DejaVu Sans", "font.size": 14})
INK, MUTED, SURFACE = "#1f1f1e", "#6b6a66", "#ffffff"
RAMP = ["#f4f8fd", "#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]
CMAP = LinearSegmentedColormap.from_list("seqblue", RAMP)
os.makedirs("results/figs", exist_ok=True)

def draw(ax, yt, yp, rows, cols, title=None, ylabel=False):
    yt, yp = np.asarray(yt), np.asarray(yp)
    cm = np.array([[np.sum((yt == r) & (yp == c)) for c in cols] for r in rows])
    pct = cm / cm.sum(1, keepdims=True)
    ax.imshow(pct, cmap=CMAP, vmin=0, vmax=1, aspect="equal")
    for i in range(len(rows)):
        for j in range(len(cols)):
            ax.text(j, i, f"{cm[i, j]}\n({pct[i, j]:.0%})", ha="center", va="center", fontsize=14,
                    color=SURFACE if pct[i, j] > 0.5 else INK)
    ax.set_xticks(range(len(cols)), cols, color=INK)
    ax.set_yticks(range(len(rows)), [f"{r}\n(n={cm[i].sum()})" for i, r in enumerate(rows)], color=INK)
    ax.set_xlabel("Predicted", color=MUTED)
    if ylabel:
        ax.set_ylabel("True", color=MUTED)
    if title:
        ax.set_title(title, color=INK, fontsize=15)
    ax.tick_params(length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_xticks(np.arange(-.5, len(cols)), minor=True)
    ax.set_yticks(np.arange(-.5, len(rows)), minor=True)
    ax.grid(which="minor", color=SURFACE, linewidth=2)
    ax.tick_params(which="minor", length=0)



r = pd.read_csv(os.path.join(os.environ.get("LIMT_DIR", "limt"), "limt_eval_preds.csv"), index_col=0)
m = pd.read_csv(os.path.join(os.environ.get("LIMT_DIR", "limt"), "limt_eval_merlin_preds.csv"), index_col=0)
MAP = {"PLC": "PLC", "met": "LM", "HH": "HH"}; O = ["PLC", "LM", "HH"]
P = [(r.y, r.zeroshot, "RADAR zero-shot"), (r.y, r.transferred, "RADAR linear probe,\ntransferred"),
     (r.y, r.recalibrated, "RADAR linear probe,\nrecalibrated"), (m.y, m.transferred, "Merlin linear probe,\ntransferred")]
fig, axs = plt.subplots(1, 4, figsize=(20, 5.6)); fig.patch.set_facecolor(SURFACE)
for k, (ax, (yt, yp, t)) in enumerate(zip(axs, P)):
    draw(ax, yt.map(MAP), yp.map(MAP), O, O, title=t, ylabel=(k == 0))
plt.tight_layout()
for e in ["png", "pdf"]: plt.savefig(f"results/figs/limt_confusion.{e}", dpi=300 if e == "png" else None, facecolor=SURFACE)
