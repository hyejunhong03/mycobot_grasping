"""Regenerate Fig. 3 from the real experiment logs (verified against
../eval.txt, eval_saved.txt [two-object, corpus.txt] and
eval2.txt [three-object, corpus2.txt]), replacing the previous version whose plotted
curves did not match these logs or Table 2.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

THRESHOLDS = [0.05, 0.10, 0.20, 0.30, 0.40, 0.50, 0.70]
XTICKS = list(range(len(THRESHOLDS)))

# n=146 for both scene sets (two-object: corpus.txt; three-object: corpus2.txt)
DATA = {
    "two": {
        "title": "(a) Two-object scenes",
        "n": 146,
        "reject_all": 83.6,
        "proposed": [93.2, 96.6, 100.0, 100.0, 100.0, 100.0, 100.0],
        "vitl14":    [88.4, 88.4, 89.7, 89.7, 89.7, 89.7, 89.7],
        "vitb32":    [83.6, 89.0, 90.4, 90.4, 90.4, 90.4, 90.4],
        "hsv":       [75.3, 75.3, 75.3, 75.3, 75.3, 75.3, 79.5],
    },
    "three": {
        "title": "(b) Three-object scenes",
        "n": 146,
        "reject_all": 75.3,
        "proposed": [94.5, 95.9, 100.0, 100.0, 100.0, 100.0, 100.0],
        "vitl14":    [85.6, 86.3, 89.0, 86.3, 86.3, 87.0, 87.0],
        "vitb32":    [81.5, 82.2, 85.6, 85.6, 85.6, 85.6, 85.6],
        "hsv":       [67.1, 67.1, 67.1, 67.1, 67.1, 67.1, 71.2],
    },
}

RED, PURPLE, BLUE, GRAY = "#c0271e", "#6a3fa0", "#1c69b7", "#8c8c8c"
HEADER_FILL, HEADER_EDGE = "#dbe6f2", "#5b7a99"
SHADE = "#f6c9c3"

fig, axes = plt.subplots(1, 2, figsize=(11.5, 5.0), dpi=220)

for ax, (key, d) in zip(axes, DATA.items()):
    x = XTICKS
    # shaded 100%-accuracy region: from the first threshold where proposed hits 100
    first100 = next(i for i, v in enumerate(d["proposed"]) if v >= 99.95)
    ax.axvspan(first100 - 0.4, x[-1] + 0.4, color=SHADE, alpha=0.6, zorder=0)

    ax.plot(x, d["proposed"], "-o", color=RED, lw=2.2, ms=7, label="CLIP + depth (proposed)", zorder=4)
    ax.plot(x, d["vitl14"], "-^", color=PURPLE, lw=1.6, ms=6.5, label="CLIP ViT-L/14", zorder=3)
    ax.plot(x, d["vitb32"], "-s", color=BLUE, lw=1.6, ms=6, label="CLIP ViT-B/32", zorder=3)
    ax.plot(x, d["hsv"], "-v", color=GRAY, lw=1.6, ms=6, label="HSV color rule", zorder=2)

    ax.axhline(d["reject_all"], color="#444444", ls="--", lw=1.1, zorder=1)
    ax.text(x[-1], d["reject_all"] + 1.1, f"Reject-all baseline ({d['reject_all']}%)",
            ha="right", va="bottom", fontsize=8.6, color="#333333")

    tau30 = THRESHOLDS.index(0.30)
    ax.axvline(tau30, color="#444444", ls=":", lw=1.1, zorder=1)
    ax.text(tau30, 63.5, "τ = 0.30\n(used in Table 2)", ha="center", va="bottom",
            fontsize=8.2, color="#333333")

    mid = (first100 + x[-1]) / 2
    ax.annotate("", xy=(x[-1], 103.0), xytext=(first100 - 0.4, 103.0),
                arrowprops=dict(arrowstyle="<->", color=RED, lw=1.1))
    ax.text(mid, 104.0, "100% accuracy range\n(proposed method, τ=0.20–0.70)",
            ha="center", va="bottom", fontsize=8.2, color=RED, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels([f"{t:.2f}" for t in THRESHOLDS], fontsize=9.3)
    ax.set_ylim(60, 110)
    ax.set_yticks([60, 70, 80, 90, 100])
    ax.set_yticklabels([60, 70, 80, 90, 100], fontsize=9.3)
    ax.set_xlabel("Selection-score threshold (τ)", fontsize=9.6)
    ax.set_ylabel("Instruction-level\naccuracy (%)", fontsize=9.6)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_xlim(-0.5, len(THRESHOLDS) - 0.5)

    # header box, matching the earlier style
    header = plt.matplotlib.patches.FancyBboxPatch(
        (0.06, 0.965), 0.88, 0.09, transform=ax.transAxes,
        boxstyle="round,pad=0.012,rounding_size=0.02", clip_on=False,
        facecolor=HEADER_FILL, edgecolor=HEADER_EDGE, linewidth=1.1, zorder=5)
    ax.add_patch(header)
    ax.text(0.5, 1.042, d["title"], transform=ax.transAxes, ha="center", va="center",
            fontsize=11.2, fontweight="bold", zorder=6)
    ax.text(0.5, 0.995, f"({d['n']} language instructions)", transform=ax.transAxes,
            ha="center", va="center", fontsize=8.2, zorder=6)

handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="lower center", ncol=4, frameon=True,
           bbox_to_anchor=(0.5, -0.02), fontsize=9.6, handlelength=2.4, columnspacing=1.6)

plt.tight_layout(rect=[0, 0.05, 1, 0.93])
OUT = str(Path(__file__).resolve().parent / "fig3_threshold_sweep.png")
plt.savefig(OUT, dpi=220, facecolor="white", bbox_inches="tight")
print("saved", OUT)
