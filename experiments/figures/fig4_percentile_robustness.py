"""Fig. 4 -- why the 70th-percentile reference survives depth jitter where the max-of-points
reference does not, for one captured box candidate (679 points).

Raw data: ../scenes_fig/fig_scene/cand2_height.npy (height above table, metres), consumed
exactly as grounding.flatness() and noise_sweep_pct70.flat70() consume candidate heights.
The noisy panels add iid N(0, 0.7 mm) jitter with SEED = 0, the draw that reproduces the two
cited numbers together: max-of-points 0.888 -> 0.351, 70th-percentile 0.888 -> 0.890.

Paper style: plain row/column titles, the flatness value printed in the panel corner,
verdicts (flat / curved, correct / misclassified) left to the caption.

NOTE on the evaluation window: flatness counts points with h > h_ref - 2 mm (Eq. 3/4), i.e.
the band lies BELOW the reference, [h_ref - 2 mm, h_ref]. The earlier script shaded
[h_ref, h_ref + 2 mm], above the reference, which is not the band the statistic uses.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent / "src" / "mycobot_280_gazebo"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from mycobot_280_gazebo import grounding

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "Nimbus Roman", "DejaVu Serif"],
    "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8.5,
    "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7.5,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "legend.frameon": False,
})

TOP_BAND = grounding.TOP_BAND          # 0.002 m
FLAT_CUT = grounding.FLAT_CUT          # 0.6
SIGMA_M, SEED = 0.0007, 0
HEIGHTS = str(Path(__file__).resolve().parent.parent / "scenes_fig/fig_scene/cand2_height.npy")
OUT = str(Path(__file__).resolve().parent / "fig4_percentile_robustness.png")


def flat70(h):
    h = np.asarray(h, dtype=float)
    return float((h > np.percentile(h, 70) - TOP_BAND).mean())


def ref_height(h, method):
    h = np.asarray(h, dtype=float)
    return h.max() if method == "max" else np.percentile(h, 70)


def flatness(h, method):
    return grounding.flatness(h) if method == "max" else flat70(h)


def draw(heights, noisy, out=OUT):
    rows = [("max", "Maximum reference"), ("pct70", "70th-percentile reference")]
    cols = [(heights, "σ = 0"), (noisy, "σ = 0.7 mm jitter")]
    bins = np.arange(10, 30.01, 0.5)
    fig, axes = plt.subplots(2, 2, figsize=(7.0, 4.2), dpi=300, sharex=False, sharey=False)
    for r, (method, rtitle) in enumerate(rows):
        for c, (h, ctitle) in enumerate(cols):
            ax = axes[r, c]
            h_mm = np.asarray(h) * 1000.0
            ax.hist(h_mm, bins=bins, color="#9db4d6", edgecolor="none")
            href = ref_height(h, method) * 1000.0
            ax.axvspan(href - TOP_BAND * 1000.0, href, color="#f3d6d2", lw=0, zorder=0)
            ax.axvline(href, color="#c0271e", ls="--", lw=0.9, zorder=3)
            f = flatness(h, method)
            ax.text(0.03, 0.93, f"flatness {f:.3f}", transform=ax.transAxes, ha="left", va="top",
                    fontsize=7.5, color="0.25")
            if r == 0:
                ax.set_title(ctitle, loc="center")
            if c == 0:
                ax.set_ylabel(f"{rtitle}\npoint count")
            if r == 1:
                ax.set_xlabel("Height above table (mm)")
            ax.set_xlim(10, 30); ax.set_xticks([10, 15, 20, 25, 30]); ax.set_ylim(0, 630)
    handles = [
        plt.matplotlib.lines.Line2D([], [], color="#c0271e", ls="--", lw=0.9, label="reference height $h_{\\mathrm{ref}}$"),
        plt.matplotlib.patches.Patch(facecolor="#f3d6d2", label="counted band, $h_{\\mathrm{ref}}-2$ mm to $h_{\\mathrm{ref}}$"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.03),
               handlelength=2.0, columnspacing=1.6)
    fig.tight_layout(rect=[0, 0.05, 1, 1])
    fig.savefig(out, dpi=300, facecolor="white", bbox_inches="tight")
    fig.savefig(out.replace(".png", ".pdf"), facecolor="white", bbox_inches="tight")
    print("saved", out)


if __name__ == "__main__":
    heights = np.load(HEIGHTS)
    noisy = heights + np.random.default_rng(SEED).normal(0, SIGMA_M, size=len(heights))
    print(f"n={len(heights)}")
    for name, h in (("no noise", heights), ("sigma=0.7mm", noisy)):
        print(f"{name:12s} max={flatness(h, 'max'):.3f}  pct70={flatness(h, 'pct70'):.3f}")
    draw(heights, noisy)
