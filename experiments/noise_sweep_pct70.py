"""70th-percentile flatness statistic, full 24-scene corpora: the headline noise-robustness run.

noise_sweep_rigor.py compared the original (max-based) statistic against a 90th-percentile
reference and found 90th already a large improvement. A follow-up percentile ablation (not
kept as a script -- run once, inline) swept the percentile itself from 60 to 100 and found 70
meaningfully more robust than 90 under noise, despite a *narrower* nominal margin to FLAT_CUT
at sigma=0: a lower percentile is a lower-variance statistic (less sensitive to any single
point's noisy draw), which matters more under jitter than the margin's raw size. This script
fixes that choice and reruns it on the full corpora (60 candidates / 146+146 instructions) that
noise_sweep_rigor.py uses, over the sigma range where the original statistic and CLIP's own
floor (90.4%/85.6%, Table~II) bracket the result.
"""

import sys
from pathlib import Path
from collections import defaultdict

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src" / "mycobot_280_gazebo"))
sys.path.insert(0, str(Path(__file__).parent))
from mycobot_280_gazebo import grounding
from instructions import instructions_for
from noise_sweep import load_raw
from noise_sweep_rigor import grounding_once

TOP_BAND = grounding.TOP_BAND
FLAT_CUT = grounding.FLAT_CUT


def flat70(heights):
    heights = np.asarray(heights, dtype=float)
    if not len(heights):
        return None
    ref = np.percentile(heights, 70)
    return float((heights > ref - TOP_BAND).mean())


FINE_SIGMAS_MM = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.2, 1.5, 2.0]
N_SEEDS_FLAT = 30


def part1_flatness():
    scenes_2 = load_raw("scenes", "corpus.txt")
    scenes_3 = load_raw("scenes2", "corpus2.txt")
    print(f"{'잡음(mm)':>8s}  {'70퍼센타일 오분류(/60)':>20s}  {'70pct gap':>12s}")
    for sigma_mm in FINE_SIGMAS_MM:
        sigma_m = sigma_mm / 1000.0
        mis_counts = []
        gap_last = None
        for seed in range(N_SEEDS_FLAT):
            rng = np.random.default_rng(seed)
            by_shape = defaultdict(list)
            for scenes in (scenes_2, scenes_3):
                for s in scenes:
                    for h, shape in zip(s["heights"], s["shapes"]):
                        if not len(h):
                            continue
                        hn = h + rng.normal(0, sigma_m, size=len(h)) if sigma_m > 0 else h
                        by_shape[shape].append(flat70(hn))
            flat_tops = by_shape["box"] + by_shape["cylinder"]
            spheres = by_shape["sphere"]
            mis = (sum(1 for v in flat_tops if v < FLAT_CUT)
                   + sum(1 for v in spheres if v >= FLAT_CUT))
            mis_counts.append(mis)
            gap_last = (min(flat_tops) - max(spheres)) if flat_tops and spheres else float("nan")
        arr = np.array(mis_counts)
        print(f"{sigma_mm:8.1f}  {arr.mean():10.1f} ± {arr.std():4.1f}        {gap_last:12.3f}")


CROSSOVER_SIGMAS_MM = [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0]
N_SEEDS_GROUNDING = 5
THRESHOLD = 0.2


def part2_grounding():
    scenes_2 = load_raw("scenes", "corpus.txt")
    scenes_3 = load_raw("scenes2", "corpus2.txt")
    g = grounding.make("clip+depth")
    print(f"\n{'잡음(mm)':>8s}  {'2물체 지목정확도':>16s}  {'3물체 지목정확도':>16s}")
    for sigma_mm in CROSSOVER_SIGMAS_MM:
        a2, a3 = [], []
        for seed in range(N_SEEDS_GROUNDING):
            h2, t2 = grounding_once(scenes_2, sigma_mm, flat70, g, seed)
            h3, t3 = grounding_once(scenes_3, sigma_mm, flat70, g, seed)
            a2.append(h2 / t2 * 100)
            a3.append(h3 / t3 * 100)
        a2, a3 = np.array(a2), np.array(a3)
        print(f"{sigma_mm:8.1f}  {a2.mean():10.1f}±{a2.std():4.1f}%  {a3.mean():10.1f}±{a3.std():4.1f}%")


if __name__ == "__main__":
    part1_flatness()
    part2_grounding()
