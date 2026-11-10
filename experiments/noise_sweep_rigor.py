"""Multi-seed, finer-grid follow-up to noise_sweep.py's single-draw pilot.

The pilot (noise_sweep.py) used one random draw per sigma level, which is enough to see
the shape of the collapse but not enough to state a breakdown point as a number: at a
single sigma near the transition, one unlucky draw could misclassify a candidate that
would have survived nine times out of ten. This script repeats each sigma level over many
independent noise draws and reports mean +/- std, with the grid refined specifically in
the 0.0-1.5 mm band where both the original (max-based) and the 90th-percentile flatness
statistic were seen to transition in the pilot.

Two parts:
  1. Flatness-only (no CLIP, seconds): how the 60-candidate misclassification count and the
     flat/sphere gap behave under repeated noise draws, original vs 90th-percentile.
  2. Full clip+depth grounding accuracy (CLIP inference, the slow part): same comparison,
     fewer seeds because each one re-scores both 146-instruction corpora.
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

TOP_BAND = grounding.TOP_BAND
FLAT_CUT = grounding.FLAT_CUT


def flat90(heights):
    heights = np.asarray(heights, dtype=float)
    if not len(heights):
        return None
    ref = np.percentile(heights, 90)
    return float((heights > ref - TOP_BAND).mean())


STATS = {"max(원래)": grounding.flatness, "90퍼센타일": flat90}
FINE_SIGMAS_MM = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.2, 1.5, 2.0]
N_SEEDS_FLAT = 30


def part1_flatness():
    scenes_2 = load_raw("scenes", "corpus.txt")
    scenes_3 = load_raw("scenes2", "corpus2.txt")
    print("=" * 110)
    print(f"1. 다중 시드({N_SEEDS_FLAT}회) 평평함 통계량 — 오분류 개수(60개 후보 중) 평균±표준편차")
    print("=" * 110)
    print(f"{'잡음(mm)':>8s}  {'max(원래) 오분류':>20s}  {'90퍼센타일 오분류':>20s}  "
          f"{'max gap':>12s}  {'90pct gap':>12s}")
    for sigma_mm in FINE_SIGMAS_MM:
        sigma_m = sigma_mm / 1000.0
        mis_counts = {name: [] for name in STATS}
        gap_last = {}
        for seed in range(N_SEEDS_FLAT):
            rng = np.random.default_rng(seed)
            for name, fn in STATS.items():
                by_shape = defaultdict(list)
                for scenes in (scenes_2, scenes_3):
                    for s in scenes:
                        for h, shape in zip(s["heights"], s["shapes"]):
                            if not len(h):
                                continue
                            hn = h + rng.normal(0, sigma_m, size=len(h)) if sigma_m > 0 else h
                            by_shape[shape].append(fn(hn))
                flat_tops = by_shape["box"] + by_shape["cylinder"]
                spheres = by_shape["sphere"]
                mis = (sum(1 for v in flat_tops if v < FLAT_CUT)
                       + sum(1 for v in spheres if v >= FLAT_CUT))
                mis_counts[name].append(mis)
                gap_last[name] = (min(flat_tops) - max(spheres)) if flat_tops and spheres else float("nan")
        row = []
        for name in STATS:
            arr = np.array(mis_counts[name])
            row.append(f"{arr.mean():5.1f} ± {arr.std():4.1f}")
        print(f"{sigma_mm:8.1f}  {row[0]:>20s}  {row[1]:>20s}  "
              f"{gap_last['max(원래)']:12.3f}  {gap_last['90퍼센타일']:12.3f}")


CROSSOVER_SIGMAS_MM = [0.0, 0.3, 0.5, 0.7, 1.0, 1.3, 1.5]
N_SEEDS_GROUNDING = 5
THRESHOLD = 0.2


def grounding_once(scenes, sigma_mm, stat_fn, g, seed):
    sigma_m = sigma_mm / 1000.0
    rng = np.random.default_rng(seed)
    trials = []
    for s in scenes:
        for instr, target, kind in instructions_for(s["objects"]):
            if target is not None:
                got = s["owner"].get(target, [])
                if len(got) != 1:
                    continue
                want = got[0]
            else:
                want = None
            trials.append((s, instr, want, kind))
    hit = tot = 0
    for s, instr, want, kind in trials:
        geometry = []
        for c, h in zip(s["cands"], s["heights"]):
            if len(h):
                hn = h + rng.normal(0, sigma_m, size=len(h)) if sigma_m > 0 else h
                flat = stat_fn(hn)
            else:
                flat = None
            geometry.append({"width": c["width"], "extent_z": c["extent_z"], "flatness": flat})
        sc = g.score(None, [c["box"] for c in s["cands"]], s["crops"], instr, geometry)
        got = grounding.pick(sc, [c["width"] for c in s["cands"]], instr, THRESHOLD)
        tot += 1
        if got == want:
            hit += 1
    return hit, tot


def part2_grounding():
    scenes_2 = load_raw("scenes", "corpus.txt")
    scenes_3 = load_raw("scenes2", "corpus2.txt")
    g = grounding.make("clip+depth")
    print()
    print("=" * 110)
    print(f"2. 다중 시드({N_SEEDS_GROUNDING}회) 전체 clip+depth 지목정확도 — 평균±표준편차 (문턱 0.2)")
    print("=" * 110)
    print(f"{'잡음(mm)':>8s}  {'max 2물체':>14s}  {'max 3물체':>14s}  "
          f"{'90pct 2물체':>14s}  {'90pct 3물체':>14s}")
    for sigma_mm in CROSSOVER_SIGMAS_MM:
        accs = {name: {"2": [], "3": []} for name in STATS}
        for seed in range(N_SEEDS_GROUNDING):
            for name, fn in STATS.items():
                h2, t2 = grounding_once(scenes_2, sigma_mm, fn, g, seed)
                h3, t3 = grounding_once(scenes_3, sigma_mm, fn, g, seed)
                accs[name]["2"].append(h2 / t2 * 100)
                accs[name]["3"].append(h3 / t3 * 100)
        cells = []
        for name in STATS:
            for k in ("2", "3"):
                arr = np.array(accs[name][k])
                cells.append(f"{arr.mean():5.1f}±{arr.std():4.1f}%")
        print(f"{sigma_mm:8.1f}  {cells[0]:>14s}  {cells[1]:>14s}  {cells[2]:>14s}  {cells[3]:>14s}")


if __name__ == "__main__":
    part1_flatness()
    part2_grounding()
