"""How much synthetic depth noise the flatness cue and clip+depth grounding survive.

No real RGB-D sensor is on hand, so the robustness claim this script makes is: perturb the
already-captured, noiseless simulated depth (`cand*_height.npy`, one array of per-point
signed heights-above-table per candidate) with independent per-point Gaussian noise, and
see at what magnitude the cube/cylinder-vs-sphere separation (grounding.py's FLAT_CUT=0.6
over the fraction-in-top-band statistic) and the 146/146 clip+depth grounding result
start to break down.

Noise model: homoscedastic per-point Gaussian, height_noisy = height + N(0, sigma^2).
This stands in for sensor axial noise. Real structured-light/ToF RGB-D axial noise is
known to grow roughly quadratically with working distance (Nguyen et al., "Modeling
Kinect Sensor Noise for Improved 3D Reconstruction and Tracking", 3DIMPVT 2012) rather
than being constant -- a single sigma is a simplification, defensible here only because
every candidate in these captures sits at roughly the same eye-in-hand working distance
(the gripper camera looks straight down from a fixed pick height), so the quadratic term
is nearly a constant offset across the corpus rather than a swing we are hiding. A sweep
is reported, not one number, precisely because no measured coefficient justifies picking
a single sigma as "the" realistic one; the sweep's job is to locate the breakdown point
relative to published close-range (0.2-0.6 m) commercial RGB-D noise magnitudes
(sub-mm to a few mm std), not to claim the exact mm figure for any one device.

Nothing here launches a simulator or writes back to the capture files -- it perturbs the
loaded arrays in memory, once per sigma, and reuses the exact same flatness() and
ClipDepthGrounder scoring code the paper's numbers came from.
"""

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src" / "mycobot_280_gazebo"))
sys.path.insert(0, str(Path(__file__).parent))
from instructions import instructions_for

from mycobot_280_gazebo import grounding
from mycobot_280_gazebo.object_sdf import parse_scene

H = Path(__file__).resolve().parent
SIGMAS_MM = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 5.0, 7.0, 10.0]
THRESHOLD = 0.2  # the clip+depth operating point reported in the paper
RNG_SEED = 0


def load_raw(scenes_name, corpus_name):
    """Same shape as ground_eval.load(), but keeps the un-perturbed height array per
    candidate instead of a precomputed flatness, so noise can be added per sigma."""
    corpus = [ln.split("|", 1) for ln in (H / corpus_name).read_text().strip().split("\n")
              if ln.strip() and not ln.startswith("#")]
    scenes = []
    for name, spec in corpus:
        d = H / scenes_name / name
        if not (d / "scene.json").exists():
            continue
        scene = json.loads((d / "scene.json").read_text())
        cands = scene["candidates"]
        heights = []
        shapes = []
        objs = {o["name"]: o for o in parse_scene(spec)}
        for c in cands:
            f = d / f"cand{c['index']}_height.npy"
            heights.append(np.load(f) if f.exists() else np.array([]))
            shapes.append(objs[c["nearest"]]["shape"])
        crops = [cv2.imread(str(d / f"cand{c['index']}.png")) for c in cands]
        frame = cv2.imread(str(d / "frame.png"))
        owner = {}
        for c in cands:
            owner.setdefault(c["nearest"], []).append(c["index"])
        scenes.append({"name": name, "dir": d, "objects": parse_scene(spec), "cands": cands,
                        "crops": crops, "frame": frame, "owner": owner,
                        "heights": heights, "shapes": shapes})
    return scenes


def noisy_flatness(heights, sigma_m, rng):
    if sigma_m <= 0 or not len(heights):
        return grounding.flatness(heights)
    return grounding.flatness(heights + rng.normal(0.0, sigma_m, size=len(heights)))


def flatness_report(all_scenes, sigma_mm):
    sigma_m = sigma_mm / 1000.0
    rng = np.random.default_rng(RNG_SEED)
    by_shape = defaultdict(list)
    for scenes in all_scenes:
        for s in scenes:
            for h, shape in zip(s["heights"], s["shapes"]):
                if len(h):
                    by_shape[shape].append(noisy_flatness(h, sigma_m, rng))
    flat_tops = [v for sh in ("box", "cylinder") for v in by_shape[sh]]
    spheres = by_shape["sphere"]
    misclassified = sum(1 for v in flat_tops if v < grounding.FLAT_CUT)
    misclassified += sum(1 for v in spheres if v >= grounding.FLAT_CUT)
    total = len(flat_tops) + len(spheres)
    gap = (min(flat_tops) - max(spheres)) if flat_tops and spheres else float("nan")
    return {
        "box": (np.mean(by_shape["box"]), np.std(by_shape["box"]), len(by_shape["box"])),
        "cylinder": (np.mean(by_shape["cylinder"]), np.std(by_shape["cylinder"]), len(by_shape["cylinder"])),
        "sphere": (np.mean(spheres), np.std(spheres), len(spheres)),
        "gap": gap, "misclassified": misclassified, "total": total,
    }


def grounding_report(scenes, sigma_mm):
    sigma_m = sigma_mm / 1000.0
    rng = np.random.default_rng(RNG_SEED)
    g = grounding.make("clip+depth")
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
        geometry = [{"width": c["width"], "extent_z": c["extent_z"],
                     "flatness": noisy_flatness(h, sigma_m, rng) if len(h) else None}
                    for c, h in zip(s["cands"], s["heights"])]
        sc = g.score(None, [c["box"] for c in s["cands"]], s["crops"], instr, geometry)
        got = grounding.pick(sc, [c["width"] for c in s["cands"]], instr, THRESHOLD)
        tot += 1
        if got == want:
            hit += 1
    return hit, tot


def main():
    scenes_2obj = load_raw("scenes", "corpus.txt")
    scenes_3obj = load_raw("scenes2", "corpus2.txt")
    print(f"장면: 2물체 {len(scenes_2obj)}개, 3물체 {len(scenes_3obj)}개\n")

    print("=" * 100)
    print("1. 평평함 통계량 — 잡음(mm)에 따른 박스/원기둥 vs 구 분리")
    print("=" * 100)
    print(f"{'잡음(mm)':>8s} {'box':>22s} {'cylinder':>22s} {'sphere':>22s} "
          f"{'빈 구간':>8s} {'오분류':>10s}")
    for sigma_mm in SIGMAS_MM:
        r = flatness_report([scenes_2obj, scenes_3obj], sigma_mm)
        def cell(k):
            m, sd, n = r[k]
            return f"{m:.3f}±{sd:.3f} n={n}"
        print(f"{sigma_mm:8.1f} {cell('box'):>22s} {cell('cylinder'):>22s} "
              f"{cell('sphere'):>22s} {r['gap']:8.3f} {r['misclassified']:3d}/{r['total']:<6d}")

    print()
    print("=" * 100)
    print("2. clip+depth 전체 지목 정확도 — 잡음(mm)에 따른 변화 (문턱 0.2)")
    print("=" * 100)
    print(f"{'잡음(mm)':>8s} {'2물체 코퍼스':>16s} {'3물체 코퍼스':>16s}")
    for sigma_mm in SIGMAS_MM:
        h2, t2 = grounding_report(scenes_2obj, sigma_mm)
        h3, t3 = grounding_report(scenes_3obj, sigma_mm)
        print(f"{sigma_mm:8.1f} {h2:3d}/{t2:<3d} {h2/t2*100:5.1f}%      "
              f"{h3:3d}/{t3:<3d} {h3/t3*100:5.1f}%")


if __name__ == "__main__":
    main()
