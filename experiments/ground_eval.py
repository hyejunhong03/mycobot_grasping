"""Compare grounders on the captured scenes, offline.

Nothing here launches a simulator. Each scene was captured once; every grounder and every
instruction then reads the same crops, so a difference in the table is a difference
between the grounders and not between two runs of Gazebo.

Usage:  python3 ground_eval.py hsv clip clip-cubic
"""

import json
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

# Naming the package tree here rather than relying on the shell having been sourced:
# this script is meant to run without ROS on the path at all.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src" / "mycobot_280_gazebo"))
sys.path.insert(0, str(Path(__file__).parent))
from instructions import instructions_for

from mycobot_280_gazebo import grounding
from mycobot_280_gazebo.object_sdf import COLOURS, SHAPE_WORDS, SHAPES, parse_scene

HERE = Path(__file__).resolve().parent
# Which corpus to read. Kept as environment rather than hard-coded so a second, harder
# corpus can be evaluated by the same code -- two copies of this script would drift.
CORPUS_FILE = Path(os.environ.get("CORPUS_FILE", HERE / "corpus.txt"))
SCENES_DIR = Path(os.environ.get("SCENES_DIR", HERE / "scenes"))
THRESHOLDS = [0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.7]




def load(name, spec):
    d = SCENES_DIR / name
    if not (d / "scene.json").exists():
        return None
    scene = json.loads((d / "scene.json").read_text())
    cands = scene["candidates"]
    crops = [cv2.imread(str(d / f"cand{c['index']}.png")) for c in cands]
    # The heights the candidate was made of, so shape can be asked of the geometry too.
    geometry = []
    for c in cands:
        f = d / f"cand{c['index']}_height.npy"
        geometry.append({"width": c["width"], "extent_z": c["extent_z"],
                         "flatness": grounding.flatness(np.load(f)) if f.exists() else None})
    frame = cv2.imread(str(d / "frame.png"))
    # Which candidate is which spawned object. A capture where two candidates claim the
    # same object, or where one object drew no candidate, cannot score an instruction
    # naming it, and is reported rather than quietly averaged away.
    owner = {}
    for c in cands:
        owner.setdefault(c["nearest"], []).append(c["index"])
    return {"dir": d, "objects": parse_scene(spec), "cands": cands, "crops": crops,
            "frame": frame, "owner": owner, "geometry": geometry}


def main():
    names = sys.argv[1:] or ["hsv"]
    corpus = [ln.split("|", 1) for ln in CORPUS_FILE.read_text().strip().split("\n")
              if ln.strip() and not ln.startswith("#")]
    print(f"코퍼스 {CORPUS_FILE.name}, 장면 디렉터리 {SCENES_DIR.name}")
    scenes = []
    for name, spec in corpus:
        s = load(name, spec)
        if s is None:
            print(f"  {name}: 캡처 없음 -- 건너뜀")
            continue
        s["name"] = name
        scenes.append(s)
    print(f"장면 {len(scenes)}개 / 코퍼스 {len(corpus)}개\n")

    trials = []
    for s in scenes:
        for instr, target, kind in instructions_for(s["objects"]):
            if target is not None:
                got = s["owner"].get(target, [])
                if len(got) != 1:
                    continue  # this object drew no candidate, or shares one
                want = got[0]
            else:
                want = None
            trials.append((s, instr, want, kind))
    kinds = Counter(k for _, _, _, k in trials)
    print("시행:", dict(kinds), "\n")

    rows = []
    for gname in names:
        try:
            g = grounding.make(gname)
        except Exception as exc:
            print(f"{gname}: 만들 수 없음 -- {exc}")
            continue
        cache = {}
        for s, instr, want, kind in trials:
            k = (s["name"], instr)
            if k not in cache:
                image = s["frame"] if getattr(g, "needs_image", False) else None
                cache[k] = g.score(image, [c["box"] for c in s["cands"]],
                                   s["crops"], instr, s["geometry"])
        for th in THRESHOLDS:
            hit = defaultdict(int)
            tot = defaultdict(int)
            for s, instr, want, kind in trials:
                sc = cache[(s["name"], instr)]
                got = grounding.pick(sc, [c["width"] for c in s["cands"]], instr, th)
                tot[kind] += 1
                if got == want:
                    hit[kind] += 1
            rows.append((g.name, th, dict(hit), dict(tot)))

    print(f"{'접지기':28s} {'문턱':>5s} {'표적:네모':>11s} {'표적:동그라미':>13s} "
          f"{'거절:같은색':>12s} {'거절:원형혼동':>13s} {'거절:다른색':>12s} {'전체':>12s}")
    print("-" * 116)
    for name, th, hit, tot in rows:
        def cell(k):
            if not tot.get(k):
                return "        -"
            return f"{hit.get(k,0)}/{tot[k]} {hit.get(k,0)/tot[k]*100:5.1f}%"
        allh, allt = sum(hit.values()), sum(tot.values())
        whole = f"{allh}/{allt} {allh/allt*100:5.1f}%"
        print(f"{name:28s} {th:5.2f} {cell('present-square'):>11s} "
              f"{cell('present-round'):>13s} {cell('absent-near'):>12s} "
              f"{cell('absent-round'):>13s} {cell('absent-far'):>12s} {whole:>12s}")


if __name__ == "__main__":
    main()
