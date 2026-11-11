"""Phase 3 of the shape-generalisation experiment: full-pipeline integration test.

Phase 1 measured cone's flatness band and split it off from sphere's; Phase 2 found and
fixed a caption-wording problem for prism. Both were component-level probes -- flatness on
raw height arrays, CLIP on isolated crops. This is the question only the assembled
clip+depth grounder, scored with the expanded SPAWNABLE_SHAPES vocabulary, can answer:

  1. Does an instruction naming a new shape actually get grounded to it now, in a real
     two-object scene, through the same score()/pick() path a live run uses?
  2. Does adding prism/cone to the vocabulary cost anything on an instruction naming the
     shape that was already there -- the softmax's denominator just grew from 12 entries
     to 20, and nothing before this guaranteed that dilution is free.

Six scenes (experiments/scenes_phase3/, captured by capture_phase3.sh), each pairing one
new shape against one original shape at the classic corpus positions, with an a/b position
swap so a correct pick cannot be explained by which side of the table it was on.

    cd experiments && python3 phase3_pipeline.py [grounder_name]
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src" / "mycobot_280_gazebo"))
from mycobot_280_gazebo import grounding
from mycobot_280_gazebo.object_sdf import SHAPE_WORDS, SPAWNABLE_SHAPES

HERE = Path(__file__).resolve().parent
SCENES_DIR = HERE / "scenes_phase3"

# What was actually spawned in each scene -- not reparsed from a corpus line, since these
# scenes don't belong to ground_eval.py's corpus format (one object per side, no sizes to
# vary); written out here once, the same way capture_phase3.sh's own scene:= strings were.
SCENES = {
    "cone_vs_cylinder_a": {"obj0": ("red", "cone"), "obj1": ("red", "cylinder")},
    "cone_vs_cylinder_b": {"obj0": ("red", "cylinder"), "obj1": ("red", "cone")},
    "cone_vs_sphere_a": {"obj0": ("red", "cone"), "obj1": ("red", "sphere")},
    "cone_vs_sphere_b": {"obj0": ("red", "sphere"), "obj1": ("red", "cone")},
    "prism_vs_box_a": {"obj0": ("red", "prism"), "obj1": ("red", "box")},
    "prism_vs_box_b": {"obj0": ("red", "box"), "obj1": ("red", "prism")},
}
THRESHOLD = 0.3  # grounded_detect.py's own default


def load(name, objects):
    d = SCENES_DIR / name
    scene = json.loads((d / "scene.json").read_text())
    cands = scene["candidates"]
    crops = [cv2.imread(str(d / f"cand{c['index']}.png")) for c in cands]
    geometry = []
    for c in cands:
        f = d / f"cand{c['index']}_height.npy"
        geometry.append({"width": c["width"], "extent_z": c["extent_z"],
                         "flatness": grounding.flatness(np.load(f)) if f.exists() else None})
    owner = {c["nearest"]: c["index"] for c in cands}  # one candidate per object here
    frame = cv2.imread(str(d / "frame.png"))
    return {"objects": objects, "cands": cands, "crops": crops, "frame": frame,
           "owner": owner, "geometry": geometry}


def trials_for(objects):
    """(instruction, target object name, kind) for both objects in a two-object scene."""
    out = []
    for obj_name, (colour, shape) in objects.items():
        noun = SHAPE_WORDS[shape][0]
        kind = "new-shape-direct" if shape in ("prism", "cone") else "existing+distractor"
        out.append((f"the {colour} {noun}", obj_name, kind))
    return out


def main():
    gname = sys.argv[1] if len(sys.argv) > 1 else "clip+depth"
    g = grounding.make(gname, shapes=SPAWNABLE_SHAPES)
    print(f"grounder: {g.name}\n")

    rows = []
    for name, objects in SCENES.items():
        s = load(name, objects)
        image = s["frame"] if getattr(g, "needs_image", False) else None
        for instr, target_obj, kind in trials_for(objects):
            scores = g.score(image, [c["box"] for c in s["cands"]], s["crops"], instr,
                             s["geometry"])
            want = s["owner"][target_obj]
            got = grounding.pick(scores, [c["width"] for c in s["cands"]], instr, THRESHOLD)
            rows.append((name, instr, kind, want, got, scores.tolist()))

    print(f"{'scene':20s} {'instruction':22s} {'kind':20s} {'want':5s} {'got':5s} "
          f"{'scores':30s} ok?")
    print("-" * 110)
    hits = {"new-shape-direct": 0, "existing+distractor": 0}
    totals = {"new-shape-direct": 0, "existing+distractor": 0}
    for name, instr, kind, want, got, scores in rows:
        ok = got == want
        totals[kind] += 1
        hits[kind] += int(ok)
        sc = "[" + ", ".join(f"{v:.2f}" for v in scores) + "]"
        print(f"{name:20s} {instr:22s} {kind:20s} {want:5d} {str(got):5s} {sc:30s} "
              f"{'OK' if ok else 'WRONG'}")

    print(f"\n{'kind':25s} {'accuracy':>12s}")
    print("-" * 38)
    for kind in ("new-shape-direct", "existing+distractor"):
        print(f"{kind:25s} {hits[kind]}/{totals[kind]} "
              f"({hits[kind] / totals[kind] * 100:5.1f}%)")
    th, tt = sum(hits.values()), sum(totals.values())
    print(f"{'overall':25s} {th}/{tt} ({th / tt * 100:5.1f}%)")


if __name__ == "__main__":
    main()
