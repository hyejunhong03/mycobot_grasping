"""Phase 1 of the shape-generalisation experiment: geometry-only flatness
characterisation. Reads the scenes captured by capture_phase1.sh (one object per scene,
all five SPAWNABLE_SHAPES at three sizes) and asks the one question the whole experiment
sits in front of -- does grounding.flatness() put a cone with the flat-topped shapes, with
the curved one, or neither -- using exactly the statistic ClipDepthGrounder.score() scores
real instructions with, not a reimplementation of it.

    cd experiments && python3 phase1_flatness.py
"""
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src" / "mycobot_280_gazebo"))
from mycobot_280_gazebo import grounding

HERE = Path(__file__).resolve().parent
SCENES_DIR = HERE / "scenes_phase1"
NAME_RE = re.compile(r"^(box|cylinder|sphere|prism|cone)_s(\d+)_([ab])$")


def load_all():
    by_shape = defaultdict(list)
    for d in sorted(SCENES_DIR.iterdir()):
        m = NAME_RE.match(d.name)
        if not m or not (d / "scene.json").exists():
            continue
        shape, size_code, _ = m.groups()
        size = int(size_code) / 1000.0
        scene = json.loads((d / "scene.json").read_text())
        cands = scene["candidates"]
        if len(cands) != 1:
            print(f"  {d.name}: expected 1 candidate, found {len(cands)} -- skipped")
            continue
        heights = np.load(d / "cand0_height.npy")
        flat = grounding.flatness(heights)
        by_shape[shape].append({"name": d.name, "size": size, "flatness": flat,
                                "points": len(heights), "width": cands[0]["width"]})
    return by_shape


def main():
    by_shape = load_all()
    cut = grounding.FLAT_CUT
    print(f"FLAT_CUT = {cut} (points within {grounding.TOP_BAND*1000:.1f} mm of a "
          f"candidate's own top count as \"the top\")\n")
    print(f"{'shape':10s} {'n':>3s} {'mean':>7s} {'std':>7s} {'min':>7s} {'max':>7s}  "
          f"{'side vs. FLAT_CUT':20s}")
    print("-" * 70)
    summary = {}
    for shape in ("box", "cylinder", "sphere", "prism", "cone"):
        rows = by_shape.get(shape, [])
        vals = [r["flatness"] for r in rows if r["flatness"] is not None]
        if not vals:
            print(f"{shape:10s}   0  -- no scenes captured --")
            continue
        arr = np.array(vals)
        side = ("all > cut (flat-topped)" if arr.min() > cut
                else "all < cut (curved/pointed)" if arr.max() < cut
                else "STRADDLES cut -- mixed")
        summary[shape] = arr
        print(f"{shape:10s} {len(arr):3d} {arr.mean():7.3f} {arr.std():7.3f} "
              f"{arr.min():7.3f} {arr.max():7.3f}  {side}")

    print("\nPer-instance detail:")
    for shape in ("box", "cylinder", "sphere", "prism", "cone"):
        for r in by_shape.get(shape, []):
            print(f"  {r['name']:16s} size={r['size']:.3f}  points={r['points']:4d}  "
                  f"width={r['width']*1000:5.1f}mm  flatness={r['flatness']:.3f}")

    print("\n--- Reading for FLATNESS_BAND ---")
    if "cone" in summary:
        cone = summary["cone"]
        sphere = summary.get("sphere")
        cyl = summary.get("cylinder")
        print(f"cone: {cone.mean():.3f} +/- {cone.std():.3f}  (n={len(cone)}, "
              f"range {cone.min():.3f}-{cone.max():.3f})")
        if sphere is not None:
            print(f"  vs. sphere {sphere.mean():.3f} +/- {sphere.std():.3f} "
                  f"(the existing curved/\"not flat\" reference)")
        if cyl is not None:
            print(f"  vs. cylinder {cyl.mean():.3f} +/- {cyl.std():.3f} "
                  f"(the existing flat-topped reference)")
        if cone.max() < cut:
            print(f"\n-> cone lands entirely below FLAT_CUT={cut}: recommend "
                  f"FLATNESS_BAND['cone'] = (-inf, {cut}) -- same band as sphere.")
        elif cone.min() > cut:
            print(f"\n-> cone lands entirely above FLAT_CUT={cut}: recommend "
                  f"FLATNESS_BAND['cone'] = ({cut}, inf) -- same band as cylinder.")
        else:
            print(f"\n-> cone straddles FLAT_CUT={cut} across sizes/positions: no single "
                  f"band separates it cleanly from both neighbours with the measured "
                  f"sample -- report this rather than force a band.")


if __name__ == "__main__":
    main()
