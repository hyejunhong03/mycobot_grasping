"""Phase 2 of the shape-generalisation experiment: CLIP-caption-only test.

Phase 1 (phase1_flatness.py) asked the depth cue a shape question. This asks CLIP the
same question through the channel ClipGrounder actually uses it in production: given one
of the crops Phase 1 already captured, does CLIP's own image-text similarity put the most
probability mass on the caption naming its *actual* shape, out of the full five-shape
vocabulary -- with no depth cue involved at all, and no instruction narrowing the
candidates down first. Box/cylinder/sphere are the already-published reference point;
prism/cone are the open question, because every published CLIP number was measured
against a three-shape caption set that never had to compete against a cone.

    cd experiments && python3 phase2_clip_caption.py
"""
import re
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src" / "mycobot_280_gazebo"))
from mycobot_280_gazebo import grounding
from mycobot_280_gazebo.object_sdf import SPAWNABLE_SHAPES

HERE = Path(__file__).resolve().parent
SCENES_DIR = HERE / "scenes_phase1"
NAME_RE = re.compile(r"^(box|cylinder|sphere|prism|cone)_s(\d+)_([ab])$")


def load_crops():
    items = []
    for d in sorted(SCENES_DIR.iterdir()):
        m = NAME_RE.match(d.name)
        if not m or not (d / "cand0.png").exists():
            continue
        shape, size_code, _ = m.groups()
        crop = cv2.imread(str(d / "cand0.png"))
        items.append({"name": d.name, "shape": shape, "size": int(size_code) / 1000.0,
                     "crop": crop})
    return items


def main():
    items = load_crops()
    print(f"{len(items)} crops loaded from {SCENES_DIR.name}\n")

    g = grounding.make("clip", shapes=SPAWNABLE_SHAPES)
    print(f"vocabulary: {len(g.vocab)} captions over shapes {sorted(SPAWNABLE_SHAPES)}\n")

    rgb = [cv2.cvtColor(g._enlarge(it["crop"]), cv2.COLOR_BGR2RGB) for it in items]
    with g.torch.no_grad():
        batch = g.processor(images=rgb, return_tensors="pt")
        feats = g.model.get_image_features(**batch.to(g.device))
        feats = feats / feats.norm(dim=-1, keepdim=True)
        logits = feats.float() @ g.text.float().T * g.model.logit_scale.exp()
        probs = logits.softmax(dim=-1).cpu().numpy()

    hits = defaultdict(int)
    totals = defaultdict(int)
    confusion = defaultdict(lambda: defaultdict(int))
    print(f"{'scene':16s} {'true':9s} {'predicted':24s} {'p(true)':>8s} {'p(top1)':>8s}  "
          f"{'correct?':8s}")
    print("-" * 80)
    for it, row in zip(items, probs):
        true_colour, true_shape = "red", it["shape"]
        true_idx = g.vocab.index((true_colour, true_shape))
        top1 = int(np.argmax(row))
        pred_colour, pred_shape = g.vocab[top1]
        correct = pred_shape == true_shape  # colour is always "red" here, so this is a
                                            # shape-naming test, matching what Phase 2 asks
        totals[true_shape] += 1
        hits[true_shape] += int(correct)
        confusion[true_shape][pred_shape] += 1
        print(f"{it['name']:16s} {true_shape:9s} {pred_colour+' '+pred_shape:24s} "
              f"{row[true_idx]:8.3f} {row[top1]:8.3f}  {'OK' if correct else 'WRONG'}")

    print(f"\n{'shape':10s} {'top-1 shape accuracy':>22s}")
    print("-" * 34)
    for shape in ("box", "cylinder", "sphere", "prism", "cone"):
        if totals[shape]:
            print(f"{shape:10s} {hits[shape]}/{totals[shape]} "
                  f"({hits[shape] / totals[shape] * 100:5.1f}%)")
    overall_hit, overall_tot = sum(hits.values()), sum(totals.values())
    print(f"{'overall':10s} {overall_hit}/{overall_tot} "
          f"({overall_hit / overall_tot * 100:5.1f}%)")

    print("\nConfusion (true shape -> predicted shape counts), new shapes only:")
    for shape in ("prism", "cone"):
        if confusion[shape]:
            print(f"  {shape}: {dict(confusion[shape])}")


if __name__ == "__main__":
    main()
