"""Phase 2 follow-up: is prism's CLIP-caption failure the geometry or the word?

phase2_clip_caption.py found CLIP naming every prism crop "cone" rather than "prism", but
with much more of the true caption's probability mass surviving than cylinder/cone's own
confusions (0.14-0.28 vs 0.01-0.07) -- a different signature to "the picture doesn't show
it", which is the usual answer to a shape confusion in this codebase. The wording itself is
a live suspect: SHAPE_WORDS["prism"] = ("prism", "wedge", "triangle"), and "prism" in CLIP's
training data likely means a glass optical prism more often than a triangular solid block,
while "triangle" names the silhouette this shape alone has among SPAWNABLE_SHAPES.

Swaps only the prism row's wording (all four colours, so the vocabulary's denominator
stays the size it always is) and reruns the same six prism crops under each of
SHAPE_WORDS["prism"]'s three aliases, to see whether "triangle" recovers what "prism" lost.
Not kept as a reusable tool past this one question -- same convention noise_sweep_rigor.py
documents for a percentile ablation it ran once and folded the answer back in rather than
keeping a third sweep script around.

    cd experiments && python3 phase2b_prism_wording.py
"""
import re
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src" / "mycobot_280_gazebo"))
from mycobot_280_gazebo import grounding
from mycobot_280_gazebo.object_sdf import COLOURS, SHAPE_WORDS, SPAWNABLE_SHAPES

HERE = Path(__file__).resolve().parent
SCENES_DIR = HERE / "scenes_phase1"
NAME_RE = re.compile(r"^prism_s(\d+)_([ab])$")
WORDS = ("prism", "wedge", "triangle")  # every alias in SHAPE_WORDS["prism"], any order


def load_prism_crops():
    items = []
    for d in sorted(SCENES_DIR.iterdir()):
        m = NAME_RE.match(d.name)
        if not m or not (d / "cand0.png").exists():
            continue
        items.append({"name": d.name, "crop": cv2.imread(str(d / "cand0.png"))})
    return items


def main():
    items = load_prism_crops()
    print(f"{len(items)} prism crops\n")

    g = grounding.make("clip", shapes=SPAWNABLE_SHAPES)
    base_vocab = list(g.vocab)  # [(colour, shape), ...] -- order matches g.text's rows

    rgb = [cv2.cvtColor(g._enlarge(it["crop"]), cv2.COLOR_BGR2RGB) for it in items]
    with g.torch.no_grad():
        batch = g.processor(images=rgb, return_tensors="pt")
        feats = g.model.get_image_features(**batch.to(g.device))
        feats = feats / feats.norm(dim=-1, keepdim=True)
    image_feats = feats.float()

    true_idx_red_prism = base_vocab.index(("red", "prism"))

    print(f"{'word':10s} {'top-1 acc':>10s} {'p(true) mean':>13s} {'p(true) range':>18s} "
          f"{'most common top-1':>20s}")
    print("-" * 78)
    # Swap out whichever noun caption() currently uses, not the literal "prism": this
    # experiment is why SHAPE_WORDS["prism"][0] became "triangle", so matching on "prism"
    # finds nothing and every row comes out identical with no error.
    default_noun = SHAPE_WORDS["prism"][0]

    for word in WORDS:
        captions = [
            grounding.caption(colour, "prism", "object").replace(
                f" {default_noun}", f" {word}")
            if shape == "prism" else grounding.caption(colour, shape, "object")
            for colour, shape in base_vocab
        ]
        with g.torch.no_grad():
            tbatch = g.processor(text=captions, return_tensors="pt", padding=True)
            tfeats = g.model.get_text_features(**tbatch.to(g.device))
            text_feats = (tfeats / tfeats.norm(dim=-1, keepdim=True)).float()
            logits = image_feats @ text_feats.T * g.model.logit_scale.exp()
            probs = logits.softmax(dim=-1).cpu().numpy()

        top1s = [base_vocab[int(np.argmax(row))] for row in probs]
        hits = sum(1 for c, s in top1s if s == "prism")
        p_true = probs[:, true_idx_red_prism]
        common = max(set(top1s), key=top1s.count)
        print(f"{word:10s} {f'{hits}/{len(items)}':>10s} {p_true.mean():13.3f} "
              f"{p_true.min():.3f}-{p_true.max():>9.3f}   {common[0]+' '+common[1]:>18s}")


if __name__ == "__main__":
    main()
