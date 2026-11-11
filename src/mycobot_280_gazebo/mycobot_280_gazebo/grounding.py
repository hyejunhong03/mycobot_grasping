"""Choosing which of several candidate objects the instruction is talking about.

Deliberately free of ROS and of Gazebo. The point of the experiment is to compare
grounders on the same scenes and the same instructions, and that comparison runs hundreds
of times per scene -- far too many to pay for a simulator launch each. Keeping this a
plain module lets the offline evaluation import it directly, and lets the node be a thin
wrapper that does nothing but supply crops.

Every backend answers the same question: given the candidate crops and one instruction,
how well does each candidate match? Choosing and refusing are then one shared rule
(`choose`), so the backends differ only in the scoring and not in the policy.
"""

import re

import cv2
import numpy as np

from .object_sdf import COLOURS, SHAPE_WORDS, SHAPES, SPAWNABLE_SHAPES

# The words the instruction may use, derived from what can actually be spawned so the two
# cannot drift apart. A vocabulary written out by hand here would keep accepting "purple"
# long after the spawner stopped being able to make one.
COLOUR_WORDS = tuple(COLOURS)
SIZE_WORDS = {"small": ("small", "little", "tiny"),
              "large": ("large", "big", "tall")}

# CLIP is trained on English. Korean text goes in as near-noise, which is a real result
# worth measuring but a poor default, so the node maps the words first and the raw-Korean
# case is measured separately as a limitation.
KOREAN = {"빨간": "red", "빨강": "red", "빨간색": "red", "붉은": "red",
          "초록": "green", "초록색": "green", "녹색": "green",
          "파란": "blue", "파랑": "blue", "파란색": "blue",
          "노란": "yellow", "노랑": "yellow", "노란색": "yellow",
          "정육면체": "cube", "큐브": "cube", "상자": "box",
          "원기둥": "cylinder", "실린더": "cylinder",
          "구": "sphere", "공": "sphere",
          "작은": "small", "큰": "large"}


def translate(text):
    """Korean attribute words to English, leaving everything else alone."""
    for k, v in KOREAN.items():
        text = text.replace(k, v)
    return text


def parse(instruction):
    """(colour, shape, size) named by the instruction; each is None if unnamed.

    Only the attributes are read. What the instruction asks to *do* is ignored, because
    every instruction in this study asks for the same action and pretending otherwise
    would put an untested branch in the middle of the experiment.
    """
    words = set(re.findall(r"[a-z]+", translate(instruction).lower()))
    colour = next((c for c in COLOUR_WORDS if c in words), None)
    shape = next((s for s, names in SHAPE_WORDS.items()
                  if words & set(names)), None)
    size = next((s for s, names in SIZE_WORDS.items()
                 if words & set(names)), None)
    return colour, shape, size


# How a colour/shape pair is put into words for the model. Several, because the wording is
# not part of the task and yet it moves the answer: reporting one number from one template
# would be reporting a choice nobody made deliberately.
# The Korean side of the same vocabulary. Only the caption changes: the crops, the target
# entries and the threshold all stay as they are, so a difference between "object" and
# "korean" is a difference in what the model does with the language and nothing else.
KO_COLOUR = {"red": "빨간", "green": "초록", "blue": "파란", "yellow": "노란"}
KO_NOUN = {"cube": "큐브", "cylinder": "원기둥", "sphere": "구", "object": "물체",
           "prism": "삼각기둥", "cone": "원뿔"}

TEMPLATES = {
    "object": lambda c, n: f"a photo of a {c} {n}",
    "korean": lambda c, n: f"{KO_COLOUR.get(c, c)} {KO_NOUN.get(n, n)} 사진",
    "table": lambda c, n: f"a photo of a {c} {n} on a table",
    "bare": lambda c, n: f"a {c} {n}",
    "render": lambda c, n: f"a 3d render of a {c} {n}",
}


def caption(colour, shape, template="object"):
    """The English caption for one colour/shape pair."""
    noun = SHAPE_WORDS[shape][0] if shape else "object"
    return TEMPLATES[template](colour or "plain", noun)


def vocabulary(shapes=SHAPES):
    """Every colour/shape pair that can be spawned, as (colour, shape) tuples.

    This is the contrast set: a crop is scored by how much of its probability mass lands
    on the instruction's caption rather than on all the other things it could have been.
    Scoring the instruction alone gives an unnormalised number that cannot be thresholded,
    because CLIP similarities sit in a narrow band whose position moves with the wording.

    Defaults to SHAPES (box/cylinder/sphere), the set every published number was measured
    against -- adding a caption changes the softmax's denominator for every other one, so
    a wider vocabulary (object_sdf.SPAWNABLE_SHAPES, for the generalisation experiment) is
    something a caller opts into, not something that happens because a shape exists.
    """
    return [(c, s) for c in COLOUR_WORDS for s in shapes]


def choose(scores, threshold):
    """Index of the winning candidate, or None to refuse.

    Refusing is a first-class outcome: an instruction naming something that is not on the
    table must produce no grasp at all, and a system that always returns its best guess
    cannot tell "wrong object" from "no such object".
    """
    scores = np.asarray(scores, dtype=float)
    if not len(scores) or not np.isfinite(scores).any():
        return None
    best = int(np.nanargmax(scores))
    return best if scores[best] >= threshold else None


def pick(scores, widths, instruction, threshold):
    """Which candidate to grasp: the grounder narrows the field, geometry settles size.

    Size is deliberately not asked of the image model. Every crop is resized before it
    reaches one, which throws away the only evidence of how big the thing was, whereas the
    depth cluster's own extent is measured to better than a millimetre. So "the small red
    cube" is two decisions: which candidates are red cubes at all, and then which of those
    is the smaller. Asking one model to do both would make the answer worse and would hide
    which half had failed.
    """
    scores = np.asarray(scores, dtype=float)
    ok = [i for i in range(len(scores)) if np.isfinite(scores[i]) and scores[i] >= threshold]
    if not ok:
        return None
    _, _, size = parse(instruction)
    if size is None or widths is None:
        return max(ok, key=lambda i: scores[i])
    return (min if size == "small" else max)(ok, key=lambda i: widths[i])


class HsvGrounder:
    """The baseline: what fraction of the crop is the named colour.

    This is the trivial rule the pretrained models have to beat. It knows nothing about
    shape, so on trials where only the shape separates target from distractor it can do no
    better than chance -- that is the point of including it, not a defect in it.
    """

    name = "hsv"
    needs_image = False

    def score(self, image, boxes, crops, instruction, geometry=None):
        colour, _, _ = parse(instruction)
        if colour is None:
            return np.zeros(len(crops))
        _, band1, band2 = COLOURS[colour]
        out = []
        for crop in crops:
            if crop is None or crop.size == 0:
                out.append(0.0)
                continue
            hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
            mask = cv2.inRange(hsv, np.array(band1[0]), np.array(band1[1]))
            if band2:
                mask |= cv2.inRange(hsv, np.array(band2[0]), np.array(band2[1]))
            out.append(float((mask > 0).mean()))
        return np.array(out)


class ClipGrounder:
    """CLIP image-text similarity, softmaxed over the full attribute vocabulary."""

    needs_image = False

    def __init__(self, repo="openai/clip-vit-base-patch32", device=None,
                 upscale=4, interpolation="nearest", template="object", shapes=SHAPES):
        import torch
        from transformers import CLIPModel, CLIPProcessor

        self.name = f"clip:{repo.rsplit('/', 1)[-1]}"
        if shapes != SHAPES:
            self.name += f"/shapes={'+'.join(shapes)}"
        self.torch = torch
        # A candidate here is about 60 px across and the model wants 224, so something has
        # to invent the difference. Which something turns out to matter more than it has
        # any right to: on the same scene, smooth interpolation had CLIP score a red cube
        # 0.435 as "a red cylinder", while nearest-neighbour dropped that to 0.059 and put
        # 0.907 on "a red cube". Cubic blends neighbouring pixels into colours the renderer
        # never produced, softening exactly the hard edges that say which shape it is.
        # Kept as arguments, not baked in, because a result that swings on this deserves to
        # be reported with the setting that produced it.
        self.upscale = upscale
        self.interpolation = interpolation
        self.template = template
        if upscale > 1:
            self.name += f"+{interpolation}x{upscale}"
        if template != "object":
            self.name += f"/{template}"
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        # No accelerate on this machine, so device_map= raises. Load then move.
        dtype = torch.float16 if self.device == "cuda" else torch.float32
        self.model = CLIPModel.from_pretrained(repo, dtype=dtype).to(self.device).eval()
        self.processor = CLIPProcessor.from_pretrained(repo)
        self.vocab = vocabulary(shapes)
        self.captions = [caption(c, s, template) for c, s in self.vocab]
        with torch.no_grad():
            batch = self.processor(text=self.captions, return_tensors="pt", padding=True)
            feats = self.model.get_text_features(**batch.to(self.device))
            self.text = feats / feats.norm(dim=-1, keepdim=True)

    def _enlarge(self, crop):
        if self.upscale <= 1:
            return crop
        how = {"nearest": cv2.INTER_NEAREST, "cubic": cv2.INTER_CUBIC,
               "linear": cv2.INTER_LINEAR}[self.interpolation]
        return cv2.resize(crop, None, fx=self.upscale, fy=self.upscale, interpolation=how)

    def _target_rows(self, instruction):
        """Which vocabulary entries count as the thing asked for.

        An instruction naming only a colour matches that colour in any shape. Collapsing
        those rows rather than picking one arbitrary shape is what keeps "the red one" from
        being scored as "the red cube".
        """
        colour, shape, _ = parse(instruction)
        rows = [i for i, (c, s) in enumerate(self.vocab)
                if (colour is None or c == colour) and (shape is None or s == shape)]
        return rows

    def _mass(self, crops, rows):
        """How much of each crop's probability lands on the given vocabulary entries."""
        out = np.zeros(len(crops))
        usable = [(i, c) for i, c in enumerate(crops) if c is not None and c.size]
        if not usable or not rows:
            return out
        rgb = [cv2.cvtColor(self._enlarge(c), cv2.COLOR_BGR2RGB) for _, c in usable]
        with self.torch.no_grad():
            batch = self.processor(images=rgb, return_tensors="pt")
            feats = self.model.get_image_features(**batch.to(self.device))
            feats = feats / feats.norm(dim=-1, keepdim=True)
            logits = feats.float() @ self.text.float().T * self.model.logit_scale.exp()
            probs = logits.softmax(dim=-1).cpu().numpy()
        for (i, _), row in zip(usable, probs):
            out[i] = float(row[rows].sum())
        return out

    def score(self, image, boxes, crops, instruction, geometry=None):
        return self._mass(crops, self._target_rows(instruction))


class Owlv2Grounder:
    """Open-vocabulary detection on the whole frame, matched back to the candidates.

    A different paradigm from CLIP: instead of being handed the candidates it finds its
    own boxes, so a disagreement between the two says something about proposal quality
    rather than about the wording.
    """

    needs_image = True

    def __init__(self, repo="google/owlv2-base-patch16-ensemble", device=None):
        import torch
        from transformers import Owlv2ForObjectDetection, Owlv2Processor

        self.name = f"owlv2:{repo.rsplit('/', 1)[-1]}"
        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        dtype = torch.float16 if self.device == "cuda" else torch.float32
        self.model = (Owlv2ForObjectDetection.from_pretrained(repo, dtype=dtype)
                      .to(self.device).eval())
        self.processor = Owlv2Processor.from_pretrained(repo)

    def score(self, image, boxes, crops, instruction, geometry=None):
        out = np.zeros(len(crops))
        if image is None or not len(boxes):
            return out
        colour, shape, _ = parse(instruction)
        query = caption(colour, shape, "bare")
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        with self.torch.no_grad():
            batch = self.processor(text=[[query]], images=rgb, return_tensors="pt")
            result = self.model(**batch.to(self.device))
            found = self.processor.post_process_grounded_object_detection(
                result, threshold=0.05,
                target_sizes=self.torch.tensor([rgb.shape[:2]]).to(self.device))[0]
        for box, sc in zip(found["boxes"].cpu().numpy(), found["scores"].cpu().numpy()):
            cx, cy = (box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0
            # Nearest candidate whose box contains the detection's centre. Centre-in-box
            # rather than IoU because the proposals are tight on the object while OWLv2
            # tends to return a looser box around it.
            for i, (x0, y0, x1, y1) in enumerate(boxes):
                if x0 <= cx <= x1 and y0 <= cy <= y1:
                    out[i] = max(out[i], float(sc))
        return out


# Points within this much of a candidate's highest point count as "the top". A cube and a
# cylinder both present a flat top and land near 0.93; a sphere's top is a curve and lands
# near 0.33. Measured over 24 candidates across 12 scenes, the two groups did not come
# within 0.5 of each other, so the cut sits in the middle of a wide empty gap rather than
# being tuned.
TOP_BAND = 0.002
FLAT_CUT = 0.6


def flatness(heights):
    """Fraction of a candidate's points that lie in its own top band."""
    heights = np.asarray(heights, dtype=float)
    if not len(heights):
        return None
    return float((heights > heights.max() - TOP_BAND).mean())


# Shapes whose top-down silhouette is a circle -- indistinguishable from each other by
# CLIP on the image alone. A cube's square and a prism's triangle are not this way, so
# those are left to ClipGrounder's own score() like any shape the picture already answers.
ROUND_SHAPES = ("cylinder", "sphere", "cone")

# Where sphere ends and cone begins. cone was the open question of the generalisation
# experiment this sits in front of -- whether a linear, pointed taper lands it with the
# flat-topped shapes, the curved one, or neither -- and experiments/phase1_flatness.py (24
# single-object scenes, 3 sizes x 2 positions each, same capture pipeline as cylinder/
# sphere, same N for both so the comparison is matched) answered it twice over: cone reads
# 0.010-0.118 (mean 0.040, n=6), well below FLAT_CUT, but also well below sphere's own
# 0.219-0.376 (n=6, same scenes/sizes/positions) -- a linear taper to a point falls off
# height faster than a sphere's curvature does, so the apex's own TOP_BAND-sized
# neighbourhood is smaller still. The two ranges don't overlap at this sample size, with a
# 0.101 gap between cone's max and sphere's min, so cone gets its own band rather than
# sharing sphere's -- depth can tell the two apart even though CLIP alone cannot
# (experiments/phase2_clip_caption.py: CLIP named every cone crop "sphere", p=0.90-0.98).
CONE_CUT = 0.17  # midpoint of the measured gap (0.118 to 0.219), not independently tuned

# The flatness band each round shape is expected to land in, half-open on the shared
# boundary so no value is in two bands at once. cylinder/sphere are the pair FLAT_CUT was
# originally measured against (see the comment above it); CONE_CUT splits sphere's old
# band in two without moving FLAT_CUT itself, so the cylinder/sphere boundary this file's
# oldest numbers were measured against is untouched.
FLATNESS_BAND = {
    "cylinder": (FLAT_CUT, float("inf")),
    "sphere": (CONE_CUT, FLAT_CUT),
    "cone": (-float("inf"), CONE_CUT),
}


class ClipDepthGrounder(ClipGrounder):
    """CLIP for what the picture can settle, depth for what it cannot.

    Measurement drove this rather than taste. Looking down at the table, a cylinder and a
    sphere project the same circle: CLIP called a blue cylinder "a blue sphere" with 0.947
    confidence, which given that image is not really wrong. Depth has the opposite problem
    -- the flatness of a cube and of a cylinder came out 0.937 and 0.931, indistinguishable
    -- but it separates a sphere from either at 0.33 against 0.93.

    So neither sense can name all three shapes and between them they can. The picture is
    asked only whether the thing is square or round, which is what it can see, and the
    depth is asked only whether a round thing is flat-topped, which is what it can measure.
    """

    def __init__(self, *args, **kw):
        super().__init__(*args, **kw)
        self.name = self.name.replace("clip:", "clip+depth:")

    def score(self, image, boxes, crops, instruction, geometry=None):
        colour, shape, _ = parse(instruction)
        if shape not in ROUND_SHAPES or geometry is None:
            # A cube, a prism, or an instruction that named no shape: nothing for depth
            # to add -- CLIP's own score already answers these from the picture alone.
            return super().score(image, boxes, crops, instruction, geometry)
        if shape not in FLATNESS_BAND:
            raise NotImplementedError(
                f"no flatness band measured for {shape!r} yet -- run the geometry-only "
                f"characterisation step (flatness distribution vs. the existing shapes) "
                f"before scoring instructions that name it")
        lo, hi = FLATNESS_BAND[shape]
        # What CLIP is actually able to report here is "a round thing of this colour", so
        # that is what it is asked for -- summing every round shape's rows rather than
        # trusting its split between them.
        rows = [i for i, (c, sh) in enumerate(self.vocab)
                if (colour is None or c == colour) and sh in ROUND_SHAPES]
        round_mass = self._mass(crops, rows)
        out = np.zeros(len(crops))
        for i, g in enumerate(geometry or []):
            if i >= len(out):
                break
            flat = g.get("flatness")
            if flat is None:
                out[i] = round_mass[i]
                continue
            out[i] = round_mass[i] if lo <= flat < hi else 0.0
        return out


def make(name, **kw):
    """A grounder by name. `hsv` needs nothing installed and always works."""
    if name == "hsv":
        return HsvGrounder()
    if name == "clip":
        return ClipGrounder(**kw)
    if name == "clip-large":
        return ClipGrounder(repo="openai/clip-vit-large-patch14", **kw)
    # The same model with the preprocessing that measurement showed to be worse, kept so
    # the sensitivity can be reported as a number rather than described.
    if name == "clip-cubic":
        return ClipGrounder(interpolation="cubic", **kw)
    if name == "clip-raw":
        return ClipGrounder(upscale=1, **kw)
    if name == "clip+depth":
        return ClipDepthGrounder(**kw)
    # Same model, same crops, Korean captions. CLIP's training is English, so this is
    # expected to do badly -- it is measured rather than asserted, because "the front end
    # maps the words first" is only a defensible design if the cost of not doing so is
    # known.
    if name == "clip-korean":
        return ClipGrounder(template="korean", **kw)
    if name == "owlv2":
        return Owlv2Grounder(**kw)
    raise ValueError(f"unknown grounder {name!r}; have "
                     "['hsv', 'clip', 'clip+depth', 'clip-large', 'clip-cubic', "
                     "'clip-raw', 'owlv2']")
