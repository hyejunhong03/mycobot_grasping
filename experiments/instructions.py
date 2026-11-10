"""Which instructions a scene affords, and what the right answer to each is.

Shared by the offline grounder evaluation and by the end-to-end runner. If each had its
own copy, one could start asking for "the large red cube" while the other still generated
"the red cube", and the two sets of numbers would stop being about the same thing without
anything failing.
"""

import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src" / "mycobot_280_gazebo"))
from mycobot_280_gazebo.object_sdf import COLOURS, SHAPE_WORDS, SHAPES

ROUND = ("cylinder", "sphere")


def instructions_for(objs):
    """[(instruction, target name or None, kind)] for one scene's objects.

    Both what is there and what is not: a system that never refuses looks perfect until it
    is asked for something the table does not hold.
    """
    key = lambda o: (o["colour"], o["shape"])
    counts = Counter(key(o) for o in objs)
    out = []
    for o in objs:
        noun = SHAPE_WORDS[o["shape"]][0]
        kind = "present-round" if o["shape"] in ROUND else "present-square"
        if counts[key(o)] == 1:
            out.append((f"the {o['colour']} {noun}", o["name"], kind))
            continue
        # Same colour and same shape: only size separates them, and size is settled by the
        # measured width rather than by the image.
        same = [x for x in objs if key(x) == key(o)]
        if len({x["size"] for x in same}) == len(same):
            word = "small" if o["size"] == min(x["size"] for x in same) else "large"
            out.append((f"the {word} {o['colour']} {noun}", o["name"], kind))
    present = {key(o) for o in objs}
    colours_here = {o["colour"] for o in objs}
    for c in COLOURS:
        for sh in SHAPES:
            if (c, sh) in present:
                continue
            # Absences differ in difficulty. Asking for a round shape when a round thing of
            # that colour is on the table is not a fair refusal to demand of one overhead
            # view: a cylinder and a sphere project the same circle. An absence whose
            # colour is not on the table at all is the easy case.
            round_here = any(o["colour"] == c and o["shape"] in ROUND for o in objs)
            if round_here and sh in ROUND:
                kind = "absent-round"
            elif c in colours_here:
                kind = "absent-near"
            else:
                kind = "absent-far"
            out.append((f"the {c} {SHAPE_WORDS[sh][0]}", None, kind))
    return out
