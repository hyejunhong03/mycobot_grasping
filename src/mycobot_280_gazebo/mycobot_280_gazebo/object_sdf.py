"""The graspable object, shaped, sized and coloured on demand.

Kept out of the world file so the object's size can be a launch argument: the grip angle,
the attach threshold and the object itself all have to agree, and hand-editing three
places per size is how they drift apart.
"""

import math

# One place defines both what the object looks like and what object_detect goes looking
# for, so the two cannot drift apart -- a cube painted one colour and a detector tuned for
# another simply finds nothing, with no error anywhere to say why.
#   name: (rgb for the SDF material, HSV band 1, HSV band 2 or None)
# OpenCV hue is 0-179. Red is the awkward one: it sits at both ends of the circle and
# needs two bands; everything else needs one.
#
# The saturation and value floors are 50, which is low on purpose. Measured off the
# rendered cubes, a face in shadow reaches down to S 62 and V 79 while the lit faces sit
# at S ~190 and V ~250: the same object spans most of the range, because the lighting does
# not care what colour it is painted. Yellow started with floors of 120 and lost half its
# pixels to them, which moved the centroid and turned a 2 mm reading into 11.6 mm. What
# actually separates the object from the scene is hue, plus enough saturation to reject
# the grey table and black robot.
COLOURS = {
    "red":    ((0.8, 0.2, 0.2), ([0, 50, 50], [10, 255, 255]),
                                ([170, 50, 50], [180, 255, 255])),
    "green":  ((0.2, 0.7, 0.2), ([40, 50, 50], [80, 255, 255]), None),
    "blue":   ((0.2, 0.3, 0.85), ([100, 50, 50], [130, 255, 255]), None),
    "yellow": ((0.9, 0.8, 0.1), ([20, 50, 50], [33, 255, 255]), None),
}

# Every shape is described by the same single number, `size`, and that number always means
# the width the gripper has to span: the side of a cube, the diameter of a cylinder or a
# sphere. The grip angle comes from angle_for_width(), which knows nothing about shape, so
# letting `size` mean "side length" for one shape and "radius" for another would silently
# halve the commanded opening.
SHAPES = ("box", "cylinder", "sphere")

# The words a scene description or an instruction may use for each shape. Kept here beside
# the shapes themselves rather than in the grounder, so that adding a shape adds its names
# in the same edit -- a shape the spawner can make but no instruction can name is invisible
# to the experiment, and nothing would report it.
SHAPE_WORDS = {"box": ("cube", "box", "block"),
               "cylinder": ("cylinder", "can", "tube"),
               "sphere": ("sphere", "ball", "marble")}

CUBE_DENSITY = 1280.0  # kg/m^3, roughly a solid plastic block
# ODE applies no contact correction until penetration exceeds min_depth, so anything
# above zero silently suppresses the sub-millimetre contact a grasp actually runs on.
MIN_DEPTH = 0.0
FRICTION = 2.0


def _geometry(shape, size):
    """The SDF <geometry> block, shared by the collision and the visual.

    Emitting it once matters: a visual and a collision of different shapes look right on
    screen and grasp wrong, with nothing in any log to say the two disagree.
    """
    if shape == "box":
        return f"<box><size>{size} {size} {size}</size></box>"
    if shape == "cylinder":
        # Upright, as tall as it is wide, so the gripper sees the same width whichever way
        # the object is turned about the vertical -- a cube does not have that property and
        # the difference is worth having in the object set.
        return f"<cylinder><radius>{size / 2.0}</radius><length>{size}</length></cylinder>"
    if shape == "sphere":
        return f"<sphere><radius>{size / 2.0}</radius></sphere>"
    raise ValueError(f"unknown shape {shape!r}; have {sorted(SHAPES)}")


def _mass_and_inertia(shape, size, density):
    """(mass, ixx, iyy, izz) about the centre. Off-diagonal terms are zero for all three."""
    r = size / 2.0
    if shape == "box":
        mass = density * size ** 3
        i = mass * size * size / 6.0
        return mass, i, i, i
    if shape == "cylinder":
        mass = density * math.pi * r * r * size
        radial = mass * (3.0 * r * r + size * size) / 12.0
        return mass, radial, radial, mass * r * r / 2.0
    if shape == "sphere":
        mass = density * 4.0 / 3.0 * math.pi * r ** 3
        i = 2.0 / 5.0 * mass * r * r
        return mass, i, i, i
    raise ValueError(f"unknown shape {shape!r}; have {sorted(SHAPES)}")


def spawn_height(shape, size):
    """How high to spawn the object so it rests on the table rather than in it.

    Every shape here is symmetric about its own centre and `size` is its full extent, so
    this is size/2 throughout -- but the launch file used to write `size/2` inline, and a
    shape whose centre is not its mid-height would break that silently.
    """
    if shape not in SHAPES:
        raise ValueError(f"unknown shape {shape!r}; have {sorted(SHAPES)}")
    return size / 2.0


def object_sdf(size, shape="box", name="cube", density=CUBE_DENSITY, friction=FRICTION,
               min_depth=MIN_DEPTH, colour="red"):
    """SDF for one graspable object. `size` is the width the gripper must span, in metres."""
    if colour not in COLOURS:
        raise ValueError(f"unknown colour {colour!r}; have {sorted(COLOURS)}")
    rgb = " ".join(f"{c}" for c in COLOURS[colour][0])
    geometry = _geometry(shape, size)
    mass, ixx, iyy, izz = _mass_and_inertia(shape, size, density)
    return f"""<?xml version="1.0" ?>
<sdf version="1.6">
  <model name="{name}">
    <link name="link">
      <inertial>
        <mass>{mass:.6f}</mass>
        <inertia>
          <ixx>{ixx:.9f}</ixx><ixy>0</ixy><ixz>0</ixz>
          <iyy>{iyy:.9f}</iyy><iyz>0</iyz>
          <izz>{izz:.9f}</izz>
        </inertia>
      </inertial>
      <collision name="collision">
        <geometry>{geometry}</geometry>
        <surface>
          <friction><ode><mu>{friction}</mu><mu2>{friction}</mu2></ode></friction>
          <contact><ode>
            <kp>1000000.0</kp><kd>100.0</kd><min_depth>{min_depth}</min_depth>
          </ode></contact>
        </surface>
      </collision>
      <visual name="visual">
        <geometry>{geometry}</geometry>
        <material>
          <ambient>{rgb} 1</ambient>
          <diffuse>{rgb} 1</diffuse>
        </material>
      </visual>
    </link>
  </model>
</sdf>
"""


def cube_sdf(size, name="cube", density=CUBE_DENSITY, friction=FRICTION,
             min_depth=MIN_DEPTH, colour="red"):
    """SDF for a cube of the given side length, in metres. Kept for existing callers."""
    return object_sdf(size, shape="box", name=name, density=density, friction=friction,
                      min_depth=min_depth, colour=colour)


def shape_of(word):
    """The shape a word names, or None. Accepts every alias in SHAPE_WORDS."""
    word = word.lower()
    return next((s for s, names in SHAPE_WORDS.items() if word in names), None)


def parse_scene(text):
    """A scene description into a list of objects to spawn.

    The format is one object per semicolon:

        "red cube 0.025 @0.12,0.12; blue cylinder 0.025 @0.17,0.06"

    A whole scene has to be one launch argument because the shell is what generates the
    experiment's conditions, and a scene split across four arguments cannot express two
    objects without a second set of four. Names are assigned in order (obj0, obj1, ...)
    rather than taken from the text: they exist to be matched against /gazebo/model_states,
    and letting the description choose them invites two objects called the same thing.
    """
    out = []
    for part in text.split(";"):
        part = part.strip()
        if not part:
            continue
        body, _, at = part.partition("@")
        fields = body.replace(",", " ").split()
        if len(fields) != 3:
            raise ValueError(
                f"each object is '<colour> <shape> <size> @<x>,<y>', got {part!r}")
        colour, word, size = fields
        shape = shape_of(word)
        if shape is None:
            raise ValueError(f"unknown shape {word!r} in {part!r}; "
                             f"have {sorted(w for ws in SHAPE_WORDS.values() for w in ws)}")
        if colour not in COLOURS:
            raise ValueError(f"unknown colour {colour!r} in {part!r}; have {sorted(COLOURS)}")
        try:
            x, y = [float(v) for v in at.replace(",", " ").split()]
        except ValueError:
            raise ValueError(f"expected '@<x>,<y>' in {part!r}") from None
        out.append({"name": f"obj{len(out)}", "colour": colour, "shape": shape,
                    "size": float(size), "x": x, "y": y})
    return out
