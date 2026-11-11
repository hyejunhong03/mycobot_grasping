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
#
# SHAPES is also what grounding.vocabulary() defaults to for CLIP's caption set, and every
# published number (Table 3/4, Fig. 3/4) was measured against exactly these three. A shape
# added here would silently change that softmax's denominator for every grounder built
# from now on, including a plain rerun of the old corpora -- so a new shape category goes
# into NEW_SHAPES instead, and only reaches the vocabulary when a caller opts in
# (grounding.vocabulary(shapes=SPAWNABLE_SHAPES) or ClipGrounder(shapes=...)).
SHAPES = ("box", "cylinder", "sphere")

# Shapes added for the unseen-category generalisation experiment (see docs/ -- flatness
# and CLIP's own shape vocabulary, tested against geometry neither was tuned on). Kept
# separate from SHAPES for the reason above.
NEW_SHAPES = ("prism", "cone")

# Every shape the spawner/scene-DSL actually knows how to build. Validation (parse_scene,
# spawn_height, _geometry, _mass_and_inertia) checks against this, not against SHAPES --
# a shape being spawnable and a shape being in CLIP's default vocabulary are independent.
SPAWNABLE_SHAPES = SHAPES + NEW_SHAPES

# The words a scene description or an instruction may use for each shape. Kept here beside
# the shapes themselves rather than in the grounder, so that adding a shape adds its names
# in the same edit -- a shape the spawner can make but no instruction can name is invisible
# to the experiment, and nothing would report it. Every entry is a single word: parse_scene
# splits a scene's body on whitespace into exactly three fields, and grounding.parse()
# intersects an instruction's individual words against these tuples, so a multi-word alias
# would never match either one.
#
# Order matters within a tuple, not just membership: grounding.caption() always takes
# word [0] as the noun CLIP is asked about, and for prism that noun is the whole caption,
# not a detail of it. experiments/phase2_clip_caption.py measured "prism" at 0/6 crops
# named correctly (CLIP read it as a glass optical prism, not a triangular solid, and
# called every one "cone" instead) against "triangle" at 6/6 with 0.91 mean confidence --
# a caption-wording gap this wide only showed up once a shape's *first* alias was tested in
# a caption, so "triangle" leads here -- parsing itself (parse_scene, grounding.parse())
# checks membership in the whole tuple, not position, so "prism"/"wedge" still name this
# shape in a scene string or an instruction exactly as before.
SHAPE_WORDS = {"box": ("cube", "box", "block"),
               "cylinder": ("cylinder", "can", "tube"),
               "sphere": ("sphere", "ball", "marble"),
               "prism": ("triangle", "wedge", "prism"),
               "cone": ("cone",)}

CUBE_DENSITY = 1280.0  # kg/m^3, roughly a solid plastic block
# ODE applies no contact correction until penetration exceeds min_depth, so anything
# above zero silently suppresses the sub-millimetre contact a grasp actually runs on.
MIN_DEPTH = 0.0
FRICTION = 2.0


def _triangle_points(size):
    """Vertices of an equilateral triangle, edge `size`, centred on its own centroid."""
    apex = size / math.sqrt(3.0)  # centroid-to-vertex distance
    return [(0.0, apex), (-size / 2.0, -apex / 2.0), (size / 2.0, -apex / 2.0)]


def _cone_mesh_uri():
    """file:// URI to the pre-built unit cone mesh (meshes/make_cone_mesh.py), resolved
    lazily so importing this module -- as the offline experiments/ scripts do, with no ROS
    on the path at all -- never needs ament_index_python. Only actually spawning a cone
    does.
    """
    from ament_index_python.packages import get_package_share_directory
    return "file://" + get_package_share_directory("mycobot_280_gazebo") + "/meshes/cone.stl"


def _geometry(shape, size):
    """The SDF <geometry> block, shared by the collision and the visual, plus the <pose>
    that block needs to put the shape's own centre -- not just its bounding box -- at the
    link origin. spawn_height() assumes every shape is centred that way and is not
    shape-specific; box/cylinder/sphere get that for free from the primitive itself, the
    cone from a pre-centred mesh file, and only the prism needs an actual <pose> here.

    Emitting the geometry once matters: a visual and a collision of different shapes look
    right on screen and grasp wrong, with nothing in any log to say the two disagree.

    Returns (geometry_xml, pose_xml); pose_xml is "" when no pose is needed.
    """
    if shape == "box":
        return f"<box><size>{size} {size} {size}</size></box>", ""
    if shape == "cylinder":
        # Upright, as tall as it is wide, so the gripper sees the same width whichever way
        # the object is turned about the vertical -- a cube does not have that property and
        # the difference is worth having in the object set.
        return (f"<cylinder><radius>{size / 2.0}</radius><length>{size}</length></cylinder>",
                "")
    if shape == "sphere":
        return f"<sphere><radius>{size / 2.0}</radius></sphere>", ""
    if shape == "prism":
        # An equilateral triangle, edge = size, standing upright (extrusion along Z, like
        # the cylinder) -- so flatness is asked the same question it is for a box or
        # cylinder, a flat top, and the open question this shape actually tests is CLIP's
        # vocabulary, not the depth cue. <polyline> only extrudes from its own local z=0
        # upward, with no offset of its own, hence the <pose> below.
        points = _triangle_points(size)
        pts_xml = "".join(f"<point>{x:.6f} {y:.6f}</point>" for x, y in points)
        return (f"<polyline>{pts_xml}<height>{size}</height></polyline>",
                f"<pose>0 0 {-size / 2.0:.6f} 0 0 0</pose>")
    if shape == "cone":
        # No native cone primitive exists in this SDF version (box, cylinder, sphere,
        # plane, mesh, heightmap, polyline, image only) -- a unit mesh instead, scaled to
        # size at spawn time via <scale> rather than baking a new file per size. The mesh
        # is pre-centred the same way the primitives above are (base at local z=-0.5, apex
        # at +0.5), so no <pose> is needed here either.
        uri = _cone_mesh_uri()
        return f"<mesh><uri>{uri}</uri><scale>{size} {size} {size}</scale></mesh>", ""
    raise ValueError(f"unknown shape {shape!r}; have {sorted(SPAWNABLE_SHAPES)}")


def _mass_and_inertia(shape, size, density):
    """(mass, ixx, iyy, izz, inertial_pose_xml) about the mass centre. Off-diagonal terms
    are zero for all five shapes.

    inertial_pose_xml places the <inertial> frame at that centre when it is not the link
    origin -- true only for the cone, whose solid centroid sits size/4 above its base
    (size/4 below the link origin, since the pre-centred mesh puts the base at -size/2),
    unlike every other shape here, which is symmetric top-to-bottom about the link origin.
    ixx/iyy/izz for the prism and the cone were checked by numeric integration against the
    formulas below, not taken from memory -- a wrong constant here would not raise, it
    would just make the object spin or tip wrong in a way nothing short of noticing it
    would catch.
    """
    r = size / 2.0
    if shape == "box":
        mass = density * size ** 3
        i = mass * size * size / 6.0
        return mass, i, i, i, ""
    if shape == "cylinder":
        mass = density * math.pi * r * r * size
        radial = mass * (3.0 * r * r + size * size) / 12.0
        return mass, radial, radial, mass * r * r / 2.0, ""
    if shape == "sphere":
        mass = density * 4.0 / 3.0 * math.pi * r ** 3
        i = 2.0 / 5.0 * mass * r * r
        return mass, i, i, i, ""
    if shape == "prism":
        # Equilateral triangle, edge e = size, extruded height h = size. The triangle's own
        # area moment about a centroidal in-plane axis is A*e^2/24 (Ix_area = Iy_area, by
        # the 3-fold symmetry); Izz has no height term, exactly as for the cylinder above,
        # because extrusion along the rotation axis does not move mass away from it.
        e = h = size
        area = math.sqrt(3.0) / 4.0 * e * e
        mass = density * area * h
        izz = mass * e * e / 12.0
        ixx = mass * (e * e + 2.0 * h * h) / 24.0
        return mass, ixx, ixx, izz, ""
    if shape == "cone":
        # Base radius r = size/2, height h = size. Izz = (3/10) M r^2 about the axis; Ixx =
        # Iyy = (3/20) M (r^2 + h^2/4) about the CENTROID, which sits h/4 above the base --
        # not at the midpoint of the bounding box, which is where every other shape here
        # has its mass centre.
        h = size
        mass = density * math.pi * r * r * h / 3.0
        izz = 0.3 * mass * r * r
        ixx = 0.15 * mass * (r * r + h * h / 4.0)
        base_z = -size / 2.0  # where the pre-centred mesh's base sits, in link frame
        centroid_z = base_z + h / 4.0
        return mass, ixx, ixx, izz, f"<pose>0 0 {centroid_z:.6f} 0 0 0</pose>"
    raise ValueError(f"unknown shape {shape!r}; have {sorted(SPAWNABLE_SHAPES)}")


def spawn_height(shape, size):
    """How high to spawn the object so it rests on the table rather than in it.

    Every shape here has its BOTTOM face at -size/2 in its own link frame -- box, cylinder
    and sphere because they are symmetric about their centre and `size` is their full
    extent; the prism and the cone because _geometry() poses or pre-centres them to match.
    So this is size/2 throughout regardless of shape -- but the launch file used to write
    `size/2` inline, and a shape whose bottom is not there would break that silently.
    """
    if shape not in SPAWNABLE_SHAPES:
        raise ValueError(f"unknown shape {shape!r}; have {sorted(SPAWNABLE_SHAPES)}")
    return size / 2.0


def object_sdf(size, shape="box", name="cube", density=CUBE_DENSITY, friction=FRICTION,
               min_depth=MIN_DEPTH, colour="red"):
    """SDF for one graspable object. `size` is the width the gripper must span, in metres."""
    if colour not in COLOURS:
        raise ValueError(f"unknown colour {colour!r}; have {sorted(COLOURS)}")
    rgb = " ".join(f"{c}" for c in COLOURS[colour][0])
    geometry, shape_pose = _geometry(shape, size)
    mass, ixx, iyy, izz, inertial_pose = _mass_and_inertia(shape, size, density)
    return f"""<?xml version="1.0" ?>
<sdf version="1.6">
  <model name="{name}">
    <link name="link">
      <inertial>
        {inertial_pose}
        <mass>{mass:.6f}</mass>
        <inertia>
          <ixx>{ixx:.9f}</ixx><ixy>0</ixy><ixz>0</ixz>
          <iyy>{iyy:.9f}</iyy><iyz>0</iyz>
          <izz>{izz:.9f}</izz>
        </inertia>
      </inertial>
      <collision name="collision">
        {shape_pose}
        <geometry>{geometry}</geometry>
        <surface>
          <friction><ode><mu>{friction}</mu><mu2>{friction}</mu2></ode></friction>
          <contact><ode>
            <kp>1000000.0</kp><kd>100.0</kd><min_depth>{min_depth}</min_depth>
          </ode></contact>
        </surface>
      </collision>
      <visual name="visual">
        {shape_pose}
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
