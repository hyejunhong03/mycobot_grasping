"""Work out how wide the adaptive gripper actually opens, straight from the meshes.

The gripper's grip surfaces are the two small pads on `gripper_left1` / `gripper_right1`.
Where they sit is not obvious: the Collada files are authored in millimetres
(`<unit meter="0.001">`), each fingertip file holds *two* parts (a long connecting arm
plus the pad), and the scene reaches its geometry through `instance_node` references
into `library_nodes`. Reading any of that wrong puts the grip point tens of millimetres
off — which is exactly what stopped this gripper from picking anything up.

So rather than hard-coding numbers, this computes them:

    ros2 run mycobot_280_gazebo gripper_gap                 # gap vs closing angle
    ros2 run mycobot_280_gazebo gripper_gap --width 0.025   # angle for a 25 mm object

Everything is reported in the `gripper_base` frame.
"""

import argparse
import os
import xml.etree.ElementTree as ET

import numpy as np
from ament_index_python.packages import get_package_share_directory

C = "{http://www.collada.org/2005/11/COLLADASchema}"

# Joint origins relative to gripper_base, and the visual origin offset the URDF applies
# to each mesh, for the two fingertip links.
FINGERS = {
    "gripper_left1": {
        "visual_origin": (0.039, -0.0133, -0.012),
        # gripper_base -> gripper_left3 (rotates by +q) -> gripper_left1 (rotates by -q)
        "chain": [(-0.027, 0.016, -1.0), (-0.012, 0.005, +1.0)],
    },
    "gripper_right1": {
        "visual_origin": (-0.039, -0.0133, -0.012),
        "chain": [(0.027, 0.016, +1.0), (0.012, 0.005, -1.0)],
    },
}

DRIVING_JOINT_RANGE = (-0.74, 0.15)  # gripper_controller limits, rad


def _rz(q):
    c, s = np.cos(q), np.sin(q)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def _mesh_parts(path):
    """Return one vertex array per top-level scene node, in metres."""
    root = ET.parse(path).getroot()
    unit = root.find(f".//{C}asset/{C}unit")
    scale = float(unit.get("meter")) if unit is not None else 1.0

    geometries = {}
    for geo in root.iter(f"{C}geometry"):
        mesh = geo.find(f"{C}mesh")
        if mesh is None:
            continue
        vertices = mesh.find(f"{C}vertices")
        if vertices is None:
            continue
        position = vertices.find(f"{C}input[@semantic='POSITION']")
        if position is None:
            continue
        source_id = position.get("source").lstrip("#")
        for source in mesh.iter(f"{C}source"):
            if source.get("id") == source_id:
                raw = source.find(f"{C}float_array").text
                geometries[geo.get("id")] = np.fromstring(raw, sep=" ").reshape(-1, 3)

    library = {
        node.get("id"): node
        for lib in root.iter(f"{C}library_nodes")
        for node in lib.iter(f"{C}node")
    }

    def collect(node, transform, out):
        local = transform.copy()
        for child in node:
            if child.tag == f"{C}matrix":
                local = local @ np.fromstring(child.text, sep=" ").reshape(4, 4)
            elif child.tag == f"{C}translate":
                t = np.eye(4)
                t[:3, 3] = np.fromstring(child.text, sep=" ")
                local = local @ t
        for child in node:
            if child.tag == f"{C}instance_geometry":
                gid = child.get("url").lstrip("#")
                if gid in geometries:
                    v = geometries[gid]
                    out.append((np.hstack([v, np.ones((len(v), 1))]) @ local.T)[:, :3])
            elif child.tag == f"{C}instance_node":
                target = library.get(child.get("url").lstrip("#"))
                if target is not None:
                    collect(target, local, out)
            elif child.tag == f"{C}node":
                collect(child, local, out)

    parts = []
    for scene in root.iter(f"{C}visual_scene"):
        for node in scene.findall(f"{C}node"):
            if (node.get("name") or "").startswith("View"):
                continue  # camera bookmarks, not geometry
            acc = []
            collect(node, np.eye(4), acc)
            if acc:
                parts.append(np.vstack(acc) * scale)
    return parts


def pad_vertices():
    """The grip pad of each fingertip, in its own link frame.

    Each fingertip mesh holds two parts; the pad is the smaller of the two, the other
    being the long arm that connects it back to the knuckle.
    """
    mesh_dir = os.path.join(
        get_package_share_directory("mycobot_description"), "urdf", "adaptive_gripper"
    )
    pads = {}
    for link, info in FINGERS.items():
        parts = _mesh_parts(os.path.join(mesh_dir, f"{link}.dae"))
        if not parts:
            raise RuntimeError(f"no geometry found in {link}.dae")
        pads[link] = min(parts, key=len) + np.array(info["visual_origin"])
    return pads


def pad_in_base(link, pad, q):
    """Place a fingertip pad in the gripper_base frame at driving angle q."""
    points = pad
    for x, y, multiplier in FINGERS[link]["chain"]:
        points = (_rz(multiplier * q) @ points.T).T + np.array([x, y, 0.0])
    return points


def gap_at(pads, q):
    """(gap between the pads, grip centre) at driving angle q, in metres.

    The grip centre is a full 3-vector in gripper_base. Its z is *not* zero -- the pads
    sit about 8 mm off the gripper_base plane -- so a tool point that only carries the
    y component grips the object off-centre by that much.
    """
    left = pad_in_base("gripper_left1", pads["gripper_left1"], q)
    right = pad_in_base("gripper_right1", pads["gripper_right1"], q)
    gap = right[:, 0].min() - left[:, 0].max()
    centre = (left.mean(axis=0) + right.mean(axis=0)) / 2
    return gap, centre


def pad_reach_below(pads, q):
    """How far the pads extend past the grip centre, along the fingers.

    With the gripper pointing down this is how far below the grip point the pads hang,
    and so the lowest the grip point can be without the pads striking whatever the
    object is standing on. It is about 13.4 mm and barely varies with the closing angle.
    Grasping an object lying on a table at its own mid-height drives the pads through
    the table; the reaction then stalls the fingers, and the object is nudged by the one
    finger still moving rather than gripped.
    """
    left = pad_in_base("gripper_left1", pads["gripper_left1"], q)
    right = pad_in_base("gripper_right1", pads["gripper_right1"], q)
    centre = (left.mean(axis=0) + right.mean(axis=0)) / 2
    return max(left[:, 1].max(), right[:, 1].max()) - centre[1]


def angle_for_width(pads, width, clearance=0.001):
    """Driving angle that closes to `width - clearance`, i.e. a light interference fit.

    Returns (angle, gap, grip centre as a 3-vector), or None if the object does not fit.
    """
    lo, hi = DRIVING_JOINT_RANGE
    target = width - clearance
    if gap_at(pads, hi)[0] < target:
        return None  # wider than the gripper opens
    # gap shrinks monotonically as q decreases, so bisect
    a, b = lo, hi
    for _ in range(60):
        mid = (a + b) / 2
        if gap_at(pads, mid)[0] < target:
            a = mid
        else:
            b = mid
    q = (a + b) / 2
    gap, centre = gap_at(pads, q)
    return q, gap, centre


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--width", type=float, default=None,
        help="object width in metres; prints the closing angle that grips it")
    parser.add_argument(
        "--clearance", type=float, default=0.001,
        help="interference to close past the object width, metres (default 1 mm)")
    args, _ = parser.parse_known_args()

    pads = pad_vertices()

    if args.width is not None:
        result = angle_for_width(pads, args.width, args.clearance)
        if result is None:
            widest = gap_at(pads, DRIVING_JOINT_RANGE[1])[0]
            print(f"{args.width*1000:.1f} mm does not fit; the gripper opens to "
                  f"{widest*1000:.1f} mm")
            return 1
        q, gap, centre = result
        print(f"object width   {args.width*1000:8.1f} mm")
        print(f"closing angle  {q:8.4f} rad   -> gap {gap*1000:.1f} mm "
              f"({(args.width-gap)*1000:.1f} mm interference)")
        print(f"grip centre    {centre[0]*1000:7.1f}, {centre[1]*1000:.1f}, "
              f"{centre[2]*1000:.1f} mm  in gripper_base")
        print(f"\nuse as the IK tool point: "
              f"({centre[0]:.4f}, {centre[1]:.4f}, {centre[2]:.4f})")
        return 0

    open_gap, _ = gap_at(pads, DRIVING_JOINT_RANGE[1])
    shut_gap, _ = gap_at(pads, DRIVING_JOINT_RANGE[0])
    print(f"opens to {open_gap*1000:.1f} mm, closes to {shut_gap*1000:.1f} mm\n")
    print(f"{'angle (rad)':>12s} {'gap (mm)':>10s} "
          f"{'grip centre y (mm)':>20s} {'grip centre z (mm)':>20s}")
    for q in np.linspace(DRIVING_JOINT_RANGE[1], DRIVING_JOINT_RANGE[0], 19):
        gap, centre = gap_at(pads, q)
        print(f"{q:12.3f} {gap*1000:10.1f} {centre[1]*1000:20.1f} {centre[2]*1000:20.1f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
