"""Generate meshes/cone.stl: a unit right circular cone, pre-centred on its own volume
centre the same way SDF's native <box>/<cylinder>/<sphere> primitives already are.

object_sdf.py has no cone primitive to reach for -- this SDF version supports only box,
cylinder, sphere, plane, mesh, heightmap and polyline -- so a cone is a mesh, scaled to
the requested size at spawn time via <scale> rather than baked per size. Centring the unit
mesh here, once, means object_sdf.py never needs a <pose> on the cone's <collision>/
<visual> to match spawn_height()'s size/2 convention: base radius 0.5 at z=-0.5, apex at
z=+0.5, so scaling by `size` puts the base exactly at -size/2.

Run once: `python3 make_cone_mesh.py`. Re-run only if N (the base's polygon resolution)
should change; the file it writes is what object_sdf.py's cone branch loads.
"""
import math

N = 32  # base rim segments -- enough to read as round, not so many collision costs anything
R = 0.5
BASE_Z = -0.5
APEX = (0.0, 0.0, 0.5)
OUT = "cone.stl"


def rim_point(i):
    a = 2.0 * math.pi * i / N
    return (R * math.cos(a), R * math.sin(a), BASE_Z)


def facet(f):
    out, lines = f, []
    p0, p1, p2 = f
    # Outward normal via the right-hand rule on (p1-p0) x (p2-p0); not unit-length, but
    # STL readers only care about sign/direction, and Gazebo re-normalises on import.
    ux, uy, uz = p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]
    vx, vy, vz = p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]
    nx, ny, nz = uy * vz - uz * vy, uz * vx - ux * vz, ux * vy - uy * vx
    norm = math.sqrt(nx * nx + ny * ny + nz * nz) or 1.0
    nx, ny, nz = nx / norm, ny / norm, nz / norm
    lines.append(f"facet normal {nx:.6f} {ny:.6f} {nz:.6f}")
    lines.append("  outer loop")
    for p in (p0, p1, p2):
        lines.append(f"    vertex {p[0]:.6f} {p[1]:.6f} {p[2]:.6f}")
    lines.append("  endloop")
    lines.append("endfacet")
    return "\n".join(lines)


def build():
    facets = []
    centre = (0.0, 0.0, BASE_Z)
    for i in range(N):
        a, b = rim_point(i), rim_point((i + 1) % N)
        # Base cap: wound so the normal points down (outward, away from the solid).
        facets.append((centre, b, a))
        # Lateral face: wound so the normal points outward and up the slope.
        facets.append((a, b, APEX))
    return facets


def signed_volume(facets):
    """Sum of signed tetrahedron volumes from the origin -- a watertightness/winding
    check: consistent outward normals give a positive total equal to the enclosed volume.
    """
    total = 0.0
    for p0, p1, p2 in facets:
        total += (p0[0] * (p1[1] * p2[2] - p1[2] * p2[1])
                  - p0[1] * (p1[0] * p2[2] - p1[2] * p2[0])
                  + p0[2] * (p1[0] * p2[1] - p1[1] * p2[0])) / 6.0
    return total


if __name__ == "__main__":
    facets = build()
    analytic = (1.0 / 3.0) * math.pi * R * R * 1.0
    got = signed_volume(facets)
    assert abs(got - analytic) / analytic < 0.01, (got, analytic)
    with open(OUT, "w") as f:
        f.write("solid cone\n")
        for tri in facets:
            f.write(facet(tri) + "\n")
        f.write("endsolid cone\n")
    print(f"wrote {OUT}: {len(facets)} facets, volume {got:.6f} (analytic {analytic:.6f})")
