"""Procedural Gaussian + low-poly mesh construction helpers for seed scenes.

Both demo scenes are assembled from the same primitive vocabulary so that the
splat cloud and the proxy collider stay 1:1 aligned in Unity Y-up space:

* ``box``         axis-aligned or yaw-rotated cuboid (walls, desks, pillars)
* ``cylinder``    vertical cylinder (pillar shafts, mugs, lamp poles)
* ``sphere``      UV sphere blob (tree canopy clusters, rounded props)
* ``plane``       horizontal/vertical quad (floors, window panes, screens)

Every primitive returns ``(splats, mesh_verts, mesh_faces)`` where the splats
sample the primitive surface and the mesh is the low-poly collision hull.
"""

from __future__ import annotations

import math
import random
from typing import List, Optional, Sequence, Tuple

from pipeline import geom
from pipeline import ply_io

Vec3 = Tuple[float, float, float]


def _rand(seed):
    return random.Random(seed)


def _clamp01(v):
    return 0.0 if v < 0.0 else (1.0 if v > 1.0 else v)


def color_jitter(base, rng, amount=0.05):
    return tuple(
        _clamp01(c + rng.uniform(-amount, amount)) for c in base
    )


def quat_yaw(yaw_rad):
    return geom.quat_from_axis_angle((0.0, 1.0, 0.0), yaw_rad)


def transform_local(local_point, origin, yaw_rad):
    c = math.cos(yaw_rad)
    s = math.sin(yaw_rad)
    x, y, z = local_point
    return (
        origin[0] + c * x + s * z,
        origin[1] + y,
        origin[2] - s * x + c * z,
    )


def make_splat(pos, color, opacity, scale, rot, rng=None, jitter=0.04):
    if rng is not None and jitter > 0.0:
        color = color_jitter(color, rng, jitter)
    return ply_io.GaussianSplat(pos=pos, color_dc=color, opacity=opacity, scale=scale, rot=rot)


# ---------------------------------------------------------------------------
# Mesh accumulator
# ---------------------------------------------------------------------------


class MeshBuilder:
    """Accumulates triangles for the low-poly proxy collider."""

    def __init__(self):
        self.verts = []
        self.faces = []

    def add_quad(self, p0, p1, p2, p3):
        base = len(self.verts)
        self.verts += [tuple(p0), tuple(p1), tuple(p2), tuple(p3)]
        self.faces += [(base, base + 1, base + 2), (base, base + 2, base + 3)]

    def add_box(self, center, size, yaw_rad=0.0):
        """Axis-aligned (optionally yaw-rotated) closed box; outward winding."""
        cx, cy, cz = center
        sx, sy, sz = (s * 0.5 for s in size)
        corners_local = [
            (-sx, -sy, -sz), (sx, -sy, -sz), (sx, -sy, sz), (-sx, -sy, sz),
            (-sx, sy, -sz), (sx, sy, -sz), (sx, sy, sz), (-sx, sy, sz),
        ]
        base = len(self.verts)
        for cl in corners_local:
            self.verts.append(transform_local(cl, center, yaw_rad))
        b = base
        # bottom (y-), top (y+), front (z-), back (z+), left (x-), right (x+)
        quads = [
            (b + 0, b + 3, b + 2, b + 1),
            (b + 4, b + 5, b + 6, b + 7),
            (b + 0, b + 1, b + 5, b + 4),
            (b + 3, b + 7, b + 6, b + 2),
            (b + 0, b + 4, b + 7, b + 3),
            (b + 1, b + 2, b + 6, b + 5),
        ]
        for q in quads:
            self.faces += [(q[0], q[1], q[2]), (q[0], q[2], q[3])]

    def add_cylinder(self, center, radius, height, segments=12, cap_top=True, cap_bottom=True):
        cx, cy, cz = center
        base = len(self.verts)
        for i in range(segments):
            a = 2.0 * math.pi * i / segments
            x = cx + radius * math.cos(a)
            z = cz + radius * math.sin(a)
            self.verts.append((x, cy, z))
            self.verts.append((x, cy + height, z))
        for i in range(segments):
            j = (i + 1) % segments
            b0 = base + i * 2
            b1 = base + j * 2
            # side (outward)
            self.faces += [(b0, b1, b1 + 1), (b0, b1 + 1, b0 + 1)]
        if cap_top:
            top_center = len(self.verts)
            self.verts.append((cx, cy + height, cz))
            for i in range(segments):
                j = (i + 1) % segments
                self.faces.append((base + i * 2 + 1, base + j * 2 + 1, top_center))
        if cap_bottom:
            bot_center = len(self.verts)
            self.verts.append((cx, cy, cz))
            for i in range(segments):
                j = (i + 1) % segments
                self.faces.append((base + j * 2, base + i * 2, bot_center))

    def add_ring(self, center, r_inner, r_outer, height, segments=12):
        """Annular prism (planter walls, hollow pedestals)."""
        cx, cy, cz = center
        base = len(self.verts)
        for i in range(segments):
            a = 2.0 * math.pi * i / segments
            ca, sa = math.cos(a), math.sin(a)
            self.verts.append((cx + r_inner * ca, cy, cz + r_inner * sa))
            self.verts.append((cx + r_outer * ca, cy, cz + r_outer * sa))
            self.verts.append((cx + r_inner * ca, cy + height, cz + r_inner * sa))
            self.verts.append((cx + r_outer * ca, cy + height, cz + r_outer * sa))
        for i in range(segments):
            j = (i + 1) % segments
            bi = base + i * 4
            bj = base + j * 4
            # outer wall
            self.faces += [(bi + 1, bj + 1, bj + 3), (bi + 1, bj + 3, bi + 3)]
            # inner wall (reversed winding)
            self.faces += [(bi + 2, bj + 2, bj + 0), (bi + 2, bj + 0, bi + 0)]
            # top rim
            self.faces += [(bi + 3, bj + 3, bj + 2), (bi + 3, bj + 2, bi + 2)]

    def add_quad_mesh(self, p0, p1, p2, p3):
        self.add_quad(p0, p1, p2, p3)

    def extend(self, verts, faces):
        base = len(self.verts)
        self.verts += [tuple(v) for v in verts]
        self.faces += [(f[0] + base, f[1] + base, f[2] + base) for f in faces]


# ---------------------------------------------------------------------------
# Splat surface samplers
# ---------------------------------------------------------------------------


def splats_for_box(splats_out, center, size, color, rng, density=1400.0,
                   opacity=(0.85, 1.0), scale=0.045, yaw_rad=0.0,
                   face_weights=None, round_off=0.0):
    """Sample flat anisotropic Gaussians over a box surface.

    ``density`` controls splats per square metre; faces are weighted so that
    large faces receive proportionally more samples.
    """
    sx, sy, sz = size
    areas = dict([
        ("top", sx * sz), ("bottom", sx * sz),
        ("front", sx * sy), ("back", sx * sy),
        ("left", sz * sy), ("right", sz * sy),
    ])
    weights = face_weights or dict()
    total_area = sum(areas.values())
    count = max(1, int(total_area * density))
    face_names = list(areas.keys())
    face_areas = [areas[n] * weights.get(n, 1.0) for n in face_names]
    total_w = sum(face_areas)
    # deterministic multinomial allocation
    allocations = []
    remaining = count
    acc = 0.0
    for i, w in enumerate(face_areas):
        expected = count * w / total_w
        allocations.append(int(expected))
        acc += expected - int(expected)
    i = 0
    while sum(allocations) < count:
        allocations[i % len(face_names)] += 1
        i += 1
    ident = (1.0, 0.0, 0.0, 0.0)
    q_yaw = quat_yaw(yaw_rad)
    q_pitch90 = geom.quat_from_axis_angle((1.0, 0.0, 0.0), math.pi * 0.5)
    q_roll90 = geom.quat_from_axis_angle((0.0, 0.0, 1.0), math.pi * 0.5)
    for fname, n in zip(face_names, allocations):
        for _ in range(n):
            u = rng.uniform(-0.5, 0.5)
            v = rng.uniform(-0.5, 0.5)
            if fname in ("top", "bottom"):
                y = (0.5 if fname == "top" else -0.5) * sy
                local = (u * sx, y, v * sz)
                rot = ident
                s = (scale, scale * 0.25, scale)
            elif fname in ("front", "back"):
                z = (0.5 if fname == "back" else -0.5) * sz
                local = (u * sx, v * sy, z)
                rot = q_pitch90
                s = (scale, scale, scale * 0.25)
            else:
                x = (0.5 if fname == "right" else -0.5) * sx
                local = (x, v * sy, u * sz)
                rot = q_roll90
                s = (scale * 0.25, scale, scale)
            pos = transform_local(local, center, yaw_rad)
            world_rot = geom.quat_mul(q_yaw, rot)
            op = rng.uniform(*opacity)
            sp = (s[0] * rng.uniform(0.7, 1.3), s[1] * rng.uniform(0.7, 1.3), s[2] * rng.uniform(0.7, 1.3))
            splats_out.append(make_splat(pos, color, op, sp, world_rot, rng))
    return splats_out


def splats_for_cylinder(splats_out, center, radius, height, color, rng,
                        density=1600.0, opacity=(0.85, 1.0), scale=0.04,
                        segments=24, cap_top=True):
    """Sample the lateral surface (and top cap) of a vertical cylinder."""
    cx, cy, cz = center
    lateral_area = 2.0 * math.pi * radius * height
    n_side = max(1, int(lateral_area * density))
    for _ in range(n_side):
        a = rng.uniform(0.0, 2.0 * math.pi)
        h = rng.uniform(0.0, height)
        pos = (cx + radius * math.cos(a), cy + h, cz + radius * math.sin(a))
        # Orient the flat disc tangent to the cylinder wall.
        normal = (math.cos(a), 0.0, math.sin(a))
        tangent = (-math.sin(a), 0.0, math.cos(a))
        up = (0.0, 1.0, 0.0)
        rot = _quat_from_basis(normal, tangent, up)
        sp = (scale * rng.uniform(0.8, 1.2), scale * 0.3 * rng.uniform(0.8, 1.2), scale * rng.uniform(0.8, 1.2))
        splats_out.append(make_splat(pos, color, rng.uniform(*opacity), sp, rot, rng))
    if cap_top:
        cap_area = math.pi * radius * radius
        n_cap = max(1, int(cap_area * density))
        ident = (1.0, 0.0, 0.0, 0.0)
        for _ in range(n_cap):
            a = rng.uniform(0.0, 2.0 * math.pi)
            r = radius * math.sqrt(rng.uniform(0.0, 1.0))
            pos = (cx + r * math.cos(a), cy + height, cz + r * math.sin(a))
            sp = (scale * rng.uniform(0.8, 1.2), scale * 0.3, scale * rng.uniform(0.8, 1.2))
            splats_out.append(make_splat(pos, color, rng.uniform(*opacity), sp, ident, rng))
    return splats_out


def _quat_from_basis(x_axis, y_axis, z_axis):
    """Build a rotation quaternion whose columns map local axes to the given basis."""
    m = [
        [x_axis[0], y_axis[0], z_axis[0]],
        [x_axis[1], y_axis[1], z_axis[1]],
        [x_axis[2], y_axis[2], z_axis[2]],
    ]
    return geom.matrix_to_quat(m)


def splats_for_sphere(splats_out, center, radius, color, rng, density=900.0,
                      opacity=(0.8, 1.0), scale=0.06, squash=(1.0, 1.0, 1.0),
                      shell_only=True):
    """Sample a (optionally squashed) sphere blob for foliage / rounded props."""
    cx, cy, cz = center
    area = 4.0 * math.pi * radius * radius
    n = max(1, int(area * density))
    for _ in range(n):
        # Uniform direction on the sphere.
        z = rng.uniform(-1.0, 1.0)
        a = rng.uniform(0.0, 2.0 * math.pi)
        r = math.sqrt(max(0.0, 1.0 - z * z))
        d = (r * math.cos(a), z, r * math.sin(a))
        rr = radius if shell_only else radius * (rng.uniform(0.85, 1.0) ** (1.0 / 3.0))
        pos = (
            cx + d[0] * rr * squash[0],
            cy + d[1] * rr * squash[1],
            cz + d[2] * rr * squash[2],
        )
        rot = _quat_from_basis(
            (1.0, 0.0, 0.0) if abs(d[1]) > 0.9 else geom.vec_normalize(geom.vec_cross(d, (0.0, 1.0, 0.0))),
            d,
            (0.0, 0.0, 1.0),
        )
        sp = (scale * rng.uniform(0.8, 1.3), scale * 0.5 * rng.uniform(0.8, 1.3), scale * rng.uniform(0.8, 1.3))
        splats_out.append(make_splat(pos, color, rng.uniform(*opacity), sp, rot, rng, jitter=0.06))
    return splats_out


def splats_for_vertical_quad(splats_out, origin, u_vec, v_vec, color, rng,
                             density=1400.0, opacity=(0.8, 1.0), scale=0.04):
    """Sample a parallelogram patch (window frames, screens, arch faces)."""
    ul = geom.vec_length(u_vec)
    vl = geom.vec_length(v_vec)
    count = max(1, int(ul * vl * density))
    u_norm = geom.vec_normalize(u_vec)
    v_norm = geom.vec_normalize(v_vec)
    n_norm = geom.vec_normalize(geom.vec_cross(u_norm, v_norm))
    rot = _quat_from_basis(u_norm, n_norm, v_norm)
    for _ in range(count):
        s = rng.uniform(0.0, 1.0)
        t = rng.uniform(0.0, 1.0)
        pos = (
            origin[0] + u_vec[0] * s + v_vec[0] * t,
            origin[1] + u_vec[1] * s + v_vec[1] * t,
            origin[2] + u_vec[2] * s + v_vec[2] * t,
        )
        sp = (scale * rng.uniform(0.8, 1.2), scale * 0.25, scale * rng.uniform(0.8, 1.2))
        splats_out.append(make_splat(pos, color, rng.uniform(*opacity), sp, rot, rng))
    return splats_out


# ---------------------------------------------------------------------------
# Palette helpers (SYSU courtyard + lab desk)
# ---------------------------------------------------------------------------

# Warm SYSU red brick / granite palette.
STONE_FLOOR = (0.78, 0.72, 0.62)
STONE_FLOOR_ALT = (0.70, 0.64, 0.55)
RED_BRICK = (0.68, 0.33, 0.24)
RED_BRICK_DARK = (0.55, 0.26, 0.19)
GRANITE = (0.66, 0.63, 0.58)
BANYAN_GREEN = (0.22, 0.46, 0.20)
BANYAN_GREEN_DARK = (0.16, 0.34, 0.14)
TRUNK_BROWN = (0.36, 0.27, 0.19)
SOIL = (0.30, 0.23, 0.17)
SHADOW_GREY = (0.35, 0.34, 0.32)

# Lab desk palette.
OAK = (0.62, 0.45, 0.28)
OAK_DARK = (0.50, 0.35, 0.21)
METAL_GREY = (0.58, 0.60, 0.63)
METAL_DARK = (0.30, 0.31, 0.33)
SCREEN_DARK = (0.09, 0.10, 0.13)
SCREEN_GLOW = (0.30, 0.45, 0.70)
CERAMIC_WHITE = (0.92, 0.91, 0.87)
CERAMIC_BLUE = (0.28, 0.38, 0.58)
BOOK_COLORS = [
    (0.55, 0.18, 0.16), (0.16, 0.32, 0.52), (0.72, 0.62, 0.30),
    (0.24, 0.46, 0.30), (0.50, 0.32, 0.52), (0.80, 0.78, 0.72),
]
WALL_CREAM = (0.84, 0.81, 0.74)
WINDOW_BLUE = (0.55, 0.70, 0.85)
LAMP_GREEN = (0.20, 0.42, 0.32)
CHAIR_GREY = (0.28, 0.29, 0.31)
FLOOR_TILE_LAB = (0.72, 0.73, 0.72)


def scale_to_target(splats, target, seed=7):
    """Deterministically up/down-sample a splat list to exactly ``target``.

    Up-sampling duplicates random splats with tiny positional jitter, which
    keeps the density profile of the original cloud intact.
    """
    target = int(target)
    if target <= 0 or not splats:
        return []
    rng = _rand(seed)
    if len(splats) == target:
        return list(splats)
    if len(splats) > target:
        idx = sorted(rng.sample(range(len(splats)), target))
        return [splats[i] for i in idx]
    out = list(splats)
    shortfall = target - len(out)
    for _ in range(shortfall):
        src = out[rng.randrange(len(out))]
        jitter = 0.004
        pos = (
            src.pos[0] + rng.uniform(-jitter, jitter),
            src.pos[1] + rng.uniform(-jitter, jitter),
            src.pos[2] + rng.uniform(-jitter, jitter),
        )
        out.append(
            ply_io.GaussianSplat(
                pos=pos, color_dc=src.color_dc, opacity=src.opacity,
                scale=src.scale, rot=src.rot, sh_rest=src.sh_rest,
            )
        )
    return out
