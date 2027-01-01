"""Deterministic generator for the two shipped 3DGS demo scenes.

Scenes
------
``courtyard_demo``  "SYSU public teaching building courtyard" - stone tile
                    floor, six red-brick colonnade pillars with an overhead
                    arch beam, a central circular planter with a banyan canopy
                    and trunk, a stone bench, warm sunlight shading.
``lab_desk_demo``   "research lab workstation" - oak experiment desk, laptop
                    screen and keyboard, ceramic mug, arched desk lamp, office
                    chair, window frame.

Each scene is written to ``unity_project/Assets/StreamingAssets/Scenes/<id>/``
as ``point_cloud.ply`` (standard 3DGS binary_little_endian 1.0, SH degree 1),
``proxy_collider.obj`` (low-poly collision hull aligned 1:1 with the splats)
and ``scene_manifest.json`` following the shared Unity contract.  Generation
is fully deterministic (fixed seeds, no wall-clock input), so re-running this
script reproduces byte-identical files.

Usage
-----
    python3 -m pipeline.generate_seed_scenes
    python3 -m pipeline.generate_seed_scenes --out-dir path/to/Scenes --sh-degree 1
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
from typing import Dict, List, Optional, Sequence, Tuple

from pipeline import geom
from pipeline import ply_io
from pipeline import prune_and_align
from pipeline import splat_builder as sb

DEFAULT_OUT_DIR = os.path.join(
    "unity_project", "Assets", "StreamingAssets", "Scenes"
)

COURTYARD_SPLATS = 12000
LAB_DESK_SPLATS = 9000

COURTYARD_ID = "courtyard_demo"
COURTYARD_NAME = "SYSU Courtyard - Demo Baseline"
LAB_DESK_ID = "lab_desk_demo"
LAB_DESK_NAME = "Lab Desk Workstation - Second Scene"

COORDINATE_FRAME = "unity_yup_leveled"


def _log(msg):
    print("[generate_seed_scenes] %s" % msg, flush=True)


# ---------------------------------------------------------------------------
# Scene 1: courtyard_demo
# ---------------------------------------------------------------------------


def build_courtyard(seed=20261217):
    """Build the courtyard demo scene splats + proxy mesh in Unity Y-up space.

    Layout (metres, Unity left-handed Y-up):
    * floor: 22 x 22 m stone tile grid centred at the origin, y = 0
    * colonnade: 6 red-brick pillars along the back edge (z = -8) plus the
      overhead arch beam connecting their tops
    * central circular planter (radius 1.9 m) with soil, banyan trunk and a
      broad green canopy
    * stone bench near the front-left quadrant
    * low perimeter wall on three sides
    """
    rng = random.Random(seed)
    splats = []
    mesh = sb.MeshBuilder()

    # --- Floor: 22 x 22 m stone tile grid with checkerboard shading -------
    floor_center = (0.0, 0.0, 0.0)
    floor_size = (22.0, 0.12, 22.0)
    # The mesh floor is a thin slab whose top face sits exactly at y = 0.
    mesh.add_box((0.0, -0.06, 0.0), (22.0, 0.12, 22.0))
    tile = 1.1
    n_tiles = int(22.0 / tile)
    for ix in range(n_tiles):
        for iz in range(n_tiles):
            cx = -11.0 + tile * (ix + 0.5)
            cz = -11.0 + tile * (iz + 0.5)
            checker = (ix + iz) % 2 == 0
            base = sb.STONE_FLOOR if checker else sb.STONE_FLOOR_ALT
            sb.splats_for_box(
                splats,
                center=(cx, 0.0, cz),
                size=(tile * 0.98, 0.02, tile * 0.98),
                color=base,
                rng=rng,
                density=26.0,
                opacity=(0.92, 1.0),
                scale=0.055,
                face_weights=dict([("top", 1.0), ("bottom", 0.0), ("front", 0.0),
                                   ("back", 0.0), ("left", 0.0), ("right", 0.0)]),
            )
    _log("courtyard floor splats: %d" % len(splats))

    # --- Perimeter low wall (three sides, opening towards +Z) --------------
    wall_h = 1.1
    wall_t = 0.35
    for name, center, size in [
        ("back", (0.0, wall_h * 0.5, -11.0 + wall_t * 0.5), (22.0, wall_h, wall_t)),
        ("left", (-11.0 + wall_t * 0.5, wall_h * 0.5, 0.0), (wall_t, wall_h, 22.0)),
        ("right", (11.0 - wall_t * 0.5, wall_h * 0.5, 0.0), (wall_t, wall_h, 22.0)),
    ]:
        mesh.add_box(center, size)
        sb.splats_for_box(splats, center, size, sb.GRANITE, rng, density=55.0,
                          opacity=(0.85, 1.0), scale=0.05)
    _log("courtyard after walls: %d" % len(splats))

    # --- Colonnade: 6 red-brick pillars + overhead arch beam --------------
    pillar_xs = [-7.5, -4.5, -1.5, 1.5, 4.5, 7.5]
    pillar_z = -8.0
    pillar_w = 0.9
    pillar_h = 4.2
    for px in pillar_xs:
        mesh.add_box((px, pillar_h * 0.5, pillar_z), (pillar_w, pillar_h, pillar_w))
        # Brick core with subtle course banding.
        sb.splats_for_box(splats, (px, pillar_h * 0.5, pillar_z),
                          (pillar_w, pillar_h, pillar_w), sb.RED_BRICK, rng,
                          density=150.0, opacity=(0.9, 1.0), scale=0.045,
                          face_weights=dict([("top", 0.15), ("bottom", 0.0)]))
        # Granite base and capital.
        base_c = (px, 0.175, pillar_z)
        mesh.add_box(base_c, (pillar_w + 0.35, 0.35, pillar_w + 0.35))
        sb.splats_for_box(splats, base_c, (pillar_w + 0.35, 0.35, pillar_w + 0.35),
                          sb.GRANITE, rng, density=180.0, opacity=(0.9, 1.0), scale=0.04)
        cap_c = (px, pillar_h - 0.2, pillar_z)
        mesh.add_box(cap_c, (pillar_w + 0.3, 0.4, pillar_w + 0.3))
        sb.splats_for_box(splats, cap_c, (pillar_w + 0.3, 0.4, pillar_w + 0.3),
                          sb.GRANITE, rng, density=180.0, opacity=(0.9, 1.0), scale=0.04)
    # Overhead arch beam spanning the pillar row.
    beam_center = (0.0, pillar_h + 0.45, pillar_z)
    beam_size = (16.8, 0.9, 1.1)
    mesh.add_box(beam_center, beam_size)
    sb.splats_for_box(splats, beam_center, beam_size, sb.RED_BRICK_DARK, rng,
                      density=110.0, opacity=(0.9, 1.0), scale=0.05)
    _log("courtyard after colonnade: %d" % len(splats))

    # Arched brick relief above each pillar gap (visual arch motif).
    for i in range(len(pillar_xs) - 1):
        cxm = (pillar_xs[i] + pillar_xs[i + 1]) * 0.5
        arc_r = 1.05
        cy0 = pillar_h + 0.1
        for k in range(9):
            a = math.pi * (k + 0.5) / 9.0
            ax = cxm - arc_r * math.cos(a)
            ay = cy0 + arc_r * math.sin(a) * 0.55
            sb.splats_for_sphere(splats, (ax, ay, pillar_z), 0.14, sb.RED_BRICK, rng,
                                 density=520.0, opacity=(0.85, 1.0), scale=0.035,
                                 squash=(1.0, 0.7, 0.6))
    _log("courtyard after arches: %d" % len(splats))

    # --- Central circular planter with soil, trunk and banyan canopy -------
    planter_c = (0.0, 0.0, 0.0)
    r_in, r_out, planter_h = 1.75, 2.15, 0.55
    mesh.add_ring(planter_c, r_in, r_out, planter_h, segments=14)
    # Planter wall splats (outer + inner + rim)
    ring_density = 260.0
    circumference = 2.0 * math.pi * (r_in + r_out) * 0.5
    for _ in range(int(circumference * planter_h * 2.0 * ring_density)):
        a = rng.uniform(0.0, 2.0 * math.pi)
        r = r_out if rng.random() < 0.65 else r_in
        y = rng.uniform(0.0, planter_h)
        pos = (planter_c[0] + r * math.cos(a), planter_c[1] + y, planter_c[2] + r * math.sin(a))
        normal = (math.cos(a), 0.0, math.sin(a))
        tangent = (-math.sin(a), 0.0, math.cos(a))
        rot = sb._quat_from_basis(normal, tangent, (0.0, 1.0, 0.0))
        sp = (0.045 * rng.uniform(0.8, 1.2), 0.045 * 0.35, 0.045 * rng.uniform(0.8, 1.2))
        splats.append(sb.make_splat(pos, sb.GRANITE, rng.uniform(0.85, 1.0), sp, rot, rng))
    # Rim
    rim_n = int(2.0 * math.pi * (r_in + r_out) * 0.5 * 0.4 * 900.0)
    for _ in range(rim_n):
        a = rng.uniform(0.0, 2.0 * math.pi)
        r = rng.uniform(r_in, r_out)
        pos = (planter_c[0] + r * math.cos(a), planter_h, planter_c[2] + r * math.sin(a))
        sp = (0.045, 0.015, 0.045)
        splats.append(sb.make_splat(pos, sb.GRANITE, rng.uniform(0.9, 1.0), sp, (1.0, 0.0, 0.0, 0.0), rng))
    # Soil disc
    soil_n = int(math.pi * r_in * r_in * 300.0)
    for _ in range(soil_n):
        a = rng.uniform(0.0, 2.0 * math.pi)
        r = r_in * math.sqrt(rng.uniform(0.0, 1.0))
        pos = (planter_c[0] + r * math.cos(a), planter_h - 0.08, planter_c[2] + r * math.sin(a))
        sp = (0.05, 0.02, 0.05)
        splats.append(sb.make_splat(pos, sb.SOIL, rng.uniform(0.85, 1.0), sp, (1.0, 0.0, 0.0, 0.0), rng))
    _log("courtyard after planter: %d" % len(splats))

    # Banyan trunk (tapered cylinder) + main branches.
    trunk_h = 3.1
    mesh.add_cylinder((0.0, planter_h - 0.05, 0.0), 0.28, trunk_h, segments=10)
    sb.splats_for_cylinder(splats, (0.0, planter_h - 0.05, 0.0), 0.28, trunk_h,
                           sb.TRUNK_BROWN, rng, density=420.0,
                           opacity=(0.9, 1.0), scale=0.045)
    for k in range(5):
        a = 2.0 * math.pi * k / 5.0 + 0.4
        bx = 0.9 * math.cos(a)
        bz = 0.9 * math.sin(a)
        p0 = (0.0, planter_h + trunk_h - 0.4, 0.0)
        p1 = (bx, planter_h + trunk_h + 0.75, bz)
        _sample_branch(splats, p0, p1, 0.13, sb.TRUNK_BROWN, rng, density=520.0)
    _log("courtyard after trunk: %d" % len(splats))

    # Banyan canopy: layered flattened spheres.
    canopy_center = (0.0, planter_h + trunk_h + 1.6, 0.0)
    canopy_blobs = [
        ((0.0, 0.0, 0.0), 2.35, sb.BANYAN_GREEN, 720.0),
        ((-1.5, -0.35, 0.55), 1.55, sb.BANYAN_GREEN_DARK, 640.0),
        ((1.45, -0.25, -0.6), 1.5, sb.BANYAN_GREEN, 640.0),
        ((0.55, 0.55, 1.45), 1.35, sb.BANYAN_GREEN_DARK, 620.0),
        ((-0.6, 0.6, -1.4), 1.3, sb.BANYAN_GREEN, 620.0),
        ((0.15, 1.05, 0.1), 1.15, sb.BANYAN_GREEN_DARK, 600.0),
    ]
    for offset, radius, color, dens in canopy_blobs:
        c = (canopy_center[0] + offset[0], canopy_center[1] + offset[1], canopy_center[2] + offset[2])
        sb.splats_for_sphere(splats, c, radius, color, rng, density=dens,
                             opacity=(0.78, 0.98), scale=0.075,
                             squash=(1.0, 0.62, 1.0))
    _log("courtyard after canopy: %d" % len(splats))

    # --- Stone bench in the front-left quadrant --------------------------
    bench_c = (-4.2, 0.0, 3.6)
    bench_yaw = math.radians(18.0)
    seat_c = (bench_c[0], 0.48, bench_c[2])
    seat_size = (2.1, 0.16, 0.62)
    mesh.add_box(seat_c, seat_size, yaw_rad=bench_yaw)
    sb.splats_for_box(splats, seat_c, seat_size, sb.GRANITE, rng,
                      density=260.0, opacity=(0.9, 1.0), scale=0.04, yaw_rad=bench_yaw)
    for side in (-1.0, 1.0):
        lx = side * 0.78
        leg_c = (
            bench_c[0] + math.cos(bench_yaw) * lx,
            0.2,
            bench_c[2] - math.sin(bench_yaw) * lx,
        )
        leg_size = (0.24, 0.4, 0.5)
        mesh.add_box(leg_c, leg_size, yaw_rad=bench_yaw)
        sb.splats_for_box(splats, leg_c, leg_size, sb.GRANITE, rng,
                          density=280.0, opacity=(0.9, 1.0), scale=0.035, yaw_rad=bench_yaw)
    _log("courtyard after bench: %d" % len(splats))

    # --- Warm sunlight shading: golden splat wash on sun-facing surfaces --
    # A soft light-direction tint is baked into the SH DC colour of splats on
    # the +X / +Z quadrant so the demo has visible warm-vs-cool shading even
    # before the Unity dynamic light is applied.
    sun_dir = geom.vec_normalize((0.55, 0.72, 0.42))
    for i, s in enumerate(splats):
        to_sun = geom.vec_dot(geom.vec_normalize(s.pos + (0.0, 0.001, 0.0)), sun_dir) \
            if geom.vec_length(s.pos) > 1e-6 else 0.0
        warmth = max(0.0, to_sun)
        if warmth > 0.02:
            r = min(1.0, s.color_dc[0] * (1.0 + 0.10 * warmth))
            g = min(1.0, s.color_dc[1] * (1.0 + 0.05 * warmth))
            b = max(0.0, s.color_dc[2] * (1.0 - 0.08 * warmth))
            splats[i] = ply_io.GaussianSplat(
                pos=s.pos, color_dc=(r, g, b), opacity=s.opacity,
                scale=s.scale, rot=s.rot, sh_rest=s.sh_rest,
            )
    _log("courtyard warm shading applied")

    # Ground shadow blob under the canopy (subtle, keeps the scene readable).
    for _ in range(140):
        a = rng.uniform(0.0, 2.0 * math.pi)
        r = 2.6 * math.sqrt(rng.uniform(0.0, 1.0))
        pos = (r * math.cos(a), 0.012, r * math.sin(a))
        sp = (0.09, 0.012, 0.09)
        splats.append(sb.make_splat(pos, sb.SHADOW_GREY, rng.uniform(0.25, 0.45), sp, (1.0, 0.0, 0.0, 0.0), rng))

    total = sb.scale_to_target(splats, COURTYARD_SPLATS, seed=seed + 1)
    _log("courtyard final splat count: %d" % len(total))
    return total, mesh


def _sample_branch(splats, p0, p1, radius, color, rng, density=500.0):
    """Sample a tapered cylindrical branch between two points."""
    axis = geom.vec_sub(p1, p0)
    length = geom.vec_length(axis)
    if length < 1e-6:
        return
    direction = geom.vec_scale(axis, 1.0 / length)
    count = max(1, int(2.0 * math.pi * radius * length * density))
    up = (0.0, 1.0, 0.0) if abs(direction[1]) < 0.9 else (1.0, 0.0, 0.0)
    u = geom.vec_normalize(geom.vec_cross(direction, up))
    v = geom.vec_normalize(geom.vec_cross(direction, u))
    for _ in range(count):
        t = rng.uniform(0.0, 1.0)
        a = rng.uniform(0.0, 2.0 * math.pi)
        rr = radius * (1.0 - 0.35 * t)
        center = (
            p0[0] + axis[0] * t,
            p0[1] + axis[1] * t,
            p0[2] + axis[2] * t,
        )
        normal = (
            u[0] * math.cos(a) + v[0] * math.sin(a),
            u[1] * math.cos(a) + v[1] * math.sin(a),
            u[2] * math.cos(a) + v[2] * math.sin(a),
        )
        pos = (center[0] + normal[0] * rr, center[1] + normal[1] * rr, center[2] + normal[2] * rr)
        rot = sb._quat_from_basis(normal, direction, geom.vec_cross(normal, direction))
        sp = (0.04 * rng.uniform(0.8, 1.2), 0.04 * 0.4, 0.04 * rng.uniform(0.8, 1.2))
        splats.append(sb.make_splat(pos, color, rng.uniform(0.85, 1.0), sp, rot, rng))


# ---------------------------------------------------------------------------
# Scene 2: lab_desk_demo
# ---------------------------------------------------------------------------


def build_lab_desk(seed=20261218):
    """Build the lab desk demo scene splats + proxy mesh in Unity Y-up space.

    Layout (metres):
    * floor: 8 x 8 m light lab tile
    * oak experiment desk (2.4 x 0.8 m top at y = 0.78) against the back wall
    * laptop with dark screen + glowing code window, keyboard deck
    * ceramic mug, stack of books, arched desk lamp
    * office chair in front of the desk
    * back wall with a window frame showing bright sky
    """
    rng = random.Random(seed)
    splats = []
    mesh = sb.MeshBuilder()

    # --- Floor -----------------------------------------------------------
    mesh.add_box((0.0, -0.05, 0.0), (8.0, 0.1, 8.0))
    tile = 0.8
    n = int(8.0 / tile)
    for ix in range(n):
        for iz in range(n):
            cx = -4.0 + tile * (ix + 0.5)
            cz = -4.0 + tile * (iz + 0.5)
            checker = (ix + iz) % 2 == 0
            color = sb.FLOOR_TILE_LAB if checker else (0.66, 0.67, 0.66)
            sb.splats_for_box(splats, (cx, 0.0, cz), (tile * 0.98, 0.02, tile * 0.98),
                              color, rng, density=70.0, opacity=(0.92, 1.0), scale=0.04,
                              face_weights=dict([("top", 1.0), ("bottom", 0.0), ("front", 0.0),
                                                 ("back", 0.0), ("left", 0.0), ("right", 0.0)]))
    _log("lab floor splats: %d" % len(splats))

    # --- Back wall + window frame ----------------------------------------
    wall_z = -4.0
    mesh.add_box((0.0, 1.5, wall_z + 0.1), (8.0, 3.0, 0.2))
    sb.splats_for_box(splats, (0.0, 1.5, wall_z + 0.1), (8.0, 3.0, 0.2),
                      sb.WALL_CREAM, rng, density=45.0, opacity=(0.92, 1.0), scale=0.05)
    # Window opening: bright blue-white panes with a frame.
    win_c = (1.4, 1.85, wall_z + 0.21)
    win_w, win_h = 2.4, 1.5
    pane_rows, pane_cols = 2, 3
    for r in range(pane_rows):
        for c in range(pane_cols):
            px = win_c[0] - win_w * 0.5 + win_w * (c + 0.5) / pane_cols
            py = win_c[1] - win_h * 0.5 + win_h * (r + 0.5) / pane_rows
            sb.splats_for_vertical_quad(
                splats, (px - win_w / pane_cols * 0.44, py - win_h / pane_rows * 0.44, win_c[2]),
                (win_w / pane_cols * 0.88, 0.0, 0.0), (0.0, win_h / pane_rows * 0.88, 0.0),
                sb.WINDOW_BLUE, rng, density=260.0, opacity=(0.95, 1.0), scale=0.035)
    # Window frame bars
    frame_color = sb.METAL_DARK
    for c in range(pane_cols + 1):
        fx = win_c[0] - win_w * 0.5 + win_w * c / pane_cols
        bar_c = (fx, win_c[1], win_c[2] + 0.02)
        bar_size = (0.06, win_h + 0.06, 0.05)
        mesh.add_box(bar_c, bar_size)
        sb.splats_for_box(splats, bar_c, bar_size, frame_color, rng, density=380.0,
                          opacity=(0.95, 1.0), scale=0.02)
    for r in range(pane_rows + 1):
        fy = win_c[1] - win_h * 0.5 + win_h * r / pane_rows
        bar_c = (win_c[0], fy, win_c[2] + 0.02)
        bar_size = (win_w + 0.06, 0.06, 0.05)
        mesh.add_box(bar_c, bar_size)
        sb.splats_for_box(splats, bar_c, bar_size, frame_color, rng, density=380.0,
                          opacity=(0.95, 1.0), scale=0.02)
    # Window sill
    sill_c = (win_c[0], win_c[1] - win_h * 0.5 - 0.04, win_c[2] + 0.08)
    sill_size = (win_w + 0.2, 0.08, 0.28)
    mesh.add_box(sill_c, sill_size)
    sb.splats_for_box(splats, sill_c, sill_size, sb.WALL_CREAM, rng, density=300.0,
                      opacity=(0.95, 1.0), scale=0.03)
    _log("lab after wall/window: %d" % len(splats))

    # --- Oak experiment desk ---------------------------------------------
    desk_c = (0.0, 0.0, -2.55)
    desk_w, desk_d, desk_h = 2.6, 0.85, 0.78
    top_c = (desk_c[0], desk_h - 0.025, desk_c[2])
    top_size = (desk_w, 0.05, desk_d)
    mesh.add_box(top_c, top_size)
    sb.splats_for_box(splats, top_c, top_size, sb.OAK, rng, density=420.0,
                      opacity=(0.95, 1.0), scale=0.035,
                      face_weights=dict([("top", 1.0), ("bottom", 0.1), ("front", 0.35),
                                         ("back", 0.1), ("left", 0.1), ("right", 0.1)]))
    # Side panels
    for side in (-1.0, 1.0):
        px = desk_c[0] + side * (desk_w * 0.5 - 0.04)
        panel_c = (px, desk_h * 0.5 - 0.03, desk_c[2])
        panel_size = (0.07, desk_h - 0.06, desk_d - 0.08)
        mesh.add_box(panel_c, panel_size)
        sb.splats_for_box(splats, panel_c, panel_size, sb.OAK_DARK, rng, density=300.0,
                          opacity=(0.95, 1.0), scale=0.03)
    # Modesty panel at the back
    back_c = (desk_c[0], desk_h * 0.55, desk_c[2] - desk_d * 0.5 + 0.05)
    back_size = (desk_w - 0.16, desk_h * 0.7, 0.05)
    mesh.add_box(back_c, back_size)
    sb.splats_for_box(splats, back_c, back_size, sb.OAK_DARK, rng, density=280.0,
                      opacity=(0.95, 1.0), scale=0.03)
    _log("lab after desk: %d" % len(splats))

    # --- Laptop: base + screen + keyboard ---------------------------------
    laptop_c = (-0.35, desk_h, -2.62)
    laptop_yaw = math.radians(-8.0)
    base_c = (laptop_c[0], laptop_c[1] + 0.009, laptop_c[2])
    base_size = (0.62, 0.018, 0.42)
    mesh.add_box(base_c, base_size, yaw_rad=laptop_yaw)
    sb.splats_for_box(splats, base_c, base_size, sb.METAL_GREY, rng, density=1500.0,
                      opacity=(0.98, 1.0), scale=0.012, yaw_rad=laptop_yaw,
                      face_weights=dict([("top", 1.0), ("bottom", 0.0), ("front", 0.2),
                                         ("back", 0.2), ("left", 0.2), ("right", 0.2)]))
    # Keyboard well (dark inset) and keys
    kb_c = (laptop_c[0], laptop_c[1] + 0.019, laptop_c[2] - 0.02)
    kb_size = (0.46, 0.004, 0.24)
    sb.splats_for_box(splats, kb_c, kb_size, (0.16, 0.16, 0.18), rng, density=2600.0,
                      opacity=(0.98, 1.0), scale=0.007, yaw_rad=laptop_yaw,
                      face_weights=dict([("top", 1.0), ("bottom", 0.0), ("front", 0.0),
                                         ("back", 0.0), ("left", 0.0), ("right", 0.0)]))
    # Individual keycaps
    key_w, key_d = 0.026, 0.021
    for row in range(5):
        for col in range(14):
            lx = -0.21 + col * 0.031
            lz = -0.10 + row * 0.033
            kpos = sb.transform_local((lx, 0.022, lz), (laptop_c[0], laptop_c[1], laptop_c[2] - 0.02), laptop_yaw)
            ksize = (key_w, 0.006, key_d)
            mesh.add_box(kpos, ksize, yaw_rad=laptop_yaw)
            sb.splats_for_box(splats, kpos, ksize, (0.24, 0.24, 0.27), rng, density=5200.0,
                              opacity=(0.98, 1.0), scale=0.005, yaw_rad=laptop_yaw,
                              face_weights=dict([("top", 1.0), ("bottom", 0.0), ("front", 0.0),
                                                 ("back", 0.0), ("left", 0.0), ("right", 0.0)]))
    _log("lab after laptop base/keyboard: %d" % len(splats))

    # Laptop screen: tilted back ~15 degrees, dark bezel + glowing code pane.
    tilt = math.radians(15.0)
    screen_h = 0.40
    hinge = (laptop_c[0], laptop_c[1] + 0.018, laptop_c[2] + 0.19)
    screen_center = (
        hinge[0],
        hinge[1] + math.cos(tilt) * screen_h * 0.5,
        hinge[2] + math.sin(tilt) * screen_h * 0.5,
    )
    screen_size = (0.62, screen_h, 0.012)
    mesh.add_box(screen_center, screen_size, yaw_rad=laptop_yaw)
    sb.splats_for_box(splats, screen_center, screen_size, sb.SCREEN_DARK, rng,
                      density=1100.0, opacity=(0.98, 1.0), scale=0.012,
                      yaw_rad=laptop_yaw,
                      face_weights=dict([("top", 0.1), ("bottom", 0.1), ("front", 1.0),
                                         ("back", 0.6), ("left", 0.1), ("right", 0.1)]))
    # Glowing code pane on the front face of the screen.
    code_origin = sb.transform_local(
        (-0.25, 0.06, 0.008), (screen_center[0], screen_center[1] - screen_h * 0.5, screen_center[2]), laptop_yaw
    )
    sb.splats_for_vertical_quad(
        splats, code_origin, (0.50, 0.0, 0.0), (0.0, 0.30, 0.0),
        sb.SCREEN_GLOW, rng, density=1800.0, opacity=(0.9, 1.0), scale=0.008)
    _log("lab after screen: %d" % len(splats))

    # --- Ceramic mug ------------------------------------------------------
    mug_c = (0.42, desk_h, -2.35)
    mug_r, mug_h = 0.055, 0.11
    mesh.add_cylinder((mug_c[0], mug_c[1], mug_c[2]), mug_r, mug_h, segments=10)
    sb.splats_for_cylinder(splats, (mug_c[0], mug_c[1], mug_c[2]), mug_r, mug_h,
                           sb.CERAMIC_WHITE, rng, density=3400.0,
                           opacity=(0.98, 1.0), scale=0.008, cap_top=False)
    # Dark coffee surface disc
    for _ in range(90):
        a = rng.uniform(0.0, 2.0 * math.pi)
        r = mug_r * 0.86 * math.sqrt(rng.uniform(0.0, 1.0))
        pos = (mug_c[0] + r * math.cos(a), mug_c[1] + mug_h - 0.015, mug_c[2] + r * math.sin(a))
        sp = (0.012, 0.004, 0.012)
        splats.append(sb.make_splat(pos, (0.20, 0.12, 0.07), rng.uniform(0.95, 1.0), sp, (1.0, 0.0, 0.0, 0.0), rng))
    # Handle (torus segment approximated by sphere blobs)
    for k in range(7):
        a = math.pi * (k / 6.0) - math.pi * 0.5
        hx = mug_c[0] + mug_r + 0.035 + 0.032 * math.cos(a)
        hy = mug_c[1] + mug_h * 0.55 + 0.032 * math.sin(a)
        sb.splats_for_sphere(splats, (hx, hy, mug_c[2]), 0.011, sb.CERAMIC_WHITE, rng,
                             density=26000.0, opacity=(0.98, 1.0), scale=0.006)
    _log("lab after mug: %d" % len(splats))

    # --- Stack of books ---------------------------------------------------
    book_x = -1.02
    book_z = -2.55
    book_y = desk_h
    for k in range(4):
        bw = 0.30 - 0.015 * k
        bd = 0.22 - 0.008 * k
        bh = 0.035 + 0.006 * (k % 2)
        yaw = math.radians(rng.uniform(-9.0, 9.0))
        cpos = (book_x + rng.uniform(-0.012, 0.012), book_y + bh * 0.5, book_z + rng.uniform(-0.01, 0.01))
        mesh.add_box(cpos, (bw, bh, bd), yaw_rad=yaw)
        sb.splats_for_box(splats, cpos, (bw, bh, bd), sb.BOOK_COLORS[k % len(sb.BOOK_COLORS)],
                          rng, density=2400.0, opacity=(0.98, 1.0), scale=0.008, yaw_rad=yaw)
        # Page block (lighter) on the front side
        page_c = (cpos[0], cpos[1], cpos[2] + bd * 0.5 + 0.002)
        sb.splats_for_box(splats, page_c, (bw * 0.94, bh * 0.8, 0.004), (0.90, 0.88, 0.82),
                          rng, density=3200.0, opacity=(0.98, 1.0), scale=0.006, yaw_rad=yaw)
        book_y += bh
    _log("lab after books: %d" % len(splats))

    # --- Arched desk lamp --------------------------------------------------
    lamp_base = (0.95, desk_h, -2.72)
    base_r, base_h = 0.09, 0.025
    mesh.add_cylinder((lamp_base[0], lamp_base[1], lamp_base[2]), base_r, base_h, segments=10)
    sb.splats_for_cylinder(splats, (lamp_base[0], lamp_base[1], lamp_base[2]), base_r, base_h,
                           sb.LAMP_GREEN, rng, density=3600.0, opacity=(0.98, 1.0), scale=0.01)
    # Vertical stem
    stem_h = 0.46
    mesh.add_cylinder((lamp_base[0], lamp_base[1] + base_h, lamp_base[2]), 0.012, stem_h, segments=8)
    sb.splats_for_cylinder(splats, (lamp_base[0], lamp_base[1] + base_h, lamp_base[2]), 0.012, stem_h,
                           sb.LAMP_GREEN, rng, density=9000.0, opacity=(0.98, 1.0), scale=0.006)
    # Arched gooseneck: quarter-circle tube
    arc_r = 0.28
    arc_cx = lamp_base[0] - arc_r
    arc_cy = lamp_base[1] + base_h + stem_h
    for k in range(16):
        a = math.pi * 0.5 * (k / 15.0)
        px = arc_cx + arc_r * math.cos(a)
        py = arc_cy + arc_r * math.sin(a)
        sb.splats_for_sphere(splats, (px, py, lamp_base[2]), 0.013, sb.LAMP_GREEN, rng,
                             density=16000.0, opacity=(0.98, 1.0), scale=0.007)
    # Lamp shade (hemisphere) + warm bulb glow
    shade_c = (arc_cx, arc_cy, lamp_base[2])
    mesh.add_cylinder((shade_c[0], shade_c[1] - 0.09, shade_c[2]), 0.085, 0.11, segments=10)
    sb.splats_for_cylinder(splats, (shade_c[0], shade_c[1] - 0.09, shade_c[2]), 0.085, 0.11,
                           sb.LAMP_GREEN, rng, density=4200.0, opacity=(0.98, 1.0), scale=0.008)
    sb.splats_for_sphere(splats, (shade_c[0], shade_c[1] - 0.09, shade_c[2]), 0.06,
                         (1.0, 0.93, 0.70), rng, density=9000.0, opacity=(0.98, 1.0),
                         scale=0.009, squash=(1.0, 0.5, 1.0))
    _log("lab after lamp: %d" % len(splats))

    # --- Office chair ------------------------------------------------------
    chair_c = (0.05, 0.0, -1.45)
    chair_yaw = math.radians(12.0)
    seat_c = (chair_c[0], 0.46, chair_c[2])
    seat_size = (0.48, 0.07, 0.46)
    mesh.add_box(seat_c, seat_size, yaw_rad=chair_yaw)
    sb.splats_for_box(splats, seat_c, seat_size, sb.CHAIR_GREY, rng, density=1100.0,
                      opacity=(0.98, 1.0), scale=0.012, yaw_rad=chair_yaw)
    back_c = (chair_c[0], 0.78, chair_c[2] - 0.22)
    back_size = (0.44, 0.52, 0.06)
    mesh.add_box(back_c, back_size, yaw_rad=chair_yaw)
    sb.splats_for_box(splats, back_c, back_size, sb.CHAIR_GREY, rng, density=1100.0,
                      opacity=(0.98, 1.0), scale=0.012, yaw_rad=chair_yaw)
    # Central column + star base
    mesh.add_cylinder((chair_c[0], 0.05, chair_c[2]), 0.03, 0.36, segments=8)
    sb.splats_for_cylinder(splats, (chair_c[0], 0.05, chair_c[2]), 0.03, 0.36,
                           sb.METAL_DARK, rng, density=6000.0, opacity=(0.98, 1.0), scale=0.007)
    for k in range(5):
        a = 2.0 * math.pi * k / 5.0 + 0.3
        leg_len = 0.30
        leg_mid = (chair_c[0] + math.cos(a) * leg_len * 0.5, 0.045, chair_c[2] + math.sin(a) * leg_len * 0.5)
        mesh.add_box(leg_mid, (leg_len, 0.035, 0.05), yaw_rad=-a)
        sb.splats_for_box(splats, leg_mid, (leg_len, 0.035, 0.05), sb.METAL_DARK, rng,
                          density=2600.0, opacity=(0.98, 1.0), scale=0.008, yaw_rad=-a)
    _log("lab after chair: %d" % len(splats))

    total = sb.scale_to_target(splats, LAB_DESK_SPLATS, seed=seed + 1)
    _log("lab final splat count: %d" % len(total))
    return total, mesh


# ---------------------------------------------------------------------------
# Export helpers
# ---------------------------------------------------------------------------


def _bounds_of(verts, fallback_min=(0.0, 0.0, 0.0), fallback_max=(1.0, 1.0, 1.0)):
    if not verts:
        return list(fallback_min), list(fallback_max)
    xs = [v[0] for v in verts]
    ys = [v[1] for v in verts]
    zs = [v[2] for v in verts]
    return [min(xs), min(ys), min(zs)], [max(xs), max(ys), max(zs)]


def _bounds_union(a, b):
    return (
        [min(a[0][i], b[0][i]) for i in range(3)],
        [max(a[1][i], b[1][i]) for i in range(3)],
    )


def export_scene(out_root, scene_id, display_name, splats, mesh, sh_degree,
                 camera_pos, camera_euler, beacons, light_dir_euler,
                 extra_manifest=None, write_proxy=True):
    """Write point_cloud.ply, proxy_collider.obj and scene_manifest.json."""
    scene_dir = os.path.join(out_root, scene_id)
    os.makedirs(scene_dir, exist_ok=True)
    ply_path = os.path.join(scene_dir, "point_cloud.ply")
    ply_io.write_splat_ply(
        ply_path, splats, sh_degree=sh_degree, fmt="binary_little_endian",
        extra_comments=[
            "Unity left-handed Y-up, ground plane at y = 0",
            "scene_id=%s" % scene_id,
            "display_name=%s" % display_name,
        ],
    )
    _log("wrote %s (%d splats)" % (ply_path, len(splats)))
    bounds_min, bounds_max = _bounds_of([s.pos for s in splats])
    if write_proxy:
        obj_path = os.path.join(scene_dir, "proxy_collider.obj")
        ply_io.write_obj(obj_path, mesh.verts, mesh.faces,
                         "proxy collider for %s (Unity Y-up, y=0 floor)" % scene_id)
        _log("wrote %s (%d verts / %d faces)" % (obj_path, len(mesh.verts), len(mesh.faces)))
        mesh_min, mesh_max = _bounds_of(mesh.verts)
        bounds_min, bounds_max = _bounds_union((bounds_min, bounds_max), (mesh_min, mesh_max))
    manifest = prune_and_align.build_scene_manifest(
        scene_id, display_name, len(splats), sh_degree,
        bounds_min, bounds_max, camera_pos, camera_euler, beacons,
        light_dir_euler,
        ply_file="point_cloud.ply",
        collider_obj_file="proxy_collider.obj" if write_proxy else "",
        coordinate_frame=COORDINATE_FRAME,
        extra=extra_manifest,
    )
    manifest_path = os.path.join(scene_dir, "scene_manifest.json")
    prune_and_align.write_scene_manifest(manifest_path, manifest)
    prune_and_align.validate_scene_manifest(manifest)
    _log("wrote %s" % manifest_path)
    return manifest


def courtyard_manifest_extras():
    return dict([
        ("description", "Red-brick colonnade courtyard with central banyan planter and stone bench"),
        ("sunlight_color", [1.0, 0.94, 0.82]),
        ("ambient_color", [0.45, 0.50, 0.58]),
        ("splat_budget", COURTYARD_SPLATS),
        ("tags", ["courtyard", "brick", "colonnade", "banyan", "benchmark"]),
    ])


def lab_manifest_extras():
    return dict([
        ("description", "Research lab workstation with oak desk, laptop, arched lamp and window"),
        ("sunlight_color", [1.0, 0.97, 0.90]),
        ("ambient_color", [0.50, 0.54, 0.60]),
        ("splat_budget", LAB_DESK_SPLATS),
        ("tags", ["lab", "desk", "laptop", "lamp", "window"]),
    ])


def generate_all(out_dir=DEFAULT_OUT_DIR, sh_degree=1, verbose=True):
    """Generate both seed scenes + scenes_index.json; returns summary dict."""
    os.makedirs(out_dir, exist_ok=True)
    results = dict()

    # --- courtyard_demo ----------------------------------------------------
    splats, mesh = build_courtyard()
    manifest = export_scene(
        out_dir, COURTYARD_ID, COURTYARD_NAME, splats, mesh, sh_degree,
        camera_pos=[0.0, 2.6, 12.5],
        camera_euler=[12.0, 180.0, 0.0],
        beacons=[[-7.5, 1.6, -8.0], [0.0, 2.4, 0.0], [7.5, 1.6, -8.0]],
        light_dir_euler=[48.0, -32.0, 0.0],
        extra_manifest=courtyard_manifest_extras(),
    )
    results[COURTYARD_ID] = manifest

    # --- lab_desk_demo -----------------------------------------------------
    splats, mesh = build_lab_desk()
    manifest = export_scene(
        out_dir, LAB_DESK_ID, LAB_DESK_NAME, splats, mesh, sh_degree,
        camera_pos=[0.2, 1.65, 2.9],
        camera_euler=[14.0, 180.0, 0.0],
        beacons=[[-1.02, 1.0, -2.55], [0.95, 1.45, -2.72], [1.4, 1.85, -3.9]],
        light_dir_euler=[42.0, 28.0, 0.0],
        extra_manifest=lab_manifest_extras(),
    )
    results[LAB_DESK_ID] = manifest

    # --- scenes_index.json -------------------------------------------------
    index = dict([("scenes", [COURTYARD_ID, LAB_DESK_ID])])
    index_path = os.path.join(out_dir, "scenes_index.json")
    with open(index_path, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(index, fh, indent=2)
        fh.write("\n")
    _log("wrote %s" % index_path)
    return results


def build_parser():
    ap = argparse.ArgumentParser(description="Generate deterministic 3DGS seed scenes for Unity")
    ap.add_argument("--out-dir", default=DEFAULT_OUT_DIR,
                    help="StreamingAssets/Scenes output directory")
    ap.add_argument("--sh-degree", type=int, default=1, choices=(0, 1, 2, 3),
                    help="spherical harmonics degree written into the PLY")
    ap.add_argument("--verify", action="store_true", help="reload and verify written files")
    return ap


def main(argv=None):
    args = build_parser().parse_args(argv)
    results = generate_all(args.out_dir, sh_degree=args.sh_degree)
    for scene_id, manifest in results.items():
        print("%s: %d splats, SH%d, bounds %s .. %s" % (
            scene_id, manifest["splat_count"], manifest["sh_degree"],
            manifest["bounds_min"], manifest["bounds_max"]))
    if args.verify:
        verify_scene(out_dir=args.out_dir)
    return 0



# ---------------------------------------------------------------------------
# Verification
# ---------------------------------------------------------------------------


def verify_scene(scene_dir=None, out_dir=DEFAULT_OUT_DIR, strict=True):
    """Reload generated files and check the shared StreamingAssets contract.

    Returns a dict of per-scene verification results.  Raises AssertionError
    when ``strict`` is True and any check fails.
    """
    checked = dict()
    scene_dirs = []
    if scene_dir is not None:
        scene_dirs = [scene_dir]
    else:
        for name in sorted(os.listdir(out_dir)):
            full = os.path.join(out_dir, name)
            if os.path.isdir(full) and os.path.isfile(os.path.join(full, "scene_manifest.json")):
                scene_dirs.append(full)
    for sd in scene_dirs:
        sid = os.path.basename(sd.rstrip(os.sep))
        manifest = prune_and_align.read_scene_manifest(os.path.join(sd, "scene_manifest.json"))
        prune_and_align.validate_scene_manifest(manifest)
        splats, sh_degree = ply_io.read_splat_ply(os.path.join(sd, "point_cloud.ply"))
        assert sh_degree == manifest["sh_degree"], (
            "SH degree mismatch: PLY %d vs manifest %d" % (sh_degree, manifest["sh_degree"]))
        assert len(splats) == manifest["splat_count"], (
            "splat count mismatch: PLY %d vs manifest %d" % (len(splats), manifest["splat_count"]))
        verts, faces = ply_io.read_obj(os.path.join(sd, "proxy_collider.obj"))
        assert len(verts) >= 3 and len(faces) >= 1, "proxy_collider.obj is degenerate"
        ys = [v[1] for v in verts]
        assert min(ys) <= 0.05, "proxy collider floor must sit at y = 0"
        # Ground plane leveling: the lowest splat population must sit at y = 0.
        splat_ys = sorted(s.pos[1] for s in splats)
        n_low = int(len(splat_ys) * 0.10)
        low_cut = splat_ys[min(len(splat_ys) - 1, n_low)]
        assert low_cut < 0.3, (
            "lowest 10%% of splats are not leveled to the y = 0 floor (y=%.3f)" % low_cut)
        assert splat_ys[0] >= -0.35, "splats below the y = 0 floor"
        floor_band = sum(1 for y in splat_ys if y <= 0.05)
        assert floor_band >= max(8, int(0.05 * len(splat_ys))), (
            "too few splats lying exactly on the y = 0 floor plane: %d" % floor_band)
        # Rotation quaternions must be unit length.
        for s in splats[:64]:
            n2 = sum(c * c for c in s.rot)
            assert abs(n2 - 1.0) < 1e-3, "non-unit rotation quaternion"
        checked[sid] = dict([
            ("splats", len(splats)),
            ("sh_degree", sh_degree),
            ("proxy_verts", len(verts)),
            ("proxy_faces", len(faces)),
            ("min_splat_y", splat_ys[0]),
        ])
    return checked


if __name__ == "__main__":
    sys.exit(main())
