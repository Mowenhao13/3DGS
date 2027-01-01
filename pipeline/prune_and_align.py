"""COLMAP RDF -> Unity left-handed Y-up conversion, RANSAC ground leveling,
budget splat pruning and scene_manifest.json emission.

Coordinate conversion
---------------------
COLMAP reconstructs in a right-handed frame with Y pointing *down* (RDF:
X-right, Y-down, Z-forward).  Unity is left-handed with Y up.  The conversion
for points is the axis reflection ``(x, -y, z)``; rotations are converted with
the equivalent matrix identity ``R' = M R M`` where ``M = diag(1, -1, 1)``,
i.e. a quaternion ``(w, x, y, z)`` becomes ``(w, -x, y, -z)``.

Ground leveling
---------------
Deterministic RANSAC (seeded) fits the dominant ground plane among low
splats; a rotation ``R_align`` maps the plane normal onto Unity ``+Y`` and a
translation puts the plane at ``y = 0``.  The same 4x4 matrix is applied to
positions, the 3x3 part to rotations, and the covariance is transformed as
``Sigma' = R Sigma R^T``.

Usage
-----
    python3 -m pipeline.prune_and_align --input-splat runs/scene/point_cloud.ply \
        --input-mesh runs/scene/proxy_collider.obj --out-dir Scenes/courtyard \
        --scene-id courtyard --display-name "SYSU Courtyard" --max-splats 500000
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

DEFAULT_MAX_SPLATS = 500000
DEFAULT_MIN_OPACITY = 0.005
DEFAULT_MAX_SCALE = 10.0
DEFAULT_PLANE_INLIER_DIST = 0.08
DEFAULT_RANSAC_ITERS = 256
DEFAULT_SEED = 20261217


def _log(msg):
    print("[prune_and_align] %s" % msg, flush=True)


# ---------------------------------------------------------------------------
# RANSAC ground plane fitting
# ---------------------------------------------------------------------------


def fit_plane_svd(points):
    """Least-squares plane via SVD-free covariance eigenvector (Jacobi rotation).

    Returns (normal, d) with unit normal and ``n . p + d = 0``.
    """
    n = len(points)
    if n < 3:
        raise ValueError("At least 3 points are required to fit a plane")
    cx = sum(p[0] for p in points) / n
    cy = sum(p[1] for p in points) / n
    cz = sum(p[2] for p in points) / n
    # 3x3 covariance of centered coordinates.
    xx = yy = zz = xy = xz = yz = 0.0
    for p in points:
        dx, dy, dz = p[0] - cx, p[1] - cy, p[2] - cz
        xx += dx * dx
        yy += dy * dy
        zz += dz * dz
        xy += dx * dy
        xz += dx * dz
        yz += dy * dz
    cov = [[xx, xy, xz], [xy, yy, yz], [xz, yz, zz]]
    normal = _smallest_eigenvector(cov)
    d = -(normal[0] * cx + normal[1] * cy + normal[2] * cz)
    return normal, d


def _smallest_eigenvector(m):
    """Eigenvector of the smallest eigenvalue of a symmetric 3x3 matrix.

    Uses the analytic eigenvalue characterization (Smith's algorithm), which
    is deterministic and numerically stable for the near-planar covariance
    matrices produced by RANSAC inlier sets.
    """
    a00, a01, a02 = m[0][0], m[0][1], m[0][2]
    a11, a12, a22 = m[1][1], m[1][2], m[2][2]
    q = (a00 + a11 + a22) / 3.0
    p1 = a01 * a01 + a02 * a02 + a12 * a12
    if p1 < 1e-24:
        # Already diagonal: pick the smallest diagonal entry.
        diag = [a00, a11, a22]
        i = min(range(3), key=lambda k: diag[k])
        vec = [0.0, 0.0, 0.0]
        vec[i] = 1.0
        return tuple(vec)
    p2 = (a00 - q) ** 2 + (a11 - q) ** 2 + (a22 - q) ** 2 + 2.0 * p1
    p = math.sqrt(p2 / 6.0)
    b = [
        [(a00 - q) / p, a01 / p, a02 / p],
        [a01 / p, (a11 - q) / p, a12 / p],
        [a02 / p, a12 / p, (a22 - q) / p],
    ]
    r = geom.mat3_det(b) / 2.0
    phi = math.acos(max(-1.0, min(1.0, r))) / 3.0
    eig1 = q + 2.0 * p * math.cos(phi)
    eig3 = q + 2.0 * p * math.cos(phi + 2.0 * math.pi / 3.0)
    eig2 = 3.0 * q - eig1 - eig3
    lam = min(eig1, eig2, eig3)
    # Eigenvector via the null space of (A - lam I): use the two rows with
    # the most reliable cross product.
    rows = [
        (a00 - lam, a01, a02),
        (a01, a11 - lam, a12),
        (a02, a12, a22 - lam),
    ]
    best = None
    best_len = -1.0
    for i in range(3):
        j = (i + 1) % 3
        cr = geom.vec_cross(rows[i], rows[j])
        ln = geom.vec_length(cr)
        if ln > best_len:
            best_len = ln
            best = cr
    if best is None or best_len < 1e-12:
        return (0.0, 0.0, 1.0)
    return geom.vec_normalize(best)


def ransac_ground_plane(points, dist_thresh=DEFAULT_PLANE_INLIER_DIST,
                        iters=DEFAULT_RANSAC_ITERS, seed=DEFAULT_SEED,
                        refine=True):
    """Deterministic RANSAC dominant-plane fit.

    Parameters
    ----------
    points: candidate points (already restricted to the lower part of the
        scene by the caller when the full cloud contains ceilings).
    dist_thresh: inlier distance threshold in scene units.
    iters: number of random 3-point hypotheses.
    seed: RNG seed -> identical plane for identical input on every run.

    Returns
    -------
    (normal, d, inlier_mask, stats) with the normal oriented toward +Y
    (Unity up) so that the ground plane normal points into free space.
    """
    n = len(points)
    if n < 3:
        raise ValueError("RANSAC needs at least 3 points, got %d" % n)
    rng = random.Random(seed)
    best_inliers = [False] * n
    best_count = -1
    best_plane = None
    idxs = list(range(n))
    for _it in range(iters):
        if n >= 3:
            sample = rng.sample(idxs, 3)
        else:
            sample = idxs[:]
        p0, p1, p2 = points[sample[0]], points[sample[1]], points[sample[2]]
        e1 = geom.vec_sub(p1, p0)
        e2 = geom.vec_sub(p2, p0)
        normal = geom.vec_cross(e1, e2)
        if geom.vec_length(normal) < 1e-9:
            continue
        normal = geom.vec_normalize(normal)
        d = -geom.vec_dot(normal, p0)
        count = 0
        mask = [False] * n
        for i, p in enumerate(points):
            if abs(normal[0] * p[0] + normal[1] * p[1] + normal[2] * p[2] + d) <= dist_thresh:
                mask[i] = True
                count += 1
        if count > best_count:
            best_count = count
            best_inliers = mask
            best_plane = (normal, d)
    if best_plane is None:
        raise RuntimeError("RANSAC failed to find any valid plane hypothesis")
    normal, d = best_plane
    inliers = [p for p, keep in zip(points, best_inliers) if keep]
    if refine and len(inliers) >= 3:
        try:
            normal, d = fit_plane_svd(inliers)
        except Exception:
            pass
    # Orient the normal toward +Y (Unity up).
    if normal[1] < 0.0:
        normal = (-normal[0], -normal[1], -normal[2])
        d = -d
    stats = dict(inliers=best_count, total=n, ratio=best_count / float(n))
    return normal, d, best_inliers, stats


def leveling_matrix(normal, d):
    """4x4 matrix that maps the ground plane onto Unity y = 0.

    R rotates ``normal`` onto ``+Y``; the translation shifts the plane
    (which passes through ``-d * normal``) onto the origin along Y.
    """
    r = geom.rotation_align_vectors(normal, (0.0, 1.0, 0.0))
    m = [
        [r[0][0], r[0][1], r[0][2], 0.0],
        [r[1][0], r[1][1], r[1][2], 0.0],
        [r[2][0], r[2][1], r[2][2], 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ]
    # A point on the plane: p = -d * normal. After R it lands at height
    # (-d) along +Y, so translate by +d on Y to bring it to 0.
    m[1][3] = d
    return m


# ---------------------------------------------------------------------------
# Splat conversion: RDF -> Unity + leveling
# ---------------------------------------------------------------------------


def convert_splat_rdf_to_unity(splat):
    """Convert one GaussianSplat from COLMAP RDF to Unity left-handed Y-up."""
    pos = geom.rdf_to_unity_point(splat.pos)
    rot = geom.rdf_to_unity_quat(splat.rot)
    return ply_io.GaussianSplat(
        pos=pos, color_dc=splat.color_dc, opacity=splat.opacity,
        scale=splat.scale, rot=rot, sh_rest=splat.sh_rest,
    )


def apply_leveling(splat, level_m):
    """Apply a 4x4 leveling matrix to one splat (position + rotation)."""
    pos = geom.mat4_transform_point(level_m, splat.pos)
    r3 = geom.mat4_rotation_part(level_m)
    q_lev = geom.matrix_to_quat(r3)
    rot = geom.quat_mul(q_lev, splat.rot)
    return ply_io.GaussianSplat(
        pos=pos, color_dc=splat.color_dc, opacity=splat.opacity,
        scale=splat.scale, rot=rot, sh_rest=splat.sh_rest,
    )


def covariance_after_transform(splat, level_m=None):
    """3x3 covariance of a splat after optional leveling rotation."""
    rot = splat.rot
    if level_m is not None:
        rot = geom.quat_mul(geom.matrix_to_quat(geom.mat4_rotation_part(level_m)), splat.rot)
    return geom.splat_covariance(rot, splat.scale)


def transform_obj_rdf_to_unity(verts, faces, level_m=None):
    """Convert an OBJ mesh from COLMAP RDF to Unity Y-up (+ optional leveling)."""
    out = []
    for v in verts:
        p = geom.rdf_to_unity_point(v)
        if level_m is not None:
            p = geom.mat4_transform_point(level_m, p)
        out.append(p)
    return out, [tuple(f) for f in faces]


def flip_mesh_winding(faces):
    """Reverse triangle winding (needed when an axis reflection flips handedness)."""
    return [(f[0], f[2], f[1]) for f in faces]


# ---------------------------------------------------------------------------
# Pruning
# ---------------------------------------------------------------------------


def splat_importance(splat):
    """Importance score for budget pruning: opaque, large, visible splats first."""
    # Product of scales approximates projected area; opacity weights visibility.
    vol = splat.scale[0] * splat.scale[1] * splat.scale[2]
    return splat.opacity * (vol ** 0.5)


def prune_splats(splats, max_splats=DEFAULT_MAX_SPLATS, min_opacity=DEFAULT_MIN_OPACITY,
                 max_scale=DEFAULT_MAX_SCALE):
    """Prune transparent / huge-floater splats and enforce a splat budget.

    Deterministic ordering: stable sort by descending importance, ties broken
    by original index.

    Returns
    -------
    (kept_splats, stats) where stats records every pruning stage.
    """
    n0 = len(splats)
    kept = []
    dropped_opacity = 0
    dropped_scale = 0
    for s in splats:
        if s.opacity < min_opacity:
            dropped_opacity += 1
            continue
        if max(s.scale) > max_scale:
            dropped_scale += 1
            continue
        kept.append(s)
    after_quality = len(kept)
    if len(kept) > max_splats:
        order = sorted(range(len(kept)), key=lambda i: (-splat_importance(kept[i]), i))
        keep_idx = set(order[:max_splats])
        kept = [s for i, s in enumerate(kept) if i in keep_idx]
    stats = dict([
        ("input", n0),
        ("dropped_low_opacity", dropped_opacity),
        ("dropped_huge_scale", dropped_scale),
        ("after_quality", after_quality),
        ("dropped_budget", after_quality - len(kept)),
        ("output", len(kept)),
    ])
    return kept, stats


# ---------------------------------------------------------------------------
# Scene manifest
# ---------------------------------------------------------------------------


def compute_bounds(verts):
    xs = [v[0] for v in verts]
    ys = [v[1] for v in verts]
    zs = [v[2] for v in verts]
    return [min(xs), min(ys), min(zs)], [max(xs), max(ys), max(zs)]


def auto_camera_pose(bounds_min, bounds_max):
    """Default camera: pulled back along +Z and +Y looking at the scene center."""
    cx = (bounds_min[0] + bounds_max[0]) * 0.5
    cy = (bounds_min[1] + bounds_max[1]) * 0.5
    cz = (bounds_min[2] + bounds_max[2]) * 0.5
    span = max(
        bounds_max[0] - bounds_min[0],
        bounds_max[1] - bounds_min[1],
        bounds_max[2] - bounds_min[2],
        1.0,
    )
    pos = [cx, cy + span * 0.35, cz + span * 0.9]
    # Unity +Z-forward euler degrees: yaw=180 looks back toward -Z (scene center), +pitch tilts down.
    euler = [18.0, 180.0, 0.0]
    return pos, euler


def auto_beacons(bounds_min, bounds_max):
    """Three beacon positions spread across the scene volume."""
    b0 = [bounds_min[0], bounds_min[1] + 0.6, bounds_min[2]]
    b1 = [
        (bounds_min[0] + bounds_max[0]) * 0.5,
        bounds_min[1] + 0.9,
        (bounds_min[2] + bounds_max[2]) * 0.5,
    ]
    b2 = [bounds_max[0], bounds_min[1] + 0.6, bounds_max[2]]
    return [b0, b1, b2]


def build_scene_manifest(scene_id, display_name, splat_count, sh_degree,
                         bounds_min, bounds_max, camera_pos, camera_euler,
                         beacons, light_dir_euler, ply_file="point_cloud.ply",
                         collider_obj_file="proxy_collider.obj",
                         coordinate_frame="unity_yup_leveled", extra=None):
    """Assemble the StreamingAssets scene_manifest.json payload."""
    manifest = dict([
        ("scene_id", scene_id),
        ("display_name", display_name),
        ("coordinate_frame", coordinate_frame),
        ("splat_count", int(splat_count)),
        ("sh_degree", int(sh_degree)),
        ("ply_file", ply_file),
        ("collider_obj_file", collider_obj_file),
        ("bounds_min", [float(v) for v in bounds_min]),
        ("bounds_max", [float(v) for v in bounds_max]),
        ("default_camera_pos", [float(v) for v in camera_pos]),
        ("default_camera_euler", [float(v) for v in camera_euler]),
        ("beacons", [[float(c) for c in b] for b in beacons]),
        ("light_dir_euler", [float(v) for v in light_dir_euler]),
    ])
    if extra:
        for k, v in extra.items():
            manifest[k] = v
    return manifest


def write_scene_manifest(path, manifest):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(manifest, fh, ensure_ascii=False, indent=2)
        fh.write("\n")
    return path


def read_scene_manifest(path):
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def validate_scene_manifest(manifest):
    """Verify all keys required by the Unity SceneManifestData contract exist."""
    required = [
        "scene_id", "display_name", "coordinate_frame", "splat_count", "sh_degree",
        "ply_file", "collider_obj_file", "bounds_min", "bounds_max",
        "default_camera_pos", "default_camera_euler", "beacons", "light_dir_euler",
    ]
    missing = [k for k in required if k not in manifest]
    if missing:
        raise ValueError("scene_manifest.json missing keys: %s" % missing)
    for key in ("bounds_min", "bounds_max", "default_camera_pos", "default_camera_euler", "light_dir_euler"):
        if len(manifest[key]) != 3:
            raise ValueError("scene_manifest key %s must have 3 components" % key)
    if len(manifest["beacons"]) != 3:
        raise ValueError("scene_manifest beacons must contain exactly 3 entries")
    for b in manifest["beacons"]:
        if len(b) != 3:
            raise ValueError("each beacon must have 3 components")
    return True


# ---------------------------------------------------------------------------
# End-to-end processing
# ---------------------------------------------------------------------------


def process_scene(input_splat, input_mesh, out_dir, scene_id, display_name,
                  max_splats=DEFAULT_MAX_SPLATS, min_opacity=DEFAULT_MIN_OPACITY,
                  max_scale=DEFAULT_MAX_SCALE, ransac_dist=DEFAULT_PLANE_INLIER_DIST,
                  ransac_iters=DEFAULT_RANSAC_ITERS, seed=DEFAULT_SEED,
                  lower_fraction=0.35, camera_pos=None, camera_euler=None,
                  beacons=None, light_dir_euler=(50.0, -30.0, 0.0),
                  write_proxy=True, ply_out_name="point_cloud.ply",
                  obj_out_name="proxy_collider.obj", manifest_extra=None,
                  fmt="binary_little_endian"):
    """Run the full RDF->Unity conversion, leveling, pruning and export.

    Returns the written scene manifest dict.
    """
    if not os.path.isfile(input_splat):
        raise FileNotFoundError(input_splat)
    _log("reading splat PLY: %s" % input_splat)
    splats, sh_degree = ply_io.read_splat_ply(input_splat)
    _log("loaded %d splats (SH degree %d)" % (len(splats), sh_degree))
    unified = [convert_splat_rdf_to_unity(s) for s in splats]
    ys = sorted(s.pos[1] for s in unified)
    low_cut = ys[min(len(ys) - 1, int(len(ys) * lower_fraction))]
    candidates = [s.pos for s in unified if s.pos[1] <= low_cut]
    _log("RANSAC ground fit on %d low splats" % len(candidates))
    normal, d, _mask, plane_stats = ransac_ground_plane(
        candidates, dist_thresh=ransac_dist, iters=ransac_iters, seed=seed
    )
    level_m = leveling_matrix(normal, d)
    _log("ground plane normal %s, d=%.4f, inlier ratio %.2f" % (
        tuple(round(v, 4) for v in normal), d, plane_stats["ratio"]))
    leveled = [apply_leveling(s, level_m) for s in unified]
    pruned, prune_stats = prune_splats(leveled, max_splats, min_opacity, max_scale)
    _log("pruning: %s" % prune_stats)
    os.makedirs(out_dir, exist_ok=True)
    ply_path = os.path.join(out_dir, ply_out_name)
    ply_io.write_splat_ply(ply_path, pruned, sh_degree=sh_degree, fmt=fmt)
    _log("wrote %s (%d splats)" % (ply_path, len(pruned)))
    bounds_min, bounds_max = compute_bounds([s.pos for s in pruned]) if pruned else ([0, 0, 0], [1, 1, 1])
    obj_path = None
    if write_proxy:
        if input_mesh and os.path.isfile(input_mesh):
            verts, faces = ply_io.read_obj(input_mesh)
            verts, faces = transform_obj_rdf_to_unity(verts, faces, level_m)
            faces = flip_mesh_winding(faces)
        else:
            _log("no input mesh; deriving proxy collider from splat positions")
            from pipeline import train_3dgs_and_mesh as tm
            verts, faces = tm.mesh_heightfield(
                [s.pos for s in pruned],
                bounds=(bounds_min[0], bounds_min[1], bounds_min[2],
                        bounds_max[0], bounds_max[1], bounds_max[2]),
            )
        obj_path = os.path.join(out_dir, obj_out_name)
        ply_io.write_obj(obj_path, verts, faces, "proxy collider for %s" % scene_id)
        _log("wrote %s (%d verts / %d faces)" % (obj_path, len(verts), len(faces)))
    if camera_pos is None or camera_euler is None:
        auto_pos, auto_euler = auto_camera_pose(bounds_min, bounds_max)
        camera_pos = auto_pos if camera_pos is None else camera_pos
        camera_euler = auto_euler if camera_euler is None else camera_euler
    if beacons is None:
        beacons = auto_beacons(bounds_min, bounds_max)
    manifest = build_scene_manifest(
        scene_id, display_name, len(pruned), sh_degree,
        bounds_min, bounds_max, camera_pos, camera_euler, beacons,
        light_dir_euler, ply_file=ply_out_name,
        collider_obj_file=obj_out_name if obj_path else "",
        extra=manifest_extra,
    )
    manifest_path = os.path.join(out_dir, "scene_manifest.json")
    write_scene_manifest(manifest_path, manifest)
    _log("wrote %s" % manifest_path)
    return manifest


def build_parser():
    ap = argparse.ArgumentParser(description="Convert COLMAP 3DGS output to Unity Y-up scene")
    ap.add_argument("--input-splat", required=True, help="trained point_cloud.ply (COLMAP RDF)")
    ap.add_argument("--input-mesh", default=None, help="optional proxy mesh OBJ (COLMAP RDF)")
    ap.add_argument("--out-dir", required=True, help="Unity StreamingAssets scene folder")
    ap.add_argument("--scene-id", required=True)
    ap.add_argument("--display-name", required=True)
    ap.add_argument("--max-splats", type=int, default=DEFAULT_MAX_SPLATS)
    ap.add_argument("--min-opacity", type=float, default=DEFAULT_MIN_OPACITY)
    ap.add_argument("--max-scale", type=float, default=DEFAULT_MAX_SCALE)
    ap.add_argument("--ransac-dist", type=float, default=DEFAULT_PLANE_INLIER_DIST)
    ap.add_argument("--ransac-iters", type=int, default=DEFAULT_RANSAC_ITERS)
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    ap.add_argument("--light-dir-euler", type=float, nargs=3, default=(50.0, -30.0, 0.0),
                    metavar=("X", "Y", "Z"))
    ap.add_argument("--fmt", choices=("binary_little_endian", "ascii", "binary_big_endian"),
                    default="binary_little_endian")
    ap.add_argument("--no-proxy", action="store_true", help="skip proxy_collider.obj writing")
    return ap


def main(argv=None):
    args = build_parser().parse_args(argv)
    manifest = process_scene(
        args.input_splat, args.input_mesh, args.out_dir,
        args.scene_id, args.display_name,
        max_splats=args.max_splats, min_opacity=args.min_opacity,
        max_scale=args.max_scale, ransac_dist=args.ransac_dist,
        ransac_iters=args.ransac_iters, seed=args.seed,
        light_dir_euler=tuple(args.light_dir_euler),
        write_proxy=not args.no_proxy, fmt=args.fmt,
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
