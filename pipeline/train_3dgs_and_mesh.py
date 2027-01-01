"""Headless 3DGS training + proxy collider mesh extraction.

Training backends
-----------------
``gsplat``       simple_trainer.py (CUDA rasterizer, fastest, default)
``nerfstudio``   ``ns-train splatfacto`` (also accepts splatfacto-big)
``2dgs``         surfel rasterizer (better geometry, set --method 2dgs)

Surface extraction backends
---------------------------
``tsdf``               depth-fused TSDF via pipeline/extract_collider_tsdf.py (open3d + gsplat)
``poisson``            screened Poisson reconstruction of the point cloud (open3d)
``voxel``              3D occupancy voxel meshing with greedy merging (pure-Python, keeps overhangs hollow)
``refined_heightfield``robust percentile heightfield with greedy merging and side culling
``heightfield``        legacy voxel heightfield meshing (backward-compatible fallback)

All subprocesses are launched with ``CUDA_VISIBLE_DEVICES`` pinned to a
whitelisted GPU (never 0 or 5).  The freest GPU among {1, 2, 3, 4, 6} is
auto-picked when ``--gpu auto`` (default).

Usage
-----
    python3 -m pipeline.train_3dgs_and_mesh --data sfm/courtyard/dense \
        --output runs/courtyard --gpu auto --max-iters 30000
    python3 -m pipeline.train_3dgs_and_mesh --data ... --output ... --mesh heightfield
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import subprocess
import sys
from typing import Dict, List, Optional, Sequence, Tuple

from pipeline import gpu_guard

GSPLAT_TRAINER = os.environ.get("GSPLAT_TRAINER", "")  # path to gsplat examples/simple_trainer.py
NERFSTUDIO_CMD = os.environ.get("NERFSTUDIO_BIN", "ns-train")
OPEN3D_IMPORT_OK = None


def _log(msg):
    print("[train_3dgs_and_mesh] %s" % msg, flush=True)


def _run(cmd, env=None, cwd=None, check=True, timeout=None):
    printable = " ".join(str(c) for c in cmd)
    _log("exec: %s" % printable)
    proc = subprocess.run(
        [str(c) for c in cmd], env=env, cwd=cwd, timeout=timeout,
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
    )
    if proc.stdout:
        tail = "\n".join(proc.stdout.strip().splitlines()[-15:])
        _log("output tail:\n%s" % tail)
    if check and proc.returncode != 0:
        raise RuntimeError("Command failed (%d): %s" % (proc.returncode, printable))
    return proc


def resolve_gpu(gpu_arg) -> int:
    """Same semantics as run_sfm_colmap.resolve_gpu."""
    if isinstance(gpu_arg, str) and gpu_arg.lower() in ("auto", ""):
        return gpu_guard.pick_frees_gpu()
    if isinstance(gpu_arg, str) and "," in gpu_arg:
        return gpu_guard.validate_gpus(gpu_arg)[0]
    try:
        gid = int(gpu_arg)
    except (TypeError, ValueError):
        raise RuntimeError("Invalid --gpu value: %r" % (gpu_arg,))
    return gpu_guard.validate_gpus([gid])[0]


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------


def _find_gsplat_trainer():
    if GSPLAT_TRAINER and os.path.isfile(GSPLAT_TRAINER):
        return GSPLAT_TRAINER
    candidates = [
        os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                     "gsplat", "examples", "simple_trainer.py"),
        "/srv/cg-3dgs-work/gsplat/examples/simple_trainer.py",
    ]
    for c in candidates:
        if os.path.isfile(c):
            return c
    return shutil.which("simple_trainer.py")


def train_gsplat(data_dir, output_dir, gpu_id, max_iters=30000, sh_degree=3, method="3dgs",
                 extra_args=None):
    """Train with gsplat simple_trainer.py (COLMAP data format)."""
    trainer = _find_gsplat_trainer()
    if not trainer:
        raise RuntimeError(
            "gsplat simple_trainer.py not found; set GSPLAT_TRAINER or install gsplat "
            "under /srv/cg-3dgs-work/gsplat"
        )
    env = gpu_guard.apply_gpu_visibility([gpu_id])
    os.makedirs(output_dir, exist_ok=True)
    cmd = [
        sys.executable, trainer,
        "--data_dir", data_dir,
        "--data_factor", "1",
        "--results_dir", output_dir,
        "--max_iters", str(max_iters),
        "--sh_degree", str(sh_degree),
        "--save_ply", "True",
    ]
    if method == "2dgs":
        cmd += ["--builder", "2dgs"]
    if extra_args:
        cmd += list(extra_args)
    _run(cmd, env=env)
    ply = _latest_ply(output_dir)
    return ply


def _latest_ply(output_dir):
    found = []
    for root, _dirs, files in os.walk(output_dir):
        for f in files:
            if f.endswith(".ply") and "point_cloud" in f:
                found.append(os.path.join(root, f))
    if not found:
        for root, _dirs, files in os.walk(output_dir):
            for f in files:
                if f.endswith(".ply"):
                    found.append(os.path.join(root, f))
    if not found:
        raise RuntimeError("Training finished but no PLY was written under %s" % output_dir)
    found.sort(key=lambda p: os.path.getmtime(p))
    return found[-1]


def train_nerfstudio(data_dir, output_dir, gpu_id, max_iters=30000, method="splatfacto"):
    """Train with nerfstudio (splatfacto / splatfacto-big)."""
    env = gpu_guard.apply_gpu_visibility([gpu_id])
    os.makedirs(output_dir, exist_ok=True)
    cmd = [
        NERFSTUDIO_CMD, "train",
        method,
        "--data", data_dir,
        "--output-dir", output_dir,
        "--max-num-iterations", str(max_iters),
        "--pipeline.datamanager.dataparser.data", data_dir,
        "--vis", "viewer+tensorboard",
    ]
    _run(cmd, env=env)
    return _latest_ply(output_dir)


def train(data_dir, output_dir, gpu_id, backend="gsplat", max_iters=30000,
          sh_degree=3, method=None, extra_args=None):
    """Dispatch to the configured training backend."""
    if backend == "gsplat":
        return train_gsplat(
            data_dir, output_dir, gpu_id, max_iters, sh_degree,
            method or "3dgs", extra_args,
        )
    if backend == "nerfstudio":
        return train_nerfstudio(
            data_dir, output_dir, gpu_id, max_iters,
            method or "splatfacto",
        )
    raise RuntimeError("Unknown training backend: %s" % backend)


# ---------------------------------------------------------------------------
# Proxy collider surface extraction
# ---------------------------------------------------------------------------


def _load_open3d():
    global OPEN3D_IMPORT_OK
    if OPEN3D_IMPORT_OK is not None:
        return OPEN3D_IMPORT_OK or None
    try:
        import open3d as o3d  # noqa: F401
        OPEN3D_IMPORT_OK = True
        return o3d
    except Exception:
        OPEN3D_IMPORT_OK = False
        return None


def read_vertices_ply(path):
    """Read only x, y, z from any PLY via pipeline.ply_io (numpy optional)."""
    from pipeline import ply_io
    data = ply_io.read_ply(path)
    el = data.vertex()
    if not el.has_property("x"):
        raise ValueError("PLY has no x property: %s" % path)
    xs = el.get_column("x")
    ys = el.get_column("y")
    zs = el.get_column("z")
    verts = [(xs.get(i)[0], ys.get(i)[0], zs.get(i)[0]) for i in range(el.count)]
    return verts


def read_vertices_and_opacities_ply(path):
    """Read x, y, z and linear opacities (sigmoid applied) from a 3DGS PLY."""
    from pipeline import ply_io
    data = ply_io.read_ply(path)
    el = data.vertex()
    if not el.has_property("x"):
        raise ValueError("PLY has no x property: %s" % path)
    xs = el.get_column("x")
    ys = el.get_column("y")
    zs = el.get_column("z")
    verts = [(xs.get(i)[0], ys.get(i)[0], zs.get(i)[0]) for i in range(el.count)]
    opacities = None
    if el.has_property("opacity"):
        ops = el.get_column("opacity")
        opacities = []
        for i in range(el.count):
            logit = max(-40.0, min(40.0, float(ops.get(i)[0])))
            opacities.append(1.0 / (1.0 + math.exp(-logit)))
    return verts, opacities


def compute_normal_search_radius(verts, fraction=0.025, min_radius=0.04, max_radius=0.50):
    """Compute a safe positive KD-tree radius from the bounding-box diagonal."""
    if not verts:
        return min_radius
    xs = [v[0] for v in verts]
    ys = [v[1] for v in verts]
    zs = [v[2] for v in verts]
    diag = math.sqrt((max(xs) - min(xs)) ** 2 + (max(ys) - min(ys)) ** 2 + (max(zs) - min(zs)) ** 2)
    return max(min_radius, min(max_radius, diag * fraction))


def write_proxy_obj(path, verts, faces, comment="proxy collider mesh"):
    from pipeline import ply_io
    ply_io.write_obj(path, verts, faces, comment)
    return path


def mesh_heightfield(verts, voxel=0.25, floor_percentile=10.0, height_threshold=0.35,
                     bounds=None):
    """Voxel heightfield meshing: floor + tops of tall obstacles.

    Deterministic, dependency-free surface extraction.  The floor is the
    ``floor_percentile`` percentile of each column's lowest points; cells whose
    column height span exceeds ``height_threshold`` become raised boxes.

    Returns (verts, faces) with outward-facing triangles.
    """
    if not verts:
        raise ValueError("mesh_heightfield requires vertices")
    if bounds is None:
        xs = [v[0] for v in verts]
        ys = [v[1] for v in verts]
        zs = [v[2] for v in verts]
        bounds = (min(xs), min(ys), min(zs), max(xs), max(ys), max(zs))
    x0, y0, z0, x1, y1, z1 = bounds
    nx = max(1, int(math.ceil((x1 - x0) / voxel)))
    nz = max(1, int(math.ceil((z1 - z0) / voxel)))
    cols = dict()
    for x, y, z in verts:
        ix = min(nx - 1, max(0, int((x - x0) / voxel)))
        iz = min(nz - 1, max(0, int((z - z0) / voxel)))
        cols.setdefault((ix, iz), []).append(y)
    raised = dict()
    for key, ys in cols.items():
        ys_sorted = sorted(ys)
        floor_y = ys_sorted[min(len(ys_sorted) - 1, int(len(ys_sorted) * floor_percentile / 100.0))]
        top_y = ys_sorted[-1]
        if top_y - floor_y > height_threshold:
            raised[key] = (floor_y, top_y)
    verts_out = []
    faces = []
    floor_y = min(v[1] for v in verts)
    for (ix, iz), (base_y, top_y) in sorted(raised.items()):
        ax = x0 + ix * voxel
        az = z0 + iz * voxel
        bx = ax + voxel
        bz = az + voxel
        base = len(verts_out)
        # 8 corners: bottom 0..3, top 4..7
        verts_out += [
            (ax, base_y, az), (bx, base_y, az), (bx, base_y, bz), (ax, base_y, bz),
            (ax, top_y, az), (bx, top_y, az), (bx, top_y, bz), (ax, top_y, bz),
        ]
        faces += [
            (base + 0, base + 2, base + 1), (base + 0, base + 3, base + 2),  # bottom
            (base + 4, base + 5, base + 6), (base + 4, base + 6, base + 7),  # top
            (base + 0, base + 1, base + 5), (base + 0, base + 5, base + 4),  # front
            (base + 1, base + 2, base + 6), (base + 1, base + 6, base + 5),  # right
            (base + 2, base + 3, base + 7), (base + 2, base + 7, base + 6),  # back
            (base + 3, base + 0, base + 4), (base + 3, base + 4, base + 7),  # left
        ]
    # Continuous floor plane slightly below the lowest splat.
    fy = floor_y - 0.02
    base = len(verts_out)
    verts_out += [(x0, fy, z0), (x1, fy, z0), (x1, fy, z1), (x0, fy, z1)]
    faces += [(base + 0, base + 2, base + 1), (base + 0, base + 3, base + 2)]
    return verts_out, faces


def mesh_refined_heightfield(verts, voxel=0.15, floor_percentile=10.0, top_percentile=95.0,
                             height_threshold=0.20, min_points_per_cell=1, bounds=None,
                             opacities=None, min_opacity=0.25):
    """Refined 2.5D heightfield with greedy rectangle merging and side culling."""
    from pipeline import collider_builder
    return collider_builder.build_refined_heightfield(
        verts,
        voxel=voxel,
        floor_percentile=floor_percentile,
        top_percentile=top_percentile,
        height_threshold=height_threshold,
        min_points_per_cell=min_points_per_cell,
        bounds=bounds,
        opacities=opacities,
        min_opacity=min_opacity,
    )


def mesh_voxel_occupancy(verts, voxel=0.12, min_points_per_voxel=2, min_neighbors=1,
                         bounds=None, opacities=None, min_opacity=0.30, add_floor=True):
    """True 3D occupancy voxel mesher keeping overhangs (benches, desks) hollow."""
    from pipeline import collider_builder
    return collider_builder.build_voxel_occupancy_mesh(
        verts,
        voxel=voxel,
        min_points_per_voxel=min_points_per_voxel,
        min_neighbors=min_neighbors,
        bounds=bounds,
        opacities=opacities,
        min_opacity=min_opacity,
        add_floor=add_floor,
    )


def mesh_tsdf(verts, voxel_length=0.1, sdf_trunc=0.04, opacities=None):
    """Point-cloud fallback for TSDF requests.

    True TSDF fusion requires rendered multi-view depth frames and camera poses;
    run ``python3 -m pipeline.extract_collider_tsdf`` on a GPU host for full
    ScalableTSDFVolume fusion. Here we fall back cleanly to 3D voxel occupancy
    meshing (which avoids the invalid create_from_point_cloud_tsdf call and
    preserves overhangs such as benches and desks).
    """
    _log(
        "mesh_tsdf received points without depth frames; falling back to 3D voxel "
        "occupancy meshing (use pipeline.extract_collider_tsdf for GPU depth fusion)"
    )
    return mesh_voxel_occupancy(
        verts,
        voxel=max(0.05, float(voxel_length)),
        min_points_per_voxel=1,
        min_neighbors=0,
        opacities=opacities,
    )


def mesh_poisson(verts, depth=8, target_triangles=20000, opacities=None):
    """Screened Poisson reconstruction via open3d (falls back to 3D voxel mesh)."""
    o3d = _load_open3d()
    if o3d is None:
        _log("open3d unavailable; falling back to 3D voxel occupancy meshing")
        return mesh_voxel_occupancy(verts, min_points_per_voxel=1, min_neighbors=0, opacities=opacities)
    try:
        import numpy as np
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(np.asarray(verts, dtype=np.float64))
        radius = compute_normal_search_radius(verts)
        pcd.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=radius, max_nn=30))
        pcd.orient_normals_consistent_tangent_plane(30)
        mesh, densities = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(
            pcd, depth=depth, n_threads=1
        )
        # Drop low-density outer bubble triangles introduced by Poisson extrapolation.
        dens_arr = np.asarray(densities)
        if len(dens_arr) > 0:
            threshold = float(np.quantile(dens_arr, 0.08))
            mesh.remove_vertices_by_mask(dens_arr < threshold)
        mesh.remove_unreferenced_vertices()
        if target_triangles and len(mesh.triangles) > target_triangles:
            mesh = mesh.simplify_quadric_decimation(target_number_of_triangles=int(target_triangles))
        verts_out = [tuple(v) for v in mesh.vertices]
        faces = [tuple(int(i) for i in tri) for tri in mesh.triangles]
        if verts_out and faces:
            return verts_out, faces
    except Exception as exc:
        _log("Poisson failed (%s); falling back to 3D voxel occupancy meshing" % exc)
    return mesh_voxel_occupancy(verts, min_points_per_voxel=1, min_neighbors=0, opacities=opacities)


def extract_proxy_mesh(splat_ply, out_obj, method="voxel", voxel=0.25, bounds=None,
                       top_percentile=95.0, min_density=2, min_opacity=0.25,
                       shadow_catcher_obj=None):
    """Extract a proxy collision mesh (and optional flat shadow catcher) from a 3DGS PLY."""
    if not os.path.isfile(splat_ply):
        raise FileNotFoundError(splat_ply)
    verts, opacities = read_vertices_and_opacities_ply(splat_ply)
    if method == "tsdf":
        verts_out, faces = mesh_tsdf(verts, voxel_length=voxel, opacities=opacities)
    elif method == "poisson":
        verts_out, faces = mesh_poisson(verts, opacities=opacities)
    elif method == "voxel":
        verts_out, faces = mesh_voxel_occupancy(
            verts, voxel=voxel, min_points_per_voxel=min_density,
            bounds=bounds, opacities=opacities, min_opacity=min_opacity,
        )
    elif method == "refined_heightfield":
        verts_out, faces = mesh_refined_heightfield(
            verts, voxel=voxel, top_percentile=top_percentile,
            min_points_per_cell=min_density, bounds=bounds,
            opacities=opacities, min_opacity=min_opacity,
        )
    elif method == "heightfield":
        verts_out, faces = mesh_heightfield(verts, voxel=voxel, bounds=bounds)
    else:
        raise RuntimeError("Unknown mesh extraction method: %s" % method)
    write_proxy_obj(out_obj, verts_out, faces,
                    "proxy collider extracted with %s from %s" % (method, os.path.basename(splat_ply)))
    if shadow_catcher_obj:
        from pipeline import collider_builder
        sc_verts, sc_faces = collider_builder.build_floor_shadow_catcher(verts, bounds=bounds)
        write_proxy_obj(shadow_catcher_obj, sc_verts, sc_faces,
                        "shadow catcher floor for %s" % os.path.basename(splat_ply))
    return out_obj


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def build_parser():
    ap = argparse.ArgumentParser(description="Headless 3DGS training + proxy mesh extraction")
    ap.add_argument("--data", required=True, help="COLMAP dataset directory (with transforms/sparse)")
    ap.add_argument("--output", required=True, help="training output directory")
    ap.add_argument("--backend", choices=("gsplat", "nerfstudio"), default="gsplat")
    ap.add_argument("--method", default=None,
                    help="gsplat: 3dgs or 2dgs; nerfstudio: splatfacto or splatfacto-big")
    ap.add_argument("--gpu", default="auto", help="GPU id, comma list, or 'auto' (freest allowed GPU)")
    ap.add_argument("--max-iters", type=int, default=30000)
    ap.add_argument("--sh-degree", type=int, default=3, choices=(0, 1, 2, 3))
    ap.add_argument("--mesh",
                    choices=("heightfield", "refined_heightfield", "voxel", "tsdf", "poisson"),
                    default="voxel",
                    help="proxy collider surface extraction method")
    ap.add_argument("--mesh-voxel", type=float, default=0.25, help="voxel size in metres")
    ap.add_argument("--mesh-top-percentile", type=float, default=95.0,
                    help="top percentile for refined_heightfield (suppresses floater spikes)")
    ap.add_argument("--mesh-min-density", type=int, default=2,
                    help="minimum splats per voxel/cell before keeping geometry")
    ap.add_argument("--shadow-catcher", action="store_true",
                    help="also emit a separate flat shadow_catcher.obj floor mesh")
    ap.add_argument("--train-only", action="store_true", help="skip proxy mesh extraction")
    ap.add_argument("--mesh-only", action="store_true",
                    help="skip training; extract mesh from --ply instead")
    ap.add_argument("--ply", default=None, help="existing trained PLY (for --mesh-only)")
    ap.add_argument("--dry-run", action="store_true", help="validate GPU and plan only")
    return ap


def main(argv=None):
    args = build_parser().parse_args(argv)
    gpu_id = resolve_gpu(args.gpu)
    _log("using GPU %d (whitelist %s)" % (gpu_id, sorted(gpu_guard.ALLOWED_GPUS)))
    if args.dry_run:
        _log("dry-run: backend=%s mesh=%s gpu=%d" % (args.backend, args.mesh, gpu_id))
        return 0
    os.makedirs(args.output, exist_ok=True)
    ply_path = args.ply
    if not args.mesh_only:
        if not os.path.isdir(args.data):
            raise FileNotFoundError(args.data)
        ply_path = train(
            args.data, args.output, gpu_id,
            backend=args.backend, max_iters=args.max_iters,
            sh_degree=args.sh_degree, method=args.method,
        )
        _log("trained PLY: %s" % ply_path)
    if args.train_only:
        return 0
    if not ply_path:
        raise RuntimeError("--ply is required with --mesh-only")
    obj_path = os.path.join(args.output, "proxy_collider.obj")
    sc_path = os.path.join(args.output, "shadow_catcher.obj") if args.shadow_catcher else None
    extract_proxy_mesh(
        ply_path, obj_path, method=args.mesh, voxel=args.mesh_voxel,
        top_percentile=args.mesh_top_percentile, min_density=args.mesh_min_density,
        shadow_catcher_obj=sc_path,
    )
    _log("proxy collider: %s" % obj_path)
    summary = dict([
        ("splat_ply", os.path.abspath(ply_path)),
        ("proxy_collider_obj", os.path.abspath(obj_path)),
        ("mesh_method", args.mesh),
        ("gpu", gpu_id),
    ])
    with open(os.path.join(args.output, "train_summary.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
    return 0


if __name__ == "__main__":
    sys.exit(main())
