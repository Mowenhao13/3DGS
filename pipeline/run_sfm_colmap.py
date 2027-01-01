"""Headless structure-from-motion runner (COLMAP / GLOMAP) for 3DGS.

Pipeline stages (fully automatic, no GUI):
    feature extraction -> matching -> sparse reconstruction
    -> image undistortion (COLMAP) -> dense stereo (optional) -> fused cloud

Every launched subprocess gets a strict GPU whitelist check via
:mod:`pipeline.gpu_guard`: GPUs 0 and 5 are rejected with ``RuntimeError``
before any process is spawned, and the freest GPU among {1, 2, 3, 4, 6} is
auto-picked when ``--gpu auto`` is used.

Usage
-----
    python3 -m pipeline.run_sfm_colmap --images frames/ --workspace sfm/courtyard
    python3 -m pipeline.run_sfm_colmap --images frames/ --workspace sfm/courtyard --tool glomap
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from typing import Dict, List, Optional

from pipeline import gpu_guard

COLMAP = os.environ.get("COLMAP_BIN", "colmap")
GLOMAP = os.environ.get("GLOMAP_BIN", "glomap")

SUPPORTED_TOOLS = ("colmap", "glomap")


def _log(msg):
    print("[run_sfm_colmap] %s" % msg, flush=True)


def _run(cmd, env=None, cwd=None, timeout=None, check=True):
    printable = " ".join(str(c) for c in cmd)
    _log("exec: %s" % printable)
    proc = subprocess.run(
        [str(c) for c in cmd], env=env, cwd=cwd, timeout=timeout,
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
    )
    if proc.stdout:
        tail = "\n".join(proc.stdout.strip().splitlines()[-12:])
        _log("output tail:\n%s" % tail)
    if check and proc.returncode != 0:
        raise RuntimeError("Command failed (%d): %s" % (proc.returncode, printable))
    return proc


def _require_bin(name, override=None):
    path = override or shutil.which(name)
    if not path:
        raise RuntimeError("%s not found on PATH; install it or set %s_BIN" % (name, name.upper()))
    return path


def resolve_gpu(gpu_arg) -> int:
    """Resolve --gpu value: 'auto' picks the freest allowed GPU, else validate."""
    if isinstance(gpu_arg, str) and gpu_arg.lower() in ("auto", ""):
        return gpu_guard.pick_frees_gpu()
    if isinstance(gpu_arg, str) and "," in gpu_arg:
        return gpu_guard.validate_gpus(gpu_arg)[0]
    try:
        gid = int(gpu_arg)
    except (TypeError, ValueError):
        raise RuntimeError("Invalid --gpu value: %r" % (gpu_arg,))
    return gpu_guard.validate_gpus([gid])[0]


def build_env(gpu_id: int) -> Dict[str, str]:
    return gpu_guard.apply_gpu_visibility([gpu_id])


def _list_images(image_dir):
    exts = (".jpg", ".jpeg", ".png", ".ppm", ".tif", ".tiff", ".bmp", ".webp")
    return sorted(
        f for f in os.listdir(image_dir)
        if f.lower().endswith(exts) and os.path.isfile(os.path.join(image_dir, f))
    )


def _write_ini(path, settings):
    with open(path, "w", encoding="utf-8") as fh:
        for k, v in settings.items():
            fh.write("%s=%s\n" % (k, v))


def _colmap_project_ini(path, camera_model, matcher, gpu_index):
    settings = dict([
        ("Scenario", "3DGS"),
        ("ImageReader_single_camera", "1"),
        ("ImageReader_camera_model", camera_model),
        ("ImageReader_camera_params", ""),
        ("SiftExtraction_use_gpu", "1"),
        ("SiftExtraction_gpu_index", str(gpu_index)),
        ("SiftExtraction_max_image_size", "3200"),
        ("SiftExtraction_max_num_features", "16384"),
        ("SiftMatching_use_gpu", "1"),
        ("SiftMatching_gpu_index", str(gpu_index)),
        ("TwoViewGeometry_min_num_inliers", "15"),
        ("Mapper_min_num_matches", "10"),
        ("Mapper_tri_min_angle", "1.0"),
        ("Mapper_filter_max_reproj_error", "2.0"),
    ])
    matcher_types = dict([
        ("sequential", "sequential"),
        ("spatial", "spatial"),
        ("vocab_tree", "vocab_tree"),
        ("exhaustive", "exhaustive"),
    ])
    if matcher in matcher_types:
        settings["FeatureMatching_type"] = matcher_types[matcher]
    _write_ini(path, settings)


def run_colmap_sparse(workspace, image_dir, gpu_id, camera_model="SIMPLE_RADIAL", matcher="exhaustive"):
    """Run COLMAP feature extraction, matching and sparse mapping."""
    colmap = _require_bin("colmap", COLMAP)
    env = build_env(gpu_id)
    db_path = os.path.join(workspace, "database.db")
    sparse_dir = os.path.join(workspace, "sparse")
    ini_path = os.path.join(workspace, "colmap_project.ini")
    os.makedirs(sparse_dir, exist_ok=True)
    _colmap_project_ini(ini_path, camera_model, matcher, gpu_index=0)
    _run([colmap, "feature_extractor", "--database_path", db_path,
          "--image_path", image_dir, "--project_path", ini_path], env=env)
    _run([colmap, "exhaustive_matcher" if matcher == "exhaustive" else matcher + "_matcher",
          "--database_path", db_path, "--project_path", ini_path], env=env)
    _run([colmap, "mapper", "--database_path", db_path, "--image_path", image_dir,
          "--output_path", sparse_dir], env=env)
    models = sorted(
        d for d in os.listdir(sparse_dir)
        if os.path.isdir(os.path.join(sparse_dir, d))
    )
    if not models:
        raise RuntimeError("COLMAP mapper produced no sparse model")
    best = None
    best_count = -1
    for m in models:
        cam_bin = os.path.join(sparse_dir, m, "cameras.bin")
        n = 0
        if os.path.isfile(cam_bin):
            n = os.path.getsize(cam_bin)
        if n > best_count:
            best_count = n
            best = m
    return os.path.join(sparse_dir, best)


def _read_colmap_model_stats(model_dir):
    stats = dict(registrations=0, points3D=0)
    images_txt = os.path.join(model_dir, "images.txt")
    points3d_txt = os.path.join(model_dir, "points3D.txt")
    if os.path.isfile(images_txt):
        with open(images_txt, "r", encoding="utf-8", errors="replace") as fh:
            stats["registrations"] = sum(1 for line in fh if not line.startswith("#") and line.strip())
            stats["registrations"] = stats["registrations"] // 2
    if os.path.isfile(points3d_txt):
        with open(points3d_txt, "r", encoding="utf-8", errors="replace") as fh:
            stats["points3D"] = sum(1 for line in fh if not line.startswith("#") and line.strip())
    return stats


def run_colmap_undistort(workspace, image_dir, sparse_model):
    """Undistort images into PINHOLE cameras for gsplat training."""
    colmap = _require_bin("colmap", COLMAP)
    dense_dir = os.path.join(workspace, "dense")
    os.makedirs(dense_dir, exist_ok=True)
    _run([colmap, "image_undistorter", "--image_path", image_dir,
          "--input_path", sparse_model, "--output_path", dense_dir,
          "--output_type", "COLMAP", "--max_image_size", "3200"])
    return dense_dir


def run_glomap(workspace, image_dir, gpu_id, camera_model="SIMPLE_RADIAL"):
    """Run GLOMAP global SfM (feature extraction + mapping in two calls)."""
    colmap = _require_bin("colmap", COLMAP)
    glomap = _require_bin("glomap", GLOMAP)
    env = build_env(gpu_id)
    db_path = os.path.join(workspace, "database.db")
    sparse_dir = os.path.join(workspace, "sparse_glomap")
    os.makedirs(sparse_dir, exist_ok=True)
    ini_path = os.path.join(workspace, "glomap_project.ini")
    _colmap_project_ini(ini_path, camera_model, "exhaustive", gpu_index=0)
    _run([colmap, "feature_extractor", "--database_path", db_path,
          "--image_path", image_dir, "--project_path", ini_path], env=env)
    _run([colmap, "exhaustive_matcher", "--database_path", db_path,
          "--project_path", ini_path], env=env)
    _run([glomap, "mapper", "--database_path", db_path, "--image_path", image_dir,
          "--output_path", sparse_dir], env=env)
    return sparse_dir


def export_sparse_to_json(sparse_model, out_json, image_dir=None):
    """Convert a COLMAP text model to cameras.bin/images.bin style JSON summary."""
    images_txt = os.path.join(sparse_model, "images.txt")
    cameras_txt = os.path.join(sparse_model, "cameras.txt")
    summary = dict([
        ("sparse_model", os.path.abspath(sparse_model)),
        ("image_dir", os.path.abspath(image_dir) if image_dir else None),
        ("cameras", []),
        ("images", []),
    ])
    if os.path.isfile(cameras_txt):
        with open(cameras_txt, "r", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                if line.startswith("#") or not line.strip():
                    continue
                parts = line.split()
                summary["cameras"].append(dict([
                    ("camera_id", int(parts[0])),
                    ("model", parts[1]),
                    ("width", int(parts[2])),
                    ("height", int(parts[3])),
                    ("params", [float(p) for p in parts[4:]]),
                ]))
    if os.path.isfile(images_txt):
        with open(images_txt, "r", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                if line.startswith("#") or not line.strip():
                    continue
                parts = line.split()
                if len(parts) < 10:
                    continue
                summary["images"].append(dict([
                    ("image_id", int(parts[0])),
                    ("qvec", [float(p) for p in parts[1:5]]),
                    ("tvec", [float(p) for p in parts[5:8]]),
                    ("camera_id", int(parts[8])),
                    ("name", parts[9]),
                ]))
    os.makedirs(os.path.dirname(os.path.abspath(out_json)), exist_ok=True)
    with open(out_json, "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
    return summary


def run_dense_stereo(workspace, gpu_id, sparse_model):
    """Optional COLMAP patch-match dense stereo (needed for TSDF mesh)."""
    colmap = _require_bin("colmap", COLMAP)
    env = build_env(gpu_id)
    dense_dir = os.path.join(workspace, "dense")
    if not os.path.isdir(os.path.join(dense_dir, "images")):
        raise RuntimeError("Dense workspace missing; run image_undistorter first")
    _run([colmap, "patch_match_stereo", "--workspace_path", dense_dir,
          "--workspace_format", "COLMAP", "--PatchMatchStereo_gpu_index", "0",
          "--PatchMatchStereo_geom_consistency", "true"], env=env)
    _run([colmap, "stereo_fusion", "--workspace_path", dense_dir,
          "--workspace_format", "COLMAP", "--input_type", "geometric",
          "--output_path", os.path.join(workspace, "dense_fused.ply")])
    return os.path.join(workspace, "dense_fused.ply")


def build_parser():
    ap = argparse.ArgumentParser(description="Headless COLMAP / GLOMAP SfM for 3DGS")
    ap.add_argument("--images", required=True, help="directory with sharp input frames")
    ap.add_argument("--workspace", required=True, help="SfM workspace directory")
    ap.add_argument("--tool", choices=SUPPORTED_TOOLS, default="colmap", help="SfM backend")
    ap.add_argument("--gpu", default="auto", help="GPU id, comma list, or 'auto' (default, freest allowed GPU)")
    ap.add_argument("--camera-model", default="SIMPLE_RADIAL", help="COLMAP camera model")
    ap.add_argument("--matcher", default="exhaustive",
                    choices=("exhaustive", "sequential", "spatial", "vocab_tree"),
                    help="COLMAP feature matching strategy")
    ap.add_argument("--dense", action="store_true", help="also run patch-match dense stereo")
    ap.add_argument("--undistort", action="store_true", help="undistort images into PINHOLE workspace")
    ap.add_argument("--dry-run", action="store_true", help="validate GPU and plan without executing tools")
    return ap


def main(argv=None):
    args = build_parser().parse_args(argv)
    if not os.path.isdir(args.images):
        raise FileNotFoundError(args.images)
    gpu_id = resolve_gpu(args.gpu)
    _log("using GPU %d (whitelist %s)" % (gpu_id, sorted(gpu_guard.ALLOWED_GPUS)))
    images = _list_images(args.images)
    _log("found %d images in %s" % (len(images), args.images))
    if not images:
        raise RuntimeError("No images found in %s" % args.images)
    os.makedirs(args.workspace, exist_ok=True)
    if args.dry_run:
        _log("dry-run: would run %s with GPU %d" % (args.tool, gpu_id))
        return 0
    if args.tool == "colmap":
        sparse = run_colmap_sparse(args.workspace, args.images, gpu_id, args.camera_model, args.matcher)
    else:
        sparse = run_glomap(args.workspace, args.images, gpu_id, args.camera_model)
    stats = _read_colmap_model_stats(sparse)
    _log("sparse model: %s -> %d images, %d points3D" % (sparse, stats["registrations"], stats["points3D"]))
    export_sparse_to_json(sparse, os.path.join(args.workspace, "sparse_summary.json"), args.images)
    if args.tool == "colmap" and (args.undistort or args.dense):
        run_colmap_undistort(args.workspace, args.images, sparse)
    if args.dense:
        fused = run_dense_stereo(args.workspace, gpu_id, sparse)
        _log("dense fused cloud: %s" % fused)
    return 0


if __name__ == "__main__":
    sys.exit(main())
