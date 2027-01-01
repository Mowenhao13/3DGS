#!/usr/bin/env python3
"""Offline four-view PSNR check for the six packaged scene variants.

Requires Python 3, NumPy, Pillow, a C++17 compiler, the adjacent raster.cpp,
and the package's pruning/prune.py, poses.json, and scenes.json.
"""

from __future__ import annotations

import argparse
import csv
import ctypes
import hashlib
import importlib.util
import json
import math
import platform
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

SCENES = {
    "sysu_courtyard_bench": ("sysu_courtyard_bench", [29, 118]),
    "sysu_indoor_desk": ("sysu_indoor_desk", [13, 52]),
}
def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def load_pruning(pruning_dir: Path):
    path = pruning_dir / "prune.py"
    spec = importlib.util.spec_from_file_location("cg18_prune", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot import pruning module: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def build_raster(source: Path, build_dir: Path) -> Path:
    system = platform.system()
    build_dir.mkdir(parents=True, exist_ok=True)
    if system == "Windows":
        library = build_dir / "raster.dll"
        command = ["cl", "/nologo", "/O2", "/EHsc", "/std:c++17", "/LD",
                   str(source), f"/Fe:{library}"]
    elif system == "Darwin":
        library = build_dir / "libraster.dylib"
        command = ["clang++", "-std=c++17", "-O3", "-fPIC", "-dynamiclib",
                   str(source), "-o", str(library)]
    else:
        library = build_dir / "libraster.so"
        command = ["c++", "-std=c++17", "-O3", "-fPIC", "-shared",
                   str(source), "-o", str(library)]
    subprocess.run(command, cwd=build_dir, check=True)
    if not library.is_file():
        raise RuntimeError(f"Compiler did not produce {library.name}")
    return library


def bind_renderer(library_path: Path):
    library = ctypes.CDLL(str(library_path.resolve()))
    render = library.render
    f32 = np.ctypeslib.ndpointer(dtype=np.float32, flags="C_CONTIGUOUS")
    render.argtypes = [f32, ctypes.c_int, f32, f32, ctypes.c_int, ctypes.c_int,
                       ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_float,
                       f32, ctypes.c_float]
    render.restype = ctypes.c_int
    return render


def render_points(render, points: np.ndarray, camera, direction_sign: float) -> np.ndarray:
    rotation, center, width, height, fx, fy, cx, cy = camera
    out = np.zeros((height, width, 4), dtype=np.float32)
    projected = render(
        np.ascontiguousarray(points, dtype=np.float32), len(points),
        np.ascontiguousarray(rotation, dtype=np.float32),
        np.ascontiguousarray(center, dtype=np.float32), width, height,
        fx, fy, cx, cy, out, direction_sign,
    )
    return np.clip(out[:, :, :3], 0.0, 1.0), projected


def unity_camera(prune, scene: str, camera):
    """Transform capture camera into the same Unity frame as aligned PLYs."""
    sim = np.asarray(prune.CONFIG[scene]["similarity_affine"], dtype=np.float64)
    scale = float(np.linalg.norm(sim[0]))
    rotation, center, *intrinsics = camera
    return (rotation @ sim[:3] / scale,
            center @ sim[:3] + sim[3], *intrinsics)


def reference_image(path: Path, camera) -> np.ndarray:
    _, _, width, height, *_ = camera
    with Image.open(path) as image:
        image = image.convert("RGB").resize((width, height), Image.Resampling.LANCZOS)
        result = np.asarray(image, dtype=np.float32) / 255.0
    if result.shape != (height, width, 3):
        raise ValueError(f"Unexpected reference shape: {path}: {result.shape}")
    return result


def psnr(reference: np.ndarray, prediction: np.ndarray) -> float:
    mse = float(np.mean((reference - prediction) ** 2, dtype=np.float64))
    return float(-10.0 * math.log10(max(1e-10, mse)))


def variant_scene_id(label: str, scene: str) -> str:
    place = "courtyard" if "courtyard" in scene else "desk"
    if label == "original":
        return f"original_{place}"
    if label == "equal_count":
        return scene
    return f"hq_{place}"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True,
                        help="Root of the unpacked supplement package")
    parser.add_argument("--pruning-dir", type=Path, required=True,
                        help="Directory containing prune.py, poses.json, and scenes.json")
    parser.add_argument("--out", type=Path,
                        help="CSV output path (default: <root>/verification/four_view_psnr.csv)")
    parser.add_argument("--scene", choices=SCENES, action="append",
                        help="Limit to one source scene; may be repeated")
    parser.add_argument("--library", type=Path,
                        help="Use a prebuilt raster library instead of compiling raster.cpp")
    args = parser.parse_args()
    root = args.root.resolve()
    pruning_dir = args.pruning_dir.resolve()
    prune = load_pruning(pruning_dir)
    selected_scenes = args.scene or list(SCENES)
    scenes_root = root / "release/Windows_DX12/CG_3DGS_Unity_Data/StreamingAssets/Scenes"
    raw_root = root / "data/raw"
    refs_root = root / "data/references"
    out_path = (args.out or root / "verification/four_view_psnr.csv").resolve()

    raster_source = Path(__file__).with_name("raster.cpp")
    if args.library:
        library_path = args.library.resolve()
    else:
        with tempfile.TemporaryDirectory(prefix="cg18-raster-", ignore_cleanup_errors=True) as temp:
            library_path = build_raster(raster_source, Path(temp))
            # Keep the temp directory alive through all render calls below.
            return run_all(root, scenes_root, raw_root, refs_root, out_path, pruning_dir,
                           prune, selected_scenes, bind_renderer(library_path))
    return run_all(root, scenes_root, raw_root, refs_root, out_path, pruning_dir,
                   prune, selected_scenes, bind_renderer(library_path))


def run_all(root, scenes_root, raw_root, refs_root, out_path, pruning_dir,
            prune, selected_scenes, render) -> int:
    rows = []
    for scene in selected_scenes:
        _, frames = SCENES[scene]
        raw_path = raw_root / scene / "point_cloud.ply"
        raw = prune.load_ply(raw_path)
        if len(raw) != prune.CONFIG[scene]["raw_count"]:
            raise ValueError(f"Unexpected raw vertex count for {scene}: {len(raw)}")
        full = prune.align_for_unity(scene, raw)
        source_hash = sha256(raw_path)
        variants = {"full": (full, "aligned raw training PLY", source_hash)}
        for label in ("original", "equal_count", "high_quality"):
            scene_id = variant_scene_id(label, scene)
            ply_path = scenes_root / scene_id / "point_cloud.ply"
            points = prune.load_ply(ply_path)
            variants[label] = (points, scene_id, sha256(ply_path))
        expected_equal = prune.CONFIG[scene]["equal_count"]
        expected_high = prune.CONFIG[scene]["high_count"]
        counts = {label: len(data) for label, (data, _, _) in variants.items()}
        if counts["equal_count"] != expected_equal:
            raise ValueError(f"{scene}: equal PLY has {counts['equal_count']} points, expected {expected_equal}")
        if counts["high_quality"] != expected_high:
            raise ValueError(f"{scene}: HQ PLY has {counts['high_quality']} points, expected {expected_high}")
        original_count = prune.CONFIG[scene]["equal_count"]
        if counts["original"] != original_count:
            raise ValueError(f"{scene}: original PLY has {counts['original']} points, expected {original_count}")

        for frame in frames:
            camera = prune.capture_camera(scene, frame)
            camera_unity = unity_camera(prune, scene, camera)
            ref_path = refs_root / scene / f"frame_{frame:06d}.jpg"
            ref = reference_image(ref_path, camera)
            row = {
                "scene": scene,
                "frame": frame,
                "width": camera[2],
                "height": camera[3],
                "reference_sha256": sha256(ref_path),
                "raw_sha256": source_hash,
            }
            for label in ("original", "equal_count", "high_quality", "full"):
                points, source, model_hash = variants[label]
                predicted, projected = render_points(render, points, camera_unity, -1.0)
                row[f"{label}_points"] = len(points)
                row[f"{label}_psnr_db"] = round(psnr(ref, predicted), 5)
                row[f"{label}_projected"] = projected
                row[f"{label}_source"] = source
                row[f"{label}_sha256"] = model_hash
            rows.append(row)
            print(f"{scene} frame {frame}: " + ", ".join(
                f"{label}={row[label + '_psnr_db']:.5f} dB"
                for label in ("original", "equal_count", "high_quality", "full")), flush=True)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0]) if rows else []
    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} frame rows to {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
