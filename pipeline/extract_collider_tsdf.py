"""GPU-ready TSDF depth-fusion + QEM decimation collider extractor.

Does NOT run training. Given an already-trained 3DGS PLY (COLMAP RDF, such as
``data/raw/<scene>/point_cloud.ply``) and the repository's real camera poses
(``pruning/poses.json``) and similarity transform (``pruning/scenes.json``):

  1. Enforces the GPU whitelist {1, 2, 3, 4, 6} before importing CUDA libraries.
  2. Renders expected depth + accumulated alpha maps via ``gsplat.rasterization``.
  3. Masks low-alpha background pixels and fuses valid depth frames into an
     Open3D ``ScalableTSDFVolume``.
  4. Extracts a triangle mesh via Marching Cubes, removes small disconnected
     floating components, and simplifies to ``--target-triangles`` with Quadric
     Error Metric decimation (``simplify_quadric_decimation``).
  5. Applies ``scenes.json``'s ``similarity_affine`` (row-vector 4x3) to align
     the collider into Unity left-handed Y-up (reversing triangle winding when
     ``det(sim[:3]) < 0``).
  6. Writes ``proxy_collider.obj``, an optional flat ``shadow_catcher.obj`` floor
     mesh, and ``collider_report.json``.

Supports ``--dry-run`` on CPU-only machines to validate arguments, scene configs,
real ``poses.json``/``scenes.json`` schemas and GPU whitelist rules without
torch/gsplat/open3d installed.

Example (on GPU server, no training):
    python3 -m pipeline.extract_collider_tsdf \\
        --ply data/raw/sysu_courtyard_bench/point_cloud.ply \\
        --poses code/pruning/poses.json \\
        --scenes-config code/pruning/scenes.json \\
        --scene sysu_courtyard_bench \\
        --out-dir out/colliders/sysu_courtyard_bench \\
        --gpu 1
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from typing import Dict, List, Optional, Sequence, Tuple

from pipeline import collider_builder, gpu_guard, ply_io


def _log(msg: str) -> None:
    print(f"[extract_collider_tsdf] {msg}", flush=True)


def parse_poses_entry(poses_doc: Dict[str, object], scene_id: str) -> Tuple[Dict[str, float], List[Tuple[str, List[float]]]]:
    """Parse ``pruning/poses.json`` schema: ``[camera_row, {frame_name: [id, qw..qz, tx..tz, cam_id]}]``."""
    if scene_id not in poses_doc:
        raise KeyError(f"Scene {scene_id!r} not found in poses.json")
    raw_entry = poses_doc[scene_id]
    if not isinstance(raw_entry, list) or len(raw_entry) != 2:
        raise ValueError(f"Unexpected poses.json format for {scene_id!r}: expected [camera_row, images_dict]")
    cam_row, images_dict = raw_entry
    if not isinstance(cam_row, list) or len(cam_row) < 9:
        raise ValueError(f"Unexpected camera entry for {scene_id!r}: expected >= 9 values")
    camera = {
        "width": float(cam_row[3]),
        "height": float(cam_row[4]),
        "fx": float(cam_row[5]),
        "fy": float(cam_row[6]),
        "cx": float(cam_row[7]),
        "cy": float(cam_row[8]),
    }
    if not isinstance(images_dict, dict):
        raise ValueError(f"Unexpected images entry for {scene_id!r}: expected dict")
    frames = sorted(images_dict.items(), key=lambda kv: kv[0])
    return camera, frames


def _mat3_det_py(m: Sequence[Sequence[float]]) -> float:
    return (
        m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
        - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
        + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0])
    )


def _row_scale_py(sim: Sequence[Sequence[float]]) -> float:
    r0 = sim[0]
    return math.sqrt(r0[0] * r0[0] + r0[1] * r0[1] + r0[2] * r0[2])


def build_plan(args: argparse.Namespace) -> Dict[str, object]:
    """Validate CLI inputs and construct a deterministic execution plan (CPU-only)."""
    if args.gpu.lower() in ("auto", ""):
        gpu_id = None
    else:
        gpu_id = gpu_guard.validate_gpus([int(args.gpu)])[0]

    if args.voxel_length <= 0.0:
        raise ValueError("--voxel-length must be positive")
    if args.sdf_trunc <= 0.0:
        raise ValueError("--sdf-trunc must be positive")
    if args.target_triangles < 100:
        raise ValueError("--target-triangles must be >= 100")
    if args.min_alpha < 0.0 or args.min_alpha > 1.0:
        raise ValueError("--min-alpha must be in [0, 1]")

    selected_frames = 0
    camera_info: Optional[Dict[str, float]] = None
    if args.poses and os.path.isfile(args.poses):
        with open(args.poses, "r", encoding="utf-8") as fh:
            poses_doc = json.load(fh)
        camera_info, frames = parse_poses_entry(poses_doc, args.scene)
        selected_frames = min(len(frames), args.max_views) if args.max_views > 0 else len(frames)

    metric_scale = 1.0
    flips_handedness = False
    if args.scenes_config and os.path.isfile(args.scenes_config):
        with open(args.scenes_config, "r", encoding="utf-8") as fh:
            cfg_doc = json.load(fh)
        if args.scene in cfg_doc and "similarity_affine" in cfg_doc[args.scene]:
            sim = cfg_doc[args.scene]["similarity_affine"]
            metric_scale = _row_scale_py(sim)
            flips_handedness = _mat3_det_py(sim[:3]) < 0.0

    return {
        "scene": args.scene,
        "ply": args.ply,
        "poses": args.poses,
        "scenes_config": args.scenes_config,
        "out_dir": args.out_dir,
        "gpu": gpu_id if gpu_id is not None else "auto",
        "voxel_length": float(args.voxel_length),
        "sdf_trunc": float(args.sdf_trunc),
        "depth_trunc": float(args.depth_trunc),
        "target_triangles": int(args.target_triangles),
        "render_width": int(args.render_width),
        "min_alpha": float(args.min_alpha),
        "max_views": int(args.max_views),
        "detected_pose_frames": selected_frames,
        "camera": camera_info,
        "metric_scale": round(metric_scale, 6),
        "flips_handedness": flips_handedness,
        "emit_shadow_catcher": not args.no_shadow_catcher,
        "min_cluster_triangles": int(args.min_cluster_triangles),
    }


def _colmap_qvec_to_rot(qw: float, qx: float, qy: float, qz: float):
    import numpy as np

    norm = math.sqrt(qw * qw + qx * qx + qy * qy + qz * qz)
    if norm > 1e-12:
        qw, qx, qy, qz = qw / norm, qx / norm, qy / norm, qz / norm
    return np.array([
        [1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qz * qw), 2 * (qx * qz + qy * qw)],
        [2 * (qx * qy + qz * qw), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qx * qw)],
        [2 * (qx * qz - qy * qw), 2 * (qy * qz + qx * qw), 1 - 2 * (qx * qx + qy * qy)],
    ], dtype=np.float64)


def run_tsdf_extraction(plan: Dict[str, object]) -> Dict[str, object]:
    """Execute gsplat depth rendering + Open3D ScalableTSDFVolume fusion on GPU."""
    if plan["gpu"] == "auto":
        gpu_id = gpu_guard.pick_frees_gpu()
    else:
        gpu_id = gpu_guard.validate_gpus([int(plan["gpu"])])[0]
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    _log(f"locked to physical GPU {gpu_id}")

    import numpy as np
    import open3d as o3d
    import torch
    import gsplat
    from pipeline import finalize_real_bundles

    ply_path = str(plan["ply"])
    if not os.path.isfile(ply_path):
        raise FileNotFoundError(ply_path)
    poses_path = str(plan["poses"])
    if not os.path.isfile(poses_path):
        raise FileNotFoundError(poses_path)

    scene_id = str(plan["scene"])
    with open(poses_path, "r", encoding="utf-8") as fh:
        poses_doc = json.load(fh)
    cam, frames = parse_poses_entry(poses_doc, scene_id)

    sim_affine = None
    scenes_cfg_path = plan.get("scenes_config")
    if scenes_cfg_path and os.path.isfile(str(scenes_cfg_path)):
        with open(str(scenes_cfg_path), "r", encoding="utf-8") as fh:
            all_cfg = json.load(fh)
        if scene_id in all_cfg and "similarity_affine" in all_cfg[scene_id]:
            sim_affine = np.asarray(all_cfg[scene_id]["similarity_affine"], dtype=np.float64)

    device = torch.device("cuda")
    _props, arr = finalize_real_bundles.load_binary_ply_numpy(ply_path)
    means = torch.from_numpy(
        np.stack([arr["x"], arr["y"], arr["z"]], axis=-1).astype(np.float32)
    ).to(device)
    scales = torch.exp(
        torch.from_numpy(
            np.stack([arr["scale_0"], arr["scale_1"], arr["scale_2"]], axis=-1).astype(np.float32)
        ).to(device)
    )
    quats = torch.nn.functional.normalize(
        torch.from_numpy(
            np.stack([arr["rot_0"], arr["rot_1"], arr["rot_2"], arr["rot_3"]], axis=-1).astype(np.float32)
        ).to(device),
        dim=-1,
    )
    opacities = torch.sigmoid(
        torch.from_numpy(arr["opacity"].astype(np.float32)).to(device)
    )
    dummy_colors = torch.full((means.shape[0], 3), 0.7, dtype=torch.float32, device=device)

    orig_w, orig_h = cam["width"], cam["height"]
    target_w = int(plan["render_width"])
    ratio = target_w / orig_w
    target_h = max(16, int(round(orig_h * ratio)))
    fx, fy = cam["fx"] * ratio, cam["fy"] * ratio
    cx, cy = cam["cx"] * ratio, cam["cy"] * ratio
    K = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float32)
    intrinsic = o3d.camera.PinholeCameraIntrinsic(target_w, target_h, fx, fy, cx, cy)

    max_views = int(plan["max_views"])
    if max_views > 0 and len(frames) > max_views:
        idxs = np.linspace(0, len(frames) - 1, max_views, dtype=int)
        frames = [frames[int(i)] for i in idxs]

    scale_m = float(np.linalg.norm(sim_affine[0])) if sim_affine is not None else 1.0
    volume = o3d.pipelines.integration.ScalableTSDFVolume(
        voxel_length=float(plan["voxel_length"]) / max(scale_m, 1e-6),
        sdf_trunc=float(plan["sdf_trunc"]) / max(scale_m, 1e-6),
        color_type=o3d.pipelines.integration.TSDFVolumeColorType.NoColor,
    )

    depth_trunc_raw = float(plan["depth_trunc"]) / max(scale_m, 1e-6)
    min_alpha = float(plan["min_alpha"])
    zeros_rgb = np.zeros((target_h, target_w, 3), dtype=np.uint8)

    _log(f"fusing {len(frames)} depth views at {target_w}x{target_h} ...")
    with torch.no_grad():
        for _name, frame in frames:
            # Frame row: [image_id, qw, qx, qy, qz, tx, ty, tz, camera_id]
            _fid, qw, qx, qy, qz, tx, ty, tz = frame[:8]
            viewmat = np.eye(4, dtype=np.float64)
            viewmat[:3, :3] = _colmap_qvec_to_rot(qw, qx, qy, qz)
            viewmat[:3, 3] = [tx, ty, tz]

            renders, alphas, _info = gsplat.rasterization(
                means=means,
                quats=quats,
                scales=scales,
                opacities=opacities,
                colors=dummy_colors,
                viewmats=torch.from_numpy(viewmat.astype(np.float32)).unsqueeze(0).to(device),
                Ks=torch.from_numpy(K).unsqueeze(0).to(device),
                width=target_w,
                height=target_h,
                near_plane=0.05,
                far_plane=1e4,
                render_mode="ED",
                packed=False,
            )
            depth = renders[0, :, :, 0].cpu().numpy().astype(np.float32)
            alpha = alphas[0, :, :, 0].cpu().numpy().astype(np.float32)
            depth = np.where((alpha >= min_alpha) & np.isfinite(depth) & (depth > 0.05), depth, 0.0)

            rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(
                o3d.geometry.Image(zeros_rgb),
                o3d.geometry.Image(depth),
                depth_scale=1.0,
                depth_trunc=depth_trunc_raw,
                convert_rgb_to_intensity=False,
            )
            volume.integrate(rgbd, intrinsic, viewmat)

    mesh = volume.extract_triangle_mesh()
    mesh.remove_degenerate_triangles()
    mesh.remove_duplicated_triangles()
    mesh.remove_duplicated_vertices()
    mesh.remove_non_manifold_edges()

    min_cluster = int(plan["min_cluster_triangles"])
    if min_cluster > 0 and len(mesh.triangles) > 0:
        cluster_idx, cluster_counts, _area = mesh.cluster_connected_triangles()
        cluster_idx = np.asarray(cluster_idx)
        cluster_counts = np.asarray(cluster_counts)
        mesh.remove_triangles_by_mask(cluster_counts[cluster_idx] < min_cluster)
        mesh.remove_unreferenced_vertices()

    target_tris = int(plan["target_triangles"])
    if len(mesh.triangles) > target_tris:
        mesh = mesh.simplify_quadric_decimation(target_number_of_triangles=target_tris)
        mesh.remove_unreferenced_vertices()

    verts_np = np.asarray(mesh.vertices, dtype=np.float64)
    tris_np = np.asarray(mesh.triangles, dtype=np.int64)

    if sim_affine is not None and len(verts_np) > 0:
        # Matches pruning/prune.py align_for_unity(): row-vector affine pos_u = pos_raw @ sim[:3] + sim[3].
        verts_np = verts_np @ sim_affine[:3] + sim_affine[3]
        if float(np.linalg.det(sim_affine[:3])) < 0.0:
            tris_np = tris_np[:, [0, 2, 1]]

    out_dir = str(plan["out_dir"])
    os.makedirs(out_dir, exist_ok=True)
    verts_list = [(float(v[0]), float(v[1]), float(v[2])) for v in verts_np]
    faces_list = [(int(t[0]), int(t[1]), int(t[2])) for t in tris_np]

    collider_path = os.path.join(out_dir, "proxy_collider.obj")
    ply_io.write_obj(collider_path, verts_list, faces_list, f"TSDF proxy collider for {scene_id}")

    sc_path = None
    if plan["emit_shadow_catcher"] and verts_list:
        sc_verts, sc_faces = collider_builder.build_floor_shadow_catcher(verts_list)
        sc_path = os.path.join(out_dir, "shadow_catcher.obj")
        ply_io.write_obj(sc_path, sc_verts, sc_faces, f"shadow catcher floor for {scene_id}")

    report = {
        "scene": scene_id,
        "gpu": gpu_id,
        "views_fused": len(frames),
        "vertices": len(verts_list),
        "triangles": len(faces_list),
        "proxy_collider": collider_path,
        "shadow_catcher": sc_path,
        "voxel_length_m": float(plan["voxel_length"]),
        "sdf_trunc_m": float(plan["sdf_trunc"]),
    }
    report_path = os.path.join(out_dir, "collider_report.json")
    with open(report_path, "w", encoding="utf-8") as fh:
        json.dump(report, fh, ensure_ascii=False, indent=2)
    _log(f"done: {len(verts_list)} verts / {len(faces_list)} tris -> {collider_path}")
    return report


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="TSDF depth-fusion proxy collider extractor (no training)")
    ap.add_argument("--ply", required=True, help="trained 3DGS point_cloud.ply")
    ap.add_argument("--poses", required=True, help="pruning/poses.json containing camera intrinsics and extrinsics")
    ap.add_argument("--scenes-config", default=None, help="optional pruning/scenes.json with similarity_affine")
    ap.add_argument("--scene", required=True, help="scene id key in poses.json")
    ap.add_argument("--out-dir", required=True, help="output folder for proxy_collider.obj")
    ap.add_argument("--gpu", default="auto", help="whitelisted GPU id or 'auto'")
    ap.add_argument("--voxel-length", type=float, default=0.05, help="TSDF voxel size in metres")
    ap.add_argument("--sdf-trunc", type=float, default=0.18, help="TSDF truncation distance in metres")
    ap.add_argument("--depth-trunc", type=float, default=18.0, help="max fused depth in metres")
    ap.add_argument("--target-triangles", type=int, default=20000, help="QEM decimation target")
    ap.add_argument("--render-width", type=int, default=640, help="depth render width in pixels")
    ap.add_argument("--min-alpha", type=float, default=0.65, help="alpha mask threshold for depth pixels")
    ap.add_argument("--max-views", type=int, default=60, help="maximum evenly sampled views to fuse (0=all)")
    ap.add_argument("--min-cluster-triangles", type=int, default=80, help="drop disconnected clusters smaller than this")
    ap.add_argument("--no-shadow-catcher", action="store_true", help="skip writing shadow_catcher.obj")
    ap.add_argument("--dry-run", action="store_true", help="validate plan and GPU whitelist without CUDA")
    return ap


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    plan = build_plan(args)
    if args.dry_run:
        _log("dry-run plan:\n" + json.dumps(plan, ensure_ascii=False, indent=2))
        return 0
    run_tsdf_extraction(plan)
    return 0


if __name__ == "__main__":
    sys.exit(main())
