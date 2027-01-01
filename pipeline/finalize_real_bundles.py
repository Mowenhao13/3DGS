"""Metric-normalize, crop sky outliers, build Unity Y-up bundles, and render QA views.

Operates on already-trained COLMAP + gsplat workspaces under /srv/cg-3dgs-work:
  1. Enforces GPU whitelist {1, 2, 3, 4, 6} (0 and 5 forbidden).
  2. Renders 2 crisp 1280x720 validation JPEGs per scene directly via gsplat CUDA
     from registered camera viewpoints to verify visual fidelity and PSNR.
  3. Converts raw trained splats from COLMAP RDF -> Unity left-handed Y-up, fits the
     walkable floor plane via deterministic RANSAC restricted to the camera trajectory
     core, normalizes metric scale using real human camera eye height, Recenters (X, Z)
     around the scene core, crops 100m sky outliers, transforms SH1 directional dipoles
     and log-scales consistently, builds a clean <15k-triangle proxy_collider.obj, and
     computes exact Unity +Z-forward default_camera_pos / default_camera_euler and
     walkable energy beacon positions.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from typing import Dict, List, Optional, Sequence, Tuple

from pipeline import geom, gpu_guard, ply_io, prune_and_align, train_3dgs_and_mesh


def _log(msg: str) -> None:
    print(f"[finalize_real_bundles] {msg}", flush=True)


def setup_gpu(gpu_arg: str) -> int:
    if gpu_arg.lower() in ("auto", ""):
        gpu_id = gpu_guard.pick_frees_gpu()
    else:
        gpu_id = gpu_guard.validate_gpus([int(gpu_arg)])[0]
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    if os.path.isdir("/usr/local/cuda-12.4"):
        os.environ.setdefault("CUDA_HOME", "/usr/local/cuda-12.4")
        os.environ["PATH"] = f"/usr/local/cuda-12.4/bin:{os.environ.get('PATH', '')}"
    os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "8.6")
    _log(f"locked to physical GPU {gpu_id} (whitelist {sorted(gpu_guard.ALLOWED_GPUS)})")
    return gpu_id


def load_binary_ply_numpy(ply_path: str):
    """Fast binary_little_endian 3DGS PLY loader returning (header_props, structured_np_array)."""
    import numpy as np

    with open(ply_path, "rb") as fh:
        props: List[Tuple[str, str]] = []
        vertex_count = 0
        while True:
            line_b = fh.readline()
            if not line_b:
                raise RuntimeError(f"Unexpected EOF in PLY header: {ply_path}")
            line = line_b.decode("ascii", errors="replace").strip()
            if line.startswith("element vertex "):
                vertex_count = int(line.split()[2])
            elif line.startswith("property "):
                parts = line.split()
                props.append((parts[2], parts[1]))
            elif line == "end_header":
                break
        data_offset = fh.tell()

    type_map = {
        "float": "<f4",
        "float32": "<f4",
        "double": "<f8",
        "float64": "<f8",
        "uchar": "u1",
        "uint8": "u1",
        "int": "<i4",
        "int32": "<i4",
    }
    dtype = np.dtype([(name, type_map[tname]) for name, tname in props])
    arr = np.fromfile(ply_path, dtype=dtype, count=vertex_count, offset=data_offset)
    if len(arr) != vertex_count:
        raise RuntimeError(f"Expected {vertex_count} vertices in {ply_path}, read {len(arr)}")
    return [p[0] for p in props], arr


def write_binary_ply_numpy(
    ply_path: str,
    pos,
    f_dc,
    f_rest,
    opacity_logit,
    scale_log,
    quat_wxyz,
) -> None:
    """Write standard 3DGS binary_little_endian PLY compatible with GaussianSplatPlyLoader.cs."""
    import numpy as np

    n = pos.shape[0]
    num_rest = f_rest.shape[1] if f_rest is not None else 0
    fields = [
        ("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
        ("f_dc_0", "<f4"), ("f_dc_1", "<f4"), ("f_dc_2", "<f4"),
    ]
    for i in range(num_rest):
        fields.append((f"f_rest_{i}", "<f4"))
    fields.extend([
        ("opacity", "<f4"),
        ("scale_0", "<f4"), ("scale_1", "<f4"), ("scale_2", "<f4"),
        ("rot_0", "<f4"), ("rot_1", "<f4"), ("rot_2", "<f4"), ("rot_3", "<f4"),
    ])

    out = np.empty(n, dtype=np.dtype(fields))
    out["x"] = pos[:, 0]
    out["y"] = pos[:, 1]
    out["z"] = pos[:, 2]
    out["f_dc_0"] = f_dc[:, 0]
    out["f_dc_1"] = f_dc[:, 1]
    out["f_dc_2"] = f_dc[:, 2]
    for i in range(num_rest):
        out[f"f_rest_{i}"] = f_rest[:, i]
    out["opacity"] = opacity_logit
    out["scale_0"] = scale_log[:, 0]
    out["scale_1"] = scale_log[:, 1]
    out["scale_2"] = scale_log[:, 2]
    out["rot_0"] = quat_wxyz[:, 0]
    out["rot_1"] = quat_wxyz[:, 1]
    out["rot_2"] = quat_wxyz[:, 2]
    out["rot_3"] = quat_wxyz[:, 3]

    header_lines = [
        "ply",
        "format binary_little_endian 1.0",
        "comment CG3DGS Unity Y-up metric-normalized 3DGS bundle",
        f"element vertex {n}",
    ]
    for name, _dt in fields:
        header_lines.append(f"property float {name}")
    header_lines.append("end_header\n")
    header_bytes = "\n".join(header_lines).encode("ascii")

    os.makedirs(os.path.dirname(os.path.abspath(ply_path)), exist_ok=True)
    with open(ply_path, "wb") as fh:
        fh.write(header_bytes)
        out.tofile(fh)


def unity_look_euler(forward_xyz: Sequence[float]) -> List[float]:
    """Compute Unity Euler [pitch, yaw, 0] (degrees) so Quaternion.Euler(e)*Vector3.forward == fwd."""
    fx, fy, fz = float(forward_xyz[0]), float(forward_xyz[1]), float(forward_xyz[2])
    norm = math.sqrt(fx * fx + fy * fy + fz * fz)
    if norm < 1e-8:
        return [12.0, 180.0, 0.0]
    fx /= norm
    fy /= norm
    fz /= norm
    yaw = math.degrees(math.atan2(fx, fz))
    if yaw < 0.0:
        yaw += 360.0
    horiz = math.hypot(fx, fz)
    pitch = math.degrees(math.atan2(-fy, max(horiz, 1e-8)))
    pitch = max(-35.0, min(35.0, pitch))
    return [round(pitch, 3), round(yaw, 3), 0.0]


def render_qa_views(
    raw_ply_path: str,
    sfm_dense_dir: str,
    render_dir: str,
    scene_id: str,
) -> Dict[str, object]:
    """Render 2 representative 1280x720 views via gsplat CUDA and compute validation PSNR."""
    import numpy as np
    from PIL import Image
    import pycolmap
    import torch
    import gsplat

    os.makedirs(render_dir, exist_ok=True)
    device = torch.device("cuda")
    prop_names, arr = load_binary_ply_numpy(raw_ply_path)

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

    sh0 = torch.from_numpy(
        np.stack([arr["f_dc_0"], arr["f_dc_1"], arr["f_dc_2"]], axis=-1).astype(np.float32)
    ).unsqueeze(1).to(device)

    rest_cols = sorted(
        [p for p in prop_names if p.startswith("f_rest_")],
        key=lambda s: int(s.split("_")[-1]),
    )
    if len(rest_cols) >= 9:
        # Inria / gsplat PLY stores f_rest channel-major: [N, 3_channels, K_coeffs]
        k_coeffs = len(rest_cols) // 3
        rest_np = np.stack([arr[c] for c in rest_cols[: 3 * k_coeffs]], axis=-1).astype(np.float32)
        rest_np = rest_np.reshape(-1, 3, k_coeffs).transpose(0, 2, 1)  # -> [N, K, 3]
        shN = torch.from_numpy(rest_np).to(device)
        colors = torch.cat([sh0, shN], dim=1)
        sh_deg = int(round(math.sqrt(1 + k_coeffs) - 1))
    else:
        colors = sh0
        sh_deg = 0

    recon = pycolmap.Reconstruction(os.path.join(sfm_dense_dir, "sparse"))
    reg_imgs = [
        im for im in sorted(recon.images.values(), key=lambda x: x.name)
        if (not hasattr(im, "has_pose") or im.has_pose)
    ]
    pick_indices = [int(len(reg_imgs) * 0.15), int(len(reg_imgs) * 0.62)]
    psnrs: List[float] = []
    saved_files: List[str] = []

    with torch.no_grad():
        for view_idx, im_idx in enumerate(pick_indices, start=1):
            img = reg_imgs[min(max(0, im_idx), len(reg_imgs) - 1)]
            cam = recon.cameras[img.camera_id]
            K = np.array(cam.calibration_matrix(), dtype=np.float32)
            gt_path = os.path.join(sfm_dense_dir, "images", img.name)
            with Image.open(gt_path) as pil_im:
                pil_rgb = pil_im.convert("RGB")
                orig_w, orig_h = pil_rgb.size
                target_w = 1280
                target_h = max(16, int(round(orig_h * (target_w / float(orig_w)))))
                K[0, :] *= target_w / float(orig_w)
                K[1, :] *= target_h / float(orig_h)
                pil_rgb = pil_rgb.resize((target_w, target_h), Image.Resampling.LANCZOS)
                gt_np = np.asarray(pil_rgb, dtype=np.float32) / 255.0

            T_cw = np.array(img.cam_from_world().matrix(), dtype=np.float32)
            viewmat = np.eye(4, dtype=np.float32)
            viewmat[:3, :4] = T_cw

            renders, _alphas, _info = gsplat.rasterization(
                means=means,
                quats=quats,
                scales=scales,
                opacities=opacities,
                colors=colors,
                viewmats=torch.from_numpy(viewmat).unsqueeze(0).to(device),
                Ks=torch.from_numpy(K).unsqueeze(0).to(device),
                width=target_w,
                height=target_h,
                near_plane=0.01,
                far_plane=1e6,
                sh_degree=sh_deg,
                packed=False,
            )
            pred_np = renders[0].clamp(0.0, 1.0).cpu().numpy()
            mse = float(np.mean((pred_np - gt_np) ** 2))
            psnr = -10.0 * math.log10(max(mse, 1e-8))
            psnrs.append(round(psnr, 2))

            out_jpg = os.path.join(render_dir, f"{scene_id}_view{view_idx}.jpg")
            Image.fromarray((pred_np * 255.0).clip(0, 255).astype(np.uint8)).save(
                out_jpg, quality=92
            )
            saved_files.append(out_jpg)
            _log(f"rendered QA {out_jpg} (source={img.name}, PSNR={psnr:.2f} dB)")

    return {
        "mean_psnr_db": round(sum(psnrs) / max(1, len(psnrs)), 2),
        "view_psnrs_db": psnrs,
        "renders": saved_files,
    }


def finalize_one_scene(
    scene_id: str,
    display_name: str,
    raw_ply_path: str,
    sfm_dense_dir: str,
    out_bundle_dir: str,
    render_dir: str,
    target_eye_height_m: float,
    max_radius_m: float,
    max_height_m: float,
    max_splat_linear_scale_m: float,
    max_splats: int,
    light_dir_euler: Tuple[float, float, float],
    collider_mode: str = "voxel",
    collider_voxel_m: Optional[float] = None,
    emit_shadow_catcher: bool = True,
) -> Dict[str, object]:
    import numpy as np
    import pycolmap

    t0 = time.time()
    qa_info = render_qa_views(raw_ply_path, sfm_dense_dir, render_dir, scene_id)

    prop_names, arr = load_binary_ply_numpy(raw_ply_path)
    raw_count = len(arr)
    _log(f"[{scene_id}] loaded {raw_count} raw splats from {raw_ply_path}")

    # 1. Extract COLMAP camera poses in RDF -> convert to Unity Y-up (x, -y, z)
    recon = pycolmap.Reconstruction(os.path.join(sfm_dense_dir, "sparse"))
    reg_imgs = [
        im for im in sorted(recon.images.values(), key=lambda x: x.name)
        if (not hasattr(im, "has_pose") or im.has_pose)
    ]
    cam_centers_u = []
    cam_fwds_u = []
    for im in reg_imgs:
        T_cw = np.array(im.cam_from_world().matrix(), dtype=np.float64)
        R_cw = T_cw[:3, :3]
        t_cw = T_cw[:3, 3]
        c_rdf = -R_cw.T @ t_cw
        # In COLMAP RDF, camera optical axis is +Z in camera coordinates -> row 2 of R_cw in world
        f_rdf = R_cw[2, :]
        cam_centers_u.append([c_rdf[0], -c_rdf[1], c_rdf[2]])
        cam_fwds_u.append([f_rdf[0], -f_rdf[1], f_rdf[2]])

    cam_centers_u = np.asarray(cam_centers_u, dtype=np.float64)
    cam_fwds_u = np.asarray(cam_fwds_u, dtype=np.float64)
    traj_center = np.median(cam_centers_u, axis=0)
    traj_dists = np.linalg.norm(cam_centers_u - traj_center, axis=1)
    traj_radius = max(float(np.percentile(traj_dists, 95)), 0.5)

    # 2. Convert splats RDF -> Unity Y-up
    pos_u = np.stack([arr["x"], -arr["y"], arr["z"]], axis=-1).astype(np.float64)
    quat_u = np.stack(
        [arr["rot_0"], -arr["rot_1"], arr["rot_2"], -arr["rot_3"]], axis=-1
    ).astype(np.float64)
    q_norm = np.linalg.norm(quat_u, axis=1, keepdims=True)
    quat_u = np.where(q_norm > 1e-12, quat_u / np.maximum(q_norm, 1e-12), np.array([1.0, 0.0, 0.0, 0.0]))

    f_dc = np.stack([arr["f_dc_0"], arr["f_dc_1"], arr["f_dc_2"]], axis=-1).astype(np.float32)
    opa_logit = arr["opacity"].astype(np.float32)
    opa_lin = 1.0 / (1.0 + np.exp(-np.clip(opa_logit.astype(np.float64), -40.0, 40.0)))
    scale_log = np.stack([arr["scale_0"], arr["scale_1"], arr["scale_2"]], axis=-1).astype(np.float64)

    rest_cols = sorted(
        [p for p in prop_names if p.startswith("f_rest_")],
        key=lambda s: int(s.split("_")[-1]),
    )
    has_sh1 = len(rest_cols) >= 9
    f_rest = (
        np.stack([arr[c] for c in rest_cols[:9]], axis=-1).astype(np.float64)
        if has_sh1
        else None
    )
    sh_degree = 1 if has_sh1 else 0

    # 3. Fit ground plane strictly on opaque splats near the camera loop below camera height
    horiz_d = np.linalg.norm(pos_u[:, [0, 2]] - traj_center[[0, 2]], axis=1)
    near_mask = (horiz_d <= traj_radius * 2.2) & (opa_lin >= 0.10)
    near_pts = pos_u[near_mask]
    if len(near_pts) < 100:
        near_pts = pos_u[opa_lin >= 0.05]

    cam_med_y = float(np.median(cam_centers_u[:, 1]))
    below_cam = near_pts[near_pts[:, 1] <= cam_med_y - 0.05 * traj_radius]
    if len(below_cam) < 100:
        y_cut = float(np.percentile(near_pts[:, 1], 35))
        below_cam = near_pts[near_pts[:, 1] <= y_cut]
    else:
        y_hi = float(np.percentile(below_cam[:, 1], 55))
        y_lo = float(np.percentile(below_cam[:, 1], 3))
        band = below_cam[(below_cam[:, 1] >= y_lo) & (below_cam[:, 1] <= y_hi)]
        if len(band) >= 100:
            below_cam = band

    rng = np.random.default_rng(20261210)
    if len(below_cam) > 15000:
        sub_idx = rng.choice(len(below_cam), size=15000, replace=False)
        ransac_pts = [tuple(p) for p in below_cam[sub_idx]]
    else:
        ransac_pts = [tuple(p) for p in below_cam]

    ransac_thresh = max(0.015 * traj_radius, 0.01)
    normal, d_plane, _inliers, plane_stats = prune_and_align.ransac_ground_plane(
        ransac_pts, dist_thresh=ransac_thresh, iters=320, seed=42
    )
    level_m = prune_and_align.leveling_matrix(normal, d_plane)
    R_lev = np.array([row[:3] for row in level_m[:3]], dtype=np.float64)
    t_lev = np.array([level_m[0][3], level_m[1][3], level_m[2][3]], dtype=np.float64)

    pos_lev = pos_u @ R_lev.T + t_lev
    cam_lev = cam_centers_u @ R_lev.T + t_lev
    fwd_lev = cam_fwds_u @ R_lev.T

    # Ensure cameras sit ABOVE y = 0 floor (if camera Up was inverted, flip Y+X rotation by 180 around Z)
    if float(np.median(cam_lev[:, 1])) < 0.0:
        _log(f"[{scene_id}] camera median Y was negative after initial RANSAC; flipping floor orientation")
        R_flip = np.diag([-1.0, -1.0, 1.0])
        R_lev = R_flip @ R_lev
        pos_lev = pos_u @ R_lev.T - t_lev
        cam_lev = cam_centers_u @ R_lev.T - t_lev
        fwd_lev = cam_fwds_u @ R_lev.T

    # Fine-align y = 0 to the 5th percentile of core floor splats below cameras
    core_for_floor = pos_lev[
        (np.linalg.norm(pos_lev[:, [0, 2]] - np.median(cam_lev[:, [0, 2]], axis=0), axis=1) <= traj_radius * 1.8)
        & (opa_lin >= 0.12)
        & (pos_lev[:, 1] < float(np.median(cam_lev[:, 1])) - 0.05 * traj_radius)
    ]
    if len(core_for_floor) >= 50:
        floor_y0 = float(np.percentile(core_for_floor[:, 1], 8))
        pos_lev[:, 1] -= floor_y0
        cam_lev[:, 1] -= floor_y0

    # Rotate quaternions by q_lev
    q_lev = geom.matrix_to_quat(R_lev.tolist())
    qw, qx, qy, qz = q_lev
    bw, bx, by, bz = quat_u[:, 0], quat_u[:, 1], quat_u[:, 2], quat_u[:, 3]
    quat_lev = np.stack([
        qw * bw - qx * bx - qy * by - qz * bz,
        qw * bx + qx * bw + qy * bz - qz * by,
        qw * by - qx * bz + qy * bw + qz * bx,
        qw * bz + qx * by - qy * bx + qz * bw,
    ], axis=-1)
    quat_lev /= np.maximum(np.linalg.norm(quat_lev, axis=1, keepdims=True), 1e-12)

    # Rotate SH1 directional dipoles: k' = (-T @ R_lev @ M @ T.T) @ k
    if f_rest is not None:
        T_sh = np.array([[0.0, -1.0, 0.0], [0.0, 0.0, 1.0], [-1.0, 0.0, 0.0]], dtype=np.float64)
        M_refl = np.diag([1.0, -1.0, 1.0])
        sh_rot = -(T_sh @ R_lev @ M_refl @ T_sh.T)
        for ch in range(3):
            sl = slice(ch * 3, (ch + 1) * 3)
            f_rest[:, sl] = f_rest[:, sl] @ sh_rot.T

    # 4. Metric scale normalization so median camera eye height == target_eye_height_m
    med_cam_h = float(np.median(cam_lev[:, 1]))
    if med_cam_h < 0.15:
        med_cam_h = max(traj_radius * 0.45, 0.5)
    metric_scale = float(target_eye_height_m / med_cam_h)
    log_metric_scale = math.log(metric_scale)

    pos_m = pos_lev * metric_scale
    cam_m = cam_lev * metric_scale
    scale_log_m = scale_log + log_metric_scale

    # Recenter horizontal (X, Z) around the camera trajectory & core splat centroid
    cx = float(np.median(cam_m[:, 0]))
    cz = float(np.median(cam_m[:, 2]))
    pos_m[:, 0] -= cx
    pos_m[:, 2] -= cz
    cam_m[:, 0] -= cx
    cam_m[:, 2] -= cz

    # 5. Crop 100m sky outliers & oversized floater splats, then rank top-K by importance
    lin_scales = np.exp(np.clip(scale_log_m, -15.0, 5.0))
    max_lin_s = lin_scales.max(axis=1)
    mean_lin_s = lin_scales.mean(axis=1)
    radial_xz = np.hypot(pos_m[:, 0], pos_m[:, 2])

    valid_mask = (
        np.all(np.isfinite(pos_m), axis=1)
        & np.all(np.isfinite(scale_log_m), axis=1)
        & (opa_lin >= 0.045)
        & (radial_xz <= max_radius_m)
        & (pos_m[:, 1] >= -0.30)
        & (pos_m[:, 1] <= max_height_m)
        & (max_lin_s <= max_splat_linear_scale_m)
    )
    valid_idx = np.nonzero(valid_mask)[0]
    _log(
        f"[{scene_id}] metric_scale={metric_scale:.4f} (med_cam_h->{target_eye_height_m:.2f}m), "
        f"ROI filter kept {len(valid_idx)}/{raw_count} splats"
    )

    if len(valid_idx) > max_splats:
        scores = (
            opa_lin[valid_idx]
            * np.power(np.maximum(mean_lin_s[valid_idx], 1e-4), 0.30)
            / (1.0 + 0.025 * (radial_xz[valid_idx] ** 2))
        )
        top_rel = np.argpartition(-scores, max_splats - 1)[:max_splats]
        # Sort deterministically by score descending
        top_rel = top_rel[np.argsort(-scores[top_rel])]
        keep_idx = valid_idx[top_rel]
    else:
        keep_idx = valid_idx

    pos_out = pos_m[keep_idx].astype(np.float32)
    fdc_out = f_dc[keep_idx].astype(np.float32)
    frest_out = f_rest[keep_idx].astype(np.float32) if f_rest is not None else None
    opa_out = opa_logit[keep_idx].astype(np.float32)
    scale_out = np.clip(scale_log_m[keep_idx], -12.0, math.log(max_splat_linear_scale_m)).astype(np.float32)
    quat_out = quat_lev[keep_idx].astype(np.float32)

    os.makedirs(out_bundle_dir, exist_ok=True)
    ply_out_path = os.path.join(out_bundle_dir, "point_cloud.ply")
    write_binary_ply_numpy(
        ply_out_path, pos_out, fdc_out, frest_out, opa_out, scale_out, quat_out
    )

    # 6. Compute tight walkable bounds (2nd..98th percentile for collider & beacons; exact min/max in manifest)
    bmin = [round(float(pos_out[:, i].min()), 4) for i in range(3)]
    bmax = [round(float(pos_out[:, i].max()), 4) for i in range(3)]
    p02 = [float(np.percentile(pos_out[:, i], 2)) for i in range(3)]
    p98 = [float(np.percentile(pos_out[:, i], 98)) for i in range(3)]

    # Build refined proxy_collider.obj from all opaque ROI splats (not 25k subsample).
    from pipeline import collider_builder

    collider_mask = valid_mask & (opa_lin >= 0.30)
    collider_pts = pos_m[collider_mask]
    if len(collider_pts) > 250000:
        stride = max(1, len(collider_pts) // 250000)
        collider_pts = collider_pts[::stride]
    pts_tuples = [(float(p[0]), max(-0.05, float(p[1])), float(p[2])) for p in collider_pts]
    span_xz = max(p98[0] - p02[0], p98[2] - p02[2], 1.0)
    mesh_bounds = (p02[0], 0.0, p02[2], p98[0], max(1.5, p98[1]), p98[2])

    if collider_voxel_m is not None and collider_voxel_m > 0.0:
        voxel_sz = float(collider_voxel_m)
    else:
        voxel_sz = max(0.03, min(0.14, span_xz / 120.0))

    if collider_mode == "voxel":
        verts, faces = collider_builder.build_voxel_occupancy_mesh(
            pts_tuples,
            voxel=voxel_sz,
            min_points_per_voxel=3 if len(pts_tuples) > 50000 else 2,
            min_neighbors=1,
            bounds=mesh_bounds,
            add_floor=True,
        )
    elif collider_mode == "refined_heightfield":
        verts, faces = collider_builder.build_refined_heightfield(
            pts_tuples,
            voxel=voxel_sz,
            top_percentile=95.0,
            min_points_per_cell=2,
            bounds=mesh_bounds,
        )
    else:
        sub_for_mesh = pos_out[:: max(1, len(pos_out) // 25000)]
        legacy_pts = [(float(p[0]), max(0.0, float(p[1])), float(p[2])) for p in sub_for_mesh]
        legacy_voxel = max(0.14, span_xz / 46.0)
        verts, faces = train_3dgs_and_mesh.mesh_heightfield(
            legacy_pts, voxel=legacy_voxel, bounds=mesh_bounds,
        )

    obj_out_path = os.path.join(out_bundle_dir, "proxy_collider.obj")
    ply_io.write_obj(obj_out_path, verts, faces, f"proxy collider ({collider_mode}) for {scene_id}")
    _log(
        f"[{scene_id}] wrote {obj_out_path} mode={collider_mode} "
        f"voxel={voxel_sz:.3f}m ({len(verts)} verts / {len(faces)} tris)"
    )

    if emit_shadow_catcher:
        sc_verts, sc_faces = collider_builder.build_floor_shadow_catcher(
            pts_tuples, bounds=mesh_bounds
        )
        sc_path = os.path.join(out_bundle_dir, "shadow_catcher.obj")
        ply_io.write_obj(sc_path, sc_verts, sc_faces, f"shadow catcher floor for {scene_id}")
        _log(f"[{scene_id}] wrote {sc_path}")

    # 7. Pick real Frame-0 iPhone camera pose looking straight at the core scene (+Z Unity LookRotation)
    cam0_pos = [
        round(float(cam_m[0, 0]), 3),
        round(max(1.25, min(2.4, float(cam_m[0, 1]))), 3),
        round(float(cam_m[0, 2]), 3),
    ]
    cam0_euler = unity_look_euler(fwd_lev[0])

    # Place 3 walkable energy beacons along the actual camera trajectory at chest height (y = 1.05m)
    n_cams = len(cam_m)
    b_indices = [int(n_cams * 0.20), int(n_cams * 0.52), int(n_cams * 0.84)]
    beacons: List[List[float]] = []
    for bi in b_indices:
        c_pt = cam_m[min(max(0, bi), n_cams - 1)]
        f_vec = fwd_lev[min(max(0, bi), n_cams - 1)]
        f_xz = np.array([f_vec[0], f_vec[2]], dtype=np.float64)
        f_norm = float(np.linalg.norm(f_xz))
        if f_norm > 1e-6:
            f_xz /= f_norm
        else:
            f_xz = np.array([0.0, -1.0])
        # Place beacon 1.6m in front of the camera path so the user sees it immediately while walking
        bx_pos = float(c_pt[0] + f_xz[0] * 1.6)
        bz_pos = float(c_pt[2] + f_xz[1] * 1.6)
        beacons.append([round(bx_pos, 3), 1.05, round(bz_pos, 3)])

    extra = {
        "capture_source": "iPhone 4K 30fps real capture -> pycolmap SfM + gsplat CUDA 7000 iters (gpu.example RTX A6000)",
        "registered_views": int(len(reg_imgs)),
        "raw_trained_splats": int(raw_count),
        "validation_psnr_db": qa_info["mean_psnr_db"],
        "metric_scale_factor": round(metric_scale, 4),
        "ransac_floor_inlier_ratio": round(float(plane_stats["ratio"]), 3),
    }

    manifest = prune_and_align.build_scene_manifest(
        scene_id=scene_id,
        display_name=display_name,
        splat_count=int(len(pos_out)),
        sh_degree=sh_degree,
        bounds_min=bmin,
        bounds_max=bmax,
        camera_pos=cam0_pos,
        camera_euler=cam0_euler,
        beacons=beacons,
        light_dir_euler=light_dir_euler,
        extra=extra,
    )
    prune_and_align.validate_scene_manifest(manifest)
    prune_and_align.write_scene_manifest(
        os.path.join(out_bundle_dir, "scene_manifest.json"), manifest
    )
    _log(
        f"[{scene_id}] bundle complete in {time.time() - t0:.1f}s: "
        f"{len(pos_out)} splats, cam={cam0_pos} euler={cam0_euler}, PSNR={qa_info['mean_psnr_db']} dB"
    )
    return {"manifest": manifest, "qa": qa_info}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Finalize real SYSU 3DGS bundles and QA renders")
    ap.add_argument("--work-root", default="/srv/cg-3dgs-work")
    ap.add_argument("--gpu", default="1")
    ap.add_argument(
        "--collider-mode",
        choices=("voxel", "refined_heightfield", "heightfield"),
        default="voxel",
        help="proxy collider extraction algorithm",
    )
    ap.add_argument("--no-shadow-catcher", action="store_true",
                    help="skip emitting decoupled shadow_catcher.obj floor mesh")
    args = ap.parse_args(argv)

    setup_gpu(str(args.gpu))
    root = args.work_root
    render_dir = os.path.join(root, "renders")

    scenes = [
        {
            "scene_id": "sysu_courtyard_bench",
            "display_name": "中大中庭与长椅实景 (SYSU Courtyard & Bench 3DGS)",
            "raw_ply_path": os.path.join(root, "runs", "sysu_courtyard_bench", "train", "point_cloud.ply"),
            "sfm_dense_dir": os.path.join(root, "runs", "sysu_courtyard_bench", "sfm", "dense"),
            "out_bundle_dir": os.path.join(root, "bundles", "sysu_courtyard_bench"),
            "target_eye_height_m": 1.45,
            "max_radius_m": 18.0,
            "max_height_m": 9.5,
            "max_splat_linear_scale_m": 0.85,
            "max_splats": 160000,
            "light_dir_euler": (48.0, -32.0, 0.0),
            "collider_voxel_m": 0.12,
        },
        {
            "scene_id": "sysu_indoor_desk",
            "display_name": "桌面与工作台实景 (SYSU Indoor Workspace 3DGS)",
            "raw_ply_path": os.path.join(root, "runs", "sysu_indoor_desk", "train", "point_cloud.ply"),
            "sfm_dense_dir": os.path.join(root, "runs", "sysu_indoor_desk", "sfm", "dense"),
            "out_bundle_dir": os.path.join(root, "bundles", "sysu_indoor_desk"),
            "target_eye_height_m": 1.20,
            "max_radius_m": 7.5,
            "max_height_m": 3.6,
            "max_splat_linear_scale_m": 0.42,
            "max_splats": 120000,
            "light_dir_euler": (56.0, 24.0, 0.0),
            "collider_voxel_m": 0.04,
        },
    ]

    summary = {}
    for cfg in scenes:
        summary[cfg["scene_id"]] = finalize_one_scene(
            render_dir=render_dir,
            collider_mode=args.collider_mode,
            emit_shadow_catcher=not args.no_shadow_catcher,
            **cfg,
        )

    summary_path = os.path.join(render_dir, "finalize_summary.json")
    with open(summary_path, "w", encoding="utf-8") as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=2)
    _log(f"wrote summary to {summary_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
