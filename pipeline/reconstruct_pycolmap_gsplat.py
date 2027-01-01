"""Self-contained Python SfM + 3DGS trainer + Unity Y-up bundler (pycolmap + gsplat).

Runs end-to-end on gpu.example without requiring an external apt `colmap` binary or
external GitHub repository clones:
  1. Enforces GPU whitelist {1, 2, 3, 4, 6} (hard-rejecting GPU 0 and GPU 5) BEFORE
     importing torch / gsplat.
  2. Runs pycolmap SIFT extraction -> matching -> incremental SfM -> image undistortion.
  3. Trains 3D Gaussian Splatting via gsplat CUDA rasterizer + DefaultStrategy
     (0.8 * L1 + 0.2 * D-SSIM loss, progressive SH degree up to 1).
  4. Exports standard 3DGS binary_little_endian PLY and invokes `prune_and_align`
     to convert COLMAP RDF -> Unity left-handed Y-up, RANSAC-level the ground plane
     to y = 0, derive `proxy_collider.obj`, and emit `scene_manifest.json`.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import shutil
import sys
import time
from typing import Dict, List, Tuple

from pipeline import gpu_guard


def _log(msg: str) -> None:
    print(f"[reconstruct_3dgs] {msg}", flush=True)


def setup_gpu_environment(gpu_arg: str) -> int:
    if gpu_arg.lower() in ("auto", ""):
        gpu_id = gpu_guard.pick_frees_gpu()
    else:
        gpu_id = gpu_guard.validate_gpus([int(gpu_arg)])[0]
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    if os.path.isdir("/usr/local/cuda-12.4"):
        os.environ.setdefault("CUDA_HOME", "/usr/local/cuda-12.4")
        os.environ["PATH"] = f"/usr/local/cuda-12.4/bin:{os.environ.get('PATH', '')}"
    os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "8.6")
    _log(f"locked to physical GPU {gpu_id} (whitelist {sorted(gpu_guard.ALLOWED_GPUS)}; 0 and 5 forbidden)")
    return gpu_id


def run_pycolmap_sfm(frames_dir: str, sfm_dir: str):
    import pycolmap

    os.makedirs(sfm_dir, exist_ok=True)
    db_path = os.path.join(sfm_dir, "database.db")
    sparse_dir = os.path.join(sfm_dir, "sparse")
    dense_dir = os.path.join(sfm_dir, "dense")

    recon_check = os.path.join(dense_dir, "sparse")
    if os.path.isdir(recon_check) and (
        os.path.isfile(os.path.join(recon_check, "images.bin"))
        or os.path.isfile(os.path.join(recon_check, "images.txt"))
    ):
        _log(f"reusing existing undistorted COLMAP workspace at {dense_dir}")
        return pycolmap.Reconstruction(recon_check), dense_dir

    if os.path.isfile(db_path):
        os.unlink(db_path)
    os.makedirs(sparse_dir, exist_ok=True)
    os.makedirs(dense_dir, exist_ok=True)

    imgs = sorted(
        f for f in os.listdir(frames_dir)
        if f.lower().endswith((".jpg", ".jpeg", ".png"))
    )
    if len(imgs) < 3:
        raise RuntimeError(f"Need at least 3 frames in {frames_dir}, found {len(imgs)}")

    t0 = time.time()
    _log(f"extracting SIFT features from {len(imgs)} frames...")
    reader_opts = pycolmap.ImageReaderOptions()
    reader_opts.camera_model = "SIMPLE_RADIAL"
    pycolmap.extract_features(
        db_path,
        frames_dir,
        camera_mode=pycolmap.CameraMode.SINGLE,
        reader_options=reader_opts,
    )

    if len(imgs) <= 220:
        _log("running exhaustive feature matching...")
        pycolmap.match_exhaustive(db_path)
    else:
        _log("running sequential feature matching...")
        pycolmap.match_sequential(db_path)

    _log("running incremental SfM mapping...")
    maps = pycolmap.incremental_mapping(db_path, frames_dir, sparse_dir)
    if not maps:
        raise RuntimeError("pycolmap incremental_mapping produced 0 sub-models")

    best_idx, best_rec = max(maps.items(), key=lambda kv: kv[1].num_reg_images())
    best_model_dir = os.path.join(sparse_dir, str(best_idx))
    os.makedirs(best_model_dir, exist_ok=True)
    best_rec.write(best_model_dir)
    _log(
        f"SfM finished in {time.time() - t0:.1f}s: registered {best_rec.num_reg_images()}/{len(imgs)} "
        f"frames, {best_rec.num_points3D()} sparse 3D points"
    )

    _log("undistorting images into PINHOLE model...")
    pycolmap.undistort_images(dense_dir, best_model_dir, frames_dir)
    undist_recon = pycolmap.Reconstruction(os.path.join(dense_dir, "sparse"))
    return undist_recon, dense_dir


def _ssim_loss(pred, target):
    import torch
    import torch.nn.functional as F

    # pred, target: [1, H, W, 3] -> [1, 3, H, W]
    x = pred.permute(0, 3, 1, 2)
    y = target.permute(0, 3, 1, 2)
    c1 = 0.01 ** 2
    c2 = 0.03 ** 2
    mu_x = F.avg_pool2d(x, 11, stride=1, padding=5)
    mu_y = F.avg_pool2d(y, 11, stride=1, padding=5)
    mu_x2 = mu_x * mu_x
    mu_y2 = mu_y * mu_y
    mu_xy = mu_x * mu_y
    sigma_x2 = F.avg_pool2d(x * x, 11, stride=1, padding=5) - mu_x2
    sigma_y2 = F.avg_pool2d(y * y, 11, stride=1, padding=5) - mu_y2
    sigma_xy = F.avg_pool2d(x * y, 11, stride=1, padding=5) - mu_xy
    ssim_map = ((2.0 * mu_xy + c1) * (2.0 * sigma_xy + c2)) / (
        (mu_x2 + mu_y2 + c1) * (sigma_x2 + sigma_y2 + c2)
    )
    return 1.0 - ssim_map.clamp(0.0, 1.0).mean()


def train_gsplat_from_colmap(
    recon,
    dense_dir: str,
    train_dir: str,
    max_iters: int = 7000,
    sh_degree: int = 1,
    train_max_width: int = 1280,
) -> str:
    import numpy as np
    from PIL import Image
    from scipy.spatial import cKDTree
    import torch
    import gsplat

    os.makedirs(train_dir, exist_ok=True)
    device = torch.device("cuda")
    images_root = os.path.join(dense_dir, "images")

    # 1. Load undistorted training views
    views = []
    cam_centers = []
    for img in sorted(recon.images.values(), key=lambda im: im.name):
        if hasattr(img, "has_pose") and not img.has_pose:
            continue
        img_path = os.path.join(images_root, img.name)
        if not os.path.isfile(img_path):
            continue
        cam = recon.cameras[img.camera_id]
        K = np.array(cam.calibration_matrix(), dtype=np.float32)
        with Image.open(img_path) as pil_im:
            pil_rgb = pil_im.convert("RGB")
            orig_w, orig_h = pil_rgb.size
            if train_max_width and orig_w > train_max_width:
                new_w = int(train_max_width)
                new_h = max(16, int(round(orig_h * (new_w / float(orig_w)))))
                sx = new_w / float(orig_w)
                sy = new_h / float(orig_h)
                pil_rgb = pil_rgb.resize((new_w, new_h), Image.Resampling.LANCZOS)
                K[0, :] *= sx
                K[1, :] *= sy
            w, h = pil_rgb.size
            arr = np.asarray(pil_rgb, dtype=np.float32) / 255.0

        T_cw = np.array(img.cam_from_world().matrix(), dtype=np.float32)
        viewmat = np.eye(4, dtype=np.float32)
        viewmat[:3, :4] = T_cw
        c_world = -T_cw[:3, :3].T @ T_cw[:3, 3]
        cam_centers.append(c_world)

        views.append({
            "name": img.name,
            "width": w,
            "height": h,
            "K": torch.from_numpy(K).to(device),
            "viewmat": torch.from_numpy(viewmat).to(device),
            "gt": torch.from_numpy(arr),  # keep on CPU pinned/fast transfer to save VRAM
        })

    if len(views) < 3:
        raise RuntimeError(f"Too few valid registered views ({len(views)}) for 3DGS training")

    cam_centers_np = np.stack(cam_centers, axis=0)
    scene_center = cam_centers_np.mean(axis=0)
    scene_scale = float(np.linalg.norm(cam_centers_np - scene_center, axis=1).max() * 1.1)
    scene_scale = max(scene_scale, 1.0)
    _log(f"loaded {len(views)} undistorted views ({views[0]['width']}x{views[0]['height']}), scene_scale={scene_scale:.3f}")

    # 2. Initialize 3D Gaussians from COLMAP sparse points3D
    pts_list = []
    rgb_list = []
    for p3d in recon.points3D.values():
        xyz = np.asarray(p3d.xyz, dtype=np.float32)
        col = np.asarray(p3d.color, dtype=np.float32) / 255.0
        if np.all(np.isfinite(xyz)):
            pts_list.append(xyz)
            rgb_list.append(np.clip(col, 0.0, 1.0))

    if len(pts_list) < 256:
        rng = np.random.default_rng(42)
        extra_pts = scene_center + rng.normal(0.0, scene_scale * 0.25, size=(2048, 3)).astype(np.float32)
        extra_rgb = rng.uniform(0.3, 0.7, size=(2048, 3)).astype(np.float32)
        pts_np = np.concatenate([np.array(pts_list, dtype=np.float32).reshape(-1, 3), extra_pts], axis=0)
        rgb_np = np.concatenate([np.array(rgb_list, dtype=np.float32).reshape(-1, 3), extra_rgb], axis=0)
    else:
        pts_np = np.stack(pts_list, axis=0)
        rgb_np = np.stack(rgb_list, axis=0)

    n_init = pts_np.shape[0]
    tree = cKDTree(pts_np)
    dists, _ = tree.query(pts_np, k=min(4, n_init))
    mean_nn = np.clip(dists[:, 1:].mean(axis=1), 1e-4, scene_scale * 0.1).astype(np.float32)

    means = torch.from_numpy(pts_np).to(device)
    scales = torch.log(torch.from_numpy(mean_nn).to(device)).unsqueeze(-1).repeat(1, 3)
    quats = torch.zeros((n_init, 4), dtype=torch.float32, device=device)
    quats[:, 0] = 1.0
    opacities = torch.logit(torch.full((n_init,), 0.1, dtype=torch.float32, device=device))

    c0 = 0.28209479177387814
    num_sh_rest = (sh_degree + 1) ** 2 - 1
    sh0 = ((torch.from_numpy(rgb_np).to(device) - 0.5) / c0).unsqueeze(1)  # [N, 1, 3]
    shN = torch.zeros((n_init, max(1, num_sh_rest), 3), dtype=torch.float32, device=device)

    params = torch.nn.ParameterDict({
        "means": torch.nn.Parameter(means),
        "scales": torch.nn.Parameter(scales),
        "quats": torch.nn.Parameter(quats),
        "opacities": torch.nn.Parameter(opacities),
        "sh0": torch.nn.Parameter(sh0),
        "shN": torch.nn.Parameter(shN),
    })

    lrs = {
        "means": 1.6e-4 * scene_scale,
        "scales": 5e-3,
        "quats": 1e-3,
        "opacities": 5e-2,
        "sh0": 2.5e-3,
        "shN": 2.5e-3 / 20.0,
    }
    optimizers = {
        k: torch.optim.Adam([{"params": params[k], "lr": lr, "name": k}], eps=1e-15)
        for k, lr in lrs.items()
    }

    refine_stop = min(int(max_iters * 0.78), 15000)
    strategy = gsplat.DefaultStrategy(
        prune_opa=0.005,
        grow_grad2d=0.0002,
        grow_scale3d=0.01,
        prune_scale3d=0.1,
        refine_start_iter=400,
        refine_stop_iter=max(600, refine_stop),
        reset_every=3000,
        refine_every=100,
        absgrad=False,
        verbose=False,
    )
    strategy.check_sanity(params, optimizers)
    strategy_state = strategy.initialize_state(scene_scale=scene_scale)

    _log(f"starting gsplat training: init_splats={n_init}, max_iters={max_iters}, sh_degree={sh_degree}")
    t_train = time.time()
    rng_py = random.Random(20261210)
    order: List[int] = []

    for step in range(max_iters):
        if not order:
            order = list(range(len(views)))
            rng_py.shuffle(order)
        v = views[order.pop()]
        gt = v["gt"].to(device, non_blocking=True).unsqueeze(0)  # [1, H, W, 3]

        # Exponential decay on means learning rate
        decay = math.exp(math.log(0.01) * (step / float(max(1, max_iters))))
        optimizers["means"].param_groups[0]["lr"] = lrs["means"] * decay

        cur_sh = 0 if step < 800 else sh_degree
        colors = torch.cat([params["sh0"], params["shN"]], dim=1)

        renders, alphas, info = gsplat.rasterization(
            means=params["means"],
            quats=torch.nn.functional.normalize(params["quats"], dim=-1),
            scales=torch.exp(params["scales"]),
            opacities=torch.sigmoid(params["opacities"]),
            colors=colors,
            viewmats=v["viewmat"].unsqueeze(0),
            Ks=v["K"].unsqueeze(0),
            width=v["width"],
            height=v["height"],
            near_plane=0.01,
            far_plane=1e6,
            sh_degree=cur_sh,
            packed=False,
        )

        strategy.step_pre_backward(params, optimizers, strategy_state, step, info)
        l1 = torch.nn.functional.l1_loss(renders, gt)
        dssim = _ssim_loss(renders, gt)
        loss = 0.8 * l1 + 0.2 * dssim
        loss.backward()

        strategy.step_post_backward(params, optimizers, strategy_state, step, info, packed=False)

        for opt in optimizers.values():
            opt.step()
            opt.zero_grad(set_to_none=True)

        if step % 500 == 0 or step == max_iters - 1:
            psnr = -10.0 * math.log10(max(1e-8, float(torch.nn.functional.mse_loss(renders.detach(), gt).item())))
            _log(
                f"iter {step:05d}/{max_iters} | loss={loss.item():.4f} (L1={l1.item():.4f}, "
                f"PSNR={psnr:.2f}dB) | splats={params['means'].shape[0]} | elapsed={time.time() - t_train:.1f}s"
            )

    raw_ply_path = os.path.join(train_dir, "point_cloud.ply")
    with torch.no_grad():
        norm_quats = torch.nn.functional.normalize(params["quats"].detach(), dim=-1)
        shn_export = params["shN"].detach()[:, :num_sh_rest, :] if num_sh_rest > 0 else torch.zeros((params["means"].shape[0], 0, 3), device=device)
        gsplat.export_splats(
            means=params["means"].detach(),
            scales=params["scales"].detach(),
            quats=norm_quats,
            opacities=params["opacities"].detach(),
            sh0=params["sh0"].detach(),
            shN=shn_export,
            format="ply",
            save_to=raw_ply_path,
        )
    _log(f"exported raw COLMAP-RDF 3DGS PLY: {raw_ply_path} ({params['means'].shape[0]} splats)")
    return raw_ply_path


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="End-to-end pycolmap + gsplat 3DGS reconstruction")
    ap.add_argument("--frames", required=True, help="directory containing extracted sharp frames")
    ap.add_argument("--workdir", required=True, help="working directory for sfm/ and train/")
    ap.add_argument("--out-bundle", required=True, help="output Unity scene bundle folder")
    ap.add_argument("--scene-id", required=True)
    ap.add_argument("--display-name", required=True)
    ap.add_argument("--gpu", default="auto")
    ap.add_argument("--max-iters", type=int, default=7000)
    ap.add_argument("--sh-degree", type=int, default=1, choices=(0, 1, 2, 3))
    ap.add_argument("--max-splats", type=int, default=180000)
    ap.add_argument("--train-max-width", type=int, default=1280)
    return ap


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    setup_gpu_environment(str(args.gpu))
    sfm_dir = os.path.join(args.workdir, "sfm")
    train_dir = os.path.join(args.workdir, "train")

    recon, dense_dir = run_pycolmap_sfm(args.frames, sfm_dir)
    raw_ply = train_gsplat_from_colmap(
        recon,
        dense_dir,
        train_dir,
        max_iters=args.max_iters,
        sh_degree=args.sh_degree,
        train_max_width=args.train_max_width,
    )

    from pipeline import prune_and_align

    manifest = prune_and_align.process_scene(
        input_splat=raw_ply,
        input_mesh=None,
        out_dir=args.out_bundle,
        scene_id=args.scene_id,
        display_name=args.display_name,
        max_splats=args.max_splats,
    )
    _log(f"Unity Y-up scene bundle ready at {args.out_bundle}: {manifest['splat_count']} splats")
    return 0


if __name__ == "__main__":
    sys.exit(main())
