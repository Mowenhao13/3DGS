"""Unit tests for the phased collider refinement pipeline (CPU-only, no GPU needed)."""

from __future__ import annotations

import os
import shutil
import tempfile
import unittest

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _tri_normal(v0, v1, v2):
    e1 = (v1[0] - v0[0], v1[1] - v0[1], v1[2] - v0[2])
    e2 = (v2[0] - v0[0], v2[1] - v0[1], v2[2] - v0[2])
    return (
        e1[1] * e2[2] - e1[2] * e2[1],
        e1[2] * e2[0] - e1[0] * e2[2],
        e1[0] * e2[1] - e1[1] * e2[0],
    )


def _ray_hits_triangle_vertical(x, z, v0, v1, v2):
    """Return Y of intersection with a vertical ray at (x, z), or None if missed."""
    ax, az = v0[0], v0[2]
    bx, bz = v1[0], v1[2]
    cx, cz = v2[0], v2[2]
    denom = (bz - cz) * (ax - cx) + (cx - bx) * (az - cz)
    if abs(denom) < 1e-12:
        return None
    u = ((bz - cz) * (x - cx) + (cx - bx) * (z - cz)) / denom
    v = ((cz - az) * (x - cx) + (ax - cx) * (z - cz)) / denom
    w = 1.0 - u - v
    if u >= -1e-6 and v >= -1e-6 and w >= -1e-6:
        return u * v0[1] + v * v1[1] + w * v2[1]
    return None


class TestColliderBuilder(unittest.TestCase):
    def test_filter_outlier_points_opacity_and_density(self):
        from pipeline import collider_builder

        verts = [(0.0, 0.0, 0.0), (0.01, 0.0, 0.01), (0.02, 0.0, 0.0), (5.0, 5.0, 5.0)]
        opas = [0.9, 0.8, 0.05, 0.9]
        kept = collider_builder.filter_outlier_points(
            verts, opacities=opas, min_opacity=0.25, voxel=0.2, min_points_per_voxel=2
        )
        self.assertEqual(len(kept), 2)
        for p in kept:
            self.assertLess(p[0], 1.0)

    def test_refined_heightfield_rejects_floater_spike_and_merges_faces(self):
        from pipeline import collider_builder, train_3dgs_and_mesh

        # Build a flat 4x4m plateau at y=1.0 over a floor at y=0.0, with one huge floater at y=9.0.
        verts = []
        for ix in range(20):
            for iz in range(20):
                x = ix * 0.2
                z = iz * 0.2
                verts.append((x, 0.0, z))
                for k in range(10):
                    verts.append((x + 0.01 * (k % 3), 1.0, z + 0.01 * (k // 3)))
        verts.append((2.0, 9.0, 2.0))  # single stray sky floater

        legacy_v, legacy_f = train_3dgs_and_mesh.mesh_heightfield(verts, voxel=0.2)
        ref_v, ref_f = collider_builder.build_refined_heightfield(
            verts, voxel=0.2, top_percentile=95.0, min_points_per_cell=2
        )
        self.assertGreater(max(v[1] for v in legacy_v), 8.0)
        self.assertLess(max(v[1] for v in ref_v), 1.2)
        # Greedy merging + side culling should drastically lower triangle count.
        self.assertLess(len(ref_f), len(legacy_f) // 2)

    def test_voxel_occupancy_keeps_bench_underneath_hollow(self):
        from pipeline import collider_builder

        # Construct a synthetic bench: floor at y=0, seat slab at y=[0.45, 0.55],
        # two end legs at x=0 and x=1.6. Space under seat (x=0.8, y=0.20, z=0.25) is empty.
        verts = []
        for ix in range(18):
            for iz in range(6):
                x = ix * 0.1
                z = iz * 0.1
                verts.append((x, 0.0, z))
                verts.append((x, 0.0, z + 0.01))
                # Seat slab only at y=0.5
                if 0.0 <= x <= 1.6 and 0.1 <= z <= 0.4:
                    verts.append((x, 0.5, z))
                    verts.append((x, 0.52, z))
                # End legs only near x=0 and x=1.6
                if (x <= 0.1 or x >= 1.5) and 0.1 <= z <= 0.4:
                    for y in (0.1, 0.2, 0.3, 0.4):
                        verts.append((x, y, z))
                        verts.append((x, y + 0.01, z))

        out_v, out_f = collider_builder.build_voxel_occupancy_mesh(
            verts, voxel=0.1, min_points_per_voxel=2, min_neighbors=0, add_floor=True
        )
        # Sample vertical ray right through the middle of the bench (x=0.85, z=0.25).
        hit_ys = []
        for f in out_f:
            y = _ray_hits_triangle_vertical(0.85, 0.25, out_v[f[0]], out_v[f[1]], out_v[f[2]])
            if y is not None:
                hit_ys.append(round(y, 3))
        unique_hits = sorted(set(hit_ys))
        # Expect floor hit (<=0.05) plus seat underside & top (>=0.40), nothing solid in (0.15, 0.35).
        self.assertTrue(any(y <= 0.11 for y in unique_hits), f"expected floor hit in {unique_hits}")
        self.assertTrue(any(y >= 0.45 for y in unique_hits), f"expected seat hit in {unique_hits}")
        # Under-seat cavity should contain a downward-facing (-Y) triangle for the seat bottom.
        has_seat_bottom = False
        for f in out_f:
            v0, v1, v2 = out_v[f[0]], out_v[f[1]], out_v[f[2]]
            n = _tri_normal(v0, v1, v2)
            cy = (v0[1] + v1[1] + v2[1]) / 3.0
            if n[1] < -1e-6 and 0.40 <= cy <= 0.56:
                has_seat_bottom = True
                break
        self.assertTrue(has_seat_bottom, "voxel mesh should emit downward-facing underside under bench seat")

    def test_floor_shadow_catcher_is_single_upward_quad(self):
        from pipeline import collider_builder

        verts = [(-2.0, 0.0, -3.0), (2.0, 1.5, 3.0), (0.0, 0.1, 0.0)]
        sc_v, sc_f = collider_builder.build_floor_shadow_catcher(verts)
        self.assertEqual(len(sc_v), 4)
        self.assertEqual(len(sc_f), 2)
        for f in sc_f:
            n = _tri_normal(sc_v[f[0]], sc_v[f[1]], sc_v[f[2]])
            self.assertGreater(n[1], 0.0)


class TestTrainAndTsdfScripts(unittest.TestCase):
    def test_poisson_search_radius_always_positive(self):
        from pipeline import train_3dgs_and_mesh

        neg_verts = [(-10.0, -5.0, -3.0), (-9.0, -4.0, -2.0)]
        radius = train_3dgs_and_mesh.compute_normal_search_radius(neg_verts)
        self.assertGreater(radius, 0.0)

    def test_extract_proxy_mesh_voxel_and_shadow_catcher(self):
        from pipeline import generate_seed_scenes, train_3dgs_and_mesh

        tmp = tempfile.mkdtemp(prefix="cg3dgs_col_")
        try:
            ply = os.path.join(REPO_ROOT, "tests", "fixtures", "Scenes", "courtyard_demo", "point_cloud.ply")
            obj = os.path.join(tmp, "proxy_collider.obj")
            sc = os.path.join(tmp, "shadow_catcher.obj")
            train_3dgs_and_mesh.extract_proxy_mesh(
                ply, obj, method="voxel", voxel=0.5, min_density=1, shadow_catcher_obj=sc
            )
            self.assertTrue(os.path.isfile(obj))
            self.assertTrue(os.path.isfile(sc))
            self.assertGreater(os.path.getsize(obj), 100)
            self.assertGreater(os.path.getsize(sc), 50)
            # Also confirm mesh_tsdf fallback does not raise.
            verts = train_3dgs_and_mesh.read_vertices_ply(ply)[:400]
            tsdf_v, tsdf_f = train_3dgs_and_mesh.mesh_tsdf(verts, voxel_length=0.5)
            self.assertGreater(len(tsdf_v), 0)
            self.assertGreater(len(tsdf_f), 0)
            self.assertIsNotNone(generate_seed_scenes)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_tsdf_script_dry_run_reads_real_configs_and_enforces_gpu_whitelist(self):
        from pipeline import extract_collider_tsdf

        poses = os.path.join(REPO_ROOT, "pruning", "poses.json")
        scenes_cfg = os.path.join(REPO_ROOT, "pruning", "scenes.json")
        for bad_gpu in ("0", "5"):
            with self.assertRaises(RuntimeError):
                extract_collider_tsdf.main([
                    "--ply", "missing.ply",
                    "--poses", poses,
                    "--scenes-config", scenes_cfg,
                    "--scene", "sysu_courtyard_bench",
                    "--out-dir", "/tmp/unused",
                    "--gpu", bad_gpu,
                    "--dry-run",
                ])

        args = extract_collider_tsdf.build_parser().parse_args([
            "--ply", "missing.ply",
            "--poses", poses,
            "--scenes-config", scenes_cfg,
            "--scene", "sysu_courtyard_bench",
            "--out-dir", "/tmp/unused",
            "--gpu", "1",
            "--max-views", "24",
            "--dry-run",
        ])
        plan = extract_collider_tsdf.build_plan(args)
        self.assertEqual(plan["gpu"], 1)
        self.assertEqual(plan["detected_pose_frames"], 24)
        self.assertTrue(plan["flips_handedness"])
        self.assertGreater(plan["metric_scale"], 0.1)


class TestUnityColliderContracts(unittest.TestCase):
    def test_renderer_overlay_supports_crease_edges(self):
        path = os.path.join(
            REPO_ROOT, "unity_project", "Assets", "Scripts", "Core", "GaussianSplatRenderer.cs"
        )
        with open(path, "r", encoding="utf-8") as fh:
            text = fh.read()
        self.assertIn("colliderOverlayCreaseAngle", text)
        self.assertIn("colliderOverlayHeightLimit", text)
        self.assertIn("isGeneralMesh", text)

    def test_fusion_supports_decoupled_shadow_catcher_and_snapping(self):
        path = os.path.join(
            REPO_ROOT, "unity_project", "Assets", "Scripts", "Fusion", "SceneFusionManager.cs"
        )
        with open(path, "r", encoding="utf-8") as fh:
            text = fh.read()
        self.assertIn("shadow_catcher.obj", text)
        self.assertIn("SnapToColliderSurface", text)
        self.assertIn("snapVirtualPropsToCollider", text)


if __name__ == "__main__":
    unittest.main(verbosity=2)
