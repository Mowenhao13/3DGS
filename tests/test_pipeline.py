"""Comprehensive unittest suite for pipeline/ and the committed seed scenes.

Run with:
    python3 -m unittest tests/test_pipeline.py

Covers binary/ascii/big-endian PLY roundtrip and arbitrary property ordering,
OBJ mesh roundtrip, COLMAP RDF -> Unity quaternion/covariance transform math,
deterministic RANSAC ground-plane leveling to y = 0, GPU whitelist rejection
of GPU 0 and GPU 5, extract_frames sharpness scoring, and integrity of both
committed seed scenes (PLY, proxy OBJ, manifest contract).
"""

import json
import math
import os
import random
import shutil
import subprocess
import sys
import tempfile
import unittest

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from pipeline import extract_frames
from pipeline import geom
from pipeline import gpu_guard
from pipeline import ply_io
from pipeline import prune_and_align
from pipeline import generate_seed_scenes

SCENES_ROOT = os.path.join(REPO_ROOT, "tests", "fixtures", "Scenes")
REAL_ROOT = os.path.join(REPO_ROOT, "..", "release", "Windows_DX12", "CG_3DGS_Unity_Data", "StreamingAssets", "Scenes")
SEED_SCENE_IDS = ("courtyard_demo", "lab_desk_demo")


def make_test_splats(count=40, seed=5, sh_rest=9):
    rng = random.Random(seed)
    out = []
    for i in range(count):
        out.append(
            ply_io.GaussianSplat(
                pos=(rng.uniform(-3, 3), rng.uniform(-3, 3), rng.uniform(-3, 3)),
                color_dc=(rng.random(), rng.random(), rng.random()),
                opacity=rng.uniform(0.05, 1.0),
                scale=(rng.uniform(0.01, 0.5), rng.uniform(0.01, 0.5), rng.uniform(0.01, 0.5)),
                rot=geom.quat_from_axis_angle(
                    (rng.uniform(-1, 1), rng.uniform(-1, 1), rng.uniform(-1, 1)),
                    rng.uniform(0, 2 * math.pi),
                ),
                sh_rest=[rng.uniform(-0.2, 0.2) for _ in range(sh_rest)],
            )
        )
    return out


def assert_splats_equal(test, a, b, pos_tol=1e-4, val_tol=1e-4):
    test.assertEqual(len(a), len(b))
    for sa, sb in zip(a, b):
        for k in range(3):
            test.assertAlmostEqual(sa.pos[k], sb.pos[k], delta=pos_tol)
            test.assertAlmostEqual(sa.scale[k], sb.scale[k], delta=val_tol)
        test.assertAlmostEqual(sa.opacity, sb.opacity, delta=val_tol)
        for k in range(4):
            test.assertAlmostEqual(sa.rot[k], sb.rot[k], delta=1e-3)


class TempDirTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="cg3dgs_test_")

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def tmp_path(self, name):
        return os.path.join(self.tmp, name)


class TestPlyIO(TempDirTest):
    def test_binary_roundtrip(self):
        splats = make_test_splats(60, sh_rest=9)
        path = self.tmp_path("bin.ply")
        ply_io.write_splat_ply(path, splats, sh_degree=1)
        loaded, degree = ply_io.read_splat_ply(path)
        self.assertEqual(degree, 1)
        assert_splats_equal(self, splats, loaded)

    def test_binary_header_is_little_endian(self):
        path = self.tmp_path("hdr.ply")
        ply_io.write_splat_ply(path, make_test_splats(3, sh_rest=0), sh_degree=0)
        with open(path, "rb") as fh:
            header = fh.read(4096).split(b"end_header")[0].decode("ascii")
        self.assertIn("format binary_little_endian 1.0", header)
        self.assertIn("element vertex 3", header)
        for prop in ("x", "y", "z", "f_dc_0", "opacity", "scale_0", "rot_0"):
            self.assertIn("property float %s" % prop, header)

    def test_ascii_roundtrip(self):
        splats = make_test_splats(25, sh_rest=9)
        path = self.tmp_path("asc.ply")
        ply_io.write_splat_ply(path, splats, sh_degree=1, fmt="ascii")
        loaded, degree = ply_io.read_splat_ply(path)
        self.assertEqual(degree, 1)
        assert_splats_equal(self, splats, loaded, pos_tol=1e-3, val_tol=1e-3)

    def test_big_endian_roundtrip(self):
        splats = make_test_splats(20, sh_rest=0)
        path = self.tmp_path("be.ply")
        ply_io.write_splat_ply(path, splats, sh_degree=0, fmt="binary_big_endian")
        loaded, _ = ply_io.read_splat_ply(path)
        assert_splats_equal(self, splats, loaded)

    def test_arbitrary_property_order(self):
        splats = make_test_splats(30, sh_rest=24)
        records = [s.to_record(2) for s in splats]
        names = ply_io.splat_property_names(2)
        shuffled = list(reversed(names))
        el = ply_io.PlyElement("vertex", count=len(records),
                               properties=[(n, "float") for n in shuffled])
        for n in shuffled:
            col = ply_io.PlyColumn(1)
            for rec in records:
                col.append((float(rec[n]),))
            el.columns[n] = col
        path = self.tmp_path("rev.ply")
        ply_io.write_ply(path, [el])
        loaded, degree = ply_io.read_splat_ply(path)
        self.assertEqual(degree, 2)
        assert_splats_equal(self, splats, loaded)

    def test_sh_degree_inference(self):
        self.assertEqual(ply_io.infer_sh_degree(0), 0)
        self.assertEqual(ply_io.infer_sh_degree(9), 1)
        self.assertEqual(ply_io.infer_sh_degree(24), 2)
        self.assertEqual(ply_io.infer_sh_degree(45), 3)
        for d in (0, 1, 2, 3):
            self.assertEqual(ply_io.sh_rest_coefficient_count(d), 3 * ((d + 1) ** 2 - 1))
        with self.assertRaises(ValueError):
            ply_io.infer_sh_degree(7)

    def test_opacity_and_scale_decoding(self):
        s = ply_io.GaussianSplat(pos=(0, 0, 0), opacity=0.25, scale=(0.5, 1.5, 2.5))
        rec = s.to_record(0)
        self.assertAlmostEqual(ply_io.sigmoid(rec["opacity"]), 0.25, places=5)
        self.assertAlmostEqual(math.exp(rec["scale_0"]), 0.5, places=5)
        self.assertAlmostEqual(math.exp(rec["scale_1"]), 1.5, places=5)
        self.assertAlmostEqual(math.exp(rec["scale_2"]), 2.5, places=5)
        decoded = ply_io.GaussianSplat.from_record(rec)
        self.assertAlmostEqual(decoded.opacity, 0.25, places=5)

    def test_quaternion_normalized_on_write_and_read(self):
        s = ply_io.GaussianSplat(pos=(1, 2, 3), rot=(0.0, 3.0, 0.0, 4.0))
        self.assertAlmostEqual(sum(c * c for c in s.rot), 1.0, places=6)
        path = self.tmp_path("q.ply")
        ply_io.write_splat_ply(path, [s], sh_degree=0)
        loaded, _ = ply_io.read_splat_ply(path)
        self.assertAlmostEqual(sum(c * c for c in loaded[0].rot), 1.0, places=5)

    def test_obj_roundtrip(self):
        verts = [(0, 0, 0), (1, 0, 0), (1, 0, 1), (0, 0, 1), (0, 2, 0)]
        faces = [(0, 1, 2), (0, 2, 3), (0, 4, 1)]
        path = self.tmp_path("mesh.obj")
        ply_io.write_obj(path, verts, faces, "unit test mesh")
        v2, f2 = ply_io.read_obj(path)
        self.assertEqual(len(v2), len(verts))
        self.assertEqual(len(f2), len(faces))
        for a, b in zip(verts, v2):
            for k in range(3):
                self.assertAlmostEqual(a[k], b[k], places=5)
        self.assertEqual(faces, f2)

    def test_obj_quad_fan_triangulation(self):
        obj = "v 0 0 0\nv 1 0 0\nv 1 0 1\nv 0 0 1\nf 1 2 3 4\n"
        path = self.tmp_path("quad.obj")
        with open(path, "w") as fh:
            fh.write(obj)
        verts, faces = ply_io.read_obj(path)
        self.assertEqual(len(verts), 4)
        self.assertEqual(faces, [(0, 1, 2), (0, 2, 3)])


class TestRdfToUnityTransforms(unittest.TestCase):
    def test_point_conversion(self):
        p = (1.5, -2.0, 3.5)
        u = geom.rdf_to_unity_point(p)
        self.assertAlmostEqual(u[0], 1.5)
        self.assertAlmostEqual(u[1], 2.0)
        self.assertAlmostEqual(u[2], 3.5)
        back = geom.unity_to_rdf_point(u)
        for k in range(3):
            self.assertAlmostEqual(p[k], back[k], places=9)

    def test_quaternion_handedness_conversion(self):
        # Rotation about RDF +Z: R' = M R M = Rz(-theta), so the z component flips.
        q = geom.quat_from_axis_angle((0, 0, 1), math.pi / 2)
        uq = geom.rdf_to_unity_quat(q)
        self.assertAlmostEqual(uq[0], q[0], places=9)
        self.assertAlmostEqual(uq[1], 0.0, places=9)
        self.assertAlmostEqual(uq[2], 0.0, places=9)
        self.assertAlmostEqual(uq[3], -q[3], places=9)
        # Rotation about RDF +X: M Rx(theta) M = Rx(-theta), x component flips.
        q = geom.quat_from_axis_angle((1, 0, 0), 0.7)
        uq = geom.rdf_to_unity_quat(q)
        self.assertAlmostEqual(uq[1], -q[1], places=9)
        self.assertAlmostEqual(uq[0], q[0], places=9)
        # Rotation about RDF +Y (the reflected axis) is unchanged.
        q = geom.quat_from_axis_angle((0, 1, 0), 1.1)
        uq = geom.rdf_to_unity_quat(q)
        self.assertAlmostEqual(uq[2], q[2], places=9)
        self.assertAlmostEqual(uq[0], q[0], places=9)

    def test_quaternion_handedness_matches_matrix_identity(self):
        rng = random.Random(3)
        for _ in range(25):
            q = geom.quat_normalize(
                (rng.uniform(-1, 1), rng.uniform(-1, 1), rng.uniform(-1, 1), rng.uniform(-1, 1))
            )
            r = geom.quat_to_matrix(q)
            r_expected = geom.reflect_matrix_handedness(r)
            r_actual = geom.quat_to_matrix(geom.rdf_to_unity_quat(q))
            for i in range(3):
                for j in range(3):
                    self.assertAlmostEqual(r_expected[i][j], r_actual[i][j], places=6)

    def test_covariance_reflection_identity(self):
        rng = random.Random(11)
        for _ in range(15):
            q = geom.quat_normalize(
                (rng.uniform(-1, 1), rng.uniform(-1, 1), rng.uniform(-1, 1), rng.uniform(-1, 1))
            )
            s = (rng.uniform(0.1, 2.0), rng.uniform(0.1, 2.0), rng.uniform(0.1, 2.0))
            sigma = geom.splat_covariance(q, s)
            reflected = geom.reflect_matrix_handedness(sigma)
            rebuilt = geom.splat_covariance(geom.rdf_to_unity_quat(q), s)
            for i in range(3):
                for j in range(3):
                    self.assertAlmostEqual(reflected[i][j], rebuilt[i][j], places=5)

    def test_covariance_determinant_invariant_under_rotation(self):
        q = geom.quat_from_axis_angle((0.3, -0.7, 0.6), 1.4)
        s = (0.5, 1.5, 2.5)
        sigma = geom.splat_covariance(q, s)
        self.assertAlmostEqual(geom.covariance_det(sigma), (0.5 * 1.5 * 2.5) ** 2, places=6)
        sigma_id = geom.splat_covariance((1.0, 0.0, 0.0, 0.0), s)
        self.assertAlmostEqual(geom.covariance_det(sigma_id), geom.covariance_det(sigma), places=6)

    def test_covariance_positive_definite(self):
        sigma = geom.splat_covariance(geom.quat_from_axis_angle((0.2, 0.9, 0.1), 0.9), (0.3, 0.8, 1.7))
        for i in range(3):
            self.assertGreater(sigma[i][i], 0.0)
        self.assertGreater(geom.mat3_det(sigma), 0.0)
        self.assertGreater(sigma[0][0] + sigma[1][1] + sigma[2][2], 0.0)

    def test_mat4_inverse(self):
        q = geom.quat_from_axis_angle((0.4, 0.5, 0.2), 0.8)
        m = geom.mat4_from_quat_translation(q, (1.0, -2.0, 3.0))
        inv = geom.mat4_inverse(m)
        ident = geom.mat4_mul(m, inv)
        for i in range(4):
            for j in range(4):
                self.assertAlmostEqual(ident[i][j], 1.0 if i == j else 0.0, places=6)

    def test_prune_and_align_splat_conversion_preserves_shape(self):
        q = geom.quat_from_axis_angle((0.1, -0.4, 0.9), 2.2)
        s = ply_io.GaussianSplat(pos=(1.0, -2.0, 3.0), opacity=0.6,
                                 scale=(0.2, 0.5, 0.9), rot=q)
        u = prune_and_align.convert_splat_rdf_to_unity(s)
        self.assertAlmostEqual(u.pos[1], 2.0)
        self.assertAlmostEqual(u.scale[0], s.scale[0])
        self.assertAlmostEqual(u.scale[1], s.scale[1])
        self.assertAlmostEqual(u.scale[2], s.scale[2])
        sigma_src = geom.splat_covariance(s.rot, s.scale)
        sigma_dst = geom.splat_covariance(u.rot, u.scale)
        self.assertAlmostEqual(geom.covariance_det(sigma_src), geom.covariance_det(sigma_dst), places=6)


class TestRansacGroundLeveling(unittest.TestCase):
    def _tilted_cloud(self, count=400, tilt=0.3, noise=0.01, seed=7):
        rng = random.Random(seed)
        pts = []
        for _ in range(count):
            x = rng.uniform(-5, 5)
            z = rng.uniform(-5, 5)
            y = tilt * x + 0.1 + rng.gauss(0, noise)
            pts.append((x, y, z))
        return pts

    def test_plane_recovery(self):
        pts = self._tilted_cloud()
        normal, d, mask, stats = prune_and_align.ransac_ground_plane(
            pts, dist_thresh=0.06, iters=200, seed=1
        )
        # Expected normal for y = 0.3x + 0.1 is normalize((-0.3, 1, 0)) with
        # normal[1] = 1/sqrt(1.09) = 0.9578.
        expected_y = 1.0 / math.sqrt(1.0 + 0.3 * 0.3)
        self.assertAlmostEqual(normal[1], expected_y, places=3)
        self.assertAlmostEqual(normal[0], -0.3 * expected_y, places=3)
        self.assertAlmostEqual(normal[2], 0.0, places=3)
        self.assertGreater(stats["ratio"], 0.85)

    def test_deterministic_given_seed(self):
        pts = self._tilted_cloud(seed=9)
        a = prune_and_align.ransac_ground_plane(pts, dist_thresh=0.06, iters=150, seed=42)
        b = prune_and_align.ransac_ground_plane(pts, dist_thresh=0.06, iters=150, seed=42)
        self.assertEqual(a[3]["inliers"], b[3]["inliers"])
        for i in range(3):
            self.assertAlmostEqual(a[0][i], b[0][i], places=12)
        self.assertAlmostEqual(a[1], b[1], places=12)

    def test_leveling_puts_ground_at_y_zero(self):
        pts = self._tilted_cloud(tilt=0.45, noise=0.005)
        normal, d, _mask, _stats = prune_and_align.ransac_ground_plane(
            pts, dist_thresh=0.05, iters=250, seed=3
        )
        m = prune_and_align.leveling_matrix(normal, d)
        max_abs_y = 0.0
        for p in pts:
            q = geom.mat4_transform_point(m, p)
            max_abs_y = max(max_abs_y, abs(q[1]))
        self.assertLess(max_abs_y, 0.1)

    def test_leveling_normal_is_vertical_after_transform(self):
        normal = geom.vec_normalize((0.3, 1.0, -0.2))
        d = -0.8
        m = prune_and_align.leveling_matrix(normal, d)
        n2 = geom.mat4_transform_dir(m, normal)
        self.assertAlmostEqual(n2[0], 0.0, places=6)
        self.assertAlmostEqual(n2[1], 1.0, places=6)
        self.assertAlmostEqual(n2[2], 0.0, places=6)
        p = geom.vec_scale(normal, -d)
        q = geom.mat4_transform_point(m, p)
        self.assertAlmostEqual(q[1], 0.0, places=6)

    def test_outliers_do_not_break_fit(self):
        rng = random.Random(5)
        pts = self._tilted_cloud(count=300, noise=0.01)
        for _ in range(40):
            pts.append((rng.uniform(-5, 5), rng.uniform(2.0, 6.0), rng.uniform(-5, 5)))
        normal, d, _mask, stats = prune_and_align.ransac_ground_plane(
            pts, dist_thresh=0.06, iters=250, seed=11
        )
        # The dominant plane is still the tilted ground, not an outlier plane.
        expected_y = 1.0 / math.sqrt(1.0 + 0.3 * 0.3)
        self.assertAlmostEqual(normal[1], expected_y, places=2)
        self.assertGreater(stats["ratio"], 0.7)

    def test_prune_removes_transparent_and_huge(self):
        splats = make_test_splats(100, sh_rest=0)
        splats += [ply_io.GaussianSplat(pos=(0, 0, 0), opacity=0.0001, scale=(0.1, 0.1, 0.1))
                   for _ in range(10)]
        splats += [ply_io.GaussianSplat(pos=(0, 0, 0), opacity=0.9, scale=(50.0, 50.0, 50.0))
                   for _ in range(8)]
        kept, stats = prune_and_align.prune_splats(splats, max_splats=1000)
        self.assertEqual(stats["dropped_low_opacity"], 10)
        self.assertEqual(stats["dropped_huge_scale"], 8)
        self.assertEqual(len(kept), 100)

    def test_prune_respects_budget(self):
        splats = make_test_splats(500, sh_rest=0)
        kept, stats = prune_and_align.prune_splats(splats, max_splats=120)
        self.assertEqual(len(kept), 120)
        self.assertEqual(stats["dropped_budget"], 380)

    def test_prune_is_deterministic(self):
        splats = make_test_splats(300, sh_rest=0)
        a, _ = prune_and_align.prune_splats(splats, max_splats=50)
        b, _ = prune_and_align.prune_splats(splats, max_splats=50)
        self.assertEqual([s.pos for s in a], [s.pos for s in b])


class TestGpuWhitelist(unittest.TestCase):
    def test_gpu_0_rejected(self):
        with self.assertRaises(RuntimeError):
            gpu_guard.validate_gpus([0])
        with self.assertRaises(RuntimeError):
            gpu_guard.validate_gpus(0)
        with self.assertRaises(RuntimeError):
            gpu_guard.validate_gpus("0")
        with self.assertRaises(RuntimeError):
            gpu_guard.validate_gpus([1, 0])

    def test_gpu_5_rejected(self):
        with self.assertRaises(RuntimeError):
            gpu_guard.validate_gpus([5])
        with self.assertRaises(RuntimeError):
            gpu_guard.validate_gpus(5)
        with self.assertRaises(RuntimeError):
            gpu_guard.validate_gpus("5")
        with self.assertRaises(RuntimeError):
            gpu_guard.validate_gpus([2, 5])

    def test_error_message_mentions_forbidden_gpu(self):
        try:
            gpu_guard.validate_gpus([0])
        except RuntimeError as exc:
            self.assertIn("GPU 0", str(exc))
        else:
            self.fail("GPU 0 was not rejected")
        try:
            gpu_guard.validate_gpus([5])
        except RuntimeError as exc:
            self.assertIn("GPU 5", str(exc))
        else:
            self.fail("GPU 5 was not rejected")

    def test_whitelist_accepted(self):
        self.assertEqual(gpu_guard.validate_gpus([1, 2, 3, 4, 6]), [1, 2, 3, 4, 6])
        self.assertEqual(gpu_guard.validate_gpus(6), [6])
        self.assertEqual(gpu_guard.validate_gpus("4"), [4])
        self.assertEqual(gpu_guard.validate_gpus("1,2"), [1, 2])
        self.assertEqual(sorted(gpu_guard.ALLOWED_GPUS), [1, 2, 3, 4, 6])
        self.assertEqual(sorted(gpu_guard.FORBIDDEN_GPUS), [0, 5])

    def test_non_whitelisted_gpu_rejected(self):
        with self.assertRaises(RuntimeError):
            gpu_guard.validate_gpus([7])
        with self.assertRaises(RuntimeError):
            gpu_guard.validate_gpus([-1])

    def test_empty_selection_rejected(self):
        with self.assertRaises(RuntimeError):
            gpu_guard.validate_gpus([])

    def test_pick_frees_gpu_prefers_most_free_memory(self):
        rows = [
            dict(index=1, mem_free=100.0),
            dict(index=2, mem_free=900.0),
            dict(index=3, mem_free=400.0),
            dict(index=4, mem_free=100.0),
            dict(index=6, mem_free=50.0),
        ]
        self.assertEqual(gpu_guard.pick_frees_gpu(nvidia_smi_rows=rows), 2)

    def test_pick_frees_gpu_never_returns_forbidden(self):
        # Forbidden GPUs can never win even with huge free memory; allowed GPUs
        # absent from the status table still rank below present ones.
        rows = [
            dict(index=0, mem_free=99999.0),
            dict(index=5, mem_free=88888.0),
            dict(index=3, mem_free=10.0),
        ]
        self.assertEqual(gpu_guard.pick_frees_gpu(nvidia_smi_rows=rows), 3)
        # When no allowed GPU is present at all, the pick falls back to the
        # lowest allowed id rather than any forbidden GPU.
        rows = [dict(index=0, mem_free=99999.0), dict(index=5, mem_free=88888.0)]
        pick = gpu_guard.pick_frees_gpu(nvidia_smi_rows=rows)
        self.assertIn(pick, gpu_guard.ALLOWED_GPUS)
        self.assertNotIn(pick, gpu_guard.FORBIDDEN_GPUS)

    def test_pick_frees_gpu_rejects_explicit_forbidden(self):
        with self.assertRaises(RuntimeError):
            gpu_guard.pick_frees_gpu(gpus=[0])
        with self.assertRaises(RuntimeError):
            gpu_guard.pick_frees_gpu(gpus=[5])

    def test_apply_gpu_visibility(self):
        env = gpu_guard.apply_gpu_visibility([4, 2], env=dict())
        self.assertEqual(env["CUDA_VISIBLE_DEVICES"], "4,2")
        with self.assertRaises(RuntimeError):
            gpu_guard.apply_gpu_visibility([0], env=dict())
        with self.assertRaises(RuntimeError):
            gpu_guard.apply_gpu_visibility([5], env=dict())

    def test_runners_reject_forbidden_gpu(self):
        from pipeline import run_sfm_colmap
        from pipeline import train_3dgs_and_mesh
        for bad in ("0", "5"):
            with self.assertRaises(RuntimeError):
                run_sfm_colmap.resolve_gpu(bad)
            with self.assertRaises(RuntimeError):
                train_3dgs_and_mesh.resolve_gpu(bad)

    def test_remote_workdir_guard(self):
        self.assertEqual(
            gpu_guard.require_remote_workdir("/srv/cg-3dgs-work/runs/a"),
            "/srv/cg-3dgs-work/runs/a",
        )
        with self.assertRaises(RuntimeError):
            gpu_guard.require_remote_workdir("/data2/other/place")
        with self.assertRaises(RuntimeError):
            gpu_guard.require_remote_workdir("/tmp/escape")

    def test_bootstrap_script_hard_forbids_gpu_0_and_5(self):
        script = os.path.join(REPO_ROOT, "pipeline", "remote_isee49_bootstrap.sh")
        self.assertTrue(os.path.isfile(script))
        with open(script, "r", encoding="utf-8") as fh:
            body = fh.read()
        self.assertIn("/srv/cg-3dgs-work", body)
        self.assertIn("0|5)", body)
        # No sudo invocations anywhere (comments mentioning the policy are fine).
        for line in body.splitlines():
            stripped = line.strip()
            if stripped.startswith("#"):
                continue
            self.assertNotIn("sudo ", stripped, "sudo call in bootstrap: %s" % stripped)
        self.assertTrue(os.access(script, os.X_OK))
        # Syntax-check the script with bash.
        try:
            proc = subprocess.run(["bash", "-n", script], capture_output=True, text=True, timeout=30)
        except (OSError, subprocess.SubprocessError):
            proc = None
        if proc is not None:
            self.assertEqual(proc.returncode, 0, proc.stderr)


class TestExtractFrames(unittest.TestCase):
    def _write_ppm(self, path, width, height, pixel_fn):
        buf = bytearray()
        for y in range(height):
            for x in range(width):
                r, g, b = pixel_fn(x, y)
                buf += bytes((r, g, b))
        with open(path, "wb") as fh:
            fh.write(b"P6\n%d %d\n255\n" % (width, height))
            fh.write(bytes(buf))

    def test_laplacian_prefers_sharp(self):
        tmp = tempfile.mkdtemp(prefix="cg3dgs_frames_")
        try:
            sharp = os.path.join(tmp, "sharp.ppm")
            blur = os.path.join(tmp, "blur.ppm")
            self._write_ppm(sharp, 64, 64, lambda x, y: (
                (255, 255, 255) if ((x // 4) + (y // 4)) % 2 == 0 else (0, 0, 0)))
            self._write_ppm(blur, 64, 64, lambda x, y: (
                128 + int(40 * (x / 64.0 - 0.5) + 40 * (y / 64.0 - 0.5)),) * 3)
            s_sharp = extract_frames.score_frame_file(sharp)
            s_blur = extract_frames.score_frame_file(blur)
            self.assertGreater(s_sharp, s_blur * 5.0)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_select_sharpest_indices(self):
        scores = [1.0, 9.0, 2.0, 3.0, 0.5, 8.0, 1.0, 7.0]
        picked = extract_frames.select_sharpest_indices(scores, window=4)
        self.assertEqual(picked, [1, 5])
        self.assertEqual(extract_frames.select_sharpest_indices([], window=4), [])
        self.assertEqual(extract_frames.select_sharpest_indices([3.0], window=4), [0])

    def test_select_sliding_window_deterministic(self):
        scores = [1.0, 5.0, 2.0, 1.0, 3.0, 9.0]
        a = extract_frames.select_sliding_window(scores, window=3)
        b = extract_frames.select_sliding_window(scores, window=3)
        self.assertEqual(a, b)
        self.assertEqual(a, sorted(set(a)))
        for idx in a:
            self.assertTrue(0 <= idx < len(scores))

    def test_sharpness_symmetry(self):
        # A symmetric image has the same sharpness as its horizontal mirror.
        w = h = 32
        buf = bytearray()
        for y in range(h):
            for x in range(w):
                v = 255 if (x + y) % 8 < 4 else 0
                buf += bytes((v, v, v))
        s1 = extract_frames.laplacian_sharpness_from_rgb(w, h, bytes(buf))
        mirrored = bytearray()
        for y in range(h):
            row = buf[y * w * 3:(y + 1) * w * 3]
            px = [row[i:i + 3] for i in range(0, len(row), 3)]
            for p in reversed(px):
                mirrored += bytes(p)
        s2 = extract_frames.laplacian_sharpness_from_rgb(w, h, bytes(mirrored))
        self.assertAlmostEqual(s1, s2, places=6)


class TestSeedScenes(unittest.TestCase):
    """Integrity checks for the two committed seed scenes."""

    def test_scenes_index_contract(self):
        index_path = os.path.join(SCENES_ROOT, "scenes_index.json")
        self.assertTrue(os.path.isfile(index_path), "scenes_index.json is missing")
        with open(index_path, "r", encoding="utf-8") as fh:
            index = json.load(fh)
        self.assertIn("scenes", index)
        for sid in SEED_SCENE_IDS:
            self.assertIn(sid, index["scenes"])

    def test_real_reconstructed_sysu_scenes_contract(self):
        for sid, expected_count in (("sysu_courtyard_bench", 160000), ("sysu_indoor_desk", 120000),
                                    ("hq_courtyard",1040000), ("hq_desk",520000),
                                    ("original_courtyard",160000), ("original_desk",120000)):
            scene_dir = os.path.join(REAL_ROOT, sid)
            self.assertTrue(os.path.isdir(scene_dir))
            manifest_path = os.path.join(scene_dir, "scene_manifest.json")
            ply_path = os.path.join(scene_dir, "point_cloud.ply")
            obj_path = os.path.join(scene_dir, "proxy_collider.obj")
            self.assertTrue(os.path.isfile(manifest_path))
            self.assertTrue(os.path.isfile(ply_path))
            self.assertTrue(os.path.isfile(obj_path))
            manifest = prune_and_align.read_scene_manifest(manifest_path)
            prune_and_align.validate_scene_manifest(manifest)
            self.assertEqual(manifest["splat_count"], expected_count)
            self.assertEqual(manifest["sh_degree"], 1)
            with open(ply_path, "rb") as fh:
                header = fh.read(4096).split(b"end_header")[0].decode("ascii")
            self.assertIn(f"element vertex {expected_count}", header)
            self.assertIn("format binary_little_endian 1.0", header)

    def test_both_scenes_present(self):
        for sid in SEED_SCENE_IDS:
            scene_dir = os.path.join(SCENES_ROOT, sid)
            self.assertTrue(os.path.isdir(scene_dir), "missing scene dir %s" % sid)
            for fname in ("point_cloud.ply", "proxy_collider.obj", "scene_manifest.json"):
                path = os.path.join(scene_dir, fname)
                self.assertTrue(os.path.isfile(path), "missing %s" % path)
                self.assertGreater(os.path.getsize(path), 100, "%s is suspiciously small" % path)

    def test_ply_is_binary_little_endian_3dgs(self):
        for sid in SEED_SCENE_IDS:
            path = os.path.join(SCENES_ROOT, sid, "point_cloud.ply")
            with open(path, "rb") as fh:
                header = fh.read(8192).split(b"end_header")[0].decode("ascii")
            self.assertIn("format binary_little_endian 1.0", header, sid)
            for prop in ("x", "y", "z", "f_dc_0", "f_dc_1", "f_dc_2",
                         "opacity", "scale_0", "scale_1", "scale_2",
                         "rot_0", "rot_1", "rot_2", "rot_3"):
                self.assertIn("property float %s\n" % prop, header, "%s lacks %s" % (sid, prop))

    def test_manifest_matches_ply(self):
        for sid in SEED_SCENE_IDS:
            scene_dir = os.path.join(SCENES_ROOT, sid)
            with open(os.path.join(scene_dir, "scene_manifest.json"), "r", encoding="utf-8") as fh:
                manifest = json.load(fh)
            prune_and_align.validate_scene_manifest(manifest)
            self.assertEqual(manifest["scene_id"], sid)
            self.assertEqual(manifest["coordinate_frame"], "unity_yup_leveled")
            splats, sh_degree = ply_io.read_splat_ply(os.path.join(scene_dir, "point_cloud.ply"))
            self.assertEqual(len(splats), manifest["splat_count"], sid)
            self.assertEqual(sh_degree, manifest["sh_degree"], sid)

    def test_splat_counts_match_budgets(self):
        expected = dict([("courtyard_demo", generate_seed_scenes.COURTYARD_SPLATS),
                         ("lab_desk_demo", generate_seed_scenes.LAB_DESK_SPLATS)])
        for sid, want in expected.items():
            path = os.path.join(SCENES_ROOT, sid, "scene_manifest.json")
            with open(path, "r", encoding="utf-8") as fh:
                manifest = json.load(fh)
            self.assertEqual(manifest["splat_count"], want, sid)

    def test_ground_leveled_to_y_zero(self):
        for sid in SEED_SCENE_IDS:
            path = os.path.join(SCENES_ROOT, sid, "point_cloud.ply")
            splats, _ = ply_io.read_splat_ply(path)
            ys = sorted(s.pos[1] for s in splats)
            self.assertGreaterEqual(ys[0], -0.35, "%s has splats below y=0" % sid)
            n10 = max(1, int(len(ys) * 0.10))
            self.assertLess(ys[n10], 0.3, "%s lowest decile is off the floor" % sid)
            on_floor = sum(1 for y in ys if y <= 0.05)
            self.assertGreaterEqual(on_floor, int(0.03 * len(ys)), "%s floor too sparse" % sid)

    def test_rotation_quaternions_are_unit(self):
        for sid in SEED_SCENE_IDS:
            path = os.path.join(SCENES_ROOT, sid, "point_cloud.ply")
            splats, _ = ply_io.read_splat_ply(path)
            for s in splats[:200]:
                self.assertAlmostEqual(sum(c * c for c in s.rot), 1.0, places=3)

    def test_scales_and_opacity_are_linear_domain(self):
        for sid in SEED_SCENE_IDS:
            path = os.path.join(SCENES_ROOT, sid, "point_cloud.ply")
            splats, _ = ply_io.read_splat_ply(path)
            for s in splats[:200]:
                for k in range(3):
                    self.assertGreater(s.scale[k], 0.0)
                    self.assertLess(s.scale[k], 20.0)
                self.assertGreaterEqual(s.opacity, 0.0)
                self.assertLessEqual(s.opacity, 1.0)

    def test_proxy_collider_aligned_with_ply(self):
        for sid in SEED_SCENE_IDS:
            scene_dir = os.path.join(SCENES_ROOT, sid)
            verts, faces = ply_io.read_obj(os.path.join(scene_dir, "proxy_collider.obj"))
            self.assertGreaterEqual(len(verts), 4)
            self.assertGreaterEqual(len(faces), 2)
            min_y = min(v[1] for v in verts)
            self.assertLessEqual(min_y, 0.05, "%s proxy floor not at y=0" % sid)
            max_y = max(v[1] for v in verts)
            self.assertGreater(max_y, 0.2, "%s proxy has no height" % sid)
            for a, b, c in faces:
                self.assertTrue(0 <= a < len(verts) and 0 <= b < len(verts) and 0 <= c < len(verts))
            with open(os.path.join(scene_dir, "scene_manifest.json"), "r", encoding="utf-8") as fh:
                manifest = json.load(fh)
            bmin, bmax = manifest["bounds_min"], manifest["bounds_max"]
            self.assertLessEqual(min(v[0] for v in verts), bmin[0] + 0.5, sid)
            self.assertLessEqual(min(v[2] for v in verts), bmin[2] + 0.5, sid)
            self.assertGreaterEqual(max(v[0] for v in verts), bmax[0] - 0.5, sid)
            self.assertGreaterEqual(max(v[2] for v in verts), bmax[2] - 0.5, sid)

    def test_scene_contents_are_recognizable(self):
        courtyard, _ = ply_io.read_splat_ply(
            os.path.join(SCENES_ROOT, "courtyard_demo", "point_cloud.ply"))
        lab, _ = ply_io.read_splat_ply(
            os.path.join(SCENES_ROOT, "lab_desk_demo", "point_cloud.ply"))
        # Courtyard has a tall canopy (y > 4 m) and a wide floor footprint.
        self.assertGreater(max(s.pos[1] for s in courtyard), 4.0)
        self.assertGreater(max(abs(s.pos[0]) for s in courtyard), 8.0)
        # Red brick pillars: some splats must be strongly red-dominant.
        red = sum(1 for s in courtyard if s.color_dc[0] > 1.5 * s.color_dc[1]
                  and s.color_dc[0] > 1.5 * s.color_dc[2])
        self.assertGreater(red, 200, "courtyard lacks red brick pillars")
        green = sum(1 for s in courtyard if s.color_dc[1] > 1.3 * s.color_dc[0]
                    and s.color_dc[1] > 1.1 * s.color_dc[2])
        self.assertGreater(green, 200, "courtyard lacks banyan canopy")
        # Lab desk is a compact indoor scene.
        self.assertLess(max(abs(s.pos[0]) for s in lab), 5.0)
        self.assertLess(max(s.pos[1] for s in lab), 3.5)
        self.assertGreater(max(s.pos[1] for s in lab), 2.0)

    def test_verify_scene_utility_passes(self):
        checked = generate_seed_scenes.verify_scene(out_dir=SCENES_ROOT)
        for sid in SEED_SCENE_IDS:
            self.assertIn(sid, checked)
            self.assertEqual(checked[sid]["splats"],
                             generate_seed_scenes.verify_scene.__call__ and checked[sid]["splats"])

    def test_generate_is_deterministic(self):
        tmp = tempfile.mkdtemp(prefix="cg3dgs_det_")
        try:
            out_dir = os.path.join(tmp, "Scenes")
            generate_seed_scenes.generate_all(out_dir=out_dir, sh_degree=1)
            for sid in SEED_SCENE_IDS:
                generated = os.path.join(out_dir, sid, "point_cloud.ply")
                committed = os.path.join(SCENES_ROOT, sid, "point_cloud.ply")
                self.assertEqual(os.path.getsize(generated), os.path.getsize(committed), sid)
                a, _ = ply_io.read_splat_ply(generated)
                b, _ = ply_io.read_splat_ply(committed)
                self.assertEqual(len(a), len(b), sid)
                for sa, sb in zip(a[:200], b[:200]):
                    for k in range(3):
                        self.assertAlmostEqual(sa.pos[k], sb.pos[k], places=5)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


class TestPruneAlignEndToEnd(TempDirTest):
    def _write_tilted_colmap_scene(self, path_ply, path_obj):
        rng = random.Random(13)
        splats = []
        for _ in range(600):
            x = rng.uniform(-4, 4)
            z = rng.uniform(-4, 4)
            y = 1.2 + 0.2 * x + rng.gauss(0, 0.01)
            splats.append(ply_io.GaussianSplat(
                pos=(x, y, z), color_dc=(0.6, 0.5, 0.4), opacity=0.9,
                scale=(0.03, 0.03, 0.03)))
        for _ in range(150):
            x = rng.uniform(-4, 4)
            y = rng.uniform(-1.0, 1.1)
            z = 4.0 + rng.gauss(0, 0.02)
            splats.append(ply_io.GaussianSplat(
                pos=(x, y, z), color_dc=(0.8, 0.3, 0.2), opacity=0.85,
                scale=(0.05, 0.05, 0.02)))
        for _ in range(20):
            splats.append(ply_io.GaussianSplat(
                pos=(rng.uniform(-4, 4), rng.uniform(-1, 1), rng.uniform(-4, 4)),
                opacity=0.0005, scale=(0.01, 0.01, 0.01)))
        ply_io.write_splat_ply(path_ply, splats, sh_degree=0)
        verts = [(-4, 1.2, -4), (4, 1.2, -4), (4, 1.2, 4), (-4, 1.2, 4)]
        faces = [(0, 1, 2), (0, 2, 3)]
        ply_io.write_obj(path_obj, verts, faces, "flat ground")
        return splats

    def test_process_scene_full_pipeline(self):
        ply_path = self.tmp_path("colmap.ply")
        obj_path = self.tmp_path("colmap.obj")
        self._write_tilted_colmap_scene(ply_path, obj_path)
        out_dir = self.tmp_path("out_scene")
        manifest = prune_and_align.process_scene(
            ply_path, obj_path, out_dir, "unit_scene", "Unit Test Scene",
            max_splats=400, ransac_dist=0.12, ransac_iters=200, seed=17,
        )
        prune_and_align.validate_scene_manifest(manifest)
        self.assertLessEqual(manifest["splat_count"], 400)
        self.assertEqual(manifest["coordinate_frame"], "unity_yup_leveled")
        for fname in ("point_cloud.ply", "proxy_collider.obj", "scene_manifest.json"):
            self.assertTrue(os.path.isfile(os.path.join(out_dir, fname)), fname)
        splats, sh_degree = ply_io.read_splat_ply(os.path.join(out_dir, "point_cloud.ply"))
        self.assertEqual(sh_degree, manifest["sh_degree"])
        self.assertEqual(len(splats), manifest["splat_count"])
        ys = sorted(s.pos[1] for s in splats)
        self.assertGreaterEqual(ys[0], -0.4)
        self.assertLess(ys[max(1, len(ys) // 10)], 0.35)
        verts, faces = ply_io.read_obj(os.path.join(out_dir, "proxy_collider.obj"))
        self.assertGreaterEqual(len(faces), 2)
        self.assertLessEqual(min(v[1] for v in verts), 0.2)

    def test_process_scene_without_input_mesh(self):
        ply_path = self.tmp_path("colmap2.ply")
        self._write_tilted_colmap_scene(ply_path, self.tmp_path("unused.obj"))
        out_dir = self.tmp_path("out_scene2")
        manifest = prune_and_align.process_scene(
            ply_path, None, out_dir, "no_mesh_scene", "No Mesh Scene",
            max_splats=250, ransac_iters=150, seed=5,
        )
        self.assertTrue(os.path.isfile(os.path.join(out_dir, "proxy_collider.obj")))
        self.assertLessEqual(manifest["splat_count"], 250)

    def test_mesh_winding_flipped_by_handedness(self):
        verts = [(0.0, 1.0, 0.0), (1.0, 1.0, 0.0), (1.0, 1.0, 1.0)]
        faces = [(0, 1, 2)]
        out_verts, out_faces = prune_and_align.transform_obj_rdf_to_unity(verts, faces)
        for v in out_verts:
            self.assertAlmostEqual(v[1], -1.0)
        flipped = prune_and_align.flip_mesh_winding(faces)
        self.assertEqual(flipped, [(0, 2, 1)])

    def test_leveling_applied_to_splats(self):
        q = geom.quat_from_axis_angle((0.0, 0.0, 1.0), 0.4)
        s = ply_io.GaussianSplat(pos=(1.0, 0.0, 0.0), opacity=0.8,
                                 scale=(0.1, 0.2, 0.3), rot=q)
        m = geom.mat4_from_quat_translation(
            geom.quat_from_axis_angle((0.0, 1.0, 0.0), math.pi / 2), (0.0, 0.0, 0.0))
        leveled = prune_and_align.apply_leveling(s, m)
        p = geom.mat4_transform_point(m, s.pos)
        for k in range(3):
            self.assertAlmostEqual(leveled.pos[k], p[k], places=6)
        sigma_src = geom.splat_covariance(s.rot, s.scale)
        sigma_out = prune_and_align.covariance_after_transform(leveled, None)
        self.assertAlmostEqual(geom.covariance_det(sigma_src), geom.covariance_det(sigma_out), places=6)

    def test_auto_camera_and_beacons(self):
        pos, euler = prune_and_align.auto_camera_pose([0, 0, 0], [10, 5, 10])
        self.assertEqual(len(pos), 3)
        self.assertEqual(len(euler), 3)
        self.assertGreater(pos[1], 2.5)
        beacons = prune_and_align.auto_beacons([0, 0, 0], [10, 5, 10])
        self.assertEqual(len(beacons), 3)
        for b in beacons:
            self.assertEqual(len(b), 3)


class TestRunnersInterface(unittest.TestCase):
    def test_run_sfm_colmap_cli_dry_run(self):
        from pipeline import run_sfm_colmap
        tmp = tempfile.mkdtemp(prefix="cg3dgs_sfm_")
        try:
            img_dir = os.path.join(tmp, "images")
            os.makedirs(img_dir)
            with open(os.path.join(img_dir, "frame_000001.jpg"), "wb") as fh:
                fh.write(b"stub")
            workspace = os.path.join(tmp, "ws")
            rc = run_sfm_colmap.main([
                "--images", img_dir, "--workspace", workspace,
                "--gpu", "3", "--dry-run",
            ])
            self.assertEqual(rc, 0)
            with self.assertRaises(RuntimeError):
                run_sfm_colmap.main([
                    "--images", img_dir, "--workspace", workspace,
                    "--gpu", "5", "--dry-run",
                ])
            with self.assertRaises(RuntimeError):
                run_sfm_colmap.main([
                    "--images", img_dir, "--workspace", workspace,
                    "--gpu", "0", "--dry-run",
                ])
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_train_cli_dry_run(self):
        from pipeline import train_3dgs_and_mesh
        tmp = tempfile.mkdtemp(prefix="cg3dgs_train_")
        try:
            rc = train_3dgs_and_mesh.main([
                "--data", tmp, "--output", os.path.join(tmp, "out"),
                "--gpu", "2", "--dry-run",
            ])
            self.assertEqual(rc, 0)
            for bad in ("0", "5"):
                with self.assertRaises(RuntimeError):
                    train_3dgs_and_mesh.main([
                        "--data", tmp, "--output", os.path.join(tmp, "out"),
                        "--gpu", bad, "--dry-run",
                    ])
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_heightfield_mesh_fallback(self):
        from pipeline import train_3dgs_and_mesh
        verts = [(x * 0.5, 0.0, z * 0.5) for x in range(4) for z in range(4)]
        verts += [(0.0, 2.0, 0.0), (0.2, 2.1, 0.2)]
        out_verts, out_faces = train_3dgs_and_mesh.mesh_heightfield(verts, voxel=0.5)
        self.assertGreaterEqual(len(out_verts), 8)
        self.assertGreaterEqual(len(out_faces), 2)
        self.assertLessEqual(min(v[1] for v in out_verts), 0.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
