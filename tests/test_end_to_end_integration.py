"""End-to-end integration audit for the CG3DGS SYSU Topic 8 project.

Verifies that the three development tracks (T1 pipeline + StreamingAssets seed scenes,
T2 ProjectSettings + Shaders + Core, T3 Interaction/Fusion/Gameplay/Perf/Editor) actually
fit together, and that the T4 CLI automation and documentation deliverables are complete.

Run with: ``python3 -m unittest tests/test_end_to_end_integration.py``
"""

import json
import os
import re
import subprocess
import sys
import unittest

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPTS_ROOT = os.path.join(REPO_ROOT, "unity_project", "Assets", "Scripts")
SHADERS_ROOT = os.path.join(REPO_ROOT, "unity_project", "Assets", "Resources", "Shaders")

# Built from chr() codes so this test file itself never contains literal emoji characters.
EMOJI_RE = re.compile(
    "["
    + chr(0x1F000) + "-" + chr(0x1FAFF)
    + chr(0x2600) + "-" + chr(0x27BF)
    + chr(0x1F1E6) + "-" + chr(0x1F1FF)
    + chr(0x1F3FB) + "-" + chr(0x1F3FF)
    + chr(0x2705) + chr(0x274C) + chr(0x2764)
    + "]"
)


def read(*parts):
    path = os.path.join(REPO_ROOT, *parts)
    with open(path, "r", encoding="utf-8") as handle:
        return handle.read()


def read_script(*parts):
    return read("unity_project", "Assets", "Scripts", *parts)


def script_path(*parts):
    return os.path.join(SCRIPTS_ROOT, *parts)


def all_script_texts():
    """Yield (relative_path, text) for every C# file under Assets/Scripts."""
    result = []
    for dirpath, _dirnames, filenames in os.walk(SCRIPTS_ROOT):
        for name in sorted(filenames):
            if not name.endswith(".cs"):
                continue
            full = os.path.join(dirpath, name)
            rel = os.path.relpath(full, SCRIPTS_ROOT)
            with open(full, "r", encoding="utf-8") as handle:
                result.append((rel, handle.read()))
    return result


class CrossTrackSymbolConsistencyTests(unittest.TestCase):
    """Every CG3DGS.Core symbol used by Fusion/Interaction/Gameplay/Perf/Editor must exist."""

    def test_core_api_surface_used_by_t3_exists(self):
        core = read_script("Core", "GaussianSplatRenderer.cs")
        loader = read_script("Core", "GaussianSplatPlyLoader.cs")
        obj = read_script("Core", "ObjMeshRuntimeLoader.cs")
        manifest = read_script("Core", "SceneManifestData.cs")
        core_all = core + loader + obj + manifest

        required = (
            "LoadSceneSplatData",
            "ReleaseBuffers",
            "RaycastEllipsoid",
            "LoadPly",
            "LoadObjMesh",
            "LoadFromJson",
            "LoadSceneFolder",
            "LoadSceneIndex",
        )
        for symbol in required:
            self.assertIn(symbol, core_all, "Core is missing %s" % symbol)

    def test_renderer_property_contract(self):
        core = read_script("Core", "GaussianSplatRenderer.cs")
        for prop in (
            "TotalSplatCount",
            "VisibleSplatCount",
            "DebugMode",
            "EnableFrustumCulling",
            "EnableDistanceLod",
            "LodNearDistance",
            "GlobalScaleMultiplier",
            "DynamicLightTint",
            "PointLightPos",
            "PointLightColor",
            "PointLightRange",
            "EnableDepthSorting",
        ):
            self.assertIn(prop, core, "GaussianSplatRenderer must expose %s" % prop)

    def test_t3_references_only_existing_core_members(self):
        """Members reached through a GaussianSplatRenderer-typed identifier must exist in Core.

        Type-aware: only identifiers declared as ``GaussianSplatRenderer`` in the same file
        (fields, locals, parameters, or ``out``/``ref`` targets) are followed, so unrelated
        locals that happen to share a short name (e.g. a GaussianSplatCPU named ``splat``)
        are never mistaken for the renderer.
        """
        core = read_script("Core", "GaussianSplatRenderer.cs")
        declared = set(re.findall(r"public\s+[\w<>\[\], ]+?\s+(\w+)\s*(?:\{|\(|=|;)", core))
        declared.update(re.findall(r"public\s+\w+\s+(\w+)\s*$", core, re.MULTILINE))

        non_contract = {
            "enabled", "transform", "gameObject", "name", "tag", "GetComponent",
            "GetType", "ToString", "SetData", "Release", "material", "sharedMaterial",
            "Length", "GetLength", "LongLength",
        }
        missing = []
        for rel, text in all_script_texts():
            if rel.startswith("Core" + os.sep):
                continue
            # Identifiers in this file that are statically typed as GaussianSplatRenderer.
            typed = set(re.findall(r"GaussianSplatRenderer\s+(\w+)", text))
            typed.update(re.findall(r"GaussianSplatRenderer\s*=\s*([^;]+)->", text))
            if not typed:
                continue
            pattern = r"\b(%s)\.(\w+)" % "|".join(re.escape(t) for t in sorted(typed))
            for match in re.finditer(pattern, text):
                member = match.group(2)
                if member in non_contract:
                    continue
                if member not in declared:
                    missing.append("%s: %s.%s" % (rel, match.group(1), member))
        self.assertEqual([], missing,
                         "T3 reaches undeclared GaussianSplatRenderer members: %s" % "; ".join(missing))

    def test_splat_debug_mode_enum_values(self):
        core = read_script("Core", "GaussianSplatRenderer.cs")
        expected = {
            "NormalSH": 0,
            "EllipsoidGeometry": 1,
            "DepthOrderHeatmap": 2,
            "DiffuseVsFullSH": 3,
            "ColliderOverlay": 4,
            "NprStylizedToon": 5,
        }
        for name, value in expected.items():
            pattern = r"%s\s*=\s*%d" % (name, value)
            self.assertRegex(core, pattern, "SplatDebugMode.%s must equal %d" % (name, value))

    def test_debug_modes_bound_to_f1_through_f7(self):
        fusion = read_script("Fusion", "SceneTransitionController.cs")
        bindings = {
            "F1": "NormalSH",
            "F2": "EllipsoidGeometry",
            "F3": "DepthOrderHeatmap",
            "F4": "DiffuseVsFullSH",
            "F5": "ColliderOverlay",
            "F6": "NprStylizedToon",
        }
        for key, mode in bindings.items():
            self.assertIn("KeyCode.%s" % key, fusion, "missing hotkey %s" % key)
            self.assertIn("SplatDebugMode.%s" % mode, fusion, "F-key %s must map to %s" % (key, mode))
        self.assertIn("KeyCode.F7", fusion, "F7 must toggle depth sorting")

    def test_gaussian_splat_cpu_struct_contract(self):
        loader = read_script("Core", "GaussianSplatPlyLoader.cs")
        vector_fields = ("pos", "colorDC", "scaleLinear")
        for field in vector_fields:
            self.assertRegex(loader, r"public Vector3 %s;" % field,
                             "GaussianSplatCPU must declare public Vector3 %s" % field)
        self.assertRegex(loader, r"public float opacityLinear;")
        self.assertRegex(loader, r"public Vector4 rotQuat;")
        self.assertIn("[StructLayout(LayoutKind.Sequential", loader)
        self.assertIn("kStrideBytes = 64", loader)

    def test_shader_resource_paths_resolve(self):
        core = read_script("Core", "GaussianSplatRenderer.cs")
        self.assertIn('"Shaders/GaussianSplatCompute"', core)
        self.assertIn('"Shaders/GaussianSplatRender"', core)
        for name in ("GaussianSplatCompute.compute", "GaussianSplatRender.shader",
                     "CustomBlinnPhongShadow.shader", "ShadowCatcherProxy.shader"):
            path = os.path.join(SHADERS_ROOT, name)
            self.assertTrue(os.path.isfile(path), "missing shader resource: %s" % name)

    def test_shader_names_match_code_lookups(self):
        render = read("unity_project", "Assets", "Resources", "Shaders", "GaussianSplatRender.shader")
        blinn = read("unity_project", "Assets", "Resources", "Shaders", "CustomBlinnPhongShadow.shader")
        catcher = read("unity_project", "Assets", "Resources", "Shaders", "ShadowCatcherProxy.shader")
        self.assertIn('Shader "CG3DGS/GaussianSplatRender"', render)
        self.assertIn('Shader "CG3DGS/CustomBlinnPhongShadow"', blinn)
        self.assertIn('Shader "CG3DGS/ShadowCatcherProxy"', catcher)

        # Every Shader.Find("CG3DGS/...") in C# must reference a shader that exists.
        declared = set(re.findall(r'Shader "([^"]+)"', render + blinn + catcher))
        looked_up = set()
        for rel, text in all_script_texts():
            looked_up.update(re.findall(r'Shader\.Find\("([^"]+)"\)', text))
        for name in sorted(looked_up):
            if name.startswith("CG3DGS/"):
                self.assertIn(name, declared, "Shader.Find(%r) has no matching shader file" % name)

    def test_compute_shader_uniform_names_used_by_renderer(self):
        core = read_script("Core", "GaussianSplatRenderer.cs")
        compute = read("unity_project", "Assets", "Resources", "Shaders", "GaussianSplatCompute.compute")
        for uniform in (
            "_Splats", "_ShRest1", "_VisibleSplats", "_SortKeys", "_SortIndices",
            "_SortPayload", "_VisibleCounter", "_SplatCount", "_PaddedCount",
            "_MatrixVP", "_MatrixView", "_MatrixObjectToWorld", "_ScreenParams",
            "_FocalParams", "_CameraPos", "_FrustumPlanes", "_EnableFrustumCulling",
            "_EnableDistanceLod", "_LodNearDistance", "_MaxRenderDistance",
            "_DynamicLightTint", "_PointLightPos", "_PointLightColor",
        ):
            self.assertIn(uniform, core, "renderer does not set %s" % uniform)
            self.assertIn(uniform, compute, "compute shader does not declare %s" % uniform)

    def test_compute_kernel_names_match_findkernel(self):
        core = read_script("Core", "GaussianSplatRenderer.cs")
        compute = read("unity_project", "Assets", "Resources", "Shaders", "GaussianSplatCompute.compute")
        for kernel in re.findall(r'FindKernel\("(\w+)"\)', core):
            self.assertIn("#pragma kernel %s" % kernel, compute,
                          "FindKernel(%s) has no matching #pragma kernel" % kernel)


class EditorAssemblyIsolationTests(unittest.TestCase):
    """Assets/Scripts/Editor/ compiles into Assembly-CSharp-Editor only.

    Everything else compiles into the player assembly, where any UnityEditor reference
    (unguarded by #if UNITY_EDITOR) breaks standalone builds.
    """

    def test_no_unity_editor_reference_outside_editor_folder(self):
        offenders = []
        for rel, text in all_script_texts():
            top = rel.split(os.sep)[0]
            if top == "Editor":
                continue
            if "UnityEditor" in text:
                offenders.append(rel)
        self.assertEqual([], offenders,
                         "UnityEditor referenced in player-assembly scripts: %s" % "; ".join(offenders))

    def test_editor_scripts_import_unity_editor(self):
        for name in ("BatchBuildAndVerify.cs", "EditorNamespaceCompat.cs"):
            text = read_script("Editor", name)
            self.assertIn("using UnityEditor;", text, "%s must import UnityEditor" % name)

    def test_editor_compat_namespaces_do_not_collide(self):
        tools = read_script("Editor", "BatchBuildAndVerify.cs")
        compat = read_script("Editor", "EditorNamespaceCompat.cs")
        self.assertIn("namespace CG3DGS.EditorTools", tools)
        self.assertIn("namespace CG3DGS.Editor", compat)
        # Distinct namespaces mean the two BatchBuildAndVerify classes are distinct types.
        self.assertNotEqual(
            re.search(r"namespace (\S+)", tools).group(1),
            re.search(r"namespace (\S+)", compat).group(1),
        )

    def test_compat_forwards_every_public_entrypoint(self):
        tools = read_script("Editor", "BatchBuildAndVerify.cs")
        compat = read_script("Editor", "EditorNamespaceCompat.cs")
        entrypoints = re.findall(r"public static void (\w+)\(\)", tools)
        self.assertIn("BuildMacOS", entrypoints)
        self.assertIn("BuildWindows64", entrypoints)
        self.assertIn("CaptureVerificationFrames", entrypoints)
        for name in ("BuildMacOS", "BuildWindowsDX12", "BuildWindows64",
                     "CaptureVerificationFrames", "VerifyAndRenderScreenshots",
                     "RunBenchmarkHeadless", "AssertWindowsDirect3D12Only",
                     "ConfigurePlayerSettings"):
            self.assertIn("public static void %s()" % name, compat,
                          "EditorNamespaceCompat must forward %s" % name)
            self.assertIn("EditorTools.BatchBuildAndVerify.%s()" % name, compat)

    def test_no_duplicate_type_definitions(self):
        seen = {}
        for rel, text in all_script_texts():
            namespace = re.search(r"namespace\s+([\w.]+)", text)
            namespace = namespace.group(1) if namespace else ""
            for match in re.finditer(r"\b(?:class|struct|enum|interface)\s+(\w+)", text):
                key = namespace + "." + match.group(1)
                seen.setdefault(key, []).append(rel)
        duplicates = {k: v for k, v in seen.items() if len(v) > 1}
        self.assertEqual({}, duplicates, "duplicate type definitions: %s" % duplicates)

    def test_manifest_lite_and_manifest_data_are_distinct_types(self):
        lite = read_script("Fusion", "SceneManifestLite.cs")
        data = read_script("Core", "SceneManifestData.cs")
        self.assertIn("namespace CG3DGS.Fusion", lite)
        self.assertIn("class SceneManifestLite", lite)
        self.assertIn("namespace CG3DGS.Core", data)
        self.assertIn("class SceneManifestData", data)

    def test_meta_files_are_not_half_written(self):
        offenders = []
        for dirpath, _dirnames, filenames in os.walk(os.path.join(REPO_ROOT, "unity_project")):
            for name in filenames:
                if not name.endswith(".meta"):
                    continue
                full = os.path.join(dirpath, name)
                if os.path.getsize(full) < 20:
                    offenders.append(os.path.relpath(full, REPO_ROOT))
        self.assertEqual([], offenders, "corrupt or empty .meta files: %s" % offenders)


class StreamingAssetsSceneContractTests(unittest.TestCase):
    def test_scenes_index_lists_existing_scene_folders(self):
        root = os.path.join(REPO_ROOT, "..", "release", "Windows_DX12", "CG_3DGS_Unity_Data", "StreamingAssets", "Scenes")
        with open(os.path.join(root, "scenes_index.json"), "r", encoding="utf-8") as handle:
            index = json.load(handle)
        self.assertIn("scenes", index)
        self.assertGreaterEqual(len(index["scenes"]), 2)
        for scene_id in index["scenes"]:
            folder = os.path.join(root, scene_id)
            self.assertTrue(os.path.isdir(folder), "scenes_index.json lists missing scene %s" % scene_id)
            for name in ("point_cloud.ply", "proxy_collider.obj", "scene_manifest.json"):
                self.assertTrue(os.path.isfile(os.path.join(folder, name)),
                                "%s missing %s" % (scene_id, name))

    def test_every_scene_manifest_has_required_keys(self):
        root = os.path.join(REPO_ROOT, "..", "release", "Windows_DX12", "CG_3DGS_Unity_Data", "StreamingAssets", "Scenes")
        required = (
            "scene_id", "display_name", "coordinate_frame", "splat_count", "sh_degree",
            "ply_file", "collider_obj_file", "bounds_min", "bounds_max",
            "default_camera_pos", "default_camera_euler", "beacons", "light_dir_euler",
        )
        for entry in sorted(os.listdir(root)):
            folder = os.path.join(root, entry)
            manifest_path = os.path.join(folder, "scene_manifest.json")
            if not os.path.isfile(manifest_path):
                continue
            with open(manifest_path, "r", encoding="utf-8") as handle:
                manifest = json.load(handle)
            for key in required:
                self.assertIn(key, manifest, "%s/scene_manifest.json missing key %s" % (entry, key))
            self.assertEqual(manifest["coordinate_frame"], "unity_yup_leveled")
            self.assertEqual(len(manifest["beacons"]), 3)
            for beacon in manifest["beacons"]:
                self.assertEqual(len(beacon), 3)


class CliAutomationTests(unittest.TestCase):
    """The T4 CLI scripts must be executable, safe, and self-describing."""

    def run_cmd(self, argv, cwd=None):
        return subprocess.run(
            argv,
            cwd=cwd or REPO_ROOT,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            timeout=120,
        )

    def test_scripts_exist_and_are_executable(self):
        for name in ("isee49_reconstruct.sh", "unity_cli.sh",
                     "package_submission.py", "register_scene.py"):
            path = os.path.join(REPO_ROOT, "scripts", name)
            self.assertTrue(os.path.isfile(path), "missing scripts/%s" % name)
            self.assertTrue(os.access(path, os.X_OK), "scripts/%s must be executable" % name)

    def test_isee49_reconstruct_dry_run_succeeds(self):
        video = os.path.join(REPO_ROOT, "scripts", "isee49_reconstruct.sh")
        proc = self.run_cmd([
            "bash", os.path.join(REPO_ROOT, "scripts", "isee49_reconstruct.sh"),
            "--video", video, "--scene-id", "integration_test_scene", "--dry-run",
            "--host", "gpu.example", "--remote-root", "/work/reconstruction",
        ])
        self.assertEqual(0, proc.returncode, proc.stdout.decode("utf-8", "replace"))
        self.assertIn(b"DRY RUN", proc.stdout)
        self.assertIn(b"gpu.example:/work/reconstruction/integration_test_scene/", proc.stdout)

    def test_isee49_reconstruct_hard_rejects_gpu_0_and_5(self):
        video = os.path.join(REPO_ROOT, "scripts", "isee49_reconstruct.sh")
        for gpu in ("0", "5"):
            proc = self.run_cmd([
                "bash", os.path.join(REPO_ROOT, "scripts", "isee49_reconstruct.sh"),
                "--video", video, "--scene-id", "integration_test_scene",
                "--gpu", gpu, "--dry-run",
            ])
            self.assertNotEqual(0, proc.returncode, "GPU %s must be rejected" % gpu)
            self.assertIn(b"FORBIDDEN", proc.stdout)

    def test_isee49_reconstruct_accepts_whitelisted_gpus(self):
        video = os.path.join(REPO_ROOT, "scripts", "isee49_reconstruct.sh")
        for gpu in ("1", "2", "3", "4", "6", "auto"):
            proc = self.run_cmd([
                "bash", os.path.join(REPO_ROOT, "scripts", "isee49_reconstruct.sh"),
                "--video", video, "--scene-id", "integration_test_scene",
                "--gpu", gpu, "--dry-run",
            ])
            self.assertEqual(0, proc.returncode,
                             "GPU %s must be accepted: %s" % (gpu, proc.stdout.decode("utf-8", "replace")))

    def test_isee49_reconstruct_rejects_bad_scene_id(self):
        video = os.path.join(REPO_ROOT, "scripts", "isee49_reconstruct.sh")
        proc = self.run_cmd([
            "bash", os.path.join(REPO_ROOT, "scripts", "isee49_reconstruct.sh"),
            "--video", video, "--scene-id", "../evil", "--dry-run",
        ])
        self.assertNotEqual(0, proc.returncode)

    def test_package_submission_dry_run_succeeds(self):
        proc = self.run_cmd([
            sys.executable, os.path.join(REPO_ROOT, "scripts", "package_submission.py"),
            "--dry-run", "--out", os.path.join(REPO_ROOT, "dist", "_integration_probe"),
        ])
        self.assertEqual(0, proc.returncode, proc.stdout.decode("utf-8", "replace"))
        plan = json.loads(proc.stdout.decode("utf-8"))
        self.assertEqual(["pipeline", "unity_project", "scripts", "tests", "pruning", "build-info"], plan["code"])
        self.assertTrue(plan["readme_present"], "README.md must exist at the repo root")
        self.assertFalse(os.path.isdir(os.path.join(REPO_ROOT, "dist", "_integration_probe")),
                         "--dry-run must not create the output directory")

    def test_unity_cli_help_and_missing_editor_message(self):
        proc = self.run_cmd(["bash", os.path.join(REPO_ROOT, "scripts", "unity_cli.sh"), "--help"])
        self.assertEqual(0, proc.returncode)
        self.assertIn(b"verify", proc.stdout)
        self.assertIn(b"build-mac", proc.stdout)
        self.assertIn(b"build-win", proc.stdout)
        self.assertIn(b"UNITY_BIN", proc.stdout)

    def test_unity_cli_rejects_unknown_subcommand(self):
        proc = self.run_cmd(["bash", os.path.join(REPO_ROOT, "scripts", "unity_cli.sh"), "bogus"])
        self.assertNotEqual(0, proc.returncode)

    def test_unity_cli_uses_batchmode_and_correct_execute_method(self):
        text = read("scripts", "unity_cli.sh")
        self.assertIn("-batchmode", text)
        self.assertIn("-projectPath", text)
        self.assertIn("-executeMethod", text)
        self.assertIn("CG3DGS.EditorTools.BatchBuildAndVerify.CaptureVerificationFrames", text)
        self.assertIn("CG3DGS.EditorTools.BatchBuildAndVerify.BuildMacOS", text)
        self.assertIn("CG3DGS.EditorTools.BatchBuildAndVerify.BuildWindows64", text)
        self.assertIn("/Applications/Unity/Hub/Editor/", text)

    def test_windows_powershell_entrypoints(self):
        text = read("scripts", "unity_win.ps1")
        for command in ("preflight", "verify", "build-win", "package", "all"):
            self.assertIn("'%s'" % command, text.split("[string]$Command", 1)[0])
        self.assertRegex(text, r"'verify'\s*\{ Invoke-Verify \}")
        self.assertRegex(text, r"'build-win'\s*\{ Invoke-Build \}")
        self.assertIn("Invoke-Editor 'BuildWindows64'", text)
        self.assertIn("Invoke-Verify; Invoke-Build; Invoke-Benchmark; Invoke-Package", text)
        self.assertIn("--run-benchmark", text)
        self.assertIn("package_submission.py", text)
        self.assertNotRegex(text, EMOJI_RE)

    def test_windows_verification_runs_with_graphics(self):
        text = read("scripts", "unity_win.ps1")
        verify = text.split("function Invoke-Verify {", 1)[1].split("function ", 1)[0]
        self.assertIn("Invoke-Editor 'CaptureVerificationFrames'", verify)
        editor = text.split("function Invoke-Editor(", 1)[1].split("function ", 1)[0]
        self.assertIn("-force-d3d12", editor)
        self.assertNotIn("-nographics", (editor + verify).lower())

    def test_windows_preflight_expected_bytes_match_bundled_scenes(self):
        text = read("scripts", "unity_win.ps1")
        scenes = os.path.join(REPO_ROOT, "..", "release", "Windows_DX12", "CG_3DGS_Unity_Data", "StreamingAssets", "Scenes")
        for scene in ('sysu_courtyard_bench', 'sysu_indoor_desk', 'hq_courtyard', 'hq_desk', 'original_courtyard', 'original_desk'):
            sizes = [os.path.getsize(os.path.join(scenes, scene, filename))
                     for filename in ("point_cloud.ply", "proxy_collider.obj", "scene_manifest.json")]
            self.assertRegex(text, scene + r"\s*=\s*@\(" + ", ".join(map(str, sizes)) + r"\)")

    def test_register_scene_is_idempotent(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            root = os.path.join(tmp, "Scenes")
            os.makedirs(os.path.join(root, "scene_a"))
            sys.path.insert(0, os.path.join(REPO_ROOT, "scripts"))
            try:
                import register_scene
                register_scene.register_scene(root, "scene_a")
                register_scene.register_scene(root, "scene_a")
                register_scene.register_scene(root, "scene_b")
                with open(os.path.join(root, "scenes_index.json"), "r", encoding="utf-8") as handle:
                    data = json.load(handle)
            finally:
                sys.path.pop(0)
            self.assertEqual(["scene_a", "scene_b"], data["scenes"])

    def test_package_submission_excludes_transient_dirs(self):
        text = read("scripts", "package_submission.py")
        for name in ("Library", "Temp", "Obj", "Logs", "Builds"):
            self.assertIn(name, text, "packager must exclude %s" % name)


class DocumentationComplianceTests(unittest.TestCase):
    def test_readme_covers_required_sections(self):
        readme = read("..", "README.md")
        for needle in ("Direct3D 12", "Unity", "pycolmap", "gsplat", "T", "PSNR",
                       "code/pruning/prune.py", "code/pruning/verify_views.py", "demo/",
                       "160,000", "120,000", "520,000", "1,040,000", "benchmark_fps_report.csv"):
            self.assertIn(needle, readme, "README.md must cover %s" % needle)

    def test_readme_has_key_control_table(self):
        readme = read("..", "README.md")
        for key in ("W A S D", "Tab", "F1", "F6", "F7", "F9", "B", "I", "J", "K", "L"):
            self.assertIn("`%s`" % key, readme, "README controls table missing %s" % key)

    def test_submission_comparison_and_offline_demos(self):
        root = os.path.dirname(REPO_ROOT)
        for filename in ("index.html", "demo/01-Pruning-Comparison.mp4",
                         "demo/02-Original-Unity.mp4", "demo/metrics/psnr_272.csv"):
            f = os.path.join(root, filename)
            self.assertTrue(os.path.isfile(f))
            self.assertGreater(os.path.getsize(f), 512)
        self.assertIn("等点数", read("..","index.html"))

    def test_zero_emoji_across_repo(self):
        offenders = []
        for dirpath, dirnames, filenames in os.walk(REPO_ROOT):
            dirnames[:] = [d for d in dirnames
                           if d not in (".git", "Library", "Temp", "Obj", "Logs", "dist",
                                        "__pycache__", "release", "artifacts")]
            for name in filenames:
                if not name.lower().endswith((".py", ".cs", ".shader", ".compute", ".md",
                                              ".sh", ".ps1", ".json", ".asset", ".unity", ".txt")):
                    continue
                full = os.path.join(dirpath, name)
                try:
                    with open(full, "r", encoding="utf-8") as handle:
                        text = handle.read()
                except (OSError, UnicodeDecodeError):
                    continue
                match = EMOJI_RE.search(text)
                if match:
                    offenders.append("%s contains %r" % (os.path.relpath(full, REPO_ROOT), match.group(0)))
        self.assertEqual([], offenders, "emoji characters found: %s" % "; ".join(offenders))


class RuntimeRobustnessRegressionTests(unittest.TestCase):
    """Guards against the concrete integration bugs found during the T4 audit."""

    def test_no_duplicated_else_blocks(self):
        """A duplicated else after an if/else chain is a hard C# compile error (CS8641)."""
        offenders = []
        for rel, text in all_script_texts():
            pattern = re.compile(r"\}\s*\n\s*else\s*\n\s*\{[^}]*\}\s*\n\s*else")
            if pattern.search(text):
                offenders.append(rel)
        self.assertEqual([], offenders,
                         "duplicated else block (compile error) in: %s" % "; ".join(offenders))

    def test_no_split_if_else_chain(self):
        """Detects the specific 'else { A; } else { B; }' shape that breaks compilation."""
        offenders = []
        for rel, text in all_script_texts():
            for match in re.finditer(r"else\s*\n\s*\{\s*\n([^}]*?)\n\s*\}\s*\n\s*else", text):
                offenders.append("%s near offset %d" % (rel, match.start()))
        self.assertEqual([], offenders, "split if/else chain in: %s" % "; ".join(offenders))

    def test_brace_balance_every_script(self):
        offenders = []
        for rel, text in all_script_texts():
            depth = 0
            in_block = False
            for line in text.split("\n"):
                in_str = in_chr = False
                i = 0
                while i < len(line):
                    c = line[i]
                    if in_block:
                        if c == "*" and i + 1 < len(line) and line[i + 1] == "/":
                            in_block = False
                            i += 2
                            continue
                        i += 1
                        continue
                    if in_str:
                        if c == "\\":
                            i += 2
                            continue
                        if c == '"':
                            in_str = False
                        i += 1
                        continue
                    if in_chr:
                        if c == "\\":
                            i += 2
                            continue
                        if c == "'":
                            in_chr = False
                        i += 1
                        continue
                    if c == "/" and i + 1 < len(line) and line[i + 1] == "/":
                        break
                    if c == "/" and i + 1 < len(line) and line[i + 1] == "*":
                        in_block = True
                        i += 2
                        continue
                    if c == '"':
                        in_str = True
                        i += 1
                        continue
                    if c == "'":
                        in_chr = True
                        i += 1
                        continue
                    if c == "{":
                        depth += 1
                    elif c == "}":
                        depth -= 1
                    i += 1
            if depth != 0:
                offenders.append("%s (final depth %d)" % (rel, depth))
        self.assertEqual([], offenders, "unbalanced braces: %s" % "; ".join(offenders))

    def test_paren_balance_every_script(self):
        offenders = []
        for rel, text in all_script_texts():
            depth = 0
            in_block = False
            negative = False
            for line in text.split("\n"):
                in_str = in_chr = False
                i = 0
                while i < len(line):
                    c = line[i]
                    if in_block:
                        if c == "*" and i + 1 < len(line) and line[i + 1] == "/":
                            in_block = False
                            i += 2
                            continue
                        i += 1
                        continue
                    if in_str:
                        if c == "\\":
                            i += 2
                            continue
                        if c == '"':
                            in_str = False
                        i += 1
                        continue
                    if in_chr:
                        if c == "\\":
                            i += 2
                            continue
                        if c == "'":
                            in_chr = False
                        i += 1
                        continue
                    if c == "/" and i + 1 < len(line) and line[i + 1] == "/":
                        break
                    if c == "/" and i + 1 < len(line) and line[i + 1] == "*":
                        in_block = True
                        i += 2
                        continue
                    if c == '"':
                        in_str = True
                        i += 1
                        continue
                    if c == "'":
                        in_chr = True
                        i += 1
                        continue
                    if c == "(":
                        depth += 1
                    elif c == ")":
                        depth -= 1
                        if depth < 0:
                            negative = True
                    i += 1
            if depth != 0 or negative:
                offenders.append("%s (final depth %d)" % (rel, depth))
        self.assertEqual([], offenders, "unbalanced parentheses: %s" % "; ".join(offenders))

    def test_every_tag_used_in_code_is_registered(self):
        tag_manager = read("unity_project", "ProjectSettings", "TagManager.asset")
        registered = set(re.findall(r"^  - (\w+)$", tag_manager, re.MULTILINE))
        used = set()
        for rel, text in all_script_texts():
            used.update(re.findall(r'\.tag\s*=\s*"([^"]+)"', text))
            used.update(re.findall(r'CompareTag\("([^"]+)"\)', text))
        used.discard("MainCamera")  # built-in Unity tag, not serialized in TagManager
        missing = sorted(used - registered)
        self.assertEqual([], missing,
                         "tags assigned in code but not registered in TagManager.asset: %s" % missing)

    def test_inspector_marker_quaternion_order_matches_struct(self):
        """rotQuat is Vector4(x, y, z, w); Unity Quaternion is (x, y, z, w)."""
        text = read_script("Interaction", "RayEllipsoidInspector.cs")
        self.assertIn("new Quaternion(rq.x, rq.y, rq.z, rq.w)", text)

    def test_renderer_rejects_auxiliary_cameras(self):
        """Shadow/reflection cameras must not receive splat draws."""
        core = read_script("Core", "GaussianSplatRenderer.cs")
        self.assertIn("cam.cameraType", core)
        self.assertIn("CameraType.Game", core)

    def test_scene_load_is_idempotent(self):
        fusion = read_script("Fusion", "SceneFusionManager.cs")
        self.assertIn("ActiveSceneId == sceneId", fusion,
                      "LoadScene must be idempotent because both Start() and the bootstrap load scene 0")

    def test_no_shader_find_without_matching_shader(self):
        declared = set()
        for name in os.listdir(SHADERS_ROOT):
            if name.endswith((".shader", ".compute")):
                with open(os.path.join(SHADERS_ROOT, name), "r", encoding="utf-8") as handle:
                    declared.update(re.findall(r'Shader "([^"]+)"', handle.read()))
        unknown = []
        for rel, text in all_script_texts():
            for name in re.findall(r'Shader\.Find\("([^"]+)"\)', text):
                if name.startswith("CG3DGS/") and name not in declared:
                    unknown.append("%s -> %s" % (rel, name))
        self.assertEqual([], unknown,
                         "Shader.Find targets a project shader that does not exist: %s" % unknown)

    def test_unity_cli_verify_does_not_pass_nographics(self):
        """-nographics would make RenderTexture screenshots impossible."""
        text = read("scripts", "unity_cli.sh")
        self.assertIn("needs_graphics", text)
        verify_block = text.split("verify)", 1)[1].split(";;", 1)[0]
        self.assertIn('"$UNITY_BIN_RESOLVED" 1', verify_block)

    def test_packager_copies_readme_to_package_root(self):
        text = read("scripts", "package_submission.py")
        self.assertIn('README.md', text)
        self.assertIn('PACKAGE_MANIFEST.json', text)


if __name__ == "__main__":
    unittest.main()
