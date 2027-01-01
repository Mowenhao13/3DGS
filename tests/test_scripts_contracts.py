"""Contract tests for the CG3DGS Unity Track 3 scripts.

These tests statically verify that every cross-file C# reference matches the shared
``CG3DGS.Core`` API contract, that the batchmode editor entrypoints exist with the
documented names, that the HUD documents the required hotkeys, and that no emoji
characters leaked into code or comments.

Run with: ``python3 -m unittest tests/test_scripts_contracts.py``
"""

import os
import re
import unittest

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPTS_ROOT = os.path.join(REPO_ROOT, "unity_project", "Assets", "Scripts")


def read_script(*parts):
    path = os.path.join(SCRIPTS_ROOT, *parts)
    with open(path, "r", encoding="utf-8") as handle:
        return handle.read()


def script_path(*parts):
    return os.path.join(SCRIPTS_ROOT, *parts)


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

ALL_SCRIPTS = [
    ("Interaction", "RoamingCameraController.cs"),
    ("Interaction", "BezierCameraRail.cs"),
    ("Interaction", "RayEllipsoidInspector.cs"),
    ("Interaction", "SceneInteractionController.cs"),
    ("Fusion", "SceneFusionManager.cs"),
    ("Fusion", "SceneTransitionController.cs"),
    ("Fusion", "RuntimeSceneBootstrap.cs"),
    ("Gameplay", "PhysicsBallLauncher.cs"),
    ("Gameplay", "EnergyBeaconQuest.cs"),
    ("Perf", "PerfBenchmarkPanel.cs"),
    ("Editor", "BatchBuildAndVerify.cs"),
]


class FileExistenceTests(unittest.TestCase):
    def test_all_required_scripts_exist(self):
        for parts in ALL_SCRIPTS:
            self.assertTrue(
                os.path.isfile(script_path(*parts)),
                "missing required script: %s" % os.path.join(*parts),
            )

    def test_scripts_root_exists(self):
        self.assertTrue(os.path.isdir(SCRIPTS_ROOT), "Scripts directory missing")


class NoEmojiTests(unittest.TestCase):
    def test_no_emojis_in_any_script(self):
        offenders = []
        for dirpath, _dirnames, filenames in os.walk(SCRIPTS_ROOT):
            for name in filenames:
                if not name.endswith(".cs"):
                    continue
                path = os.path.join(dirpath, name)
                with open(path, "r", encoding="utf-8") as handle:
                    text = handle.read()
                match = EMOJI_RE.search(text)
                if match:
                    offenders.append("%s contains %r" % (os.path.relpath(path, REPO_ROOT), match.group(0)))
        self.assertEqual([], offenders, "emoji characters found: %s" % "; ".join(offenders))


class CoreContractTests(unittest.TestCase):
    """Every CG3DGS.Core symbol referenced by Track 3 must match the shared contract."""

    def test_splat_debug_mode_members(self):
        fusion = read_script("Fusion", "SceneTransitionController.cs")
        for member in (
            "NormalSH",
            "EllipsoidGeometry",
            "DepthOrderHeatmap",
            "DiffuseVsFullSH",
            "ColliderOverlay",
            "NprStylizedToon",
        ):
            self.assertIn("SplatDebugMode." + member, fusion, "Fusion must reference SplatDebugMode.%s" % member)

    def test_debug_mode_hotkeys_f1_through_f7(self):
        fusion = read_script("Fusion", "SceneTransitionController.cs")
        for key in ("F1", "F2", "F3", "F4", "F5", "F6", "F7"):
            self.assertIn("KeyCode." + key, fusion, "missing hotkey %s" % key)

    def test_gaussian_splat_renderer_api_surface(self):
        fusion = read_script("Fusion", "SceneFusionManager.cs")
        transition = read_script("Fusion", "SceneTransitionController.cs")
        perf = read_script("Perf", "PerfBenchmarkPanel.cs")
        combined = fusion + transition + perf
        for member in (
            "LoadSceneSplatData",
            "ReleaseBuffers",
            "GlobalScaleMultiplier",
            "EnableFrustumCulling",
            "EnableDistanceLod",
            "EnableDepthSorting",
            "DebugMode",
            "PointLightPos",
            "PointLightColor",
            "PointLightRange",
            "TotalSplatCount",
            "VisibleSplatCount",
        ):
            self.assertIn(member, combined, "renderer API member not used: %s" % member)

    def test_raycast_ellipsoid_signature(self):
        inspector = read_script("Interaction", "RayEllipsoidInspector.cs")
        self.assertIn("RaycastEllipsoid", inspector)
        self.assertRegex(
            inspector,
            r"RaycastEllipsoid\(\s*ray\s*,\s*out int hitIndex\s*,\s*out float hitDistance\s*,\s*out GaussianSplatCPU splat\s*\)",
        )

    def test_ply_loader_contract(self):
        fusion = read_script("Fusion", "SceneFusionManager.cs")
        self.assertIn("GaussianSplatPlyLoader.LoadPlyDetailed(ply)", fusion)

    def test_obj_loader_and_collider_contract(self):
        fusion = read_script("Fusion", "SceneFusionManager.cs")
        self.assertIn("ObjMeshRuntimeLoader.LoadObjMesh", fusion)
        self.assertIn("AddComponent<MeshCollider>()", fusion)
        self.assertIn("CG3DGS/ShadowCatcherProxy", fusion)

    def test_scene_manifest_contract(self):
        fusion = read_script("Fusion", "SceneFusionManager.cs")
        bootstrap = read_script("Fusion", "RuntimeSceneBootstrap.cs")
        combined = fusion + bootstrap + read_script("Fusion", "SceneManifestLite.cs")
        self.assertIn("LoadFromJson", read_script("Core", "SceneManifestData.cs"))
        for member in (
            "SceneManifestLite.LoadSceneFolder",
            "default_camera_pos",
            "default_camera_euler",
            "bounds_min",
            "bounds_max",
            "beacons",
        ):
            self.assertIn(member, combined, "manifest member not used: %s" % member)

    def test_custom_blinn_phong_shader_used(self):
        fusion = read_script("Fusion", "SceneFusionManager.cs")
        launcher = read_script("Gameplay", "PhysicsBallLauncher.cs")
        self.assertIn("CG3DGS/CustomBlinnPhongShadow", fusion)
        self.assertIn("CG3DGS/CustomBlinnPhongShadow", launcher)

    def test_streaming_assets_scene_discovery(self):
        fusion = read_script("Fusion", "SceneFusionManager.cs")
        self.assertIn("Application.streamingAssetsPath", fusion)
        self.assertIn("scenes_index.json", fusion)
        self.assertIn("point_cloud.ply", fusion)
        self.assertIn("proxy_collider.obj", fusion)

    def test_scene_manifest_lite_parses_jagged_beacons(self):
        # JsonUtility cannot decode "beacons": [[x,y,z], ...]; the lite parser must.
        lite = read_script("Fusion", "SceneManifestLite.cs")
        self.assertIn("BeaconsValue", lite)
        self.assertIn("class SceneManifestLite", lite)
        for key in ("scene_id", "display_name", "coordinate_frame", "splat_count", "sh_degree",
                    "ply_file", "collider_obj_file", "bounds_min", "bounds_max",
                    "default_camera_pos", "default_camera_euler", "light_dir_euler", "beacons"):
            self.assertIn(key, lite, "manifest key missing: %s" % key)

    def test_runtime_manifest_contract_is_type_independent(self):
        # Gameplay decisions must run on SceneManifestLite so they never depend on the exact
        # C# array field types of CG3DGS.Core.SceneManifestData.
        fusion = read_script("Fusion", "SceneFusionManager.cs")
        self.assertIn("public SceneManifestLite ActiveManifest", fusion)
        for parts in (("Fusion", "SceneTransitionController.cs"),
                      ("Fusion", "RuntimeSceneBootstrap.cs"),
                      ("Gameplay", "EnergyBeaconQuest.cs"),
                      ("Perf", "PerfBenchmarkPanel.cs"),
                      ("Editor", "BatchBuildAndVerify.cs")):
            text = read_script(*parts)
            self.assertNotIn("SceneManifestData", text, "%s must use SceneManifestLite" % os.path.join(*parts))


class GameplayContractTests(unittest.TestCase):
    def test_roaming_camera_hotkeys(self):
        roam = read_script("Interaction", "RoamingCameraController.cs")
        for token in ("KeyCode.W", "KeyCode.A", "KeyCode.S", "KeyCode.D", "KeyCode.Q", "KeyCode.E", "KeyCode.Tab"):
            self.assertIn(token, roam, "missing camera binding %s" % token)
        self.assertIn("KeyCode.LeftShift", roam)
        self.assertIn("GetAxis(\"Mouse ScrollWheel\")", roam)
        self.assertIn("GetMouseButtonDown(1)", roam)
        self.assertIn("CharacterController", roam)

    def test_bezier_de_casteljau(self):
        rail = read_script("Interaction", "BezierCameraRail.cs")
        self.assertIn("EvaluateDeCasteljau", rail)
        self.assertRegex(
            rail,
            r"EvaluateDeCasteljau\(\s*Vector3 p0\s*,\s*Vector3 p1\s*,\s*Vector3 p2\s*,\s*Vector3 p3\s*,\s*float t\s*,\s*out Vector3\[\]\[\] subSegments\s*\)",
        )
        self.assertIn("KeyCode.B", rail)
        self.assertIn("LineRenderer", rail)
        self.assertGreaterEqual(rail.count("LineRenderer"), 4, "rail must draw rail + polygon + de Casteljau lerped lines")

    def test_ellipsoid_inspector_bindings(self):
        inspector = read_script("Interaction", "RayEllipsoidInspector.cs")
        self.assertIn("KeyCode.I", inspector)
        self.assertIn("mouseButton = 2", inspector)
        self.assertIn("rotQuat", inspector)
        self.assertIn("scaleLinear", inspector)
        self.assertIn("opacityLinear", inspector)
        self.assertIn("colorDC", inspector)

    def test_beacon_quest_contract(self):
        quest = read_script("Gameplay", "EnergyBeaconQuest.cs")
        self.assertIn("KeyCode.M", quest)
        self.assertIn("beacons", quest)
        self.assertIn("LightType.Point", quest)
        self.assertIn("CelebrationSequence", quest)

    def test_physics_ball_uses_rigidbody_and_checker(self):
        launcher = read_script("Gameplay", "PhysicsBallLauncher.cs")
        self.assertIn("Rigidbody", launcher)
        self.assertIn("BuildCheckerTexture", launcher)
        self.assertIn("CustomBlinnPhongShadow", launcher)

    def test_interaction_controller_bindings(self):
        interaction = read_script("Interaction", "SceneInteractionController.cs")
        self.assertIn("KeyCode.G", interaction)
        self.assertIn("InteractivePropType.StreetLamp", interaction)
        self.assertIn("InteractivePropType.Gate", interaction)
        self.assertIn("InteractivePropType.InfoKiosk", interaction)


class PerfHudContractTests(unittest.TestCase):
    def test_hud_hotkeys(self):
        perf = read_script("Perf", "PerfBenchmarkPanel.cs")
        self.assertIn("KeyCode.H", perf)
        self.assertIn("KeyCode.F9", perf)
        for label in ("FPS", "帧时间", "视锥剔除", "距离 LOD", "太阳高度角", "操作说明", "紧凑度"):
            self.assertIn(label, perf, "HUD missing Chinese label: %s" % label)

    def test_benchmark_stages_and_csv(self):
        perf = read_script("Perf", "PerfBenchmarkPanel.cs")
        self.assertIn("benchmark_fps_report.csv", perf)
        for stage in ("1_Baseline_NoCulling_NoLOD", "2_GPU_FrustumCulling", "3_FrustumCulling_DistanceLOD"):
            self.assertIn(stage, perf, "missing benchmark stage %s" % stage)
        self.assertIn("framesPerStage = 180", perf)

    def test_compactness_telemetry(self):
        perf = read_script("Perf", "PerfBenchmarkPanel.cs")
        self.assertIn("RawPlyMiB", perf)
        self.assertIn("GpuSplatBufferMiB", perf)
        self.assertIn("CompactnessRatio", perf)

    def test_benchmark_command_line_flag(self):
        perf = read_script("Perf", "PerfBenchmarkPanel.cs")
        self.assertIn("GetCommandLineArgs", perf)
        self.assertIn("-runbenchmark", perf.lower())
        self.assertIn("one_percent_low_fps", perf)


class BootstrapContractTests(unittest.TestCase):
    def test_runtime_initialize_attribute(self):
        bootstrap = read_script("Fusion", "RuntimeSceneBootstrap.cs")
        self.assertIn("[RuntimeInitializeOnLoadMethod(RuntimeInitializeLoadType.AfterSceneLoad)]", bootstrap)

    def test_bootstrap_wires_every_component(self):
        bootstrap = read_script("Fusion", "RuntimeSceneBootstrap.cs")
        for component in (
            "GaussianSplatRenderer",
            "SceneFusionManager",
            "SceneTransitionController",
            "RoamingCameraController",
            "SceneInteractionController",
            "RayEllipsoidInspector",
            "BezierCameraRail",
            "PhysicsBallLauncher",
            "EnergyBeaconQuest",
            "PerfBenchmarkPanel",
        ):
            self.assertIn("EnsureComponent<" + component + ">", bootstrap, "bootstrap must wire %s" % component)

    def test_bootstrap_enables_soft_shadows(self):
        bootstrap = read_script("Fusion", "RuntimeSceneBootstrap.cs")
        self.assertIn("LightShadows.Soft", bootstrap)
        self.assertIn("LightType.Directional", bootstrap)


class EditorBuildContractTests(unittest.TestCase):
    def test_batch_entrypoints_exist(self):
        editor = read_script("Editor", "BatchBuildAndVerify.cs")
        for method in (
            "public static void VerifyAndRenderScreenshots()",
            "public static void CaptureVerificationFrames()",
            "public static void BuildMacOS()",
            "public static void BuildWindowsDX12()",
            "public static void BuildWindows64()",
            "public static void RunBenchmarkHeadless()",
        ):
            self.assertIn(method, editor, "missing editor entrypoint: %s" % method)

    def test_dx12_strictly_enforced(self):
        editor = read_script("Editor", "BatchBuildAndVerify.cs")
        self.assertIn("GraphicsDeviceType.Direct3D12", editor)
        self.assertIn("GraphicsDeviceType.Direct3D11", editor)
        self.assertIn("AssertWindowsDirect3D12Only", editor)
        self.assertIn("throw new System.InvalidOperationException", editor)

    def test_render_output_contract(self):
        editor = read_script("Editor", "BatchBuildAndVerify.cs")
        self.assertIn("1280", editor)
        self.assertIn("720", editor)
        self.assertIn("EncodeToPNG", editor)
        self.assertIn("verify_summary.json", editor)
        self.assertIn("artifacts", editor)
        self.assertIn("renders", editor)

    def test_build_output_paths(self):
        editor = read_script("Editor", "BatchBuildAndVerify.cs")
        self.assertIn("macOS_arm64", editor)
        self.assertIn("CG_3DGS_Unity.app", editor)
        self.assertIn("Windows_x86_64", editor)
        self.assertIn("CG_3DGS_Unity.exe", editor)


if __name__ == "__main__":
    unittest.main()
