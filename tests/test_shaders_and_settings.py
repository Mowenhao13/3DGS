"""Static and mathematical verification for the CG-3DGS Unity track.

Covers:
  * ProjectSettings.asset graphics API lock (Windows Direct3D12 only, macOS Metal only).
  * C# GaussianSplatCPU struct stride equals the HLSL GaussianSplatGPU stride (64 bytes).
  * Shader/compute kernel and property bindings required by the runtime.
  * Zero emojis in code, shaders, settings and docs.

Run with:  python3 -m unittest tests/test_shaders_and_settings.py
"""

import os
import re
import struct
import unittest

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

PROJECT_SETTINGS = os.path.join(REPO_ROOT, "unity_project", "ProjectSettings", "ProjectSettings.asset")
QUALITY_SETTINGS = os.path.join(REPO_ROOT, "unity_project", "ProjectSettings", "QualitySettings.asset")
TAG_MANAGER = os.path.join(REPO_ROOT, "unity_project", "ProjectSettings", "TagManager.asset")
INPUT_MANAGER = os.path.join(REPO_ROOT, "unity_project", "ProjectSettings", "InputManager.asset")
GRAPHICS_SETTINGS = os.path.join(REPO_ROOT, "unity_project", "ProjectSettings", "GraphicsSettings.asset")
EDITOR_BUILD_SETTINGS = os.path.join(REPO_ROOT, "unity_project", "ProjectSettings", "EditorBuildSettings.asset")
PACKAGES_MANIFEST = os.path.join(REPO_ROOT, "unity_project", "Packages", "manifest.json")

CORE_DIR = os.path.join(REPO_ROOT, "unity_project", "Assets", "Scripts", "Core")
SHADER_DIR = os.path.join(REPO_ROOT, "unity_project", "Assets", "Resources", "Shaders")

COMPUTE_SHADER = os.path.join(SHADER_DIR, "GaussianSplatCompute.compute")
RENDER_SHADER = os.path.join(SHADER_DIR, "GaussianSplatRender.shader")
BLINN_PHONG_SHADER = os.path.join(SHADER_DIR, "CustomBlinnPhongShadow.shader")
SHADOW_CATCHER_SHADER = os.path.join(SHADER_DIR, "ShadowCatcherProxy.shader")

PLY_LOADER = os.path.join(CORE_DIR, "GaussianSplatPlyLoader.cs")
RENDERER = os.path.join(CORE_DIR, "GaussianSplatRenderer.cs")
MANIFEST = os.path.join(CORE_DIR, "SceneManifestData.cs")
OBJ_LOADER = os.path.join(CORE_DIR, "ObjMeshRuntimeLoader.cs")


def read_text(path):
    with open(path, "r", encoding="utf-8") as handle:
        return handle.read()


class TestProjectSettings(unittest.TestCase):
    def test_project_settings_file_exists(self):
        self.assertTrue(os.path.isfile(PROJECT_SETTINGS), "ProjectSettings.asset is missing")

    def assert_locked_api(self, text, target, expected):
        # Scope to the API list. Unity repeats build target names in other lists.
        block = re.search(r"(?m)^  m_BuildTargetGraphicsAPIs:\s*$", text)
        self.assertIsNotNone(block)
        entries = re.split(r"(?m)^  \w+:", text[block.end():], 1)[0]
        matches = []
        for row in re.split(r"(?m)^  - m_BuildTarget: *", entries)[1:]:
            name = row.splitlines()[0].strip()
            if name in (target, target + "Support"):
                matches.append((re.findall(r"(?m)^ +m_APIs: *(.*)$", row),
                                re.findall(r"(?m)^ +m_Automatic: *(.*)$", row)))
        self.assertEqual(matches, [([expected], ["0"])], target + " API must be explicit and exclusive")

    def test_windows_standalone_locked_to_direct3d12_only(self):
        self.assert_locked_api(read_text(PROJECT_SETTINGS), "WindowsStandalone", "12000000")

    def test_mac_standalone_locked_to_metal_only(self):
        self.assert_locked_api(read_text(PROJECT_SETTINGS), "MacStandalone", "10000000")

    def test_dx11_disabled(self):
        # The legacy switch is optional in Unity 2022.3. The API list above is mandatory.
        for value in re.findall(r"(?m)^ +m_UseDX11: *(.*)$", read_text(PROJECT_SETTINGS)):
            self.assertEqual(value, "0")

    def test_api_serializations_and_invalid_overrides(self):
        for suffix in ("", "Support"):
            for target, api in (("WindowsStandalone", "12000000"), ("MacStandalone", "10000000")):
                header = "  m_BuildTargetGraphicsAPIs:\n"
                row = f"  - m_BuildTarget: {target}{suffix}\n    m_APIs: {api}\n    m_Automatic: 0\n"
                self.assert_locked_api(header + row, target, api)
                for bad in ("", row * 2, row.replace(api, api + "02000000"),
                            row.replace("Automatic: 0", "Automatic: 1")):
                    with self.assertRaises(AssertionError):
                        self.assert_locked_api(header + bad, target, api)

    def test_unsafe_code_disabled(self):
        text = read_text(PROJECT_SETTINGS)
        self.assertRegex(text, r"allowUnsafeCode: 0")
        self.assertNotRegex(text, r"allowUnsafeCode: 1")

    def test_build_targets_reference_builtin_render_pipeline(self):
        # PlayerSettings may omit its default. GraphicsSettings still selects
        # the global pipeline and individual quality levels can override it.
        for path in (PROJECT_SETTINGS, GRAPHICS_SETTINGS, QUALITY_SETTINGS):
            refs = re.findall(r"(?mi)^ *(?:m_)?customRenderPipeline: *(.*)$", read_text(path))
            if path == GRAPHICS_SETTINGS:
                self.assertEqual(len(refs), 1)
            for ref in refs:
                self.assertRegex(ref, r"^\{fileID: 0\}$", path)

    def test_quality_settings_exist_and_reference_builtin(self):
        self.assertTrue(os.path.isfile(QUALITY_SETTINGS), "QualitySettings.asset is missing")
        text = read_text(QUALITY_SETTINGS)
        self.assertIn("m_QualitySettings:", text)

    def test_tag_manager_exists(self):
        self.assertTrue(os.path.isfile(TAG_MANAGER), "TagManager.asset is missing")

    def test_input_manager_exists(self):
        self.assertTrue(os.path.isfile(INPUT_MANAGER), "InputManager.asset is missing")

    def test_graphics_settings_exists(self):
        self.assertTrue(os.path.isfile(GRAPHICS_SETTINGS), "GraphicsSettings.asset is missing")

    def test_editor_build_settings_reference_main_scene(self):
        self.assertTrue(os.path.isfile(EDITOR_BUILD_SETTINGS), "EditorBuildSettings.asset is missing")
        text = read_text(EDITOR_BUILD_SETTINGS)
        self.assertIn("Assets/Scenes/Main3DGSScene.unity", text)

    def test_packages_manifest_is_valid_json(self):
        import json
        self.assertTrue(os.path.isfile(PACKAGES_MANIFEST), "Packages/manifest.json is missing")
        with open(PACKAGES_MANIFEST, "r", encoding="utf-8") as handle:
            manifest = json.load(handle)
        self.assertIn("dependencies", manifest)

    def test_linux_standalone_not_locked(self):
        # Windows and macOS are the two graded platforms; Linux may stay automatic.
        text = read_text(PROJECT_SETTINGS)
        match = re.search(
            r"- m_BuildTarget: LinuxStandalone\n\s+m_APIs: ([0-9A-Fa-f]+)\n\s+m_Automatic: (\d)",
            text,
        )
        if match is not None:
            self.assertEqual(match.group(2), "1", "LinuxStandalone should keep Auto Graphics API")


class TestSplatStructStride(unittest.TestCase):
    """The C# GaussianSplatCPU struct must be exactly 64 bytes and match the HLSL
    GaussianSplatGPU StructuredBuffer stride field by field."""

    EXPECTED_FIELDS = [
        ("Vector3", "pos"),
        ("float", "opacityLinear"),
        ("Vector3", "colorDC"),
        ("float", "pad0"),
        ("Vector3", "scaleLinear"),
        ("float", "pad1"),
        ("Vector4", "rotQuat"),
    ]

    def test_cs_struct_declared_sequential(self):
        text = read_text(PLY_LOADER)
        self.assertRegex(text, r"\[StructLayout\(LayoutKind\.Sequential[^]]*\)\]")
        self.assertIn("public struct GaussianSplatCPU", text)

    def test_cs_struct_field_order(self):
        text = read_text(PLY_LOADER)
        struct_match = re.search(
            r"public struct GaussianSplatCPU\s*\{(.*?)\n    \}", text, re.S)
        self.assertIsNotNone(struct_match, "GaussianSplatCPU body not found")
        body = struct_match.group(1)
        positions = []
        for type_name, field_name in self.EXPECTED_FIELDS:
            pattern = r"public " + type_name + r" " + field_name + r";"
            match = re.search(pattern, body)
            self.assertIsNotNone(
                match, "Missing field in GaussianSplatCPU: " + type_name + " " + field_name)
            positions.append(match.start())
        self.assertEqual(positions, sorted(positions), "GaussianSplatCPU fields are out of contract order")

    def test_cs_struct_is_64_bytes(self):
        # 16 floats: pos(3) + opacity(1) + colorDC(3) + pad0(1) + scale(3) + pad1(1) + quat(4).
        self.assertEqual(16 * 4, 64)
        text = read_text(PLY_LOADER)
        self.assertIn("kStrideBytes = 64", text)
        self.assertIn("Marshal.SizeOf(typeof(GaussianSplatCPU))", text)

    def test_hlsl_struct_matches_cs(self):
        text = read_text(COMPUTE_SHADER)
        match = re.search(r"struct GaussianSplatGPU\s*\{(.*?)\};", text, re.S)
        self.assertIsNotNone(match, "GaussianSplatGPU struct not found in compute shader")
        body = match.group(1)
        expected = [
            ("float3", "pos"),
            ("float", "opacityLinear"),
            ("float3", "colorDC"),
            ("float", "pad0"),
            ("float3", "scaleLinear"),
            ("float", "pad1"),
            ("float4", "rotQuat"),
        ]
        positions = []
        for type_name, field_name in expected:
            pattern = type_name + r"\s+" + field_name + r"\s*;"
            field = re.search(pattern, body)
            self.assertIsNotNone(
                field, "HLSL GaussianSplatGPU missing " + type_name + " " + field_name)
            positions.append(field.start())
        self.assertEqual(positions, sorted(positions), "HLSL splat struct fields are out of contract order")

    def test_hlsl_splat_stride_is_64_bytes(self):
        text = read_text(COMPUTE_SHADER)
        match = re.search(r"struct GaussianSplatGPU\s*\{(.*?)\};", text, re.S)
        body = match.group(1)
        floats = 0
        for line in body.splitlines():
            line = line.strip()
            if not line or line.startswith("//"):
                continue
            token = line.split()[0]
            if token == "float3":
                floats += 3
            elif token == "float4":
                floats += 4
            elif token == "float":
                floats += 1
        self.assertEqual(floats * 4, 64, "HLSL GaussianSplatGPU stride must be exactly 64 bytes")

    def test_splat_proj_stride_is_96_bytes(self):
        text = read_text(COMPUTE_SHADER)
        match = re.search(r"struct SplatProj\s*\{(.*?)\};", text, re.S)
        self.assertIsNotNone(match, "SplatProj struct not found")
        body = match.group(1)
        float4_count = 0
        uint4_count = 0
        for line in body.splitlines():
            line = line.strip()
            if not line or line.startswith("//"):
                continue
            token = line.split()[0]
            if token == "float4":
                float4_count += 1
            elif token == "uint4":
                uint4_count += 1
        self.assertEqual(float4_count, 5)
        self.assertEqual(uint4_count, 1)
        self.assertEqual((float4_count + uint4_count) * 16, 96)

    def test_renderer_uses_matching_proj_stride(self):
        text = read_text(RENDERER)
        self.assertIn("SplatProjStride = 96", text)


class TestShaderBindings(unittest.TestCase):
    def test_compute_kernels_declared(self):
        text = read_text(COMPUTE_SHADER)
        self.assertIn("#pragma kernel CSPreprocessAndProject", text)
        self.assertIn("#pragma kernel CSInitSortKeys", text)
        self.assertIn("#pragma kernel CSBitonicSortStep", text)

    def test_compute_covariance_math_present(self):
        text = read_text(COMPUTE_SHADER)
        self.assertIn("BuildCovariance3D", text)
        self.assertIn("R S S^T R^T", text)
        self.assertIn("J W Sigma W^T J^T", text)

    def test_compute_frustum_culling_six_planes(self):
        text = read_text(COMPUTE_SHADER)
        self.assertIn("_FrustumPlanes[6]", text)
        self.assertIn("_EnableFrustumCulling", text)
        self.assertIn("for (int p = 0; p < 6; p++)", text)

    def test_compute_distance_lod(self):
        text = read_text(COMPUTE_SHADER)
        self.assertIn("_EnableDistanceLod", text)
        self.assertIn("_LodNearDistance", text)
        self.assertIn("_MaxRenderDistance", text)

    def test_compute_bitonic_sort_descending(self):
        text = read_text(COMPUTE_SHADER)
        self.assertIn("_SortStage", text)
        self.assertIn("_SortStride", text)
        self.assertIn("descendingBlock", text)

    def test_compute_sh_and_lighting(self):
        text = read_text(COMPUTE_SHADER)
        self.assertIn("SH_C0", text)
        self.assertIn("SH_C1", text)
        self.assertIn("_DynamicLightTint", text)
        self.assertIn("_PointLightColor", text)

    def test_render_shader_name_and_resource_path(self):
        text = read_text(RENDER_SHADER)
        self.assertIn('Shader "CG3DGS/GaussianSplatRender"', text)

    def test_render_shader_6_vertices_per_quad(self):
        text = read_text(RENDER_SHADER)
        self.assertIn("v.vertexID / 6", text)
        self.assertIn("v.vertexID % 6", text)

    def test_render_shader_depth_prepass(self):
        text = read_text(RENDER_SHADER)
        self.assertIn("SV_Depth", text)
        self.assertIn("DEPTH_PREPASS", text)
        self.assertIn("_DepthWriteThreshold", text)

    def test_render_shader_discards_low_alpha(self):
        text = read_text(RENDER_SHADER)
        self.assertIn("clip(alpha - (1.0 / 255.0))", text)

    def test_render_shader_debug_modes(self):
        text = read_text(RENDER_SHADER)
        for mode in ["_DebugMode == 1", "_DebugMode == 2", "_DebugMode == 3",
                     "_DebugMode == 4", "_DebugMode == 5"]:
            self.assertIn(mode, text, "Missing debug mode branch: " + mode)

    def test_blinn_phong_terms(self):
        text = read_text(BLINN_PHONG_SHADER)
        self.assertIn('Shader "CG3DGS/CustomBlinnPhongShadow"', text)
        self.assertIn("ForwardBase", text)
        self.assertIn("ForwardAdd", text)
        self.assertIn("ShadowCaster", text)
        self.assertIn("dot(N, lightDir)", text)
        self.assertIn("dot(N, halfDir)", text)
        self.assertIn("pow(ndoth, _Shininess)", text)
        self.assertIn("SHADOW_ATTENUATION", text)
        self.assertIn("AutoLight.cginc", text)
        self.assertIn("UnityShadowLibrary.cginc", text)
        self.assertIn("ShadeSH9", text)

    def test_shadow_catcher(self):
        text = read_text(SHADOW_CATCHER_SHADER)
        self.assertIn('Shader "CG3DGS/ShadowCatcherProxy"', text)
        self.assertIn("SHADOW_ATTENUATION", text)
        self.assertIn("Blend DstColor Zero", text)
        self.assertIn("_PointPoolStrength", text)

    def test_renderer_resource_paths(self):
        text = read_text(RENDERER)
        self.assertIn('"Shaders/GaussianSplatCompute"', text)
        self.assertIn('"Shaders/GaussianSplatRender"', text)
        self.assertIn("Resources.Load<ComputeShader>", text)
        self.assertIn("Resources.Load<Shader>", text)

    def test_frustum_planes_bound_as_constant_array(self):
        # float4 _FrustumPlanes[6] is a cbuffer array, not a StructuredBuffer: it must be
        # bound with SetVectorArray or the compute stage silently reads zeroed planes.
        text = read_text(RENDERER)
        self.assertIn('SetVectorArray("_FrustumPlanes"', text)
        self.assertNotIn('SetBuffer(preprocessKernel, "_FrustumPlanes"', text)

    def test_sh_rest_buffer_always_bound(self):
        # Unbound StructuredBuffers are undefined on Metal: the renderer must always bind
        # _ShRest1 (fallback buffer when SH1 data is absent).
        text = read_text(RENDERER)
        self.assertIn("shRest1FallbackBuffer", text)
        self.assertIn('SetBuffer(preprocessKernel, "_ShRest1"', text)

    def test_renderer_contract_properties(self):
        text = read_text(RENDERER)
        for token in [
            "public int TotalSplatCount",
            "public int VisibleSplatCount",
            "public SplatDebugMode DebugMode",
            "public bool EnableFrustumCulling",
            "public bool EnableDistanceLod",
            "public float LodNearDistance",
            "public float GlobalScaleMultiplier",
            "public Color DynamicLightTint",
            "public Vector3 PointLightPos",
            "public Color PointLightColor",
            "public float PointLightRange",
            "public bool EnableDepthSorting",
            "public void LoadSceneSplatData",
            "public void ReleaseBuffers",
            "public bool RaycastEllipsoid",
        ]:
            self.assertIn(token, text, "Renderer missing contract member: " + token)

    def test_manifest_contract(self):
        text = read_text(MANIFEST)
        for token in [
            "LoadFromJson",
            "LoadSceneFolder",
            "LoadSceneIndex",
        ]:
            self.assertIn(token, text)
        self.assertIn("unity_yup_leveled", text)

    def test_ply_loader_contract(self):
        text = read_text(PLY_LOADER)
        self.assertIn("public static GaussianSplatCPU[] LoadPly(string filePath, out int shDegree)", text)
        self.assertIn("binary_little_endian", text)
        self.assertIn("ascii", text)

    def test_obj_loader_contract(self):
        text = read_text(OBJ_LOADER)
        self.assertIn("public static Mesh LoadObjMesh(string filePath)", text)

    def test_debug_mode_enum_values(self):
        text = read_text(RENDERER)
        expected = [
            ("NormalSH", "0"),
            ("EllipsoidGeometry", "1"),
            ("DepthOrderHeatmap", "2"),
            ("DiffuseVsFullSH", "3"),
            ("ColliderOverlay", "4"),
            ("NprStylizedToon", "5"),
        ]
        for name, value in expected:
            pattern = r"\b" + name + r"\s*=\s*" + value + r"\b"
            self.assertRegex(text, pattern, "Enum value mismatch for " + name)


class TestMathematicalFoundations(unittest.TestCase):
    """Numerically verify the EWA projection math mirrored in the compute shader."""

    def test_covariance_symmetric_positive_semi_definite(self):
        import math
        scale = (0.8, 0.3, 0.1)
        # 45 degree rotation about the Y axis.
        half = math.radians(45.0) * 0.5
        qw = math.cos(half)
        qx = 0.0
        qy = math.sin(half)
        qz = 0.0

        xx, yy, zz = qx * qx, qy * qy, qz * qz
        xy, xz, yz = qx * qy, qx * qz, qy * qz
        wx, wy, wz = qw * qx, qw * qy, qw * qz

        r = [
            [1 - 2 * (yy + zz), 2 * (xy - wz), 2 * (xz + wy)],
            [2 * (xy + wz), 1 - 2 * (xx + zz), 2 * (yz - wx)],
            [2 * (xz - wy), 2 * (yz + wx), 1 - 2 * (xx + yy)],
        ]
        m = [[r[i][j] * scale[i] for j in range(3)] for i in range(3)]
        cov = [[sum(m[i][k] * m[j][k] for k in range(3)) for j in range(3)] for i in range(3)]

        for i in range(3):
            for j in range(3):
                self.assertAlmostEqual(cov[i][j], cov[j][i], places=9)
        for i in range(3):
            self.assertGreaterEqual(cov[i][i], 0.0)

        # Determinant equals (s0 s1 s2)^2 for a pure rotation times scale.
        det = (cov[0][0] * (cov[1][1] * cov[2][2] - cov[1][2] * cov[2][1])
               - cov[0][1] * (cov[1][0] * cov[2][2] - cov[1][2] * cov[2][0])
               + cov[0][2] * (cov[1][0] * cov[2][1] - cov[1][1] * cov[2][0]))
        expected = (scale[0] * scale[1] * scale[2]) ** 2
        self.assertAlmostEqual(det, expected, places=9)

    def test_ewa_projection_reduces_to_j_sigma_jt(self):
        import math
        # Covariance diagonal in view space and J for fx = fy = 100 at depth 4, centered.
        cov = [[0.4, 0.0, 0.0], [0.0, 0.1, 0.0], [0.0, 0.0, 0.02]]
        fx = fy = 100.0
        depth = 4.0
        tx, ty = 0.0, 0.0
        inv_z = 1.0 / depth
        inv_z2 = inv_z * inv_z
        j0 = [fx * inv_z, 0.0, fx * tx * inv_z2]
        j1 = [0.0, fy * inv_z, fy * ty * inv_z2]
        J = [j0, j1]

        # cov2d = J cov J^T
        tmp = [[sum(J[i][k] * cov[k][l] for k in range(3)) for l in range(3)] for i in range(2)]
        cov2d = [[sum(tmp[i][k] * J[j][k] for k in range(3)) for j in range(2)] for i in range(2)]

        self.assertAlmostEqual(cov2d[0][0], 0.4 * (fx / depth) ** 2, places=9)
        self.assertAlmostEqual(cov2d[1][1], 0.1 * (fy / depth) ** 2, places=9)
        self.assertAlmostEqual(cov2d[0][1], 0.0, places=9)

    def test_ewa_offcenter_jacobian_sign(self):
        # Off-center pixel derivative sign: px = fx * tx / (-tz) with tz = -depth.
        fx = 100.0
        depth = 4.0
        tx = 1.5
        tz = -depth
        # Numerical derivative of px with respect to tz.
        eps = 1e-6
        px_plus = fx * tx / (-(tz + eps))
        px_minus = fx * tx / (-(tz - eps))
        numeric = (px_plus - px_minus) / (2 * eps)
        # Analytical Jacobian entry used in the compute shader (positive convention).
        analytic = fx * tx / (depth * depth)
        self.assertAlmostEqual(numeric, analytic, places=4)

    def test_bitonic_compare_exchange_sorts_back_to_front(self):
        # Python mirror of CSBitonicSortStep: descending by view depth with -1e30 padding.
        keys = [3.0, -1e30, 7.5, 1.0, 2.0, -1e30, 5.0, 0.5]
        n = len(keys)
        stage = 2
        while stage <= n:
            stride = stage >> 1
            while stride > 0:
                for i in range(n):
                    j = i ^ stride
                    if j <= i:
                        continue
                    descending_block = (i & stage) == 0
                    if descending_block:
                        swap = keys[i] < keys[j]
                    else:
                        swap = keys[i] > keys[j]
                    if swap:
                        keys[i], keys[j] = keys[j], keys[i]
                stride >>= 1
            stage <<= 1
        self.assertEqual(keys, sorted(keys, reverse=True))

    def test_bitonic_network_random_property(self):
        # Randomized property test: real depths come out descending (back-to-front) and
        # every -1e30 padded key sinks to the tail, exactly matching the compute shader.
        import random
        random.seed(7)
        for _ in range(200):
            count = random.randint(1, 9)
            reals = [random.uniform(0.5, 50.0) for _ in range(count)]
            n = 1
            while n < count:
                n <<= 1
            keys = reals + [-1e30] * (n - count)
            stage = 2
            while stage <= n:
                stride = stage >> 1
                while stride > 0:
                    for i in range(n):
                        j = i ^ stride
                        if j <= i:
                            continue
                        descending_block = (i & stage) == 0
                        swap = keys[i] < keys[j] if descending_block else keys[i] > keys[j]
                        if swap:
                            keys[i], keys[j] = keys[j], keys[i]
                    stride >>= 1
                stage <<= 1
            expected = sorted(reals, reverse=True) + [-1e30] * (n - count)
            self.assertEqual(keys, expected)


class TestNoEmojis(unittest.TestCase):
    def _iter_project_files(self):
        roots = [
            os.path.join(REPO_ROOT, "unity_project", "Assets", "Scripts", "Core"),
            os.path.join(REPO_ROOT, "unity_project", "Assets", "Resources", "Shaders"),
            os.path.join(REPO_ROOT, "unity_project", "ProjectSettings"),
        ]
        for root in roots:
            if not os.path.isdir(root):
                continue
            for base, _dirs, files in os.walk(root):
                for name in files:
                    yield os.path.join(base, name)

    def test_no_emojis_in_code_or_settings(self):
        emoji_pattern = re.compile(
            "[\U0001F000-\U0001FAFF\U00002600-\U000027BF\U0001F1E6-\U0001F1FF]")
        offenders = []
        for path in self._iter_project_files():
            try:
                text = read_text(path)
            except (UnicodeDecodeError, OSError):
                continue
            if emoji_pattern.search(text):
                offenders.append(os.path.relpath(path, REPO_ROOT))
        self.assertEqual(offenders, [], "Emoji characters found in: " + ", ".join(offenders))

    def test_no_emojis_in_tests(self):
        emoji_pattern = re.compile(
            "[\U0001F000-\U0001FAFF\U00002600-\U000027BF\U0001F1E6-\U0001F1FF]")
        text = read_text(os.path.abspath(__file__))
        self.assertIsNone(emoji_pattern.search(text), "Emoji characters found in test file")


if __name__ == "__main__":
    unittest.main()
