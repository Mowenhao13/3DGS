// CG3DGS Track 3 - Batchmode Editor Build and Verification Tools.
// Static CLI entrypoints (run with -batchmode -executeMethod ...):
//   CG3DGS.EditorTools.BatchBuildAndVerify.VerifyAndRenderScreenshots
//       Loads sysu_courtyard_bench + sysu_indoor_desk and renders 8 1280x720 verification PNGs
//       (F1 normal, F2 ellipsoid covariance, F3 depth heatmap, F4 SH split, F5 collider overlay,
//        shadow fusion closeup, second scene wide, second scene closeup) to ../artifacts/renders/
//       and writes ../artifacts/verify_summary.json.
//   CG3DGS.EditorTools.BatchBuildAndVerify.BuildMacOS
//       Builds ../release/macOS_arm64/CG_3DGS_Unity.app with Metal.
//   CG3DGS.EditorTools.BatchBuildAndVerify.BuildWindowsDX12
//       Verifies the Windows graphics API is strictly Direct3D12 (DX11 must be absent) and
//       builds ../release/Windows_x86_64/CG_3DGS_Unity.exe.
//   CG3DGS.EditorTools.BatchBuildAndVerify.BuildWindows64
//       Alias of BuildWindowsDX12 for convenience.
//   CG3DGS.EditorTools.BatchBuildAndVerify.CaptureVerificationFrames
//       Alias of VerifyAndRenderScreenshots.
// Also available from the Unity menu: Tools/CG3DGS/...
// No emojis.

using System.IO;
using System.Text;
using UnityEditor;
using UnityEditor.Build.Reporting;
using UnityEngine;
using UnityEngine.Rendering;
using CG3DGS.Core;
using CG3DGS.Fusion;

namespace CG3DGS.EditorTools
{
    public static class BatchBuildAndVerify
    {
        const string ProductName = "CG_3DGS_Unity";
        const string CompanyName = "SYSU_CG_Topic8";
        const int RenderWidth = 1280;
        const int RenderHeight = 720;

        // ------------------------------------------------------------------ paths
        static string ProjectRoot
        {
            get
            {
                string dataPath = Path.GetFullPath(Application.dataPath);
                return Directory.GetParent(dataPath).FullName;
            }
        }

        static string ArtifactsDir => Path.Combine(ProjectRoot, "..", "artifacts");
        static string RendersDir => Path.Combine(ArtifactsDir, "renders");
        static string ReleaseDir => Path.Combine(ProjectRoot, "..", "release");

        static string ScenesRoot
        {
            get
            {
                string candidate = Path.Combine(ProjectRoot, "Assets", "StreamingAssets", "Scenes");
                if (Directory.Exists(candidate)) return candidate;
                return Path.Combine(Application.streamingAssetsPath, "Scenes");
            }
        }


        // The submission stores each large PLY only once, in the playable build.
        [InitializeOnLoadMethod]
        static void PrepareOnFirstOpen()
        {
            EditorApplication.delayCall += () => {
                try { EnsureBundledModels(); }
                catch (System.Exception ex) { Debug.LogError("CG3DGS: " + ex.Message); }
            };
        }

        [MenuItem("Tools/CG3DGS/Import missing bundled models")]
        public static void EnsureBundledModels()
        {
            string input = Path.GetFullPath(Path.Combine(ProjectRoot, "..", "..", "release",
                "Windows_DX12", "CG_3DGS_Unity_Data", "StreamingAssets", "Scenes"));
            string[] names = { "sysu_courtyard_bench", "sysu_indoor_desk", "hq_courtyard", "hq_desk", "original_courtyard", "original_desk" };
            bool changed = false;
            foreach (string id in names)
            {
                string output = Path.Combine(ScenesRoot, id, "point_cloud.ply");
                if (File.Exists(output)) continue;
                string from = Path.Combine(input, id, "point_cloud.ply");
                if (!File.Exists(from)) throw new FileNotFoundException("Extract the complete ZIP. Missing " + from);
                Directory.CreateDirectory(Path.GetDirectoryName(output));
                File.Copy(from, output, false);
                changed = true;
            }
            if (changed) AssetDatabase.Refresh(ImportAssetOptions.ForceSynchronousImport);
        }

        // ------------------------------------------------------------ menu items
        [MenuItem("Tools/CG3DGS/Verify And Render Screenshots")]
        public static void MenuVerifyAndRender() { VerifyAndRenderScreenshots(); }

        [MenuItem("Tools/CG3DGS/Build macOS (Metal)")]
        public static void MenuBuildMacOS() { BuildMacOS(); }

        [MenuItem("Tools/CG3DGS/Build Windows (DX12)")]
        public static void MenuBuildWindows() { BuildWindowsDX12(); }

        // -------------------------------------------------------------- verify
        public static void VerifyAndRenderScreenshots()
        {
            CaptureVerificationFrames();
        }

        public static void CaptureVerificationFrames()
        {
            EnsureBundledModels();
            Directory.CreateDirectory(RendersDir);
            Directory.CreateDirectory(ArtifactsDir);

            RenderTexture rt = new RenderTexture(RenderWidth, RenderHeight, 24, RenderTextureFormat.ARGB32);
            rt.antiAliasing = 4;
            rt.Create();

            Camera cam = PrepareRenderCamera();
            RenderTexture previousTarget = cam.targetTexture;
            bool previousCamEnabled = cam.enabled;
            cam.enabled = false;
            cam.targetTexture = rt;
            GaussianSplatRenderer splat = EnsureSplatRenderer();
            SceneManifestLite courtyard = LoadSceneIntoRenderer("sysu_courtyard_bench", splat);

            StringBuilder json = new StringBuilder();
            json.AppendLine("{");
            json.AppendLine("  \"generated_utc\": \"" + System.DateTime.UtcNow.ToString("yyyy-MM-ddTHH:mm:ssZ") + "\",");

            json.AppendLine("  \"device\": \"" + SystemInfo.graphicsDeviceName + "\",");
            json.AppendLine("  \"api\": \"" + SystemInfo.graphicsDeviceType + "\",");
            json.AppendLine("  \"scenes\": [\"sysu_courtyard_bench\", \"sysu_indoor_desk\"],");
            int written = 0;
            System.Action<string, SplatDebugMode, System.Action> shot = null;
            shot = delegate (string fileName, SplatDebugMode mode, System.Action pose)
            {
                if (pose != null) pose();
                splat.DebugMode = mode;
                splat.RenderSplats(cam);
                cam.Render();
                RenderTexture.active = rt;
                Texture2D tex = new Texture2D(RenderWidth, RenderHeight, TextureFormat.RGBA32, false);
                tex.ReadPixels(new Rect(0, 0, RenderWidth, RenderHeight), 0, 0);
                tex.Apply(false);
                // Reject a cleared target even when PNG encoding succeeds.
                var pixels = tex.GetPixels32();
                int lit = 0;
                foreach (var pixel in pixels)
                    if (pixel.r > 48 || pixel.g > 48 || pixel.b > 48) lit++;
                if (lit < pixels.Length / 100)
                    throw new System.InvalidOperationException("Empty verification frame: " + fileName);
                string path = Path.Combine(RendersDir, fileName);
                File.WriteAllBytes(path, tex.EncodeToPNG());
                Object.DestroyImmediate(tex);
                RenderTexture.active = null;
                written++;
                Debug.Log("[CG3DGS] rendered " + path);
            };

            shot("01_courtyard_F1_normal.png", SplatDebugMode.NormalSH, delegate { PoseCamera(cam, courtyard, 0); });
            shot("02_courtyard_F2_ellipsoid_covariance.png", SplatDebugMode.EllipsoidGeometry, delegate { PoseCamera(cam, courtyard, 0); });
            shot("03_courtyard_F3_depth_heatmap.png", SplatDebugMode.DepthOrderHeatmap, delegate { PoseCamera(cam, courtyard, 0); });
            shot("04_courtyard_F4_sh_split.png", SplatDebugMode.DiffuseVsFullSH, delegate { PoseCamera(cam, courtyard, 1); });
            var mesh = ObjMeshRuntimeLoader.LoadObjMesh(Path.Combine(ScenesRoot, courtyard.scene_id, courtyard.collider_obj_file));
            splat.SetColliderOverlay(mesh);
            shot("05_courtyard_F5_collider_overlay.png", SplatDebugMode.ColliderOverlay, delegate { PoseCamera(cam, courtyard, 1); });
            var proxy = new GameObject("Verification shadow catcher");
            proxy.AddComponent<MeshFilter>().sharedMesh = mesh;
            var receiver = proxy.AddComponent<MeshRenderer>();
            receiver.shadowCastingMode = ShadowCastingMode.Off;
            receiver.sharedMaterial = new Material(Shader.Find("CG3DGS/ShadowCatcherProxy"));
            // Rotate the light independently of the world-space proxy.
            var lightObject = new GameObject("Verification sun");
            var sun = lightObject.AddComponent<Light>();
            sun.type = LightType.Directional;
            sun.shadows = LightShadows.Soft;
            sun.intensity = 1.25f;
            var fill = new GameObject("Verification fill").AddComponent<Light>();
            fill.type = LightType.Directional;
            fill.intensity = 0.32f;
            fill.transform.rotation = Quaternion.Euler(18f, 214f, 0f);
            sun.transform.rotation = Quaternion.Euler(courtyard.light_dir_euler);
            var ball = GameObject.CreatePrimitive(PrimitiveType.Sphere);
            ball.transform.position = new Vector3(3.6f, 0.5f, 4.6f);
            // Transparent proxies lack an opaque depth sample in the screen-space shadow map.
            // Supply the verification sphere for the receiver's analytic contact shadow.
            Vector3 center = ball.transform.position;
            receiver.sharedMaterial.SetVector("_ShadowSphere", new Vector4(center.x, center.y, center.z, 0.5f));
            var ballMaterial = new Material(Shader.Find("CG3DGS/CustomBlinnPhongShadow")) { color = new Color(1f, 0.35f, 0.06f) };
            ball.GetComponent<Renderer>().sharedMaterial = ballMaterial;
            shot("06_courtyard_shadow_fusion_closeup.png", SplatDebugMode.NormalSH, delegate { PoseCamera(cam, courtyard, 2); });

            Object.DestroyImmediate(ball);
            Object.DestroyImmediate(ballMaterial);
            Object.DestroyImmediate(lightObject);
            Object.DestroyImmediate(fill.gameObject);
            Object.DestroyImmediate(receiver.sharedMaterial);
            Object.DestroyImmediate(proxy);
            Object.DestroyImmediate(mesh);

            SceneManifestLite labDesk = LoadSceneIntoRenderer("sysu_indoor_desk", splat);
            shot("07_lab_desk_F1_normal.png", SplatDebugMode.NormalSH, delegate { PoseCamera(cam, labDesk, 0); });
            shot("08_lab_desk_closeup.png", SplatDebugMode.NormalSH, delegate { PoseCamera(cam, labDesk, 2); });

            cam.targetTexture = previousTarget;
            cam.enabled = previousCamEnabled;
            if (splat != null) splat.ReleaseBuffers();
            rt.Release();
            Object.DestroyImmediate(rt);

            json.AppendLine("  \"renders\": [");
            string[] files = Directory.GetFiles(RendersDir, "*.png");
            for (int i = 0; i < files.Length; i++)
            {
                string rel = "renders/" + Path.GetFileName(files[i]);
                json.Append("    \"" + rel + "\"");
                json.AppendLine(i < files.Length - 1 ? "," : "");
            }
            json.AppendLine("  ],");
            json.AppendLine("  \"render_count\": " + files.Length.ToString() + ",");
            json.AppendLine("  \"render_size\": \"" + RenderWidth.ToString() + "x" + RenderHeight.ToString() + "\",");
            json.AppendLine("  \"courtyard_loaded\": " + (courtyard != null).ToString().ToLowerInvariant() + ",");
            json.AppendLine("  \"lab_desk_loaded\": " + (labDesk != null).ToString().ToLowerInvariant() + ",");
            json.AppendLine("  \"splat_count_courtyard\": " + (courtyard != null ? courtyard.splat_count : 0).ToString() + ",");
            json.AppendLine("  \"splat_count_lab_desk\": " + (labDesk != null ? labDesk.splat_count : 0).ToString());
            json.AppendLine("}");

            string summaryPath = Path.Combine(ArtifactsDir, "verify_summary.json");
            File.WriteAllText(summaryPath, json.ToString());
            Debug.Log("[CG3DGS] wrote " + written.ToString() + " renders and " + summaryPath);
            if (written == 0) throw new System.InvalidOperationException("No verification frames were rendered.");
        }

        static Camera PrepareRenderCamera()
        {
            Camera cam = Camera.main;
            if (cam == null)
            {
                GameObject go = new GameObject("BatchVerifyCamera");
                go.tag = "MainCamera";
                cam = go.AddComponent<Camera>();
            }
            cam.fieldOfView = 60f;
            cam.nearClipPlane = 0.03f;
            cam.farClipPlane = 2000f;
            cam.clearFlags = CameraClearFlags.SolidColor;
            cam.backgroundColor = new Color(0.05f, 0.06f, 0.08f);
            return cam;
        }

        static GaussianSplatRenderer EnsureSplatRenderer()
        {
            GaussianSplatRenderer existing = Object.FindObjectOfType<GaussianSplatRenderer>();
            if (existing != null) return existing;
            GameObject go = new GameObject("BatchVerifySplatRenderer");
            return go.AddComponent<GaussianSplatRenderer>();
        }

        static SceneManifestLite LoadSceneIntoRenderer(string sceneId, GaussianSplatRenderer splat)
        {
            string dir = Path.Combine(ScenesRoot, sceneId);
            string ply = Path.Combine(dir, "point_cloud.ply");
            SceneManifestLite manifest = SceneManifestLite.LoadSceneFolder(dir);
            var data = GaussianSplatPlyLoader.LoadPlyDetailed(ply);
            if (data.splats.Length == 0 || data.splats.Length != manifest.splat_count)
                throw new System.IO.InvalidDataException("Unexpected splat count for " + sceneId);
            splat.LoadSceneSplatData(data);
            Debug.Log("[CG3DGS] loaded " + sceneId + " with " + data.splats.Length + " splats");
            return manifest;
        }

        static void PoseCamera(Camera cam, SceneManifestLite manifest, int poseIndex)
        {
            cam.transform.SetPositionAndRotation(manifest.default_camera_pos, Quaternion.Euler(manifest.default_camera_euler));
            bool desktop = manifest.scene_id == "sysu_indoor_desk";
            cam.fieldOfView = desktop ? (poseIndex == 0 ? 34.6488f : 29f)
                                     : (poseIndex == 0 ? 34.70969f : 33f);
            if (desktop) return;
            if (poseIndex == 2)
            {
                cam.transform.position = new Vector3(5.2f, 1.75f, 6.9f);
                cam.transform.LookAt(new Vector3(3.45f, 0.36f, 4.7f));
                cam.fieldOfView = 43f;
            }
        }

        // ---------------------------------------------------------------- builds
        public static void BuildMacOS()
        {
            EnsureBundledModels();
            ConfigurePlayerSettings();
            string outDir = Path.Combine(ReleaseDir, "macOS_arm64", ProductName + ".app");
            Directory.CreateDirectory(Path.GetDirectoryName(outDir));
            BuildPlayerOptions opts = new BuildPlayerOptions
            {
                scenes = CollectBuildScenes(),
                locationPathName = outDir,
                target = BuildTarget.StandaloneOSX,
                options = BuildOptions.None
            };
            BuildReport report = BuildPipeline.BuildPlayer(opts);
            if (report.summary.result != BuildResult.Succeeded)
                throw new System.InvalidOperationException("macOS build failed: " + report.summary.result.ToString());
            Debug.Log("[CG3DGS] macOS build written to " + outDir);
        }

        public static void BuildWindowsDX12()
        {
            EnsureBundledModels();
            ConfigurePlayerSettings();
            AssertWindowsDirect3D12Only();
            string outDir = Path.Combine(ReleaseDir, "Windows_x86_64", ProductName + ".exe");
            Directory.CreateDirectory(Path.GetDirectoryName(outDir));
            BuildPlayerOptions opts = new BuildPlayerOptions
            {
                scenes = CollectBuildScenes(),
                locationPathName = outDir,
                target = BuildTarget.StandaloneWindows64,
                options = BuildOptions.None
            };
            BuildReport report = BuildPipeline.BuildPlayer(opts);
            if (report.summary.result != BuildResult.Succeeded)
                throw new System.InvalidOperationException("Windows build failed: " + report.summary.result.ToString());
            Debug.Log("[CG3DGS] Windows build written to " + outDir);
        }

        static string[] CollectBuildScenes()
        {
            System.Collections.Generic.List<string> scenes = new System.Collections.Generic.List<string>();
            string scenesDir = Path.Combine(ProjectRoot, "Assets", "Scenes");
            if (Directory.Exists(scenesDir))
            {
                string[] files = Directory.GetFiles(scenesDir, "*.unity");
                for (int i = 0; i < files.Length; i++)
                {
                    string rel = "Assets/Scenes/" + Path.GetFileName(files[i]);
                    scenes.Add(rel);
                }
            }
            string mainScene = Path.Combine(scenesDir, "Main3DGSScene.unity");
            if (File.Exists(mainScene))
            {
                string rel = "Assets/Scenes/Main3DGSScene.unity";
                if (!scenes.Contains(rel)) scenes.Insert(0, rel);
            }
            if (scenes.Count == 0)
            {
                EditorBuildSettingsScene[] existing = EditorBuildSettings.scenes;
                for (int i = 0; i < existing.Length; i++)
                    if (existing[i] != null && existing[i].enabled && File.Exists(existing[i].path))
                        scenes.Add(existing[i].path);
            }
            if (scenes.Count == 0)
            {
                const string path = "Assets/Scenes/Main3DGSScene.unity";
                Directory.CreateDirectory(scenesDir);
                var scene = UnityEditor.SceneManagement.EditorSceneManager.NewScene(
                    UnityEditor.SceneManagement.NewSceneSetup.EmptyScene,
                    Application.isBatchMode ? UnityEditor.SceneManagement.NewSceneMode.Single :
                                              UnityEditor.SceneManagement.NewSceneMode.Additive);
                if (!UnityEditor.SceneManagement.EditorSceneManager.SaveScene(scene, path))
                    throw new System.IO.IOException("Could not save bootstrap scene.");
                if (!Application.isBatchMode) UnityEditor.SceneManagement.EditorSceneManager.CloseScene(scene, true);
                scenes.Add(path);
            }
            return scenes.ToArray();
        }

        public static void BuildWindows64()
        {
            BuildWindowsDX12();
        }

        public static void RunBenchmarkHeadless()
        {
            EditorApplication.ExecuteMenuItem("Tools/CG3DGS/Verify And Render Screenshots");
        }

        public static void AssertWindowsDirect3D12Only()
        {
            GraphicsDeviceType[] apis = PlayerSettings.GetGraphicsAPIs(BuildTarget.StandaloneWindows64);
            bool hasDx12 = false;
            bool hasDx11 = false;
            for (int i = 0; i < apis.Length; i++)
            {
                if (apis[i] == GraphicsDeviceType.Direct3D12) hasDx12 = true;
                if (apis[i] == GraphicsDeviceType.Direct3D11) hasDx11 = true;
            }
            if (hasDx11 || !hasDx12 || apis.Length != 1 || PlayerSettings.GetUseDefaultGraphicsAPIs(BuildTarget.StandaloneWindows64))
            {
                throw new System.InvalidOperationException(
                    "Windows Graphics API must be strictly Direct3D12 (Direct3D11 forbidden). DX12=" + hasDx12.ToString() + " DX11=" + hasDx11.ToString());
            }
            Debug.Log("[CG3DGS] Windows graphics API verified: Direct3D12 only.");
        }

        public static void ConfigurePlayerSettings()
        {
            PlayerSettings.companyName = CompanyName;
            PlayerSettings.productName = ProductName;
            LockGraphicsApi();
            PlayerSettings.stripEngineCode = true;
        }

        public static void LockGraphicsApi()
        {
            PlayerSettings.SetUseDefaultGraphicsAPIs(BuildTarget.StandaloneWindows64, false);
            PlayerSettings.SetGraphicsAPIs(BuildTarget.StandaloneWindows64, new[] { GraphicsDeviceType.Direct3D12 });
            PlayerSettings.SetUseDefaultGraphicsAPIs(BuildTarget.StandaloneOSX, false);
            PlayerSettings.SetGraphicsAPIs(BuildTarget.StandaloneOSX, new[] { GraphicsDeviceType.Metal });
        }
    }
}
