// CG3DGS Track 3 - Performance Benchmark Panel and Live HUD.
// Chinese HUD (H toggle) showing: current scene, render mode (F1..F7), FPS + frame time,
// visible/total splats with culling ratio, frustum culling (C) and distance LOD (Shift+L) toggles,
// sun angle slider, camera mode, and a controls cheat sheet.
// F9 runs a deterministic 180-frame orbit benchmark across 3 stages and writes
// benchmark_fps_report.csv. Also reports ContextGS-inspired compactness telemetry:
// raw PLY MiB vs active GPU splat-buffer MiB and the effective pruning/culling compression ratio.
// No emojis.

using System.Collections;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Text;
using UnityEngine;
using CG3DGS.Core;
using CG3DGS.Fusion;
using CG3DGS.Interaction;

namespace CG3DGS.Perf
{
    public sealed class PerfBenchmarkPanel : MonoBehaviour
    {
        [Header("HUD")]
        public KeyCode hudToggleKey = KeyCode.H;
        public KeyCode benchmarkKey = KeyCode.F9;
        public int hudFontSize = 14;

        [Header("Benchmark")]
        public int framesPerStage = 180;
        const int ActiveBytesPerSplat = 64 + 96; // GaussianSplatCPU + SplatProj
        public float orbitRadius = 8.0f;
        public float orbitHeight = 3.0f;
        public string reportFileName = "benchmark_fps_report.csv";

        public bool HudVisible { get; private set; } = false;
        public void SetHudVisible(bool visible) { HudVisible = visible; if (visible) RefreshTelemetry(); }
        public bool BenchmarkRunning { get; private set; }
        public string BenchmarkStage { get; private set; } = "空闲 (idle)";
        public float CurrentFps { get; private set; }
        public float AvgFps { get; private set; }
        public float OnePercentLowFps { get; private set; }
        public float FrameTimeMs { get; private set; }
        public int TotalSplats { get; private set; }
        public int VisibleSplats { get; private set; }
        public float CullingRatioPercent { get; private set; }
        public float RawPlyMiB { get; private set; }
        public float GpuSplatBufferMiB { get; private set; }
        public float CompactnessRatio { get; private set; }
        public string LastReportPath { get; private set; } = "";
        public string SunSliderLabel => "太阳高度角 (Sun Pitch): " + _sunPitchSlider.ToString("F0") + " 度";
        public static bool ShowOverlay = true;

        GUIStyle _labelStyle;
        GUIStyle _headerStyle;
        Rect _windowRect = new Rect(10f, 10f, 500f, 612f);
        public Rect WindowRect => _windowRect;
        readonly List<float> _frameTimes = new List<float>(4096);
        float _sunPitchSlider = 48f;
        int _frameCount;
        float _fpsAccum;
        float _lastCompactUpdate = -10f;
        float _fpsSmooth = 60f;
        bool _stylesReady;
        bool _autoRunRequested;
        string _lastSceneId;
        float _showTierUntil;
        string _tierNotice;

        void Awake()
        {
            Application.targetFrameRate = -1;
            QualitySettings.vSyncCount = 0;
            _autoRunRequested = ReadAutoRunFlag();
        }

        // Supports "-runBenchmark" / "--run-benchmark" / "-benchmark" on the standalone command line
        // so headless CI machines can produce benchmark_fps_report.csv without pressing F9.
        static bool ReadAutoRunFlag()
        {
            try
            {
                string[] args = System.Environment.GetCommandLineArgs();
                for (int i = 0; i < args.Length; i++)
                {
                    string a = (args[i] ?? "").Trim().ToLowerInvariant();
                    if (a == "-runbenchmark" || a == "--runbenchmark" || a == "-run-benchmark"
                        || a == "--run-benchmark" || a == "-benchmark" || a == "--benchmark")
                        return true;
                }
            }
            catch
            {
                // Command line is best-effort only.
            }
            return false;
        }

        IEnumerator Start()
        {
            if (!_autoRunRequested) yield break;
            // Give the bootstrap two frames to load the first scene before measuring.
            yield return null;
            yield return null;
            yield return RunBenchmark();
            Application.Quit(string.IsNullOrEmpty(LastReportPath) ? 1 : 0);
        }

        void Update()
        {
            float dt = Time.unscaledDeltaTime;
            if (dt > 0f) _fpsSmooth = Mathf.Lerp(_fpsSmooth, 1f / dt, 0.08f);
            CurrentFps = _fpsSmooth;
            FrameTimeMs = dt * 1000f;

            _fpsAccum += dt;
            _frameCount++;
            if (_fpsAccum >= 0.5f)
            {
                AvgFps = _frameCount / _fpsAccum;
                _fpsAccum = 0f;
                _frameCount = 0;
            }

            if (Input.GetKeyDown(hudToggleKey))
            {
                SetHudVisible(!HudVisible);
                SceneTransitionController.ShowOverlay = HudVisible;
                RoamingCameraController.ShowOverlay = HudVisible;
                RayEllipsoidInspector.ShowOverlay = HudVisible;
                CG3DGS.Gameplay.EnergyBeaconQuest.ShowOverlay = HudVisible;
            }
            if (Input.GetKeyDown(benchmarkKey) && !BenchmarkRunning) StartCoroutine(RunBenchmark());

            SceneFusionManager active = SceneFusionManager.Instance;
            if (active != null && active.ActiveManifest != null && active.ActiveSceneId != _lastSceneId)
            {
                _lastSceneId = active.ActiveSceneId;
                _lastCompactUpdate = Time.unscaledTime;
                RefreshTelemetry();
                _tierNotice = SceneVariants.Label(active.ActiveManifest) + "    |    "
                    + TotalSplats.ToString("N0", CultureInfo.InvariantCulture) + " splats";
                _showTierUntil = Time.unscaledTime + 2.5f;
            }
            else if (Time.unscaledTime - _lastCompactUpdate > 0.5f || (TotalSplats == 0 && Time.frameCount > 3))
            {
                _lastCompactUpdate = Time.unscaledTime;
                RefreshTelemetry();
            }
        }

        void RefreshTelemetry()
        {
            GaussianSplatRenderer r = FindObjectOfType<GaussianSplatRenderer>();
            if (r == null) return;
            TotalSplats = r.TotalSplatCount;
            VisibleSplats = r.VisibleSplatCount;
            CullingRatioPercent = TotalSplats > 0 ? (1f - (float)VisibleSplats / TotalSplats) * 100f : 0f;

            SceneFusionManager fusion = SceneFusionManager.Instance;
            if (fusion == null) fusion = FindObjectOfType<SceneFusionManager>();
            if (fusion == null || string.IsNullOrEmpty(fusion.ActiveSceneId)) return;

            string plyPath = Path.Combine(Application.streamingAssetsPath, "Scenes", fusion.ActiveSceneId, "point_cloud.ply");
            if (File.Exists(plyPath))
            {
                FileInfo fi = new FileInfo(plyPath);
                RawPlyMiB = fi.Length / (1024f * 1024f);
            }
            // Estimate active records only. Allocated sort buffers and padding are separate.
            long activeBytes = (long)VisibleSplats * ActiveBytesPerSplat;
            GpuSplatBufferMiB = activeBytes / (1024f * 1024f);
            CompactnessRatio = GpuSplatBufferMiB > 0.0001f ? RawPlyMiB / GpuSplatBufferMiB : 0f;
        }

        IEnumerator RunBenchmark()
        {
            var transition = FindObjectOfType<SceneTransitionController>();
            if (transition != null && transition.TransitionInProgress) yield break;
            BenchmarkRunning = true;
            GaussianSplatRenderer r = FindObjectOfType<GaussianSplatRenderer>();
            if (r == null)
            {
                BenchmarkRunning = false;
                BenchmarkStage = "渲染器缺失 (renderer missing)";
                yield break;
            }

            Camera cam = Camera.main;
            Transform camT = cam != null ? cam.transform : null;
            Vector3 savedPos = camT != null ? camT.position : Vector3.zero;
            Quaternion savedRot = camT != null ? camT.rotation : Quaternion.identity;
            bool savedCulling = r.EnableFrustumCulling;
            bool savedLod = r.EnableDistanceLod;
            RoamingCameraController roam = FindObjectOfType<RoamingCameraController>();
            bool roamWasEnabled = roam != null && roam.enabled;
            if (roam != null) roam.enabled = false;
            var rail = FindObjectOfType<BezierCameraRail>();
            bool resumeRail = rail != null && rail.TourActive;
            if (rail != null) rail.SetTourActive(false);
            bool transitionEnabled = transition != null && transition.enabled;
            if (transition != null) transition.enabled = false;

            Vector3 center = Vector3.zero;
            SceneFusionManager fusion = SceneFusionManager.Instance;
            if (fusion != null && fusion.ActiveManifest != null)
            {
                center = (fusion.ActiveManifest.bounds_min + fusion.ActiveManifest.bounds_max) * 0.5f;
            }
            RefreshTelemetry();
            Debug.Log($"[CG3DGS] Benchmark {fusion?.ActiveSceneId} {Screen.width}x{Screen.height} {SystemInfo.graphicsDeviceType} {SystemInfo.graphicsDeviceName}");
            float radius = orbitRadius;
            float height = center.y + orbitHeight;

            StringBuilder csv = new StringBuilder();
            csv.AppendLine("stage,frame,fps,avg_fps,one_percent_low_fps,frame_time_ms,visible_splats,total_splats,raw_ply_mib,gpu_splat_buffer_mib,compactness_ratio");

            string[] stageNames =
            {
                "1_Baseline_NoCulling_NoLOD",
                "2_GPU_FrustumCulling",
                "3_FrustumCulling_DistanceLOD"
            };
            bool[] stageCulling = { false, true, true };
            bool[] stageLod = { false, false, true };

            List<string> summaryRows = new List<string>();
            for (int s = 0; s < stageNames.Length; s++)
            {
                BenchmarkStage = "阶段 " + stageNames[s];
                r.EnableFrustumCulling = stageCulling[s];
                r.EnableDistanceLod = stageLod[s];

                // Warm-up so GPU pipeline state settles before measurement.
                for (int w = 0; w < 12; w++)
                {
                    PlaceOrbitCamera(camT, center, radius, height, (float)w / 12f);
                    yield return null;
                }

                List<float> samples = new List<float>(framesPerStage + 8);
                int visibleAtEnd = 0;
                int totalAtEnd = 0;
                float rawMiB = 0f;
                for (int f = 0; f < framesPerStage; f++)
                {
                    float t = (float)f / framesPerStage;
                    PlaceOrbitCamera(camT, center, radius, height, t);
                    yield return null;
                    float ms = Time.unscaledDeltaTime * 1000f;
                    samples.Add(ms);
                    visibleAtEnd = r.VisibleSplatCount;
                    totalAtEnd = r.TotalSplatCount;
                    rawMiB = RawPlyMiB;
                }

                samples.Sort();
                double sum = 0.0;
                for (int i = 0; i < samples.Count; i++) sum += samples[i];
                float avgMs = (float)(sum / Mathf.Max(1, samples.Count));
                float avgFps = avgMs > 0.0001f ? 1000f / avgMs : 0f;
                int onePercentIndex = Mathf.Clamp(Mathf.CeilToInt(samples.Count * 0.99f) - 1, 0, samples.Count - 1);
                float onePercentLowMs = samples[onePercentIndex];
                float onePercentLow = onePercentLowMs > 0.0001f ? 1000f / onePercentLowMs : 0f;
                long activeBytes = (long)visibleAtEnd * ActiveBytesPerSplat;
                float gpuMiB = activeBytes / (1024f * 1024f);
                float ratio = gpuMiB > 0.0001f ? rawMiB / gpuMiB : 0f;

                csv.AppendLine(string.Format(CultureInfo.InvariantCulture,
                    "{0},{1},{2},{3},{4},{5},{6},{7},{8},{9},{10}",
                    stageNames[s], framesPerStage,
                    avgFps.ToString("F2", CultureInfo.InvariantCulture),
                    avgFps.ToString("F2", CultureInfo.InvariantCulture),
                    onePercentLow.ToString("F2", CultureInfo.InvariantCulture),
                    avgMs.ToString("F3", CultureInfo.InvariantCulture),
                    visibleAtEnd, totalAtEnd,
                    rawMiB.ToString("F3", CultureInfo.InvariantCulture),
                    gpuMiB.ToString("F3", CultureInfo.InvariantCulture),
                    ratio.ToString("F3", CultureInfo.InvariantCulture)));

                summaryRows.Add(stageNames[s] + ": avg " + avgFps.ToString("F1")
                    + " FPS, 1% low " + onePercentLow.ToString("F1")
                    + " FPS, " + avgMs.ToString("F2") + " ms, splats "
                    + visibleAtEnd.ToString() + "/" + totalAtEnd.ToString());
            }

            if (camT != null)
            {
                camT.position = savedPos;
                camT.rotation = savedRot;
            }
            r.EnableFrustumCulling = savedCulling;
            r.EnableDistanceLod = savedLod;
            if (roam != null) roam.enabled = roamWasEnabled;
            if (rail != null) rail.SetTourActive(resumeRail);
            if (transition != null) transition.enabled = transitionEnabled;

            // Append the per-stage human readable summary below the CSV rows.
            csv.AppendLine();
            foreach (string row in summaryRows) csv.AppendLine(row);

            string dir = Path.GetFullPath(Path.Combine(Application.dataPath, ".."));
            string path = Path.Combine(dir, reportFileName);
            try
            {
                File.WriteAllText(path, csv.ToString());
                LastReportPath = path;
                BenchmarkStage = "完成，报告已写入 (report saved): " + reportFileName;
            }
            catch (System.Exception ex)
            {
                BenchmarkStage = "报告写入失败 (write failed): " + ex.Message;
            }
            BenchmarkRunning = false;
        }

        void PlaceOrbitCamera(Transform camT, Vector3 center, float radius, float height, float t)
        {
            if (camT == null) return;
            float ang = t * Mathf.PI * 2f;
            Vector3 pos = new Vector3(center.x + Mathf.Cos(ang) * radius, height, center.z + Mathf.Sin(ang) * radius);
            camT.position = pos;
            Vector3 look = center - pos;
            if (look.sqrMagnitude > 1e-6f) camT.rotation = Quaternion.LookRotation(look, Vector3.up);
        }

        void OnGUI()
        {
            EnsureStyles();
            if (!ShowOverlay) return;
            if (!HudVisible)
            {
                if (!BenchmarkRunning && !_autoRunRequested && Time.captureFramerate == 0 &&
                    Time.unscaledTime < _showTierUntil && _tierNotice != null)
                {
                    GUI.Box(new Rect(14f, 14f, 348f, 54f), _tierNotice);
                    GUI.Label(new Rect(28f, 39f, 320f, 22f), "1-6  Select      T  Compare      H  HUD      R  Reset");
                }
                return;
            }
            // Reserve the rightmost 430 px for the three status cards, even after dragging.
            _windowRect.x = Mathf.Clamp(_windowRect.x, 10f, Screen.width - 440f - _windowRect.width);
            _windowRect.y = Mathf.Clamp(_windowRect.y, 10f, Screen.height - 40f - _windowRect.height);
            _windowRect = GUI.Window(0x3D0, _windowRect, DrawWindow, "3DGS 性能面板 (Performance HUD)  [H 隐藏]");
        }

        void EnsureStyles()
        {
            if (_stylesReady) return;
            _labelStyle = new GUIStyle(GUI.skin.label) { fontSize = hudFontSize, wordWrap = false };
            _labelStyle.normal.textColor = Color.white;
            _headerStyle = new GUIStyle(GUI.skin.label) { fontSize = hudFontSize + 1, fontStyle = FontStyle.Bold };
            _headerStyle.normal.textColor = new Color(0.65f, 0.90f, 1.00f);
            _stylesReady = true;
        }

        void DrawWindow(int id)
        {
            GaussianSplatRenderer r = FindObjectOfType<GaussianSplatRenderer>();
            SceneFusionManager fusion = SceneFusionManager.Instance != null
                ? SceneFusionManager.Instance
                : FindObjectOfType<SceneFusionManager>();
            SceneTransitionController trans = FindObjectOfType<SceneTransitionController>();
            RoamingCameraController roam = FindObjectOfType<RoamingCameraController>();

            // Fixed IMGUI rows avoid skin-dependent margins and reserve one
            // status row whether idle, running or displaying the report.
            float y = 28f;
            Rect Row()
            {
                Rect row = new Rect(14f, y, _windowRect.width - 28f, 22f);
                y += 22f;
                return row;
            }
            GUI.Label(Row(), "当前场景 (Scene): " + (fusion != null ? SceneVariants.Label(fusion.ActiveManifest) : "-"), _labelStyle);
            GUI.Label(Row(), "渲染模式 (Render Mode): " + (trans != null ? trans.RenderModeLabel : "F1 全 SH 光照 (NormalSH)"), _labelStyle);
            GUI.Label(Row(), "相机模式 (Camera): " + (roam != null ? roam.ModeLabel : "-"), _labelStyle);

            y += 6f;
            string fpsText = "FPS: " + CurrentFps.ToString("F1") + "   帧时间 (Frame Time): " + FrameTimeMs.ToString("F2") + " ms";
            GUI.Label(Row(), fpsText, _headerStyle);
            GUI.Label(Row(), BenchmarkRunning ? BenchmarkStage :
                (string.IsNullOrEmpty(LastReportPath) ? "" : "最近报告 (last report): " + Path.GetFileName(LastReportPath)), _labelStyle);

            y += 6f;
            GUI.Label(Row(), "可见/总高斯 (Visible / Total Splats): " + VisibleSplats.ToString() + " / " + TotalSplats.ToString(), _labelStyle);
            GUI.Label(Row(), "剔除率 (Culling Ratio): " + CullingRatioPercent.ToString("F1") + " %", _labelStyle);

            y += 6f;
            GUI.Label(Row(), "视锥剔除 (Frustum Culling) [C]: " + StatusOf(r != null && r.EnableFrustumCulling), _labelStyle);
            GUI.Label(Row(), "距离 LOD (Distance LOD) [Shift+L]: " + StatusOf(r != null && r.EnableDistanceLod), _labelStyle);
            GUI.Label(Row(), "深度排序 (Depth Sorting) [F7]: " + StatusOf(r != null && r.EnableDepthSorting), _labelStyle);

            y += 6f;
            GUI.Label(Row(), "ContextGS 紧凑度遥测 (Compactness Telemetry)", _headerStyle);
            GUI.Label(Row(), "原始 PLY (raw PLY): " + RawPlyMiB.ToString("F2") + " MiB", _labelStyle);
            GUI.Label(Row(), "GPU 高斯缓冲 (active GPU splat buffer): " + GpuSplatBufferMiB.ToString("F2") + " MiB", _labelStyle);
            GUI.Label(Row(), "有效压缩比 (compactness ratio): " + CompactnessRatio.ToString("F2") + " x", _labelStyle);

            y += 6f;
            GUI.Label(Row(), SunSliderLabel, _labelStyle);
            float newSun = GUI.HorizontalSlider(Row(), _sunPitchSlider, 8f, 88f);
            if (!Mathf.Approximately(newSun, _sunPitchSlider))
            {
                float delta = newSun - _sunPitchSlider;
                _sunPitchSlider = newSun;
                if (fusion != null) fusion.AdjustSun(delta);
            }
            else if (fusion != null)
            {
                _sunPitchSlider = Mathf.Clamp(fusion.SunLight != null ? fusion.SunLight.transform.eulerAngles.x : _sunPitchSlider, 8f, 88f);
            }

            y += 8f;
            GUI.Label(Row(), "操作说明 (Controls Cheat Sheet)", _headerStyle);
            GUI.Label(Row(), "WASD 移动 | Q/E 升降 | Shift 加速 | 右键拖拽视角 | 滚轮缩放", _labelStyle);
            GUI.Label(Row(), "Tab 第一/第三人称 | B 贝塞尔相机轨道 | I 或中键 椭球拾取", _labelStyle);
            GUI.Label(Row(), "G 发射物理球 | 左键 交互物件 | O 校门开关 | M 能量信标任务", _labelStyle);
            GUI.Label(Row(), "1-6 / N 切场景 | T 同景切档 | J/K 太阳高度 | L 火把 | H 隐藏", _labelStyle);
            GUI.Label(Row(), "F1..F6 渲染模式 | F7 深度排序 | C 视锥剔除 | F9 基准测试", _labelStyle);

            if (GUI.Button(new Rect(14f, _windowRect.height - 42f, _windowRect.width - 28f, 28f), "运行基准测试 (180 frames x 3 stages) [F9]"))
            {
                if (!BenchmarkRunning) StartCoroutine(RunBenchmark());
            }

            GUI.DragWindow(new Rect(0f, 0f, _windowRect.width, 24f));
        }

        string StatusOf(bool on)
        {
            return on ? "开启 (ON)" : "关闭 (OFF)";
        }

    }
}
