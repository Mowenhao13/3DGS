// CG3DGS Track 3 - Deterministic DX12 Demo Video & Startup Verification Recorder.
// Triggered only via explicit standalone command-line arguments:
//   -captureStartupShot <out.png>
//       Waits for bootstrap + scene load, captures the actual standalone screen (including IMGUI HUD)
//       plus a second shot with Perf HUD open (<stem>_hud.png), verifies VisibleSplatCount > 0, and exits.
//   -recordDemo <out.mp4> -ffmpeg <path_to_ffmpeg.exe>
//       Renders a 52-second 1920x1080 60fps choreographed showcase directly from the DX12 GPU
//       into an offscreen RenderTexture and pipes raw RGBA32 frames to ffmpeg libx264.
// No emojis. Pure safe C#.

using System;
using System.Collections;
using System.Diagnostics;
using System.IO;
using UnityEngine;
using CG3DGS.Core;
using CG3DGS.Fusion;
using CG3DGS.Gameplay;
using CG3DGS.Interaction;

namespace CG3DGS.Perf
{
    public sealed class DemoVideoRecorder : MonoBehaviour
    {
        const int CaptureWidth = 1920;
        const int CaptureHeight = 1080;
        const int CaptureFps = 60;
        const int TotalSeconds = 52;

        string _startupShotPath;
        string _demoOutPath;
        string _ffmpegPath;

        void Awake()
        {
            ParseArgs();
        }

        void ParseArgs()
        {
            try
            {
                string[] args = Environment.GetCommandLineArgs();
                for (int i = 0; i < args.Length; i++)
                {
                    string a = (args[i] ?? "").Trim();
                    if (string.Equals(a, "-captureStartupShot", StringComparison.OrdinalIgnoreCase) && i + 1 < args.Length)
                    {
                        _startupShotPath = args[++i];
                    }
                    else if (string.Equals(a, "-recordDemo", StringComparison.OrdinalIgnoreCase) && i + 1 < args.Length)
                    {
                        _demoOutPath = args[++i];
                    }
                    else if (string.Equals(a, "-ffmpeg", StringComparison.OrdinalIgnoreCase) && i + 1 < args.Length)
                    {
                        _ffmpegPath = args[++i];
                    }
                }
            }
            catch (Exception ex)
            {
                UnityEngine.Debug.LogWarning("[CG3DGS] DemoVideoRecorder arg parse error: " + ex.Message);
            }
        }

        IEnumerator Start()
        {
            if (string.IsNullOrEmpty(_startupShotPath) && string.IsNullOrEmpty(_demoOutPath)) yield break;
            yield return WaitForSceneReady();

            // MoveNext can throw on setup, readback, pipe failure or finalization.
            // The inner iterator owns the resources and unwinds its finally first.
            IEnumerator capture = !string.IsNullOrEmpty(_startupShotPath)
                ? CaptureStartupRoutine(_startupShotPath)
                : RecordDemoRoutine(_demoOutPath, _ffmpegPath);
            using (capture as IDisposable)
            {
                while (true)
                {
                    bool more;
                    try { more = capture.MoveNext(); }
                    catch (Exception ex)
                    {
                        UnityEngine.Debug.LogError("[CG3DGS] Capture failed: " + ex);
                        Application.Quit(6);
                        more = false;
                    }
                    if (!more) yield break;
                    yield return capture.Current;
                }
            }
        }

        IEnumerator WaitForSceneReady()
        {
            for (int i = 0; i < 180; i++)
            {
                SceneFusionManager fusion = FindObjectOfType<SceneFusionManager>();
                GaussianSplatRenderer splat = FindObjectOfType<GaussianSplatRenderer>();
                if (fusion != null && splat != null && !string.IsNullOrEmpty(fusion.ActiveSceneId) && splat.TotalSplatCount > 0)
                    break;
                yield return null;
            }
            // Allow DeferredSetup + ApplyInitialPose + a few rendered frames to settle.
            for (int i = 0; i < 12; i++) yield return null;
        }

        IEnumerator CaptureStartupRoutine(string outPath)
        {
            GaussianSplatRenderer splat = FindObjectOfType<GaussianSplatRenderer>();
            PerfBenchmarkPanel perf = FindObjectOfType<PerfBenchmarkPanel>();
            Camera cam = Camera.main;

            string dir = Path.GetDirectoryName(outPath);
            if (!string.IsNullOrEmpty(dir)) Directory.CreateDirectory(dir);

            // Shot 1: Default startup view (Perf HUD hidden, right-side status cards clean & non-overlapping).
            yield return new WaitForEndOfFrame();
            SaveBackbufferPng(outPath);

            int visible = splat != null ? splat.VisibleSplatCount : 0;
            int total = splat != null ? splat.TotalSplatCount : 0;
            Vector3 cpos = cam != null ? cam.transform.position : Vector3.zero;
            Vector3 crot = cam != null ? cam.transform.eulerAngles : Vector3.zero;
            UnityEngine.Debug.Log(string.Format(
                "[CG3DGS] StartupShot default saved: {0} ({1}x{2}, visible={3}/{4}, camPos={5}, camRot={6})",
                outPath, Screen.width, Screen.height, visible, total, cpos, crot));

            // Shot 2: With Perf HUD toggled open (H) to verify zero overlap with right-side panels.
            if (perf != null)
            {
                perf.SetHudVisible(true);
                yield return null;
                yield return null;
                yield return new WaitForEndOfFrame();
                string hudPath = Path.Combine(
                    string.IsNullOrEmpty(dir) ? "." : dir,
                    Path.GetFileNameWithoutExtension(outPath) + "_hud.png");
                SaveBackbufferPng(hudPath);
                UnityEngine.Debug.Log("[CG3DGS] StartupShot HUD-open saved: " + hudPath);
            }

            Application.Quit(visible > 0 ? 0 : 2);
        }

        static void SaveBackbufferPng(string path)
        {
            int w = Mathf.Max(1, Screen.width);
            int h = Mathf.Max(1, Screen.height);
            Texture2D tex = new Texture2D(w, h, TextureFormat.RGBA32, false);
            try
            {
                tex.ReadPixels(new Rect(0, 0, w, h), 0, 0);
                File.WriteAllBytes(path, tex.EncodeToPNG());
            }
            finally { Destroy(tex); }
        }

        IEnumerator RecordDemoRoutine(string outPath, string ffmpegExe)
        {
            if (string.IsNullOrEmpty(ffmpegExe) || !File.Exists(ffmpegExe))
                throw new FileNotFoundException("Missing FFmpeg executable", ffmpegExe);
            Directory.CreateDirectory(Path.GetDirectoryName(Path.GetFullPath(outPath)));

            Camera cam = Camera.main;
            SceneFusionManager fusion = FindObjectOfType<SceneFusionManager>();
            SceneTransitionController trans = FindObjectOfType<SceneTransitionController>();
            GaussianSplatRenderer splat = FindObjectOfType<GaussianSplatRenderer>();
            RoamingCameraController roam = FindObjectOfType<RoamingCameraController>();
            BezierCameraRail rail = FindObjectOfType<BezierCameraRail>();
            RayEllipsoidInspector inspector = FindObjectOfType<RayEllipsoidInspector>();
            PhysicsBallLauncher launcher = FindObjectOfType<PhysicsBallLauncher>();
            PerfBenchmarkPanel perf = FindObjectOfType<PerfBenchmarkPanel>();

            if (cam == null || fusion == null || splat == null || inspector == null || launcher == null)
                throw new InvalidOperationException("Missing demo components.");
            if (!fusion.LoadScene("sysu_courtyard_bench"))
                throw new InvalidOperationException(fusion.StatusMessage);

            CameraClearFlags prevClear = cam.clearFlags;
            Color prevBg = cam.backgroundColor;
            RenderTexture prevTarget = cam.targetTexture;
            float prevFov = cam.fieldOfView;
            float prevAspect = cam.aspect;
            Vector3 prevPosition = cam.transform.position;
            Quaternion prevRotation = cam.transform.rotation;
            int prevCaptureRate = Time.captureFramerate;
            float prevFixedStep = Time.fixedDeltaTime;
            float prevYaw = fusion.SunYaw;
            bool touring = rail != null && rail.TourActive;
            var paused = new System.Collections.Generic.List<Behaviour>();
            RenderTexture rt = null;
            Texture2D readTex = null;
            Process ff = null;
            Stream stdin = null;
            var quest = FindObjectOfType<EnergyBeaconQuest>();
            var balls = new Rigidbody[3];
            var shadow = fusion.shadowCatcherMaterial;
            if (shadow == null) throw new InvalidOperationException("Missing shadow receiver.");
            try
            {
                if (rail != null) rail.SetTourActive(false);
                if (fusion.TorchOn) fusion.ToggleTorch();
                foreach (Behaviour component in new Behaviour[] { cam, roam, rail, perf, trans, fusion,
                    FindObjectOfType<SceneInteractionController>(), quest })
                {
                    if (component == null || !component.enabled) continue;
                    paused.Add(component);
                    component.enabled = false;
                }
                // Camera.Render still invokes onPreCull. Disabling automatic rendering
                // prevents a second dispatch at the window's resolution every frame.
                rt = new RenderTexture(CaptureWidth, CaptureHeight, 24, RenderTextureFormat.ARGB32) { antiAliasing = 4 };
                if (!rt.Create()) throw new InvalidOperationException("Cannot allocate capture target.");
                cam.targetTexture = rt;
                cam.aspect = CaptureWidth / (float)CaptureHeight;
                readTex = new Texture2D(CaptureWidth, CaptureHeight, TextureFormat.RGBA32, false);
                byte[] pixels = new byte[CaptureWidth * CaptureHeight * 4];
                Time.captureFramerate = CaptureFps;
                Time.fixedDeltaTime = 1f / CaptureFps;
                launcher.ClearBalls();
                splat.PointLightRange = 0f;
                splat.PointLightColor = Color.black;

                string ffArgs = string.Format(
                    "-y -hide_banner -loglevel warning -f rawvideo -pix_fmt rgba -s {0}x{1} -r {2} -i - " +
                    "-vf vflip -c:v libx264 -preset fast -crf 18 -pix_fmt yuv420p -movflags +faststart \"{3}\"",
                    CaptureWidth, CaptureHeight, CaptureFps, outPath);

                ProcessStartInfo psi = new ProcessStartInfo
                {
                    FileName = ffmpegExe,
                    Arguments = ffArgs,
                    UseShellExecute = false,
                    RedirectStandardInput = true,
                    RedirectStandardError = true,
                    CreateNoWindow = true
                };
                ff = Process.Start(psi);
                stdin = ff.StandardInput.BaseStream;
                // Drain concurrently so a full stderr pipe cannot block the encoder.
                var errors = ff.StandardError.ReadToEndAsync();
                UnityEngine.Debug.Log("[CG3DGS] DemoVideoRecorder started: " + outPath);
                int totalFrames = TotalSeconds * CaptureFps;
                Vector3 trunk = new Vector3(2.98f, 0.94f, 3.79f);
                Vector3 heroEye = new Vector3(4.60f, 1.52f, 7.68f);
                Vector3 heroFocus = new Vector3(4.06f, 0.57f, 5.10f);

                // Curated cubic Bezier control points inside the well-reconstructed courtyard FoV.
                Vector3 bp0 = new Vector3(6.35f, 1.52f, 7.65f);
                Vector3 bp1 = new Vector3(6.55f, 1.92f, 6.25f);
                Vector3 bp2 = new Vector3(4.65f, 1.80f, 7.75f);
                Vector3 bp3 = new Vector3(4.35f, 1.40f, 7.05f);

                splat.GlobalScaleMultiplier = 1.0f;
                for (int frame = 0; frame < totalFrames; frame++)
                {
                    float t = frame / (float)CaptureFps;
                    bool daylight = t < 14f || (t >= 38f && t < 44f);
                    cam.clearFlags = daylight ? CameraClearFlags.Skybox : CameraClearFlags.SolidColor;
                    cam.backgroundColor = daylight ? prevBg : (Color)new Color32(0x0D, 0x0F, 0x14, 0xFF);

                    if (t < 6.0f)
                    {
                        // 0-6s: Establishing courtyard wide shot (F1 Full SH)
                        splat.DebugMode = SplatDebugMode.NormalSH;
                        float u = Smooth01(t / 6.0f);
                        Vector3 startPos = new Vector3(5.871f, 1.363f, 8.14f);
                        Quaternion startRot = Quaternion.Euler(7.5f, 214.0f, 0.0f);
                        Vector3 endPos = bp0;
                        Quaternion endRot = Quaternion.LookRotation(trunk - endPos, Vector3.up);
                        cam.transform.SetPositionAndRotation(Vector3.Lerp(startPos, endPos, u), Quaternion.Slerp(startRot, endRot, u));
                        cam.fieldOfView = Mathf.Lerp(39f, 38f, u);
                    }
                    else if (t < 14.0f)
                    {
                        // 6-14s: Cubic Bezier camera rail (recursive de Casteljau evaluation) + ray-ellipsoid pick
                        splat.DebugMode = SplatDebugMode.NormalSH;
                        float u = Smooth01((t - 6.0f) / 8.0f);
                        Vector3 pos = BezierCameraRail.EvaluateDeCasteljau(bp0, bp1, bp2, bp3, u, out _);
                        cam.transform.position = pos;
                        cam.transform.LookAt(trunk);
                        cam.fieldOfView = Mathf.Lerp(38f, 35f, u);
                        if (frame == 10 * CaptureFps)
                        {
                            if (!inspector.InspectRay(new Ray(pos, trunk - pos)))
                                throw new InvalidOperationException("Courtyard pick missed.");
                            UnityEngine.Debug.Log("[CG3DGS] Pick: " + inspector.HitPosition);
                        }
                    }
                    else if (t < 19.0f)
                    {
                        if (frame == 14 * CaptureFps)
                        {
                            inspector.ClearHit();
                            // Isolate reconstruction and physics from background props.
                            fusion.VirtualPropRoot.gameObject.SetActive(false);
                            if (quest != null) quest.gameObject.SetActive(false);
                        }
                        // 14-19s: F2 Ellipsoid covariance visualization
                        splat.DebugMode = SplatDebugMode.EllipsoidGeometry;
                        float u = Smooth01((t - 14.0f) / 5.0f);
                        cam.transform.position = Vector3.Lerp(bp3, new Vector3(5.60f, 1.48f, 7.85f), u);
                        cam.transform.LookAt(Vector3.Lerp(trunk, new Vector3(2.05f, 0.70f, 2.40f), u));
                        cam.fieldOfView = Mathf.Lerp(35f, 34f, u);
                    }
                    else if (t < 24.0f)
                    {
                        // 19-24s: F3 Depth-order heatmap (GPU compute bitonic sort)
                        splat.DebugMode = SplatDebugMode.DepthOrderHeatmap;
                        float u = Smooth01((t - 19.0f) / 5.0f);
                        cam.transform.position = Vector3.Lerp(new Vector3(5.60f, 1.48f, 7.85f), new Vector3(5.10f, 1.42f, 7.15f), u);
                        cam.transform.LookAt(new Vector3(2.05f, 0.70f, 2.40f));
                        cam.fieldOfView = 34f;
                    }
                    else if (t < 29.0f)
                    {
                        // 24-29s: F4 Diffuse DC vs Full SH split-screen comparison
                        splat.DebugMode = SplatDebugMode.DiffuseVsFullSH;
                        float u = Smooth01((t - 24.0f) / 5.0f);
                        cam.transform.position = Vector3.Lerp(new Vector3(5.10f, 1.42f, 7.15f), new Vector3(6.05f, 1.38f, 7.95f), u);
                        cam.transform.LookAt(new Vector3(2.05f, 0.70f, 2.40f));
                        cam.fieldOfView = 34f;
                    }
                    else if (t < 34.0f)
                    {
                        // 29-34s: F5 Proxy mesh collider overlay
                        splat.DebugMode = SplatDebugMode.ColliderOverlay;
                        float u = Smooth01((t - 29.0f) / 5.0f);
                        cam.transform.position = Vector3.Lerp(new Vector3(6.05f, 1.38f, 7.95f), new Vector3(5.45f, 1.82f, 7.25f), u);
                        cam.transform.LookAt(Vector3.Lerp(new Vector3(2.05f, 0.70f, 2.40f), new Vector3(3.15f, 0.50f, 4.10f), u));
                        cam.fieldOfView = Mathf.Lerp(34f, 39f, u);
                    }
                    else if (t < 38.0f)
                    {
                        // 34-38s: F6 NPR stylized toon shading
                        splat.DebugMode = SplatDebugMode.NprStylizedToon;
                        float u = Smooth01((t - 34.0f) / 4.0f);
                        fusion.SetSunYaw(Mathf.Lerp(prevYaw, 110f, u));
                        cam.transform.position = Vector3.Lerp(new Vector3(5.45f, 1.82f, 7.25f), heroEye, u);
                        cam.transform.LookAt(Vector3.Lerp(new Vector3(3.15f, 0.50f, 4.10f), heroFocus, u));
                        cam.fieldOfView = Mathf.Lerp(39f, 43f, u);
                    }
                    else if (t < 44.0f)
                    {
                        // 38-44s: F1 Dynamic lighting + Blinn-Phong physics spheres & analytic contact shadow fusion
                        splat.DebugMode = SplatDebugMode.NormalSH;
                        float u = Smooth01((t - 38.0f) / 6.0f);
                        cam.transform.position = Vector3.Lerp(heroEye, new Vector3(4.14f, 1.42f, 7.59f), u);
                        cam.transform.LookAt(heroFocus);
                        cam.fieldOfView = 43f;
                        fusion.SetSunYaw(Mathf.Lerp(110f, 144f, u));
                        int beat = frame - 38 * CaptureFps;
                        // Three lanes clear of the trunk columns and inside the ground plane.
                        if (beat == 15)
                            balls[0] = Drop(launcher, new Vector3(3.54f, 1.19f, 5.10f), new Vector3(-0.06f, 0f, -0.09f), new Color(1f, 0.31f, 0.08f));
                        if (beat == 84)
                            balls[1] = Drop(launcher, new Vector3(4.05f, 1.17f, 5.14f), new Vector3(0.045f, 0f, 0.03f), new Color(0.13f, 0.59f, 1f));
                        if (beat == 153)
                            balls[2] = Drop(launcher, new Vector3(4.57f, 1.12f, 5.13f), new Vector3(0.17f, 0f, -0.14f), new Color(1f, 0.78f, 0.09f));
                        UpdateShadows(shadow, balls);
                    }
                    else
                    {
                        if (frame == 44 * CaptureFps)
                        {
                            launcher.ClearBalls();
                            Array.Clear(balls, 0, balls.Length);
                            UpdateShadows(shadow, balls);
                        }
                        DeskTransition(frame - 44 * CaptureFps, fusion, splat, cam, quest);
                    }

                    RenderTexture prevActive = RenderTexture.active;
                    try
                    {
                        cam.Render();
                        RenderTexture.active = rt;
                        readTex.ReadPixels(new Rect(0, 0, CaptureWidth, CaptureHeight), 0, 0, false);
                        readTex.GetRawTextureData<byte>().CopyTo(pixels);
                    }
                    finally { RenderTexture.active = prevActive; }
                    stdin.Write(pixels, 0, pixels.Length);

                    if (frame % (CaptureFps * 5) == 0)
                    {
                        UnityEngine.Debug.Log(string.Format(
                            "[CG3DGS] DemoVideoRecorder frame {0}/{1} (t={2:F1}s, scene={3}, mode={4}, visible={5}/{6})",
                            frame, totalFrames, t, fusion.ActiveSceneId, splat.DebugMode, splat.VisibleSplatCount, splat.TotalSplatCount));
                    }

                    // Advance one deterministic 1/60s simulation step (physics + coroutines + scripts)
                    yield return null;
                }

                stdin.Close();
                stdin = null;
                if (!ff.WaitForExit(120000)) throw new TimeoutException("FFmpeg did not finalize.");
                if (ff.ExitCode != 0) throw new IOException("FFmpeg failed: " + errors.GetAwaiter().GetResult());
                UnityEngine.Debug.Log("[CG3DGS] DemoVideoRecorder finished cleanly: " + outPath);
            }
            finally
            {
                try { stdin?.Dispose(); } catch (Exception ex) { UnityEngine.Debug.LogWarning(ex.Message); }
                try { if (ff != null && !ff.HasExited) ff.Kill(); }
                catch (Exception ex) { UnityEngine.Debug.LogWarning(ex.Message); }
                try { ff?.Dispose(); } catch (Exception ex) { UnityEngine.Debug.LogWarning(ex.Message); }
                Time.captureFramerate = prevCaptureRate;
                Time.fixedDeltaTime = prevFixedStep;
                cam.targetTexture = prevTarget;
                cam.clearFlags = prevClear;
                cam.backgroundColor = prevBg;
                cam.fieldOfView = prevFov;
                cam.aspect = prevAspect;
                cam.transform.SetPositionAndRotation(prevPosition, prevRotation);
                if (rt != null) { rt.Release(); Destroy(rt); }
                if (readTex != null) Destroy(readTex);
                launcher.ClearBalls();
                Array.Clear(balls, 0, balls.Length);
                UpdateShadows(shadow, balls);
                inspector.ClearHit();
                fusion.VirtualPropRoot.gameObject.SetActive(true);
                if (quest != null) quest.gameObject.SetActive(true);
                fusion.SetSunYaw(prevYaw);
                splat.GlobalScaleMultiplier = 1f;
                foreach (Behaviour component in paused)
                    if (component != null) component.enabled = true;
                if (rail != null) rail.SetTourActive(touring);
            }
            Application.Quit(0);
        }

        static float Smooth01(float x)
        {
            x = Mathf.Clamp01(x);
            return x * x * (3f - 2f * x);
        }

        static Rigidbody Drop(PhysicsBallLauncher launcher, Vector3 position, Vector3 velocity, Color tint)
        {
            Vector3 spin = Vector3.Cross(Vector3.up, velocity) / launcher.radius + Vector3.up * 2.5f;
            return launcher.SpawnBall(position, velocity, spin, tint);
        }

        static Vector4 Sphere(Rigidbody body)
        {
            if (body == null) return Vector4.zero;
            Vector3 p = body.transform.position;
            return new Vector4(p.x, p.y, p.z, body.transform.lossyScale.x * 0.5f);
        }

        static void UpdateShadows(Material shadow, Rigidbody[] balls)
        {
            shadow.SetVector("_ShadowSphere", Sphere(balls[0]));
            shadow.SetVector("_ShadowSphere2", Sphere(balls[1]));
            shadow.SetVector("_ShadowSphere3", Sphere(balls[2]));
        }

        static void DeskTransition(int frame, SceneFusionManager fusion, GaussianSplatRenderer splat, Camera cam, EnergyBeaconQuest quest)
        {
            const int swap = 39;
            if (frame < swap)
            {
                splat.GlobalScaleMultiplier = Mathf.Lerp(1.0f, 0.05f, Smooth01(frame / (swap - 1f)));
                return;
            }

            if (frame == swap)
            {
                fusion.VirtualPropRoot.gameObject.SetActive(true);
                if (quest != null) quest.gameObject.SetActive(true);
                if (!fusion.LoadScene("sysu_indoor_desk"))
                    throw new InvalidOperationException(fusion.StatusMessage);
            }
            float elapsed = (frame - swap) / (float)CaptureFps;
            splat.GlobalScaleMultiplier = Mathf.Lerp(0.05f, 1.0f, Smooth01(elapsed / 0.75f));
            float u = Smooth01((frame - swap) / (8f * CaptureFps - swap - 1f));
            cam.transform.SetPositionAndRotation(
                Vector3.Lerp(new Vector3(-1.65f, 1.10f, -0.15f), new Vector3(-1.50f, 1.09f, -0.24f), u),
                Quaternion.Slerp(Quaternion.Euler(3f, 31f, 0f), Quaternion.Euler(5f, 27f, 0f), u));
            cam.fieldOfView = Mathf.Lerp(38f, 31f, u);
        }
    }
}
