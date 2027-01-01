// CG3DGS Track 3 - Runtime Scene Bootstrap.
// Self-assembles the entire interactive world with ZERO binary .unity / .meta GUID dependencies:
//   [RuntimeInitializeOnLoadMethod(RuntimeInitializeLoadType.AfterSceneLoad)] wires up
//   Directional Light (soft shadows), Main Camera, GaussianSplatRenderer, SceneFusionManager,
//   SceneTransitionController, RoamingCameraController, BezierCameraRail, RayEllipsoidInspector,
//   SceneInteractionController, PhysicsBallLauncher, EnergyBeaconQuest and PerfBenchmarkPanel,
//   then loads the first scene from StreamingAssets/Scenes.
// No emojis.

using System.Collections;
using UnityEngine;
using UnityEngine.Rendering;
using CG3DGS.Core;
using CG3DGS.Interaction;
using CG3DGS.Gameplay;
using CG3DGS.Perf;

namespace CG3DGS.Fusion
{
    public static class RuntimeSceneBootstrap
    {
        public const string BootstrapRootName = "CG3DGS_BootstrapRoot";
        static bool _bootstrapped;

        [RuntimeInitializeOnLoadMethod(RuntimeInitializeLoadType.AfterSceneLoad)]
        static void Bootstrap()
        {
            if (_bootstrapped) return;
            _bootstrapped = true;
            GameObject root = new GameObject(BootstrapRootName);
            Object.DontDestroyOnLoad(root);
            RuntimeSceneBootstrapBehaviour b = root.AddComponent<RuntimeSceneBootstrapBehaviour>();
            b.Build();
        }

        public static void ForceBootstrap()
        {
            if (!_bootstrapped) Bootstrap();
        }
    }

    public sealed class RuntimeSceneBootstrapBehaviour : MonoBehaviour
    {
        public SceneFusionManager Fusion { get; private set; }
        public SceneTransitionController Transition { get; private set; }
        public GaussianSplatRenderer SplatRenderer { get; private set; }
        public RoamingCameraController Roam { get; private set; }
        public PerfBenchmarkPanel Perf { get; private set; }

        public void Build()
        {
            Camera cam = EnsureCamera();
            cam.eventMask = 0;
            EnsureLighting();
            SplatRenderer = EnsureComponent<GaussianSplatRenderer>(null, "GaussianSplatRenderer");
            Fusion = EnsureComponent<SceneFusionManager>(null, "SceneFusionManager");
            Fusion.transform.SetParent(transform, true);
            Transition = EnsureComponent<SceneTransitionController>(null, "SceneTransitionController");
            Transition.transform.SetParent(transform, true);
            Roam = EnsureComponent<RoamingCameraController>(cam.gameObject, "Main Camera");
            EnsureComponent<SceneInteractionController>(cam.gameObject, "Main Camera");
            EnsureComponent<RayEllipsoidInspector>(cam.gameObject, "Main Camera");
            PhysicsBallLauncher launcher = EnsureComponent<PhysicsBallLauncher>(null, "PhysicsBallLauncher");
            launcher.transform.SetParent(transform, true);
            BezierCameraRail rail = EnsureComponent<BezierCameraRail>(null, "BezierCameraRail");
            rail.transform.SetParent(transform, true);
            rail.AttachCamera(cam.transform);
            EnsureComponent<EnergyBeaconQuest>(null, "EnergyBeaconQuest").transform.SetParent(transform, true);
            Perf = EnsureComponent<PerfBenchmarkPanel>(null, "PerfBenchmarkPanel");
            Perf.transform.SetParent(transform, true);
            EnsureComponent<DemoVideoRecorder>(null, "DemoVideoRecorder").transform.SetParent(transform, true);
            StartCoroutine(DeferredSetup(rail));
        }

        IEnumerator DeferredSetup(BezierCameraRail rail)
        {
            // Wait one frame so every Awake/Start has run and scene discovery finished.
            yield return null;
            if (Fusion != null && Fusion.SceneIds.Count > 0 && string.IsNullOrEmpty(Fusion.ActiveSceneId))
                Fusion.LoadScene(Fusion.SceneIds[0]);
            yield return null;
            if (Fusion != null && Fusion.ActiveManifest != null)
            {
                if (rail != null)
                {
                    Vector3 min = Fusion.ActiveManifest.bounds_min;
                    Vector3 max = Fusion.ActiveManifest.bounds_max;
                    Vector3 center = (min + max) * 0.5f;
                    Vector3 extents = (max - min) * 0.5f;
                    rail.BuildRailFromBounds(center, extents, Fusion.ActiveManifest.beacons ?? new Vector3[0]);
                }
                if (Roam != null)
                {
                    Roam.ApplyInitialPose(Fusion.ActiveManifest.default_camera_pos, Fusion.ActiveManifest.default_camera_euler);
                }
            }
        }

        Camera EnsureCamera()
        {
            Camera cam = Camera.main;
            if (cam != null) return cam;
            GameObject go = new GameObject("Main Camera");
            go.tag = "MainCamera";
            cam = go.AddComponent<Camera>();
            cam.nearClipPlane = 0.03f;
            cam.farClipPlane = 2000f;
            cam.fieldOfView = 60f;
            cam.eventMask = 0;
            go.AddComponent<AudioListener>();
            return cam;
        }

        void EnsureLighting()
        {
            Light sun = null;
            Light[] lights = FindObjectsOfType<Light>();
            for (int i = 0; i < lights.Length; i++)
            {
                if (lights[i].type == LightType.Directional) { sun = lights[i]; break; }
            }
            if (sun == null)
            {
                GameObject go = new GameObject("Directional Light");
                sun = go.AddComponent<Light>();
                sun.type = LightType.Directional;
            }
            sun.color = new Color(1.00f, 0.96f, 0.90f);
            sun.intensity = 1.15f;
            sun.shadows = LightShadows.Soft;
            sun.shadowStrength = 0.85f;
            sun.shadowBias = 0.03f;
            sun.shadowNormalBias = 0.02f;
            sun.transform.rotation = Quaternion.Euler(48f, 52f, 0f);

            RenderSettings.sun = sun;
            RenderSettings.ambientMode = AmbientMode.Trilight;
            RenderSettings.ambientSkyColor = new Color(0.55f, 0.62f, 0.72f);
            RenderSettings.ambientEquatorColor = new Color(0.42f, 0.40f, 0.38f);
            RenderSettings.ambientGroundColor = new Color(0.22f, 0.20f, 0.19f);
            RenderSettings.fog = false;
        }

        T EnsureComponent<T>(GameObject host, string nameIfCreated) where T : Component
        {
            T existing = FindObjectOfType<T>();
            if (existing != null) return existing;
            if (host == null)
            {
                host = new GameObject(nameIfCreated);
                host.transform.SetParent(transform, true);
            }
            return host.AddComponent<T>();
        }
    }
}
