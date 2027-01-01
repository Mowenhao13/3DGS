// CG3DGS Track 3 - Scene Transition Controller.
// Handles animated scale/opacity dissolve transitions between 3DGS scenes:
//   1..6 / N change locations via a shrink-dissolve: GaussianSplatRenderer.GlobalScaleMultiplier 1.0 -> 0.05,
//   the target scene + collider + virtual props are swapped, the camera is interpolated to
//   scene_manifest.default_camera_pos / default_camera_euler, then the splats expand 0.05 -> 1.0.
// At the same location, 1..6 or T replace the PLY in place.
// Also owns the F1..F7 debug-mode / depth-sort hotkeys and forwards renderer toggles.
// No emojis.

using System.Collections;
using UnityEngine;
using CG3DGS.Core;
using CG3DGS.Interaction;

namespace CG3DGS.Fusion
{
    public sealed class SceneTransitionController : MonoBehaviour
    {
        [Header("Transition")]
        public float shrinkDuration = 0.55f;
        public float expandDuration = 0.70f;
        public float cameraBlendDuration = 1.0f;
        public float minScale = 0.05f;
        public float maxScale = 1.0f;

        [Header("Bindings")]
        public KeyCode sceneOneKey = KeyCode.Alpha1;
        public KeyCode sceneTwoKey = KeyCode.Alpha2;
        public KeyCode sceneThreeKey = KeyCode.Alpha3;
        public KeyCode sceneFourKey = KeyCode.Alpha4;
        public KeyCode sceneFiveKey = KeyCode.Alpha5;
        public KeyCode sceneSixKey = KeyCode.Alpha6;
        public KeyCode compareKey = KeyCode.T;
        public KeyCode nextSceneKey = KeyCode.N;

        public bool TransitionInProgress { get; private set; }
        public string TransitionState { get; private set; } = "空闲 (idle)";
        public int PendingSceneIndex { get; private set; } = -1;
        public string RenderModeLabel { get; private set; } = "F1 全 SH 光照 (NormalSH)";

        SceneFusionManager _fusion;
        GaussianSplatRenderer _renderer;
        RoamingCameraController _roam;
        float _cameraBlend;
        Vector3 _camFromPos;
        Vector3 _camToPos;
        float _camToFov;
        Quaternion _camToRot;
        bool _camAnimating;

        void Awake()
        {
            _fusion = FindObjectOfType<SceneFusionManager>();
            _renderer = FindObjectOfType<GaussianSplatRenderer>();
            _roam = FindObjectOfType<RoamingCameraController>();
        }

        void Start()
        {
            if (_renderer == null) _renderer = FindObjectOfType<GaussianSplatRenderer>();
            if (_roam == null) _roam = FindObjectOfType<RoamingCameraController>();
            UpdateRenderModeLabel();
        }

        bool _hideProps;
        CG3DGS.Gameplay.EnergyBeaconQuest _quest;

        void SetPropVisibility(bool show)
        {
            if (_fusion != null && _fusion.VirtualPropRoot != null)
                _fusion.VirtualPropRoot.gameObject.SetActive(show);
            if (_quest == null) _quest = FindObjectOfType<CG3DGS.Gameplay.EnergyBeaconQuest>();
            if (_quest != null) _quest.gameObject.SetActive(show);
            if (!show)
            {
                var launcher = FindObjectOfType<CG3DGS.Gameplay.PhysicsBallLauncher>();
                if (launcher != null) launcher.ClearBalls();
                var pick = FindObjectOfType<RayEllipsoidInspector>();
                if (pick != null) pick.ClearHit();
            }
        }

        void RestoreView()
        {
            var rail = FindObjectOfType<BezierCameraRail>();
            if (rail != null) rail.SetTourActive(false);
            if (_roam != null && _fusion != null && _fusion.ActiveManifest != null)
            {
                var m = _fusion.ActiveManifest;
                _roam.ApplyInitialPose(m.default_camera_pos, m.default_camera_euler);
            }
            if (_renderer != null)
            {
                _renderer.EnableDepthSorting = true;
                _renderer.EnableDistanceLod = false;
                _renderer.GlobalScaleMultiplier = 1f;
            }
            ApplyDebugMode(SplatDebugMode.NormalSH);
            _hideProps = false;
            SetPropVisibility(true);
            var pick = FindObjectOfType<RayEllipsoidInspector>();
            if (pick != null) pick.ClearHit();
            var launcher = FindObjectOfType<CG3DGS.Gameplay.PhysicsBallLauncher>();
            if (launcher != null) launcher.ClearBalls();
        }

        void Update()
        {
            if (TransitionInProgress) return;

            if (Input.GetKeyDown(KeyCode.R)) { RestoreView(); return; }
            if (Input.GetKeyDown(KeyCode.V))
            {
                _hideProps = !_hideProps;
                SetPropVisibility(!_hideProps);
            }
            if (Input.GetKeyDown(KeyCode.F1)) ApplyDebugMode(SplatDebugMode.NormalSH);
            if (Input.GetKeyDown(KeyCode.F2)) ApplyDebugMode(SplatDebugMode.EllipsoidGeometry);
            if (Input.GetKeyDown(KeyCode.F3)) ApplyDebugMode(SplatDebugMode.DepthOrderHeatmap);
            if (Input.GetKeyDown(KeyCode.F4)) ApplyDebugMode(SplatDebugMode.DiffuseVsFullSH);
            if (Input.GetKeyDown(KeyCode.F5)) ApplyDebugMode(SplatDebugMode.ColliderOverlay);
            if (Input.GetKeyDown(KeyCode.F6)) ApplyDebugMode(SplatDebugMode.NprStylizedToon);
            if (Input.GetKeyDown(KeyCode.F7)) ToggleDepthSorting();

            if (Input.GetKeyDown(KeyCode.C)) ToggleCulling();
            if (Input.GetKeyDown(KeyCode.L) && AllowLodToggle) ToggleLod();

            if (Input.GetKeyDown(sceneOneKey)) RequestScene(SceneVariants.Slot(0));
            else if (Input.GetKeyDown(sceneTwoKey)) RequestScene(SceneVariants.Slot(1));
            else if (Input.GetKeyDown(sceneThreeKey)) RequestScene(SceneVariants.Slot(2));
            else if (Input.GetKeyDown(sceneFourKey)) RequestScene(SceneVariants.Slot(3));
            else if (Input.GetKeyDown(sceneFiveKey)) RequestScene(SceneVariants.Slot(4));
            else if (Input.GetKeyDown(sceneSixKey)) RequestScene(SceneVariants.Slot(5));
            else if (Input.GetKeyDown(compareKey) && _fusion != null)
                RequestScene(SceneVariants.NextTier(_fusion.ActiveSceneId));
            else if (Input.GetKeyDown(nextSceneKey)) RequestNextScene();

        }

        public void ApplyDebugMode(SplatDebugMode mode)
        {
            if (_renderer == null) _renderer = FindObjectOfType<GaussianSplatRenderer>();
            if (_renderer != null) _renderer.DebugMode = mode;
            UpdateRenderModeLabel(mode);
        }

        public void ToggleDepthSorting()
        {
            if (_renderer == null) _renderer = FindObjectOfType<GaussianSplatRenderer>();
            if (_renderer != null)
            {
                _renderer.EnableDepthSorting = !_renderer.EnableDepthSorting;
                TransitionState = _renderer.EnableDepthSorting
                    ? "深度排序开启 (depth sorting ON)"
                    : "深度排序关闭 (depth sorting OFF)";
            }
        }

        public void ToggleCulling()
        {
            if (_renderer == null) _renderer = FindObjectOfType<GaussianSplatRenderer>();
            if (_renderer != null) _renderer.EnableFrustumCulling = !_renderer.EnableFrustumCulling;
        }

        public void ToggleLod()
        {
            if (_renderer == null) _renderer = FindObjectOfType<GaussianSplatRenderer>();
            if (_renderer != null) _renderer.EnableDistanceLod = !_renderer.EnableDistanceLod;
        }

        public bool AllowLodToggle
        {
            get => Input.GetKey(KeyCode.LeftShift) || Input.GetKey(KeyCode.RightShift);
        }

        void UpdateRenderModeLabel(SplatDebugMode? mode = null)
        {
            SplatDebugMode m = mode ?? (_renderer != null ? _renderer.DebugMode : SplatDebugMode.NormalSH);
            switch (m)
            {
                case SplatDebugMode.EllipsoidGeometry: RenderModeLabel = "F2 椭球协方差几何 (EllipsoidGeometry)"; break;
                case SplatDebugMode.DepthOrderHeatmap: RenderModeLabel = "F3 深度排序热力图 (DepthOrderHeatmap)"; break;
                case SplatDebugMode.DiffuseVsFullSH: RenderModeLabel = "F4 SH0/SH1 对比 (DiffuseVsFullSH)"; break;
                case SplatDebugMode.ColliderOverlay: RenderModeLabel = "F5 碰撞体线框 (ColliderOverlay)"; break;
                case SplatDebugMode.NprStylizedToon: RenderModeLabel = "F6 NPR 卡通渲染 (NprStylizedToon)"; break;
                default: RenderModeLabel = "F1 全 SH 光照 (NormalSH)"; break;
            }
        }

        public void RequestScene(int index)
        {
            if (TransitionInProgress || _fusion == null) return;
            if (index < 0 || index >= _fusion.SceneIds.Count) return;
            string target = _fusion.SceneIds[index];
            if (target == _fusion.ActiveSceneId && _renderer != null && Mathf.Approximately(_renderer.GlobalScaleMultiplier, maxScale))
                return;
            if (SceneVariants.SamePlace(_fusion.ActiveSceneId, target))
            {
                // Stop a moving tour at the current pose before comparing.
                // Manual camera state (including current zoom) stays untouched.
                var rail = FindObjectOfType<BezierCameraRail>();
                if (rail != null && rail.TourActive) rail.SetTourActive(false);
                TransitionState = _fusion.LoadScene(target) ? "空闲 (idle)" : _fusion.StatusMessage;
                return;
            }
            PendingSceneIndex = index;
            StartCoroutine(TransitionTo(target));
        }

        public void RequestScene(string sceneId)
        {
            if (TransitionInProgress || _fusion == null) return;
            int idx = _fusion.SceneIds.IndexOf(sceneId);
            if (idx < 0) return;
            RequestScene(idx);
        }

        public void RequestNextScene()
        {
            if (_fusion == null || _fusion.SceneIds.Count == 0) return;
            int cur = _fusion.SceneIds.IndexOf(_fusion.ActiveSceneId);
            RequestScene((cur + 1) % _fusion.SceneIds.Count);
        }

        IEnumerator TransitionTo(string targetSceneId)
        {
            TransitionInProgress = true;
            var rail = FindObjectOfType<BezierCameraRail>();
            if (rail != null) rail.SetTourActive(false);
            bool resumeRoam = _roam != null && _roam.enabled;
            if (_roam != null) _roam.enabled = false;
            TransitionState = "收缩溶解 (shrink dissolve)";
            if (_renderer == null) _renderer = FindObjectOfType<GaussianSplatRenderer>();

            float start = _renderer != null ? _renderer.GlobalScaleMultiplier : maxScale;
            float t = 0f;
            while (t < shrinkDuration)
            {
                t += Time.captureFramerate > 0 ? Time.deltaTime : Time.unscaledDeltaTime;
                float k = Mathf.Clamp01(t / shrinkDuration);
                if (_renderer != null) _renderer.GlobalScaleMultiplier = Mathf.Lerp(start, minScale, k * k);
                yield return null;
            }
            if (_renderer != null) _renderer.GlobalScaleMultiplier = minScale;

            TransitionState = "切换场景 (swapping scene)";
            yield return null;
            // Temporarily enable the quest during synchronous scene setup.
            if (_hideProps) SetPropVisibility(true);
            bool loaded = _fusion.LoadScene(targetSceneId);
            if (_hideProps) SetPropVisibility(false);
            if (!loaded)
            {
                if (_renderer != null) _renderer.GlobalScaleMultiplier = maxScale;
                if (_roam != null) _roam.enabled = resumeRoam;
                TransitionState = _fusion.StatusMessage;
                TransitionInProgress = false;
                PendingSceneIndex = -1;
                yield break;
            }

            TransitionState = "相机插值 (camera blend)";
            BeginCameraBlend(_fusion.ActiveManifest);

            float expandStart = minScale;
            t = 0f;
            while (t < expandDuration || _camAnimating)
            {
                t += Time.captureFramerate > 0 ? Time.deltaTime : Time.unscaledDeltaTime;
                if (_camAnimating) UpdateCameraBlend();
                float k = Mathf.Clamp01(t / Mathf.Max(0.001f, expandDuration));
                float eased = 1f - (1f - k) * (1f - k);
                if (_renderer != null) _renderer.GlobalScaleMultiplier = Mathf.Lerp(expandStart, maxScale, eased);
                yield return null;
            }
            if (_renderer != null) _renderer.GlobalScaleMultiplier = maxScale;
            if (_roam != null) _roam.enabled = resumeRoam;
            PendingSceneIndex = -1;
            TransitionInProgress = false;
            TransitionState = "空闲 (idle)";
        }

        void BeginCameraBlend(SceneManifestLite manifest)
        {
            Camera cam = Camera.main;
            if (cam == null) return;
            Vector3 targetPos = cam.transform.position;
            Vector3 targetEuler = cam.transform.eulerAngles;
            if (manifest != null)
            {
                targetPos = manifest.default_camera_pos;
                targetEuler = manifest.default_camera_euler;
            }

            _camToPos = targetPos;
            _camToRot = Quaternion.Euler(targetEuler);
            // The two reconstructions have unrelated origins. Start the blend
            // in the incoming view so the camera never flies through the desk.
            bool desk = manifest != null && SceneVariants.IsDesk(manifest.scene_id);
            _camFromPos = targetPos - _camToRot * Vector3.forward * (desk ? 0.045f : 0.18f);
            _camToFov = SceneVariants.FieldOfView(manifest?.scene_id);
            cam.transform.SetPositionAndRotation(_camFromPos, _camToRot);
            _cameraBlend = 0f;
            _camAnimating = true;
        }

        void UpdateCameraBlend()
        {
            Camera cam = Camera.main;
            if (cam == null) { _camAnimating = false; return; }
            float dt = Time.captureFramerate > 0 ? Time.deltaTime : Time.unscaledDeltaTime;
            _cameraBlend += dt / Mathf.Max(0.05f, cameraBlendDuration);
            float k = Mathf.Clamp01(_cameraBlend);
            float eased = k * k * (3f - 2f * k);
            cam.transform.position = Vector3.Lerp(_camFromPos, _camToPos, eased);
            cam.fieldOfView = Mathf.Lerp(_camToFov + 3f, _camToFov, eased);
            if (_roam != null && k >= 1f)
            {
                _roam.ApplyInitialPose(_camToPos, _camToRot.eulerAngles);
                _roam.SetFieldOfView(_camToFov);
            }
            if (k >= 1f) _camAnimating = false;
        }

        void OnGUI()
        {
            if (!ShowOverlay) return;
            float x = Mathf.Max(10f, Screen.width - 430f);
            float y = 10f;
            GUI.Box(new Rect(x, y, 420f, 86f), "1-6  Select scene     T  Compare tiers     N  Next");
            GUI.Label(new Rect(x + 10f, y + 24f, 400f, 22f), "当前场景: " + (_fusion != null ? SceneVariants.Label(_fusion.ActiveManifest) : "-"));
            GUI.Label(new Rect(x + 10f, y + 46f, 400f, 22f), "渲染模式: " + RenderModeLabel);
            GUI.Label(new Rect(x + 10f, y + 66f, 400f, 22f), "状态: " + TransitionState);
        }

        public static bool ShowOverlay = false;
    }
}
