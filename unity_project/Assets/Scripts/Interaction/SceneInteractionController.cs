// CG3DGS Track 3 - Scene Interaction Controller.
// Central raycast interaction hub for virtual props layered on top of the 3DGS scene:
//   - Left-click raycasts against virtual interactive props (streetlamp point light toggle,
//     courtyard gate open/close, info kiosk card).
//   - G key launches a Blinn-Phong rigidbody physics sphere that bounces and rolls across
//     the reconstructed 3DGS floor/steps (proxy_collider.obj MeshCollider) casting real shadows.
//   - Works as a registry so every other gameplay script can discover the active camera,
//     the GaussianSplatRenderer and the interactable props. No emojis.

using System.Collections.Generic;
using UnityEngine;
using CG3DGS.Core;
using CG3DGS.Gameplay;

namespace CG3DGS.Interaction
{
    public sealed class SceneInteractionController : MonoBehaviour
    {
        [Header("Bindings")]
        public KeyCode launchBallKey = KeyCode.G;
        public KeyCode gateKey = KeyCode.O;

        [Header("Physics Ball")]
        public float launchSpeed = 9.5f;
        public float ballRadius = 0.22f;
        public float ballLifetime = 18.0f;
        public int maxLiveBalls = 12;

        public static SceneInteractionController Instance { get; private set; }
        public Camera ActiveCamera { get; private set; }
        public GaussianSplatRenderer SplatRenderer { get; private set; }
        public string LastAction { get; private set; } = "就绪 (ready)";
        public int LiveBallCount => _launcher != null ? _launcher.LiveBallCount : 0;

        readonly List<InteractiveProp> _props = new List<InteractiveProp>();
        PhysicsBallLauncher _launcher;
        RayEllipsoidInspector _inspector;
        RoamingCameraController _roam;

        void Awake()
        {
            Instance = this;
            ActiveCamera = Camera.main;
            if (ActiveCamera == null) ActiveCamera = FindObjectOfType<Camera>();
            SplatRenderer = FindObjectOfType<GaussianSplatRenderer>();
            _launcher = GetComponent<PhysicsBallLauncher>();
            if (_launcher == null) _launcher = FindObjectOfType<PhysicsBallLauncher>();
            _inspector = GetComponent<RayEllipsoidInspector>();
            if (_inspector == null) _inspector = FindObjectOfType<RayEllipsoidInspector>();
        }

        void Start()
        {
            if (ActiveCamera == null) ActiveCamera = Camera.main;
            if (SplatRenderer == null) SplatRenderer = FindObjectOfType<GaussianSplatRenderer>();
            if (_inspector != null && SplatRenderer != null) _inspector.Bind(SplatRenderer);
            if (BeaconQuest == null) BeaconQuest = FindObjectOfType<EnergyBeaconQuest>();
            // The bootstrap may have created the launcher after our Awake ran; re-resolve here.
            if (_launcher == null) _launcher = GetComponent<PhysicsBallLauncher>();
            if (_launcher == null) _launcher = FindObjectOfType<PhysicsBallLauncher>();
        }

        public void RegisterCamera(RoamingCameraController roam)
        {
            _roam = roam;
            if (roam != null && roam.GetComponent<Camera>() != null) ActiveCamera = roam.GetComponent<Camera>();
        }

        public void RegisterProp(InteractiveProp prop)
        {
            if (prop != null && !_props.Contains(prop)) _props.Add(prop);
        }

        public void UnregisterProp(InteractiveProp prop)
        {
            if (prop != null) _props.Remove(prop);
        }

        public IReadOnlyList<InteractiveProp> Props => _props;

        CG3DGS.Perf.PerfBenchmarkPanel _perfPanel;

        void Update()
        {
            if (ActiveCamera == null) ActiveCamera = Camera.main;
            if (_perfPanel == null) _perfPanel = FindObjectOfType<CG3DGS.Perf.PerfBenchmarkPanel>();

            float rx = Mathf.Max(10f, Screen.width - 430f);
            HudBlockRects.Clear();
            if (_perfPanel != null && _perfPanel.HudVisible && CG3DGS.Perf.PerfBenchmarkPanel.ShowOverlay)
                HudBlockRects.Add(_perfPanel.WindowRect);
            if (CG3DGS.Fusion.SceneTransitionController.ShowOverlay)
                HudBlockRects.Add(new Rect(rx, 10f, 420f, 86f));
            if (RayEllipsoidInspector.ShowOverlay)
                HudBlockRects.Add(new Rect(rx, 104f, 420f, 92f));
            if (BeaconQuest != null && EnergyBeaconQuest.ShowOverlay)
                HudBlockRects.Add(new Rect(rx, 204f, 420f, 64f));

            if (Input.GetKeyDown(launchBallKey))
                LaunchBall();

            if (Input.GetKeyDown(gateKey))
                foreach (InteractiveProp p in _props)
                    if (p != null && p.propType == InteractivePropType.Gate) p.Toggle();

            if (!Input.GetMouseButtonDown(0)) return;
            if (ActiveCamera == null) return;
            if (IsPointerOverHud()) return;
            Ray ray = ActiveCamera.ScreenPointToRay(Input.mousePosition);
            // The coarse proxy includes closed columns through the desk.
            // Pick only visible interactive objects, independent of those physics volumes.
            if (Physics.Raycast(ray, out RaycastHit hit, 500f, 1 << InteractiveProp.PickLayer, QueryTriggerInteraction.Collide))
            {
                InteractiveProp prop = hit.collider.GetComponentInParent<InteractiveProp>();
                if (prop == null) return;
                if (prop.propType == InteractivePropType.Generic && BeaconQuest != null)
                    BeaconQuest.TryActivateClick(hit.point);
                else
                {
                    prop.Toggle();
                    LastAction = prop.LastMessage;
                }
            }
        }

        public EnergyBeaconQuest BeaconQuest { get; set; }

        bool IsPointerOverHud()
        {
            // Keep clicks on the HUD from leaking into the 3D scene. Uses GUI-passthrough rects
            // published by the HUD scripts instead of the uGUI EventSystem dependency.
            Vector2 mp = new Vector2(Input.mousePosition.x, Screen.height - Input.mousePosition.y);
            for (int i = 0; i < HudBlockRects.Count; i++)
            {
                if (HudBlockRects[i].Contains(mp)) return true;
            }
            return false;
        }

        public static readonly System.Collections.Generic.List<Rect> HudBlockRects = new System.Collections.Generic.List<Rect>();

        public void LaunchBall()
        {
            if (ActiveCamera == null) return;
            if (_launcher == null) _launcher = gameObject.AddComponent<PhysicsBallLauncher>();
            _launcher.radius = ballRadius;
            _launcher.lifetime = ballLifetime;
            _launcher.maxLiveBalls = maxLiveBalls;
            _launcher.LaunchFromCamera(ActiveCamera, launchSpeed);
            LastAction = "发射物理球 (physics ball launched)";
        }
    }

    public enum InteractivePropType
    {
        StreetLamp,
        Gate,
        InfoKiosk,
        SunDial,
        Generic
    }

    public sealed class InteractiveProp : MonoBehaviour
    {
        public const int PickLayer = 8;
        public InteractivePropType propType = InteractivePropType.Generic;
        public string displayName = "交互物件 (interactive prop)";
        public Light controlledLight;
        public Transform movingPart;
        public Vector3 openLocalPosition;
        public Vector3 closedLocalPosition;
        public string infoText = "";
        public bool IsOn { get; private set; }
        public string LastMessage { get; private set; } = "";
        public bool ShowInfoCard { get; private set; }

        SceneInteractionController _hub;

        void Start()
        {
            foreach (Collider child in GetComponentsInChildren<Collider>())
                child.gameObject.layer = PickLayer;
            _hub = SceneInteractionController.Instance;
            if (_hub != null) _hub.RegisterProp(this);
            if (movingPart != null) closedLocalPosition = movingPart.localPosition;
        }

        void OnDestroy()
        {
            if (_hub != null) _hub.UnregisterProp(this);
        }

        public void Toggle()
        {
            IsOn = !IsOn;
            Apply();
            if (_hub == null) _hub = SceneInteractionController.Instance;
        }

        public void ForceState(bool on)
        {
            IsOn = on;
            Apply();
        }

        void Apply()
        {
            switch (propType)
            {
                case InteractivePropType.StreetLamp:
                    if (controlledLight != null) controlledLight.enabled = IsOn;
                    if (movingPart != null)
                    {
                        Renderer r = movingPart.GetComponentInChildren<Renderer>();
                        if (r != null)
                        {
                            var block = new MaterialPropertyBlock();
                            block.SetColor("_Color", IsOn ? new Color(1f, 0.92f, 0.70f) : new Color(0.72f, 0.73f, 0.68f));
                            r.SetPropertyBlock(block);
                        }
                    }
                    LastMessage = IsOn ? "路灯点亮 (streetlamp ON)" : "路灯熄灭 (streetlamp OFF)";
                    break;
                case InteractivePropType.Gate:
                    LastMessage = IsOn ? "校门打开 (gate OPEN)" : "校门关闭 (gate CLOSED)";
                    break;
                case InteractivePropType.SunDial:
                    ShowInfoCard = IsOn;
                    break;
                case InteractivePropType.InfoKiosk:
                    ShowInfoCard = IsOn;
                    LastMessage = IsOn ? "信息卡打开 (info card OPEN)" : "信息卡关闭 (info card CLOSED)";
                    break;
                default:
                    LastMessage = IsOn ? "开启 (ON)" : "关闭 (OFF)";
                    break;
            }
        }

        void Update()
        {
            if (propType != InteractivePropType.Gate || movingPart == null) return;
            Vector3 target = IsOn ? openLocalPosition : closedLocalPosition;
            movingPart.localPosition = Vector3.Lerp(movingPart.localPosition, target, 1f - Mathf.Exp(-6f * Time.unscaledDeltaTime));
        }

        void OnGUI()
        {
            if (!ShowInfoCard || string.IsNullOrEmpty(infoText)) return;
            float w = 380f;
            float h = 120f;
            Rect rect = new Rect((Screen.width - w) * 0.5f, Screen.height - h - 90f, w, h);
            GUI.Box(rect, displayName);
            GUI.Label(new Rect(rect.x + 12f, rect.y + 26f, w - 24f, h - 36f), infoText);
        }
    }
}
