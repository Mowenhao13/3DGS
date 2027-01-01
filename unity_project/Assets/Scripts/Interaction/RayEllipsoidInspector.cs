// CG3DGS Track 3 - Ray / Gaussian Ellipsoid Inspector (SYSU Assignment 3 / Lecture 09 showcase).
// Press I (or middle-click) to cast a screen-center (or mouse) ray against
// GaussianSplatRenderer.RaycastEllipsoid. On hit we spawn a pulsing wireframe ellipsoid
// marker reproducing the hit Gaussian's exact position, quaternion rotation and exp() scale,
// plus a HUD card reporting the ray parameter t, scale, opacity and DC colour.
// No emojis.

using UnityEngine;
using CG3DGS.Core;

namespace CG3DGS.Interaction
{
    public sealed class RayEllipsoidInspector : MonoBehaviour
    {
        [Header("Bindings")]
        public KeyCode inspectKey = KeyCode.I;
        public int mouseButton = 2;

        [Header("Marker")]
        public Color markerColor = new Color(0.25f, 1.00f, 0.85f, 1.00f);
        public float pulseSpeed = 3.0f;
        public float pulseAmplitude = 0.12f;
        public float markerLifetime = 6.0f;

        public bool HasHit { get; private set; }
        public int HitIndex { get; private set; } = -1;
        public float HitDistance { get; private set; }
        public Vector3 HitPosition { get; private set; }
        public Vector3 HitScale { get; private set; }
        public float HitOpacity { get; private set; }
        public Color HitColor { get; private set; }
        public string LastSummary { get; private set; } = "尚未命中 (no hit yet)";

        GaussianSplatRenderer _renderer;
        GameObject _marker;
        Renderer _markerRenderer;
        LineRenderer _ring;
        Material _markerMaterial;
        float _markerAge = 999f;

        public void Bind(GaussianSplatRenderer splatRenderer)
        {
            _renderer = splatRenderer;
        }

        void Awake()
        {
            GameObject existing = GameObject.Find("EllipsoidInspectorMarker");
            if (existing != null)
            {
                _marker = existing;
                _markerRenderer = existing.GetComponent<Renderer>();
            }
        }

        void Update()
        {
            bool key = Input.GetKeyDown(inspectKey);
            bool mouse = mouseButton >= 0 && Input.GetMouseButtonDown(mouseButton);
            if (key || mouse) Inspect(mouse);
            UpdateMarker();
        }

        public bool Inspect(bool useMousePosition)
        {
            if (_renderer == null) _renderer = FindObjectOfType<GaussianSplatRenderer>();
            Camera cam = Camera.main;
            if (_renderer == null || cam == null)
            {
                LastSummary = "渲染器或相机缺失 (renderer or camera missing)";
                return false;
            }

            Ray ray;
            if (useMousePosition)
            {
                Vector2 mp = Input.mousePosition;
                if (mp.x < 0f || mp.y < 0f || mp.x > Screen.width || mp.y > Screen.height)
                    ray = new Ray(cam.transform.position, cam.transform.forward);
                else
                    ray = cam.ScreenPointToRay(mp);
            }
            else
            {
                ray = new Ray(cam.transform.position, cam.transform.forward);
            }

            return InspectRay(ray);
        }

        public bool InspectRay(Ray ray)
        {
            if (_renderer == null) _renderer = FindObjectOfType<GaussianSplatRenderer>();
            if (_renderer == null) return false;
            if (!_renderer.RaycastEllipsoid(ray, out int hitIndex, out float hitDistance, out GaussianSplatCPU splat))
            {
                ClearHit();
                LastSummary = "未命中任何高斯椭球 (ray missed all Gaussian ellipsoids)";
                return false;
            }

            HasHit = true;
            HitIndex = hitIndex;
            HitDistance = hitDistance;
            HitPosition = _renderer.transform.TransformPoint(splat.pos);
            HitScale = splat.scaleLinear;
            HitOpacity = splat.opacityLinear;
            HitColor = new Color(
                Mathf.Clamp01(0.5f + 0.28209479f * splat.colorDC.x),
                Mathf.Clamp01(0.5f + 0.28209479f * splat.colorDC.y),
                Mathf.Clamp01(0.5f + 0.28209479f * splat.colorDC.z),
                Mathf.Clamp01(splat.opacityLinear));
            LastSummary = "命中高斯 #" + hitIndex.ToString()
                + "  t=" + hitDistance.ToString("F3")
                + "  scale=(" + splat.scaleLinear.x.ToString("F3") + ", " + splat.scaleLinear.y.ToString("F3") + ", " + splat.scaleLinear.z.ToString("F3") + ")"
                + "  opacity=" + splat.opacityLinear.ToString("F3");

            SpawnMarker(splat);
            return true;
        }

        void SpawnMarker(GaussianSplatCPU splat)
        {
            if (_marker == null)
            {
                _marker = GameObject.CreatePrimitive(PrimitiveType.Sphere);
                Object.Destroy(_marker.GetComponent<Collider>());
                _marker.name = "EllipsoidInspectorMarker";
                _markerRenderer = _marker.GetComponent<Renderer>();
            }
            if (_markerRenderer == null) _markerRenderer = _marker.GetComponent<Renderer>();
            if (_markerRenderer == null) return;
            if (_markerMaterial == null)
            {
                // Wireframe-style unlit marker; Sprites/Default is always present in the
                // Built-in Render Pipeline so no project shader asset is required here.
                Shader sh = Shader.Find("Sprites/Default");
                _markerMaterial = sh != null ? new Material(sh) : new Material(_markerRenderer.sharedMaterial);
                _markerMaterial.color = markerColor;
            }
            _markerMaterial.color = markerColor;
            _markerRenderer.sharedMaterial = _markerMaterial;

            _marker.transform.position = HitPosition;
            if (_ring == null)
            {
                // Screen-facing reticle keeps sub-pixel Gaussian hits legible.
                _ring = new GameObject("PickRing").AddComponent<LineRenderer>();
                _ring.useWorldSpace = false;
                _ring.loop = true;
                _ring.positionCount = 64;
                _ring.sharedMaterial = _markerMaterial;
                _ring.shadowCastingMode = UnityEngine.Rendering.ShadowCastingMode.Off;
                for (int i = 0; i < _ring.positionCount; i++)
                {
                    float angle = i * 2f * Mathf.PI / _ring.positionCount;
                    _ring.SetPosition(i, new Vector3(Mathf.Cos(angle), Mathf.Sin(angle), 0f));
                }
            }
            _ring.enabled = true;
            Vector4 rq = splat.rotQuat;
            // GaussianSplatCPU.rotQuat is Vector4(x, y, z, w) matching Unity's Quaternion order.
            _marker.transform.rotation = new Quaternion(rq.x, rq.y, rq.z, rq.w);
            Vector3 s = splat.scaleLinear;
            float guard = 0.0005f;
            _marker.transform.localScale = new Vector3(
                Mathf.Max(guard, Mathf.Abs(s.x) * 2f),
                Mathf.Max(guard, Mathf.Abs(s.y) * 2f),
                Mathf.Max(guard, Mathf.Abs(s.z) * 2f));
            _marker.SetActive(true);
            _markerAge = 0f;
            PositionRing(1f);
        }

        void PositionRing(float pulse)
        {
            Camera cam = GetComponent<Camera>();
            if (cam == null || _ring == null) return;
            Vector3 delta = HitPosition - cam.transform.position;
            float depth = Vector3.Dot(delta, cam.transform.forward);
            _ring.enabled = depth > cam.nearClipPlane;
            if (!_ring.enabled) return;
            float radius = 0.06f * depth * Mathf.Tan(cam.fieldOfView * Mathf.Deg2Rad * 0.5f) * pulse;
            _ring.transform.SetPositionAndRotation(HitPosition - delta * 0.04f, cam.transform.rotation);
            _ring.transform.localScale = Vector3.one * radius;
            _ring.widthMultiplier = radius * 0.12f;
        }

        public void ClearHit()
        {
            HasHit = false;
            HitIndex = -1;
            LastSummary = "尚未命中 (no hit yet)";
            if (_marker != null) _marker.SetActive(false);
            if (_ring != null) _ring.enabled = false;
        }

        void OnDestroy()
        {
            if (_marker != null) Destroy(_marker);
            if (_ring != null) Destroy(_ring.gameObject);
            if (_markerMaterial != null) Destroy(_markerMaterial);
        }

        void UpdateMarker()
        {
            if (_marker == null || !_marker.activeSelf) return;
            _markerAge += Time.unscaledDeltaTime;
            if (_markerAge >= markerLifetime)
            {
                _marker.SetActive(false);
                if (_ring != null) _ring.enabled = false;
                return;
            }
            float pulse = 1f + Mathf.Sin(_markerAge * pulseSpeed) * pulseAmplitude;
            PositionRing(pulse);
            Vector3 baseScale = HitScale;
            float guard = 0.0005f;
            _marker.transform.localScale = new Vector3(
                Mathf.Max(guard, Mathf.Abs(baseScale.x) * 2f) * pulse,
                Mathf.Max(guard, Mathf.Abs(baseScale.y) * 2f) * pulse,
                Mathf.Max(guard, Mathf.Abs(baseScale.z) * 2f) * pulse);
            float fade = 1f - Mathf.Clamp01((_markerAge - (markerLifetime - 1.5f)) / 1.5f);
            if (_markerMaterial != null && _markerMaterial.HasProperty("_Color"))
            {
                Color c = markerColor;
                c.a = fade;
                _markerMaterial.color = c;
            }
        }

        void OnGUI()
        {
            if (!ShowOverlay) return;
            float x = Mathf.Max(10f, Screen.width - 430f);
            float y = 104f;
            GUI.Box(new Rect(x, y, 420f, 92f), "射线-高斯椭球检测 (Ray / Ellipsoid Inspector)  [I / 中键]");
            GUI.Label(new Rect(x + 10f, y + 26f, 360f, 60f), LastSummary);
            if (HasHit)
            {
                Color prev = GUI.color;
                GUI.color = HitColor;
                GUI.DrawTexture(new Rect(x + 382f, y + 24f, 26f, 26f), Texture2D.whiteTexture);
                GUI.color = prev;
            }
        }

        public static bool ShowOverlay = false;
    }
}
