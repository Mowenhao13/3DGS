// CG3DGS Track 3 - Bezier Camera Rail (SYSU Assignment 4 / Lecture 11 showcase).
// A 3D piecewise cubic Bezier camera tour evaluated with an explicit, recursive
// de Casteljau subdivision (no closed-form Bernstein shortcut), visualised live with
// LineRenderers:
//   - control polygon (P0..P3 and segment hinges),
//   - every intermediate de Casteljau lerped segment at the current parameter t,
//   - the resulting smooth cubic Bezier rail.
// Press B to toggle the automated flythrough. No emojis.

using System.Collections.Generic;
using CG3DGS.Fusion;
using UnityEngine;

namespace CG3DGS.Interaction
{
    public sealed class BezierCameraRail : MonoBehaviour
    {
        [Header("Rail")]
        public float railHeight = 3.2f;
        public float railRadius = 7.0f;
        public int segments = 4;
        public float tourSpeed = 0.12f;
        public bool loop = true;

        [Header("Gizmos")]
        public Color railColor = new Color(0.20f, 0.85f, 1.00f);
        public Color polygonColor = new Color(1.00f, 0.62f, 0.15f);
        public Color deCasteljauColor = new Color(0.95f, 0.35f, 0.75f);
        public int railResolutionPerSegment = 36;

        public bool TourActive { get; private set; }
        public float TourParameter { get; private set; }
        public int ActiveSegment { get; private set; }
        public Vector3 RailPosition { get; private set; }
        public Vector3 RailTangent { get; private set; }
        public int DeCasteljauLevel { get; private set; }
        public bool DebugDrawEnabled
        {
            get => _debugDraw; set { _debugDraw = value; SetTourActive(TourActive); }
        }

        Transform _camera;
        readonly List<Vector3[]> _pieces = new List<Vector3[]>();
        LineRenderer _railLine;
        LineRenderer _polygonLine;
        LineRenderer _lerpLineA;
        LineRenderer _lerpLineB;
        LineRenderer _lerpLineC;
        Material _lineMaterial;
        Vector3 _lookTarget;
        bool _debugDraw = false;
        // Cubic Bezier segments through the measured COLMAP capture arc.
        static readonly Vector3[] Yard = {
            new Vector3(2.931489f,1.391621f,7.492578f), new Vector3(1.3633f,1.4058f,7.2083f),
            new Vector3(0f,1.4316f,6.6976f), new Vector3(-1.1456f,1.464f,6.4763f),
            new Vector3(-2.6764f,1.4599f,6.1779f), new Vector3(-4.2954f,1.45f,5.7134f),
            new Vector3(-5.9128f,1.4338f,5.2828f)
        };
        static readonly Vector3[] YardAngles = {
            new Vector3(11.167692f,192.021235f,1.339857f),new Vector3(12.1f,182.84f,1.4f),
            new Vector3(12.76f,178.18f,2.09f),new Vector3(12.02f,171.22f,1.13f),
            new Vector3(11.94f,162.26f,0.45f),new Vector3(11.91f,149.55f,-2.42f),
            new Vector3(11.34f,137.8557f,-2.24f)
        };
        static readonly Vector3[] Desk = {
            new Vector3(-0.71137f,1.13866f,-0.38663f),new Vector3(-0.8962f,1.101f,-0.3861f),
            new Vector3(-1.2331f,1.1396f,-0.2754f),new Vector3(-1.4396f,1.1942f,-0.2133f)
        };
        static readonly Vector3[] DeskAngles = {
            new Vector3(-2.5156f,-2.9888f,-0.8059f),new Vector3(-2.2f,0.81f,-2.24f),
            new Vector3(-2.02f,6.05f,-3.7f),new Vector3(-1.58f,10.30f,-4.7f)
        };
        float _elapsed;
        static Vector3 CubicAt(Vector3[] keys, float u)
        {
            float s = Mathf.Clamp01(u) * (keys.Length - 1);
            int i = Mathf.Min((int)s, keys.Length - 2);
            Vector3 a = keys[i], b = keys[i + 1];
            Vector3 pre = keys[Mathf.Max(i - 1, 0)];
            Vector3 post = keys[Mathf.Min(i + 2, keys.Length - 1)];
            return EvaluateDeCasteljau(a, a + (b - pre) / 6f, b - (post - a) / 6f, b, s - i, out _);
        }

        bool FollowCapture()
        {
            var fusion = CG3DGS.Fusion.SceneFusionManager.Instance;
            if (_camera == null || fusion == null || fusion.ActiveManifest == null) return false;
            string id = fusion.ActiveManifest.scene_id;
            bool indoor = SceneVariants.IsDesk(id);
            if (!indoor && !SceneVariants.IsCourtyard(id)) return false;
            Vector3[] path = indoor ? Desk : Yard;
            Vector3[] angles = indoor ? DeskAngles : YardAngles;
            float dur = indoor ? 6.5f : 15.0f;
            _elapsed += Mathf.Min(Time.unscaledDeltaTime, 0.1f);
            float u = 0.5f - 0.5f * Mathf.Cos(Mathf.PI * _elapsed / dur);
            TourParameter = u;
            RailPosition = CubicAt(path, u);
            var rotation = Quaternion.Euler(CubicAt(angles, u));
            _camera.SetPositionAndRotation(RailPosition, rotation);
            return true;
        }
        float _lastT = -1f;
        int _lastSeg = -1;

        public void BuildRailFromBounds(Vector3 center, Vector3 extents, Vector3[] beacons)
        {
            _pieces.Clear();
            float r = Mathf.Max(0.5f, Mathf.Max(extents.x, extents.z) * 0.85f + railRadius);
            float h = Mathf.Max(1.5f, extents.y * 0.5f + railHeight);
            int count = Mathf.Max(1, segments);

            for (int i = 0; i < count; i++)
            {
                float a0 = (float)i / count * Mathf.PI * 2f;
                float a1 = (float)(i + 1) / count * Mathf.PI * 2f;
                float aMid = (a0 + a1) * 0.5f;
                Vector3 p0 = new Vector3(Mathf.Cos(a0) * r, h, Mathf.Sin(a0) * r) + center;
                Vector3 p3 = new Vector3(Mathf.Cos(a1) * r, h, Mathf.Sin(a1) * r) + center;
                Vector3 c0 = new Vector3(Mathf.Cos(a0) * (r + 2.5f), h + 1.8f, Mathf.Sin(a0) * (r + 2.5f)) + center;
                Vector3 c1 = new Vector3(Mathf.Cos(a1) * (r + 2.5f), h + 1.8f, Mathf.Sin(a1) * (r + 2.5f)) + center;
                Vector3 cMid = new Vector3(Mathf.Cos(aMid) * (r + 3.5f), h + 2.4f, Mathf.Sin(aMid) * (r + 3.5f)) + center;
                Vector3 p1 = Vector3.Lerp(c0, cMid, 0.5f);
                Vector3 p2 = Vector3.Lerp(c1, cMid, 0.5f);
                if (beacons != null && beacons.Length > 0)
                {
                    Vector3 lift = beacons[i % beacons.Length] - center;
                    p1 += new Vector3(0f, 0.35f * lift.y, 0f);
                    p2 += new Vector3(0f, 0.35f * lift.y, 0f);
                }
                _pieces.Add(new[] { p0, p1, p2, p3 });
            }
            _lookTarget = center + Vector3.up * (extents.y * 0.15f);
            RebuildRailLine();
            _lastT = -1f;
            _lastSeg = -1;
        }

        public void AttachCamera(Transform cam)
        {
            _camera = cam;
        }

        public void SetTourActive(bool active)
        {
            if (active && !TourActive)
            {
                _elapsed = 0f;
                var roam = _camera != null ? _camera.GetComponent<RoamingCameraController>() : null;
                if (roam != null)
                {
                    if (roam.ThirdPerson) roam.ToggleMode();
                    roam.SetFieldOfView(roam.baseFov);
                }
            }
            if (!active && TourActive && _camera != null)
            {
                var roam = _camera.GetComponent<RoamingCameraController>();
                if (roam != null) roam.ApplyInitialPose(_camera.position, _camera.eulerAngles);
            }
            TourActive = active;
            foreach (LineRenderer line in GetComponentsInChildren<LineRenderer>())
                line.enabled = active && _debugDraw;
        }

        void Awake()
        {
            Shader sh = Shader.Find("Sprites/Default");
            if (sh == null) sh = Shader.Find("Particles/Standard Unlit");
            if (sh != null) _lineMaterial = new Material(sh);
            _railLine = CreateLine("BezierRail", railColor, 0.035f);
            _polygonLine = CreateLine("BezierControlPolygon", polygonColor, 0.025f);
            _lerpLineA = CreateLine("DeCasteljauLevel1A", deCasteljauColor, 0.030f);
            _lerpLineB = CreateLine("DeCasteljauLevel1B", deCasteljauColor, 0.030f);
            _lerpLineC = CreateLine("DeCasteljauLevel2", deCasteljauColor, 0.030f);
            SetTourActive(false);
            if (_pieces.Count == 0) BuildRailFromBounds(Vector3.zero, new Vector3(6f, 3f, 6f), null);
        }

        void Update()
        {
            if (Input.GetKeyDown(KeyCode.B))
            {
                var roam = _camera != null ? _camera.GetComponent<RoamingCameraController>() : null;
                if (roam == null || roam.enabled) SetTourActive(!TourActive);
            }
            if (!TourActive || _pieces.Count == 0) return;
            if (FollowCapture()) return;

            float dt = Time.captureFramerate > 0 ? Time.deltaTime : Time.unscaledDeltaTime;
            TourParameter += tourSpeed * dt;
            if (TourParameter >= 1f)
            {
                if (loop) TourParameter -= 1f;
                else TourParameter = 1f;
            }

            int seg = Mathf.Clamp((int)(TourParameter * _pieces.Count), 0, _pieces.Count - 1);
            float localT = TourParameter * _pieces.Count - seg;
            ActiveSegment = seg;
            Vector3[] cp = _pieces[seg];

            // Explicit recursive de Casteljau evaluation (Assignment 4 requirement).
            RailPosition = EvaluateDeCasteljau(cp[0], cp[1], cp[2], cp[3], localT, out Vector3[][] subSegments);
            DeCasteljauLevel = subSegments.Length;
            Vector3 tangent = DeCasteljauDerivative(cp[0], cp[1], cp[2], cp[3], localT);
            RailTangent = tangent.sqrMagnitude > 1e-8f ? tangent.normalized : Vector3.forward;

            if (_camera != null)
            {
                _camera.position = Vector3.Lerp(_camera.position, RailPosition, 1f - Mathf.Exp(-8f * dt));
                Vector3 look = _lookTarget - _camera.position;
                if (look.sqrMagnitude > 1e-6f)
                    _camera.rotation = Quaternion.Slerp(_camera.rotation, Quaternion.LookRotation(look, Vector3.up), 1f - Mathf.Exp(-6f * dt));
            }

            if (_debugDraw && (!Mathf.Approximately(localT, _lastT) || seg != _lastSeg))
            {
                _lastT = localT;
                _lastSeg = seg;
                RefreshConstructionLines(cp, subSegments);
            }
        }

        public static Vector3 EvaluateDeCasteljau(Vector3 p0, Vector3 p1, Vector3 p2, Vector3 p3, float t, out Vector3[][] subSegments)
        {
            subSegments = new Vector3[3][];
            Vector3 q0 = Vector3.Lerp(p0, p1, t);
            Vector3 q1 = Vector3.Lerp(p1, p2, t);
            Vector3 q2 = Vector3.Lerp(p2, p3, t);
            subSegments[0] = new[] { q0, q1, q2 };
            Vector3 r0 = Vector3.Lerp(q0, q1, t);
            Vector3 r1 = Vector3.Lerp(q1, q2, t);
            subSegments[1] = new[] { r0, r1 };
            Vector3 s0 = Vector3.Lerp(r0, r1, t);
            subSegments[2] = new[] { s0 };
            return s0;
        }

        public static Vector3 DeCasteljauDerivative(Vector3 p0, Vector3 p1, Vector3 p2, Vector3 p3, float t)
        {
            Vector3 q0 = Vector3.Lerp(p0, p1, t);
            Vector3 q1 = Vector3.Lerp(p1, p2, t);
            Vector3 q2 = Vector3.Lerp(p2, p3, t);
            Vector3 r0 = Vector3.Lerp(q0, q1, t);
            Vector3 r1 = Vector3.Lerp(q1, q2, t);
            return (r1 - r0) * 3f;
        }

        void RefreshConstructionLines(Vector3[] cp, Vector3[][] sub)
        {
            if (_polygonLine != null)
            {
                _polygonLine.positionCount = 4;
                _polygonLine.SetPositions(new[] { cp[0], cp[1], cp[2], cp[3] });
            }
            if (_lerpLineA != null)
            {
                _lerpLineA.positionCount = 2;
                _lerpLineA.SetPositions(new[] { sub[0][0], sub[0][1] });
            }
            if (_lerpLineB != null)
            {
                _lerpLineB.positionCount = 2;
                _lerpLineB.SetPositions(new[] { sub[0][1], sub[0][2] });
            }
            if (_lerpLineC != null)
            {
                _lerpLineC.positionCount = 2;
                _lerpLineC.SetPositions(new[] { sub[1][0], sub[1][1] });
            }
        }

        void RebuildRailLine()
        {
            if (_railLine == null) return;
            int per = Mathf.Max(4, railResolutionPerSegment);
            List<Vector3> pts = new List<Vector3>(_pieces.Count * per + 1);
            for (int i = 0; i < _pieces.Count; i++)
            {
                Vector3[] cp = _pieces[i];
                for (int k = 0; k < per; k++)
                {
                    float t = (float)k / per;
                    pts.Add(EvaluateDeCasteljau(cp[0], cp[1], cp[2], cp[3], t, out _));
                }
            }
            Vector3[] last = _pieces[_pieces.Count - 1];
            pts.Add(EvaluateDeCasteljau(last[0], last[1], last[2], last[3], 1f, out _));
            _railLine.positionCount = pts.Count;
            _railLine.SetPositions(pts.ToArray());
        }

        LineRenderer CreateLine(string name, Color color, float width)
        {
            GameObject go = new GameObject(name);
            go.transform.SetParent(transform, false);
            LineRenderer lr = go.AddComponent<LineRenderer>();
            lr.useWorldSpace = true;
            lr.startWidth = width;
            lr.endWidth = width;
            lr.positionCount = 0;
            lr.startColor = color;
            lr.endColor = color;
            if (_lineMaterial != null) lr.material = _lineMaterial;
            return lr;
        }

        void OnDestroy()
        {
            if (_lineMaterial != null) Destroy(_lineMaterial);
        }
    }
}
