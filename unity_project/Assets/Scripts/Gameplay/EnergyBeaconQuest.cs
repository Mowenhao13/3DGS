// CG3DGS Track 3 - Energy Beacon Quest.
// Light-exploration mini-game: three crystals use curated anchors for the two captured scenes
// and manifest positions for new reconstructions. Walk close (or click) to activate each one; activating all 3
// triggers a celebratory dynamic multi-light illumination sequence plus a completion banner.
// A quest timer tracks total completion time. No emojis.

using System.Collections;
using System.Collections.Generic;
using UnityEngine;
using CG3DGS.Fusion;
using CG3DGS.Interaction;

namespace CG3DGS.Gameplay
{
    public sealed class EnergyBeaconQuest : MonoBehaviour
    {
        [Header("Quest")]
        public KeyCode toggleKey = KeyCode.M;
        public float activationRadius = 1.6f;
        public float bobHeight = 0.25f;
        public float bobSpeed = 1.8f;
        public float celebrationDuration = 6.0f;

        [Header("Colors")]
        public Color beaconColor = new Color(0.35f, 0.85f, 1.00f);
        public Color activatedColor = new Color(1.00f, 0.82f, 0.25f);

        public bool QuestActive { get; private set; }
        public int ActivatedCount { get; private set; }
        public int TotalBeacons => _beacons.Count;
        public bool Completed { get; private set; }
        public float ElapsedTime { get; private set; }
        public string QuestStatus { get; private set; } = "未开始 (press M to start)";
        public string Banner { get; private set; } = "";
        public IReadOnlyList<Transform> BeaconTransforms
        {
            get
            {
                List<Transform> t = new List<Transform>();
                for (int i = 0; i < _beacons.Count; i++) if (_beacons[i] != null) t.Add(_beacons[i].transform);
                return t;
            }
        }

        readonly List<GameObject> _beacons = new List<GameObject>();
        readonly List<Light> _beaconLights = new List<Light>();
        readonly List<bool> _activated = new List<bool>();
        readonly List<Light> _celebrationLights = new List<Light>();
        SceneFusionManager _fusion;
        Material _beaconMaterial;
        float _bannerTimer;
        float _sceneScale = 1f;
        readonly float[] _baseHeights = new float[3];

        void Awake()
        {
            _fusion = FindObjectOfType<SceneFusionManager>();
            Shader sh = Shader.Find("CG3DGS/CustomBlinnPhongShadow");
            if (sh != null)
            {
                _beaconMaterial = new Material(sh);
                if (_beaconMaterial.HasProperty("_Color")) _beaconMaterial.color = beaconColor;
                if (_beaconMaterial.HasProperty("_EmissionColor")) _beaconMaterial.SetColor("_EmissionColor", beaconColor * 1.8f);
            }
        }

        void Start()
        {
            if (_fusion == null) _fusion = FindObjectOfType<SceneFusionManager>();
            if (_beacons.Count == 0 && _fusion != null && _fusion.ActiveManifest != null)
                SpawnFromManifest(_fusion.ActiveManifest);
        }

        public void SpawnFromManifest(SceneManifestLite manifest)
        {
            StopAllCoroutines();
            ClearCelebration();
            Banner = "";
            _bannerTimer = 0f;
            ClearBeacons();
            _sceneScale = manifest != null && SceneVariants.IsDesk(manifest.scene_id) ? 0.067f : 0.36f;
            Vector3[] points = new Vector3[0];
            if (manifest != null && manifest.HasBeacons) points = manifest.beacons;
            if (manifest != null && SceneVariants.IsDesk(manifest.scene_id))
            {
                points = new[] { new Vector3(-1.13f, 0.86f, 0.67f), new Vector3(-0.72f, 0.89f, 0.61f), new Vector3(-0.31f, 0.94f, 0.64f) };
            }
            else if (manifest != null && SceneVariants.IsCourtyard(manifest.scene_id))
            {
                points = new[] { new Vector3(-0.7f, 0.75f, 3.85f), new Vector3(5.32f, 0.68f, 2.6f), new Vector3(0.26f, 0.75f, -4.29f) };
            }
            if (points.Length == 0)
            {
                Camera cam = Camera.main;
                Vector3 basePos = cam != null ? cam.transform.position : new Vector3(0f, 1.5f, 0f);
                points = new[]
                {
                    basePos + new Vector3(2.5f, 0.8f, 2.0f),
                    basePos + new Vector3(-3.0f, 0.8f, -1.5f),
                    basePos + new Vector3(0.5f, 0.8f, -4.0f)
                };
            }
            for (int i = 0; i < points.Length && i < 3; i++) CreateBeacon(points[i], i);
            ActivatedCount = 0;
            Completed = false;
            ElapsedTime = 0f;
            QuestStatus = QuestActive ? "进行中: 0/" + _beacons.Count.ToString() : "未开始 (press M to start)";
        }

        void CreateBeacon(Vector3 position, int index)
        {
            GameObject root = new GameObject("EnergyBeacon_" + index.ToString());
            root.transform.SetParent(transform, true);
            root.transform.position = position;
            root.transform.localScale = Vector3.one * _sceneScale;
            _baseHeights[index] = position.y;

            GameObject crystal = new GameObject();
            crystal.name = "StarCrystal";
            MeshFilter mf = crystal.AddComponent<MeshFilter>();
            mf.sharedMesh = BuildOctahedronMesh();
            crystal.transform.SetParent(root.transform, false);
            crystal.transform.localPosition = Vector3.zero;
            crystal.transform.localScale = new Vector3(0.34f, 0.52f, 0.34f);
            MeshRenderer crystalRenderer = crystal.AddComponent<MeshRenderer>();
            crystalRenderer.sharedMaterial = _beaconMaterial;
            var col = crystal.AddComponent<SphereCollider>();
            col.radius = 0.85f;
            col.isTrigger = true;
            InteractiveProp prop = root.AddComponent<InteractiveProp>();
            prop.propType = InteractivePropType.Generic;
            prop.displayName = "能量水晶信标 " + (index + 1).ToString() + " (Energy Beacon)";
            prop.infoText = "靠近或点击以激活信标 (approach or click to activate).";

            GameObject lightGo = new GameObject("BeaconLight");
            lightGo.transform.SetParent(root.transform, false);
            lightGo.transform.localPosition = Vector3.up * 0.4f;
            Light light = lightGo.AddComponent<Light>();
            light.type = LightType.Point;
            light.color = beaconColor;
            light.intensity = 0f;
            light.range = 5.0f * _sceneScale;
            light.shadows = LightShadows.Soft;

            _beacons.Add(root);
            _beaconLights.Add(light);
            _activated.Add(false);
            crystal.AddComponent<BeaconSpin>();
        }

        Mesh _octahedronMesh;

        // Procedural star-crystal octahedron (Unity has no built-in octahedron primitive).
        Mesh BuildOctahedronMesh()
        {
            if (_octahedronMesh != null) return _octahedronMesh;
            Mesh mesh = new Mesh();
            mesh.name = "EnergyBeaconOctahedron";
            Vector3[] verts =
            {
                new Vector3(0f, 1f, 0f),    // 0 top
                new Vector3(1f, 0f, 0f),    // 1 +x
                new Vector3(0f, 0f, 1f),    // 2 +z
                new Vector3(-1f, 0f, 0f),   // 3 -x
                new Vector3(0f, 0f, -1f),   // 4 -z
                new Vector3(0f, -1f, 0f)    // 5 bottom
            };
            int[] tris =
            {
                0, 2, 1,  0, 3, 2,  0, 4, 3,  0, 1, 4,
                5, 1, 2,  5, 2, 3,  5, 3, 4,  5, 4, 1
            };
            mesh.vertices = verts;
            mesh.triangles = tris;
            Vector2[] uv = new Vector2[verts.Length];
            for (int i = 0; i < uv.Length; i++) uv[i] = new Vector2(verts[i].x * 0.5f + 0.5f, verts[i].z * 0.5f + 0.5f);
            mesh.uv = uv;
            mesh.RecalculateNormals();
            mesh.RecalculateBounds();
            _octahedronMesh = mesh;
            return mesh;
        }

        void ClearBeacons()
        {
            for (int i = 0; i < _beacons.Count; i++)
                if (_beacons[i] != null)
                {
                    _beacons[i].SetActive(false);
                    Destroy(_beacons[i]);
                }
            _beacons.Clear();
            _beaconLights.Clear();
            _activated.Clear();
        }

        void Update()
        {
            if (Input.GetKeyDown(toggleKey))
            {
                QuestActive = !QuestActive;
                if (QuestActive && Completed)
                {
                    StopAllCoroutines();
                    ClearCelebration();
                    Banner = "";
                    _bannerTimer = 0f;
                    Completed = false;
                    ActivatedCount = 0;
                    ElapsedTime = 0f;
                    for (int i = 0; i < _activated.Count; i++) _activated[i] = false;
                    for (int i = 0; i < _beaconLights.Count; i++)
                    {
                        _beacons[i].GetComponentInChildren<Renderer>().SetPropertyBlock(null);
                        _beaconLights[i].intensity = 0f;
                        _beaconLights[i].color = beaconColor;
                    }
                }
                QuestStatus = QuestActive ? "进行中: " + ActivatedCount.ToString() + "/" + _beacons.Count.ToString() : "已暂停 (paused)";
            }
            UpdateBanner();
            if (!QuestActive || Completed) return;

            ElapsedTime += Time.unscaledDeltaTime;
            Transform player = ResolvePlayer();
            for (int i = 0; i < _beacons.Count; i++)
            {
                GameObject go = _beacons[i];
                if (go == null) continue;
                go.transform.Rotate(Vector3.up, 60f * Time.unscaledDeltaTime, Space.World);
                Vector3 p = go.transform.position;
                p.y = _baseHeights[i] + Mathf.Sin(Time.unscaledTime * bobSpeed + i) * bobHeight * _sceneScale;
                go.transform.position = p;
                if (_activated[i]) continue;
                if (player == null) continue;
                float d = Vector3.Distance(player.position, go.transform.position);
                if (d <= ClickRadius) Activate(i);
                if (Completed) return;
            }
            QuestStatus = "进行中: " + ActivatedCount.ToString() + "/" + _beacons.Count.ToString()
                + "  用时 " + ElapsedTime.ToString("F1") + " 秒";
        }

        public bool Activate(int index)
        {
            if (index < 0 || index >= _beacons.Count) return false;
            if (_activated[index]) return false;
            _activated[index] = true;
            ActivatedCount++;
            Light l = _beaconLights[index];
            if (l != null)
            {
                l.intensity = 2.2f;
                l.color = activatedColor;
            }
            Renderer r = _beacons[index] != null ? _beacons[index].GetComponentInChildren<Renderer>() : null;
            if (r != null)
            {
                var tint = new MaterialPropertyBlock();
                tint.SetColor("_Color", activatedColor);
                r.SetPropertyBlock(tint);
            }
            if (ActivatedCount >= _beacons.Count && _beacons.Count > 0)
            {
                Completed = true;
                QuestStatus = "全部信标已激活 (all beacons activated)";
                Banner = "能量信标全部点亮 (All Energy Beacons Activated)  用时 " + ElapsedTime.ToString("F1") + " 秒";
                _bannerTimer = celebrationDuration;
                StartCoroutine(CelebrationSequence());
            }
            return true;
        }

        float ClickRadius => _sceneScale < 0.1f ? activationRadius * 0.1f : activationRadius;

        public bool TryActivateClick(Vector3 worldPoint)
        {
            if (!QuestActive || Completed) return false;
            int nearest = -1;
            float best = ClickRadius;
            for (int i = 0; i < _beacons.Count; i++)
            {
                if (_beacons[i] == null) continue;
                float d = Vector3.Distance(worldPoint, _beacons[i].transform.position);
                if (d >= best) continue;
                nearest = i;
                best = d;
            }
            return Activate(nearest);
        }

        void OnDestroy()
        {
            if (_octahedronMesh != null) Destroy(_octahedronMesh);
            if (_beaconMaterial != null) Destroy(_beaconMaterial);
        }

        IEnumerator CelebrationSequence()
        {
            Vector3 center = Vector3.zero;
            foreach (GameObject beacon in _beacons) center += beacon.transform.position;
            center /= Mathf.Max(1, _beacons.Count);
            float scale = _sceneScale < 0.1f ? _sceneScale : 1f;
            int count = 4;
            for (int i = 0; i < count; i++)
            {
                GameObject go = new GameObject("CelebrationLight_" + i.ToString());
                go.transform.SetParent(transform, true);
                float ang = (float)i / count * Mathf.PI * 2f;
                go.transform.position = center + scale * new Vector3(Mathf.Cos(ang) * 4f, 1.4f, Mathf.Sin(ang) * 4f);
                Light l = go.AddComponent<Light>();
                l.type = LightType.Point;
                l.color = Color.HSVToRGB((float)i / count, 0.55f, 1f);
                l.intensity = 0f;
                l.range = 6f * scale;
                l.shadows = LightShadows.Soft;
                _celebrationLights.Add(l);
            }
            float t = 0f;
            while (t < celebrationDuration && _celebrationLights.Count > 0)
            {
                t += Time.unscaledDeltaTime;
                float k = Mathf.Clamp01(t / celebrationDuration);
                float pulse = 0.5f + 0.5f * Mathf.Sin(t * 6f);
                for (int i = 0; i < _celebrationLights.Count; i++)
                {
                    Light l = _celebrationLights[i];
                    if (l == null) continue;
                    l.intensity = (1.25f * pulse + 0.25f) * (1f - k);
                    float ang = t * 1.6f + (float)i / _celebrationLights.Count * Mathf.PI * 2f;
                    l.transform.position = center + scale * new Vector3(Mathf.Cos(ang) * 4f, 1.4f + Mathf.Sin(t * 2f + i) * 0.6f, Mathf.Sin(ang) * 4f);
                }
                yield return null;
            }
            ClearCelebration();
        }

        void ClearCelebration()
        {
            for (int i = 0; i < _celebrationLights.Count; i++)
                if (_celebrationLights[i] != null) Destroy(_celebrationLights[i].gameObject);
            _celebrationLights.Clear();
        }

        void UpdateBanner()
        {
            if (_bannerTimer <= 0f) { Banner = ""; return; }
            _bannerTimer -= Time.unscaledDeltaTime;
            if (_bannerTimer <= 0f) Banner = "";
        }

        Transform ResolvePlayer()
        {
            RoamingCameraController roam = FindObjectOfType<RoamingCameraController>();
            if (roam != null && roam.ThirdPerson && roam.Avatar != null) return roam.Avatar;
            Camera cam = Camera.main;
            return cam != null ? cam.transform : null;
        }

        void OnGUI()
        {
            if (!ShowOverlay) return;
            float x = Mathf.Max(10f, Screen.width - 430f);
            float y = 204f;
            GUI.Box(new Rect(x, y, 420f, 64f), "能量信标探索任务 (Energy Beacon Quest)  [M]");
            GUI.Label(new Rect(x + 10f, y + 24f, 400f, 22f), QuestStatus);

            if (!string.IsNullOrEmpty(Banner))
            {
                float w = 560f;
                float h = 54f;
                Rect rect = new Rect((Screen.width - w) * 0.5f, 80f, w, h);
                GUI.Box(rect, Banner);
            }
        }

        public static bool ShowOverlay = false;
    }

    public sealed class BeaconSpin : MonoBehaviour
    {
        void Update()
        {
            transform.Rotate(Vector3.up, 90f * Time.unscaledDeltaTime, Space.World);
        }
    }
}
