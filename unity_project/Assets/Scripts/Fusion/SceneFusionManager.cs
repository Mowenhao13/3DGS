// CG3DGS Track 3 - Scene Fusion Manager.
// Runtime loader that fuses a photorealistic 3DGS reconstruction with virtual 3D campus props:
//   - Discovers every <scene_id>/ folder under Application.streamingAssetsPath/Scenes plus any
//     newly dropped folder (scenes_index.json is merged with the on-disk directory listing).
//   - Loads point_cloud.ply with GaussianSplatPlyLoader and feeds GaussianSplatRenderer.
//   - Loads proxy_collider.obj with ObjMeshRuntimeLoader, attaches a MeshCollider for rigidbody
//     physics and a ShadowCatcherProxy material so virtual props cast real shadows onto the
//     reconstructed 3DGS ground.
//   - Spawns virtual props shaded with CG3DGS/CustomBlinnPhongShadow (sun dial, pavilion arch,
//     streetlamp point light, info kiosk, movable rigidbody cubes).
//   - Dynamic directional sun (J/K keys) and an orbiting player torch point light (L key).
// No emojis.

using System.Collections.Generic;
using System.IO;
using UnityEngine;
using CG3DGS.Core;
using CG3DGS.Interaction;

namespace CG3DGS.Fusion
{
    public sealed class SceneFusionManager : MonoBehaviour
    {
        [Header("Virtual Props")]
        public Material customBlinnPhongMaterial;
        public Material shadowCatcherMaterial;
        public Color propTint = new Color(0.82f, 0.84f, 0.88f);
        public Color accentTint = new Color(0.95f, 0.58f, 0.18f);
        public bool spawnVirtualProps = true;
        public bool spawnPropCubes = true;
        public bool snapVirtualPropsToCollider = true;

        [Header("Sun")]
        public float sunIntensity = 1.15f;
        public Color sunColor = new Color(1.00f, 0.96f, 0.90f);
        public float sunStepDegrees = 8f;

        [Header("Torch")]
        public float torchRange = 9.0f;
        public float torchIntensity = 2.4f;
        public Color torchColor = new Color(1.00f, 0.78f, 0.45f);

        public static SceneFusionManager Instance { get; private set; }
        public string ActiveSceneId { get; private set; } = "";
        public SceneManifestLite ActiveManifest { get; private set; }
        public SceneManifestData CoreManifest { get; private set; }
        public List<string> SceneIds => _sceneIds;
        public bool IsLoading { get; private set; }
        public string StatusMessage { get; private set; } = "就绪 (ready)";
        public Light SunLight => _sun;
        public Light TorchLight => _torch;
        public Transform VirtualPropRoot => _propRoot;
        public GameObject ColliderRoot => _colliderRoot;
        public bool TorchOn { get; private set; }
        public float SunYaw => _sunYaw;

        readonly List<string> _sceneIds = new List<string>();
        Light _lamp;
        Material _ownedPropMaterial, _ownedShadowMaterial;
        GaussianSplatRenderer _renderer;
        Transform _propRoot;
        GameObject _colliderRoot;
        MeshCollider _collider;
        Mesh _shadowCatcherMesh;
        Light _sun;
        Light _torch;
        float _sunYaw = 52f;
        float _sunPitch = 48f;
        string _scenesRoot;

        void Awake()
        {
            Instance = this;
            _renderer = FindObjectOfType<GaussianSplatRenderer>();
            _scenesRoot = Path.Combine(Application.streamingAssetsPath, "Scenes");
            EnsureLighting();
            EnsureRoots();
            DiscoverScenes();
        }

        void Start()
        {
            if (_renderer == null) _renderer = FindObjectOfType<GaussianSplatRenderer>();
            if (customBlinnPhongMaterial == null)
            {
                Shader sh = Shader.Find("CG3DGS/CustomBlinnPhongShadow");
                if (sh != null) customBlinnPhongMaterial = _ownedPropMaterial = new Material(sh) { color = propTint };
            }
            if (shadowCatcherMaterial == null)
            {
                Shader sh = Shader.Find("CG3DGS/ShadowCatcherProxy");
                if (sh != null) shadowCatcherMaterial = _ownedShadowMaterial = new Material(sh);
            }
            if (string.IsNullOrEmpty(ActiveSceneId) && _sceneIds.Count > 0)
                LoadScene(_sceneIds[0]);
        }

        void EnsureLighting()
        {
            if (_sun == null)
            {
                // Reuse any existing directional light (e.g. the one created by the bootstrap)
                // before creating a new one, so the scene never ends up with two suns.
                Light[] allLights = FindObjectsOfType<Light>();
                for (int i = 0; i < allLights.Length; i++)
                {
                    if (allLights[i] != null && allLights[i].type == LightType.Directional)
                    {
                        _sun = allLights[i];
                        break;
                    }
                }
            }
            if (_sun == null)
            {
                GameObject sunGo = GameObject.Find("FusionSun");
                if (sunGo == null)
                {
                    sunGo = new GameObject("FusionSun");
                    sunGo.transform.SetParent(transform, false);
                }
                _sun = sunGo.GetComponent<Light>();
                if (_sun == null) _sun = sunGo.AddComponent<Light>();
                _sun.type = LightType.Directional;
                _sun.color = sunColor;
                _sun.intensity = sunIntensity;
                _sun.shadows = LightShadows.Soft;
                _sun.shadowStrength = 0.85f;
                _sun.shadowBias = 0.03f;
                _sun.shadowNormalBias = 0.02f;
                ApplySunRotation();
            }
            if (_torch == null)
            {
                GameObject torchGo = GameObject.Find("PlayerTorch");
                if (torchGo == null)
                {
                    torchGo = new GameObject("PlayerTorch");
                    torchGo.transform.SetParent(transform, false);
                }
                _torch = torchGo.GetComponent<Light>();
                if (_torch == null) _torch = torchGo.AddComponent<Light>();
                _torch.type = LightType.Point;
                _torch.color = torchColor;
                _torch.intensity = torchIntensity;
                _torch.range = torchRange;
                _torch.shadows = LightShadows.Soft;
                _torch.enabled = false;
            }
        }

        void EnsureRoots()
        {
            if (_propRoot == null)
            {
                GameObject go = GameObject.Find("VirtualProps");
                if (go == null) go = new GameObject("VirtualProps");
                go.transform.SetParent(transform, true);
                _propRoot = go.transform;
            }
            if (_colliderRoot == null)
            {
                GameObject go = GameObject.Find("ProxyCollider");
                if (go == null) go = new GameObject("ProxyCollider");
                go.transform.SetParent(transform, true);
                _colliderRoot = go;
            }
        }

        void ApplySunRotation()
        {
            if (_sun == null) return;
            _sun.transform.rotation = Quaternion.Euler(_sunPitch, _sunYaw, 0f);
        }

        // ------------------------------------------------------------- discovery
        public void DiscoverScenes()
        {
            _sceneIds.Clear();
            if (string.IsNullOrEmpty(_scenesRoot)) _scenesRoot = Path.Combine(Application.streamingAssetsPath, "Scenes");
            try
            {
                string indexPath = Path.Combine(_scenesRoot, "scenes_index.json");
                if (File.Exists(indexPath))
                {
                    string json = File.ReadAllText(indexPath);
                    ScenesIndexFile parsed = null;
                    try { parsed = JsonUtility.FromJson<ScenesIndexFile>(json); } catch { }
                    if (parsed != null && parsed.scenes != null)
                        foreach (string id in parsed.scenes)
                            AddSceneId(id);
                    if (parsed == null || parsed.scenes == null || parsed.scenes.Length == 0)
                    {
                        // Regex fallback: still honours the "scenes" array without JsonUtility.
                        foreach (System.Text.RegularExpressions.Match m in
                                 System.Text.RegularExpressions.Regex.Matches(json, "\"scenes\"\\s*:\\s*\\[(.*?)\\]", System.Text.RegularExpressions.RegexOptions.Singleline))
                        {
                            foreach (System.Text.RegularExpressions.Match s in
                                     System.Text.RegularExpressions.Regex.Matches(m.Groups[1].Value, "\"([^\"]+)\""))
                                AddSceneId(s.Groups[1].Value);
                        }
                    }
                }
                if (Directory.Exists(_scenesRoot))
                {
                    string[] dirs = Directory.GetDirectories(_scenesRoot);
                    foreach (string dir in dirs)
                    {
                        string id = Path.GetFileName(dir);
                        if (string.IsNullOrEmpty(id)) continue;
                        if (File.Exists(Path.Combine(dir, "point_cloud.ply")) || File.Exists(Path.Combine(dir, "scene_manifest.json")))
                            AddSceneId(id);
                    }
                }
            }
            catch (System.Exception ex)
            {
                StatusMessage = "场景发现失败: " + ex.Message;
            }
            SceneVariants.Prioritize(_sceneIds);
            if (_sceneIds.Count == 0) _sceneIds.Add("courtyard_demo");
            StatusMessage = "已发现场景 " + _sceneIds.Count.ToString() + " 个 (scenes discovered)";
        }

        void AddSceneId(string id)
        {
            if (string.IsNullOrEmpty(id)) return;
            id = id.Trim();
            if (!_sceneIds.Contains(id)) _sceneIds.Add(id);
        }

        // ---------------------------------------------------------------- loading
        public bool LoadScene(string sceneId)
        {
            if (_renderer == null) _renderer = FindObjectOfType<GaussianSplatRenderer>();

            // Idempotent: both this component Start() and RuntimeSceneBootstrap request the
            // first scene during boot. Reloading the same id would rebuild the collider and
            // respawn every prop a second time, so treat an identical active id as a no-op.
            if (!IsLoading && !string.IsNullOrEmpty(ActiveSceneId) && ActiveSceneId == sceneId)
            {
                StatusMessage = "场景已加载: " + sceneId + " (already active)";
                return true;
            }

            string dir = Path.Combine(_scenesRoot, sceneId);
            string ply = Path.Combine(dir, "point_cloud.ply");
            if (!File.Exists(ply))
            {
                StatusMessage = "缺少 PLY: " + sceneId + " (missing point_cloud.ply)";
                return false;
            }

            IsLoading = true;
            try
            {
                SceneManifestLite manifest = SceneManifestLite.LoadSceneFolder(dir);
                // The six manifests carry the calibrated capture poses. Only
                // commit the new metadata once the matching point cloud is ready.
                bool samePlace = SceneVariants.SamePlace(ActiveSceneId, sceneId);
                SceneManifestData core = File.Exists(Path.Combine(dir, "scene_manifest.json"))
                    ? SceneManifestData.LoadSceneFolder(dir) : null;
                if (manifest.scene_id != sceneId && SceneVariants.NextTier(sceneId) != null)
                    throw new InvalidDataException("Unexpected scene_id for " + sceneId);
                var data = GaussianSplatPlyLoader.LoadPlyDetailed(ply);
                if (_renderer == null)
                {
                    StatusMessage = "GaussianSplatRenderer 缺失 (missing renderer)";
                    return false;
                }
                if (manifest.splat_count > 0 && manifest.splat_count != data.splats.Length)
                    throw new InvalidDataException("Unexpected PLY vertex count for " + sceneId);
                // Always upload, including Optimized <-> Original at equal counts.
                _renderer.LoadSceneSplatData(data);
                CoreManifest = core;

                ActiveSceneId = sceneId;
                ActiveManifest = manifest;
                var inspector = FindObjectOfType<RayEllipsoidInspector>();
                if (inspector != null) inspector.ClearHit();
                if (samePlace)
                {
                    // Buffer replacement releases the F5 wireframe. Recreate
                    // just that mesh, leaving the physics world and lights intact.
                    if (_collider != null) _renderer.SetColliderOverlay(_collider.sharedMesh);
                    StatusMessage = SceneVariants.Label(manifest);
                    return true;
                }
                // Light the camera-facing side of the gate and kiosk.
                SetSunYaw(SceneVariants.IsCourtyard(sceneId) ? 185f : manifest.light_dir_euler.y);
                var launcher = FindObjectOfType<CG3DGS.Gameplay.PhysicsBallLauncher>();
                if (launcher != null) launcher.ClearBalls();
                BuildCollider(dir);
                if (spawnVirtualProps) SpawnVirtualProps(manifest);
                // Re-seed the energy beacon quest so the beacons follow the newly loaded scene.
                CG3DGS.Gameplay.EnergyBeaconQuest quest = FindObjectOfType<CG3DGS.Gameplay.EnergyBeaconQuest>();
                if (quest != null) quest.SpawnFromManifest(manifest);
                // Rebuild the Bezier camera rail around the new scene bounds.
                CG3DGS.Interaction.BezierCameraRail rail = FindObjectOfType<CG3DGS.Interaction.BezierCameraRail>();
                if (rail != null)
                {
                    Vector3 c = (manifest.bounds_min + manifest.bounds_max) * 0.5f;
                    Vector3 e = (manifest.bounds_max - manifest.bounds_min) * 0.5f;
                    rail.BuildRailFromBounds(c, e, manifest.beacons ?? new Vector3[0]);
                }
                StatusMessage = "场景已加载: " + sceneId + " (" + data.splats.Length.ToString() + " splats, SH" + data.shDegree.ToString() + ")";
                return true;
            }
            catch (System.Exception ex)
            {
                StatusMessage = "加载失败: " + ex.Message;
                return false;
            }
            finally
            {
                IsLoading = false;
            }
        }

        void BuildCollider(string sceneDir)
        {
            if (_colliderRoot == null) EnsureRoots();
            MeshCollider[] old = _colliderRoot.GetComponentsInChildren<MeshCollider>(true);
            for (int i = old.Length - 1; i >= 0; i--)
            {
                if (old[i] == null) continue;
                old[i].gameObject.SetActive(false);
                if (old[i].sharedMesh != null) Destroy(old[i].sharedMesh);
                Destroy(old[i].gameObject);
            }
            if (_shadowCatcherMesh != null)
            {
                Destroy(_shadowCatcherMesh);
                _shadowCatcherMesh = null;
            }
            foreach (Transform child in _colliderRoot.transform)
            {
                if (child == null) continue;
                child.gameObject.SetActive(false);
                Destroy(child.gameObject);
            }

            string objPath = Path.Combine(sceneDir, "proxy_collider.obj");
            Mesh mesh = null;
            if (File.Exists(objPath))
            {
                mesh = ObjMeshRuntimeLoader.LoadObjMesh(objPath);
            }
            if (mesh == null)
            {
                // Fallback: procedural ground plane at y=0 so physics and shadows always work.
                mesh = new Mesh();
                mesh.vertices = new[]
                {
                    new Vector3(-20f, 0f, -20f), new Vector3(20f, 0f, -20f),
                    new Vector3(20f, 0f, 20f), new Vector3(-20f, 0f, 20f)
                };
                mesh.uv = new[] { new Vector2(0f, 0f), new Vector2(1f, 0f), new Vector2(1f, 1f), new Vector2(0f, 1f) };
                mesh.triangles = new[] { 0, 2, 1, 0, 3, 2 };
                mesh.RecalculateNormals();
                mesh.RecalculateBounds();
            }

            string shadowCatcherPath = Path.Combine(sceneDir, "shadow_catcher.obj");
            bool hasSeparateCatcher = File.Exists(shadowCatcherPath);
            if (hasSeparateCatcher)
            {
                _shadowCatcherMesh = ObjMeshRuntimeLoader.LoadObjMesh(shadowCatcherPath);
                hasSeparateCatcher = _shadowCatcherMesh != null;
            }

            GameObject go = new GameObject("ProxyCollider_" + Path.GetFileName(sceneDir));
            go.transform.SetParent(_colliderRoot.transform, false);
            MeshFilter mf = go.AddComponent<MeshFilter>();
            mf.sharedMesh = mesh;
            _collider = go.AddComponent<MeshCollider>();
            _collider.sharedMesh = mesh;
            _renderer.SetColliderOverlay(mesh);
            _collider.convex = false;
            MeshRenderer mr = go.AddComponent<MeshRenderer>();
            if (hasSeparateCatcher)
            {
                // Decoupled mode: proxy_collider.obj handles physics only; shadow_catcher.obj renders shadows.
                mr.enabled = false;
                GameObject catcherGo = new GameObject("ShadowCatcher_" + Path.GetFileName(sceneDir));
                catcherGo.transform.SetParent(_colliderRoot.transform, false);
                catcherGo.AddComponent<MeshFilter>().sharedMesh = _shadowCatcherMesh;
                MeshRenderer catcherMr = catcherGo.AddComponent<MeshRenderer>();
                catcherMr.sharedMaterial = shadowCatcherMaterial;
                catcherMr.shadowCastingMode = UnityEngine.Rendering.ShadowCastingMode.Off;
                catcherMr.receiveShadows = true;
            }
            else
            {
                mr.sharedMaterial = shadowCatcherMaterial;
                mr.shadowCastingMode = UnityEngine.Rendering.ShadowCastingMode.Off;
                mr.receiveShadows = true;
            }

            RoamingCameraController roam = FindObjectOfType<RoamingCameraController>();
            if (roam != null) roam.SetGroundWalkAvailable(true, null);
        }

        Vector3 SnapToColliderSurface(Vector3 pos, float probeUp, float maxDrop)
        {
            if (!snapVirtualPropsToCollider || _collider == null) return pos;
            Ray downRay = new Ray(pos + Vector3.up * probeUp, Vector3.down);
            if (_collider.Raycast(downRay, out RaycastHit hit, probeUp + maxDrop))
            {
                return hit.point;
            }
            return pos;
        }

        // ------------------------------------------------------------- virtual props
        void SpawnVirtualProps(SceneManifestLite manifest)
        {
            if (_propRoot == null) EnsureRoots();
            foreach (Transform child in _propRoot)
            {
                child.gameObject.SetActive(false);
                Destroy(child.gameObject);
            }

            // Anchors are feet on the reconstructed walkway or desk lip. Camera.main
            // still has the previous scene's pose when this method runs.
            bool desk = SceneVariants.IsDesk(manifest.scene_id);
            bool court = SceneVariants.IsCourtyard(manifest.scene_id);
            float scale = desk ? 0.055f : 0.74f;
            Vector3 origin = manifest.default_camera_pos;
            Quaternion facing = Quaternion.Euler(0f, manifest.default_camera_euler.y, 0f);
            Vector3 Anchor(Vector3 courtyard, Vector3 tabletop, float side)
            {
                Vector3 p;
                if (court) p = courtyard;
                else if (desk) p = tabletop;
                else
                {
                    p = origin + facing * new Vector3(side, 0f, 6f);
                    p.y = 0f;
                }
                return SnapToColliderSurface(p, desk ? 0.15f : 0.6f, desk ? 0.25f : 1.0f);
            }

            Color jade = new Color(0.26f, 0.60f, 0.55f);
            Color ivory = new Color(0.97f, 0.90f, 0.72f);
            InteractiveProp gate = Prop("CampusGate", InteractivePropType.Gate,
                Anchor(new Vector3(4.24f, -0.02f, -0.52f), new Vector3(-1.02f, 0.82f, 0.69f), -4f),
                origin, scale, "校园拱门 (Campus Gate)");
            for (int side = -1; side <= 1; side += 2)
            {
                Part(gate, "Pillar", PrimitiveType.Cylinder, new Vector3(side * 0.88f, 1.02f, 0f),
                    new Vector3(0.15f, 1.02f, 0.15f), ivory);
                Part(gate, "Foot", PrimitiveType.Cylinder, new Vector3(side * 0.88f, 0.09f, 0f),
                    new Vector3(0.32f, 0.09f, 0.32f), jade);
            }
            Part(gate, "Lintel", PrimitiveType.Cube, new Vector3(0f, 2.09f, 0f), new Vector3(2.14f, 0.15f, 0.31f), jade);
            gate.movingPart = Part(gate, "GateLeaf", PrimitiveType.Cube, Vector3.up * 0.84f,
                new Vector3(1.65f, 0.12f, 0.09f), accentTint);
            gate.closedLocalPosition = gate.movingPart.localPosition;
            gate.openLocalPosition = Vector3.up * 1.94f;

            InteractiveProp kiosk = Prop("InfoKiosk", InteractivePropType.InfoKiosk,
                Anchor(new Vector3(-0.85f, -0.02f, 3.05f), new Vector3(-0.43f, 0.84f, 0.64f), 3f),
                origin, scale, "校园信息亭 (Campus Info Kiosk)");
            Part(kiosk, "Base", PrimitiveType.Cylinder, Vector3.up * 0.06f, new Vector3(0.62f, 0.06f, 0.62f), jade);
            Part(kiosk, "Stand", PrimitiveType.Cube, Vector3.up * 0.52f, new Vector3(0.14f, 1.04f, 0.12f), jade);
            Part(kiosk, "Board", PrimitiveType.Cube, Vector3.up * 1.21f, new Vector3(1.01f, 0.62f, 0.10f), ivory);
            Part(kiosk, "Header", PrimitiveType.Cube, Vector3.up * 1.48f, new Vector3(1.05f, 0.12f, 0.14f), jade);
            kiosk.infoText = "SYSU Computer Graphics Topic 8: 3D Gaussian Splatting + Unity 场景融合演示。";

            InteractiveProp lamp = Prop("StreetLamp", InteractivePropType.StreetLamp,
                Anchor(new Vector3(3.47f, -0.02f, 1.72f), new Vector3(-0.62f, 0.83f, 0.62f), -2.7f),
                origin, scale, "校园路灯 (Campus Streetlamp)");
            Part(lamp, "Pole", PrimitiveType.Cylinder, Vector3.up * 1.13f, new Vector3(0.10f, 1.13f, 0.10f), jade);
            lamp.movingPart = Part(lamp, "Bulb", PrimitiveType.Sphere, Vector3.up * 2.34f, Vector3.one * 0.38f, ivory);
            _lamp = lamp.controlledLight = lamp.movingPart.gameObject.AddComponent<Light>();
            _lamp.type = LightType.Point;
            _lamp.color = new Color(1f, 0.80f, 0.48f);
            _lamp.intensity = desk ? 0.65f : 1.5f;
            _lamp.range = 6f * scale;
            _lamp.enabled = false;

            InteractiveProp dial = Prop("CampusSunDial", InteractivePropType.SunDial,
                Anchor(new Vector3(-0.55f, -0.02f, 4.55f), new Vector3(-0.82f, 0.82f, 0.65f), 4.3f),
                origin, scale, "校园日晷 (Campus Sun Dial)");
            Part(dial, "Pedestal", PrimitiveType.Cylinder, Vector3.up * 0.24f, new Vector3(0.38f, 0.24f, 0.38f), ivory);
            Part(dial, "Face", PrimitiveType.Cylinder, Vector3.up * 0.53f, new Vector3(1.04f, 0.07f, 1.04f), accentTint);
            Part(dial, "Gnomon", PrimitiveType.Cube, Vector3.up * 0.78f, new Vector3(0.05f, 0.45f, 0.12f), jade).localRotation = Quaternion.Euler(0f, 0f, 28f);
            dial.infoText = "自定义 Blinn-Phong 光照与实时软阴影。J/K 调节太阳高度角。";
            dial.gameObject.AddComponent<SunDialSpinner>();

            if (!desk && spawnPropCubes)
            {
                for (int i = 0; i < 3; i++)
                {
                    Transform cube = Part(null, "MovableCube_" + i, PrimitiveType.Cube,
                        Anchor(new Vector3(5.38f + i * 0.42f, 0.16f, -0.85f), Vector3.zero, 4f + i * 0.5f)
                        + (court ? Vector3.zero : Vector3.up * 0.18f), Vector3.one * 0.34f, propTint);
                    cube.gameObject.AddComponent<Rigidbody>().interpolation = RigidbodyInterpolation.Interpolate;
                }
            }
        }

        InteractiveProp Prop(string name, InteractivePropType type, Vector3 pos, Vector3 camera, float scale, string label)
        {
            Transform root = new GameObject(name).transform;
            root.SetParent(_propRoot, false);
            root.position = pos;
            root.localScale = Vector3.one * scale;
            root.forward = Vector3.ProjectOnPlane(camera - pos, Vector3.up).normalized;
            var prop = root.gameObject.AddComponent<InteractiveProp>();
            prop.propType = type;
            prop.displayName = label;
            return prop;
        }

        Transform Part(InteractiveProp parent, string name, PrimitiveType shape, Vector3 pos, Vector3 size, Color color)
        {
            GameObject go = GameObject.CreatePrimitive(shape);
            go.name = name;
            go.transform.SetParent(parent != null ? parent.transform : _propRoot, false);
            go.transform.localPosition = pos;
            go.transform.localScale = size;
            Renderer renderer = go.GetComponent<Renderer>();
            if (customBlinnPhongMaterial != null) renderer.sharedMaterial = customBlinnPhongMaterial;
            var block = new MaterialPropertyBlock();
            block.SetColor("_Color", color);
            renderer.SetPropertyBlock(block);
            return go.transform;
        }

        void OnDestroy()
        {
            if (_collider != null && _collider.sharedMesh != null) Destroy(_collider.sharedMesh);
            if (_shadowCatcherMesh != null) Destroy(_shadowCatcherMesh);
            if (_ownedPropMaterial != null) Destroy(_ownedPropMaterial);
            if (_ownedShadowMaterial != null) Destroy(_ownedShadowMaterial);
            if (_renderer != null) _renderer.ReleaseBuffers();
            if (Instance == this) Instance = null;
        }

        // --------------------------------------------------------------- lighting
        void Update()
        {
            if (Input.GetKeyDown(KeyCode.J)) AdjustSun(-sunStepDegrees);
            if (Input.GetKeyDown(KeyCode.K)) AdjustSun(sunStepDegrees);
            if (Input.GetKeyDown(KeyCode.L) && !Input.GetKey(KeyCode.LeftShift) && !Input.GetKey(KeyCode.RightShift)) ToggleTorch();
            UpdateTorchFollow();
        }

        public void AdjustSun(float deltaDegrees)
        {
            _sunPitch = Mathf.Clamp(_sunPitch + deltaDegrees, 8f, 88f);
            ApplySunRotation();
            StatusMessage = "太阳高度角 " + _sunPitch.ToString("F0") + " 度 (sun pitch)";
        }

        public void SetSunYaw(float yaw)
        {
            _sunYaw = yaw;
            ApplySunRotation();
        }

        public void ToggleTorch()
        {
            TorchOn = !TorchOn;
            if (_torch != null)
            {
                _torch.enabled = TorchOn;
                _torch.intensity = torchIntensity;
                _torch.range = torchRange;
            }
            StatusMessage = TorchOn ? "玩家火把开启 (torch ON)" : "玩家火把关闭 (torch OFF)";
        }

        void UpdateTorchFollow()
        {
            if (!TorchOn || _torch == null)
            {
                if (_renderer == null) return;
                bool lit = _lamp != null && _lamp.isActiveAndEnabled;
                if (lit) _renderer.PointLightPos = _lamp.transform.position;
                _renderer.PointLightColor = lit ? _lamp.color : Color.black;
                _renderer.PointLightRange = lit ? _lamp.range : 0f;
                return;
            }
            Camera cam = Camera.main;
            if (cam == null) return;
            float t = Time.unscaledTime * 1.3f;
            Vector3 offset = new Vector3(Mathf.Cos(t) * 0.45f, 0.15f + Mathf.Sin(t * 1.7f) * 0.10f, Mathf.Sin(t) * 0.45f);
            _torch.transform.position = cam.transform.position + cam.transform.forward * 0.8f + offset;
            if (_renderer != null)
            {
                _renderer.PointLightPos = _torch.transform.position;
                _renderer.PointLightColor = new Color(_torch.color.r, _torch.color.g, _torch.color.b, _torch.intensity);
                _renderer.PointLightRange = _torch.range;
            }
        }
    }

    public sealed class SunDialSpinner : MonoBehaviour
    {
        void Update()
        {
            transform.Rotate(Vector3.up, 18f * Time.unscaledDeltaTime, Space.World);
        }
    }

    [System.Serializable]
    public sealed class ScenesIndexFile
    {
        public string[] scenes;
    }
}
